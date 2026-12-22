# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The model side of the demo (the ``actionmeshv2`` package): the models, loaded once
when the app starts, and the GPU job that animates one input while reporting its
progress.

No Gradio here, so that a job also runs from a plain script. On a ZeroGPU Space,
``run_job`` holds a GPU for its duration only (``spaces.GPU``); the models are placed on
"cuda" when the app starts, as ZeroGPU expects (CUDA is emulated outside GPU functions).

A job yields events (dicts), in order:

- ``{"event": "stage", "key", "status": "running" | "done", "seconds"}``;
- ``{"event": "progress", "key", "fraction", "detail"}`` within a stage;
- ``{"event": "log", "message"}``: the pipeline's log lines;
- ``{"event": "tick"}`` every half second without other events;
- last, ``{"event": "result", ...}`` (``result_event``) or
  ``{"event": "error", "message"}``.
"""

import importlib.util
import itertools
import logging
import math
import os
import queue
import shutil
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any

import torch
import trimesh
from actionmeshv2.pipeline import ActionMeshV2, ActionMeshV2Config
from actionmeshv2.video import BackgroundRemover, load_frames, preprocess_frames
from PIL import Image
from tqdm import std as tqdm_std

try:
    import spaces
except ImportError:  # not installed: not a Space
    spaces = None

logger: logging.Logger = logging.getLogger(__name__)

Event = dict[str, Any]

MIN_FRAMES = ActionMeshV2Config.window_size
# The pipeline's progress bars that the job follows (``_tqdm_taps``).
MOTION_BAR, FLOW_BAR, TRIPOSG_BAR = "Motion diffusion", "Flow steps", "TripoSG"


# Mint clay for meshes without a material (generated in Video → 4D): the ActionMeshV2
# mint as Gradio's viewer shows it, without normals (flat shading).
CLAY_COLOR = (105, 194, 148)  # sRGB
CLAY_METALLIC = 0.1
CLAY_ROUGHNESS = 0.4


@dataclass
class Weights:
    """Hugging Face repositories or local folders of the weights."""

    actionmeshv2: str = "facebook/ActionMeshV2"
    triposg: str = "VAST-AI/TripoSG"
    dinov2: str = "facebook/dinov2-large"
    rmbg: str = "briaai/RMBG-1.4"
    local_dir: str | None = None  # download folder (default: the Hugging Face cache)


@dataclass
class Job:
    """One animation request.

    Attributes:
        video: Video file, or folder of frames.
        asset: Mesh file posed as the first frame of the video, Y-up; None: Video → 4D.
        output_dir: Folder of the outputs (``animated.glb``, ``nodes.npz``).
        stride, num_frames: The frames used: ``num_frames`` frames from the first, one in
            ``stride``.
        remove_background: Whether frames lack an alpha mask, so that RMBG-1.4 segments
            the subject (the code's ``BackgroundRemover`` decides per frame; this flag
            drives the time estimate and the progress shown).
        seed: Random seed.
        glb_format: "skinned" or "morph" (``MeshAnimation.save``).
        fps: Playback rate of the animated GLB.
        num_vertices: Vertices of the asset, for the time estimate.
    """

    video: str
    asset: str | None
    output_dir: str
    stride: int
    num_frames: int
    remove_background: bool
    seed: int
    glb_format: str
    fps: float
    num_vertices: int = 0

    @property
    def mode(self) -> str:
        return "video" if self.asset is None else "video_3d"

    def estimate_seconds(self) -> dict[str, float]:
        """Expected seconds of each stage of the job (see ``estimate_seconds``)."""
        return estimate_seconds(
            self.mode, self.num_frames, self.num_vertices, self.remove_background
        )


@dataclass(frozen=True)
class Stage:
    """A step of a job, as shown to the user."""

    key: str
    label: str
    log_prefix: str | None = None  # the pipeline's log message that ends it


STAGES = {
    stage.key: stage
    for stage in (
        Stage("frames", "Video frames"),
        Stage(
            "reference",
            "3D mesh from the first frame",
            "Reference generated from the first frame",
        ),
        Stage(
            "factorization",
            "Factorization into nodes and identity",
            "Factorization of the reference into nodes and identity",
        ),
        Stage("video", "Video features", "Video features"),
        Stage("motion", "Motion of the nodes", "Node sequence generation"),
        Stage("deformation", "Mesh deformation", "Animated asset"),
        Stage("export", "Animated GLB"),
    )
}


def stage_keys(mode: str) -> list[str]:
    """Keys of the stages of a job of ``mode``, in order."""
    keys = list(STAGES)
    return keys if mode == "video" else [key for key in keys if key != "reference"]


def num_windows(num_frames: int) -> int:
    """Windows of the motion diffusion model over ``num_frames`` frames (each one starts
    on the last frame of the previous one)."""
    window = ActionMeshV2Config.window_size
    return 1 + max(0, math.ceil((num_frames - window) / (window - 1)))


# Seconds from the click to the first stage on ZeroGPU: a GPU attached, the models moved
# to it.
GPU_START_SECONDS = 5.0


def estimate_seconds(
    mode: str, num_frames: int, num_vertices: int, remove_background: bool
) -> dict[str, float]:
    """Expected seconds of each stage of a job on ZeroGPU (half an RTX Pro 6000,
    measured on the Space, the motion diffusion model's attentions in bf16), in order.
    The mesh deformation grows with frames x vertices.

    Args:
        mode: "video_3d" or "video".
        num_frames: Frames of the job.
        num_vertices: Vertices of the input mesh ("video": generated, ~50K).
        remove_background: Whether the subject is segmented first.
    """
    vertices = num_vertices if mode == "video_3d" else 50_000
    seconds = {
        "frames": 0.2 + num_frames * (0.06 if remove_background else 0.005),
        "reference": 9.0,
        "factorization": 0.6,
        "video": 0.3 + 0.005 * num_frames,
        "motion": 3.5 * num_windows(num_frames),
        "deformation": 0.8 + 0.09 * num_frames * vertices / 100_000,
        "export": 0.1,
    }
    return {key: seconds[key] for key in stage_keys(mode)}


def gpu_duration(job: Job) -> int:
    """GPU time to ask ZeroGPU for: the estimate with a margin (a shorter request gets
    a better place in the queue)."""
    expected = GPU_START_SECONDS + sum(job.estimate_seconds().values())
    return int(min(300, 20 + 1.5 * expected))


class ProgressTracker:
    """Overall progress of a job, from its events: the expected seconds of each stage
    (``estimate_seconds``) weight the stages, and a stage without progress events moves
    on with its expected time."""

    def __init__(self, estimates: dict[str, float]):
        self.estimates = estimates
        self.fractions = dict.fromkeys(estimates, 0.0)
        self.details: dict[str, str] = {}
        self.running: str | None = None
        self.stage_start = time.perf_counter()
        self.log: list[str] = []

    def apply(self, event: Event) -> None:
        """Take one event of the job into account."""
        kind = event["event"]
        if kind == "stage" and event["status"] == "running":
            self.running, self.stage_start = event["key"], time.perf_counter()
        elif kind == "stage":
            self.fractions[event["key"]] = 1.0
        elif kind == "progress":
            self.fractions[event["key"]] = event["fraction"]
            self.details[event["key"]] = event["detail"]
        elif kind == "log":
            self.log.append(event["message"])

    def fraction(self) -> float:
        """Fraction of the job done."""
        done = 0.0
        for key, seconds in self.estimates.items():
            fraction = self.fractions[key]
            if key == self.running and fraction == 0.0:
                fraction = min(0.9, (time.perf_counter() - self.stage_start) / seconds)
            done += fraction * seconds
        return done / sum(self.estimates.values())

    def description(self) -> str:
        """The running stage, e.g. "4/6 Motion of the nodes · 16/46 frames · step 9/15"."""
        if self.running is None:
            return "Starting…"
        keys = list(self.estimates)
        detail = self.details.get(self.running)
        text = (
            f"{keys.index(self.running) + 1}/{len(keys)} {STAGES[self.running].label}"
        )
        return f"{text} · {detail}" if detail else text

    def report(self) -> str:
        """The log of the job (each step with its time)."""
        return "\n".join(self.log)


# ----------------------------------------------------------------------
# Models, loaded once
# ----------------------------------------------------------------------


class Models:
    """The models of every job, on ``device``: ``ActionMeshV2`` (with TripoSG's
    image-to-3D if diso is installed) and the background remover."""

    def __init__(self, weights: Weights, device: str = "cuda"):
        # TripoSG's mesh extraction needs diso: without it, only {Video + 3D} → 4D.
        self.can_generate = importlib.util.find_spec("diso") is not None
        self.amv2 = ActionMeshV2.from_pretrained(
            weights.actionmeshv2,
            dinov2=weights.dinov2,
            triposg=weights.triposg,
            local_dir=weights.local_dir,
            device=device,
            motion_dtype=torch.bfloat16,
        )
        self.amv2.load_models(generate=self.can_generate)
        self.remover = BackgroundRemover(device, weights.rmbg, weights.local_dir)
        # Loaded now: on ZeroGPU, what a GPU call loads does not outlive it.
        self.remover.model


_models: Models | None = None


def load_models(weights: Weights) -> Models:
    """Load the models (once), before any job runs."""
    global _models
    if _models is None:
        _models = Models(weights)
    return _models


# ----------------------------------------------------------------------
# The job
# ----------------------------------------------------------------------


def _gpu(fn: Callable[..., Iterator[Event]]) -> Callable[..., Iterator[Event]]:
    """``fn`` run on a ZeroGPU GPU for ``gpu_duration`` (unchanged off ZeroGPU)."""
    return spaces.GPU(duration=gpu_duration)(fn) if spaces is not None else fn


@_gpu
def run_job(job: Job) -> Iterator[Event]:
    """Animate the input of ``job``: progress events, then a "result" or "error" event
    (see the module docstring). A generator function, which ZeroGPU streams from its
    GPU worker."""
    yield from _events(lambda emit: _animate(job, emit))


def run_mock_job(job: Job) -> Iterator[Event]:
    """A job without models (to work on the interface): the same events, with sleeps,
    and the input mesh, or ``$AMV2_MOCK_GLB``, as its animated GLB."""

    def work(emit: Callable[[Event], None]) -> Event:
        start = time.perf_counter()
        for key, seconds in job.estimate_seconds().items():
            emit(_stage_event(key, "running"))
            steps = ActionMeshV2Config.num_steps * num_windows(job.num_frames)
            steps = steps if key == "motion" else 1
            window = ActionMeshV2Config.window_size
            for step in range(steps):
                time.sleep(0.25 * seconds / steps)
                if key == "motion":
                    # Frames of the windows done, as the pipeline's bar counts them.
                    windows = (step + 1) // ActionMeshV2Config.num_steps
                    frames = min(job.num_frames, 1 + windows * (window - 1))
                    frames = frames if windows else 0
                    emit(_motion_progress(step + 1, steps, frames, job.num_frames))
            emit({"event": "log", "message": f"{STAGES[key].label} ({seconds:.1f} s)"})
            emit(_stage_event(key, "done", seconds))
        glb = os.environ.get("AMV2_MOCK_GLB") or job.asset
        if glb is None:
            raise ValueError("Mock jobs need a mesh, or $AMV2_MOCK_GLB")
        os.makedirs(job.output_dir, exist_ok=True)
        shutil.copy(glb, os.path.join(job.output_dir, "animated.glb"))
        return result_event(job, job.num_frames, job.num_vertices, start)

    return _events(work)


def result_event(job: Job, num_frames: int, num_vertices: int, start: float) -> Event:
    """The "result" event of a finished job."""
    glb = os.path.join(job.output_dir, "animated.glb")
    return {
        "event": "result",
        "glb": glb,
        "frames": num_frames,
        "vertices": num_vertices,
        "megabytes": os.path.getsize(glb) / 2**20,
        "seconds": time.perf_counter() - start,
    }


def _events(work: Callable[[Callable[[Event], None]], Event]) -> Iterator[Event]:
    """Run ``work(emit)`` in a thread, yielding what it emits and then what it returns
    (or an "error" event), with a "tick" every half second of silence."""
    events: queue.Queue[Event] = queue.Queue()

    def target() -> None:
        try:
            events.put(work(events.put))
        except Exception as error:  # shown to the user, with the traceback in the logs
            logger.exception("Job failed")
            events.put(
                {"event": "error", "message": str(error) or type(error).__name__}
            )

    threading.Thread(target=target, daemon=True).start()
    while True:
        try:
            event = events.get(timeout=0.5)
        except queue.Empty:
            yield {"event": "tick"}
            continue
        yield event
        if event["event"] in ("result", "error"):
            return


def _animate(job: Job, emit: Callable[[Event], None]) -> Event:
    """Run the job (see ``run_job``) and return its "result" event."""
    if _models is None:
        raise RuntimeError("The models are not loaded (load_models)")
    models, start = _models, time.perf_counter()
    if job.asset is None and not models.can_generate:
        raise ValueError("Video → 4D is not available here (diso is not installed)")

    frames = _frames(job, models.remover, emit)
    amv2 = models.amv2
    amv2.config = replace(amv2.config, seed=job.seed)
    keys = stage_keys(job.mode)
    with (
        _stage_tracker(keys[1:-1], emit),
        _tqdm_taps(len(frames), amv2.config.num_steps, emit),
    ):
        animation = amv2.animate(frames, job.asset)

    emit(_stage_event("export", "running"))
    export_start = time.perf_counter()
    if animation.source_glb is None and animation.mesh.visual.kind is None:
        animation.source_glb = _clay_glb(animation.mesh)
    animation.save(job.output_dir, fps=job.fps, glb_format=job.glb_format)
    seconds = time.perf_counter() - export_start
    emit({"event": "log", "message": f"Animated GLB ({seconds:.1f} s)"})
    emit(_stage_event("export", "done", seconds))
    return result_event(job, len(frames), len(animation.mesh.vertices), start)


def _clay_glb(mesh: trimesh.Trimesh) -> bytes:
    """GLB of ``mesh`` (same vertex order) in mint clay, without normals."""
    clay = mesh.copy()
    linear = [_srgb_to_linear(c / 255) for c in CLAY_COLOR]
    clay.visual = trimesh.visual.TextureVisuals(
        material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=[*linear, 1.0],
            metallicFactor=CLAY_METALLIC,
            roughnessFactor=CLAY_ROUGHNESS,
        )
    )
    return clay.export(file_type="glb", include_normals=False)


def _srgb_to_linear(value: float) -> float:
    """Linear value of an sRGB component in [0, 1] (glTF colors are linear)."""
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def _frames(
    job: Job, remover: BackgroundRemover, emit: Callable[[Event], None]
) -> list[Image.Image]:
    """The frames of the job's video, preprocessed for the models as in the code
    (``preprocess_frames``: each frame keeps its alpha mask, or gets RMBG-1.4's, then
    all are cropped into RGBA squares with one box) (stage "frames")."""
    emit(_stage_event("frames", "running"))
    start = time.perf_counter()
    frames = load_frames(job.video, 0, job.stride, job.num_frames)
    if len(frames) < MIN_FRAMES:
        raise ValueError(
            f"{len(frames)} frames: at least {MIN_FRAMES} are needed (lower the stride)"
        )
    done = itertools.count(1)

    def remove_background(frame: Image.Image) -> Image.Image:
        """``remover``, reporting its progress."""
        frame, index = remover(frame), next(done)
        if job.remove_background:
            emit(
                {
                    "event": "progress",
                    "key": "frames",
                    "fraction": index / len(frames),
                    "detail": f"background removal {index}/{len(frames)}",
                }
            )
        return frame

    frames = preprocess_frames(frames, remove_background)
    seconds = time.perf_counter() - start
    removed = ", background removed" if job.remove_background else ""
    emit({"event": "log", "message": f"Video frames{removed} ({seconds:.1f} s)"})
    emit(_stage_event("frames", "done", seconds))
    return frames


class _StageHandler(logging.Handler):
    """Turns the pipeline's log lines into events: each line is a "log" event (but its
    total time, which the summary of the run shows), and the line ending a stage
    (``Stage.log_prefix``) also ends it and starts the next one."""

    def __init__(self, keys: list[str], on_event: Callable[[Event], None]):
        super().__init__(logging.INFO)
        self.keys, self.on_event = keys, on_event
        self.current, self.started = 0, time.perf_counter()
        on_event(_stage_event(keys[0], "running"))

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if not message.startswith("Done in"):
            self.on_event({"event": "log", "message": message})
        if self.current == len(self.keys):
            return
        stage = STAGES[self.keys[self.current]]
        if not (stage.log_prefix and message.startswith(stage.log_prefix)):
            return
        now = time.perf_counter()
        self.on_event(_stage_event(stage.key, "done", now - self.started))
        self.current, self.started = self.current + 1, now
        if self.current < len(self.keys):
            self.on_event(_stage_event(self.keys[self.current], "running"))


def _stage_event(key: str, status: str, seconds: float | None = None) -> Event:
    """Event of the stage ``key`` starting ("running") or ending ("done")."""
    return {"event": "stage", "key": key, "status": status, "seconds": seconds}


@contextmanager
def _stage_tracker(keys: list[str], emit: Callable[[Event], None]) -> Iterator[None]:
    """Stage events of the pipeline stages ``keys`` (see ``_StageHandler``)."""
    pipeline_logger = logging.getLogger("actionmeshv2")
    handler = _StageHandler(keys, emit)
    pipeline_logger.addHandler(handler)
    try:
        yield
    finally:
        pipeline_logger.removeHandler(handler)


def _motion_progress(
    steps_done: int, total_steps: int, frames_done: int, num_frames: int
) -> Event:
    """Progress event of the motion stage: ``steps_done`` flow steps of
    ``total_steps`` in all, ``frames_done`` of the ``num_frames`` frames generated (the
    pipeline's "Motion diffusion" bar)."""
    steps_per_window = total_steps // num_windows(num_frames)
    step = (steps_done - 1) % steps_per_window + 1 if steps_done else 0
    return {
        "event": "progress",
        "key": "motion",
        "fraction": steps_done / total_steps,
        "detail": f"{frames_done}/{num_frames} frames · step {step}/{steps_per_window}",
    }


@contextmanager
def _tqdm_taps(
    num_frames: int, num_steps: int, emit: Callable[[Event], None]
) -> Iterator[None]:
    """Progress events from the pipeline's progress bars: the frames generated by the
    motion diffusion model ("Motion diffusion", one window at a time), the
    ``num_steps`` flow steps of each window, and TripoSG's denoising steps."""
    total_flow_steps = num_steps * num_windows(num_frames)
    flow_steps, frames_done = 0, 0

    def on_step(desc: str, count: int, total: int | None) -> None:
        nonlocal flow_steps, frames_done
        if desc.startswith(MOTION_BAR):
            frames_done = count
            emit(_motion_progress(flow_steps, total_flow_steps, count, num_frames))
        elif desc.startswith(FLOW_BAR):
            flow_steps += 1
            emit(
                _motion_progress(flow_steps, total_flow_steps, frames_done, num_frames)
            )
        elif desc.startswith(TRIPOSG_BAR) and total:
            emit(
                {
                    "event": "progress",
                    "key": "reference",
                    "fraction": count / total,
                    "detail": f"step {count}/{total}",
                }
            )

    bar = tqdm_std.tqdm
    original_iter, original_update = bar.__iter__, bar.update

    def tapped_iter(self: tqdm_std.tqdm) -> Iterator[Any]:
        for count, item in enumerate(original_iter(self), start=1):
            yield item
            on_step(getattr(self, "desc", ""), count, getattr(self, "total", None))

    def tapped_update(self: tqdm_std.tqdm, n: float | None = 1) -> bool | None:
        result = original_update(self, n)
        # Bars over an iterable also call update() from __iter__: counted there only.
        if getattr(self, "iterable", None) is None:
            on_step(
                getattr(self, "desc", ""), int(self.n), getattr(self, "total", None)
            )
        return result

    bar.__iter__, bar.update = tapped_iter, tapped_update
    try:
        yield
    finally:
        bar.__iter__, bar.update = original_iter, original_update
