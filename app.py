# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""ActionMeshV2 demo: animate a 3D mesh from a video (the Gradio app of the Hugging Face
Space).

    python app.py                    # weights from the Hugging Face Hub
    python app.py --weights DIR ...  # local folders (see --help)
    python app.py --mock             # no models, to work on the interface (CPU); the
                                     # result is the input mesh, or $AMV2_MOCK_GLB

Left, the input: the mode, the examples (or your own files), the settings and Animate.
Right, the animated mesh (``gr.Model3D``), with the progress of the run over it, and
its download. Only Gradio's own components, at fixed heights: the Space shows the app in
an iframe that grows with its content. ``runner.py`` runs the models, ``inputs.py``
checks the inputs.
"""

# On ZeroGPU, ``spaces`` must be imported before anything initializes CUDA.
try:
    import spaces  # noqa: F401
except ImportError:  # not a Space
    pass

import argparse
import glob
import importlib
import importlib.util
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Any

import gradio as gr
import runner
from actionmeshv2.representations.base import DEFAULT_FPS
from inputs import (
    check_mesh,
    DEFAULT_SEED,
    Example,
    load_examples,
    needs_background_removal,
    probe_video,
)

# The mint of the ActionMeshV2 renders and project page, as the theme's main color.
MINT = gr.themes.Color(
    name="mint",
    c50="#eef7f3",
    c100="#d6ede4",
    c200="#addbc9",
    c300="#84c8ae",
    c400="#63b394",
    c500="#4c9c80",
    c600="#3f846b",
    c700="#336b57",
    c800="#285444",
    c900="#1e3f33",
    c950="#132820",
)

SPACE_DIR = os.path.dirname(os.path.abspath(__file__))
EXAMPLES_DIR = os.path.join(SPACE_DIR, "examples")
STATIC_DIR = os.path.join(SPACE_DIR, "static")
WORK_DIR = os.path.join(tempfile.gettempdir(), "actionmeshv2_space")  # run outputs
MODES = {"video_3d": "Video + 3D → 4D", "video": "Video → 4D"}
LINKS = {
    "Paper": "https://arxiv.org/abs/2612.29558",
    "Page": "https://actionmeshv2.rsabathier.com",
    "Code": "https://github.com/facebookresearch/ActionMeshV2",
    "Weights": "https://huggingface.co/facebook/ActionMeshV2",
}
# Frame counts filling whole windows of the motion model (16, then 15 more per window).
MIN_FRAMES, MAX_FRAMES, FRAME_STEP = runner.MIN_FRAMES, 301, 15
DEFAULT_FRAMES = 46
VIEWER_HEIGHT = 620

OWN_LABELS = {"video_3d": "+ Your own video and mesh", "video": "+ Your own video"}
OWN_NOTES = {
    "video_3d": "The mesh must be Y-up and posed as the first frame of the video. The "
    "subject is segmented from the video automatically (simple, flat backgrounds only).",
    "video": "The mesh is generated from the first frame of the video. The subject is "
    "segmented automatically (simple, flat backgrounds only).",
}
NO_GENERATE = "Video → 4D is not available here (diso is not installed)."


@dataclass
class Selection:
    """The input chosen in the left panel.

    Attributes:
        mode: "video_3d" or "video".
        example: The example, or None for the user's files.
        video, asset: Its files (None until uploaded).
        fps: Frame rate of the video (None for a folder of frames).
        num_source_frames: Frames of the video.
        num_vertices: Vertices of the mesh.
        remove_background: Whether the subject must be segmented (the first frame has
            no valid alpha mask).
    """

    mode: str
    example: Example | None = None
    video: str | None = None
    asset: str | None = None
    fps: float | None = None
    num_source_frames: int = 0
    num_vertices: int = 0
    remove_background: bool = False

    @property
    def title(self) -> str:
        return self.example.title if self.example else "Your files"

    def frames(self, num_frames: float, stride: float) -> tuple[int, int]:
        """(number of frames, stride) of a run: the example's own, or the user's
        settings, within the frames of the video."""
        if self.example is not None:
            num_frames, stride = self.example.num_frames, self.example.stride
        available = (self.num_source_frames - 1) // int(stride) + 1
        return max(0, min(int(num_frames), available)), int(stride)


class Demo:
    """The app: its layout (``build``) and its event handlers.

    Args:
        examples: The gallery's examples.
        run_job: Runs a job (``runner.run_job``, or ``runner.run_mock_job``).
        can_generate: Whether Video → 4D is available.
    """

    def __init__(self, examples: list[Example], run_job: Any, can_generate: bool):
        self.examples = {
            mode: [e for e in examples if e.mode == mode] for mode in MODES
        }
        self.example_selections = {e.id: _example_selection(e) for e in examples}
        self.run_job = run_job
        self.can_generate = can_generate

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def build(self) -> gr.Blocks:
        """The Gradio app."""
        with gr.Blocks(title="ActionMeshV2") as demo:
            self.selection = gr.State()
            gr.HTML(_header(), js_on_load=None, elem_id="amv2-header")
            with gr.Row(equal_height=False):
                with gr.Column(scale=2, min_width=360):
                    self._input_panel()
                with gr.Column(scale=3, min_width=360):
                    self._output_panel()
            gr.Markdown(_footer(), elem_id="amv2-footer")
            self._events(demo)
        return demo

    def _input_panel(self) -> None:
        """Mode, examples or the user's files (with their frames), settings, Animate."""
        self.mode = gr.Radio(
            [(label, key) for key, label in MODES.items()],
            value="video_3d",
            show_label=False,
        )
        self.gallery = gr.Gallery(
            self._gallery("video_3d"),
            columns=2,
            allow_preview=False,
            object_fit="cover",
            show_label=False,
            buttons=[],
            interactive=False,
            elem_id="amv2-gallery",
        )
        self.own_button = gr.Button(OWN_LABELS["video_3d"], variant="secondary")
        # The user's files and their frames (examples have their own): a group per mode,
        # shown or hidden as a whole. Gradio 6.17 drops visibility updates of a Column
        # and of a component in a group being hidden, and hangs the page when it first
        # shows a hidden group of sliders on its own.
        self.own_boxes: dict[str, gr.Group] = {}
        self.own_videos: dict[str, gr.Video] = {}
        self.frame_settings: dict[str, list[gr.Slider]] = {}
        self.backs: list[gr.Button] = []
        for mode in MODES:
            with gr.Group(visible=False) as self.own_boxes[mode]:
                self.backs.append(
                    gr.Button("← Examples", size="sm", variant="secondary")
                )
                with gr.Row(equal_height=True):
                    self.own_videos[mode] = gr.Video(
                        label="Video", sources=["upload"], height=240
                    )
                    if mode == "video_3d":
                        self.own_asset = gr.Model3D(
                            label="Mesh (GLB or OBJ)", height=240
                        )
                gr.Markdown(OWN_NOTES[mode], elem_classes="amv2-note")
                self.frame_settings[mode] = [
                    gr.Slider(
                        MIN_FRAMES,
                        MAX_FRAMES,
                        value=DEFAULT_FRAMES,
                        step=FRAME_STEP,
                        label="Max frames",
                    ),
                    gr.Slider(1, 4, value=1, step=1, label="Stride"),
                ]
        with gr.Accordion("Settings", open=False, elem_id="amv2-settings"):
            self.seed = gr.Number(DEFAULT_SEED, precision=0, label="Seed")
            self.glb_format = gr.Radio(
                [("Skinned (light)", "skinned"), ("Morph targets (exact)", "morph")],
                value="skinned",
                label="Animated GLB",
            )
        self.animate = gr.Button("Animate", variant="primary", size="lg")
        self.estimate = gr.Markdown(elem_id="amv2-estimate")

    def _output_panel(self) -> None:
        """The animated mesh, its download, a summary and the log of the run."""
        self.viewer = gr.Model3D(
            label="Animated mesh · drag to rotate, scroll to zoom",
            height=VIEWER_HEIGHT,
            clear_color=(0.95, 0.95, 0.96, 1.0),
            interactive=False,
        )
        self.download = gr.DownloadButton(
            "Download animated GLB", visible=False, variant="primary"
        )
        self.summary = gr.Markdown(elem_id="amv2-summary")
        with gr.Accordion("Log", open=False, elem_id="amv2-log"):
            self.log = gr.Textbox(
                show_label=False, lines=8, max_lines=8, interactive=False
            )

    def _events(self, demo: gr.Blocks) -> None:
        """Wire the handlers."""
        selected = [
            self.selection,
            self.mode,
            self.gallery,
            self.own_button,
            *self.own_boxes.values(),
            self.seed,
            self.estimate,
        ]
        # The frame settings of both modes, in the order of ``_frame_settings``.
        settings = [s for mode in MODES for s in self.frame_settings[mode]]
        uploads = [*self.own_videos.values(), self.own_asset]
        # Choosing the input updates the left panel: no loading overlay on it.
        quiet = {"outputs": selected, "show_progress": "hidden"}
        own = {"inputs": [self.selection, *uploads, *settings], **quiet}
        demo.load(self.on_mode, inputs=self.mode, **quiet)
        self.mode.input(self.on_mode, inputs=self.mode, **quiet)
        self.gallery.select(self.on_pick, inputs=self.selection, **quiet)
        self.own_button.click(self.on_own_files, **own)
        # The user's actions only: ``change`` also fires when a group is shown.
        for upload in uploads:
            upload.upload(self.on_own_files, **own)
            upload.clear(self.on_own_files, **own)
        for back in self.backs:
            back.click(self.on_back, inputs=self.selection, **quiet)
        for setting in settings:
            setting.input(
                self.on_settings,
                inputs=[self.selection, *settings],
                outputs=self.estimate,
                show_progress="hidden",
            )
        # Settings and Log fold away while the run goes on (in the browser: an update of
        # ``open`` is ignored when the user opened the accordion).
        self.animate.click(None, js=_FOLD_JS)
        self.animate.click(
            self.on_animate,
            inputs=[self.selection, self.seed, self.glb_format, *settings],
            outputs=[self.viewer, self.download, self.summary, self.log],
            show_progress_on=self.viewer,
        )

    # ------------------------------------------------------------------
    # Selection of the input
    # ------------------------------------------------------------------

    def on_mode(self, mode: str) -> dict[Any, Any]:
        """A mode chosen: its first example (or the user's files if it has none)."""
        if not self.examples[mode]:
            return self._show_own(mode, None, None, (DEFAULT_FRAMES, 1))
        return {
            **self._show_example(self.examples[mode][0]),
            self.gallery: gr.update(
                value=self._gallery(mode), selected_index=0, visible=True
            ),
        }

    def on_pick(self, selection: Selection, event: gr.SelectData) -> dict[Any, Any]:
        """An example clicked in the gallery."""
        return self._show_example(self.examples[selection.mode][event.index])

    def on_back(self, selection: Selection) -> dict[Any, Any]:
        """Back from the user's files to the examples of the mode."""
        return self.on_mode(selection.mode)

    def on_own_files(
        self,
        selection: Selection,
        video_3d: str | None,
        video: str | None,
        asset: str | None,
        *settings: float,
    ) -> dict[Any, Any]:
        """The user's files of the current mode (the uploads of its group)."""
        frames = _frame_settings(selection.mode, settings)
        if selection.mode == "video_3d":
            return self._show_own("video_3d", video_3d, asset, frames)
        return self._show_own("video", video, None, frames)

    def on_settings(self, selection: Selection | None, *settings: float) -> str:
        """Max frames or stride changed: the new estimate."""
        if selection is None:
            return ""
        return self._estimate(selection, _frame_settings(selection.mode, settings))

    def _show_example(self, example: Example) -> dict[Any, Any]:
        """Updates showing ``example`` (with its seed)."""
        selection = self.example_selections[example.id]
        return {
            **self._panels(example.mode, own=False),
            self.selection: selection,
            self.seed: example.seed,
            self.estimate: self._estimate(selection, (DEFAULT_FRAMES, 1)),
        }

    def _show_own(
        self,
        mode: str,
        video: str | None,
        asset: str | None,
        frames: tuple[float, float],
    ) -> dict[Any, Any]:
        """Updates showing the user's files of ``mode``, checked."""
        selection = Selection(mode=mode)
        try:
            if video is not None:
                info = probe_video(video)
                selection.video, selection.fps = video, info.fps
                selection.num_source_frames = info.num_frames
                selection.remove_background = needs_background_removal(video)
            if asset is not None:
                selection.num_vertices = check_mesh(asset)
                selection.asset = asset
        except ValueError as error:
            gr.Warning(str(error))
        return {
            **self._panels(mode, own=True),
            self.selection: selection,
            self.estimate: self._estimate(selection, frames),
        }

    def _panels(self, mode: str, own: bool) -> dict[Any, Any]:
        """The mode, and the examples or the user's files of ``mode``."""
        return {
            self.mode: mode,
            self.gallery: gr.update(visible=not own),
            self.own_button: gr.update(value=OWN_LABELS[mode], visible=not own),
            **{
                box: gr.update(visible=own and key == mode)
                for key, box in self.own_boxes.items()
            },
        }

    def _gallery(self, mode: str) -> list[tuple[str, str]]:
        """(thumbnail, caption) of the examples of ``mode``: "Kangaroo · 46f"."""
        return [
            (e.thumbnail, f"{e.title} · {e.num_frames}f") for e in self.examples[mode]
        ]

    def _estimate(self, selection: Selection, frames: tuple[float, float]) -> str:
        """What will run: the input, its frames and expected time (``frames``: the
        user's max frames and stride)."""
        if selection.mode == "video" and not self.can_generate:
            return NO_GENERATE
        missing = _missing(selection)
        if missing:
            return f"Upload {missing}, then press Animate."
        num_frames, _ = selection.frames(*frames)
        stages = runner.estimate_seconds(
            selection.mode,
            num_frames,
            selection.num_vertices,
            selection.remove_background,
        )
        seconds = runner.GPU_START_SECONDS + sum(stages.values())
        return (
            f"**{selection.title}** · {num_frames} frames · "
            f"about {seconds:.0f} s on the GPU"
        )

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def on_animate(
        self,
        selection: Selection | None,
        seed: float,
        glb_format: str,
        frames_3d: float,
        stride_3d: float,
        frames_video: float,
        stride_video: float,
        progress: gr.Progress = gr.Progress(),  # noqa: B008 (how Gradio injects it)
    ) -> tuple[Any, ...]:
        """Animate the selected input, with Gradio's progress bar over the viewer (the
        frame settings of both modes, see ``_frame_settings``)."""
        settings = (frames_3d, stride_3d, frames_video, stride_video)
        mode = selection.mode if selection else "video_3d"
        job = self._job(selection, _frame_settings(mode, settings), seed, glb_format)
        tracker = runner.ProgressTracker(job.estimate_seconds())
        progress(0, desc="Waiting for a GPU…")
        for event in self.run_job(job):
            tracker.apply(event)
            if event["event"] == "result":
                return (
                    event["glb"],
                    gr.update(value=event["glb"], visible=True),
                    _summary(event, glb_format),
                    tracker.report(),
                )
            if event["event"] == "error":
                gr.Warning(event["message"])
                return (
                    gr.skip(),
                    gr.update(visible=False),
                    f"**The run failed:** {event['message']}",
                    tracker.report(),
                )
            progress(tracker.fraction(), desc=tracker.description())
        raise gr.Error("The run stopped without a result.")

    def _job(
        self,
        selection: Selection | None,
        frames: tuple[float, float],
        seed: float,
        glb_format: str,
    ) -> runner.Job:
        """The job of the selected input. Raises a ``gr.Error`` if it is incomplete."""
        if selection is None:
            raise gr.Error("Choose an example, or upload your files.")
        if selection.mode == "video" and not self.can_generate:
            raise gr.Error(NO_GENERATE)
        missing = _missing(selection)
        if missing:
            raise gr.Error(f"Upload {missing} first.")
        num_frames, stride = selection.frames(*frames)
        os.makedirs(WORK_DIR, exist_ok=True)
        return runner.Job(
            video=selection.video,
            asset=selection.asset if selection.mode == "video_3d" else None,
            output_dir=tempfile.mkdtemp(prefix="run_", dir=WORK_DIR),
            stride=stride,
            num_frames=num_frames,
            remove_background=selection.remove_background,
            seed=int(seed),
            glb_format=glb_format,
            fps=(selection.fps or DEFAULT_FPS) / stride,
            num_vertices=selection.num_vertices,
        )


_FOLD_JS = """() => {
  document
    .querySelectorAll("#amv2-settings .label-wrap.open, #amv2-log .label-wrap.open")
    .forEach((label) => label.click());
}"""


def _frame_settings(mode: str, settings: tuple[float, ...]) -> tuple[float, float]:
    """(max frames, stride) of ``mode`` among the settings of every mode (max frames
    and stride of each mode of ``MODES``, in order)."""
    index = list(MODES).index(mode)
    return settings[2 * index], settings[2 * index + 1]


def _example_selection(example: Example) -> Selection:
    """The selection of ``example``, its video probed and its mesh checked."""
    info = probe_video(example.video)
    return Selection(
        mode=example.mode,
        example=example,
        video=example.video,
        asset=example.asset,
        fps=example.fps or info.fps,
        num_source_frames=info.num_frames,
        num_vertices=check_mesh(example.asset) if example.asset else 0,
        remove_background=needs_background_removal(example.video),
    )


def _missing(selection: Selection) -> str | None:
    """The files still to upload ("a video", "a mesh"...), if any."""
    needs_asset = selection.mode == "video_3d"
    if selection.video is None:
        return "a video and a mesh" if needs_asset else "a video"
    if needs_asset and selection.asset is None:
        return "a mesh"
    return None


def _summary(result: runner.Event, glb_format: str) -> str:
    """One line on the finished run."""
    return (
        f"Animated in **{result['seconds']:.1f} s** · {result['frames']} frames · "
        f"{result['vertices']:,} vertices · {result['megabytes']:.1f} MB "
        f"({glb_format} GLB)"
    )


def _header() -> str:
    """Title, tagline and links."""
    links = "".join(
        f'<a href="{url}" target="_blank">{name}</a>' for name, url in LINKS.items()
    )
    return (
        '<div class="amv2-header"><div class="amv2-title"><span class="amv2-name">ActionMesh<span class="amv2-v2">V2</span>'
        '</span><span class="amv2-tagline">Generate animated meshes from video</span></div>'
        f'<nav class="amv2-links">{links}</nav></div>'
    )


def _footer() -> str:
    """Pointer to the 3D Gaussians in the code."""
    return (
        "To animate 3D Gaussians instead of meshes, see the "
        f"[code]({LINKS['Code']}#quick-start)."
    )


def _parser() -> argparse.ArgumentParser:
    """The command-line options."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    defaults = runner.Weights()
    parser.add_argument(
        "--weights", default=defaults.actionmeshv2, help="ActionMeshV2 weights"
    )
    parser.add_argument("--triposg", default=defaults.triposg, help="TripoSG weights")
    parser.add_argument("--dinov2", default=defaults.dinov2, help="DINOv2 weights")
    parser.add_argument("--rmbg", default=defaults.rmbg, help="RMBG-1.4 weights")
    parser.add_argument("--local_dir", help="Download folder of the weights")
    parser.add_argument("--examples", default=EXAMPLES_DIR, help="Examples folder")
    parser.add_argument(
        "--mock", action="store_true", help="No models (interface work)"
    )
    parser.add_argument("--port", type=int, default=None, help="Server port")
    return parser


def _install_wheels() -> None:
    """Install compatible wheels shipped with the Space (``wheels/``: diso, compiled
    for the Space's PyTorch and GPUs; TripoSG's mesh extraction needs it), once."""
    if importlib.util.find_spec("diso") is not None:
        return
    from pip._vendor.packaging.tags import sys_tags
    from pip._vendor.packaging.utils import parse_wheel_filename

    supported_tags = set(sys_tags())
    for wheel in sorted(glob.glob(os.path.join(SPACE_DIR, "wheels", "*.whl"))):
        _, _, _, wheel_tags = parse_wheel_filename(os.path.basename(wheel))
        if wheel_tags.isdisjoint(supported_tags):
            print(
                f"Skipping incompatible wheel for this Python/platform: "
                f"{os.path.basename(wheel)}",
                file=sys.stderr,
            )
            continue
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-deps", wheel], check=True
        )
    importlib.invalidate_caches()


def main() -> None:
    args = _parser().parse_args()
    can_generate = True
    if not args.mock:
        _install_wheels()
        weights = runner.Weights(
            args.weights, args.triposg, args.dinov2, args.rmbg, args.local_dir
        )
        can_generate = runner.load_models(weights).can_generate
    examples = load_examples(args.examples)
    app = Demo(
        examples, runner.run_mock_job if args.mock else runner.run_job, can_generate
    )
    gr.set_static_paths([args.examples])
    os.makedirs(WORK_DIR, exist_ok=True)
    demo = app.build()
    # On ZeroGPU, each run gets its own GPU: no need to queue them one by one.
    demo.queue(
        default_concurrency_limit=None if os.environ.get("SPACES_ZERO_GPU") else 1
    )
    demo.launch(
        server_port=args.port,
        allowed_paths=[WORK_DIR],
        css_paths=[os.path.join(STATIC_DIR, "app.css")],
        theme=gr.themes.Soft(primary_hue=MINT, secondary_hue=MINT, neutral_hue="slate"),
    )


if __name__ == "__main__":
    main()
