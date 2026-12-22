# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Inputs of the demo: the examples, and the checks of an input, on the CPU before any
GPU time is spent."""

import json
import os
from dataclasses import dataclass

import cv2
import trimesh
from actionmeshv2.representations.mesh.export import check_glb
from actionmeshv2.representations.mesh.representation import ASSET_EXTENSIONS
from actionmeshv2.video import FRAME_EXTENSIONS, has_valid_alpha, load_frames

MAX_VERTICES = 300_000
DEFAULT_SEED = 44  # examples and the user's files


@dataclass
class Example:
    """An example of the gallery (``examples/examples.json``).

    Attributes:
        id: Folder of the example in ``examples/``.
        title: Name shown on its tile.
        mode: "video_3d" (``asset`` given) or "video".
        video: Video file, or folder of frames.
        asset: Mesh file, posed as the first frame of the video (None in "video"
            mode).
        thumbnail: Image of its tile (animated WebP).
        fps: Frame rate of the video (needed for a folder of frames).
        stride, num_frames, seed: Its settings.
    """

    id: str
    title: str
    mode: str
    video: str
    asset: str | None
    thumbnail: str
    fps: float | None = None
    stride: int = 1
    num_frames: int = 46
    seed: int = DEFAULT_SEED


def load_examples(folder: str) -> list[Example]:
    """The examples listed in ``folder/examples.json`` (none if it is missing), with
    their files as absolute paths."""
    path = os.path.join(folder, "examples.json")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        entries = json.load(f)
    examples = []
    for entry in entries:
        for key in ("video", "asset", "thumbnail"):
            if entry.get(key):
                entry[key] = os.path.join(folder, entry["id"], entry[key])
        examples.append(Example(**entry))
    return examples


@dataclass
class VideoInfo:
    """Frame count and rate of a video (rate None for a folder of frames)."""

    num_frames: int
    fps: float | None


def probe_video(path: str) -> VideoInfo:
    """Frame count and rate of a video file or folder of frames. Raises a
    ``ValueError`` if it cannot be read."""
    if os.path.isdir(path):
        names = [n for n in os.listdir(path) if n.lower().endswith(FRAME_EXTENSIONS)]
        return VideoInfo(len(names), None)
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise ValueError("This video cannot be read: try an MP4 (H.264) file")
    info = VideoInfo(
        int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        capture.get(cv2.CAP_PROP_FPS) or None,
    )
    capture.release()
    return info


def check_mesh(path: str) -> int:
    """Vertex count of a mesh file, after checking that ActionMeshV2 can animate it.
    Raises a ``ValueError`` with the fix otherwise."""
    if not path.lower().endswith(ASSET_EXTENSIONS):
        raise ValueError("The mesh must be a GLB or OBJ file")
    if path.lower().endswith(".glb"):
        with open(path, "rb") as f:
            check_glb(f.read())
    mesh = trimesh.load(path, force="mesh", process=False)
    num_vertices = len(mesh.vertices)
    if num_vertices == 0:
        raise ValueError("The mesh has no vertices")
    if num_vertices > MAX_VERTICES:
        raise ValueError(
            f"The mesh has {num_vertices:,} vertices: the demo takes up to "
            f"{MAX_VERTICES:,} (decimate it first)"
        )
    return num_vertices


def needs_background_removal(video: str) -> bool:
    """Whether the subject must be segmented by RMBG-1.4: the first frame has no valid
    alpha mask (the criterion of the code's ``BackgroundRemover``)."""
    frame = load_frames(video, 0, 1, 1)[0]
    return not has_valid_alpha(frame)
