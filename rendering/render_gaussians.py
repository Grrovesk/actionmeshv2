# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Video of the 3D Gaussians of an animation, rendered with gsplat on white.

    python rendering/render_gaussians.py --input output/camel/gaussians

Needs gsplat (see the README's installation).
"""

import argparse
import math
import os

import imageio.v2 as imageio
import numpy as np
import torch
from actionmeshv2.representations.base import DEFAULT_FPS
from actionmeshv2.representations.gaussians.gaussians import (
    Gaussians,
    load_ply,
    rasterize,
)
from tqdm import tqdm

FOV = 40.0  # camera field of view, degrees
MIN_OPACITY = 0.1  # Gaussians the camera frames
FRAMING_STRIDE = 16  # one in this many of their centers


def fit_camera(
    points: torch.Tensor, view: torch.Tensor, fov: float, margin: float = 1.1
) -> tuple[torch.Tensor, float]:
    """Target and distance of the closest look-at camera along ``view`` (unit vector
    from the target to the camera; Y up), of field of view ``fov`` degrees, that sees
    every point of (N, 3) ``points``, with ``margin`` around them."""
    right = torch.linalg.cross(torch.tensor([0.0, 1.0, 0.0], device=view.device), view)
    right = right / right.norm()
    up = torch.linalg.cross(view, right)
    x, y, z = points @ right, points @ up, points @ view
    # Centre the image on the points, then step back until all of them fit in it.
    mid = [(c.amax() + c.amin()) / 2 for c in (x, y, z)]
    target = mid[0] * right + mid[1] * up + mid[2] * view
    lateral = torch.maximum((x - mid[0]).abs(), (y - mid[1]).abs())
    distance = (z - mid[2] + lateral * margin / math.tan(math.radians(fov / 2))).amax()
    return target, float(distance)


def render(
    frames: list[Gaussians],
    azimuth: float,
    elevation: float,
    size: int,
    device: str,
) -> np.ndarray:
    """(T, size, size, 3) uint8 frames of animated Gaussians on white, seen from the
    fixed camera that frames all of them most closely.

    Args:
        frames: (T,) the Gaussians of every frame, Y-up.
        azimuth: Camera azimuth, in degrees (0: front view, from +Z).
        elevation: Camera elevation, in degrees.
        size: Image side, in pixels.
        device: Rendering device.
    """
    az, el = math.radians(azimuth), math.radians(elevation)
    view = torch.tensor(
        [math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)],
        device=device,
    )
    points = torch.cat(
        [g.positions[g.opacities >= MIN_OPACITY][::FRAMING_STRIDE] for g in frames]
    )
    target, distance = fit_camera(points.to(device), view, FOV)

    # OpenCV camera (x right, y down, z forward) at target + distance * view.
    forward = -view
    right = torch.linalg.cross(forward, torch.tensor([0.0, 1.0, 0.0], device=device))
    right = right / right.norm()
    rotation = torch.stack([right, torch.linalg.cross(forward, right), forward])
    viewmat = torch.eye(4, device=device)
    viewmat[:3, :3] = rotation
    viewmat[:3, 3] = -rotation @ (target + distance * view)
    focal = size / 2 / math.tan(math.radians(FOV) / 2)
    intrinsics = torch.tensor(
        [[focal, 0.0, size / 2], [0.0, focal, size / 2], [0.0, 0.0, 1.0]], device=device
    )

    images = []
    for gaussians in tqdm(frames, desc="Rendering", unit="frame"):
        colors, alphas = rasterize(
            gaussians.to(device), viewmat[None], intrinsics[None], size
        )
        image = (colors[0] + 1 - alphas[0]).clamp(0, 1)  # premultiplied, on white
        images.append((image * 255).round().byte().cpu().numpy())
    return np.stack(images)


def _parser() -> argparse.ArgumentParser:
    """The command-line options."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Folder of PLY files, one per frame (gaussians/ written by ActionMeshV2)",
    )
    parser.add_argument(
        "--output", help="Output video (default: render.mp4 next to --input)"
    )
    parser.add_argument(
        "--azimuth",
        type=float,
        default=0.0,
        help="Degrees around the up axis (0: front)",
    )
    parser.add_argument(
        "--elevation", type=float, default=10.0, help="Degrees above the horizon"
    )
    parser.add_argument("--size", type=int, default=512, help="Video width and height")
    parser.add_argument(
        "--fps",
        type=float,
        default=DEFAULT_FPS,
        help="Playback rate: the video's (default: %(default)g)",
    )
    parser.add_argument("--device", default="cuda", help="e.g. cuda, cuda:1")
    return parser


def _frame_paths(folder: str) -> list[str]:
    """The PLY files of a folder in frame order (``frame_999.ply`` before
    ``frame_1000.ply``)."""
    names = [name for name in os.listdir(folder) if name.endswith(".ply")]
    names.sort(key=lambda name: (len(name), name))
    return [os.path.join(folder, name) for name in names]


def main() -> None:
    args = _parser().parse_args()
    output = args.output or os.path.join(
        os.path.dirname(os.path.abspath(args.input)), "render.mp4"
    )
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)

    frames = [load_ply(path) for path in _frame_paths(args.input)]
    images = render(frames, args.azimuth, args.elevation, args.size, args.device)
    imageio.mimwrite(output, list(images), "FFMPEG", fps=args.fps, quality=8)
    print(f"Wrote {output} ({len(images)} frames at {args.fps:g} fps)")


if __name__ == "__main__":
    main()
