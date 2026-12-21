# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Preview video of an animation with PyTorch3D: the geometry in mint clay, no
textures.

    python rendering/render_mesh_pytorch3d.py --input output/kangaroo/animated.glb

Needs PyTorch3D (https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md).
For textured renders, see ``render_mesh_blender.py``.
"""

import argparse
import math
import os

import imageio.v2 as imageio
import numpy as np
import torch
from actionmeshv2.representations.mesh.export import load_animated_glb
from pytorch3d.renderer import (
    BlendParams,
    DirectionalLights,
    FoVPerspectiveCameras,
    HardPhongShader,
    look_at_view_transform,
    MeshRasterizer,
    MeshRenderer,
    RasterizationSettings,
    TexturesVertex,
)
from pytorch3d.structures import Meshes
from tqdm import tqdm

CLAY_COLOR = (76, 156, 128)  # mint, sRGB (as render_mesh_blender.py)
FOV = 40.0  # camera field of view, degrees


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


@torch.no_grad()
def render(
    vertices: np.ndarray,
    faces: np.ndarray,
    azimuth: float,
    elevation: float,
    size: int,
    device: str,
) -> np.ndarray:
    """(T, size, size, 3) uint8 frames of an animation, seen from the fixed camera that
    frames all of it most closely.

    Args:
        vertices: (T, V, 3) vertices at every frame.
        faces: (F, 3) faces.
        azimuth: Camera azimuth, in degrees (0: front view, from +Z).
        elevation: Camera elevation, in degrees.
        size: Image side, in pixels.
        device: Rendering device.
    """
    vertices = torch.as_tensor(vertices, dtype=torch.float32, device=device)
    faces = torch.as_tensor(faces, dtype=torch.int64, device=device)
    az, el = math.radians(azimuth), math.radians(elevation)
    view = torch.tensor(
        [math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)],
        device=device,
    )
    target, distance = fit_camera(vertices.reshape(-1, 3), view, FOV)
    R, T = look_at_view_transform(
        eye=(target + distance * view)[None], at=target[None], device=device
    )
    cameras = FoVPerspectiveCameras(
        R=R, T=T, fov=FOV, znear=0.01 * distance, zfar=10 * distance, device=device
    )
    # Key light from above the camera, on its left.
    right = torch.linalg.cross(torch.tensor([0.0, 1.0, 0.0], device=device), view)
    direction = view + torch.tensor([0.0, 0.8, 0.0], device=device)
    direction = direction - 0.5 * right / right.norm()
    lights = DirectionalLights(
        direction=direction[None],
        ambient_color=((0.6, 0.6, 0.6),),
        diffuse_color=((0.5, 0.5, 0.5),),
        specular_color=((0.1, 0.1, 0.1),),
        device=device,
    )
    renderer = MeshRenderer(
        MeshRasterizer(cameras, RasterizationSettings(image_size=size)),
        HardPhongShader(
            device,
            cameras,
            lights,
            blend_params=BlendParams(background_color=(1.0, 1.0, 1.0)),
        ),
    )
    color = torch.tensor(CLAY_COLOR, device=device) / 255
    frames = []
    progress = tqdm(total=len(vertices), desc="Rendering", unit="frame")
    for chunk in vertices.split(16):
        colors = [color.expand_as(v) for v in chunk]
        meshes = Meshes(list(chunk), [faces] * len(chunk), TexturesVertex(colors))
        images = renderer(meshes)[..., :3].clamp(0, 1)
        frames.append((images * 255).round().byte().cpu().numpy())
        progress.update(len(chunk))
    progress.close()
    return np.concatenate(frames)


def _parser() -> argparse.ArgumentParser:
    """The command-line options."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--input",
        required=True,
        help="animated.glb written by ActionMeshV2",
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
    parser.add_argument("--device", default="cuda", help="e.g. cuda, cuda:1")
    return parser


def main() -> None:
    args = _parser().parse_args()
    output = args.output or os.path.join(
        os.path.dirname(os.path.abspath(args.input)), "render.mp4"
    )
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)

    with open(args.input, "rb") as f:
        glb = f.read()
    vertices, faces, fps = load_animated_glb(glb)
    frames = render(
        vertices, faces, args.azimuth, args.elevation, args.size, args.device
    )
    imageio.mimwrite(output, list(frames), "FFMPEG", fps=fps, quality=8)
    print(f"Wrote {output} ({len(frames)} frames at {fps:g} fps)")


if __name__ == "__main__":
    main()
