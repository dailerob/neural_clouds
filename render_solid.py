"""Solid (clay) render of the cloud SDF isosurface, to check the shape."""
import sys
import numpy as np
import torch
from numba import cuda
from numba.cuda.random import create_xoroshiro128p_states

import cloud
import kernels as K
from common import *


def sdf_at(scene, pts):
    """Trilinear SDF lookup in torch (for ambient occlusion)."""
    o = torch.tensor(cloud.ORIGIN, device="cuda")
    ext = torch.tensor(cloud.DIMS, device="cuda", dtype=torch.float32) * cloud.V0
    p = torch.as_tensor(pts, device="cuda")
    g = (p - o) / ext * 2 - 1                    # [-1,1] for x,y,z
    # grid_sample wants (N,C,D,H,W) with grid (..., [W,H,D]) = (z,y,x) order reversed
    vol = scene.sdf_t[None, None]                 # (1,1,X,Y,Z): D=X, H=Y, W=Z
    grid = torch.stack([g[:, 2], g[:, 1], g[:, 0]], -1)[None, None, None]
    v = torch.nn.functional.grid_sample(vol, grid, align_corners=False, padding_mode="border")
    return v.reshape(-1).cpu().numpy()


def render_solid(scene, campos, target, sun, W, H, fov=35.0, name="solid.png"):
    pos, dirs = camera(campos, target, fov, W, H)
    P = scene.params(sun)
    out = cuda.device_array((W * H, 5), np.float32)
    launch(K.k_solid, W * H, scene.sdf, *[int(x) for x in cloud.DIMS], P, cuda.to_device(pos),
           cuda.to_device(dirs), out)
    o = out.copy_to_host()
    hit = o[:, 0] > 0
    n = o[:, 1:4]
    pts = (pos[None] + dirs * o[:, 4:5]).astype(np.float32)
    sh = np.ones(W * H, np.float32)
    idx = np.nonzero(hit)[0]
    if len(idx):
        pp = (pts[idx] + n[idx] * 2.0).astype(np.float32)
        so = cuda.device_array(len(idx), np.float32)
        launch(K.k_shadow, len(idx), scene.sdf, *[int(x) for x in cloud.DIMS], P, cuda.to_device(pp), so)
        sh[idx] = so.copy_to_host()
    # ambient occlusion from the SDF along the normal
    ao = np.ones(W * H, np.float32)
    if len(idx):
        acc = np.zeros(len(idx), np.float32)
        for k, h in enumerate([8, 20, 45, 90]):
            d = sdf_at(scene, pts[idx] + n[idx] * h)       # negative outside
            acc += np.clip(h + d, 0, None) / h * 0.5 ** k
        ao[idx] = np.clip(1 - 0.55 * acc, 0, 1)
    sund = np.asarray(sun, np.float32)
    lam = np.clip(n @ sund, 0, 1)
    sky = 0.5 + 0.5 * n[:, 1]
    clay = np.array([0.80, 0.78, 0.75], np.float32)
    col = clay * (lam * sh)[:, None] * SUN_RGB * 0.3 + clay * (sky * ao)[:, None] * SKY_RGB * 0.6 \
        + clay * ((1 - sky) * ao)[:, None] * GND_RGB
    bg = background(dirs, sun)
    rgb = np.where(hit[:, None], col, bg)
    return save(rgb, W, H, name)


if __name__ == "__main__":
    scene = Scene()
    sun = sun_dir(30, -55)
    for name, az in [("solid_front.png", 0), ("solid_side.png", 90), ("solid_top.png", None)]:
        if az is None:
            cp, tg = orbit_camera(2000, 60, 20)
        else:
            cp, tg = orbit_camera(2000, 6, az)
        print(render_solid(scene, cp, tg, sun, 960, 540, name=name))
