"""Shared setup: bake the cloud, upload to the GPU, cameras, sky, lighting, tone mapping."""
import math
import os
import numpy as np
import torch
from numba import cuda
from PIL import Image

import cloud
import kernels as K

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "out")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- lighting (linear RGB)
SUN_RGB = np.array([1.00, 0.96, 0.90], np.float32) * 8.0      # sun irradiance
SKY_RGB = np.array([0.30, 0.40, 0.60], np.float32) * 1.0      # upper-hemisphere radiance
GND_RGB = np.array([0.20, 0.20, 0.21], np.float32) * 1.0      # lower hemisphere (bounced ground)
EXPOSURE = 1.1

# descriptor regions this size or larger (48/96/192 m) are read with a cubic B-spline instead of trilinear
BSPLINE_MIN_RADIUS = float(os.environ.get("BSPLINE_MIN_RADIUS", 40.0))


WEIGHTS_DIR = os.path.join(ROOT, "weights")


def weights_base(name="weights"):
    """Path (without extension) of a trained network: out/<name> after training here, else the copy in weights/."""
    b = os.path.join(OUT, name)
    return b if os.path.exists(b + ".npy") else os.path.join(WEIGHTS_DIR, name)


def load_weights(name="weights"):
    return np.load(weights_base(name) + ".npy").astype(np.float32)


def net_meta():
    """How the current weights were trained (<weights>_meta.json); {} for the original 13-input net."""
    import json
    p = weights_base() + "_meta.json"
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return {}


class Scene:
    def __init__(self, shape=cloud.SHAPE, volume=None):
        """volume: name of a grid converted from OpenVDB (out/vdb/<name>.npz) instead of a shape."""
        sdf, dens = cloud.load_volume(volume) if volume else cloud.bake(shape)
        self.sdf_t = sdf
        self.dens_t = dens
        levels = cloud.mip_pyramid(dens)
        flat, offs, dims = cloud.pack_levels(levels)
        self.vol = cuda.to_device(flat)
        self.O = cuda.to_device(offs)
        self.D = cuda.to_device(dims)
        self.dims = dims
        self.sdf = cuda.to_device(sdf.float().contiguous().reshape(-1).cpu().numpy())
        self.R = cuda.to_device(K.RADII)
        self.levels = levels

    def params(self, sun=(0, 1, 0), step_scale=0.5, sun_march=None):
        P = np.zeros(48, np.float32)
        P[0:3] = cloud.ORIGIN
        P[3] = cloud.V0
        P[4] = cloud.SIGMA
        P[5] = cloud.ALBEDO
        P[6] = cloud.G
        P[7:10] = sun
        for k in range(cloud.NLEVELS):
            P[10 + k] = cloud.V0 * 2 ** k
        P[21:24] = np.array(cloud.ORIGIN) + np.array(cloud.DIMS) * cloud.V0
        P[19] = step_scale
        P[20] = cloud.NLEVELS
        P[24] = BSPLINE_MIN_RADIUS
        P[25] = float(os.environ.get("SKIP_M", 0))      # empty-space skip override (diagnostics)

        meta = net_meta()
        if meta.get("single_scatter") == "march":
            P[26] = 1.0
        P[27] = meta.get("inputs", 13)
        # the march toward the sun: what the current weights were trained with, unless overridden
        sm = sun_march or {k: meta[k] for k in ("sun_march", "sun_march_n", "sun_march_m") if k in meta}
        if sm.get("sun_march") == "thin":
            P[28], P[29], P[30] = 2.0, sm["sun_march_n"], sm["sun_march_m"]
        else:
            P[28] = 0.0                                  # older weights: 384 m region march
        gate = meta.get("sun_gate")
        P[31] = {"exp": 1.0, "diffuse": 2.0}.get(gate, 0.0)
        P[32] = meta.get("gate_k", 0.0)
        P[33] = (sun_march or meta).get("gate_gap_m", 15.0)
        return cuda.to_device(P)


def normalize(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def sun_dir(elev_deg, az_deg):
    e, a = math.radians(elev_deg), math.radians(az_deg)
    return np.array([math.cos(e) * math.sin(a), math.sin(e), math.cos(e) * math.cos(a)], np.float32)


def camera(pos, target, fov_deg, W, H):
    pos = np.asarray(pos, np.float32)
    f = normalize(np.asarray(target, np.float32) - pos)
    r = normalize(np.cross(f, np.array([0, 1, 0], np.float32)))
    u = np.cross(r, f)
    th = math.tan(math.radians(fov_deg) / 2)
    xs = (np.arange(W) + 0.5) / W * 2 - 1
    ys = 1 - (np.arange(H) + 0.5) / H * 2
    X, Y = np.meshgrid(xs * th * W / H, ys * th)
    d = f[None, None] + X[..., None] * r + Y[..., None] * u
    return pos, normalize(d).reshape(-1, 3).astype(np.float32)


def orbit_camera(dist, elev_deg, az_deg, target=(0, 260, 0)):
    t = np.asarray(target, np.float32)
    return t + dist * sun_dir(elev_deg, az_deg), t


def background(dirs, sun):
    """Displayed sky (not the lighting model): gradient + sun glow + disk."""
    y = dirs[:, 1:2]
    zen = np.array([0.13, 0.19, 0.32], np.float32)
    hor = np.array([0.25, 0.30, 0.39], np.float32)
    gnd = np.array([0.16, 0.17, 0.20], np.float32)
    up = np.clip(y, 0, 1) ** 0.5
    col = np.where(y >= 0, hor + (zen - hor) * up, hor + (gnd - hor) * np.clip(-y * 4, 0, 1) ** 0.6)
    c = np.clip(dirs @ np.asarray(sun, np.float32), -1, 1)[:, None]
    col = col + SUN_RGB / 8.0 * (0.5 * np.clip(c, 0, 1) ** 48 + 0.08 * np.clip(c, 0, 1) ** 8)
    col = col + SUN_RGB * 4.0 * (c > math.cos(math.radians(0.6)))
    return col.astype(np.float32)


def aces(x):
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0, 1)


def to_srgb(lin):
    lin = np.clip(lin, 0, 1)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)


def tonemap(rgb):
    return to_srgb(aces(rgb * EXPOSURE))


def compose(chan, dirs, sun):
    """chan[:,0:3] = sun/sky/ground scattered, chan[:,3] = background weight (transmittance)."""
    rgb = (chan[:, 0:1] * SUN_RGB + chan[:, 1:2] * SKY_RGB + chan[:, 2:3] * GND_RGB
           + chan[:, 3:4] * background(dirs, sun))
    return rgb


def save(rgb_lin_or_srgb, W, H, name, already_srgb=False):
    img = rgb_lin_or_srgb if already_srgb else tonemap(rgb_lin_or_srgb)
    img = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8).reshape(H, W, 3)
    path = os.path.join(OUT, name)
    Image.fromarray(img).save(path)
    return path


def launch(kernel, n, *args, tpb=128):
    kernel[(n + tpb - 1) // tpb, tpb](*args)
    cuda.synchronize()
