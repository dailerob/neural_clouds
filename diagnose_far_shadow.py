"""Do shadows from cloud far up-sun show up? Add a floating ball of cloud (a brush dab) up-sun of the
cumulus, near (shadow lands ~300 m away) or far (~650 m), and compare the shadow it casts in the neural
render and in the path tracer. Shadow = render without the ball minus render with it."""
import copy
import os
import numpy as np
from numba import cuda
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cloud
from common import OUT, Scene, sun_dir, orbit_camera, compose, tonemap, SUN_RGB, SKY_RGB, GND_RGB
import common
from render import neural, reference

D = os.path.join(OUT, "diag")
SPP = int(os.environ.get("SPP", 1024))
sun = sun_dir(15, 90)                       # low sun from +x
cam, tgt = orbit_camera(1900, 22, 0, target=(80, 380, 0))
Wd, Hd, fov = 420, 320, 44
CASES = {"near (~300 m)": (380, 560, 0, 100), "far (~650 m)": (650, 640, 0, 130)}


def lum(ch):
    rgb = ch[:, 0:1] * SUN_RGB + ch[:, 1:2] * SKY_RGB + ch[:, 2:3] * GND_RGB
    return rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)


# WEIGHTS=<name> scores out/diag/tau/<name>.npy (+ _meta.json) instead of the current weights
if os.environ.get("WEIGHTS"):
    import json, common
    _w = os.path.join(OUT, "diag", "tau", os.environ["WEIGHTS"])
    W_dev = cuda.to_device(np.load(_w + ".npy").astype(np.float32))
    _m = json.load(open(_w + "_meta.json")); common.net_meta = lambda: _m
else:
    W_dev = cuda.to_device(common.load_weights())
base = Scene(cloud.SHAPE)
r0, dirs = reference(base, cam, tgt, sun, Wd, Hd, SPP, fov=fov)
n0, _ = neural(base, W_dev, cam, tgt, sun, Wd, Hd, fov=fov)
fig, axes = plt.subplots(len(CASES), 3, figsize=(15, 4.2 * len(CASES)), dpi=100)
for row, (name, ball) in enumerate(CASES.items()):
    S = copy.deepcopy(cloud.SHAPE)
    S["strokes"] = [[(*ball, 1, 30)]]
    sc = Scene(S)
    r1, _ = reference(sc, cam, tgt, sun, Wd, Hd, SPP, fov=fov)
    n1, _ = neural(sc, W_dev, cam, tgt, sun, Wd, Hd, fov=fov)
    # only pixels of the original cloud that the ball does not cover (alpha unchanged)
    m = ((1 - r0[:, 3]) > 0.5) & (np.abs(r1[:, 3] - r0[:, 3]) < 0.02)
    sr = np.where(m, lum(r0) - lum(r1), np.nan)
    sn = np.where(m, lum(n0) - lum(n1), np.nan)
    print(f"{name}: shadow (luminance lost on the cloud) path traced {np.nansum(sr):9.1f}   neural {np.nansum(sn):9.1f}"
          f"   ratio {np.nansum(sn) / max(np.nansum(sr), 1e-6):.2f}")
    img = (tonemap(compose(r1, dirs, sun)).reshape(Hd, Wd, 3)).clip(0, 1)
    axes[row, 0].imshow(img); axes[row, 0].set_title(f"path traced with the ball, {name}")
    vmax = np.nanpercentile(np.abs(sr), 99.5)
    for col, (s, t) in enumerate(((sr, "shadow in path tracer"), (sn, "shadow in neural render")), 1):
        axes[row, col].imshow(s.reshape(Hd, Wd), cmap="magma", vmin=0, vmax=vmax)
        axes[row, col].set_title(t)
    for a in axes[row]:
        a.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(D, "far_shadow.png"))
print("saved out/diag/far_shadow.png")
