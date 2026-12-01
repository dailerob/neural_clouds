"""Diagnose the rectangular artifacts on the cloud's underside: path tracer vs neural vs inputs."""
import os, sys
import numpy as np
from numba import cuda
from render import *
import common

scene = Scene()
W_dev = cuda.to_device(common.load_weights())
cam, tgt = orbit_camera(1500, -40, 20, target=(0, 0, 0))
sun = sun_dir(17, 212)
S = 640
D = os.path.join(OUT, "diag")
ch, dirs = neural(scene, W_dev, cam, tgt, sun, S, S, fov=50, step_scale=0.5)
rf, _ = reference(scene, cam, tgt, sun, S, S, int(os.environ.get("SPP", 1024)), fov=50)
p1 = save(compose(rf, dirs, sun), S, S, "diag/below_reference.png"); label(p1, "path traced")
p2 = save(compose(ch, dirs, sun), S, S, "diag/below_neural.png"); label(p2, "neural")
hstack([p1, p2], os.path.join(D, "below_compare.png"))
# per-output and per-input views from below
panels = []
a = np.maximum(1 - ch[:, 3], 1e-6)
for k, (nm, lo, hi) in enumerate([("y sun", 0, 0.15), ("y sky", 0.2, 0.75), ("y ground", 0.2, 0.75)]):
    p = save(debug_image(ch, dirs, sun, lo, hi, value=ch[:, k] / a), S, S, f"diag/_o{k}.png", already_srgb=True)
    label(p, nm); panels.append(p)
for k in range(12):
    c2, _ = neural(scene, W_dev, cam, tgt, sun, S, S, fov=50, dbg=k)
    al = 1 - c2[:, 3]
    v = c2[:, 4] / np.maximum(al, 1e-6)
    m = al > 0.5
    lo, hi = np.percentile(v[m], 1), np.percentile(v[m], 99)
    p = save(debug_image(c2, dirs, sun, lo, hi), S, S, f"diag/_i{k:02d}.png", already_srgb=True)
    label(p, f"input [{k}]", f"{lo:.3f} .. {hi:.3f}"); panels.append(p)
grid(panels, 5, os.path.join(D, "below_channels.png"))
for p in panels: os.remove(p)
print("ok")
