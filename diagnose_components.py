"""Per-component (sun / sky / ground) comparison: path tracer's own split vs the network's three outputs."""
import os, sys
import numpy as np
from numba import cuda
import cloud
from common import OUT, Scene, sun_dir, orbit_camera, compose, save
import common
from render import neural, reference, label, grid, debug_image

name = sys.argv[1] if len(sys.argv) > 1 else "tower"
el = float(sys.argv[2]) if len(sys.argv) > 2 else -12
scene = Scene(cloud.SHAPES[name])
W_dev = cuda.to_device(common.load_weights())
cam, tgt = orbit_camera(1300, el, 296, target=(0, 300, 0))
sun = sun_dir(19, 116)
Wd, Hd, fov = 560, 480, 55
rf, dirs = reference(scene, cam, tgt, sun, Wd, Hd, int(os.environ.get("SPP", 2048)), fov=fov)
ch, _ = neural(scene, W_dev, cam, tgt, sun, Wd, Hd, fov=fov, step_scale=1.6)
ar = np.maximum(1 - rf[:, 3], 1e-6)   # path tracer alpha = 1 - P(primary escape)
an = np.maximum(1 - ch[:, 3], 1e-6)
panels = []
p = save(compose(rf, dirs, sun), Wd, Hd, "diag/_a.png"); label(p, "path traced"); panels.append(p)
p = save(compose(ch, dirs, sun), Wd, Hd, "diag/_b.png"); label(p, "neural"); panels.append(p)
for k, (nm, hi) in enumerate([("sun", 0.3), ("sky", 0.8), ("ground", 0.8)]):
    vr, vn = rf[:, k] / ar, ch[:, k] / an
    m = (ar > 0.9) & (an > 0.9)
    print(f"{nm:6s} mean over cloud: path traced {vr[m].mean():.3f}  neural {vn[m].mean():.3f}")
    p = save(debug_image(rf, dirs, sun, 0, hi, value=vr), Wd, Hd, f"diag/_r{k}.png", already_srgb=True); label(p, f"{nm}: path traced"); panels.append(p)
    p = save(debug_image(ch, dirs, sun, 0, hi, value=vn), Wd, Hd, f"diag/_n{k}.png", already_srgb=True); label(p, f"{nm}: neural"); panels.append(p)
grid(panels, 2, os.path.join(OUT, "diag", f"components_{name}.png"))
for p in panels: os.remove(p)
