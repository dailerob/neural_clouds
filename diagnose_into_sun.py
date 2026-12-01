"""Diagnose artifacts when looking toward the sun (a viewer view: sun az 116, el 19, 177 deg from view)."""
import os, sys
import numpy as np
from numba import cuda
import cloud
from common import OUT, Scene, sun_dir, orbit_camera, compose, save
import common
from render import neural, reference, energy, label, grid, debug_image

name = sys.argv[1] if len(sys.argv) > 1 else "tower"
scene = Scene(cloud.SHAPES[name])
W_dev = cuda.to_device(common.load_weights())
D = os.path.join(OUT, "diag"); os.makedirs(D, exist_ok=True)
cam, tgt = orbit_camera(1400, -8, 296, target=(0, 300, 0))
sun = sun_dir(19, 116)
Wd, Hd, fov = 640, 540, 50
panels = []
rf, dirs = reference(scene, cam, tgt, sun, Wd, Hd, int(os.environ.get("SPP", 1024)), fov=fov)
p = save(compose(rf, dirs, sun), Wd, Hd, f"diag/_ref.png"); label(p, "path traced"); panels.append(p)
for tag, step_scale, skip in [("viewer settings: step 5 m, skip 25 m", 1.6, 0),
                              ("step 5 m, no skip", 1.6, -1),
                              ("step 1.6 m, skip 25 m", 0.5, 0),
                              ("step 1.6 m, no skip", 0.5, -1)]:
    os.environ["SKIP_M"] = str(skip)
    ch, _ = neural(scene, W_dev, cam, tgt, sun, Wd, Hd, fov=fov, step_scale=step_scale)
    e, r, n = energy(ch, rf)
    p = save(compose(ch, dirs, sun), Wd, Hd, f"diag/_{len(panels)}.png"); label(p, tag, f"energy {e:.3f} rmse {r:.3f}")
    panels.append(p)
    print(f"{tag:40s} energy {e:.3f} rmse {r:.4f}")
    if len(panels) == 2:
        a = np.maximum(1 - ch[:, 3], 1e-6)
        sunv = ch[:, 0] / a
        print("  sun output per pixel: p50 %.3f p99 %.3f max %.3f (clamp 5.30)" % tuple(np.percentile(sunv[a > 0.5], [50, 99]).tolist() + [sunv[a > 0.5].max()]))
        pv = save(debug_image(ch, dirs, sun, 0, np.percentile(sunv[a > 0.5], 99.5), value=sunv), Wd, Hd, "diag/_sun.png", already_srgb=True)
        label(pv, "network sun output (viewer settings)")
        extra = pv
os.environ["SKIP_M"] = "0"
panels.append(extra)
grid(panels, 3, os.path.join(D, f"into_sun_{name}.png"))
for p in panels: os.remove(p)
