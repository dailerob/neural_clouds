"""Quick scorecard for the current weights: sun sweep at key angles (cumulus), tower into-sun, rim profile."""
import os, subprocess, sys
import numpy as np
from numba import cuda
import cloud
from common import OUT, Scene, sun_dir, orbit_camera
import common
from render import neural, reference, energy, sweep_sun

scene = Scene(cloud.SHAPES["cumulus"])
W_dev = cuda.to_device(common.load_weights())
cam, tgt = orbit_camera(2700, 4, 0)
for th in (0, 90, 150, 165, 180):
    sun = sweep_sun(th)
    ch, _ = neural(scene, W_dev, cam, tgt, sun, 256, 256, fov=34)
    rf, _ = reference(scene, cam, tgt, sun, 256, 256, 512, fov=34)
    e, r, n = energy(ch, rf)
    print(f"cumulus sun {th:3d}: energy {e:.3f} rmse {r:.4f}")
tw = Scene(cloud.SHAPES["tower"])
cam, tgt = orbit_camera(1400, -8, 296, target=(0, 300, 0)); sun = sun_dir(19, 116)
ch, _ = neural(tw, W_dev, cam, tgt, sun, 320, 270, fov=50, step_scale=1.6)
rf, _ = reference(tw, cam, tgt, sun, 320, 270, 1024, fov=50)
e, r, n = energy(ch, rf)
print(f"tower into-sun:  energy {e:.3f} rmse {r:.4f}")
