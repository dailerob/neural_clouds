"""Single scatter only: the sun march's exp(-tau) against exact transmittance (ratio tracking), per view
and per march reach. Isolates the march's error from the network's."""
import os, sys
import numpy as np
from numba import cuda
import cloud
import common
from common import OUT, Scene, sun_dir, orbit_camera
from render import neural, sweep_sun

scene = Scene(cloud.SHAPE)
W_dev = cuda.to_device(common.load_weights())
VIEWS = {"backlit rim view": (orbit_camera(1450, -6, 287, target=(-60, 300, 0)), sun_dir(8, 116), 42),
         "sun 180 deg": (orbit_camera(2700, 4, 0), sweep_sun(180), 34),
         "sun 90 deg": (orbit_camera(2700, 4, 0), sweep_sun(90), 34),
         "hero": (orbit_camera(1750, 2, 0, target=(-60, 300, 0)), sun_dir(17, 212), 42)}
for name, ((cp, tg), sun, fov) in VIEWS.items():
    ex, _ = neural(scene, W_dev, cp, tg, sun, 300, 260, fov=fov, dbg=16)
    a = 1 - ex[:, 3]; m = a > 0.5
    exact = ex[:, 4][m].sum()
    out = [f"{name:22s} exact {exact:9.2f}"]
    for label, sm in (("old 384 m", {}), ("thin 48", {"sun_march": "thin", "sun_march_n": 48, "sun_march_m": 1536})):
        common.net_meta = (lambda sm=sm: dict({"inputs": 14, "single_scatter": "march"}, **sm))
        ch, _ = neural(scene, W_dev, cp, tg, sun, 300, 260, fov=fov, dbg=14)
        est = ch[:, 4][m]
        rm = np.sqrt(((est - ex[:, 4][m]) ** 2).mean())
        out.append(f"{label}: ratio {est.sum() / exact:.3f} rmse {rm:.4f}")
    print("   ".join(out))
