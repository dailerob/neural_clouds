"""A/B the 13-input and 14-input (plus optical depth to the sun) networks on the same path-traced references.

References are traced once and cached in out/diag/tau/refs_<spp>.npz. Usage: python eval_inputs.py
VARIANTS="label=name,..." picks the networks: out/diag/tau/<name>.npy (train.py with SAVE_AS=name), else
out/<name>.npy or weights/<name>.npy. The default scores the current network.
"""
import json
import os
import numpy as np
from numba import cuda

import cloud
import common
from common import OUT, Scene, sun_dir, orbit_camera
from render import neural, reference, energy, sweep_sun

D = os.path.join(OUT, "diag", "tau")
VARIANTS = {k: v for k, v in [a.split("=") for a in os.environ.get(
    "VARIANTS", "current=weights").split(",")]}
SPP = int(os.environ.get("SPP", 1024))

edited = cloud.shape_from_json(json.load(open(os.path.join(common.ROOT, "shapes", "sculpted.json"))))   # a viewer sculpt
from diagnose_wall import wall_scene
SCENES = {"cumulus": cloud.SHAPE, "tower": cloud.TOWER, "edited": edited, "wall": wall_scene()}
VIEWS = []   # (name, scene, camera, target, sun, fov, W, H)
cam, tgt = orbit_camera(2700, 4, 0)
for th in (0, 90, 150, 165, 180):
    VIEWS.append((f"cumulus sun {th:3d} deg", "cumulus", cam, tgt, sweep_sun(th), 34, 256, 256))
VIEWS.append(("cumulus backlit rim view", "cumulus", *orbit_camera(1450, -6, 287, target=(-60, 300, 0)), sun_dir(8, 116), 42, 360, 310))
for nm in ("tower", "edited"):
    t = (0, 340, 0)
    VIEWS.append((f"{nm} hero", nm, *orbit_camera(1900, 2, 0, target=t), sun_dir(17, 212), 42, 320, 320))
    VIEWS.append((f"{nm} backlit", nm, *orbit_camera(2600, 4, 0, target=t), sweep_sun(180), 34, 320, 320))
VIEWS.append(("tower into-sun view", "tower", *orbit_camera(1400, -8, 296, target=(0, 300, 0)), sun_dir(19, 116), 50, 320, 270))
for az in (98, 304):   # wall case: a wall behind the cumulus, sun 2 degrees up shining through the cumulus
    VIEWS.append((f"wall case az {az}", "wall", *orbit_camera(1900, 3, az, target=(120, 280, 120)), sun_dir(2, 201), 50, 320, 240))

os.makedirs(D, exist_ok=True)
scenes = {k: Scene(S) for k, S in SCENES.items()}
ref_path = os.path.join(D, f"refs_{SPP}.npz")
refs = dict(np.load(ref_path)) if os.path.exists(ref_path) else {}
for name, sc, cp, tg, sun, fov, W, H in VIEWS:
    if name not in refs:
        refs[name], _ = reference(scenes[sc], cp, tg, sun, W, H, SPP, fov=fov)
np.savez(ref_path, **refs)

rows = {}
for vname, wfile in VARIANTS.items():
    base = os.path.join(D, wfile) if os.path.exists(os.path.join(D, wfile + ".npy")) else common.weights_base(wfile)
    W_dev = cuda.to_device(np.load(base + ".npy").astype(np.float32))
    meta = json.load(open(base + "_meta.json"))
    common.net_meta = lambda m=meta: m          # Scene.params reads the inputs count from here
    for name, sc, cp, tg, sun, fov, W, H in VIEWS:
        ch, _ = neural(scenes[sc], W_dev, cp, tg, sun, W, H, fov=fov)
        rows.setdefault(name, {})[vname] = energy(ch, refs[name])[:2]

names = list(VARIANTS)
lines = [f"{'view':32s}" + "".join(f"  {n[:9]:>9s} energy  rmse" for n in names)]
for name, r in rows.items():
    lines.append(f"{name:32s}" + "".join(f"  {r[n][0]:16.3f}  {r[n][1]:.4f}" for n in names))
txt = "\n".join(lines)
print(txt)
open(os.path.join(D, "scores.txt"), "w").write(f"neural / path traced ({SPP} spp)\n" + txt + "\n")
