"""Render a cloud the network never saw (cloud.TOWER) with the current weights, against the path tracer.

python try_new_cloud.py [shape-name | shape.json | vdb:<name>]      -> out/<shape>/
(vdb:<name> = a grid converted from OpenVDB by vdb_convert.py)
"""
import os
import sys
import numpy as np
from numba import cuda

import cloud
from common import OUT, Scene, sun_dir, orbit_camera, compose, save
import common
from render import neural, reference, energy, label, hstack, sweep_sun
from render_solid import render_solid

arg = sys.argv[1] if len(sys.argv) > 1 else "tower"
if arg.endswith(".json"):          # a shape copied out of the viewer's editor
    import json
    with open(arg) as f:
        cloud.SHAPES[os.path.splitext(os.path.basename(arg))[0]] = cloud.shape_from_json(json.load(f))
    arg = os.path.splitext(os.path.basename(arg))[0]
name = arg.replace("vdb:", "vdb_")
spp = int(os.environ.get("SPP", 512))
D = os.path.join(OUT, name)
os.makedirs(D, exist_ok=True)

scene = Scene(volume=arg[4:]) if arg.startswith("vdb:") else Scene(cloud.SHAPES[name])
W_dev = cuda.to_device(common.load_weights())
tgt = (0, 340, 0)

# solid shape
sun = sun_dir(30, -55)
for tag, el, az in [("front", 6, 0), ("side", 6, 90), ("top", 60, 20)]:
    cp, tg = orbit_camera(2000, el, az, target=tgt)
    render_solid(scene, cp, tg, sun, 960, 540, name=f"{name}/solid_{tag}.png")

# path traced vs neural (weights trained on the cumulus only)
views = [("hero", orbit_camera(1900, 2, 0, target=tgt), sun_dir(17, 212), 42),
         ("front", orbit_camera(2600, 4, 0, target=tgt), sweep_sun(0), 34),
         ("side", orbit_camera(2600, 4, 0, target=tgt), sweep_sun(90), 34),
         ("back", orbit_camera(2600, 4, 0, target=tgt), sweep_sun(180), 34),
         ("below", orbit_camera(1500, -40, 20, target=(0, 0, 0)), sun_dir(17, 212), 50)]
rows = []
for tag, (cp, tg), sun, fov in views:
    S = 512
    ch, dirs = neural(scene, W_dev, cp, tg, sun, S, S, fov=fov)
    rf, _ = reference(scene, cp, tg, sun, S, S, spp, fov=fov)
    e, r, n = energy(ch, rf)
    p1 = save(compose(rf, dirs, sun), S, S, f"{name}/{tag}_reference.png")
    p2 = save(compose(ch, dirs, sun), S, S, f"{name}/{tag}_neural.png")
    label(p1, "path traced", f"{spp} spp")
    label(p2, "neural (trained on the other cloud)", f"energy {e:.3f}, rmse {r:.3f}")
    hstack([p1, p2], os.path.join(D, f"compare_{tag}.png"))
    for p in (p1, p2):
        os.remove(p)
    rows.append((tag, e, r))
    print(f"{tag:6s} energy neural/ref {e:.3f}   rmse {r:.4f}", flush=True)

with open(os.path.join(D, "scores.txt"), "w") as f:
    f.write(f"{name}: neural (weights trained on cumulus only) vs path traced, {spp} spp\n")
    for tag, e, r in rows:
        f.write(f"{tag:6s}  energy {e:.3f}  rmse {r:.4f}\n")
