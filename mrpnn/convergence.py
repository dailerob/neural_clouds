"""MRPNN error vs number of accumulated frames (it is stochastic: one scattering point and one transmittance
sample per pixel per frame), against our deterministic single pass. Also times the per-shape preprocessing."""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_mrpnn as C
from compare_mrpnn import *
import torch

refs = dict(np.load(os.path.join(OUT, "diag", "tau", f"refs_{REF_SPP}.npz")))
res = {}
scenes = {}
for name, sc, cp, tg, sun, fov, W, H in VIEWS:
    if name not in ("cumulus sun   0 deg", "cumulus backlit rim view", "tower into-sun view", "wall case az 98"):
        continue
    scenes.setdefault(sc, Scene(SCENES[sc]))
    vol = export_volume(sc, scenes[sc])
    _, dirs = camera(cp, tg, fov, W, H)
    row = {}
    for spp in (1, 4, 16, 64, 256, 1024):
        img, t = run_mrpnn(vol, cp, dirs, W, H, sun, spp, tag="c")
        row[spp] = metrics(img, refs[name])["rel"]
    res[name] = dict(rel=row, volume_update_ms=t.get("volume_update_ms"))
    print(name, {k: round(v, 3) for k, v in row.items()}, "volume update", t.get("volume_update_ms"), "ms", flush=True)
# our per-shape cost: bake SDF + density + mips on the GPU (Python path; the viewer bakes in WebGL)
torch.cuda.synchronize(); t0 = time.perf_counter(); Scene(SCENES["tower"]); torch.cuda.synchronize()
res["ours_scene_build_ms"] = (time.perf_counter() - t0) * 1000
print("ours scene build (bake + mips + upload)", round(res["ours_scene_build_ms"]), "ms")
json.dump(res, open(os.path.join(D, "convergence.json"), "w"), indent=1)
