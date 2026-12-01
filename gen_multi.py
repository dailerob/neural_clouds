"""Training data across many scenes: the original cumulus plus random scenes with detached pieces
(scenes.py). Same per-sample format as gen_data.py; scene index stored per sample.

python gen_multi.py [n-random-scenes] [rays-per-scene] [cumulus-rays] [paths]
"""
import json
import os
import sys
import time
import numpy as np
from numba import cuda

import cloud
from common import OUT, Scene
from gen_data import generate, SUN_MARCH
from scenes import random_scene, make_ray_fn

n_scenes = int(sys.argv[1]) if len(sys.argv) > 1 else 40
per_scene = int(sys.argv[2]) if len(sys.argv) > 2 else 22000
n_cumulus = int(sys.argv[3]) if len(sys.argv) > 3 else 120000
npaths = int(sys.argv[4]) if len(sys.argv) > 4 else 1024

rng = np.random.default_rng(int(os.environ.get("SCENE_SEED", 2026)))
Xs, Ys, ids, saved = [], [], [], []
t0 = time.time()
X, Y = generate(Scene(cloud.SHAPE), n_cumulus, npaths, seed=1, verbose=False)
Xs.append(X); Ys.append(Y); ids.append(np.zeros(len(X), np.int16))
saved.append({"name": "cumulus"})
print(f"cumulus: {len(X)} samples  ({time.time() - t0:.0f} s)", flush=True)
for i in range(n_scenes):
    S, comps = random_scene(rng)
    sc = Scene(S)
    X, Y = generate(sc, per_scene, npaths, seed=1000 + i, ray_fn=make_ray_fn(comps), verbose=False)
    del sc
    Xs.append(X); Ys.append(Y); ids.append(np.full(len(X), i + 1, np.int16))
    saved.append({"name": f"scene{i}", "pieces": [e[0] for e in S["extras"]], "shape": cloud.shape_to_json(S)})
    print(f"scene {i:2d}: {len(S['main_lobes'])} lobes, pieces {[e[0] for e in S['extras']]}, {len(X)} samples "
          f"({time.time() - t0:.0f} s)", flush=True)
X, Y, ids = np.concatenate(Xs), np.concatenate(Ys), np.concatenate(ids)
np.savez(os.path.join(OUT, "train_data.npz"), X=X, Y=Y, scene=ids, sun_march_n=SUN_MARCH["sun_march_n"],
         sun_march_m=SUN_MARCH["sun_march_m"], gate_gap_m=SUN_MARCH["gate_gap_m"])
os.makedirs(os.path.join(OUT, "diag"), exist_ok=True)
json.dump(saved, open(os.path.join(OUT, "diag", "train_scenes.json"), "w"))
E = X[:, 14]
print(f"saved {X.shape}; tau_ext > 0 on {100 * (E > 0).mean():.1f}% of samples (cumulus-only data: 4.0%); "
      f"total {time.time() - t0:.0f} s")
