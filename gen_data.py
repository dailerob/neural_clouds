"""Generate training data: camera-like rays -> first collision -> 13 inputs + path-traced (sun, sky, ground).

Points are chosen "the way a camera does" (article): send a ray in, train where it first collides.
"""
import sys
import time
import numpy as np
from numba import cuda
from numba.cuda.random import create_xoroshiro128p_states

import cloud
import kernels as K
from common import *


# march toward the sun (input 14 and the exact first bounce): 48 thin samples out to 1536 m
SUN_MARCH = {"sun_march": "thin", "sun_march_n": int(os.environ.get("SUN_MARCH_N", 48)),
             "sun_march_m": int(os.environ.get("SUN_MARCH_M", 1536)),
             "gate_gap_m": float(os.environ.get("GATE_GAP_M", 60))}   # air gap that makes cloud "external"


def random_rays(n, rng):
    # camera on a sphere around the cloud, from well below (to see the flat base) to well above
    el = rng.uniform(-55, 60, n)
    az = rng.uniform(0, 360, n)
    dist = rng.uniform(1500, 3000, n)
    e, a = np.radians(el), np.radians(az)
    center = np.array([0, 260, 0])
    cam = center + dist[:, None] * np.stack([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)], 1)
    aim = center + rng.uniform(-1, 1, (n, 3)) * np.array([650, 320, 450])
    d = aim - cam
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    # sun: anywhere on the upper hemisphere from just above the horizon to high noon
    se = np.radians(rng.uniform(2, 75, n))
    sa = np.radians(rng.uniform(0, 360, n))
    sun = np.stack([np.cos(se) * np.sin(sa), np.sin(se), np.cos(se) * np.cos(sa)], 1)
    return cam.astype(np.float32), d.astype(np.float32), sun.astype(np.float32)


def generate(scene, n, npaths, seed, maxb=4000, batch=65536, ray_fn=None, verbose=True):
    """ray_fn(m, rng) -> (cam, dirs, suns); defaults to random_rays around the cumulus."""
    ray_fn = ray_fn or random_rays
    rng = np.random.default_rng(seed)
    P = scene.params(sun_march=SUN_MARCH)
    Xs, Ys = [], []
    t0 = time.time()
    for b in range(0, n, batch):
        m = min(batch, n - b)
        cam, d, sun = ray_fn(m, rng)
        states = create_xoroshiro128p_states(m, seed=seed * 1000003 + b)
        X = cuda.device_array((m, K.NIN_MAX), np.float32)   # 13 inputs + optical depth to the sun
        Y = cuda.device_array((m, 4), np.float32)   # sun multi, sky, ground, sun single
        ok = cuda.device_array(m, np.int32)
        launch(K.k_training_samples, m, scene.vol, scene.O, scene.D, P, scene.R, states,
               cuda.to_device(cam), cuda.to_device(d), cuda.to_device(sun), npaths, maxb, X, Y, ok, tpb=64)
        okh = ok.copy_to_host().astype(bool)
        Xs.append(X.copy_to_host()[okh])
        Ys.append(Y.copy_to_host()[okh])
        if verbose:
            print(f"  batch {b // batch}: {okh.sum()}/{m} hits, {time.time() - t0:.1f}s", flush=True)
    return np.concatenate(Xs), np.concatenate(Ys)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400000
    npaths = int(sys.argv[2]) if len(sys.argv) > 2 else 128
    scene = Scene()
    X, Y = generate(scene, n, npaths, seed=1)
    np.savez(os.path.join(OUT, "train_data.npz"), X=X, Y=Y, sun_march_n=SUN_MARCH["sun_march_n"],
             sun_march_m=SUN_MARCH["sun_march_m"], gate_gap_m=SUN_MARCH["gate_gap_m"])
    print("saved", X.shape, "Y mean", Y.mean(0), "Y max", Y.max(0))
