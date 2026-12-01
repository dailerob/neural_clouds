"""Compare MRPNN (Hu et al. 2023) with our network on the same clouds, cameras and sun, against our path tracer.

MRPNN predicts sunlight only (no sky or ground light), so the comparison is on the sun channel: single plus
multiple scattering of the sun, black environment.

Unit mapping (their renderer works in a unit box [-0.5, 0.5]^3, extinction = alpha * value):
  * a 1600 m cube centred at (0, 375, 0) m with 512^3 voxels of 3.125 m: exactly our mip-0 voxels, cropped
    from x and padded in y (empty air)
  * our extinction 0.08/m * density -> 128 * density per box length -> value 64 * density, alpha 2
    (their training clouds are 0..64 voxel values with alpha 0.5..40, so this is in range)
  * their phase function is HG without the 1/pi, so their radiance is pi times ours: divided out here
    (checked by running their own path tracer, below)

python mrpnn/compare_mrpnn.py            (MRP_SPP=1024 frames per view by default)
"""
import json
import math
import os
import subprocess
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from numba import cuda
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cloud
import kernels as K
from common import OUT, Scene, sun_dir, orbit_camera, camera, tonemap, launch, SUN_RGB
import common
from numba.cuda.random import create_xoroshiro128p_states
from render import sweep_sun
from diagnose_wall import wall_scene

D = os.path.join(OUT, "diag", "mrpnn")
os.makedirs(D, exist_ok=True)
EXE = os.path.join(ROOT, "mrpnn", "bench_mrpnn.exe")
SPP = int(os.environ.get("MRP_SPP", 1024))
REF_SPP = 1024
CENTRE = np.array([0.0, 375.0, 0.0]); SIDE = 1600.0
ALPHA, SCALE = 2.0, 64.0
SUN_IRR = float(SUN_RGB.mean())          # scales sun radiance to the units of the earlier RMSE numbers

# (the sculpted "edited" shape of eval_inputs.py is left out: it spans 1640 m in x, more than the 1600 m cube)
SCENES = {"cumulus": cloud.SHAPE, "tower": cloud.TOWER, "wall": wall_scene()}
# the views of eval_inputs.py (their path-traced references are cached in out/diag/tau/refs_1024.npz)
VIEWS = []
cam, tgt = orbit_camera(2700, 4, 0)
for th in (0, 90, 150, 165, 180):
    VIEWS.append((f"cumulus sun {th:3d} deg", "cumulus", cam, tgt, sweep_sun(th), 34, 256, 256))
VIEWS.append(("cumulus backlit rim view", "cumulus", *orbit_camera(1450, -6, 287, target=(-60, 300, 0)), sun_dir(8, 116), 42, 360, 310))
for nm in ("tower",):
    t = (0, 340, 0)
    VIEWS.append((f"{nm} hero", nm, *orbit_camera(1900, 2, 0, target=t), sun_dir(17, 212), 42, 320, 320))
    VIEWS.append((f"{nm} backlit", nm, *orbit_camera(2600, 4, 0, target=t), sweep_sun(180), 34, 320, 320))
VIEWS.append(("tower into-sun view", "tower", *orbit_camera(1400, -8, 296, target=(0, 300, 0)), sun_dir(19, 116), 50, 320, 270))
for az in (98, 304):
    VIEWS.append((f"wall case az {az}", "wall", *orbit_camera(1900, 3, az, target=(120, 280, 120)), sun_dir(2, 201), 50, 320, 240))


def export_volume(name, scene):
    path = os.path.join(D, f"vol_{name}.raw")
    if not os.path.exists(path):
        d = scene.dens_t.cpu().numpy()                     # (640, 384, 512) [x][y][z]
        cube = np.zeros((512, 512, 512), np.float32)
        cube[:, 64:448, :] = d[64:576] * SCALE
        assert d[:64].max() == 0 and d[576:].max() == 0, "cloud outside the cube"
        cube.tofile(path)
    return path


def run_mrpnn(vol, campos, dirs, W, H, sun, spp, mode="mrpnn", multi=512, tag="x"):
    o = (np.asarray(campos, np.float32) - CENTRE) / SIDE
    rays = np.concatenate([np.broadcast_to(o, dirs.shape), dirs], 1).astype(np.float32)
    rp = os.path.join(D, f"_rays_{tag}.bin"); op = os.path.join(D, f"_out_{tag}.bin")
    rays.tofile(rp)
    cmd = [EXE, vol, rp, str(W), str(H), *[f"{v:.7f}" for v in sun], str(ALPHA), str(cloud.G), str(cloud.ALBEDO),
           str(spp), mode, op, str(multi)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or "done" not in r.stdout:
        raise RuntimeError(r.stdout[-2000:] + r.stderr[-2000:])
    t = {}
    for line in r.stdout.splitlines():
        if line.startswith("TIME"):
            _, k, v = line.split(); t.setdefault(k, []).append(float(v))
    img = np.fromfile(op, np.float32).reshape(-1, 3)[:, 0] / math.pi
    return img, {k: float(np.mean(v)) for k, v in t.items()}


def time_ours(scene, W_dev, campos, tgt, sun, W, H, fov, reps=20):
    pos, dirs = camera(campos, tgt, fov, W, H)
    P = scene.params(sun, 0.5)
    out = cuda.device_array((W * H, 5), np.float32)
    rng = create_xoroshiro128p_states(W * H, seed=1)
    dpos, ddirs = cuda.to_device(pos), cuda.to_device(dirs)
    args = (scene.vol, scene.O, scene.D, P, scene.R, W_dev, rng, dpos, ddirs, 4000, 0, out)
    launch(K.k_raymarch, W * H, *args, tpb=64)          # compile / warm up
    e0, e1 = cuda.event(), cuda.event()
    ts = []
    for _ in range(reps):
        e0.record(); K.k_raymarch[(W * H + 63) // 64, 64](*args); e1.record(); e1.synchronize()
        ts.append(cuda.event_elapsed_time(e0, e1))
    return out.copy_to_host(), dirs, float(np.median(ts))


def metrics(pred, ref):
    m = ref[:, 3] < 0.5                                # cloud pixels (transmittance < 0.5)
    a, b = pred[m] * SUN_IRR, ref[m, 0] * SUN_IRR
    return dict(energy=float(a.sum() / b.sum()), rmse=float(np.sqrt(((a - b) ** 2).mean())),
                rel=float(np.sqrt(((a - b) ** 2).mean()) / b.mean()))


if __name__ == "__main__":
    refs = dict(np.load(os.path.join(OUT, "diag", "tau", f"refs_{REF_SPP}.npz")))
    W_dev = cuda.to_device(common.load_weights())
    scenes = {k: Scene(S) for k, S in SCENES.items()}
    vols = {k: export_volume(k, s) for k, s in scenes.items()}
    only = os.environ.get("VIEWS")
    views = [v for v in VIEWS if not only or any(s in v[0] for s in only.split(","))]

    # 1. unit check: their path tracer vs ours on one view (sun only)
    if os.environ.get("PTCHECK", "1") == "1":
        name, sc, cp, tg, sun, fov, W, H = VIEWS[0]
        _, dirs = camera(cp, tg, fov, W, H)
        pt, _ = run_mrpnn(vols[sc], cp, dirs, W, H, sun, int(os.environ.get("PT_SPP", 256)), mode="pt", tag="pt")
        m = metrics(pt, refs[name])
        print(f"unit check, their path tracer vs ours ({name}): energy {m['energy']:.3f}  rel rmse {m['rel']:.3f}", flush=True)

    rows, imgs = [], []
    for name, sc, cp, tg, sun, fov, W, H in views:
        ours, dirs, t_ours = time_ours(scenes[sc], W_dev, cp, tg, sun, W, H, fov)
        mrp, t = run_mrpnn(vols[sc], cp, dirs, W, H, sun, SPP, tag="v")
        mrp1, _ = run_mrpnn(vols[sc], cp, dirs, W, H, sun, 1, tag="v1")        # a single real-time frame
        ref = refs[name]
        mo, mm, m1 = metrics(ours[:, 0], ref), metrics(mrp, ref), metrics(mrp1, ref)
        rows.append(dict(view=name, W=W, H=H, ours=mo, mrpnn=mm, mrpnn_1spp=m1, t_ours_ms=t_ours,
                         t_mrpnn_frame_ms=t.get("frame_ms"), t_mrpnn_update_tr_ms=t.get("update_tr_ms")))
        print(f"{name:30s} ours  energy {mo['energy']:.3f} rmse {mo['rmse']:.4f} rel {mo['rel']:.3f} {t_ours:7.2f} ms | "
              f"MRPNN {SPP} spp energy {mm['energy']:.3f} rmse {mm['rmse']:.4f} rel {mm['rel']:.3f} "
              f"{t.get('frame_ms', 0):7.2f} ms/spp (+{t.get('update_tr_ms', 0):.1f} ms per sun change) | 1 spp rel {m1['rel']:.3f}",
              flush=True)
        imgs.append((name, W, H, ref[:, 0], ours[:, 0], mrp, mrp1))
    json.dump(dict(spp=SPP, ref_spp=REF_SPP, rows=rows), open(os.path.join(D, "results.json"), "w"), indent=1)

    # figure: path traced | ours | MRPNN converged | MRPNN 1 frame | error maps
    def tm(x):
        return tonemap(x[:, None] * SUN_RGB).clip(0, 1)
    fig, axes = plt.subplots(len(imgs), 6, figsize=(24, 3.6 * len(imgs)), dpi=80)
    axes = np.atleast_2d(axes)
    for r, (name, W, H, ref, o, mp, m1) in enumerate(imgs):
        hi = np.percentile(ref, 99.5) * 0.5
        for c, (x, t) in enumerate([(ref, "path traced (sun only)"), (o, "ours"), (mp, f"MRPNN {SPP} spp"),
                                    (m1, "MRPNN 1 spp")]):
            axes[r, c].imshow(tm(x).reshape(H, W, 3)); axes[r, c].set_title(f"{name}: {t}", fontsize=9)
        for c, (x, t) in enumerate([(o, "ours - path traced"), (mp, "MRPNN - path traced")], 4):
            axes[r, c].imshow((x - ref).reshape(H, W), cmap="coolwarm", vmin=-hi, vmax=hi); axes[r, c].set_title(t, fontsize=9)
        for a in axes[r]:
            a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(D, "compare.png"))
    print("saved out/diag/mrpnn/compare.png and results.json")
