"""Reference images for checking the viewer's WebGL port of MRPNN against their CUDA code.

Writes viewer/_val/<view>_mrpnn.bin (their CUDA renderer, 1024 frames) and <view>_ours.bin (our CUDA network),
sun radiance in our units, float32, rows top to bottom. The viewer side is compared in the browser with
window.cloudViewer.setView / readAcc; delete viewer/_val afterwards.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_mrpnn import *          # noqa: E402,F401  (paths, run_mrpnn, export_volume, Scene, ...)
import common

VAL = os.path.join(ROOT, "viewer", "_val")
os.makedirs(VAL, exist_ok=True)
W, H = 320, 240
CASES = {   # name: (scene, camera dist, elev, az, target, fov, sun elev, sun az)
    "hero": ("cumulus", 1750, 2, 0, (-60, 300, 0), 42, 17, 212),
    "rim": ("cumulus", 1450, -6, 287, (-60, 300, 0), 42, 8, 116),
}
if __name__ == "__main__":
    W_dev = cuda.to_device(common.load_weights())
    scene = Scene(SCENES["cumulus"]); vol = export_volume("cumulus", scene)
    for name, (sc, dist, el, az, tgt, fov, sel, saz) in CASES.items():
        cp, tg = orbit_camera(dist, el, az, target=tgt)
        sun = sun_dir(sel, saz)
        _, dirs = camera(cp, tg, fov, W, H)
        mrp, t = run_mrpnn(vol, cp, dirs, W, H, sun, 1024, tag="val")
        ours, _, _ = time_ours(scene, W_dev, cp, tg, sun, W, H, fov, reps=1)
        mrp.astype(np.float32).tofile(os.path.join(VAL, f"{name}_mrpnn.bin"))
        ours[:, 0].astype(np.float32).tofile(os.path.join(VAL, f"{name}_ours.bin"))
        print(name, "mrpnn mean", float(mrp.mean()), "ours mean", float(ours[:, 0].mean()), t)
