"""Wall case: a wall of cloud behind the cumulus, with a very low sun shining through the cumulus first.
The wall should sit in deep shadow. Compare neural and path traced, per light component.

The wall approximates a viewer sculpt (many brush strokes clamped at z = 530 m, x 100-450, y 20-450).
python diagnose_wall.py [view-azimuth ...]
"""
import copy
import os
import sys
import numpy as np
from numba import cuda
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cloud
from common import OUT, Scene, sun_dir, orbit_camera, compose, tonemap, SUN_RGB, SKY_RGB, GND_RGB
import common
from render import neural, reference, energy

SPP = int(os.environ.get("SPP", 1024))
WALL = ("box", 270, 235, 530, 190, 230, 55, 0, 15)


def wall_scene():
    S = copy.deepcopy(cloud.SHAPE)
    S["extras"] = [WALL]
    return S


if __name__ == "__main__":
    sun = sun_dir(2, 201)
    scene = Scene(wall_scene())
    W_dev = cuda.to_device(common.load_weights())
    azs = [float(a) for a in sys.argv[1:]] or [98.0, 304.0]
    Wd, Hd, fov = 400, 300, 50
    fig, axes = plt.subplots(len(azs), 5, figsize=(22, 4.2 * len(azs)), dpi=90)
    axes = np.atleast_2d(axes)
    for row, az in enumerate(azs):
        cam, tgt = orbit_camera(1900, 3, az, target=(120, 280, 120))
        rf, dirs = reference(scene, cam, tgt, sun, Wd, Hd, SPP, fov=fov)
        ch, _ = neural(scene, W_dev, cam, tgt, sun, Wd, Hd, fov=fov)
        e, r, n = energy(ch, rf)
        print(f"view az {az:5.0f}: energy neural/ref {e:.3f} rmse {r:.4f}")
        for col, (img, t) in enumerate(((rf, "path traced"), (ch, f"neural (energy {e:.2f})"))):
            axes[row, col].imshow(tonemap(compose(img, dirs, sun)).reshape(Hd, Wd, 3).clip(0, 1))
            axes[row, col].set_title(f"az {az:.0f}: {t}")
        ar = np.maximum(1 - rf[:, 3], 1e-6); an = np.maximum(1 - ch[:, 3], 1e-6)
        m = (ar > 0.5) & (an > 0.5)
        for col, (k, nm, hi) in enumerate(((0, "sun", 0.3), (1, "sky", 0.8), (2, "ground", 0.8)), 2):
            diff = np.where(m, ch[:, k] / an - rf[:, k] / ar, np.nan).reshape(Hd, Wd)
            axes[row, col].imshow(diff, cmap="coolwarm", vmin=-hi / 2, vmax=hi / 2)
            axes[row, col].set_title(f"{nm}: neural minus path traced")
            print(f"    {nm:6s} mean over cloud: path traced {np.mean(rf[m, k] / ar[m]):.3f}  neural {np.mean(ch[m, k] / an[m]):.3f}")
        for a in axes[row]:
            a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "diag", "wall_case.png"))
    print("saved out/diag/wall_case.png")
