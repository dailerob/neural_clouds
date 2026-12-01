"""Sun-only (sky off) images of backlit views: path traced vs network variants trained with different losses.
python mrpnn/dark_loss_images.py -> out/diag/mrpnn/dark_loss.png"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_mrpnn import *   # noqa
import common

VARS = [("plain loss (current)", "weights_dark_base"), ("dark weight c=0.3, sun only", "weights_darksun_03"),
        ("dark weight c=0.1, all outputs", "weights_darknet_01"), ("dark weight c=0.03, all outputs", "weights_darknet_003")]
SHOW = ("cumulus sun 180 deg", "tower backlit", "tower into-sun view")
if __name__ == "__main__":
    refs = dict(np.load(os.path.join(OUT, "diag", "tau", f"refs_{REF_SPP}.npz")))
    scenes = {k: Scene(S) for k, S in SCENES.items()}
    views = [v for v in VIEWS if v[0] in SHOW]
    fig, axes = plt.subplots(len(views), len(VARS) + 1, figsize=(4.2 * (len(VARS) + 1), 3.9 * len(views)), dpi=90)
    tm = lambda x: tonemap(x[:, None] * SUN_RGB * 3.0).clip(0, 1)      # 3x exposure: the shadowed side
    for r, (name, sc, cp, tg, sun, fov, W, H) in enumerate(views):
        axes[r, 0].imshow(tm(refs[name][:, 0]).reshape(H, W, 3)); axes[r, 0].set_title(f"{name}\npath traced, sun only", fontsize=9)
        for c, (lab, wf) in enumerate(VARS, 1):
            meta = json.load(open(os.path.join(OUT, "diag", "tau", wf + "_meta.json")))
            common.net_meta = lambda m=meta: m
            W_dev = cuda.to_device(np.load(os.path.join(OUT, "diag", "tau", wf + ".npy")).astype(np.float32))
            img, _, _ = time_ours(scenes[sc], W_dev, cp, tg, sun, W, H, fov, reps=1)
            axes[r, c].imshow(tm(img[:, 0]).reshape(H, W, 3)); axes[r, c].set_title(lab, fontsize=9)
    for a in axes.flat:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(D, "dark_loss.png"))
    print("saved out/diag/mrpnn/dark_loss.png")
