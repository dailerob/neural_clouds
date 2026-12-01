"""Check the dark line just inside the silhouette (backlit, sun nearly behind the cloud):
path tracer at high spp vs neural, per component, with zoomed crops."""
import os, sys
import numpy as np
from numba import cuda
import cloud
from common import OUT, Scene, sun_dir, orbit_camera, compose, save
import common
from render import neural, reference, label, grid, debug_image

def views():
    for az in (287, 305):
        for el in (-6, 4):
            yield az, el

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "match"
    scene = Scene(cloud.SHAPES["cumulus"])
    W_dev = cuda.to_device(common.load_weights())
    sun = sun_dir(8, 116)
    os.makedirs(os.path.join(OUT, "diag"), exist_ok=True)
    if mode == "match":
        ps = []
        for az, el in views():
            cam, tgt = orbit_camera(1750, el, az, target=(-60, 300, 0))
            ch, dirs = neural(scene, W_dev, cam, tgt, sun, 400, 330, fov=42, step_scale=1.6)
            p = save(compose(ch, dirs, sun), 400, 330, f"diag/_m{az}_{el}.png")
            label(p, f"az {az} el {el}")
            ps.append(p)
        grid(ps, 2, os.path.join(OUT, "diag", "match_view.png"))
        for p in ps:
            os.remove(p)


def compare(scene, W_dev, sun, spp):
    from PIL import Image
    cam, tgt = orbit_camera(1450, -6, 287, target=(-60, 300, 0))
    Wd, Hd, fov = 720, 620, 42
    rf, dirs = reference(scene, cam, tgt, sun, Wd, Hd, spp, fov=fov)
    ch, _ = neural(scene, W_dev, cam, tgt, sun, Wd, Hd, fov=fov, step_scale=0.5)
    np.savez(os.path.join(OUT, "diag", "rim_data.npz"), rf=rf, ch=ch)
    ar = np.maximum(1 - rf[:, 3], 1e-6); an = np.maximum(1 - ch[:, 3], 1e-6)
    pr = save(compose(rf, dirs, sun), Wd, Hd, "diag/rim_pathtraced.png")
    pn = save(compose(ch, dirs, sun), Wd, Hd, "diag/rim_neural.png")
    ps = []
    for k, (nm, hi) in enumerate([("sun", 0.4), ("sky", 0.8), ("ground", 0.8)]):
        a = save(debug_image(rf, dirs, sun, 0, hi, value=rf[:, k] / ar), Wd, Hd, f"diag/_r{k}.png", already_srgb=True)
        b = save(debug_image(ch, dirs, sun, 0, hi, value=ch[:, k] / an), Wd, Hd, f"diag/_n{k}.png", already_srgb=True)
        label(a, f"{nm}: path traced ({spp} spp)"); label(b, f"{nm}: neural")
        ps += [a, b]
    grid(ps, 2, os.path.join(OUT, "diag", "rim_components.png"))
    for p in ps:
        os.remove(p)
    # 2.5x crops of the near-edge band, side by side
    crops = []
    boxes = [(170, 150, 370, 330), (330, 260, 530, 440), (60, 380, 260, 560)]
    for i, bx in enumerate(boxes):
        for src, nm in ((pr, "path traced"), (pn, "neural")):
            im = Image.open(src).crop(bx).resize((500, 450), Image.LANCZOS)
            p = os.path.join(OUT, "diag", f"_c{i}{nm[0]}.png"); im.save(p); label(p, f"crop {i + 1}: {nm}")
            crops.append(p)
    grid(crops, 2, os.path.join(OUT, "diag", "rim_crops.png"))
    for p in crops:
        os.remove(p)
    label(pr, f"path traced, {spp} spp"); label(pn, "neural")
    from render import hstack
    hstack([pr, pn], os.path.join(OUT, "diag", "rim_compare.png"))


if __name__ == "__main__" and (sys.argv[1:2] == ["compare"]):
    scene = Scene(cloud.SHAPES["cumulus"])
    W_dev = cuda.to_device(common.load_weights())
    compare(scene, W_dev, sun_dir(8, 116), int(os.environ.get("SPP", 4096)))


def profiles():
    """Before/after profiles across the left edge, from rim_data_BEFORE.npz and rim_data.npz."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from common import SUN_RGB, SKY_RGB, GND_RGB
    A = np.load(os.path.join(OUT, "diag", "rim_data.npz")); B = np.load(os.path.join(OUT, "diag", "rim_data_BEFORE.npz"))
    Wd, Hd = 720, 620
    rf = A["rf"].reshape(Hd, Wd, 4); new = A["ch"].reshape(Hd, Wd, 5); old = B["ch"].reshape(Hd, Wd, 5)
    lum = lambda c: 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]
    tot = lambda c: lum(c[..., 0:1] * SUN_RGB + c[..., 1:2] * SKY_RGB + c[..., 2:3] * GND_RGB)
    series = ((rf, "path traced (4096 spp)", "#333"), (old, "neural before", "#d2691e"), (new, "neural after", "#1f77b4"))
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5), dpi=110)
    for i, row in enumerate((330, 470)):
        x0 = int(np.argmax((1 - rf[row, :, 3]) > 0.05)); xs = np.arange(x0 - 5, x0 + 160)
        for c, nm, col in series:
            a = np.maximum(1 - c[row, xs, 3], 1e-6)
            axes[i, 0].plot(xs - x0, c[row, xs, 0] / a, color=col, lw=2, label=nm)
            axes[i, 1].plot(xs - x0, tot(c[row, xs]), color=col, lw=2, label=nm)
        axes[i, 0].set_yscale("log"); axes[i, 0].set_ylim(1e-3, 6)
        axes[i, 0].set_title(f"sun light, row {row}", fontsize=10); axes[i, 1].set_title(f"total luminance, row {row}", fontsize=10)
        for ax in axes[i]:
            ax.set_xlabel("pixels in from the silhouette (about 1.7 m per pixel)"); ax.grid(alpha=0.3); ax.legend(fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "diag", "rim_profiles_before_after.png"))
    m = (1 - rf[..., 3]) > 0.5
    for nm, c in (("before", old), ("after", new)):
        e = tot(c)[m].sum() / tot(rf)[m].sum(); r = np.sqrt(((tot(c) - tot(rf))[m] ** 2).mean())
        print(f"{nm:6s} energy {e:.3f}  luminance rmse {r:.4f}")


if __name__ == "__main__" and (sys.argv[1:2] == ["profiles"]):
    profiles()
