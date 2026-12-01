"""Renders: neural ray march, path-traced reference, debug views of the inputs/outputs, sun sweep."""
import os
import sys
import time
import numpy as np
from numba import cuda
from numba.cuda.random import create_xoroshiro128p_states
from PIL import Image, ImageDraw, ImageFont
import matplotlib

import cloud
import kernels as K
from common import *
import common

TURBO = matplotlib.colormaps["turbo"]


def neural(scene, W_dev, campos, target, sun, Wd, Hd, fov=35.0, dbg=0, seed=1, step_scale=0.5):
    pos, dirs = camera(campos, target, fov, Wd, Hd)
    P = scene.params(sun, step_scale)
    out = cuda.device_array((Wd * Hd, 5), np.float32)
    rng = create_xoroshiro128p_states(Wd * Hd, seed=seed)
    launch(K.k_raymarch, Wd * Hd, scene.vol, scene.O, scene.D, P, scene.R, W_dev, rng,
           cuda.to_device(pos), cuda.to_device(dirs), 4000, dbg, out, tpb=64)
    return out.copy_to_host(), dirs


def reference(scene, campos, target, sun, Wd, Hd, spp, fov=35.0, seed=2):
    pos, dirs = camera(campos, target, fov, Wd, Hd)
    P = scene.params(sun)
    out = cuda.device_array((Wd * Hd, 4), np.float32)
    rng = create_xoroshiro128p_states(Wd * Hd, seed=seed)
    launch(K.k_pathtrace, Wd * Hd, scene.vol, scene.O, scene.D, P, rng,
           cuda.to_device(pos), cuda.to_device(dirs), spp, 4000, out, tpb=64)
    return out.copy_to_host(), dirs


def cloud_rgb(ch):
    return ch[:, 0:1] * SUN_RGB + ch[:, 1:2] * SKY_RGB + ch[:, 2:3] * GND_RGB


def energy(neu, ref):
    """Ratio of scattered cloud light (sum over cloud pixels), like the article's 'energy'."""
    mask = ref[:, 3] < 0.5
    a = cloud_rgb(neu)[mask].mean(1).sum()
    b = cloud_rgb(ref)[mask].mean(1).sum()
    rmse = np.sqrt(((cloud_rgb(neu)[mask] - cloud_rgb(ref)[mask]) ** 2).mean())
    return a / b, rmse, mask.sum()


def debug_image(ch, dirs, sun, vmin, vmax, value=None):
    """Paint a scalar onto the cloud (alpha-weighted mean along the ray), over a plain sky."""
    alpha = 1 - ch[:, 3]
    v = ch[:, 4] / np.maximum(alpha, 1e-6) if value is None else value
    c = TURBO(np.clip((v - vmin) / (vmax - vmin), 0, 1))[:, :3]
    sky = tonemap(background(dirs, sun) * 0 + np.array([0.48, 0.58, 0.78]) + 0.12 * (1 - np.clip(dirs[:, 1:2] * 4 + 0.3, 0, 1)))
    a = np.clip(alpha * 1.15, 0, 1)[:, None]
    return sky * (1 - a) + c * a


def label(path, text, sub=None):
    im = Image.open(path).convert("RGB")
    d = ImageDraw.Draw(im)
    try:
        f = ImageFont.truetype("segoeui.ttf", 22)
        fs = ImageFont.truetype("segoeui.ttf", 16)
    except OSError:
        f = fs = ImageFont.load_default()
    d.text((14, 10), text, fill=(255, 255, 255), font=f)
    if sub:
        d.text((14, 38), sub, fill=(230, 230, 230), font=fs)
    im.save(path)


def hstack(paths, out, gap=8, bg=(11, 15, 18)):
    ims = [Image.open(p).convert("RGB") for p in paths]
    W = sum(i.width for i in ims) + gap * (len(ims) + 1)
    H = max(i.height for i in ims) + 2 * gap
    canvas = Image.new("RGB", (W, H), bg)
    x = gap
    for i in ims:
        canvas.paste(i, (x, gap))
        x += i.width + gap
    canvas.save(out)
    return out


def grid(paths, cols, out, gap=6, bg=(11, 15, 18)):
    ims = [Image.open(p).convert("RGB") for p in paths]
    w, h = ims[0].size
    rows = (len(ims) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * w + (cols + 1) * gap, rows * h + (rows + 1) * gap), bg)
    for k, im in enumerate(ims):
        canvas.paste(im, (gap + (k % cols) * (w + gap), gap + (k // cols) * (h + gap)))
    canvas.save(out)
    return out


def sweep_sun(theta_deg, elev=7.0, cam_az=0.0):
    """theta = 0: sun behind the camera; 180: sun behind the cloud (article convention)."""
    return sun_dir(elev, cam_az + theta_deg)


if __name__ == "__main__":
    what = sys.argv[1:] or ["hero", "compare", "debug", "sweep"]
    scene = Scene()
    W_dev = cuda.to_device(common.load_weights())
    cam_c, tgt = orbit_camera(2700, 4, 0)

    if "hero" in what:
        # sun up and to the left, in front of the camera (side/back lit) like the article's hero
        sun = sun_dir(17, 212)
        Wd, Hd = 1600, 900
        t = time.time()
        cam_h, tgt_h = orbit_camera(1750, 2, 0, target=(-60, 300, 0))
        ch, dirs = neural(scene, W_dev, cam_h, tgt_h, sun, Wd, Hd, fov=42)
        print("hero neural", time.time() - t)
        save(compose(ch, dirs, sun), Wd, Hd, "final_neural_hero.png")
        t = time.time()
        rf, _ = reference(scene, cam_h, tgt_h, sun, Wd, Hd, spp=int(os.environ.get("HERO_SPP", 256)), fov=42)
        print("hero reference", time.time() - t)
        save(compose(rf, dirs, sun), Wd, Hd, "reference_pathtraced_hero.png")
        e, r, n = energy(ch, rf)
        print(f"hero energy neural/ref {e:.3f} rmse {r:.4f} over {n} px")

    if "compare" in what:
        spp = int(os.environ.get("CMP_SPP", 512))
        for name, theta in [("front", 0), ("side", 90), ("back", 180)]:
            sun = sweep_sun(theta)
            S = 512
            ch, dirs = neural(scene, W_dev, cam_c, tgt, sun, S, S, fov=34)
            rf, _ = reference(scene, cam_c, tgt, sun, S, S, spp, fov=34)
            e, r, n = energy(ch, rf)
            p1 = save(compose(rf, dirs, sun), S, S, f"cmp_{name}_reference.png")
            p2 = save(compose(ch, dirs, sun), S, S, f"cmp_{name}_neural.png")
            label(p1, "reference", f"path traced, {spp} spp")
            label(p2, "neural", f"{net_meta().get('inputs', 13)}-16-16-3, energy {e:.3f}, rmse {r:.3f}")
            hstack([p1, p2], os.path.join(OUT, f"compare_{name}.png"))
            print(f"{name}: energy {e:.3f} rmse {r:.4f}")

    if "debug" in what:
        sun = sun_dir(25, 90)                 # sun from the right, like the article's descriptor view
        Wd, Hd = 1280, 720
        cam2, tgt2 = orbit_camera(2600, 3, 0)
        # --- the input the article paints: how much cloud sits between each point and the sun
        ch, dirs = neural(scene, W_dev, cam2, tgt2, sun, Wd, Hd, fov=35, dbg=13)
        p = save(debug_image(ch, dirs, sun, 0.0, 25.0), Wd, Hd, "inputs_sun_optical_depth.png", already_srgb=True)
        label(p, "input: cloud between each point and the sun (sun chain, summed)", "sun from the right; red = deeply buried")
        # --- all 13 inputs, one panel each
        names = [f"point mean, r={int(r)} m" for r in K.RADII] + [f"toward sun, r={int(r)} m" for r in K.RADII] + ["cos(view, sun)"]
        panels = []
        for k in range(13):
            ch, dirs = neural(scene, W_dev, cam2, tgt2, sun, 640, 360, fov=35, dbg=k)
            lo, hi = (-1, 1) if k == 12 else (0, 1)
            p = save(debug_image(ch, dirs, sun, lo, hi), 640, 360, f"_in{k:02d}.png", already_srgb=True)
            label(p, f"[{k}] {names[k]}")
            panels.append(p)
        grid(panels, 4, os.path.join(OUT, "inputs_all13.png"))
        for p in panels:
            os.remove(p)
        # --- network outputs painted on the cloud
        ch, dirs = neural(scene, W_dev, cam2, tgt2, sun, Wd, Hd, fov=35, dbg=0)
        a = np.maximum(1 - ch[:, 3], 1e-6)
        lum = (cloud_rgb(ch) @ np.array([0.2126, 0.7152, 0.0722], np.float32)) / a
        p = save(debug_image(ch, dirs, sun, 0, np.percentile(lum[a > 0.5], 99), value=lum), Wd, Hd,
                 "outputs_scatter.png", already_srgb=True)
        label(p, "network output: light scattered toward the camera", "warm = more, cool = less")
        p = save(debug_image(ch, dirs, sun, 0.2, 0.75, value=ch[:, 1] / a), Wd, Hd, "outputs_skylight.png", already_srgb=True)
        label(p, "network output: sky light reaching each point")
        save(compose(ch, dirs, sun), Wd, Hd, "debug_view_beauty.png")

    if "sweep" in what:
        S = 256
        spp = int(os.environ.get("SWEEP_SPP", 256))
        rows = []
        for theta in range(0, 181, 15):
            sun = sweep_sun(theta)
            ch, dirs = neural(scene, W_dev, cam_c, tgt, sun, S, S, fov=34)
            rf, _ = reference(scene, cam_c, tgt, sun, S, S, spp, fov=34)
            e, r, n = energy(ch, rf)
            rows.append((theta, e, r))
            print(f"  sun {theta:3d} deg   neural/ref {e:.3f}   rmse {r:.4f}", flush=True)
        with open(os.path.join(OUT, "sweep.txt"), "w") as f:
            f.write("sun angle   neural/reference energy   rmse\n")
            for t, e, r in rows:
                f.write(f"{t:5d} deg   {e:.3f}                     {r:.4f}\n")
