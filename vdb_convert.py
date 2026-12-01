"""Convert an OpenVDB density grid to our cloud grid (640 x 384 x 512 voxels of 3.125 m, cloud.ORIGIN).

Run with Blender's Python, which bundles the OpenVDB module:
  "C:/Program Files/Blender Foundation/Blender 4.5/4.5/python/bin/python.exe" vdb_convert.py <file.vdb> [options]
Options:
  --name N          output name (default: file name)
  --width M         largest horizontal extent in metres (default 1300); also limited so the cloud fits the
                    safe region x +-750, y 10..760, z +-575 (VDB files carry no physical units we can use)
  --crop auto|x0,x1,z0,z1|idx:i0,i1,k0,k1   keep only part of the grid horizontally: "auto" picks the window,
                    shaped like our box, holding the most cloud near its middle (one storm cell of a wide field);
                    or fractions of the active box; or VDB index bounds (inclusive).
                    Cut faces fade out over the outer 8% so the cell doesn't end in a wall.
  --norm p99|max|none   density scale: divide by the 99th percentile of non-zero voxels (default) or the maximum,
                    then clip to 1 (our density 1 = extinction 0.08 /m)
  --soften M        box-blur the result over about M metres (hard-edged clouds; ours ramp up over 15 m)
  --label TEXT --credit TEXT   shown in the viewer
  --group TEXT --frame N       collection the viewer lists it under; frames of one sequence get a time slider
Writes:
  out/vdb/<name>.npz          density uint8 [x][y][z], full grid (for common.Scene(volume=name) / the path tracer)
  viewer/volumes/<name>.png       the cropped box as a greyscale PNG slice atlas (vol_png.py)
  viewer/volumes/index.json   list of volumes the viewer offers
vdb_batch.py converts a whole downloads folder with this.
"""
import argparse
import json
import os
import time

import numpy as np
import openvdb as vdb

from vol_png import write_volume_png

ROOT = os.path.dirname(os.path.abspath(__file__))
DIMS = (640, 384, 512)
V0 = 3.125
ORIGIN = np.array([-1000.0, -225.0, -800.0])
SAFE = dict(x=1500.0, y=750.0, z=1150.0)       # extents that keep coarse-mip edge texels empty
BASE_Y = 10.0
FADE = 0.08                                    # fraction of a cropped window that fades out at a cut face


def read_block(grid, lo, shape):
    a = np.zeros(shape, np.float32)
    grid.copyToArray(a, ijk=tuple(int(v) for v in lo))
    return a


def coarse_source(grid, lo, hi, f, log=None):
    """Block-mean the box lo..hi (inclusive) by an integer factor f, reading slabs of f*16 index planes along x."""
    ext = hi - lo + 1
    n = -(-ext // f)                               # coarse cells per axis (ceil)
    out = np.zeros(n, np.float32)
    step = f * max(1, int(1e8 / (f * ext[1] * ext[2])))   # about 400 MB of float32 per slab
    for x0 in range(0, ext[0], step):
        sx = min(step, ext[0] - x0)
        blk = read_block(grid, (lo[0] + x0, lo[1], lo[2]), (sx, ext[1], ext[2]))
        if f > 1:
            blk = np.pad(blk, [(0, (-s) % f) for s in blk.shape])
            blk = blk.reshape(blk.shape[0] // f, f, blk.shape[1] // f, f, blk.shape[2] // f, f).mean(axis=(1, 3, 5))
        out[x0 // f: x0 // f + blk.shape[0]] = blk
        if log and ext[0] > step:
            log(f"  read {min(x0 + step, ext[0])}/{ext[0]} planes")
    return out


def trilinear(src, ix, iy, iz):
    """Sample src (cell-centred values at integer coords) at fractional coords; 0 outside."""
    n = np.array(src.shape)
    x0 = np.floor(ix).astype(np.int64); y0 = np.floor(iy).astype(np.int64); z0 = np.floor(iz).astype(np.int64)
    fx, fy, fz = ix - x0, iy - y0, iz - z0
    out = np.zeros(ix.shape, np.float32)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                xi, yi, zi = x0 + dx, y0 + dy, z0 + dz
                ok = (xi >= 0) & (xi < n[0]) & (yi >= 0) & (yi < n[1]) & (zi >= 0) & (zi < n[2])
                w = (fx if dx else 1 - fx) * (fy if dy else 1 - fy) * (fz if dz else 1 - fz)
                v = np.zeros(ix.shape, np.float32)
                v[ok] = src[xi[ok], yi[ok], zi[ok]]
                out += w * v
    return out


def box_blur(a, r):
    """Separable box blur of radius r voxels (window 2r+1)."""
    for ax in range(3):
        c = np.cumsum(np.pad(a, [(r + 1, r) if i == ax else (0, 0) for i in range(3)]), axis=ax, dtype=np.float64)
        hi = np.take(c, range(2 * r + 1, c.shape[ax]), axis=ax)
        lo = np.take(c, range(0, c.shape[ax] - 2 * r - 1), axis=ax)
        a = ((hi - lo) / (2 * r + 1)).astype(np.float32)
    return a


def auto_window(grid, lo, hi, width, log):
    """Horizontal window (index lo/hi, inclusive) shaped like the box the cloud will fill, holding the most cloud."""
    ext = hi - lo + 1
    f0 = max(1, int(np.ceil(ext.max() / 256)))
    c = coarse_source(grid, lo, hi, f0)                       # low-res preview
    mass = c.sum(axis=1)                                      # column mass [x][z]
    occ = np.nonzero(c.max(axis=(0, 2)) > 1e-3 * max(c.max(), 1e-12))[0]
    h = (occ[-1] + 1) if occ.size else c.shape[1]             # cloud top, coarse cells above lo
    # window aspect: what the scale fit would give a cloud this tall at full height (750 m tall -> width x 1300/750)
    wx = min(c.shape[0], int(round(h * min(width, SAFE["x"]) / SAFE["y"])))
    wz = min(c.shape[2], int(round(h * SAFE["z"] / SAFE["y"])))
    # cloud in the window, weighted towards its middle (a plain sum pushes the biggest cell against a cut face)
    tent = lambda n: np.clip(np.minimum(np.arange(n) + 0.5, n - np.arange(n) - 0.5) / (0.3 * n), 0, 1)
    kx, kz = tent(wx), tent(wz)
    rows = np.stack([np.convolve(mass[:, j], kx[::-1], "valid") for j in range(mass.shape[1])], 1)
    tot = np.stack([np.convolve(rows[i], kz[::-1], "valid") for i in range(rows.shape[0])], 0)
    i, k = np.unravel_index(np.argmax(tot), tot.shape)
    inside = mass[i:i + wx, k:k + wz].sum() / max(mass.sum(), 1e-12)
    log(f"auto crop: preview /{f0} {c.shape}, cloud top {h * f0} voxels, window {wx * f0} x {wz * f0} at "
        f"({i * f0}, {k * f0}), {inside:.0%} of the cloud")
    wlo = lo.copy(); whi = hi.copy()
    wlo[0] = lo[0] + i * f0; whi[0] = min(hi[0], wlo[0] + wx * f0 - 1)
    wlo[2] = lo[2] + k * f0; whi[2] = min(hi[2], wlo[2] + wz * f0 - 1)
    return wlo, whi


def fit_scale(ext_w, width=1300.0):
    """Metres per VDB unit that fit a box of ext_w units in the safe region, no wider than width."""
    return min(width / max(ext_w[0], ext_w[2]), SAFE["x"] / ext_w[0], SAFE["y"] / ext_w[1], SAFE["z"] / ext_w[2])


def convert(path, name=None, width=1300.0, norm="p99", soften=0.0, label=None, credit="", crop=None,
            group="", frame=None, m_per_unit=None, quiet=False):
    t0 = time.time()
    log = (lambda s: None) if quiet else (lambda s: print(f"[{time.time() - t0:6.1f}s] {s}", flush=True))
    name = name or os.path.splitext(os.path.basename(path))[0]
    grid = vdb.read(path, "density")
    lo, hi = (np.array(v) for v in grid.evalActiveVoxelBoundingBox())
    vs = float(grid.transform.voxelSize()[0])
    cut = np.zeros((3, 2), bool)                              # which faces of the box are crop cuts
    if crop == "auto":
        wlo, whi = auto_window(grid, lo, hi, width, log)
    elif crop and crop.startswith("idx:"):          # absolute index window (frames of one sequence share it)
        x0, x1, z0, z1 = (int(v) for v in crop[4:].split(","))
        wlo, whi = lo.copy(), hi.copy()
        wlo[0], whi[0], wlo[2], whi[2] = x0, x1, z0, z1
        nlo, nhi = np.maximum(wlo, lo), np.minimum(whi, hi)   # cut faces: where the window is inside the cloud
        cut[:, 0] = nlo > lo; cut[:, 1] = nhi < hi
        cut[1] = False
    elif crop:
        fr = [float(v) for v in crop.split(",")]
        ext = hi - lo + 1
        wlo, whi = lo.copy(), hi.copy()
        for ax, (a0, a1) in ((0, fr[0:2]), (2, fr[2:4])):
            wlo[ax] = lo[ax] + int(a0 * ext[ax]); whi[ax] = lo[ax] + int(np.ceil(a1 * ext[ax])) - 1
    if crop and not crop.startswith("idx:"):
        cut[:, 0] = wlo > lo; cut[:, 1] = whi < hi
    if crop:
        lo, hi = wlo, whi
    ext_w = (hi - lo + 1) * vs                     # VDB world units
    s = fit_scale(ext_w, width) if m_per_unit is None else m_per_unit
    size_m = ext_w * s
    log(f"{name}: box {hi - lo + 1} voxels of {vs:g} units -> {np.round(size_m)} m (scale {s:.4g} m/unit, "
        f"source voxel {vs * s:.3g} m)")
    # pre-filter to about our voxel size, then trilinear
    f = max(1, int(np.floor(V0 / (vs * s) + 1e-6)))
    src = coarse_source(grid, lo, hi, f, log)
    log(f"source block-mean x{f}: {src.shape}")
    if cut.any():                                  # fade out towards cut faces
        for ax in (0, 2):
            n = src.shape[ax]; u = (np.arange(n) + 0.5) / n
            w = np.ones(n, np.float32)
            if cut[ax, 0]: w *= np.clip(u / FADE, 0, 1)
            if cut[ax, 1]: w *= np.clip((1 - u) / FADE, 0, 1)
            w = w * w * (3 - 2 * w)
            src *= w.reshape([-1 if i == ax else 1 for i in range(3)])
    nz = src[src > 1e-6]
    scale = {"p99": np.percentile(nz, 99) if nz.size else 1.0, "max": nz.max() if nz.size else 1.0, "none": 1.0}[norm]
    # placement: centred in x and z, bottom at BASE_Y
    off = np.array([-0.5 * size_m[0], BASE_Y, -0.5 * size_m[2]])       # world metres of the box's min corner
    c_lo = np.floor((off - ORIGIN) / V0).astype(int) - 2
    c_hi = np.ceil((off + size_m - ORIGIN) / V0).astype(int) + 2
    c_lo = np.maximum(c_lo, 0); c_hi = np.minimum(c_hi, np.array(DIMS))
    gx, gy, gz = (ORIGIN[i] + (np.arange(c_lo[i], c_hi[i]) + 0.5) * V0 for i in range(3))
    crop_a = np.zeros(tuple(c_hi - c_lo), np.float32)
    cs = vs * f * s                                  # coarse source cell, metres
    for i, x in enumerate(gx):                       # one target x-plane at a time
        X, Y, Z = np.meshgrid(np.array([x]), gy, gz, indexing="ij")
        crop_a[i] = trilinear(src, (X - off[0]) / cs - 0.5, (Y - off[1]) / cs - 0.5, (Z - off[2]) / cs - 0.5)[0]
    crop_a = np.clip(crop_a / scale, 0, 1)
    if soften > 0:
        crop_a = np.clip(box_blur(crop_a, max(1, int(round(soften / V0 / 2)))), 0, 1)
    u8 = np.round(crop_a * 255).astype(np.uint8)
    log(f"resampled to {crop_a.shape} voxels at {V0} m, density / {scale:.3g}, mean {crop_a.mean():.4f}")

    full = np.zeros(DIMS, np.uint8)
    full[c_lo[0]:c_hi[0], c_lo[1]:c_hi[1], c_lo[2]:c_hi[2]] = u8
    os.makedirs(os.path.join(ROOT, "out", "vdb"), exist_ok=True)
    np.savez_compressed(os.path.join(ROOT, "out", "vdb", name + ".npz"), dens=full)
    vdir = os.path.join(ROOT, "viewer", "volumes"); os.makedirs(vdir, exist_ok=True)
    cols, nbytes = write_volume_png(os.path.join(vdir, name + ".png"), u8)
    entry = dict(name=name, label=label or name, credit=credit, file=name + ".png", cols=cols, offset=c_lo.tolist(),
                 dims=list(u8.shape), size_m=np.round(size_m).tolist(), source=os.path.basename(path),
                 norm=norm, density_scale=float(scale), soften=soften, crop=crop or "", group=group,
                 frame=frame, m_per_unit=float(s), window=[int(lo[0]), int(hi[0]), int(lo[2]), int(hi[2])] if crop else None, mb=round(nbytes / 1e6, 2))
    add_to_index(entry)
    log(f"wrote out/vdb/{name}.npz and viewer/volumes/{name}.png ({entry['mb']:.1f} MB)")
    return entry


def add_to_index(entry):
    ip = os.path.join(ROOT, "viewer", "volumes", "index.json")
    idx = json.load(open(ip)) if os.path.exists(ip) else []
    idx = [e for e in idx if e["name"] != entry["name"]] + [entry]
    idx.sort(key=lambda e: (e.get("group", ""), e["name"]))
    json.dump(idx, open(ip, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vdb"); ap.add_argument("--name"); ap.add_argument("--width", type=float, default=1300.0)
    ap.add_argument("--norm", default="p99"); ap.add_argument("--soften", type=float, default=0.0)
    ap.add_argument("--crop"); ap.add_argument("--label"); ap.add_argument("--credit", default="")
    ap.add_argument("--group", default=""); ap.add_argument("--frame", type=int)
    a = ap.parse_args()
    convert(a.vdb, a.name, a.width, a.norm, a.soften, a.label, a.credit, a.crop, a.group, a.frame)


if __name__ == "__main__":
    main()
