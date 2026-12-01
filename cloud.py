"""Cloud shape (the article's `Sample` SDF) baked into a voxel grid + mip pyramid.

All units are metres. Everything runs in torch on the GPU.
"""
import math
import numpy as np
import os
import torch

DEV = "cuda"

# ---------------------------------------------------------------- grid / medium
V0 = 3.125                     # voxel size of mip 0, metres
DIMS = (640, 384, 512)         # x, y, z voxels  -> 2000 x 1200 x 1600 m box
# Padded so every edge texel of the coarsest mip (200 m) is empty air: outside-the-box reads then
# agree whether a sampler returns zero (CUDA kernels) or clamps to the edge (WebGL).
ORIGIN = (-1000.0, -225.0, -800.0)
NLEVELS = 7                    # mip 0..6 -> texel 3.125 .. 200 m
SIGMA = 0.08                   # extinction inside the cloud, 1/m (mean free path 12.5 m)
ALBEDO = 0.99
G = 0.8                        # Henyey-Greenstein asymmetry
EDGE = 15.0                    # metres over which density ramps up from the SDF surface

# ---------------------------------------------------------------- shape params
SHAPE = dict(
    shear=(0.10, 0.04),         # xz lean per metre of height
    anvil_height=500.0, height=700.0, anvil_spread=0.0, radius=400.0,
    lobe_blend=45.0,
    base_softness=12.0,
    base_fade_height=70.0,
    erosion_feature=150.0, erosion_octaves=4, erosion_amp=55.0,
    seed=7,
    # x, y, z, r  (a cumulus: broad body, tower on the left, shoulder on the right)
    lobes=[
        (0, 150, 0, 300),
        (-300, 140, 40, 250),
        (290, 110, -30, 230),
        (-170, 330, -10, 230),
        (110, 270, 60, 190),
        (-470, 90, -40, 170),
        (480, 80, 50, 150),
        (40, 120, -230, 200),
        (-120, 130, 220, 190),
        (-240, 470, 10, 130),
    ],
)


def _billow_sphere(parent, v, frac):
    """A billow sits on its parent lobe: direction v (unit), radius frac * r, poking out past the surface."""
    x, y, z, r = parent
    rr = r * frac
    c = np.array([x, y, z], dtype=np.float64) + np.asarray(v, dtype=np.float64) * (r - rr * 0.45)
    return (float(c[0]), float(c[1]), float(c[2]), float(rr))


def _add_billows(S, n_per=6, seed=3):
    """Cauliflower: small spheres sitting on the upper surface of each main lobe.
    Billows are stored relative to their parent (S["billows"] = (parent, vx, vy, vz, frac)) so an
    editor can move or resize a lobe and keep its billows attached."""
    rng = np.random.default_rng(seed)
    main = [tuple(float(a) for a in l) for l in S["lobes"]]
    billows = []
    for pi, lobe in enumerate(main):
        for _ in range(n_per):
            v = rng.normal(size=3)
            v[1] = abs(v[1]) * 1.3 + 0.15
            v /= np.linalg.norm(v)
            frac = rng.uniform(0.35, 0.55)
            billows.append((pi, float(v[0]), float(v[1]), float(v[2]), float(frac)))
    S["main_lobes"] = main
    S["billows"] = billows
    S["lobes"] = main + [_billow_sphere(main[b[0]], b[1:4], b[4]) for b in billows]


PARAM_KEYS = ("shear", "anvil_height", "height", "anvil_spread", "radius", "lobe_blend", "base_softness",
              "base_fade_height", "erosion_feature", "erosion_octaves", "erosion_amp", "seed")


def shape_to_json(S):
    """Plain-JSON description of a shape (what the viewer's editor reads and writes)."""
    d = {k: (list(S[k]) if k == "shear" else S[k]) for k in PARAM_KEYS}
    d["main_lobes"] = [list(l) for l in S["main_lobes"]]
    d["billows"] = [list(b) for b in S["billows"]]
    d["flat_base"] = bool(S.get("flat_base", True))
    d["strokes"] = [[list(dab) for dab in st] for st in S.get("strokes", [])]
    if S.get("extras"):
        d["extras"] = [list(e) for e in S["extras"]]
    return d


def shape_from_json(d):
    """Inverse of shape_to_json; also reads shapes copied out of the viewer's editor."""
    S = {k: (tuple(d[k]) if k == "shear" else d[k]) for k in PARAM_KEYS}
    S["erosion_octaves"] = int(S["erosion_octaves"])
    S["seed"] = int(S["seed"])
    main = [tuple(float(a) for a in l) for l in d["main_lobes"]]
    billows = [(int(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4])) for b in d.get("billows", [])]
    S["main_lobes"] = main
    S["billows"] = billows
    S["lobes"] = main + [_billow_sphere(main[b[0]], b[1:4], b[4]) for b in billows]
    S["flat_base"] = bool(d.get("flat_base", True))
    S["strokes"] = [[tuple(float(v) for v in dab) for dab in st] for st in d.get("strokes", [])]
    S["extras"] = [tuple(e) for e in d.get("extras", [])]
    return S


_add_billows(SHAPE)

# A second, deliberately different cloud (never seen in training): a towering cumulus,
# taller and narrower, leaning the other way, with the top starting to spread into an anvil
# and finer, stronger erosion.
TOWER = dict(
    shear=(-0.16, 0.07),
    anvil_height=480.0, height=700.0, anvil_spread=150.0, radius=300.0,
    lobe_blend=40.0,
    base_softness=10.0,
    base_fade_height=60.0,
    erosion_feature=110.0, erosion_octaves=4, erosion_amp=60.0,
    seed=21,
    lobes=[
        (0, 170, 0, 250),
        (-170, 130, 110, 190),
        (190, 140, -90, 200),
        (20, 360, 10, 215),
        (-30, 520, -10, 165),
        (110, 450, 60, 140),
        (-190, 290, -70, 155),
        (260, 110, 150, 140),
        (-310, 100, -120, 130),
    ],
)
_add_billows(TOWER, seed=11)

# A plain ball of clay to sculpt from: one lobe, no billows, the same erosion as the cumulus.
BLOB = dict(SHAPE, lobes=[(0, 230, 0, 220)])
_add_billows(BLOB, n_per=0)

SHAPES = {"cumulus": SHAPE, "tower": TOWER, "blob": BLOB}


# ---------------------------------------------------------------- noise
_GRADS = torch.tensor([[1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0],
                       [1, 0, 1], [-1, 0, 1], [1, 0, -1], [-1, 0, -1],
                       [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1],
                       [1, 1, 0], [-1, 1, 0], [0, -1, 1], [0, -1, -1]], dtype=torch.float32)


def _hash(ix, iy, iz, seed):
    h = (ix * 73856093) ^ (iy * 19349663) ^ (iz * 83492791) ^ (seed * 2654435761)
    h = h & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    h = h ^ (h >> 16)
    return h & 15


def gradient_noise(p, seed):
    """Perlin-style gradient noise, p: (N,3) float tensor, returns (N,) roughly in [-1,1]."""
    g = _GRADS.to(p.device)
    pf = torch.floor(p)
    i = pf.long()
    f = p - pf
    u = f * f * f * (f * (f * 6 - 15) + 10)
    out = 0.0
    for dx in (0, 1):
        wx = u[:, 0] if dx else 1 - u[:, 0]
        for dy in (0, 1):
            wy = u[:, 1] if dy else 1 - u[:, 1]
            for dz in (0, 1):
                wz = u[:, 2] if dz else 1 - u[:, 2]
                h = _hash(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz, seed)
                gv = g[h]
                d = f - torch.tensor([dx, dy, dz], device=p.device, dtype=p.dtype)
                out = out + wx * wy * wz * (gv * d).sum(1)
    return out


def fbm(p, octaves, seed, billow=False):
    s, a, norm = 0.0, 1.0, 0.0
    for o in range(octaves):
        n = gradient_noise(p * (2.0 ** o) + 17.3 * o, seed + o)
        if billow:
            # |noise|: rounded bulges separated by sharp creases (cauliflower), re-centred
            n = 2.0 * n.abs() - 0.45
        s = s + a * n
        norm += a
        a *= 0.5
    return s / norm


# ---------------------------------------------------------------- SDF helpers
def smoothstep(e0, e1, x):
    t = ((x - e0) / (e1 - e0)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def smin(a, b, k):
    h = (0.5 + 0.5 * (b - a) / k).clamp(0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def dab_reach(dab, S):
    """Beyond this distance from its centre a brush dab cannot change the density: it would need to move
    the SDF across the band [-erosion, EDGE + erosion] where density varies. The viewer uses the same rule."""
    return dab[3] + dab[5] + EDGE + 1.6 * S["erosion_amp"] + 6.25


def all_dabs(S):
    return [d for stroke in S.get("strokes", []) for d in stroke]


def sample_sdf(p, S=SHAPE, dabs=None):
    """The article's `Sample(p)`: positive inside the cloud, in metres.
    Brush dabs (x, y, z, r, sign, softness) are applied after the lobes, in world space, in order:
    sign > 0 welds a soft sphere on, sign < 0 carves one out. Flat base and erosion come after them,
    so sculpted material gets the same detail."""
    p0 = p
    p = p.clone()
    p[:, 0] -= S["shear"][0] * p[:, 1]
    p[:, 2] -= S["shear"][1] * p[:, 1]
    t = smoothstep(S["anvil_height"], S["height"], p[:, 1])
    k = 1.0 + S["anvil_spread"] / S["radius"] * t
    p[:, 0] /= k
    p[:, 2] /= k
    if len(S["lobes"]):
        lobes = torch.tensor(S["lobes"], dtype=torch.float32, device=p.device)
        d = lobes[0, 3] - (p - lobes[0, :3]).norm(dim=1)
        for i in range(1, len(lobes)):
            d = smax(d, lobes[i, 3] - (p - lobes[i, :3]).norm(dim=1), S["lobe_blend"])
    else:
        d = torch.full((p.shape[0],), -1000.0, device=p.device)
    for dab in (all_dabs(S) if dabs is None else dabs):
        x, y, z, r, sign, k = (float(v) for v in dab)
        q = (p0 - torch.tensor([x, y, z], dtype=p0.dtype, device=p0.device)).norm(dim=1)
        nd = smax(d, r - q, k) if sign > 0 else smin(d, q - r, k)
        d = torch.where(q <= dab_reach(dab, S), nd, d)
    # extra primitives for training scenes and tests (not in the viewer): detached balls and walls
    #   ("ball", x, y, z, r)   ("box", cx, cy, cz, hx, hy, hz, yaw_deg, rounding)
    for ex in S.get("extras", []):
        if ex[0] == "ball":
            b = float(ex[4]) - (p0 - torch.tensor(ex[1:4], dtype=p0.dtype, device=p0.device)).norm(dim=1)
        else:
            c0 = torch.tensor(ex[1:4], dtype=p0.dtype, device=p0.device)
            h = torch.tensor(ex[4:7], dtype=p0.dtype, device=p0.device)
            a = np.radians(float(ex[7]))
            v = p0 - c0
            vx = v[:, 0] * float(np.cos(a)) + v[:, 2] * float(np.sin(a))
            vz = -v[:, 0] * float(np.sin(a)) + v[:, 2] * float(np.cos(a))
            q = torch.stack([vx, v[:, 1], vz], 1).abs() - h
            sd = q.clamp(min=0).norm(dim=1) + q.max(dim=1).values.clamp(max=0) - float(ex[8])
            b = -sd
        d = smax(d, b, S["lobe_blend"])
    if S.get("flat_base", True):
        d = smin(d, p[:, 1], S["base_softness"])
    fade = smoothstep(0.0, S["base_fade_height"], p[:, 1])
    n = fbm(p / S["erosion_feature"], S["erosion_octaves"], S["seed"], billow=True)
    d = d + n * S["erosion_amp"] * fade
    return d


# ---------------------------------------------------------------- bake
def dens_to_sdf(dens):
    """Inverse of bake's density = smoothstep(0, EDGE, sdf): a signed distance (positive inside) whose
    re-bake gives back the same density; -EDGE where the density is 0, EDGE where it is 1."""
    x = dens.clamp(0, 1)
    t = 0.5 - torch.sin(torch.asin(1 - 2 * x) / 3)          # solves 3t^2 - 2t^3 = x on [0, 1]
    return torch.where(x <= 0, torch.full_like(x, -1.0), t) * EDGE


def load_volume(name):
    """A density grid converted from OpenVDB by vdb_convert.py (out/vdb/<name>.npz), as (sdf, dens) like bake()."""
    import numpy as np
    d = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "vdb", name + ".npz"))["dens"]
    dens = torch.as_tensor(d, device=DEV).float() / 255.0
    return dens_to_sdf(dens), dens


def bake(S=SHAPE, chunk=1 << 21):
    nx, ny, nz = DIMS
    xs = ORIGIN[0] + (torch.arange(nx, device=DEV) + 0.5) * V0
    ys = ORIGIN[1] + (torch.arange(ny, device=DEV) + 0.5) * V0
    zs = ORIGIN[2] + (torch.arange(nz, device=DEV) + 0.5) * V0
    X, Y, Z = torch.meshgrid(xs, ys, zs, indexing="ij")
    P = torch.stack([X, Y, Z], -1).reshape(-1, 3)
    out = torch.empty(P.shape[0], device=DEV)
    dabs = all_dabs(S)
    D = np.array(dabs, dtype=np.float64).reshape(-1, 6)
    reach = np.array([dab_reach(d, S) for d in dabs])
    for s in range(0, P.shape[0], chunk):
        Pc = P[s:s + chunk]
        lo, hi = Pc.min(0).values.cpu().numpy(), Pc.max(0).values.cpu().numpy()
        near = np.all((D[:, :3] >= lo - reach[:, None]) & (D[:, :3] <= hi + reach[:, None]), axis=1) if len(D) else []
        out[s:s + chunk] = sample_sdf(Pc, S, dabs=[dabs[i] for i in np.nonzero(near)[0]] if len(D) else [])
    sdf = out.reshape(nx, ny, nz)
    dens = smoothstep(0.0, EDGE, sdf)          # normalised density 0..1 (x SIGMA = extinction)
    return sdf, dens


def mip_pyramid(dens):
    levels = [dens]
    v = dens[None, None]
    for _ in range(1, NLEVELS):
        v = torch.nn.functional.avg_pool3d(v, 2)
        levels.append(v[0, 0])
    return levels


def pack_levels(levels):
    """Flatten all mip levels into one float32 array + offsets/dims for the CUDA kernels."""
    flat = torch.cat([l.reshape(-1) for l in levels]).float().cpu().numpy()
    dims = np.array([list(l.shape) for l in levels], dtype=np.int32)
    offs = np.zeros(len(levels), dtype=np.int64)
    acc = 0
    for i, l in enumerate(levels):
        offs[i] = acc
        acc += l.numel()
    return flat, offs, dims


if __name__ == "__main__":
    import time
    t = time.time()
    sdf, dens = bake()
    torch.cuda.synchronize()
    print("bake", time.time() - t, "s; fill", (dens > 0).float().mean().item())
