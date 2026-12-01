"""Random training scenes: a varied base cloud plus detached pieces (balls, walls, pairs of parallel walls),
and camera/sun sampling that often lines one piece up behind another, so the training data contains
cloud shadowed by detached cloud and detached cloud shadowed by the main body.

python scenes.py [n-scenes]   -> out/diag/scenes_preview.png (solid renders of the first scenes)
"""
import copy
import numpy as np

import cloud

SAFE = np.array([[-800, 800], [-25, 775], [-600, 600]], dtype=float)   # keep clear of the box edge


def _box_sdf(p, ex):
    """Signed distance (positive outside) from points p (N,3) to a ("box", ...) primitive."""
    c = np.array(ex[1:4], float); h = np.array(ex[4:7], float); a = np.radians(ex[7])
    v = p - c
    vx = v[:, 0] * np.cos(a) + v[:, 2] * np.sin(a)
    vz = -v[:, 0] * np.sin(a) + v[:, 2] * np.cos(a)
    q = np.abs(np.stack([vx, v[:, 1], vz], 1)) - h
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - ex[8]


def _piece_sdf(p, ex):
    if ex[0] == "ball":
        return np.linalg.norm(p - np.array(ex[1:4], float), axis=1) - ex[4]
    return _box_sdf(p, ex)


def _piece_points(ex, n=400, rng=None):
    """Points on/in a piece, for gap and bounds checks."""
    rng = rng or np.random.default_rng(0)
    if ex[0] == "ball":
        v = rng.normal(size=(n, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True)
        return np.array(ex[1:4]) + v * ex[4] * rng.uniform(0, 1, (n, 1)) ** (1 / 3)
    c = np.array(ex[1:4], float); h = np.array(ex[4:7], float) + ex[8]; a = np.radians(ex[7])
    u = rng.uniform(-1, 1, (n, 3)) * h
    x = u[:, 0] * np.cos(a) - u[:, 2] * np.sin(a)
    z = u[:, 0] * np.sin(a) + u[:, 2] * np.cos(a)
    return c + np.stack([x, u[:, 1], z], 1)


def _lobe_gap(pts, lobes):
    """Smallest distance from points to the base cloud's sphere union (negative = overlapping)."""
    L = np.array(lobes, float)
    d = np.linalg.norm(pts[:, None, :3] - L[None, :, :3], axis=2) - L[None, :, 3]
    return d.min()


def random_scene(rng):
    """Returns (shape dict for cloud.bake, list of component centres: base first, then pieces)."""
    S = dict(
        shear=(float(rng.uniform(-0.2, 0.2)), float(rng.uniform(-0.1, 0.1))),
        anvil_height=float(rng.uniform(350, 550)), anvil_spread=0.0, radius=float(rng.uniform(300, 450)),
        lobe_blend=float(rng.uniform(30, 90)), base_softness=float(rng.uniform(8, 20)),
        base_fade_height=float(rng.uniform(40, 100)), erosion_feature=float(rng.uniform(90, 220)),
        erosion_octaves=int(rng.integers(3, 6)), erosion_amp=float(rng.uniform(20, 80)),
        seed=int(rng.integers(0, 10000)))
    S["height"] = S["anvil_height"] + float(rng.uniform(150, 250))
    if rng.random() < 0.3:
        S["anvil_spread"] = float(rng.uniform(50, 250))
    # base cloud: one big central lobe and 2-9 more around it, a smaller footprint than the cumulus so
    # there is room for detached pieces
    cx, cz = rng.uniform(-150, 150), rng.uniform(-100, 100)
    lobes = [(cx, rng.uniform(140, 220), cz, rng.uniform(170, 260))]
    for _ in range(int(rng.integers(2, 10))):
        lobes.append((cx + rng.uniform(-380, 380), rng.uniform(90, 420), cz + rng.uniform(-260, 260),
                      rng.uniform(90, 230)))
    S["lobes"] = [tuple(float(v) for v in l) for l in lobes]
    cloud._add_billows(S, n_per=int(rng.integers(3, 8)), seed=int(rng.integers(0, 10000)))
    comps = [np.array([cx, 260.0, cz])]

    # detached pieces
    extras = []
    n_pieces = int(rng.choice([0, 1, 2, 3], p=[0.15, 0.35, 0.3, 0.2]))
    tries = 0
    while len(extras) < n_pieces and tries < 200:
        tries += 1
        kind = rng.choice(["ball", "wall", "walls"], p=[0.4, 0.4, 0.2])
        gap = rng.uniform(20, 300)
        if kind == "ball":
            r = rng.uniform(60, 200)
            c = [rng.uniform(*(SAFE[0] + [r, -r])), rng.uniform(max(SAFE[1][0] + r, 0), SAFE[1][1] - r),
                 rng.uniform(*(SAFE[2] + [r, -r]))]
            new = [("ball", *[float(v) for v in c], float(r))]
        else:
            hx, hy, hz = rng.uniform(100, 400), rng.uniform(80, 280), rng.uniform(40, 90)   # 80-180 m thick: survives erosion
            yaw = rng.uniform(0, 180)
            c = [rng.uniform(-600, 600), rng.uniform(hy, SAFE[1][1] - hy), rng.uniform(-420, 420)]
            new = [("box", *[float(v) for v in c], float(hx), float(hy), float(hz), float(yaw), float(rng.uniform(10, 30)))]
            if kind == "walls":            # a second wall parallel to the first
                sep = rng.uniform(80, 300) + 2 * hz
                a = np.radians(yaw)
                nrm = np.array([-np.sin(a), 0, np.cos(a)])
                c2 = np.array(c) + nrm * sep
                new.append(("box", *[float(v) for v in c2], float(hx * rng.uniform(0.6, 1.0)), float(hy * rng.uniform(0.6, 1.0)),
                            float(hz), float(yaw), float(rng.uniform(10, 30))))
        ok = True
        for ex in new:
            pts = _piece_points(ex, rng=rng)
            if (pts.min(0) < SAFE[:, 0]).any() or (pts.max(0) > SAFE[:, 1]).any():
                ok = False; break
            if _lobe_gap(pts, S["lobes"]) < gap:          # keep a real air gap to the base cloud
                ok = False; break
            for other in extras:
                if _piece_sdf(pts, other).min() < 20:
                    ok = False; break
        if ok:
            extras += new
            comps += [np.array(ex[1:4], float) for ex in new]
    S["extras"] = extras
    return S, comps


def make_ray_fn(comps, p_aligned=0.5):
    """Cameras all around; suns half uniform, half lined up so one component sits between the sun and
    another (sun on A's side, B in A's shadow). Cameras then aim near the shadowed component."""
    comps = [np.asarray(c, float) for c in comps]

    def ray_fn(n, rng):
        el = rng.uniform(-45, 60, n)
        az = rng.uniform(0, 360, n)
        dist = rng.uniform(1500, 3000, n)
        e, a = np.radians(el), np.radians(az)
        centre = np.mean(comps, axis=0)
        cam = centre + dist[:, None] * np.stack([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)], 1)
        aim = centre + rng.uniform(-1, 1, (n, 3)) * np.array([650, 320, 450])
        se = np.radians(rng.uniform(2, 75, n)); sa = np.radians(rng.uniform(0, 360, n))
        sun = np.stack([np.cos(se) * np.sin(sa), np.sin(se), np.cos(se) * np.cos(sa)], 1)
        if len(comps) > 1:
            k = rng.random(n) < p_aligned
            ia = rng.integers(0, len(comps), n); ib = (ia + rng.integers(1, len(comps), n)) % len(comps)
            A, B = np.array(comps)[ia], np.array(comps)[ib]
            v = A - B
            v /= np.linalg.norm(v, axis=1, keepdims=True)
            # keep the sun in the trained elevation range 2-75 degrees, with some jitter
            elev = np.clip(np.degrees(np.arcsin(np.clip(v[:, 1], -1, 1))) + rng.normal(0, 4, n), 2, 75)
            hz = v[:, [0, 2]]; hz /= np.linalg.norm(hz, axis=1, keepdims=True) + 1e-9
            jit = np.radians(rng.normal(0, 8, n))
            hx = hz[:, 0] * np.cos(jit) - hz[:, 1] * np.sin(jit); hzz = hz[:, 0] * np.sin(jit) + hz[:, 1] * np.cos(jit)
            er = np.radians(elev)
            aligned = np.stack([np.cos(er) * hx, np.sin(er), np.cos(er) * hzz], 1)
            sun[k] = aligned[k]
            aim[k] = B[k] + rng.uniform(-1, 1, (k.sum(), 3)) * np.array([200, 150, 200])
        d = aim - cam
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return cam.astype(np.float32), d.astype(np.float32), sun.astype(np.float32)
    return ray_fn


if __name__ == "__main__":
    import os, sys
    from common import OUT, Scene, sun_dir, orbit_camera
    from render_solid import render_solid
    from render import grid
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    rng = np.random.default_rng(123)
    paths = []
    for i in range(n):
        S, comps = random_scene(rng)
        print(f"scene {i}: {len(S['main_lobes'])} lobes, pieces: {[e[0] for e in S['extras']]}")
        cp, tg = orbit_camera(2600, 25, 30, target=(0, 300, 0))
        paths.append(render_solid(Scene(S), cp, tg, sun_dir(35, -50), 480, 300, fov=45, name=f"diag/_scene{i}.png"))
    grid(paths, 4, os.path.join(OUT, "diag", "scenes_preview.png"))
    for p in paths:
        os.remove(p)
    print("saved out/diag/scenes_preview.png")
