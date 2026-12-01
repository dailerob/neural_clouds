"""numba-CUDA kernels: volume sampling, descriptor (the 13 network inputs), path tracer,
neural ray marcher and a solid (isosurface) renderer.

Float discipline: every literal is a float32 constant so nothing silently promotes to fp64.

Param array P (float32):
  0..2  box origin       3  voxel size mip 0     4  sigma (1/m)    5 albedo   6 g
  7..9  sun direction (unit, pointing TO the sun)
  10..16 voxel size of mip 0..6
  21..23 box max   24 B-spline min radius (m)   25 empty-space skip (m; 0 default, <0 off)
  26    1 = analytic single scattering (network predicts multiple scattering only)
  27    number of network inputs (13, or 14 with optical depth to the sun)
  28    sun march: 2 = thin point samples (P[29] count, P[30] metres), 0 = older 384 m region march
  31    occluder gate on multiply scattered sunlight: 0 none, 1 exp(-tau_ext), 2 1/(1 + P[32] tau_ext)
  33    air gap (m) the sun ray must cross before cloud counts as an external occluder
  19    step scale (ray march)   20 nlevels
"""
import math
import numpy as np
from numba import cuda, float32, int32, int64
from numba.cuda.random import xoroshiro128p_uniform_float32 as rnd

F0 = np.float32(0.0)
F1 = np.float32(1.0)
F2 = np.float32(2.0)
F3 = np.float32(3.0)
HALF = np.float32(0.5)
EPS = np.float32(1e-4)
BIG = np.float32(1e30)
INV4PI = np.float32(1.0 / (4.0 * math.pi))
TWOPI = np.float32(2.0 * math.pi)
ONEP5 = np.float32(1.5)
RR_THR = np.float32(0.25)
T_MIN = np.float32(1e-3)

# descriptor radii in metres (fixed, independent of voxel size)
RADII = np.array([6, 12, 24, 48, 96, 192], dtype=np.float32)
SUN_OFFSET = np.float32(1.5)   # probe k centred at p + sun * 1.5 r_k  -> tiles the sun ray [r_k, 2r_k]


# ------------------------------------------------------------------ volume access
@cuda.jit(device=True, inline=True)
def fetch(vol, off, nx, ny, nz, ix, iy, iz):
    if ix < 0 or iy < 0 or iz < 0 or ix >= nx or iy >= ny or iz >= nz:
        return F0
    return vol[off + (int64(ix) * ny + iy) * nz + iz]


@cuda.jit(device=True)
def sample_level(vol, O, D, P, lvl, x, y, z):
    vs = P[10 + lvl]
    gx = (x - P[0]) / vs - HALF
    gy = (y - P[1]) / vs - HALF
    gz = (z - P[2]) / vs - HALF
    fx = math.floor(gx)
    fy = math.floor(gy)
    fz = math.floor(gz)
    ix = int32(fx)
    iy = int32(fy)
    iz = int32(fz)
    tx = gx - float32(fx)
    ty = gy - float32(fy)
    tz = gz - float32(fz)
    off = O[lvl]
    nx = D[lvl, 0]
    ny = D[lvl, 1]
    nz = D[lvl, 2]
    c000 = fetch(vol, off, nx, ny, nz, ix, iy, iz)
    c100 = fetch(vol, off, nx, ny, nz, ix + 1, iy, iz)
    c010 = fetch(vol, off, nx, ny, nz, ix, iy + 1, iz)
    c110 = fetch(vol, off, nx, ny, nz, ix + 1, iy + 1, iz)
    c001 = fetch(vol, off, nx, ny, nz, ix, iy, iz + 1)
    c101 = fetch(vol, off, nx, ny, nz, ix + 1, iy, iz + 1)
    c011 = fetch(vol, off, nx, ny, nz, ix, iy + 1, iz + 1)
    c111 = fetch(vol, off, nx, ny, nz, ix + 1, iy + 1, iz + 1)
    c00 = c000 + (c100 - c000) * tx
    c10 = c010 + (c110 - c010) * tx
    c01 = c001 + (c101 - c001) * tx
    c11 = c011 + (c111 - c011) * tx
    c0 = c00 + (c10 - c00) * ty
    c1 = c01 + (c11 - c01) * ty
    return c0 + (c1 - c0) * tz


@cuda.jit(device=True, inline=True)
def bspline_w(t):
    s = F1 - t
    t2 = t * t
    t3 = t2 * t
    six = np.float32(6.0)
    return (s * s * s / six,
            (F3 * t3 - np.float32(6.0) * t2 + np.float32(4.0)) / six,
            (-F3 * t3 + F3 * t2 + F3 * t + F1) / six,
            t3 / six)


@cuda.jit(device=True)
def sample_level_bspline(vol, O, D, P, lvl, x, y, z):
    """Cubic B-spline (C2-smooth) reconstruction of one mip level: 64 taps."""
    vs = P[10 + lvl]
    gx = (x - P[0]) / vs - HALF
    gy = (y - P[1]) / vs - HALF
    gz = (z - P[2]) / vs - HALF
    fx = math.floor(gx); fy = math.floor(gy); fz = math.floor(gz)
    ix = int32(fx); iy = int32(fy); iz = int32(fz)
    ax0, ax1, ax2, ax3 = bspline_w(gx - float32(fx))
    ay0, ay1, ay2, ay3 = bspline_w(gy - float32(fy))
    az0, az1, az2, az3 = bspline_w(gz - float32(fz))
    off = O[lvl]
    nx = D[lvl, 0]; ny = D[lvl, 1]; nz = D[lvl, 2]
    acc = F0
    for a in range(4):
        wx = ax0 if a == 0 else (ax1 if a == 1 else (ax2 if a == 2 else ax3))
        for b in range(4):
            wy = ay0 if b == 0 else (ay1 if b == 1 else (ay2 if b == 2 else ay3))
            for c in range(4):
                wz = az0 if c == 0 else (az1 if c == 1 else (az2 if c == 2 else az3))
                acc += wx * wy * wz * fetch(vol, off, nx, ny, nz, ix - 1 + a, iy - 1 + b, iz - 1 + c)
    return acc


@cuda.jit(device=True)
def sample_lvl(vol, O, D, P, lvl, x, y, z, smooth):
    """Descriptor lookups: cubic B-spline for coarse regions, trilinear otherwise.
    Trilinear on 100-200 m texels leaves creases along the texel grid that show on the flat base."""
    if smooth:
        return sample_level_bspline(vol, O, D, P, lvl, x, y, z)
    return sample_level(vol, O, D, P, lvl, x, y, z)


@cuda.jit(device=True)
def sample_metres(vol, O, D, P, radius, x, y, z):
    """Mean density over a region of size `radius` metres: fractional mip level, lerped.
    Radii >= P[24] metres use B-spline reconstruction (P[24] <= 0 disables it)."""
    smooth = P[24] > F0 and radius >= P[24]
    lod = math.log2(radius / P[3])
    nl = int32(P[20])
    if lod <= F0:
        return sample_lvl(vol, O, D, P, 0, x, y, z, smooth)
    lmax = float32(nl - 1)
    if lod >= lmax:
        return sample_lvl(vol, O, D, P, nl - 1, x, y, z, smooth)
    l0 = int32(math.floor(lod))
    t = lod - float32(l0)
    a = sample_lvl(vol, O, D, P, l0, x, y, z, smooth)
    b = sample_lvl(vol, O, D, P, l0 + 1, x, y, z, smooth)
    return a + (b - a) * t


@cuda.jit(device=True)
def sample_metres_lin(vol, O, D, P, radius, x, y, z):
    """sample_metres, but always trilinear (no B-spline): for the far, soft part of the sun march."""
    lod = math.log2(radius / P[3])
    nl = int32(P[20])
    if lod <= F0:
        return sample_level(vol, O, D, P, 0, x, y, z)
    if lod >= float32(nl - 1):
        return sample_level(vol, O, D, P, nl - 1, x, y, z)
    l0 = int32(math.floor(lod))
    t = lod - float32(l0)
    a = sample_level(vol, O, D, P, l0, x, y, z)
    b = sample_level(vol, O, D, P, l0 + 1, x, y, z)
    return a + (b - a) * t


@cuda.jit(device=True, inline=True)
def density(vol, O, D, P, x, y, z):
    return P[4] * sample_level(vol, O, D, P, 0, x, y, z)


@cuda.jit(device=True)
def box_hit(P, ox, oy, oz, dx, dy, dz):
    """Returns (tnear, tfar); tfar < tnear if no hit."""
    t0 = -BIG
    t1 = BIG
    for a in range(3):
        if a == 0:
            o = ox; d = dx; lo = P[0]; hi = P[21]
        elif a == 1:
            o = oy; d = dy; lo = P[1]; hi = P[22]
        else:
            o = oz; d = dz; lo = P[2]; hi = P[23]
        if math.fabs(d) < np.float32(1e-8):
            if o < lo or o > hi:
                return F1, F0
        else:
            inv = F1 / d
            ta = (lo - o) * inv
            tb = (hi - o) * inv
            if ta > tb:
                tmp = ta; ta = tb; tb = tmp
            if ta > t0:
                t0 = ta
            if tb < t1:
                t1 = tb
    if t0 < F0:
        t0 = F0
    return t0, t1


# ------------------------------------------------------------------ phase function
@cuda.jit(device=True, inline=True)
def hg(g, c):
    d = F1 + g * g - F2 * g * c
    return INV4PI * (F1 - g * g) / (d * math.sqrt(d))


@cuda.jit(device=True)
def sample_hg(g, dx, dy, dz, u1, u2):
    if math.fabs(g) < np.float32(1e-3):
        c = F1 - F2 * u1
    else:
        s = (F1 - g * g) / (F1 - g + F2 * g * u1)
        c = (F1 + g * g - s * s) / (F2 * g)
    if c > F1:
        c = F1
    if c < -F1:
        c = -F1
    sn = math.sqrt(max(F0, F1 - c * c))
    phi = TWOPI * u2
    # orthonormal basis around d (Frisvad / Duff et al.)
    sgn = F1 if dz >= F0 else -F1
    a = -F1 / (sgn + dz)
    b = dx * dy * a
    t1x = F1 + sgn * dx * dx * a
    t1y = sgn * b
    t1z = -sgn * dx
    t2x = b
    t2y = sgn + dy * dy * a
    t2z = -dy
    cp = math.cos(phi) * sn
    sp = math.sin(phi) * sn
    return (t1x * cp + t2x * sp + dx * c,
            t1y * cp + t2y * sp + dy * c,
            t1z * cp + t2z * sp + dz * c)


# ------------------------------------------------------------------ tracking
@cuda.jit(device=True)
def delta_track(vol, O, D, P, rng, tid, ox, oy, oz, dx, dy, dz):
    """Free-flight sampling. Returns (collided, t)."""
    tn, tf = box_hit(P, ox, oy, oz, dx, dy, dz)
    if tf <= tn:
        return False, F0
    maj = P[4]
    t = tn
    while True:
        t -= math.log(F1 - rnd(rng, tid)) / maj
        if t >= tf:
            return False, t
        s = density(vol, O, D, P, ox + dx * t, oy + dy * t, oz + dz * t)
        if rnd(rng, tid) * maj < s:
            return True, t


@cuda.jit(device=True)
def ratio_track(vol, O, D, P, rng, tid, ox, oy, oz, dx, dy, dz):
    tn, tf = box_hit(P, ox, oy, oz, dx, dy, dz)
    if tf <= tn:
        return F1
    maj = P[4]
    T = F1
    t = tn
    while True:
        t -= math.log(F1 - rnd(rng, tid)) / maj
        if t >= tf:
            break
        s = density(vol, O, D, P, ox + dx * t, oy + dy * t, oz + dz * t)
        T *= F1 - s / maj
        if T < T_MIN:
            # russian roulette on the shadow ray
            if rnd(rng, tid) < HALF:
                return F0
            T *= F2
    return T


@cuda.jit(device=True)
def scatter_path(vol, O, D, P, rng, tid, x, y, z, dx, dy, dz, sx, sy, sz, maxb):
    """Light scattered toward -d at a real collision at (x,y,z), split into
    sun single-scatter / sun multiple-scatter / sky / ground.
    Already includes the albedo of the first event (== the network's target)."""
    g = P[6]
    alb = P[5]
    thr = alb
    ls1 = F0
    ls = F0
    lk = F0
    lg = F0
    for b in range(maxb):
        # next-event estimation to the sun
        Ts = ratio_track(vol, O, D, P, rng, tid, x, y, z, sx, sy, sz)
        if Ts > F0:
            c = thr * hg(g, dx * sx + dy * sy + dz * sz) * Ts
            if b == 0:
                ls1 += c        # first bounce: exact formula exists (phase x transmittance)
            else:
                ls += c
        # continue the walk
        dx, dy, dz = sample_hg(g, dx, dy, dz, rnd(rng, tid), rnd(rng, tid))
        hit, t = delta_track(vol, O, D, P, rng, tid, x, y, z, dx, dy, dz)
        if not hit:
            if dy > F0:
                lk += thr
            else:
                lg += thr
            break
        x += dx * t
        y += dy * t
        z += dz * t
        thr *= alb
        if thr < RR_THR:
            if rnd(rng, tid) < HALF:
                break
            thr *= F2
    return ls1, ls, lk, lg


# ------------------------------------------------------------------ descriptor (13 + 1 inputs)
NIN_MAX = 15        # 14 network inputs + external optical depth (gate input, not a network input)


@cuda.jit(device=True)
def sun_tau(vol, O, D, P, x, y, z, sx, sy, sz):
    """Optical depth toward the sun, from reads at fixed distances (so they are independent).
    P[28] = 2 (current): P[29] thin point samples at mip 0 out to P[30] metres, quadratically spaced
      (segment edges L (k/N)^2, one sample per segment midpoint): dense near the point, sparse far out.
      With 48 samples to 1536 m this matches exact transmittance to within 1% (diagnose_ss.py).
    P[28] = 0 (older weights): 8 x 3 m at mip 0, then 8 region reads (12..96 m segments, each read
      with a box half its length) to 384 m. The boxes count cloud beside the ray, which made single
      scatter 12-28% too dark, and nothing past 384 m could cast a shadow."""
    tau = F0
    tau_ext = F0
    if P[28] > F1:
        # tau_ext: optical depth collected only after the ray has crossed >= P[33] metres of air, i.e. cloud
        # that is not the local cloud (detached pieces; small crevices between billows don't count).
        # Feeds the occluder gate.
        nq = int32(P[29])
        Lq = P[30]
        fn = float32(nq)
        air = F0
        exited = False
        for q in range(nq):
            a = float32(q) / fn
            b = float32(q + 1) / fn
            e0 = Lq * a * a
            e1 = Lq * b * b
            sdist = HALF * (e0 + e1)
            dq = sample_level(vol, O, D, P, 0, x + sx * sdist, y + sy * sdist, z + sz * sdist)
            tau += (e1 - e0) * dq
            if exited:
                tau_ext += (e1 - e0) * dq
            elif dq < np.float32(0.05):
                air += e1 - e0
                if air >= P[33]:
                    exited = True
            else:
                air = F0
        return tau * P[4], tau_ext * P[4]
    for j in range(8):
        sdist = (float32(j) + HALF) * F3
        tau += F3 * sample_level(vol, O, D, P, 0, x + sx * sdist, y + sy * sdist, z + sz * sdist)
    s0d = np.float32(24.0)
    seg = np.float32(12.0)
    for j in range(8):
        sdist = s0d + HALF * seg
        tau += seg * sample_metres(vol, O, D, P, HALF * seg, x + sx * sdist, y + sy * sdist, z + sz * sdist)
        s0d += seg
        if j % 2 == 1:
            seg *= F2
    return tau * P[4], F0


@cuda.jit(device=True)
def descriptor(vol, O, D, P, R, x, y, z, dx, dy, dz, sx, sy, sz, out):
    """[0:6) mean density around p, [6:12) the same toward the sun, [12] cos(view, sun),
    [13] optical depth along the ray to the sun (used by the 14-input network, and always by the
    exact single-scatter term)."""
    for k in range(6):
        r = R[k]
        out[k] = sample_metres(vol, O, D, P, r, x, y, z)
        o = SUN_OFFSET * r
        out[6 + k] = sample_metres(vol, O, D, P, r, x + sx * o, y + sy * o, z + sz * o)
    out[12] = dx * sx + dy * sy + dz * sz
    out[13], out[14] = sun_tau(vol, O, D, P, x, y, z, sx, sy, sz)


@cuda.jit(device=True)
def act(v):
    r = max(v, F0)
    return r * r


@cuda.jit(device=True)
def net_eval(W, ni, x, h0, h1, y):
    """W layout: mean[ni] scale[ni] W0[16 x ni] b0[16] W1[16x16] b1[16] W2[3x16] b2[3] clamp[3].
    ni = 13 (the article's inputs) or 14 (plus optical depth to the sun)."""
    for i in range(ni):
        x[i] = (x[i] - W[i]) * W[ni + i]
    o = 2 * ni
    for j in range(16):
        s = W[o + 16 * ni + j]
        for i in range(ni):
            s += x[i] * W[o + j * ni + i]
        h0[j] = act(s)
    o = 2 * ni + 16 * ni + 16
    for j in range(16):
        s = W[o + 256 + j]
        for i in range(16):
            s += h0[i] * W[o + j * 16 + i]
        h1[j] = act(s)
    o = 2 * ni + 16 * ni + 16 + 256 + 16
    for k in range(3):
        s = W[o + 48 + k]
        for i in range(16):
            s += h1[i] * W[o + k * 16 + i]
        y[k] = min(s * s, W[o + 51 + k])


# ------------------------------------------------------------------ kernels
@cuda.jit
def k_training_samples(vol, O, D, P, R, rng, cam, dirs, suns, npaths, maxb, X, Y, ok):
    """For each camera-like ray: find first collision, record descriptor and path-traced target."""
    i = cuda.grid(1)
    if i >= cam.shape[0]:
        return
    ox = cam[i, 0]; oy = cam[i, 1]; oz = cam[i, 2]
    dx = dirs[i, 0]; dy = dirs[i, 1]; dz = dirs[i, 2]
    sx = suns[i, 0]; sy = suns[i, 1]; sz = suns[i, 2]
    hit, t = delta_track(vol, O, D, P, rng, i, ox, oy, oz, dx, dy, dz)
    if not hit:
        ok[i] = 0
        return
    ok[i] = 1
    x = ox + dx * t; y = oy + dy * t; z = oz + dz * t
    d = cuda.local.array(NIN_MAX, float32)
    descriptor(vol, O, D, P, R, x, y, z, dx, dy, dz, sx, sy, sz, d)
    for k in range(NIN_MAX):
        X[i, k] = d[k]
    a0 = F0; a1 = F0; a2 = F0; a3 = F0
    for n in range(npaths):
        l1, lm, lk, lg = scatter_path(vol, O, D, P, rng, i, x, y, z, dx, dy, dz, sx, sy, sz, maxb)
        a0 += lm; a1 += lk; a2 += lg; a3 += l1
    inv = F1 / float32(npaths)
    Y[i, 0] = a0 * inv      # sun, multiple scattering
    Y[i, 1] = a1 * inv      # sky
    Y[i, 2] = a2 * inv      # ground
    Y[i, 3] = a3 * inv      # sun, single scattering


@cuda.jit
def k_pathtrace(vol, O, D, P, rng, camp, dirs, spp, maxb, out):
    """Reference image. out[i] = (sun, sky, ground, background-weight)."""
    i = cuda.grid(1)
    if i >= dirs.shape[0]:
        return
    ox = camp[0]; oy = camp[1]; oz = camp[2]
    dx = dirs[i, 0]; dy = dirs[i, 1]; dz = dirs[i, 2]
    sx = P[7]; sy = P[8]; sz = P[9]
    a0 = F0; a1 = F0; a2 = F0; a3 = F0
    for n in range(spp):
        hit, t = delta_track(vol, O, D, P, rng, i, ox, oy, oz, dx, dy, dz)
        if not hit:
            a3 += F1
            continue
        l1, lm, lk, lg = scatter_path(vol, O, D, P, rng, i, ox + dx * t, oy + dy * t, oz + dz * t,
                                      dx, dy, dz, sx, sy, sz, maxb)
        a0 += l1 + lm; a1 += lk; a2 += lg
    inv = F1 / float32(spp)
    out[i, 0] = a0 * inv
    out[i, 1] = a1 * inv
    out[i, 2] = a2 * inv
    out[i, 3] = a3 * inv


@cuda.jit
def k_raymarch(vol, O, D, P, R, W, rng, camp, dirs, nsteps, dbg, out):
    """Classic ray march; ShadeSample = the network.
    out[i] = (sun, sky, ground, transmittance, debug-scalar-accum)
    dbg: index 0..12 of descriptor accumulated into channel 4 (alpha-weighted)."""
    i = cuda.grid(1)
    if i >= dirs.shape[0]:
        return
    ox = camp[0]; oy = camp[1]; oz = camp[2]
    dx = dirs[i, 0]; dy = dirs[i, 1]; dz = dirs[i, 2]
    sx = P[7]; sy = P[8]; sz = P[9]
    out[i, 0] = F0; out[i, 1] = F0; out[i, 2] = F0; out[i, 3] = F1; out[i, 4] = F0
    tn, tf = box_hit(P, ox, oy, oz, dx, dy, dz)
    if tf <= tn:
        return
    step = P[3] * P[19]
    skip = P[3] * F2 * F2 * F2          # 25 m: one texel of mip 3
    if P[25] > F0:
        skip = P[25]
    noskip = P[25] < F0
    t = tn + step * rnd(rng, i)
    s0 = F0; s1 = F0; s2 = F0; sd = F0
    T = F1
    xin = cuda.local.array(NIN_MAX, float32)
    ni = int32(P[27])
    h0 = cuda.local.array(16, float32)
    h1 = cuda.local.array(16, float32)
    y = cuda.local.array(3, float32)
    for it in range(nsteps):
        if t >= tf or T < np.float32(0.01):
            break
        x = ox + dx * t; yy = oy + dy * t; z = oz + dz * t
        if (not noskip) and sample_level(vol, O, D, P, 3, x, yy, z) <= F0:
            t += skip
            continue
        dens = density(vol, O, D, P, x, yy, z)
        if dens > np.float32(1e-5):
            descriptor(vol, O, D, P, R, x, yy, z, dx, dy, dz, sx, sy, sz, xin)
            # exact single scattering (P[26] = 1): albedo * phase * exp(-tau), tau = descriptor[13]
            # (sun_tau). The network then predicts only multiple scattering.
            ss = F0
            if P[26] > HALF:
                ss = P[5] * hg(P[6], dx * sx + dy * sy + dz * sz) * math.exp(-xin[13])
            if dbg < 13:
                dv = xin[dbg]
            elif dbg == 14:
                dv = ss
            elif dbg == 15:
                dv = xin[13]
            elif dbg == 16:
                # diagnostics: the exact first bounce, transmittance by ratio tracking (as the path tracer)
                Tx = F0
                for q in range(16):
                    Tx += ratio_track(vol, O, D, P, rng, i, x, yy, z, sx, sy, sz)
                dv = P[5] * hg(P[6], dx * sx + dy * sy + dz * sz) * Tx / np.float32(16.0)
            else:
                # optical depth to the sun estimated from the six sun probes
                # (probe k covers a segment of length r_k on the sun ray)
                dv = F0
                for k in range(6):
                    dv += xin[6 + k] * R[k] * P[4]
            tau_ext = xin[14]
            net_eval(W, ni, xin, h0, h1, y)
            # occluder gate on multiply scattered sunlight: P[31] = 1 exp(-tau_ext), 2 diffuse 1/(1 + k tau_ext)
            if P[31] > HALF:
                if P[31] > ONEP5:
                    y[0] *= F1 / (F1 + P[32] * tau_ext)
                else:
                    y[0] *= math.exp(-tau_ext)
            st = math.exp(-dens * step)
            w = T * (F1 - st)
            s0 += w * (y[0] + ss); s1 += w * y[1]; s2 += w * y[2]; sd += w * dv
            T *= st
        t += step
    if T < np.float32(0.01):
        T = F0          # terminated early: opaque, so the sun disk can't leak through (matches the viewer)
    out[i, 0] = s0; out[i, 1] = s1; out[i, 2] = s2; out[i, 3] = T; out[i, 4] = sd


@cuda.jit
def k_solid(sdf, nx, ny, nz, P, camp, dirs, out):
    """Isosurface of the SDF (d = 0). out[i] = (hit, nx, ny, nz, t)."""
    i = cuda.grid(1)
    if i >= dirs.shape[0]:
        return
    ox = camp[0]; oy = camp[1]; oz = camp[2]
    dx = dirs[i, 0]; dy = dirs[i, 1]; dz = dirs[i, 2]
    out[i, 0] = F0
    tn, tf = box_hit(P, ox, oy, oz, dx, dy, dz)
    if tf <= tn:
        return
    O1 = cuda.local.array(1, int64)
    D1 = cuda.local.array((1, 3), int32)
    O1[0] = 0
    D1[0, 0] = nx; D1[0, 1] = ny; D1[0, 2] = nz
    t = tn
    prev = sample_level(sdf, O1, D1, P, 0, ox + dx * t, oy + dy * t, oz + dz * t)
    prevt = t
    while t < tf:
        # SDF is (roughly) a distance: step by it, but never more than 20 m nor less than 1 m
        stp = min(max(-prev * np.float32(0.6), F1), np.float32(20.0))
        t += stp
        v = sample_level(sdf, O1, D1, P, 0, ox + dx * t, oy + dy * t, oz + dz * t)
        if v > F0:
            a = prevt; b = t
            for k in range(20):
                m = HALF * (a + b)
                vm = sample_level(sdf, O1, D1, P, 0, ox + dx * m, oy + dy * m, oz + dz * m)
                if vm > F0:
                    b = m
                else:
                    a = m
            t = b
            x = ox + dx * t; y = oy + dy * t; z = oz + dz * t
            e = np.float32(3.0)
            gx = sample_level(sdf, O1, D1, P, 0, x + e, y, z) - sample_level(sdf, O1, D1, P, 0, x - e, y, z)
            gy = sample_level(sdf, O1, D1, P, 0, x, y + e, z) - sample_level(sdf, O1, D1, P, 0, x, y - e, z)
            gz = sample_level(sdf, O1, D1, P, 0, x, y, z + e) - sample_level(sdf, O1, D1, P, 0, x, y, z - e)
            l = math.sqrt(gx * gx + gy * gy + gz * gz) + np.float32(1e-8)
            # sdf grows inward, so the outward normal is -grad
            out[i, 0] = F1
            out[i, 1] = -gx / l; out[i, 2] = -gy / l; out[i, 3] = -gz / l
            out[i, 4] = t
            return
        prev = v
        prevt = t


@cuda.jit
def k_shadow(sdf, nx, ny, nz, P, pts, out):
    """Hard shadow toward the sun for the solid render (march the SDF)."""
    i = cuda.grid(1)
    if i >= pts.shape[0]:
        return
    O1 = cuda.local.array(1, int64)
    D1 = cuda.local.array((1, 3), int32)
    O1[0] = 0
    D1[0, 0] = nx; D1[0, 1] = ny; D1[0, 2] = nz
    sx = P[7]; sy = P[8]; sz = P[9]
    x = pts[i, 0]; y = pts[i, 1]; z = pts[i, 2]
    tn, tf = box_hit(P, x, y, z, sx, sy, sz)
    t = np.float32(4.0)
    res = F1
    while t < tf:
        v = sample_level(sdf, O1, D1, P, 0, x + sx * t, y + sy * t, z + sz * t)
        if v > F0:
            res = F0
            break
        # soft shadow term (Quilez)
        res = min(res, np.float32(8.0) * (-v) / t)
        t += min(max(-v * np.float32(0.6), F1), np.float32(20.0))
    out[i] = max(res, F0)
