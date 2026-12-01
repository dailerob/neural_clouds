// MRPNN mode of the Neural Cloud Viewer: a WebGL port of the MRPNN renderer (Hu et al., SIGGRAPH 2023).
//
// This file is derived from MRPNN (https://github.com/What-a-stupid-username/MRPNN), which is licensed under the
// GNU General Public License v3.0, so this file is licensed under the GNU GPL v3.0 as well. See LICENSES/GPL-3.0.txt.
// The rest of the viewer is MIT-licensed; it loads this file only when the MRPNN method is used, and works without it.
// SPDX-License-Identifier: GPL-3.0
//
// window.createMRPNN(env) returns { MRP, load, prepare, draw, mrpShader, FS_MTR, FS_MDENS }.
// env: gl, f, v3, cfg, VS, $, floatTargets, volTex, RES, BOXV, rad, cam, ui, reset,
//      st() -> { curRes, rawSun, rw, rh, frame, nAcc } (the page's current state).
window.createMRPNN = function (env) {
  const { gl, f, v3, cfg, VS, $, floatTargets, volTex, RES, BOXV, rad, cam, ui, reset, st } = env;

    // A port of their renderer (github.com/What-a-stupid-username/MRPNN, GPL-3.0, weights unchanged) for comparison.
    // Their scene is a unit cube [-0.5, 0.5]^3 = our 1600 m cube centred at (0, 375, 0), 512^3 voxels of 3.125 m;
    // extinction = alpha * value with value = 64 * density and alpha = 2 (= our 0.08 /m). Each frame, per pixel:
    //   1. delta-track one scattering point along the view ray (their GetSamplePoint)
    //   2. at that point read 192 stencil samples x 3 features (density mips, transmittance-to-light mips,
    //      phase-table products) and run their network (RadiancePredict): multiple scattering of the sun
    //   3. add single scattering with a stochastic transmittance estimate (their Tr)
    // Precomputed: density pyramid 256^3..1^3 (box filter, from our bake) and 8 levels of transmittance toward the
    // sun (128^3..1^3, their Fill_TR), redone when the cloud or sun changes. Their radiance is pi x ours (their HG
    // has no 1/pi), divided out here. Sun only: MRPNN has no sky or ground light.
    const MRP = { cfg: null, P: null, PD: null, PT: null, wTex: null, lutTex: null, densTex: null, trTex: null,
      fb: null, densDirty: true, densAt: 0, trKey: "", loading: null, ok: false };
    const MRP_SAMPLES = (() => {   // their GetSamples23_: per stencil index the offset (box units) and density mip
      const off = [], mip = [];
      const ring = [[8, 0, 1.0 / 256 * 1.0], [16, 1, 2.5 / 256 * 0.92], [32, 2, 5.5 / 256 * 0.84], [48, 3, 11.5 / 256 * 0.76],
        [64, 4, 23.5 / 256 * 0.68], [96, 5, 47.5 / 256 * 0.6], [128, 6, 95.5 / 256 * 0.6], [160, 7, 191.5 / 256 * 0.6]];
      let i = 0;
      for (const [end, m, o] of ring) for (; i < end; i++) { off.push(o); mip.push(m); }
      for (let k = 0; k < 8; k++) { off.push((k + 1) / 256); mip.push(0); }
      for (let k = 0; k < 8; k++) { off.push((9.5 + 2 * k) / 256); mip.push(1); }
      for (let k = 0; k < 8; k++) { off.push((26.5 + 4 * k) / 256); mip.push(2); }
      for (let k = 0; k < 8; k++) { off.push((60.5 + 8 * k) / 256); mip.push(3); }
      return { off, mip };
    })();

    const MRP_COMMON = `
    const vec3 CEN = vec3(0.0, 375.0, 0.0); const float SIDE = 1600.0;
    const float ALPHA = 2.0, G = 0.8, SCATTER = ${f(cfg.albedo ?? 0.99)};
    uniform highp sampler3D uDens;
    // their MipDensityDynamic: density mip k (256 >> k texels), linear filter with a zero border, value = 64 * density
    float dm(int k, vec3 p){
      vec3 u = p + 0.5; float n = float(256 >> k);
      vec3 c = u * n;
      vec3 w3 = clamp(1.0 - max(0.5 - c, 0.0) - max(c - (n - 0.5), 0.0), 0.0, 1.0);
      float w = w3.x * w3.y * w3.z;
      if (w <= 0.0) return 0.0;
      return 64.0 * textureLod(uDens, u, float(k)).r * w;
    }
    float rayBoxDistance(vec3 p, vec3 d){
      vec3 inv = vec3(d.x == 0.0 ? 1e9 : 1.0 / d.x, d.y == 0.0 ? 1e9 : 1.0 / d.y, d.z == 0.0 ? 1e9 : 1.0 / d.z);
      vec3 a = -p * inv, b = 0.5 * inv;
      vec3 tmax = max(a + b, a - b);
      return min(tmax.x, min(tmax.y, tmax.z));
    }
    float rayBoxOffset(vec3 p, vec3 d){
      vec3 inv = vec3(d.x == 0.0 ? 1e9 : 1.0 / d.x, d.y == 0.0 ? 1e9 : 1.0 / d.y, d.z == 0.0 ? 1e9 : 1.0 / d.z);
      vec3 a = -p * inv, b = 0.4999 * inv;
      vec3 tmin = min(a + b, a - b), tmax = max(a + b, a - b);
      float tmi = max(tmin.x, max(tmin.y, tmin.z)), tma = min(tmax.x, min(tmax.y, tmax.z));
      return tma >= tmi ? max(tmi, 0.0) : -1.0;
    }`;

    // density pyramid level 0 (256^3, 6.25 m): our bake read at that voxel size (exact texels, the grids line up)
    const FS_MDENS = `#version 300 es
    precision highp float; precision highp sampler3D;
    uniform sampler3D uVol; uniform float uZ, uLod;
    out vec4 o;
    const vec3 ORIGIN = ${v3(cfg.origin)}; const vec3 BOX = ${v3(BOXV)};
    void main(){
      vec3 u = (vec3(floor(gl_FragCoord.xy), uZ) + 0.5) / 256.0 - 0.5;
      vec3 w = vec3(0.0, 375.0, 0.0) + u * 1600.0;
      vec3 t = (w - ORIGIN) / BOX;
      float d = (any(lessThan(t, vec3(0.0))) || any(greaterThan(t, vec3(1.0)))) ? 0.0 : textureLod(uVol, t, uLod).r;
      o = vec4(d, 0.0, 0.0, 1.0);
    }`;
    // their Fill_TR: transmittance to the light, level k (128 >> k texels) from density mip k + 1, 128 steps
    const FS_MTR = `#version 300 es
    precision highp float; precision highp sampler3D; precision highp int;
    ${MRP_COMMON}
    uniform int uLevel; uniform float uZ; uniform vec3 uSun;
    out vec4 o;
    void main(){
      float r = float(128 >> uLevel);
      vec3 ori = (vec3(floor(gl_FragCoord.xy), uZ) + 0.5) / r - 0.5;
      float dis = rayBoxDistance(ori, uSun), st = dis / 128.0, sum = 0.0;
      for (int i = 1; i <= 128; i++) sum += dm(uLevel + 1, ori + uSun * (st * float(i)));
      float alpha = ALPHA / pow(1.73, float(uLevel) + 1.0);
      o = vec4(exp(-sum * alpha * st), 0.0, 0.0, 1.0);
    }`;

    // Their RadiancePredict as a flat op list: 0 dense(w, b, in, out, src, dst, act) 1 sample(from, size)
    // 2 pool(pid, size) 3 scaleAdd(to, size, last) 4 add3(to, size) 5 rep3(from, to, size) 6 scPrep 7 addVec(dst, src, n)
    function mrpOps(M, R) {
      const L = (n) => M.layers[n].off, ops = [];
      const op = (...v) => { while (v.length < 8) v.push(0); ops.push(v); };
      const dense = (w, b, i, o, src, dst, act) => op(0, L(w), b ? L(b) : -1, i, o, src, dst, act);
      const block = (from, to, size, pid, last, se, names) => {
        op(1, from, size); op(2, pid, size);
        dense(se + "1W", null, 8, 8, R.TMP, R.AW, 1); dense(se + "2W", null, 8, 3, R.AW, R.AWP, 2);
        op(3, to, size, last);
        names.forEach((n, s) => dense(n + "W", n + "B", size, size, R.A + 160 * s + to, R.A2 + 160 * s + to, 1));
      };
      const st = (k) => ["L" + k, "L_Tr" + k, "L_Hg" + k], sd = (k) => ["LD" + k, "LD_Tr" + k, "LD_Hg" + k];
      block(0, 0, 8, 0, -1, "LSE0", st("01")); op(4, 0, 8);
      block(8, 8, 8, 3, 0, "LSE1", st("11")); op(5, 0, 8, 8);
      block(16, 16, 16, 6, 0, "LSE2", st("21")); op(4, 16, 16);
      block(32, 32, 16, 9, 16, "LSE3", st("31")); op(4, 32, 16);
      block(48, 48, 16, 12, 32, "LSE4", st("41")); op(5, 32, 48, 16);
      block(64, 64, 32, 15, 32, "LSE5", st("51")); op(4, 64, 32);
      block(96, 96, 32, 18, 64, "LSE6", st("61")); op(4, 96, 32);
      block(128, 128, 32, 21, 96, "LSE7", st("71")); op(4, 128, 32);
      st("81").forEach((n, s) => dense(n + "W", n + "B", 32, 32, R.A2 + 160 * s + 128, R.COMB + 32 * s, 1));
      block(160, 0, 8, 24, -1, "LDSE0", sd("01")); op(4, 0, 8);
      block(168, 8, 8, 27, 0, "LDSE1", sd("11")); op(4, 8, 8);
      block(176, 16, 8, 30, 8, "LDSE2", sd("21")); op(4, 16, 8);
      block(184, 24, 8, 33, 16, "LDSE3", sd("31")); op(4, 24, 8);
      sd("41").forEach((n, s) => dense(n + "W", n + "B", 8, 8, R.A2 + 160 * s + 24, R.COMB + 96 + 8 * s, 1));
      dense("LGGSW", "LGGSB", 3, 8, R.POOL + 72, R.XA + 120, 1);
      dense("LSEFin1W", null, 75, 16, R.POOL, R.AW, 1);
      dense("LSEFin2W", null, 16, 6, R.AW, R.AWP, 2);
      op(6);
      dense("LC0W", "LC0B", 128, 128, R.XA, R.XB, 1);
      dense("LC1W", "LC1B", 128, 64, R.XB, R.XA, 1);
      dense("LC2W", "LC2B", 64, 32, R.XA, R.XB, 1);
      dense("LXW", "LXB", 32, 16, R.XB, R.XA, 1);
      for (let r = 0; r < 6; r++) {
        dense(`LX${2 * r}W`, `LX${2 * r}B`, 16, 16, R.XA, R.XB, 1);
        dense(`LX${2 * r + 1}W`, `LX${2 * r + 1}B`, 16, 16, R.XB, R.XC, 1);
        op(7, R.XA, R.XC, 16);
      }
      dense("LX12W", "LX12B", 16, 1, R.XA, R.XB, 1);
      const offset = M.texW * M.texH;              // first texel after the weights
      const data = new Float32Array(4 + ops.length * 8);
      data[0] = ops.length;
      ops.forEach((v, k) => data.set(v, 4 + 8 * k));
      return { offset, data, n: ops.length };
    }
    function mrpShader(M) {
      const L = (n) => M.layers[n].off;
      const S = MRP_SAMPLES;
      const sph = M.sphere.map((p) => `vec3(${f(p[0])},${f(p[1])},${f(p[2])})`).join(",");
      // scratch layout (floats): raw block inputs, per-stream activations A/A2, pools, combined features, MLP
      const RAW = 0, A = 96, A2 = 576, POOL = 1056, AW = 1132, AWP = 1148, TMP = 1156, COMB = 1164, XA = 1292, XB = 1420, XC = 1548, NM = 1572;
      const ops = mrpOps(M, { RAW, A, A2, POOL, AW, AWP, TMP, COMB, XA, XB, XC });
      return `#version 300 es
    precision highp float; precision highp sampler3D; precision highp int;
    ${MRP_COMMON}
    uniform highp sampler3D uVol, uTr; uniform sampler2D uPrev, uLut, uW;
    uniform vec3 uCamPos, uCamF, uCamR, uCamU, uSun;
    uniform float uTanHalf, uAspect, uFrame, uBlend, uExposure, uDirect;
    uniform vec2 uRes; uniform int uRaw; uniform bool uSkyOn;
    uniform vec3 uLight, uLightC;               // this frame's light: the sun, or one environment direction
    out vec4 o;
    const vec3 ORIGIN = ${v3(cfg.origin)}; const vec3 BOX = ${v3(BOXV)};
    const vec3 SUN_C = ${v3(cfg.sun)};
    const int TEXW = ${M.texW};
    const float OFFS[192] = float[192](${S.off.map(f).join(",")});
    const int MIPS[192] = int[192](${S.mip.join(",")});
    const vec3 SPH[160] = vec3[160](${sph});
    const int RAW = ${RAW}, A = ${A}, A2 = ${A2}, POOL = ${POOL}, AW = ${AW}, AWP = ${AWP}, TMP = ${TMP};
    const int COMB = ${COMB}, XA = ${XA}, XB = ${XB}, XC = ${XC}, NM = ${NM}, OPS = ${ops.offset};

    float M[${NM}];
    vec3 gP, gX, gY, gZ, gL;
    uint seed;
    float rnd(){ seed = seed * 747796405u + 2891336453u; uint w = ((seed >> ((seed >> 28u) + 4u)) ^ seed) * 277803737u; return float((w >> 22u) ^ w) / 4294967296.0; }

    vec4 Wt(int t){ return texelFetch(uW, ivec2(t % TEXW, t / TEXW), 0); }
    // out[i] = act(b[i] + sum_j W[i][j] in[j]); act 0 none, 1 ReLU, 2 sigmoid; b < 0: no bias
    void dense(int w, int b, int inp, int outn, int src, int dst, int act){
      int k4 = (inp + 3) / 4;
      for (int i = 0; i < outn; i++) {
        float s = 0.0;
        if (b >= 0) { vec4 bv = Wt(b + (i >> 2)); int c = i & 3; s = c == 0 ? bv.x : c == 1 ? bv.y : c == 2 ? bv.z : bv.w; }
        int row = w + i * k4;
        for (int k = 0; k < k4; k++) {
          vec4 wv = Wt(row + k); int j = src + 4 * k;
          s += wv.x * M[j] + wv.y * M[j + 1] + wv.z * M[j + 2] + wv.w * M[j + 3];
        }
        M[dst + i] = act == 1 ? max(s, 0.0) : act == 2 ? 1.0 / (1.0 + exp(-s)) : s;
      }
    }
    float hgPi(float c){ float d = 1.0 + G * G - 2.0 * G * c; return 0.25 * (1.0 - G * G) / (d * sqrt(d)); }
    // their ShadowTerm_TRTex: transmittance-to-light mip, entry point along the light when outside the box
    float trm(int k, vec3 p){
      if (any(lessThan(p, vec3(-0.5))) || any(greaterThan(p, vec3(0.5)))) {
        float off = rayBoxOffset(p, gL);
        if (off < 0.0) return 1.0;
        p += gL * off;
      }
      return textureLod(uTr, p + 0.5, float(k)).r;
    }
    // the 3 features of stencil samples [from, from + size): log density, transmittance, phase
    void sampleBlock(int from, int size){
      for (int q = 0; q < size; q++) {
        int i = from + q; float off = OFFS[i]; int mip = MIPS[i];
        vec3 sp = i < 160 ? gP + (gX * SPH[i].x + gY * SPH[i].y + gZ * SPH[i].z) * off : gP + gL * off;
        M[RAW + q] = log(1.0 + ALPHA * dm(mip, sp) / 64.0);
        float hgv;
        if (i == 0) hgv = log(hgPi(dot(gX, gL)) + 1.0);
        else {
          vec3 md = normalize(sp - gP);
          float radius = float(1 << mip) / 256.0, ang = atan(0.5 * radius / off);
          float v = ang / (3.1415926535 * 60.0 / 180.0);
          float h0 = textureLod(uLut, vec2(dot(gX, md) * 0.5 + 0.5, v), 0.0).r, h1 = textureLod(uLut, vec2(dot(gL, md) * 0.5 + 0.5, v), 0.0).r;
          hgv = log(h0 * h1 + 1.0);
        }
        M[RAW + 32 + q] = trm(max(mip - 1, 0), sp);
        M[RAW + 64 + q] = hgv;
      }
    }
    // The network runs as a list of ops stored after the weights (op = 2 texels: type + 7 ints). One loop over
    // the list keeps the shader small: written out layer by layer it took Chrome's D3D compiler minutes.
    void poolBlock(int pid, int size){                 // AVGMAX of the 3 streams + the SE input vector
      for (int s = 0; s < 3; s++) {
        float sm = 0.0, mx = -10000.0;
        for (int q = 0; q < size; q++) { float x = M[RAW + 32 * s + q]; sm += x; mx = max(mx, x); }
        M[POOL + pid + s] = sm / float(size); M[POOL + 36 + pid + s] = mx;
        M[TMP + s] = sm / float(size); M[TMP + 3 + s] = mx;
      }
    }
    void scaleAdd(int to, int size, int last){         // X_ValA = X_Val * se (+ previous block output)
      for (int s = 0; s < 3; s++) for (int q = 0; q < size; q++)
        M[A + 160 * s + to + q] = M[RAW + 32 * s + q] * M[AWP + s] + (last >= 0 ? M[A2 + 160 * s + last + q] : 0.0);
    }
    void add3(int to, int size){ for (int s = 0; s < 3; s++) for (int q = 0; q < size; q++) M[A2 + 160 * s + to + q] += M[RAW + 32 * s + q]; }
    void rep3(int from, int to, int size){
      for (int s = 0; s < 3; s++) for (int q = 0; q < size; q++) {
        M[A2 + 160 * s + from + q] = M[A2 + 160 * s + to + q]; M[A2 + 160 * s + to + q] = M[RAW + 32 * s + q];
      }
    }
    void scPrep(){                                     // final squeeze-excitation over the 6 feature groups
      for (int i = 0; i < 120; i++) { int g = i < 96 ? i / 32 : 3 + (i - 96) / 8; M[XA + i] = M[COMB + i] * M[AWP + g]; }
    }
    void addVec(int dst, int src, int n){ for (int i = 0; i < n; i++) M[dst + i] += M[src + i]; }
    // their RadiancePredict (multiple scattering of the sun at gP, viewed along gX)
    float predict(){
      int nm = NM + int(Wt(OPS).y);                    // (+0 read from the texture: keeps the compiler from unrolling)
      for (int i = 0; i < nm; i++) M[i] = 0.0;
      float gamma = acos(clamp(dot(gX, gL), -1.0, 1.0));
      float srp = pow(SCATTER / 1.001, 4.0);
      M[TMP + 6] = G; M[TMP + 7] = gamma;
      M[POOL + 72] = G; M[POOL + 73] = gamma; M[POOL + 74] = srp;
      int nops = int(Wt(OPS).x);
      for (int k = 0; k < nops; k++) {
        vec4 a = Wt(OPS + 1 + 2 * k), b = Wt(OPS + 2 + 2 * k);
        int t = int(a.x), p1 = int(a.y), p2 = int(a.z), p3 = int(a.w), p4 = int(b.x), p5 = int(b.y), p6 = int(b.z), p7 = int(b.w);
        if (t == 0) dense(p1, p2, p3, p4, p5, p6, p7);
        else if (t == 1) sampleBlock(p1, p2);
        else if (t == 2) poolBlock(p1, p2);
        else if (t == 3) scaleAdd(p1, p2, p3);
        else if (t == 4) add3(p1, p2);
        else if (t == 5) rep3(p1, p2, p3);
        else if (t == 6) scPrep();
        else addVec(p1, p2, p3);
      }
      return max(exp(M[XB]) - 1.0, 0.0) * srp;
    }
    float densU(vec3 p){       // full-resolution density (their Density), value 64 * density
      vec3 t = (CEN + p * SIDE - ORIGIN) / BOX;
      if (any(lessThan(t, vec3(0.0))) || any(greaterThan(t, vec3(1.0)))) return 0.0;
      return 64.0 * textureLod(uVol, t, 0.0).r;
    }
    const float SMAX = 64.0 * ALPHA;
    // their Tr: ratio tracking down to 0.5, then delta tracking
    float transmittance(vec3 p, vec3 d, float dis){
      float tr = 1.0, t = 0.0;
      for (int n = 0; n < 4096; n++) {
        t -= log(1.0 - rnd()) / SMAX;
        if (t > dis) return tr;
        float S = densU(p + d * t) * ALPHA;
        if (tr > 0.5) tr *= 1.0 - max(0.0, S / SMAX);
        else if (rnd() < max(0.0, S / SMAX)) return 0.0;
      }
      return tr;
    }
    vec3 aces(vec3 x){ return clamp((x*(2.51*x+0.03))/(x*(2.43*x+0.59)+0.14), 0.0, 1.0); }
    vec3 srgb(vec3 c){ c = clamp(c, 0.0, 1.0); return mix(12.92*c, 1.055*pow(c, vec3(1.0/2.4)) - 0.055, step(0.0031308, c)); }
    vec3 sky(vec3 d){
      vec3 zen = vec3(0.13,0.19,0.32), hor = vec3(0.25,0.30,0.39), gnd = vec3(0.16,0.17,0.20);
      vec3 c = d.y >= 0.0 ? mix(hor, zen, sqrt(clamp(d.y,0.0,1.0))) : mix(hor, gnd, pow(clamp(-d.y*4.0,0.0,1.0), 0.6));
      float cs = clamp(dot(d, uSun), 0.0, 1.0);
      c += SUN_C / 8.0 * (0.5 * pow(cs, 48.0) + 0.08 * pow(cs, 8.0));
      if (dot(d, uSun) > 0.99994517) c += SUN_C * 4.0;
      return c;
    }
    void basis(vec3 v1, out vec3 v2, out vec3 v3){
      float z = rnd() * 2.0 - 1.0, ph = rnd() * 6.2831853;
      vec3 r = vec3(sqrt(max(0.0, 1.0 - z * z)) * vec2(cos(ph), sin(ph)), z);
      if (abs(dot(r, v1)) > 0.99) r = abs(v1.x) < 0.9 ? vec3(1, 0, 0) : vec3(0, 1, 0);
      v2 = normalize(cross(v1, r)); v3 = cross(v2, v1);
    }
    void main(){
      vec2 fc = gl_FragCoord.xy;
      seed = uint(fc.x) * 1973u + uint(fc.y) * 9277u + uint(uFrame) * 26699u + 1u; rnd(); rnd();
      vec2 ndc = (fc + vec2(rnd(), rnd())) / uRes * 2.0 - 1.0;
      vec3 rd = normalize(uCamF + ndc.x * uTanHalf * uAspect * uCamR + ndc.y * uTanHalf * uCamU);
      vec3 ro = (uCamPos - CEN) / SIDE;
      gL = uLight; gX = rd;
      float v = 0.0; bool hit = false;
      float off = rayBoxOffset(ro, rd);
      if (off >= 0.0) {                           // their GetSamplePoint: one free-flight sample
        vec3 e = ro + rd * off;
        float maxd = rayBoxDistance(e, rd), t = 0.0;
        for (int n = 0; n < 4096; n++) {
          t -= log(1.0 - rnd()) / SMAX;
          if (t > maxd) break;
          if (rnd() < densU(e + rd * t) * ALPHA / SMAX) { hit = true; break; }
        }
        if (hit) {
          gP = e + rd * t;
          basis(gX, gY, gZ);
          float ms = predict();
          float ss = transmittance(gP, gL, rayBoxDistance(gP, gL)) * hgPi(dot(gX, gL));
          v = (ms + ss) * SCATTER / 3.14159265;   // their units are pi x ours
        }
      }
      vec4 c;
      if (uRaw == 1) c = vec4(v, hit ? 0.0 : 1.0, 0.0, 1.0);    // sun radiance (our units), transmittance sample
      else {
        vec3 col = hit ? uLightC * v : (uSkyOn ? sky(rd) : vec3(0.0));
        c = vec4(uDirect > 0.5 ? srgb(aces(col * uExposure)) : col, 1.0);
      }
      o = mix(texelFetch(uPrev, ivec2(fc), 0), c, uBlend);
    }`;
    }

    function mrpTex3D(n, levels) {
      const t = gl.createTexture();
      gl.activeTexture(gl.TEXTURE7); gl.bindTexture(gl.TEXTURE_3D, t);
      gl.texStorage3D(gl.TEXTURE_3D, levels, gl.R16F, n, n, n);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_NEAREST);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      for (const w of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, w, gl.CLAMP_TO_EDGE);
      return t;
    }
    async function mrpLoad() {
      if (MRP.loading) return MRP.loading;
      MRP.loading = (async () => {
        if (!floatTargets) throw new Error("MRPNN needs float render targets (EXT_color_buffer_float).");
        const M = await (await fetch("mrpnn.json")).json();
        const b64 = (s) => { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return u.buffer; };
        MRP.cfg = M;
        MRP.wTex = gl.createTexture(); gl.activeTexture(gl.TEXTURE7); gl.bindTexture(gl.TEXTURE_2D, MRP.wTex);
        const RR = { RAW: 0, A: 96, A2: 576, POOL: 1056, AW: 1132, AWP: 1148, TMP: 1156, COMB: 1164, XA: 1292, XB: 1420, XC: 1548 };
        const ops = mrpOps(M, RR), wts = new Float32Array(b64(M.weights));
        const rowsOps = Math.ceil(ops.data.length / 4 / M.texW), all = new Float32Array(M.texW * (M.texH + rowsOps) * 4);
        all.set(wts); all.set(ops.data, M.texW * M.texH * 4);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, M.texW, M.texH + rowsOps, 0, gl.RGBA, gl.FLOAT, all);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        MRP.lutTex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, MRP.lutTex);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16F, M.lutSize, M.lutSize, 0, gl.RED, gl.HALF_FLOAT, new Uint16Array(b64(M.lut)));
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        MRP.densTex = mrpTex3D(256, 9);
        MRP.trTex = mrpTex3D(128, 8);
        MRP.trEnv = mrpTex3D(128, 8);        // scratch: the environment direction picked this frame
        MRP.fb = gl.createFramebuffer();
        await new Promise((r) => setTimeout(r, 30));
        // compiled in the background (KHR_parallel_shader_compile): the network shader takes Chrome's D3D
        // compiler ~25 s the first time (then it is cached), and a blocking link would freeze the page
        const par = gl.getExtension("KHR_parallel_shader_compile");
        async function programAsync(name, fs) {
          const mk = (type, src) => { const sh = gl.createShader(type); gl.shaderSource(sh, src); gl.compileShader(sh); return sh; };
          const vs = mk(gl.VERTEX_SHADER, VS), fsh = mk(gl.FRAGMENT_SHADER, fs), p = gl.createProgram();
          gl.attachShader(p, vs); gl.attachShader(p, fsh); gl.linkProgram(p);
          if (par) while (!gl.getProgramParameter(p, par.COMPLETION_STATUS_KHR)) await new Promise((r) => setTimeout(r, 100));
          if (!gl.getProgramParameter(p, gl.LINK_STATUS))
            throw new Error(name + ": " + (gl.getShaderInfoLog(fsh) || gl.getProgramInfoLog(p) || "link failed"));
          const u = {}, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
          for (let i = 0; i < n; i++) { const nm = gl.getActiveUniform(p, i).name; u[nm] = gl.getUniformLocation(p, nm); }
          return { p, u };
        }
        [MRP.PD, MRP.PT, MRP.P] = await Promise.all([programAsync("density pyramid", FS_MDENS),
          programAsync("transmittance", FS_MTR), programAsync("network", mrpShader(M))]);
        MRP.ok = true;
      })();
      return MRP.loading;
    }
    function mrpBindDens(p, unit) {
      gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_3D, MRP.densTex); gl.uniform1i(p.u.uDens, unit);
    }
    // density pyramid from the current bake; then the transmittance volumes for the current sun
    function mrpPrepare(sun) {
      const now = performance.now();
      if (MRP.densDirty && now - MRP.densAt > 120) {
        gl.useProgram(MRP.PD.p);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, volTex); gl.uniform1i(MRP.PD.u.uVol, 0);
        gl.uniform1f(MRP.PD.u.uLod, Math.log2(6.25 / RES[st().curRes].voxel));
        gl.bindFramebuffer(gl.FRAMEBUFFER, MRP.fb); gl.viewport(0, 0, 256, 256);
        for (let z = 0; z < 256; z++) {
          gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, MRP.densTex, 0, z);
          gl.uniform1f(MRP.PD.u.uZ, z); gl.drawArrays(gl.TRIANGLES, 0, 3);
        }
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.activeTexture(gl.TEXTURE7); gl.bindTexture(gl.TEXTURE_3D, MRP.densTex); gl.generateMipmap(gl.TEXTURE_3D);
        MRP.densDirty = false; MRP.densAt = now; MRP.trKey = ""; reset();
      }
      const key = sun.map((v) => v.toFixed(6)).join(",");
      if (key !== MRP.trKey) { mrpBuildTr(MRP.trTex, sun); MRP.trKey = key; }
    }
    // their Fill_TR for one light direction, all 8 levels
    function mrpBuildTr(tex, dir) {
      gl.useProgram(MRP.PT.p); mrpBindDens(MRP.PT, 7);
      gl.uniform3fv(MRP.PT.u.uSun, dir);
      gl.bindFramebuffer(gl.FRAMEBUFFER, MRP.fb);
      for (let k = 0; k < 8; k++) {
        const r = 128 >> k; gl.viewport(0, 0, r, r); gl.uniform1i(MRP.PT.u.uLevel, k);
        for (let z = 0; z < r; z++) {
          gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, tex, k, z);
          gl.uniform1f(MRP.PT.u.uZ, z); gl.drawArrays(gl.TRIANGLES, 0, 3);
        }
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    }
    // Environment light the way their renderer does it (VolumeRender::Render with an HDRI): each frame, with
    // probability ENV_RATE the whole frame is lit by ONE direction drawn uniformly over the sphere, with
    // colour = environment radiance there x 4 pi / ENV_RATE (pdf 1 / 4 pi); otherwise by the sun, x 1 / (1 - ENV_RATE).
    // Averaged over frames this is sun + sky + ground. The environment is our lighting model: uniform sky
    // radiance above the horizon, uniform ground radiance below. Each environment frame rebuilds the
    // transmittance pyramid for its direction (into a second texture, so the sun's stays cached).
    const ENV_RATE = 0.5;
    let envIdx = 0;
    function mrpLight(sun) {
      if (!$("skyOn").checked || st().rawSun) return { dir: sun, col: cfg.sun, tex: MRP.trTex };
      if (Math.random() >= ENV_RATE) return { dir: sun, col: cfg.sun.map((c) => c / (1 - ENV_RATE)), tex: MRP.trTex };
      envIdx++;                                    // R2 low-discrepancy sequence -> uniform sphere
      const u = (0.5 + envIdx * 0.7548776662) % 1, v = (0.5 + envIdx * 0.5698402910) % 1;
      const z = 2 * u - 1, ph = 2 * Math.PI * v, rr = Math.sqrt(1 - z * z);
      const dir = [rr * Math.cos(ph), z, rr * Math.sin(ph)];
      const L = z > 0 ? cfg.sky : cfg.ground;
      mrpBuildTr(MRP.trEnv, dir);
      return { dir, col: L.map((c) => c * 4 * Math.PI / ENV_RATE), tex: MRP.trEnv };
    }
    function mrpDraw(B, sun, dst, src) {
      const { rw, rh, frame, nAcc, rawSun } = st();
      const lt = mrpLight(sun);
      const P = MRP.P, U = P.u;
      gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fb); gl.viewport(0, 0, rw, rh);
      gl.useProgram(P.p);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, volTex); gl.uniform1i(U.uVol, 0);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, src.tex); gl.uniform1i(U.uPrev, 1);
      mrpBindDens(P, 7);
      gl.activeTexture(gl.TEXTURE8); gl.bindTexture(gl.TEXTURE_3D, lt.tex); gl.uniform1i(U.uTr, 8);
      gl.activeTexture(gl.TEXTURE9); gl.bindTexture(gl.TEXTURE_2D, MRP.lutTex); gl.uniform1i(U.uLut, 9);
      gl.activeTexture(gl.TEXTURE10); gl.bindTexture(gl.TEXTURE_2D, MRP.wTex); gl.uniform1i(U.uW, 10);
      gl.uniform3fv(U.uCamPos, B.pos); gl.uniform3fv(U.uCamF, B.F); gl.uniform3fv(U.uCamR, B.R); gl.uniform3fv(U.uCamU, B.U);
      gl.uniform3fv(U.uSun, sun); gl.uniform3fv(U.uLight, lt.dir); gl.uniform3fv(U.uLightC, lt.col);
      gl.uniform1f(U.uTanHalf, Math.tan(rad(cam.fov) / 2)); gl.uniform1f(U.uAspect, rw / rh);
      gl.uniform1f(U.uFrame, frame % 65536); gl.uniform1f(U.uBlend, 1 / (nAcc + 1));
      gl.uniform1f(U.uExposure, +ui.expo.value); gl.uniform1f(U.uDirect, floatTargets ? 0 : 1);
      gl.uniform2f(U.uRes, rw, rh); gl.uniform1i(U.uRaw, rawSun ? 1 : 0); gl.uniform1i(U.uSkyOn, $("skyOn").checked ? 1 : 0);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

  return { MRP, load: mrpLoad, prepare: mrpPrepare, draw: mrpDraw, mrpShader, FS_MTR, FS_MDENS };
};
