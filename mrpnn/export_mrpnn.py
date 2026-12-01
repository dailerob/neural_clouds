"""Pack MRPNN (Hu et al. 2023) for the WebGL viewer: viewer/mrpnn.json.

* weights: every array of their NNWeight.cuh, each matrix stored row by row (rows = outputs) with rows padded to a
  multiple of 4 floats, in an RGBA32F texture (base64 float32); "layers" gives each array's first texel
* sphere: the 160 fixed sample directions of their stencil (Spn0..SpVn7 in vector.cu), in the per-pixel frame
* lut: their 512x512 phase-integral table for g = 0.8 (dumped from their own Fill_Hg with
  `bench_mrpnn.exe lut 0.8 ...`), float16

python mrpnn/export_mrpnn.py
"""
import base64
import json
import os
import re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
UP = os.path.join(HERE, "upstream", "core")
ROOT = os.path.dirname(HERE)
TEX_W = 1024

src = open(os.path.join(UP, "NNWeight.cuh")).read()
arrays = {m.group(1): np.array([float(v) for v in m.group(3).replace("\n", "").split(",") if v.strip()], np.float32)
          for m in re.finditer(r"float\s+(\w+)\[(\d+)\]\s*=\s*\{([^}]*)\}", src)}

S_MAIN = [8, 8, 16, 16, 16, 32, 32, 32, 32]          # block widths L01..L81


def fan_in(name):
    """Number of inputs of each weight matrix (from radiancePredict.cu)."""
    m = re.fullmatch(r"L(?:_Tr|_Hg)?(\d)1W", name)
    if m:
        return S_MAIN[int(m.group(1))]
    if re.fullmatch(r"LD(?:_Tr|_Hg)?\d1W", name):
        return 8
    if re.fullmatch(r"L(?:D)?SE\d1W", name) or re.fullmatch(r"L(?:D)?SE\d2W", name):
        return 8
    return {"LSEFin1W": 75, "LSEFin2W": 16, "LGGSW": 3, "LC0W": 128, "LC1W": 128, "LC2W": 64, "LXW": 32}.get(
        name, 16 if re.fullmatch(r"LX\d+W", name) else None)


texels, layers = [], {}
off = 0
for name, a in arrays.items():
    if name.endswith("W"):
        k = fan_in(name)
        assert k and a.size % k == 0, (name, a.size, k)
        rows = a.reshape(-1, k)
        k4 = (k + 3) // 4 * 4
        pad = np.zeros((rows.shape[0], k4), np.float32); pad[:, :k] = rows
        flat = pad.reshape(-1)
        layers[name] = dict(off=off, out=rows.shape[0], inp=k)
    else:                                               # bias
        flat = np.zeros((a.size + 3) // 4 * 4, np.float32); flat[:a.size] = a
        layers[name] = dict(off=off, out=a.size)
    texels.append(flat)
    off += flat.size // 4
W = np.concatenate(texels)
rows = (off + TEX_W - 1) // TEX_W
tex = np.zeros(rows * TEX_W * 4, np.float32); tex[:W.size] = W

vsrc = open(os.path.join(UP, "vector.cu")).read()
sphere = []
for tab in ("Spn0", "Spn1", "Spn2", "Spn3", "Spn4", "SpVn5", "SpVn6", "SpVn7"):
    body = re.search(tab + r"\[\d+\]\s*=\s*\{(.*?)\};", vsrc, re.S).group(1)
    sphere += [[float(x) for x in t.split(",")] for t in re.findall(r"float3\{([^}]*)\}", body)]
assert len(sphere) == 160, len(sphere)

lut = np.fromfile(os.path.join(ROOT, "out", "diag", "mrpnn", "hglut_0.8.bin"), np.float32).reshape(512, 512)

b64 = lambda x: base64.b64encode(x.tobytes()).decode()
out = dict(source="github.com/What-a-stupid-username/MRPNN (GPL-3.0), weights unchanged",
           texW=TEX_W, texH=rows, weights=b64(tex), layers=layers, sphere=sphere,
           lutSize=512, lutG=0.8, lut=b64(lut.astype(np.float16)), nParams=int(sum(a.size for a in arrays.values())))
path = os.path.join(ROOT, "viewer", "mrpnn.json")
json.dump(out, open(path, "w"))
print(f"{len(arrays)} arrays, {out['nParams']} parameters, texture {TEX_W}x{rows}, {os.path.getsize(path) / 1e6:.2f} MB -> {path}")
