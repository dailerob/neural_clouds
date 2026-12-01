"""Export the baked density volumes (one per cloud in cloud.SHAPES) + trained weights for the viewer."""
import json
import os
import numpy as np

import cloud
import kernels as K
from common import OUT, SUN_RGB, SKY_RGB, GND_RGB, EXPOSURE, BSPLINE_MIN_RADIUS, net_meta, load_weights, WEIGHTS_DIR

VIEW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "viewer")
os.makedirs(VIEW, exist_ok=True)

# The viewer bakes the density volume itself on the GPU from these shape descriptions
# (same SDF and noise hash as cloud.py), so a shape can be edited live.
LABELS = {"cumulus": "Cumulus", "tower": "Tower", "blob": "Clay ball"}
shapes = [dict(name=n, label=LABELS.get(n, n), shape=cloud.shape_to_json(S)) for n, S in cloud.SHAPES.items()]
for f in os.listdir(VIEW):                       # volumes are no longer shipped
    if f.startswith("cloud_") and f.endswith(".b64.txt"):
        os.remove(os.path.join(VIEW, f))

W = load_weights()
cfg = dict(
    dims=list(cloud.DIMS), origin=list(cloud.ORIGIN), voxel=cloud.V0, sigma=cloud.SIGMA,
    radii=K.RADII.tolist(), sunOffset=float(K.SUN_OFFSET),
    bsplineMinRadius=BSPLINE_MIN_RADIUS, levels=cloud.NLEVELS,
    sun=SUN_RGB.tolist(), sky=SKY_RGB.tolist(), ground=GND_RGB.tolist(), exposure=EXPOSURE,
    shapes=shapes, trainedOn=["cumulus"], edge=cloud.EDGE,
    albedo=cloud.ALBEDO, g=cloud.G,
    singleScatter=net_meta().get("single_scatter", "network"),
    inputs=net_meta().get("inputs", 13),
    sunMarch=dict(n=net_meta().get("sun_march_n", 48), m=net_meta().get("sun_march_m", 1536)),
    gate=(dict(k=net_meta()["gate_k"], gap=net_meta().get("gate_gap_m", 60))
          if net_meta().get("sun_gate") == "diffuse" else None),   # "march": exact-formula first bounce
    weights=[float(x) for x in W],
)
# extra networks the viewer can switch to (same inputs, own weights and gate strength)
VARIANTS = [("dark", "Ours, dark-weighted loss (c = 0.3)", "weights_darksun_03", "weights_dark")]
cfg["variants"] = {}
for key, label, wf, shipped in VARIANTS:
    base = os.path.join(OUT, "diag", "tau", wf)         # trained here (train.py with SAVE_AS), else the shipped copy
    if not os.path.exists(base + ".npy"):
        base = os.path.join(WEIGHTS_DIR, shipped)
    if not os.path.exists(base + ".npy"):
        continue
    m = json.load(open(base + "_meta.json"))
    assert m.get("inputs") == cfg["inputs"] and m.get("sun_gate") == net_meta().get("sun_gate"), wf
    cfg["variants"][key] = dict(label=label, gate=dict(k=m["gate_k"], gap=m.get("gate_gap_m", 60)) if m.get("sun_gate") == "diffuse" else None,
                                loss=dict(dark_c=m.get("loss_dark_c"), ref=m.get("loss_dark_ref"), channels=m.get("loss_dark_channels")),
                                weights=[float(x) for x in np.load(base + ".npy").astype(np.float32)])
with open(os.path.join(VIEW, "weights.json"), "w") as f:
    json.dump(cfg, f)
