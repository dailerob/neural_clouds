"""Where does each method's error sit: bright vs dark cloud pixels (sun only, vs our 1024 spp path tracer).
Pixels are split into brightness quartiles of the path-traced image; per quartile: mean relative bias and
relative RMSE (both / that quartile's mean). Our path-traced noise is in both columns equally.
python mrpnn/error_by_brightness.py -> out/diag/mrpnn/error_by_brightness.json"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_mrpnn import *   # noqa
import common

if __name__ == "__main__":
    refs = dict(np.load(os.path.join(OUT, "diag", "tau", f"refs_{REF_SPP}.npz")))
    wfile = os.path.join(OUT, "diag", "tau", os.environ["WEIGHTS"]) if os.environ.get("WEIGHTS") else common.weights_base()
    W_dev = cuda.to_device(np.load(wfile + ".npy").astype(np.float32))
    SKIP_MRP = os.environ.get("SKIP_MRPNN") == "1"
    scenes = {k: Scene(S) for k, S in SCENES.items()}
    out = {}
    for name, sc, cp, tg, sun, fov, W, H in VIEWS:
        if not any(k in name for k in ("sun   0", "sun 180", "tower backlit", "tower into-sun", "rim")):
            continue
        ours, dirs, _ = time_ours(scenes[sc], W_dev, cp, tg, sun, W, H, fov, reps=1)
        mrp = ours[:, 0] if SKIP_MRP else run_mrpnn(export_volume(sc, scenes[sc]), cp, dirs, W, H, sun, 1024, tag="eb")[0]
        ref = refs[name]
        m = ref[:, 3] < 0.05                         # opaque cloud interior
        r = ref[m, 0]
        q = np.quantile(r, [0, 0.25, 0.5, 0.75, 1.0])
        rows = []
        for k in range(4):
            sel = (r >= q[k]) & (r <= q[k + 1])
            row = {"quartile": k + 1, "mean_ref": float(r[sel].mean())}
            for nm, img in (("ours", ours[m, 0]), ("mrpnn", mrp[m])):
                d = img[sel] - r[sel]
                row[nm + "_bias"] = float(d.mean() / r[sel].mean())
                row[nm + "_rel_rmse"] = float(np.sqrt((d ** 2).mean()) / r[sel].mean())
            rows.append(row)
        out[name] = rows
        print(name)
        for row in rows:
            print(f"  Q{row['quartile']} (mean {row['mean_ref']:.4f}): ours bias {row['ours_bias']:+.3f} rmse {row['ours_rel_rmse']:.3f} | "
                  f"MRPNN bias {row['mrpnn_bias']:+.3f} rmse {row['mrpnn_rel_rmse']:.3f}", flush=True)
    json.dump(out, open(os.path.join(D, f"error_by_brightness{'_' + os.environ['WEIGHTS'] if os.environ.get('WEIGHTS') else ''}.json"), "w"), indent=1)
