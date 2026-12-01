"""Convert every cloud VDB in a downloads folder for the viewer (and the path tracer), grouped by collection.

  "C:/Program Files/Blender Foundation/Blender 4.5/4.5/python/bin/python.exe" vdb_batch.py [root] [--only TEXT] [--force]

root defaults to ~/Downloads. Recognised layouts:
  wdas_cloud/**/wdas_cloud_quarter.vdb            -> "wdas" (Disney cloud, CC BY-SA 3.0)
  clouds1/cloud-NNN.vdb                           -> "cNNN"
  clouds_hr/vdb/cloud_<kind>_<n>_size_<s>.vdb     -> "<kind>_<n>_size_<s>"  (also cloud_cumulus_hero)
  <Seq>_Quarter/<Seq>/fNNN/<Seq>.fNNN.quarter.vdb -> time sequences of wide storm fields: "<seq>_fNNN", one storm
      cell cropped with the window the last frame picks (vdb_convert --crop auto), the same window and scale for
      every frame so a frame slider shows it growing in place; plus "<seq>_field", the whole last frame squeezed
      into the box (a thin sheet: the fields are tens of km wide and ~12 km tall)
Already-converted volumes (same name, source and group, file present) are skipped unless --force.
Each entry gets group/label/frame in viewer/volumes/index.json; the viewer lists them by group.
"""
import argparse
import glob
import json
import os
import re
import time

import numpy as np
import openvdb as vdb

import vdb_convert as vc

WDAS_CREDIT = "Walt Disney Animation Studios cloud data set, CC BY-SA 3.0"


def jobs(root):
    out = []
    for p in glob.glob(os.path.join(root, "wdas_cloud", "**", "wdas_cloud_quarter.vdb"), recursive=True)[:1]:
        out.append(dict(path=p, name="wdas", group="Disney cloud", label="Disney cloud (WDAS)", credit=WDAS_CREDIT))
    for p in sorted(glob.glob(os.path.join(root, "clouds1", "cloud-*.vdb"))):
        n = re.search(r"cloud-(\d+)", p).group(1)
        out.append(dict(path=p, name="c" + n, group="clouds1", label=f"clouds1 / {n}"))
    for p in sorted(glob.glob(os.path.join(root, "clouds_hr", "vdb", "cloud_*.vdb"))):
        n = os.path.splitext(os.path.basename(p))[0][len("cloud_"):]
        lab = re.sub(r"_(\d+)_size_(\d+)$", r" \1 · size \2", n).replace("_", " ")
        out.append(dict(path=p, name=n, group="clouds_hr", label=f"clouds_hr / {lab}"))
    seqs = {}
    for p in glob.glob(os.path.join(root, "*_Quarter", "*", "f*", "*.quarter.vdb")):
        m = re.match(r"(.+)\.f(\d+)\.quarter\.vdb$", os.path.basename(p))
        if m:
            seqs.setdefault(m.group(1), []).append((int(m.group(2)), p))
    for seq, fr in sorted(seqs.items()):
        out.append(dict(seq=seq, frames=sorted(fr)))
    return out


def bbox_y(path):
    g = vdb.readAllGridMetadata(path)
    g = next(x for x in g if x.name == "density")
    lo = [int(v) for v in re.findall(r"-?\d+", str(g.metadata["file_bbox_min"]))]
    hi = [int(v) for v in re.findall(r"-?\d+", str(g.metadata["file_bbox_max"]))]
    return hi[1] - lo[1] + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default=os.path.join(os.path.expanduser("~"), "Downloads"))
    ap.add_argument("--only", default=""); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    ip = os.path.join(vc.ROOT, "viewer", "volumes", "index.json")
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:7.1f}s] {s}", flush=True)

    def done(name, source, group):
        idx = json.load(open(ip)) if os.path.exists(ip) else []
        e = next((e for e in idx if e["name"] == name), None)
        return (not a.force and e is not None and e.get("source") == source and e.get("group") == group
                and os.path.exists(os.path.join(vc.ROOT, "viewer", "volumes", e["file"])))

    def run(**kw):
        name = kw["name"]
        if a.only and a.only.lower() not in (name + kw.get("label", "")).lower():
            return
        if done(name, os.path.basename(kw["path"]), kw.get("group", "")):
            log(f"skip {name} (converted)"); return
        t = time.time()
        try:
            e = vc.convert(kw.pop("path"), quiet=True, **kw)
            log(f"{name}: {e['size_m']} m, {e['mb']:.1f} MB ({time.time() - t:.0f}s)")
        except Exception as ex:                                  # keep going: one bad file shouldn't stop the batch
            log(f"FAILED {name}: {ex!r}")

    for j in jobs(a.root):
        if "seq" not in j:
            run(**j); continue
        seq, frames = j["seq"], j["frames"]
        pretty = seq.replace("_", " ").replace("Field", "field")
        key = seq.lower()
        if a.only and a.only.lower() not in (key + pretty).lower():
            continue
        last = frames[-1][1]
        g = vdb.read(last, "density")
        lo, hi = (np.array(v) for v in g.evalActiveVoxelBoundingBox())
        vs = float(g.transform.voxelSize()[0])
        wlo, whi = vc.auto_window(g, lo, hi, 1300.0, log)
        del g
        # one scale for the whole sequence: fit the window across, and the tallest frame up
        ey = max(bbox_y(p) for _, p in frames)
        s = vc.fit_scale(np.array([whi[0] - wlo[0] + 1, ey, whi[2] - wlo[2] + 1]) * vs)
        win = f"idx:{wlo[0]},{whi[0]},{wlo[2]},{whi[2]}"
        for f, p in frames:
            run(path=p, name=f"{key}_f{f:03d}", group="Storm fields", label=f"{pretty} · storm cell", frame=f,
                crop=win, m_per_unit=s)
        run(path=last, name=f"{key}_field", group="Storm fields", label=f"{pretty} · whole field, flattened",
            frame=None)
    idx = json.load(open(ip))
    log(f"done: {len(idx)} volumes, {sum(e.get('mb', 0) for e in idx):.0f} MB")


if __name__ == "__main__":
    main()
