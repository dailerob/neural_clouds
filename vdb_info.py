"""Summarise .vdb files (grid names, voxel size, bounding box, value range) without loading voxels.
Needs an OpenVDB Python module; Blender bundles one:
  "C:/Program Files/Blender Foundation/Blender 4.5/4.5/python/bin/python.exe" vdb_info.py <folder or files...>
Prints one JSON line per grid.
"""
import glob
import json
import os
import sys

import openvdb as vdb

paths = []
for a in sys.argv[1:]:
    paths += sorted(glob.glob(os.path.join(a, "**", "*.vdb"), recursive=True)) if os.path.isdir(a) else [a]
for p in paths:
    try:
        grids = vdb.readAllGridMetadata(p)
    except Exception as e:
        print(json.dumps(dict(file=p, error=str(e)))); continue
    for g in grids:
        md = {k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in g.metadata.items()}
        try:
            vs = list(g.transform.voxelSize())
        except Exception:
            vs = None
        print(json.dumps(dict(file=os.path.relpath(p, os.path.dirname(sys.argv[1].rstrip("/\\"))), size_mb=round(os.path.getsize(p) / 1e6, 1),
                              grid=g.name, type=md.get("value_type"), voxel=vs, bbox_min=md.get("file_bbox_min"),
                              bbox_max=md.get("file_bbox_max"), voxels=md.get("file_voxel_count"), cls=md.get("class"))), flush=True)
