"""Write an OBJECTS.json for run.sh from an object-id list and a folder of 3DGS assets.

    python scripts/make_objects.py data/arise_gs_s100_objects.csv ASSET_ROOT out.json
ASSET_ROOT/<object_id>/gs.ply must exist for every object.
"""
import csv
import json
import sys
from pathlib import Path

ids = [r["object_id"] for r in csv.DictReader(open(sys.argv[1]))]
root = Path(sys.argv[2]).resolve()
objs = [{"id": i, "asset": str(root / i / "gs.ply")} for i in ids]
missing = [o["asset"] for o in objs if not Path(o["asset"]).exists()]
if missing:
    sys.exit(f"{len(missing)} assets missing, e.g. {missing[0]}")
json.dump({"objects": objs}, open(sys.argv[3], "w"), indent=1)
print(len(objs), "objects ->", sys.argv[3])
