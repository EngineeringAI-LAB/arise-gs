#!/bin/bash
# Run ARISE-GS on the example objects in examples/ and render the results.
# usage: scripts/run_examples.sh [OUT_DIR=out/examples] [NAME ...]      (default: every example)
#   needs the DQN Curator server (scripts/serve_dqn.sh)
#   OUT_DIR/flat/<name>/ = result, OUT_DIR/preview/<name>.png = input | parts | parts moved along their joints
source "$(dirname "$0")/common.sh"
OUT=$(readlink -m "${1:-$ROOT/out/examples}"); shift || true
NAMES=("$@"); [ ${#NAMES[@]} -eq 0 ] && NAMES=($(ls "$ROOT/examples" | grep -v '\.'))
mkdir -p "$OUT/preview"
$ARISE_PY - "$OUT/objects.json" "$ROOT/examples" "${NAMES[@]}" <<'PY'
import json, sys
from pathlib import Path
out, root, names = sys.argv[1], Path(sys.argv[2]).resolve(), sys.argv[3:]
json.dump({"objects": [{"id": n, "asset": str(root / n / "gs.ply")} for n in names]}, open(out, "w"), indent=1)
PY
"$ROOT/scripts/run.sh" "$OUT/objects.json" "$OUT" ${ARISE_LANES:-4}
for n in "${NAMES[@]}"; do
  [ -f "$OUT/flat/$n/articulation.json" ] || { echo "$n: no result (see $OUT/logs/$n.log)"; continue; }
  CUDA_VISIBLE_DEVICES=$GPU GS_RENDER_CACHE= GS_RENDER_PYTHON=$(command -v $ARISE_PY) \
    $ARISE_PY "$ROOT/scripts/show_result.py" "$ROOT/examples/$n/gs.ply" "$OUT/flat/$n" "$OUT/preview/$n.png" --size 384
done
