#!/bin/bash
# Recover parts and joints of closed-state 3DGS objects.
# usage: scripts/run.sh OBJECTS.json OUT_DIR [LANES=4]
#   OBJECTS.json = {"objects": [{"id": "...", "asset": "/abs/path/gs.ply"}, ...]}
#   OUT_DIR/flat/<id>/{part_labels.npy, articulation.json} = the Parameterized 3DGS; OUT_DIR/objects/<id>/ = steps, receipts, decisions, cost
source "$(dirname "$0")/common.sh"
OBJS=$(readlink -f "$1"); OUT=$(readlink -m "$2"); LANES=${3:-4}
need_servers
mkdir -p "$OUT"
cd "$CODE" && env "${RUN_ENV[@]}" $ARISE_PY loop.py many "$OBJS" --out "$OUT" --lanes $LANES --gpus $GPU
