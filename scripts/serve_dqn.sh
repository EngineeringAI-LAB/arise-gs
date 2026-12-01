#!/bin/bash
# DQN Curator head: POST /q {"state": text, "cards": [{"text", "num"}]} -> {"q": [...]}
# usage: scripts/serve_dqn.sh [HEAD_DIR=weights/dqn_head]      (foreground; loads the encoder too)
source "$(dirname "$0")/common.sh"
HEAD=$(readlink -f "${1:-$WEIGHTS/dqn_head}")
cd "$CODE" && CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$CODE exec $ARISE_ENC_PY dqn_server.py "$HEAD" $DQN_PORT
