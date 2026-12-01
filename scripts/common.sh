# Shared settings of the ARISE-GS scripts.  Override any of these in the environment.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CODE=$ROOT/arise
WEIGHTS=${ARISE_WEIGHTS:-$ROOT/weights}
ARISE_PY=${ARISE_PY:-python}                 # main env: torch + diff-gaussian-rasterization + numpy/scipy/scikit-learn
ARISE_ENC_PY=${ARISE_ENC_PY:-$ARISE_PY}      # encoder env (DQN Curator server): torch + transformers + peft (Qwen3.5-0.8B)
DQN_PORT=${ARISE_DQN_PORT:-8822}
GPU=${ARISE_GPU:-0}
export ARISE_ENCODER=${ARISE_ENCODER:-$WEIGHTS/encoder}

RUN_ENV=(GS_RENDER_CACHE= ARISE_RENDER_SERVER=1 ARISE_DQN_URL=http://127.0.0.1:$DQN_PORT
         PYTHONPATH=$CODE${PYTHONPATH:+:$PYTHONPATH} GS_RENDER_PYTHON=$(command -v $ARISE_PY)
         CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=${OMP_NUM_THREADS:-3})

up() {  # up URL BODY : the server answers
  curl -s -m 10 -X POST -H 'Content-Type: application/json' -d "$2" "$1" 2>/dev/null | grep -q '"q"'
}
need_servers() {
  up http://127.0.0.1:$DQN_PORT/q '{"state":"x","cards":[{"text":"y","num":null}]}' || { echo "DQN Curator server not running: scripts/serve_dqn.sh" >&2; exit 1; }
}
