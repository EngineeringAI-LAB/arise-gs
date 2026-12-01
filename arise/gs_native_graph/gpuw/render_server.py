"""Persistent rasterizer for the GPU worker: runs in GS_RENDER_PYTHON (torch + diff_gaussian_rasterization).

  <python> render_server.py <path of render_worker.py>

  <python> render_server.py <path of render_worker.py> --uncompressed    (render.py's per-process server, h0-speed)

Reads one JSON line {"job", "out"} per render from stdin and calls render_worker.main(job, out) -- the exact function the
one-shot subprocess runs -- then answers one JSON line {"returncode", "stderr"} on stdout and releases torch's cached blocks,
so the card holds no render memory between jobs.  Imports nothing from the project but render_worker.py itself.
"""
import importlib.util
import json
import os
import sys
import traceback

proto_out = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)                      # anything the rasterizer prints goes to stderr, never into the protocol
sys.stdout = sys.stderr

spec = importlib.util.spec_from_file_location("render_worker", sys.argv[1])
rw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rw)
torch = rw.torch
if "--uncompressed" in sys.argv[2:]:   # h0-speed (render.py's own server): out.npz written with np.savez -- the same arrays,
    rw.np.savez_compressed = rw.np.savez   # about 1 s less per 1024 px view pair; the gpuw worker never passes the flag

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    try:
        rw.main(req["job"], req["out"])
        res = {"returncode": 0, "stderr": ""}
    except BaseException:  # noqa: BLE001
        res = {"returncode": 1, "stderr": traceback.format_exc()[-4000:]}
    try:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass
    proto_out.write(json.dumps(res) + "\n")
    proto_out.flush()
