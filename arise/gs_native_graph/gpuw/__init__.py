"""Per-card shared GPU worker.  Off unless ARISE_GPU_WORKER=1.

With the flag on, an executor process (an "arm") never initialises CUDA: every GPU tool step -- the Warp field queries
(raycore_warp.PointField), the continuous-collision sweeps (collide.gpu.Prepared / sweep_toi_gpu[_many]), the contact and
nearest-point kernels (collide.contacts_gpu.ContactPrep / PointNN / contacts_gpu[_many]) and the rasterizer renders
(render.render's render_worker.py subprocess) -- becomes a request to ONE worker process per CUDA device, which runs the very
same functions on the very same inputs, strictly one request at a time.  The proxies are installed by ``patch_module`` at the
bottom of each GPU module, so with the flag off nothing changes (the modules run their own code unchanged).

  server.py         the worker (supervisor + serial executor, Unix socket, LRU-bounded per-object caches, crash restart)
  client.py         the arm side (proxies, content-addressed array transfer, reconnect / re-create, timeouts)
  proto.py          framing and the pickling rules shared by both sides
  render_server.py  persistent rasterizer process (GS_RENDER_PYTHON) the worker feeds render jobs to
  ctl.py            start / ensure / stop / health / stats per card (lane-side launcher)
"""
from __future__ import annotations

import os


def enabled() -> bool:
    """True in an arm process that should route GPU work to the worker (never inside the worker itself)."""
    return os.environ.get("ARISE_GPU_WORKER", "0") == "1" and os.environ.get("ARISE_GPUW_ROLE", "") != "server"


def patch_module(g: dict, name: str) -> None:
    """Called at the bottom of a GPU module with its globals(); replaces the GPU entry points by worker proxies when enabled()."""
    if not enabled():
        return
    from . import client
    client.patch(g, name)
