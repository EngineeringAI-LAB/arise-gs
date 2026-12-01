"""Wire format of the GPU worker: length-prefixed frames of pickled dicts over a Unix socket.

Request  {"op", "seq", ...}            ops: ping, new, meth, call, render, release, stats
Reply    {"ok": True, "result": bytes, ...} | {"ok": False, "need": [digest]} | {"ok": False, "gone": [hid]}
         | {"ok": False, "error": {"type", "msg", "tb"}, "fatal": bool}

Arguments travel as one pickle (protocol 5) whose persistent ids name
  ("H", hid)      an object living in the worker (a proxy on the arm side)
  ("B", digest)   a content-addressed blob: an ndarray of >= BLOB_MIN bytes or a GaussianBody, pickled on its own; the worker
                  keeps a per-connection LRU of unpickled blobs, so a body / pack is shipped once and the same digest resolves
                  to the same object (identity as in-process: Prepared.A is the A of the later sweep call)
Pickle is exact for numpy arrays and Python floats, so the worker computes on the same bytes the arm holds.  The socket is
created 0600 and only same-host processes of the same user connect (pickle is not safe against untrusted peers).
"""
from __future__ import annotations

import hashlib
import io
import pickle
import socket
import struct

import numpy as np

PROTO = 5
BLOB_MIN = 1 << 20          # ndarrays at least this large travel as content-addressed blobs
_HDR = struct.Struct("!Q")


def send_msg(sock: socket.socket, obj) -> None:
    data = pickle.dumps(obj, protocol=PROTO)
    if len(data) < (1 << 16):
        sock.sendall(_HDR.pack(len(data)) + data)
    else:
        sock.sendall(_HDR.pack(len(data)))
        sock.sendall(data)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("gpu worker connection closed")
        got += k
    return bytes(buf)


def recv_msg(sock: socket.socket):
    (n,) = _HDR.unpack(_recv_exact(sock, _HDR.size))
    return pickle.loads(_recv_exact(sock, n))


def _is_blob(obj) -> bool:
    if isinstance(obj, np.ndarray):
        return obj.nbytes >= BLOB_MIN and obj.dtype != object
    t = type(obj)
    return t.__name__ == "GaussianBody" and t.__module__.endswith("collide.body")


def digest(data: bytes) -> str:
    return hashlib.blake2b(data, digest_size=20).hexdigest()


class ArgPickler(pickle.Pickler):
    """Arm side: proxies become handle ids, big arrays / bodies become blob digests (bytes kept in self.blobs)."""

    def __init__(self, f, handle_of):
        super().__init__(f, protocol=PROTO)
        self.handle_of = handle_of          # obj -> hid | None
        self.blobs = {}                     # digest -> bytes
        self._seen = {}                     # id(obj) -> digest (same object twice in one request)

    def persistent_id(self, obj):
        hid = self.handle_of(obj)
        if hid is not None:
            return ("H", hid)
        if _is_blob(obj):
            d = self._seen.get(id(obj))
            if d is None:
                data = pickle.dumps(obj, protocol=PROTO)
                d = digest(data)
                self.blobs[d] = data
                self._seen[id(obj)] = d
            return ("B", d)
        return None


def dump_args(obj, handle_of):
    f = io.BytesIO()
    p = ArgPickler(f, handle_of)
    p.dump(obj)
    return f.getvalue(), p.blobs


class ArgUnpickler(pickle.Unpickler):
    """Worker side: resolve handle ids and blob digests."""

    def __init__(self, f, resolve_handle, resolve_blob):
        super().__init__(f)
        self.resolve_handle, self.resolve_blob = resolve_handle, resolve_blob

    def persistent_load(self, pid):
        kind, key = pid
        if kind == "H":
            return self.resolve_handle(key)
        if kind == "B":
            return self.resolve_blob(key)
        raise pickle.UnpicklingError(f"unknown persistent id {pid!r}")


def load_args(data: bytes, resolve_handle, resolve_blob):
    return ArgUnpickler(io.BytesIO(data), resolve_handle, resolve_blob).load()


LIGHT_TYPES = (bool, int, float, str, bytes, type(None), np.generic)


def light(v, depth=0, budget=None):
    """True for values cheap and safe to mirror on the proxy (scalars, small arrays, small containers of those)."""
    budget = budget if budget is not None else [1 << 20]
    if isinstance(v, LIGHT_TYPES):
        return True
    if isinstance(v, np.ndarray):
        if v.dtype == object:
            return False
        budget[0] -= v.nbytes
        return budget[0] >= 0
    if depth >= 3:
        return False
    if isinstance(v, (list, tuple)):
        return len(v) <= 4096 and all(light(x, depth + 1, budget) for x in v)
    if isinstance(v, dict):
        return len(v) <= 4096 and all(isinstance(k, (str, int)) and light(x, depth + 1, budget) for k, x in v.items())
    return False
