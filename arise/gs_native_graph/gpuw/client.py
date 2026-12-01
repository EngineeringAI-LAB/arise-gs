"""Arm side of the GPU worker (ARISE_GPU_WORKER=1): proxies for the GPU classes / functions, one socket per process.

Socket: <ARISE_GPUW_DIR or /tmp/arise_gpuw>/gpu<K>.sock with K = ARISE_GPUW_GPU, else CUDA_VISIBLE_DEVICES (first entry),
else 0 -- the lane's card.  The arm process never imports a CUDA context: warp stays imported (kernel definitions only) but
wp.init() is never called here.

Semantics kept from the in-process code
  * the worker runs the same function / constructor on byte-identical inputs (pickle) and returns its exact result;
  * a proxy mirrors the object's light attributes (scalars, small arrays) after construction and after every method call
    (PointField.n_launches, Prepared.eps / band / band_size ...); attributes that are constructor arguments are the arm's own
    objects (Prepared.A is A); heavy device state stays in the worker;
  * dict / list arguments a remote function mutates (the sweep ``profile``) are updated in place when they changed;
  * exceptions come back with their type (builtin types; others as RuntimeError) and message.
Recovery: a worker restart (new generation) or an LRU eviction makes the next use of a proxy re-create it from the
constructor arguments it kept; a lost connection is reconnected and the request retried once; ARISE_GPUW_TIMEOUT_S
(default 3600) bounds the wait for one reply (queue + run), ARISE_GPUW_CONNECT_S (default 300) the wait for the worker.
"""
from __future__ import annotations

import builtins
import functools
import os
import pickle
import socket
import threading
import time
import types
import weakref

from . import proto

ENV_PREFIXES = ("ARISE_", "GS_", "WARP_")


def sock_path(gpu=None):
    d = os.environ.get("ARISE_GPUW_DIR", "/tmp/arise_gpuw")
    if gpu is None:
        gpu = os.environ.get("ARISE_GPUW_GPU") or (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0].strip() or "0"
    return os.path.join(d, f"gpu{gpu}.sock")


class WorkerError(RuntimeError):
    pass


def _arm_env():
    return {k: v for k, v in os.environ.items() if k.startswith(ENV_PREFIXES) and not k.startswith("ARISE_GPUW") and k != "ARISE_GPU_WORKER"}


def _rebuild_exc(err):
    t = getattr(builtins, err.get("type", ""), None)
    args = err.get("args")
    if isinstance(t, type) and issubclass(t, Exception):
        try:
            return t(*args) if args is not None else t(err.get("msg", ""))
        except Exception:  # noqa: BLE001
            pass
    return RuntimeError(err.get("msg", ""))


class Client:
    def __init__(self, path=None):
        self.path = path
        self.sock = None
        self.pid = None
        self.gen = None
        self.sent = set()
        self.lock = threading.RLock()
        self.release_q = []
        self.n_requests = 0
        self.t_wait = 0.0
        self.t_run = 0.0

    # ------------------------------------------------------------------ connection
    def _close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
        self.sock = None

    def _connect(self):
        path = self.path or sock_path()
        deadline = time.time() + float(os.environ.get("ARISE_GPUW_CONNECT_S", "300"))
        last = None
        while True:
            try:
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.settimeout(float(os.environ.get("ARISE_GPUW_TIMEOUT_S", "3600")))
                s.connect(path)
                self.sock, self.pid = s, os.getpid()
                proto.send_msg(s, {"op": "ping"})
                r = proto.recv_msg(s)
                self._new_gen(r.get("gen"))
                return
            except (OSError, ConnectionError) as e:
                last = e
                try:
                    s.close()
                except Exception:  # noqa: BLE001
                    pass
                if time.time() > deadline:
                    raise WorkerError(f"ARISE_GPU_WORKER=1 but no GPU worker answers at {path}: {last!r}") from None
                time.sleep(0.5)

    def _new_gen(self, gen):
        if gen != self.gen:
            self.gen = gen
            self.sent = set()
            self.release_q = []

    def _roundtrip(self, msg):
        if self.sock is None or self.pid != os.getpid():         # first use, or a forked child: its own connection
            self.sock = None
            self._connect()
        proto.send_msg(self.sock, msg)
        return proto.recv_msg(self.sock)

    def ping(self, op="ping"):
        with self.lock:
            for attempt in (0, 1):
                try:
                    r = self._roundtrip({"op": op})
                    self._new_gen(r.get("gen"))
                    return r.get("info")
                except (OSError, ConnectionError):
                    self._close()
                    if attempt:
                        raise

    # ------------------------------------------------------------------ requests
    def _handle_of(self, obj):
        if isinstance(obj, RemoteBase):
            return obj._gw_ensure()
        return None

    def invoke(self, op, *, target=None, proxy=None, name=None, args=(), kw=None, raw=None):
        """One request; returns the reply dict (ok).  Raises the remote exception, or WorkerError."""
        kw = kw or {}
        with self.lock:
            lost = 0
            for _ in range(8):
                hrefs = []

                def handle_of(o, _h=hrefs):
                    h = self._handle_of(o)
                    if h is not None:
                        _h.append(h)
                    return h
                msg = {"op": op, "env": _arm_env()}
                if raw is not None:
                    msg.update(raw)
                else:
                    payload, blobs = proto.dump_args((tuple(args), dict(kw)), handle_of)
                    if proxy is not None:
                        msg["hid"] = proxy._gw_ensure()
                        hrefs.append(msg["hid"])
                    msg.update(payload=payload, refs=list(blobs), hrefs=hrefs,
                               blobs={d: b for d, b in blobs.items() if d not in self.sent})
                    if target is not None:
                        msg["target"] = target
                    if name is not None:
                        msg["name"] = name
                if self.release_q:
                    msg["release"], self.release_q = self.release_q, []
                gen0 = self.gen
                try:
                    r = self._roundtrip(msg)
                except (OSError, ConnectionError) as e:
                    self._close()
                    lost += 1
                    if lost > 1:
                        raise WorkerError(f"GPU worker connection lost twice during {op} {target or name}: {e!r}") from None
                    continue                                        # reconnect; proxies re-create themselves on a new generation
                self.n_requests += 1
                self.t_wait += float(r.get("wait_s") or 0.0)
                self.t_run += float(r.get("run_s") or 0.0)
                if r.get("gen") != gen0:
                    self._new_gen(r.get("gen"))
                    if not r.get("ok"):
                        continue
                if r.get("ok"):
                    if raw is None:
                        self.sent.update(msg["blobs"])
                    return r
                if r.get("need"):
                    self.sent.difference_update(r["need"])
                    self.sent.difference_update(msg.get("refs") or ())
                    continue
                if r.get("gone"):
                    for p in list(_LIVE):
                        if getattr(p, "_gw_hid", None) in r["gone"]:
                            p._gw_hid = None
                    if proxy is not None and proxy._gw_hid in r["gone"]:
                        proxy._gw_hid = None
                    continue
                err = r.get("error") or {}
                if r.get("fatal"):
                    self._close()                                   # the worker restarts after answering
                e = _rebuild_exc(err)
                raise e from WorkerError("remote traceback:\n" + err.get("tb", ""))
            raise WorkerError(f"GPU worker request {op} {target or name} did not settle after 8 rounds")

    def release_later(self, hid, gen):
        if gen == self.gen:
            self.release_q.append(hid)


CLIENT = Client()
_LIVE = weakref.WeakSet()


def available(*_a, **_k):
    """The GPU worker answers (connects, waiting up to ARISE_GPUW_CONNECT_S); never touches CUDA in this process."""
    CLIENT.ping()
    return True


class RemoteBase:
    """Proxy of a GPU object that lives in the worker (subclasses set _gw_kind / _gw_orig)."""
    _gw_kind = None
    _gw_orig = None

    def __init__(self, *args, **kw):
        d = self.__dict__
        d["_gw_args"], d["_gw_kw"], d["_gw_hid"], d["_gw_gen"] = tuple(args), dict(kw), None, None
        _LIVE.add(self)
        self._gw_create()

    def _gw_create(self):
        r = CLIENT.invoke("new", target=self._gw_kind, args=self._gw_args, kw=self._gw_kw)
        self.__dict__["_gw_hid"], self.__dict__["_gw_gen"] = r["hid"], r["gen"]
        self._gw_apply(r.get("attrs"))

    def _gw_ensure(self):
        if self._gw_hid is None or self._gw_gen != CLIENT.gen:
            self.__dict__["_gw_hid"] = None
            self._gw_create()
        return self._gw_hid

    def _gw_apply(self, attrs):
        if not attrs:
            return
        flat = list(self._gw_args) + list(self._gw_kw.values())
        for k, (tag, v) in pickle.loads(attrs).items():
            self.__dict__[k] = flat[v] if tag == "ARG" else v

    def _gw_call(self, _name, *args, **kw):
        r = CLIENT.invoke("meth", proxy=self, name=_name, args=args, kw=kw)
        self._gw_apply(r.get("attrs"))
        return pickle.loads(r["result"])

    def __getattr__(self, name):
        if name.startswith("__") or name.startswith("_gw_"):
            raise AttributeError(name)
        f = getattr(self._gw_orig, name, None)
        if callable(f) and not isinstance(f, (classmethod, staticmethod, type)):
            return functools.partial(self._gw_call, name)
        raise AttributeError(f"{self._gw_kind}.{name}: not mirrored from the GPU worker (only light attributes are)")

    def __del__(self):
        try:
            if self._gw_hid is not None:
                CLIENT.release_later(self._gw_hid, self._gw_gen)
        except Exception:  # noqa: BLE001
            pass

    def __reduce__(self):
        raise TypeError(f"{self._gw_kind} proxy cannot be pickled (it lives in the GPU worker)")


def make_proxy(kind, orig, classmethods=()):
    ns = {"_gw_kind": kind, "_gw_orig": orig, "__doc__": f"GPU-worker proxy of {orig.__module__}.{orig.__qualname__}"}
    for cm in classmethods:
        ns[cm] = classmethod(getattr(orig, cm).__func__)          # the original classmethod code, with cls = the proxy
    return type(orig.__name__, (RemoteBase,), ns)


def remote_fn(target, orig):
    def f(*args, **kw):
        mut_before = {}
        for i, a in enumerate(args):
            if isinstance(a, (dict, list)) and proto.light(a):
                mut_before[i] = pickle.dumps(a, protocol=proto.PROTO)
        for k, a in kw.items():
            if isinstance(a, (dict, list)) and proto.light(a):
                mut_before[k] = pickle.dumps(a, protocol=proto.PROTO)
        r = CLIENT.invoke("call", target=target, args=args, kw=kw)
        mut = pickle.loads(r["mut"]) if r.get("mut") else {}
        for key, new in mut.items():
            if mut_before.get(key) == pickle.dumps(new, protocol=proto.PROTO):
                continue
            cur = args[key] if isinstance(key, int) else kw[key]
            if isinstance(cur, dict):
                cur.clear()
                cur.update(new)
            elif isinstance(cur, list):
                cur[:] = new
        return pickle.loads(r["result"])
    functools.update_wrapper(f, orig)
    f.__gpuw_target__ = target
    return f


def render_subprocess(python, worker, job, out):
    """Stand-in for subprocess.run([python, worker, job, out]): the worker's persistent rasterizer runs render_worker.main."""
    r = CLIENT.invoke("render", raw={"python": str(python), "worker": str(worker), "job": str(job), "out": str(out)})
    res = r["result"]
    return types.SimpleNamespace(returncode=int(res.get("returncode", 1)), stderr=str(res.get("stderr", "")), stdout="")


def patch(g, name):
    """Replace the GPU entry points of one module (its globals()) by worker proxies."""
    if name == "raycore_warp":
        g["available"] = available
        g["PointField"] = make_proxy("rw.PointField", g["PointField"], classmethods=("from_pack",))
    elif name == "collide.gpu":
        g["_init"] = lambda: None
        g["Prepared"] = make_proxy("gpu.Prepared", g["Prepared"])
        g["sweep_toi_gpu"] = remote_fn("gpu.sweep_toi_gpu", g["sweep_toi_gpu"])
        g["sweep_toi_gpu_many"] = remote_fn("gpu.sweep_toi_gpu_many", g["sweep_toi_gpu_many"])
    elif name == "collide":
        g["gpu_available"] = available
    elif name == "contacts_gpu":
        g["available"] = available
        g["ContactPrep"] = make_proxy("cg.ContactPrep", g["ContactPrep"])
        g["PointNN"] = make_proxy("cg.PointNN", g["PointNN"])
        g["contacts_gpu"] = remote_fn("cg.contacts_gpu", g["contacts_gpu"])
        g["contacts_gpu_many"] = remote_fn("cg.contacts_gpu_many", g["contacts_gpu_many"])
    else:
        raise KeyError(f"gpuw.patch: unknown module {name!r}")
