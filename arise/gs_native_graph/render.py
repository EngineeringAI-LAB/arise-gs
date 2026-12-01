"""Rendering and visibility-aware 2D -> Gaussian grounding.

Images (RGB, depth, alpha, region colours) come from diff-gaussian-rasterization — the
rasterizer ArtGS trains with — run in a separate Python that has torch and the compiled
extension (``RENDER_PYTHON``, default the ArtGS conda env) via ``render_worker.py``.
(gsplat is installed there too, but its CUDA extension is not built.)  The asset is never
modified: renders only read μ, scale/quaternion, opacity and SH/DC colour.

Grounding does not pick the Gaussian whose projected centre is nearest to a click.  It
recomputes, in numpy, the exact front-to-back compositing of that rasterizer at the clicked
pixels — EWA projection with the 1.3·tan(FOV) clamp, +0.3 low-pass, 3σ (max-eigenvalue)
radius and 16-px tile binning, depth-sorted per tile, α = min(0.99, o·exp(power)), skip
power > 0 or α < 1/255, stop before T < 1e-4 — and returns each Gaussian's visible
contribution w_i = α_i·T_i.  Occluded Gaussians get ~0 weight even when their centres project
onto the click.  ``tests/test_render.py`` checks that these weights reproduce the rasterizer's
pixel colours and alpha.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import paths as _paths  # noqa: E402  (paths.py: output root)

RENDER_PYTHON = os.environ.get("GS_RENDER_PYTHON", sys.executable)
ALPHA_T = 1.0 / 255.0
TILE = 16
NEAR = 0.2          # diff-gaussian-rasterization frustum culling
# Disk cache of rasterizer outputs keyed by a hash of every input array (geometry, appearance, cameras, colour passes,
# member labels) and of render_worker.py, so a hit returns the very file the worker wrote for identical inputs.
# GS_RENDER_CACHE="" disables it.
RENDER_CACHE = os.environ.get("GS_RENDER_CACHE", str(_paths.output_root() / "render_cache"))
RENDER_CACHE_MAX_GB = float(os.environ.get("GS_RENDER_CACHE_MAX_GB", "20"))   # least recently used entries are dropped above this


def _prune_render_cache():
    files = [(f.stat().st_atime, f.stat().st_size, f) for f in Path(RENDER_CACHE).glob("*.npz")]
    total, limit = sum(x[1] for x in files), RENDER_CACHE_MAX_GB * 1e9
    for _, size, f in sorted(files, key=lambda x: x[0]):
        if total <= 0.8 * limit:
            break
        try:
            f.unlink()
            total -= size
        except FileNotFoundError:
            pass


@dataclass
class Camera:
    R: np.ndarray          # (3,3) world -> camera rotation (OpenCV: x right, y down, z forward)
    t: np.ndarray          # (3,)
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def viewmat(self):
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = self.R, self.t
        return M

    def K(self):
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    @property
    def center(self):
        return -self.R.T @ self.t

    def to_dict(self):
        return {"R": self.R.tolist(), "t": self.t.tolist(), "fx": self.fx, "fy": self.fy, "cx": self.cx, "cy": self.cy,
                "width": self.width, "height": self.height}

    @classmethod
    def from_dict(cls, d):
        return cls(np.array(d["R"]), np.array(d["t"]), d["fx"], d["fy"], d["cx"], d["cy"], d["width"], d["height"])


def look_at(eye, target, up=(0, 0, 1), fov_deg=40.0, width=512, height=512) -> Camera:
    eye, target, up = (np.asarray(v, float) for v in (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(z, [0, 1, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    f = 0.5 * width / np.tan(np.deg2rad(fov_deg) / 2)
    return Camera(R, -R @ eye, f, f, width / 2, height / 2, width, height)


def orbit_cameras(asset, n_views=8, elevations=(20.0,), up=(0, 0, 1), fov_deg=40.0, size=512, margin=1.15,
                  azimuth0=0.0, mask=None):
    """Cameras on circles around the asset's robust bounding box (or a subset ``mask``)."""
    x = asset.xyz[mask] if mask is not None else asset.xyz
    lo, hi = np.percentile(x, 1, 0), np.percentile(x, 99, 0)
    c, rad = 0.5 * (lo + hi), 0.5 * np.linalg.norm(hi - lo)
    dist = margin * rad / np.sin(np.deg2rad(fov_deg) / 2)
    up = np.asarray(up, float) / np.linalg.norm(up)
    a = np.cross(up, [1, 0, 0] if abs(up[0]) < 0.9 else [0, 1, 0])
    a /= np.linalg.norm(a)
    b = np.cross(up, a)
    cams = []
    for el in elevations:
        for k in range(n_views):
            az = np.deg2rad(azimuth0 + 360.0 * k / n_views)
            d = np.cos(np.deg2rad(el)) * (np.cos(az) * a + np.sin(az) * b) + np.sin(np.deg2rad(el)) * up
            cams.append(look_at(c + dist * d, c, up, fov_deg, size, size))
    return cams


# ---------------------------------------------------------------------------- near-plane guard
def near_scale(asset, cameras, near=NEAR, rel=0.25) -> float:
    """Uniform world scale s >= 1 that moves the rasteriser's near plane in front of a small object.

    diff-gaussian-rasterization culls centres at camera depth <= 0.2 (NEAR) whatever the scene scale, and the view helpers frame
    an object at a distance proportional to its size (views.view_cameras: 3.65 x the ROI radius), so objects / ROIs smaller than
    about 0.075 m rendered partially or completely empty.  Per camera the wanted near plane is
    min(near, rel x the median depth of the Gaussian centres inside its view frustum); when some centre lies between that and
    near (it would be culled), the scene is rendered scaled by s = near / wanted (a perspective image is invariant to scaling the
    world and the camera translations alike, so this equals culling the unscaled scene at the wanted near plane).  Without such a
    centre s = 1 and the render is byte-identical.  Centres closer than rel x the median depth stay culled (geometry at the lens
    of a close-up, as before for normal-size scenes)."""
    X = np.asarray(asset.xyz, np.float64)
    vg = np.asarray(getattr(asset, "valid_geom", np.ones(len(X), bool)), bool)
    X = X[vg]
    if not len(X):
        return 1.0
    s = 1.0
    for cam in cameras:
        Rm, t = np.asarray(cam.R, np.float64), np.asarray(cam.t, np.float64)
        pc = X @ Rm.T + t
        z = pc[:, 2]
        front = z > 1e-9
        if not front.any():
            continue
        tx, ty = 0.5 * cam.width / cam.fx, 0.5 * cam.height / cam.fy
        inv = front & (np.abs(pc[:, 0]) <= tx * np.maximum(z, 1e-9)) & (np.abs(pc[:, 1]) <= ty * np.maximum(z, 1e-9))
        if not inv.any():
            continue
        want = min(near, rel * float(np.median(z[inv])))
        if want < near and np.any((z > want) & (z <= near)):
            s = max(s, near / want)
    return s


# ---------------------------------------------------------------------------- persistent rasterizer (h0-speed)
# Off unless use_server(True) or ARISE_RENDER_SERVER=1.  With it on, the render jobs of this process go to ONE long-lived
# rasterizer process (gpuw/render_server.py in GS_RENDER_PYTHON), which calls the very render_worker.main(job, out) the
# one-shot subprocess runs, on the same job file.  It saves the interpreter start, the torch import and the CUDA context of
# every render (about 1.1 s each on a quiet desktop, much more under contention), and writes out.npz uncompressed (np.savez:
# the same arrays, ~1 s less per pair of 1024 px views; a render-cache entry is then larger).  The images are the same bytes.
_SERVER_ON = os.environ.get("ARISE_RENDER_SERVER", "0") == "1"
_SERVERS = {}


def use_server(on=True):
    global _SERVER_ON
    _SERVER_ON = bool(on)


def server_on():
    return _SERVER_ON


class _RenderServer:
    def __init__(self, python, worker):
        import threading
        self.python, self.worker = str(python), str(Path(worker).resolve())
        self.lock = threading.Lock()
        self.p = None
        self.n = 0
        self.warm_dir = None

    def _start(self):
        here = Path(__file__).resolve().parent / "gpuw" / "render_server.py"
        log = Path(tempfile.gettempdir()) / f"arise_render_server_{os.getpid()}.log"
        self.p = subprocess.Popen([self.python, str(here), self.worker, "--uncompressed"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=open(log, "a"), text=True, bufsize=1)

    def _drain_warm(self):
        if self.warm_dir is not None:              # the warm-up job's answer comes first on the pipe
            try:
                self.p.stdout.readline()
            except (OSError, ValueError):
                pass
            self.warm_dir.cleanup()
            self.warm_dir = None

    def run(self, job, out):
        import json as _json
        import types
        with self.lock:
            for attempt in (0, 1):                  # one restart if the server died (e.g. a CUDA error in an earlier job)
                if self.p is not None and self.warm_dir is not None:
                    self._drain_warm()
                if self.p is None or self.p.poll() is not None:
                    self._start()
                try:
                    self.p.stdin.write(_json.dumps({"job": str(job), "out": str(out)}) + "\n")
                    self.p.stdin.flush()
                    line = self.p.stdout.readline()
                except (BrokenPipeError, OSError):
                    line = ""
                if line:
                    res = _json.loads(line)
                    self.n += 1
                    return types.SimpleNamespace(returncode=int(res.get("returncode", 1)), stderr=str(res.get("stderr", "")),
                                                 stdout="")
                self.p = None
            return types.SimpleNamespace(returncode=1, stderr="render server: no reply", stdout="")

    def warm(self):
        """Start the server and send one tiny job (torch import + CUDA context) without waiting for it: the server warms up
        while this process goes on; the first real render reads the warm-up answer first.  No thread is started."""
        with self.lock:
            if self.p is not None:
                return
            self._start()
            self.warm_dir = tempfile.TemporaryDirectory()
            job, out = Path(self.warm_dir.name) / "warm.npz", Path(self.warm_dir.name) / "warm_out.npz"
            np.savez(job, means=np.zeros((1, 3), np.float32), quats=np.array([[1, 0, 0, 0]], np.float32),
                     scales=np.full((1, 3), 0.01, np.float32), opacities=np.ones(1, np.float32),
                     colors=np.ones((1, 3), np.float32), shs=np.zeros((1, 1, 3), np.float32), sh_degree=np.int64(-1),
                     viewmats=np.eye(4, dtype=np.float32)[None], Ks=np.array([[[8, 0, 4], [0, 8, 4], [0, 0, 1]]], np.float32),
                     width=np.int64(8), height=np.int64(8))
            import json as _json
            try:
                self.p.stdin.write(_json.dumps({"job": str(job), "out": str(out)}) + "\n")
                self.p.stdin.flush()
            except (BrokenPipeError, OSError):
                self.warm_dir.cleanup()
                self.warm_dir, self.p = None, None

    def close(self):
        if self.p is not None and self.p.poll() is None:
            try:
                self.p.stdin.close()
                self.p.wait(timeout=10)
            except Exception:  # noqa: BLE001
                self.p.kill()


def _server(python=RENDER_PYTHON, worker=None):
    worker = worker or Path(__file__).with_name("render_worker.py")
    key = (str(python), str(Path(worker).resolve()))
    if key not in _SERVERS:
        import atexit
        _SERVERS[key] = _RenderServer(python, worker)
        atexit.register(_SERVERS[key].close)
    return _SERVERS[key]


def warm_server_async(python=RENDER_PYTHON):
    """Start + warm the persistent rasterizer (no-op when the server is off); returns at once (no thread)."""
    if not _SERVER_ON:
        return None
    srv = _server(python)
    srv.warm()
    return srv


# ---------------------------------------------------------------------------- rasterized images
def render(asset, cameras, colors=None, use_sh=True, python=RENDER_PYTHON, color_sets=None, member=None) -> dict:
    """RGB / depth / alpha for each camera via diff-gaussian-rasterization.  ``colors`` (N,3) overrides
    appearance (e.g. region colours); otherwise SH (if present and ``use_sh``) or DC colour.
    ``color_sets`` (S,N,3): extra colour passes returned as "sets" (V,S,H,W,3).  ``member`` (N,) int:
    per-pixel dominant member by visible contribution -> "top_label" (V,H,W, -1 none), "top_val"."""
    shs = np.zeros((1, 1, 3), np.float32)
    if colors is not None:
        col, deg = np.asarray(colors, np.float32), -1
    elif use_sh and asset.sh is not None:
        dc = ((asset.dc_rgb - 0.5) / 0.28209479177387814)[:, None, :]
        shs = np.concatenate([dc, asset.sh], 1).astype(np.float32)
        col, deg = np.zeros((1, 3), np.float32), int(round(np.sqrt(shs.shape[1]))) - 1
    else:
        col, deg = asset.dc_rgb.astype(np.float32), -1
    W, H = cameras[0].width, cameras[0].height
    s_cam = [near_scale(asset, [c]) for c in cameras]      # 1.0 unless a small object would be culled at the near plane
    if len(set(s_cam)) > 1:                                # cameras need different guards: one call each (as project() does)
        parts = [render(asset, [c], colors, use_sh, python, color_sets, member) for c in cameras]
        return {k: np.concatenate([p_[k] for p_ in parts], 0) for k in parts[0]}
    s_near = s_cam[0]
    vms = np.stack([c.viewmat() for c in cameras])
    means, scales = asset.xyz, asset.scale
    if s_near != 1.0:
        means, scales = asset.xyz.astype(np.float64) * s_near, asset.scale.astype(np.float64) * s_near
        vms = vms.copy()
        vms[:, :3, 3] *= s_near
    arrs = dict(means=means.astype(np.float32), quats=asset.quat.astype(np.float32),
                scales=scales.astype(np.float32), opacities=asset.opacity.astype(np.float32), colors=col, shs=shs,
                sh_degree=np.int64(deg), viewmats=vms.astype(np.float32),
                Ks=np.stack([c.K() for c in cameras]).astype(np.float32), width=np.int64(W), height=np.int64(H),
                **({"color_sets": np.asarray(color_sets, np.float32)} if color_sets is not None else {}),
                **({"member": np.asarray(member, np.int64), "n_channels": np.int64(int(np.max(member)) + 1)} if member is not None else {}))
    worker = Path(__file__).with_name("render_worker.py")
    cached = None
    if RENDER_CACHE:
        import hashlib
        h = hashlib.sha1(worker.read_bytes())
        for k in sorted(arrs):
            a = np.ascontiguousarray(arrs[k])
            h.update(k.encode() + str(a.dtype).encode() + str(a.shape).encode())
            h.update(a.tobytes())
        cached = Path(RENDER_CACHE) / f"{h.hexdigest()}.npz"
    with tempfile.TemporaryDirectory() as td:
        job, out = Path(td) / "job.npz", Path(td) / "out.npz"
        if cached is not None and cached.exists():
            out = cached
            os.utime(cached)                                            # recency for the LRU prune
        else:
            np.savez(job, **arrs)
            from .gpuw import enabled as _gpuw_enabled
            if _gpuw_enabled():                                         # GPU worker on: it runs render_worker.main
                from .gpuw.client import render_subprocess
                p = render_subprocess(python, worker, job, out)
            elif server_on():                                           # h0-speed: this process's persistent rasterizer
                p = _server(python, worker).run(job, out)
            else:
                p = subprocess.run([python, str(worker), str(job), str(out)], capture_output=True, text=True)
            if p.returncode != 0:
                raise RuntimeError(f"render worker failed: {p.stderr[-2000:]}")
            if cached is not None:
                cached.parent.mkdir(parents=True, exist_ok=True)
                tmp = cached.with_suffix(f".{os.getpid()}.tmp")
                import shutil
                shutil.copyfile(out, tmp)
                os.replace(tmp, cached)
                if os.urandom(1)[0] < 13:                                  # ~5% of writes; leaves numpy RNG state untouched
                    _prune_render_cache()
        z = np.load(out)
        alpha = z["alpha"]
        # the rasterizer's depth output is Σ w_i z_i (verified against the numpy compositor)
        depth = np.where(alpha > 1e-3, z["depth"] / np.maximum(alpha, 1e-3), 0.0)
        if s_near != 1.0:
            depth = depth / s_near                              # back to world units
        res = {"rgb": np.clip(z["rgb"], 0, 1), "depth": depth, "alpha": alpha}
        if "sets" in z.files:
            res["sets"] = z["sets"]
        if "top_label" in z.files:
            res["top_label"], res["top_val"] = z["top_label"], z["top_val"]
        return res


def contribution_maps(asset, cameras, member: np.ndarray, n_channels: int, **kw) -> dict:
    """Per-channel visible contribution sum_{i in channel} alpha_i T_i for every pixel, exact up to the
    rasterizer (one-hot colour passes, 3 channels per pass).  ``member`` (N,) channel id, -1 = none.
    Returns render() output plus "contrib" (V,C,H,W)."""
    S = (n_channels + 2) // 3
    cs = np.zeros((S, asset.n, 3), np.float32)
    m = member >= 0
    cs[member[m] // 3, np.flatnonzero(m), member[m] % 3] = 1.0
    r = render(asset, cameras, color_sets=cs, **kw)
    sets = r.pop("sets")                                         # (V,S,H,W,3)
    V, _, H, W, _ = sets.shape
    r["contrib"] = sets.transpose(0, 1, 4, 2, 3).reshape(V, S * 3, H, W)[:, :n_channels]
    return r


# ---------------------------------------------------------------------------- exact compositing
def project(asset, cam: Camera, near=NEAR):
    """EWA projection with diff-gaussian-rasterization's rules; per-tile depth-sorted candidate
    lists.  mean2d is in standard pixel coordinates (pixel (u, v) has its centre at u+0.5, v+0.5)."""
    mu = asset.xyz.astype(np.float64)
    pc = mu @ cam.R.T + cam.t
    x, y, z = pc[:, 0], pc[:, 1], pc[:, 2]
    if near == NEAR:                                     # the rasteriser's rule, with render()'s near-plane guard
        near = near / near_scale(asset, [cam])           # == culling the scaled scene at NEAR (projection is scale-free)
    valid = (z > near) & asset.valid_geom
    zs = np.where(valid, z, 1.0)
    limx, limy = 1.3 * 0.5 * cam.width / cam.fx, 1.3 * 0.5 * cam.height / cam.fy
    tx = zs * np.clip(x / zs, -limx, limx)
    ty = zs * np.clip(y / zs, -limy, limy)
    J = np.zeros((len(mu), 2, 3))
    J[:, 0, 0], J[:, 0, 2] = cam.fx / zs, -cam.fx * tx / zs ** 2
    J[:, 1, 1], J[:, 1, 2] = cam.fy / zs, -cam.fy * ty / zs ** 2
    covc = np.einsum("ij,njk,lk->nil", cam.R, asset.cov.astype(np.float64), cam.R)
    c2 = np.einsum("nij,njk,nlk->nil", J, covc, J)
    a, b, c = c2[:, 0, 0] + 0.3, c2[:, 0, 1], c2[:, 1, 1] + 0.3
    det = a * c - b * b
    valid &= det != 0
    dets = np.where(valid, det, 1.0)
    conic = np.stack([c / dets, -b / dets, a / dets], 1)
    mid = 0.5 * (a + c)
    lam = mid + np.sqrt(np.maximum(0.1, mid * mid - det))
    radius = np.ceil(3.0 * np.sqrt(np.maximum(lam, 0)))
    mean2d = np.stack([cam.fx * x / zs + cam.cx, cam.fy * y / zs + cam.cy], 1)
    pimg = mean2d - 0.5                                  # rasterizer's ndc2Pix convention
    tiles_x, tiles_y = (cam.width + TILE - 1) // TILE, (cam.height + TILE - 1) // TILE
    tr = lambda q: np.trunc(q).astype(np.int64)  # noqa: E731  (C int cast)
    tmin = np.stack([np.minimum(tiles_x, np.maximum(0, tr((pimg[:, 0] - radius) / TILE))),
                     np.minimum(tiles_y, np.maximum(0, tr((pimg[:, 1] - radius) / TILE)))], 1)
    tmax = np.stack([np.minimum(tiles_x, np.maximum(0, tr((pimg[:, 0] + radius + TILE - 1) / TILE))),
                     np.minimum(tiles_y, np.maximum(0, tr((pimg[:, 1] + radius + TILE - 1) / TILE)))], 1)
    valid &= (radius > 0) & ((tmax[:, 0] - tmin[:, 0]) * (tmax[:, 1] - tmin[:, 1]) > 0)
    vid = np.flatnonzero(valid)
    vid = vid[np.argsort(z[vid], kind="stable")]
    nx = (tmax[vid, 0] - tmin[vid, 0]).astype(np.int64)
    ny = (tmax[vid, 1] - tmin[vid, 1]).astype(np.int64)
    cnt = nx * ny
    g = np.repeat(vid, cnt)
    k = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    txx = tmin[g, 0] + k % np.repeat(nx, cnt)
    tyy = tmin[g, 1] + k // np.repeat(nx, cnt)
    tile = tyy * tiles_x + txx
    order = np.argsort(tile, kind="stable")             # stable: keeps depth order within a tile
    tile, g = tile[order], g[order]
    starts = np.searchsorted(tile, np.arange(tiles_x * tiles_y + 1))
    return {"mean2d": mean2d, "conic": conic, "depth": z, "opacity": asset.opacity.astype(np.float64),
            "valid": valid, "tiles_x": tiles_x, "tile_g": g, "tile_start": starts}


def composite_pixel(P, u: int, v: int):
    """Exact compositing at pixel (u, v).  Returns (gaussian ids, weights α·T front-to-back,
    remaining transmittance T)."""
    tile = (int(v) // TILE) * P["tiles_x"] + int(u) // TILE
    cand = P["tile_g"][P["tile_start"][tile]:P["tile_start"][tile + 1]]      # already depth-sorted
    if len(cand) == 0:
        return cand, np.zeros(0), 1.0
    d = P["mean2d"][cand] - np.array([int(u) + 0.5, int(v) + 0.5])
    cx, cy, cz = P["conic"][cand].T
    power = -0.5 * (cx * d[:, 0] ** 2 + cz * d[:, 1] ** 2) - cy * d[:, 0] * d[:, 1]
    alpha = np.minimum(0.99, P["opacity"][cand] * np.exp(np.minimum(power, 0.0)))
    keep = (power <= 0) & (alpha >= ALPHA_T)
    cand, alpha = cand[keep], alpha[keep]
    T = np.concatenate([[1.0], np.cumprod(1.0 - alpha)])
    stop = np.flatnonzero(T[1:] < 1e-4)
    n = stop[0] if len(stop) else len(alpha)        # the Gaussian that would end the pixel is excluded
    return cand[:n], alpha[:n] * T[:n], float(T[n])


def pick(asset, cam: Camera, pixels, radius: int = 0, P=None):
    """Visible contributions for clicks.  ``pixels``: (k,2) (u,v).  With ``radius`` > 0 the
    weights of all pixels in the disc are summed (brush).  Returns {gaussian_id: weight}."""
    P = P or project(asset, cam)
    acc = {}
    for u, v in np.atleast_2d(pixels):
        for du in range(-radius, radius + 1):
            for dv in range(-radius, radius + 1):
                if du * du + dv * dv > radius * radius:
                    continue
                uu, vv = int(round(u)) + du, int(round(v)) + dv
                if not (0 <= uu < cam.width and 0 <= vv < cam.height):
                    continue
                ids, w, _ = composite_pixel(P, uu, vv)
                for i, wi in zip(ids.tolist(), w.tolist()):
                    acc[i] = acc.get(i, 0.0) + wi
    return acc


def id_map(asset, cam: Camera, labels=None, P=None, chunk: int = 4096):
    """Per-pixel dominant contributor (max α·T) and its total alpha; with ``labels`` also the
    dominant *label* (sum of contributions per label).  Exact compositing for every pixel —
    use moderate resolutions (≈256²) for full maps."""
    P = P or project(asset, cam)
    H, W = cam.height, cam.width
    top_g = -np.ones((H, W), np.int64)
    top_l = -np.ones((H, W), np.int64)
    top_share = np.zeros((H, W))
    alpha = np.zeros((H, W))
    for v in range(H):
        for u in range(W):
            ids, w, T = composite_pixel(P, u, v)
            if len(ids) == 0:
                continue
            alpha[v, u] = 1.0 - T
            top_g[v, u] = ids[np.argmax(w)]
            if labels is not None:
                ls = labels[ids]
                s = np.bincount(ls, weights=w)
                top_l[v, u] = s.argmax()
                top_share[v, u] = s.max() / max(w.sum(), 1e-12)
    return {"gaussian": top_g, "label": top_l, "label_share": top_share, "alpha": alpha}


def ground(session, views, clicks, radius: int = 2, group_layer=None, min_share: float = 0.05):
    """Map 2D clicks (possibly in several views) to Gaussian seeds.

    ``views``: list of Camera; ``clicks``: list of (view_index, u, v).  Contributions of all
    clicks are summed per Gaussian.  Returns the seed Gaussians covering 80 % of the visible
    contribution, the superpatch / PartGroup votes and confidences:
      coverage        mean accumulated alpha at the clicks (low = clicked into empty space)
      region_purity   share of the contribution owned by the top superpatch
      view_agreement  fraction of views whose top superpatch equals the overall top one."""
    asset, labels = session.asset, session.labels
    total = {}
    per_view_top = []
    cov = []
    for vi in sorted({c[0] for c in clicks}):
        cam = views[vi]
        P = project(asset, cam)
        pts = np.array([(u, v) for (k, u, v) in clicks if k == vi], float)
        acc = pick(asset, cam, pts, radius, P)
        for (u, v) in pts:
            _, _, T = composite_pixel(P, int(u), int(v))
            cov.append(1.0 - T)
        if acc:
            ids = np.fromiter(acc, int)
            w = np.fromiter(acc.values(), float)
            per_view_top.append(int(np.bincount(labels[ids], weights=w).argmax()))
            for i, wi in acc.items():
                total[i] = total.get(i, 0.0) + wi
    if not total:
        return {"status": "empty", "reason": "clicks hit no visible Gaussian", "coverage": float(np.mean(cov)) if cov else 0.0}
    ids = np.fromiter(total, int)
    w = np.fromiter(total.values(), float)
    order = np.argsort(-w)
    ids, w = ids[order], w[order]
    k = int(np.searchsorted(np.cumsum(w) / w.sum(), 0.8) + 1)
    reg_w = np.bincount(labels[ids], weights=w)
    regions = [(int(r), float(reg_w[r] / w.sum())) for r in np.argsort(-reg_w) if reg_w[r] / w.sum() >= min_share]
    top = regions[0][0]
    out = {"status": "ok", "seeds": ids[:k].tolist(), "seed_weights": w[:k].round(5).tolist(),
           "regions": regions, "top_region": top,
           "coverage": float(np.mean(cov)), "region_purity": float(regions[0][1]),
           "view_agreement": float(np.mean([t == top for t in per_view_top])) if per_view_top else None}
    if group_layer is not None:
        out["groups"] = {str(r): group_layer.group_of(r) for r, _ in regions}
    return out


def project_points(cam: Camera, X):
    """World points -> pixel coordinates and depth (for drawing marks)."""
    pc = np.asarray(X, float) @ cam.R.T + cam.t
    return np.stack([cam.fx * pc[:, 0] / pc[:, 2] + cam.cx, cam.fy * pc[:, 1] / pc[:, 2] + cam.cy], 1), pc[:, 2]


def visible_regions(asset, cam: Camera, labels, stride: int = 4, P=None):
    """Regions visible in a view (sampled every ``stride`` pixels by dominant contribution),
    with their visible pixel counts and the mean pixel position (for Set-of-Mark labels)."""
    P = P or project(asset, cam)
    hits = {}
    for v in range(0, cam.height, stride):
        for u in range(0, cam.width, stride):
            ids, w, _ = composite_pixel(P, u, v)
            if len(ids) == 0:
                continue
            s = np.bincount(labels[ids], weights=w)
            r = int(s.argmax())
            h = hits.setdefault(r, [0, 0.0, 0.0])
            h[0] += 1
            h[1] += u
            h[2] += v
    return {r: {"pixels": n * stride * stride, "uv": (su / n, sv / n)} for r, (n, su, sv) in hits.items()}


def save_views(path, cams):
    import json
    Path(path).write_text(json.dumps([c.to_dict() for c in cams]))


def load_views(path):
    import json
    return [Camera.from_dict(d) for d in json.loads(Path(path).read_text())]


def observation_images(session, cams, out_dir, prefix="view", group_layer=None, marks=True, stride=4,
                       min_mark_pixels=60):
    """For each view write <prefix>{k}_rgb.png, _depth.png and _regions.png (superpatch colours,
    Set-of-Mark numbers at visible region centres).  Returns per-view visible-region tables."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .export import label_colors
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    asset, labels = session.asset, session.labels
    rgb = render(asset, cams)
    reg = render(asset, cams, colors=label_colors(labels).astype(np.float32) / 255.0)
    tables = []
    for k, cam in enumerate(cams):
        plt.imsave(out / f"{prefix}{k}_rgb.png", rgb["rgb"][k])
        d = rgb["depth"][k]
        m = rgb["alpha"][k] > 0.5
        dn = np.zeros_like(d)
        if m.any():
            lo, hi = np.percentile(d[m], [2, 98])
            dn[m] = 1 - np.clip((d[m] - lo) / max(hi - lo, 1e-9), 0, 1)
        plt.imsave(out / f"{prefix}{k}_depth.png", dn, cmap="magma")
        vis = visible_regions(asset, cam, labels, stride=stride)
        fig = plt.figure(figsize=(cam.width / 100, cam.height / 100), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(reg["rgb"][k])
        ax.set_axis_off()
        if marks:
            for r, info in vis.items():
                if info["pixels"] < min_mark_pixels:
                    continue
                u, v = info["uv"]
                gtxt = ""
                if group_layer is not None and group_layer.group_of(r) is not None:
                    gtxt = f"/g{group_layer.group_of(r)}"
                ax.text(u, v, f"{r}{gtxt}", fontsize=6, color="white", ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.1", fc="black", alpha=0.6, lw=0))
        fig.savefig(out / f"{prefix}{k}_regions.png", dpi=100)
        plt.close(fig)
        tables.append({"view": k, "visible_regions": {int(r): {"pixels": int(i["pixels"]), "uv": [round(i["uv"][0], 1), round(i["uv"][1], 1)]}
                                                      for r, i in sorted(vis.items(), key=lambda t: -t[1]["pixels"])}})
    return tables


# ---------------------------------------------------------------------------- polygon prompts
def polygon_signed_distance(poly, uv):
    """Signed pixel distance of points ``uv`` to a closed polygon (positive inside)."""
    from matplotlib.path import Path as MPath
    poly = np.asarray(poly, float)
    inside = MPath(poly).contains_points(uv)
    a, b = poly, np.roll(poly, -1, 0)
    ab = b - a
    t = np.clip(((uv[:, None] - a[None]) * ab[None]).sum(-1) / np.maximum((ab ** 2).sum(-1), 1e-12)[None], 0, 1)
    d = np.linalg.norm(uv[:, None] - (a[None] + t[..., None] * ab[None]), axis=-1).min(1)
    return np.where(inside, d, -d)


def surface_gate(P, ids, w, depth_tol):
    """Keep contributions within ``depth_tol`` behind the pixel's first surface (the depth where
    accumulated alpha crosses 0.5).  Faint contributions from structure seen through a partly
    transparent surface (e.g. a cabinet interior behind a door) do not vote."""
    if depth_tol is None or len(ids) == 0:
        return ids, w
    d = P["depth"][ids]
    k = int(np.searchsorted(np.cumsum(w), 0.5))
    z50 = d[min(k, len(d) - 1)]
    keep = d <= z50 + depth_tol
    return ids[keep], w[keep]


def default_depth_tol(asset, factor: float = 4.0):
    """factor × median nearest-neighbour spacing (input units)."""
    from scipy.spatial import cKDTree
    x = asset.xyz[asset.valid_geom].astype(np.float64)
    sub = x[:: max(1, len(x) // 20000)]
    d, _ = cKDTree(x).query(sub, 2)
    return factor * float(np.median(d[:, 1]))


def polygon_votes(asset, cam: Camera, poly, margin: float = 6.0, band: float = 40.0, stride: int = 2, P=None,
                  depth_tol=None):
    """Visible-contribution votes of a part outline drawn in one view.

    Pixels at least ``margin`` px inside the outline vote "inside" for the Gaussians they see,
    pixels between ``margin`` and ``band`` px outside vote "outside"; pixels near the outline
    (|d| < margin) do not vote for a side, so an imprecise outline does not create wrong seeds,
    but their visible contribution is returned as "edge" weight (boundary candidates).
    Returns (gaussian ids, w_inside, w_outside, w_edge)."""
    P = P or project(asset, cam)
    us, vs = np.meshgrid(np.arange(0, cam.width, stride), np.arange(0, cam.height, stride))
    uv = np.stack([us.ravel() + 0.5, vs.ravel() + 0.5], 1)
    sd = polygon_signed_distance(poly, uv)
    sel = sd >= -band
    acc = ({}, {}, {})
    for (u, v), s in zip(uv[sel], sd[sel]):
        ids, w, _ = composite_pixel(P, int(u), int(v))
        ids, w = surface_gate(P, ids, w, depth_tol)
        tgt = acc[0] if s >= margin else (acc[1] if s <= -margin else acc[2])
        for i, wi in zip(ids.tolist(), w.tolist()):
            tgt[i] = tgt.get(i, 0.0) + wi
    ids = np.array(sorted(set(acc[0]) | set(acc[1]) | set(acc[2])), int)
    return (ids,) + tuple(np.array([d.get(i, 0.0) for i in ids]) for d in acc)


def mask_votes(asset, cam: Camera, mask, margin: float = 4.0, band: float = 40.0, stride: int = 1, P=None,
               depth_tol=None):
    """Votes from a binary 2D part mask (e.g. a segmentation drawn by a person or produced by
    another tool) with the same semantics as ``polygon_votes``: pixels >= ``margin`` px inside
    the mask vote inside, pixels ``margin``..``band`` px outside vote outside, the rest are edge."""
    from scipy.ndimage import distance_transform_edt
    P = P or project(asset, cam)
    m = np.asarray(mask, bool)
    d_in = distance_transform_edt(m)
    d_out = distance_transform_edt(~m)
    acc = ({}, {}, {})
    for v in range(0, cam.height, stride):
        for u in range(0, cam.width, stride):
            if not m[v, u] and d_out[v, u] > band:
                continue
            ids, w, _ = composite_pixel(P, u, v)
            ids, w = surface_gate(P, ids, w, depth_tol)
            if len(ids) == 0:
                continue
            tgt = acc[0] if (m[v, u] and d_in[v, u] >= margin) else (acc[1] if (not m[v, u] and d_out[v, u] >= margin) else acc[2])
            for i, wi in zip(ids.tolist(), w.tolist()):
                tgt[i] = tgt.get(i, 0.0) + wi
    ids = np.array(sorted(set(acc[0]) | set(acc[1]) | set(acc[2])), int)
    return (ids,) + tuple(np.array([d.get(i, 0.0) for i in ids]) for d in acc)


def dominant_label_image(asset, cam: Camera, labels, P=None, stride: int = 1):
    """Per-pixel label with the largest visible contribution (-1 for background)."""
    P = P or project(asset, cam)
    out = -np.ones((cam.height, cam.width), np.int64)
    for v in range(0, cam.height, stride):
        for u in range(0, cam.width, stride):
            ids, w, _ = composite_pixel(P, u, v)
            if len(ids):
                out[v, u] = np.bincount(labels[ids], weights=w).argmax()
    return out


def cameras_from_json(path, frames=None, scale: float = 1.0):
    """Cameras from a cameras.json with per-frame OpenCV 'w2c' (4x4) and 'K' and a global 'res'
    (gs-mobility renders_sub format).  ``scale`` < 1 renders at reduced resolution."""
    import json
    d = json.loads(Path(path).read_text())
    res = d["res"]
    W = H = int(round(res * scale)) if np.isscalar(res) else None
    out = []
    for k, f in enumerate(d["frames"]):
        if frames is not None and k not in frames:
            continue
        M = np.asarray(f["w2c"], float)
        K = np.asarray(f["K"], float) * np.array([[scale], [scale], [1.0]])
        out.append(Camera(M[:3, :3], M[:3, 3], K[0, 0], K[1, 1], K[0, 2], K[1, 2], W, H))
    return out


def fibonacci_cameras(asset, n=120, size=200, fov_deg=40.0, margin=1.1):
    """n cameras on a Fibonacci sphere looking at the asset centre (like the capture rigs)."""
    lo, hi = np.percentile(asset.xyz, 1, 0), np.percentile(asset.xyz, 99, 0)
    c, rad = 0.5 * (lo + hi), 0.5 * np.linalg.norm(hi - lo)
    dist = margin * rad / np.sin(np.deg2rad(fov_deg) / 2)
    cams = []
    for k in range(n):
        z = 1 - 2 * (k + 0.5) / n
        r = np.sqrt(1 - z * z)
        phi = k * np.pi * (3 - np.sqrt(5))
        d = np.array([r * np.cos(phi), r * np.sin(phi), z])
        up = (0, 0, 1) if abs(z) < 0.95 else (0, 1, 0)
        cams.append(look_at(c + dist * d, c, up, fov_deg, size, size))
    return cams


def _max_visibility_one(args):
    asset, cam, stride = args
    P = project(asset, cam)
    vis = np.zeros(asset.n)
    for v in range(0, cam.height, stride):
        for u in range(0, cam.width, stride):
            ids, w, _ = composite_pixel(P, u, v)
            if len(ids):
                np.maximum.at(vis, ids, w)
    return vis


def max_visibility(asset, cams, stride: int = 1, processes: int = 8):
    """Per-Gaussian maximum visible contribution α·T over all pixels of all cameras."""
    from multiprocessing import get_context
    with get_context("fork").Pool(processes) as pool:
        vs = pool.map(_max_visibility_one, [(asset, c, stride) for c in cams])
    return np.max(np.stack(vs), 0)


# ---------------------------------------------------------------------------- local point / stroke prompts
def ground_point(asset, cam: Camera, uv, radius: int = 2, P=None, layer_gap=None, target: str = "dominant",
                 ambiguous_share: float = 0.35):
    """Ground one click (or a short stroke: several uv) to Gaussian seeds with depth-layer analysis.

    The visible contributions under the brush are clustered into depth layers (a new layer starts
    where consecutive contributor depths jump by more than ``layer_gap``).  ``target``:
      "dominant"  the layer with the largest visible weight (default)
      "front" / "behind"  the nearest / a farther layer (when the prompt targets see-through structure)
    Returns status "ok" with seeds (Gaussians covering 80 % of the chosen layer's weight) and a
    confidence, or "unresolved" with the reason (empty; two layers of comparable weight)."""
    P = P or project(asset, cam)
    acc = {}
    for (u, v) in np.atleast_2d(uv):
        for du in range(-radius, radius + 1):
            for dv in range(-radius, radius + 1):
                if du * du + dv * dv > radius * radius:
                    continue
                uu, vv = int(round(u)) + du, int(round(v)) + dv
                if 0 <= uu < cam.width and 0 <= vv < cam.height:
                    ids, w, _ = composite_pixel(P, uu, vv)
                    for i, wi in zip(ids.tolist(), w.tolist()):
                        acc[i] = acc.get(i, 0.0) + wi
    if not acc:
        return {"status": "unresolved", "reason": "empty: no visible Gaussian under the prompt"}
    ids = np.fromiter(acc, int)
    w = np.fromiter(acc.values(), float)
    d = P["depth"][ids]
    o = np.argsort(d)
    ids, w, d = ids[o], w[o], d[o]
    if layer_gap is None:
        layer_gap = 4.0 * float(np.median(np.sqrt(np.maximum(np.linalg.eigvalsh(asset.cov[ids])[:, 2], 1e-12))))
    layer = np.concatenate([[0], np.cumsum(np.diff(d) > layer_gap)])
    lw = np.bincount(layer, weights=w)
    share = lw / lw.sum()
    if target == "front":
        L = 0
    elif target == "behind":
        L = int(np.argmax(np.where(np.arange(len(lw)) > 0, lw, -1))) if len(lw) > 1 else 0
    else:
        L = int(np.argmax(lw))
    srt = np.sort(share)[::-1]
    if target == "dominant" and len(srt) > 1 and srt[1] >= ambiguous_share:
        return {"status": "unresolved", "reason": f"two depth layers of comparable visible weight ({srt[0]:.2f} / {srt[1]:.2f})",
                "layers": len(lw)}
    m = layer == L
    li, lw_ = ids[m], w[m]
    order = np.argsort(-lw_)
    k = int(np.searchsorted(np.cumsum(lw_[order]) / lw_.sum(), 0.8) + 1)
    return {"status": "ok", "seeds": li[order[:k]].tolist(), "weights": lw_[order[:k]].round(5).tolist(),
            "layer_share": float(share[L]), "layers": int(len(lw)), "coverage": float(min(1.0, w.sum() / max(1, np.pi * (radius + 0.5) ** 2))),
            "confidence": float(share[L] * min(1.0, w.sum() / max(1, np.pi * (radius + 0.5) ** 2)))}
