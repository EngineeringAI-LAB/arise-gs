"""Program part of a recovery: overview views, plan execution, joints, checks, output.

overview pack   load, rasterised views, orthographic scatter sheets with world-unit grids, axis profiles with detected gaps,
                numbered candidate regions (connected pieces, colour pieces, repeat groups)
plan execution  labels from the plan's mask expressions, joints from part geometry, sense by a collision test, overlay /
                motion sheets, checklist reconciliation, uncovered candidates
output          part_labels.npy + articulation.json

Runs in the main environment (numpy, scipy, scikit-learn, matplotlib) with gs_native_graph (io / render) on sys.path.
No GT is read anywhere in this module.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import os
CODEBASE = os.environ.get("ARISE_CODEBASE", str(Path(__file__).resolve().parents[1]))
if CODEBASE not in sys.path:
    sys.path.insert(0, CODEBASE)
from gs_native_graph import io as GIO  # noqa: E402
from gs_native_graph import render as GR  # noqa: E402
import proud_trim as PT  # noqa: E402  (executor: a part mounted on a part keeps only its Gaussians standing proud of the parent)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

AX = {"x": 0, "y": 1, "z": 2}
UNIT = {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1], "+x": [1, 0, 0], "+y": [0, 1, 0], "+z": [0, 0, 1],
        "-x": [-1, 0, 0], "-y": [0, -1, 0], "-z": [0, 0, -1]}
# orthographic views: name -> (horizontal axis, vertical axis, depth axis, viewer sits on the + side of depth?)
ORTHO = {"x+": ("y", "z", "x", True), "x-": ("y", "z", "x", False), "y+": ("x", "z", "y", True), "y-": ("x", "z", "y", False),
         "z+": ("x", "y", "z", True), "z-": ("x", "y", "z", False)}


def vec(v):
    if isinstance(v, str):
        if v not in UNIT:
            raise ValueError(f"direction {v!r}: use x / y / z / +x ... / -z or a 3-vector")
        v = UNIT[v]
    a = np.asarray(v, float).reshape(3)
    n = np.linalg.norm(a)
    if n < 1e-9:
        raise ValueError("zero direction")
    return a / n


# ============================================================================ object
@dataclass
class Obj:
    path: str
    asset: object = None
    xyz: np.ndarray = None
    rgb: np.ndarray = None
    op: np.ndarray = None
    lo: np.ndarray = None
    hi: np.ndarray = None
    diag: float = 1.0
    vis: np.ndarray = None          # opacity > 0.2: what plots and candidates use
    cands: list = field(default_factory=list)
    cand_mask: dict = field(default_factory=dict)

    @property
    def n(self):
        return len(self.xyz)


def load(path) -> Obj:
    a = GIO.load_gs(path)
    xyz = np.asarray(a.xyz, float)
    o = Obj(str(path), a, xyz, np.clip(np.asarray(a.dc_rgb, float), 0, 1), np.asarray(a.opacity, float))
    o.vis = o.op > 0.2
    o.lo, o.hi = np.percentile(xyz[o.vis], 0.5, 0), np.percentile(xyz[o.vis], 99.5, 0)
    o.diag = float(np.linalg.norm(o.hi - o.lo))
    return o


def nice_step(span):
    raw = span / 8.0
    p = 10 ** np.floor(np.log10(raw))
    return float(min((1, 2, 2.5, 5, 10), key=lambda m: abs(m * p - raw)) * p)


# ============================================================================ background figures
# matplotlib figures (numpy only, no GPU) are drawn in forked children while the parent renders on the GPU; same functions,
# same files.  WU_PAR=0 draws them in-process (old behaviour).
import multiprocessing as _mp  # noqa: E402
_PAR = os.environ.get("WU_PAR", "1") != "0"


def bg(fn, *a, **k):
    if not _PAR:
        return ("done", fn(*a, **k))
    r, w = _mp.get_context("fork").Pipe(duplex=False)

    def run():
        try:
            w.send(("ok", fn(*a, **k)))
        except BaseException as e:  # noqa: BLE001
            w.send(("err", f"{type(e).__name__}: {e}"))
        finally:
            w.close()
    p = _mp.get_context("fork").Process(target=run, daemon=True)
    p.start()
    w.close()
    return (p, r)


def join(h):
    if h[0] == "done":
        return h[1]
    p, r = h
    status, val = r.recv()
    p.join()
    if status == "err":
        raise RuntimeError(f"background figure failed: {val}")
    return val


# ============================================================================ stage 0: overview pack
def render_sheet(o: Obj, out: Path, colors=None, title="", size=360):
    """Rasterised views: 8 around at 20 deg elevation + top + low; one sheet, each tile labelled with its viewing direction."""
    cams = GR.orbit_cameras(o.asset, n_views=8, elevations=(20.0,), size=size, mask=o.vis)
    cams += GR.orbit_cameras(o.asset, n_views=1, elevations=(80.0,), size=size, mask=o.vis)
    cams += GR.orbit_cameras(o.asset, n_views=1, elevations=(-30.0,), azimuth0=45.0, size=size, mask=o.vis)
    names = [f"az{int(45 * k)} el20" for k in range(8)] + ["top el80", "below el-30"]
    r = GR.render(o.asset, cams, colors=colors)
    c = 0.5 * (o.lo + o.hi)
    fig, axs = plt.subplots(2, 5, figsize=(17, 7.4))
    for k, ax in enumerate(axs.flat):
        ax.imshow(np.clip(r["rgb"][k], 0, 1))
        d = cams[k].center - c
        d = d / np.linalg.norm(d)
        lab = " ".join(f"{s}{'+' if v > 0 else '-'}" for s, v in zip("xyz", d) if abs(v) > 0.35)
        ax.set_title(f"{names[k]}  camera at {lab}", fontsize=9)
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=72)
    plt.close(fig)


def ortho_sheet(o: Obj, out: Path, colors=None, labels=None, names=None, title="", views=("x+", "x-", "y+", "y-", "z+", "z-"),
                annotate=None, highlight=None):
    """Orthographic scatter views (nearest Gaussian drawn last) with a world-unit grid.  colors (N,3) overrides appearance;
    annotate: list of (text, xyz) drawn at the projected point; highlight: bool mask drawn on top in its own colour."""
    col = o.rgb if colors is None else colors
    m = o.vis
    rows = 2 if len(views) > 3 else 1
    cols = int(np.ceil(len(views) / rows))
    fig, axs = plt.subplots(rows, cols, figsize=(6.0 * cols, 5.6 * rows))
    axs = np.atleast_1d(axs).ravel()
    for ax, v in zip(axs, views):
        h, vv, d, plus = ORTHO[v]
        hi_, vi_, di_ = AX[h], AX[vv], AX[d]
        idx = np.flatnonzero(m)
        order = idx[np.argsort(o.xyz[idx, di_] * (1 if plus else -1))]
        x, y = o.xyz[order, hi_], o.xyz[order, vi_]
        if not plus and v[0] in "xy":                     # look from the - side: mirror so the image is what a viewer sees
            x = -x
        ax.scatter(x, y, c=col[order], s=1.2, linewidths=0)
        if highlight is not None:
            hm = highlight[order]
            ax.scatter(x[hm], y[hm], c=[[1.0, 0.1, 0.6]], s=1.6, linewidths=0)
        if annotate:
            for txt, p in annotate:
                px, py = p[hi_], p[vi_]
                ax.text(-px if (not plus and v[0] in "xy") else px, py, txt, fontsize=7, color="k",
                        bbox=dict(boxstyle="round,pad=0.1", fc="w", alpha=0.75, lw=0))
        st = nice_step(max(o.hi[hi_] - o.lo[hi_], o.hi[vi_] - o.lo[vi_]))
        ax.set_aspect("equal")
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(st))
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(st))
        if not plus and v[0] in "xy":
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda t, _: f"{-t:g}"))
        ax.grid(True, lw=0.4, alpha=0.6)
        ax.tick_params(labelsize=7)
        ax.set_xlabel(f"{h} (world)", fontsize=8)
        ax.set_ylabel(f"{vv} (world)", fontsize=8)
        ax.set_title(f"view from {d}{'+' if plus else '-'} side (looking toward {d}{'-' if plus else '+'})", fontsize=9)
    for ax in axs[len(views):]:
        ax.axis("off")
    if names:
        handles = [matplotlib.patches.Patch(color=c, label=t) for t, c in names]
        fig.legend(handles=handles, loc="lower center", ncol=min(6, len(handles)), fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0.06 if names else 0, 1, 0.97))
    fig.savefig(out, dpi=70)
    plt.close(fig)


def profiles(o: Obj, out: Path, bins=120):
    """Opacity-weighted density and mean colour along x, y, z; gaps = runs of bins below 20 % of the local median."""
    gaps = {}
    fig, axs = plt.subplots(3, 1, figsize=(11, 7.5))
    for ax, a in zip(axs, "xyz"):
        k = AX[a]
        x = o.xyz[o.vis, k]
        edges = np.linspace(o.lo[k], o.hi[k], bins + 1)
        h, _ = np.histogram(x, edges, weights=o.op[o.vis])
        ctr = 0.5 * (edges[1:] + edges[:-1])
        med = np.array([np.median(h[max(0, i - 10): i + 11]) for i in range(bins)])
        low = h < 0.2 * np.maximum(med, 1e-9)
        g = []
        i = 0
        while i < bins:
            if low[i] and 3 <= i < bins - 3:
                j = i
                while j + 1 < bins and low[j + 1]:
                    j += 1
                g.append([round(float(edges[i]), 4), round(float(edges[j + 1]), 4)])
                i = j + 1
            else:
                i += 1
        gaps[a] = g
        idx = np.clip(np.digitize(x, edges) - 1, 0, bins - 1)
        rv = o.rgb[o.vis].astype(np.float64)
        cnt = np.bincount(idx, minlength=bins)
        colr = np.stack([np.bincount(idx, rv[:, c], minlength=bins) for c in range(3)], 1) / np.maximum(cnt, 1)[:, None]
        colr[cnt == 0] = 1.0
        ax.bar(ctr, h, width=edges[1] - edges[0], color=np.clip(colr, 0, 1), edgecolor="none")
        for lo_, hi_ in g:
            ax.axvspan(lo_, hi_, color="red", alpha=0.25)
        ax.set_title(f"density along {a} (bar colour = mean colour; red = gap)", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(nice_step(o.hi[k] - o.lo[k])))
        ax.grid(True, axis="x", lw=0.4, alpha=0.6)
    fig.tight_layout()
    fig.savefig(out, dpi=70)
    plt.close(fig)
    return gaps


def candidates(o: Obj, max_list=25):
    """Numbered candidate regions: connected pieces (DBSCAN on visible centres), colour pieces (k-means colour clusters split
    into connected pieces), and repeat groups (pieces of similar size and extent).  Every Gaussian is assigned to its nearest
    visible piece so a candidate mask covers the invisible ones too."""
    from scipy.spatial import cKDTree
    from sklearn.cluster import DBSCAN, KMeans
    vis_idx = np.flatnonzero(o.vis)
    P = o.xyz[vis_idx]
    eps = 0.012 * o.diag
    tree_all = None
    cands = []

    def add(kind, member_vis, note=""):
        nonlocal tree_all
        if member_vis.sum() < 25:
            return
        cid = f"C{len(cands)}"
        sub = vis_idx[member_vis]
        cands.append({"id": cid, "kind": kind, "n_vis": int(member_vis.sum()), "_vis": sub, "note": note})

    lab = DBSCAN(eps=eps, min_samples=8).fit_predict(P)
    sizes = np.bincount(lab[lab >= 0]) if (lab >= 0).any() else np.array([])
    big = int(np.argmax(sizes)) if len(sizes) else -1
    for k in np.argsort(-sizes):
        if k == big:
            continue
        add("piece", lab == k)
    km = KMeans(6, n_init=4, random_state=0).fit(o.rgb[vis_idx])
    med_rgb = np.median(o.rgb[vis_idx], 0)
    vol_obj = float(np.prod(np.maximum(o.hi - o.lo, 1e-6)))
    for c in range(6):
        mc = km.labels_ == c
        # a colour piece is a candidate only when its colour stands out from the object and the piece is compact
        if mc.sum() < 40 or mc.mean() > 0.6 or np.linalg.norm(km.cluster_centers_[c] - med_rgb) < 0.15:
            continue
        sl = DBSCAN(eps=eps, min_samples=8).fit_predict(P[mc])
        for k in np.unique(sl[sl >= 0]):
            mm = np.zeros(len(P), bool)
            mm[np.flatnonzero(mc)[sl == k]] = True
            Q = P[mm]
            if 40 <= mm.sum() <= 0.3 * len(P) and np.prod(np.maximum(np.ptp(Q, 0), 1e-6)) < 0.15 * vol_obj:
                add("colour", mm, f"colour {np.round(km.cluster_centers_[c], 2).tolist()}")
    # assign every Gaussian to its nearest visible point's candidate membership (per candidate: within 1.5 eps of it)
    tree_all = cKDTree(o.xyz)
    for c in cands:
        pts = o.xyz[c["_vis"]]
        nb = cKDTree(pts).query(o.xyz, k=1, distance_upper_bound=0.6 * eps)[0]
        m = np.isfinite(nb)
        m[c["_vis"]] = True
        c["_mask"] = m
        X = o.xyz[c["_vis"]]
        c.update(n=int(m.sum()), centroid=np.round(X.mean(0), 4).tolist(), bbox_min=np.round(X.min(0), 4).tolist(),
                 bbox_max=np.round(X.max(0), 4).tolist(), rgb=np.round(o.rgb[c["_vis"]].mean(0), 2).tolist())
    # drop near-duplicates (colour piece that equals a connected piece)
    keep = []
    for c in sorted(cands, key=lambda c: -c["n"]):
        if any((c["_mask"] & k["_mask"]).sum() > 0.9 * min(c["n"], k["n"]) and abs(c["n"] - k["n"]) < 0.2 * max(c["n"], k["n"])
               for k in keep):
            continue
        keep.append(c)
    keep = keep[:max_list]
    for i, c in enumerate(keep):
        c["id"] = f"C{i}"
    # repeat groups: similar size (within 35 %) and sorted extents (within 35 %)
    ext = [np.sort(np.array(c["bbox_max"]) - np.array(c["bbox_min"])) for c in keep]
    used, groups = set(), []
    for i, a in enumerate(keep):
        if i in used:
            continue
        g = [i]
        for j in range(i + 1, len(keep)):
            b = keep[j]
            if j in used or a["kind"] != b["kind"]:
                continue
            if abs(a["n"] - b["n"]) < 0.35 * max(a["n"], b["n"]) and np.all(np.abs(ext[i] - ext[j]) < 0.35 * np.maximum(ext[i], 1e-6) + 0.01 * o.diag):
                g.append(j)
        if len(g) >= 2:
            used.update(g)
            groups.append([keep[k]["id"] for k in g])
    o.cands = keep
    o.cand_mask = {c["id"]: c["_mask"] for c in keep}
    return keep, groups


def cand_table(cands):
    rows = ["id | kind | n | centroid | bbox_min | bbox_max | mean rgb | note"]
    for c in cands:
        rows.append(f"{c['id']} | {c['kind']} | {c['n']} | {c['centroid']} | {c['bbox_min']} | {c['bbox_max']} | {c['rgb']} | {c['note']}")
    return "\n".join(rows)


PALETTE = np.array([[0.90, 0.10, 0.10], [0.10, 0.55, 0.95], [0.10, 0.75, 0.20], [0.95, 0.60, 0.05], [0.60, 0.20, 0.85],
                    [0.05, 0.80, 0.80], [0.95, 0.85, 0.10], [0.85, 0.35, 0.60], [0.45, 0.30, 0.10], [0.20, 0.20, 0.70],
                    [0.50, 0.85, 0.50], [0.95, 0.45, 0.40], [0.30, 0.60, 0.60], [0.70, 0.70, 0.20], [0.60, 0.60, 0.95]])


def pal(k):
    return PALETTE[k % len(PALETTE)]


def overview(o: Obj, d: Path):
    """Stage 0: writes the images into d and returns (image paths, text facts)."""
    d.mkdir(parents=True, exist_ok=True)
    h_or = bg(ortho_sheet, o, d / "s0_ortho.png", title="orthographic views of Gaussian centres, world-unit grid (read coordinates here)")
    h_pr = bg(profiles, o, d / "s0_profiles.png")
    render_sheet(o, d / "s0_render.png", title="rasterised views (appearance)")
    cands, groups = candidates(o)
    grey = np.tile([[0.82, 0.82, 0.82]], (o.n, 1))
    for k, c in enumerate(cands):
        grey[c["_mask"]] = pal(k)
    h_ca = bg(ortho_sheet, o, d / "s0_candidates.png", colors=grey, views=("x+", "y+", "z+", "x-", "y-", "z-"),
              annotate=[(c["id"], c["centroid"]) for c in cands], title="numbered candidate regions (grey = not a candidate)")
    gaps = join(h_pr)
    join(h_or)
    join(h_ca)
    facts = {"n_gaussians": o.n, "bbox_min": np.round(o.lo, 4).tolist(), "bbox_max": np.round(o.hi, 4).tolist(),
             "diag": round(o.diag, 4), "gaps": gaps, "repeat_groups": groups, "candidates": cand_table(cands)}
    return [d / "s0_render.png", d / "s0_ortho.png", d / "s0_profiles.png", d / "s0_candidates.png"], facts


# ============================================================================ stage 2: plan executor
def eval_mask(e, o: Obj):
    """Mask expression -> bool (N,).  See PLAN_SPEC in wu_prompts for the operators."""
    op = e.get("op")
    X = o.xyz
    if op == "all":
        return np.ones(o.n, bool)
    if op == "candidate":
        m = np.zeros(o.n, bool)
        for i in e["ids"]:
            i = f"C{int(i)}" if isinstance(i, (int, float)) or (isinstance(i, str) and i.strip().isdigit()) else str(i).strip()
            if i not in o.cand_mask:
                raise ValueError(f"unknown candidate {i}")
            m |= o.cand_mask[i]
        return m
    if op == "box":
        lo, hi = np.asarray(e["min"], float), np.asarray(e["max"], float)
        return np.all((X >= lo) & (X <= hi), 1)
    if op == "slab":
        nrm = vec(e.get("normal") or e.get("axis"))
        s = X @ nrm
        return (s >= float(e.get("lo", -np.inf))) & (s <= float(e.get("hi", np.inf)))
    if op == "polygon":
        from matplotlib.path import Path as MPath
        a, b = e["plane"]
        uv = X[:, [AX[a], AX[b]]]
        m = MPath(np.asarray(e["points"], float)).contains_points(uv)
        if "depth" in e:
            c = ({"x", "y", "z"} - {a, b}).pop()
            lo, hi = e["depth"]
            m &= (X[:, AX[c]] >= lo) & (X[:, AX[c]] <= hi)
        return m
    if op == "cylinder":
        p, ax = np.asarray(e["point"], float), vec(e["axis"])
        v = X - p
        h = v @ ax
        r = np.linalg.norm(v - h[:, None] * ax, axis=1)
        m = (r <= float(e["r_max"])) & (r >= float(e.get("r_min", 0.0)))
        if "h" in e:
            m &= (h >= e["h"][0]) & (h <= e["h"][1])
        return m
    if op == "sphere":
        return np.linalg.norm(X - np.asarray(e["center"], float), axis=1) <= float(e["r"])
    if op == "color":
        return np.linalg.norm(o.rgb - np.asarray(e["rgb"], float), axis=1) <= float(e.get("tol", 0.12))
    if op in ("and", "or", "minus"):
        ms = [eval_mask(x, o) for x in e["args"]]
        if op == "and":
            return np.logical_and.reduce(ms)
        if op == "or":
            return np.logical_or.reduce(ms)
        r = ms[0].copy()
        for x in ms[1:]:
            r &= ~x
        return r
    raise ValueError(f"unknown mask op {op!r}")


ISLAND_CFG = {"link": 0.01, "min_relief": 0.002, "min_pts": 6, "min_cover": 0.8, "count_tol": 0.25}


def press_islands(idx, o: Obj, k, outward, info=None):
    """3-D evidence for a row of press buttons: the Gaussians standing proud of the panel (upper half of the relief along the
    outward direction) form one island per key.  Returns a label per mask point (nearest island) or None when the evidence is
    weak: no relief, islands do not hold most proud points, or their count is far from the planner's k."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    c = ISLAND_CFG
    P = o.xyz[idx]; vis = o.vis[idx]
    if vis.sum() < 3 * k:
        return None
    h = P @ outward; hv = h[vis]
    lo, hi = np.percentile(hv, 20), np.percentile(hv, 98)
    if info is not None:
        info["relief"] = round(float((hi - lo) / o.diag), 4)
    if hi - lo <= c["min_relief"] * o.diag:
        return None
    sel = vis & (h > (lo + hi) / 2)
    Q = P[sel]
    pr = cKDTree(Q).query_pairs(c["link"] * o.diag, output_type="ndarray")
    _, lab = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(Q), len(Q))), directed=False)
    sz = np.bincount(lab)
    ok = sz >= c["min_pts"]
    if not ok.any():
        return None
    big = np.flatnonzero(sz >= max(c["min_pts"], 0.25 * np.median(sz[ok])))
    cover = float(sz[big].sum() / len(Q))
    if info is not None:
        info.update(islands=int(len(big)), cover=round(cover, 3))
    if len(big) < 2 or cover < c["min_cover"] or abs(len(big) - k) > max(2, c["count_tol"] * k):
        return None
    keep = np.isin(lab, big)
    _, nn = cKDTree(Q[keep]).query(P)
    return np.searchsorted(big, lab[keep][nn])


def split_mask(m, o: Obj, k, plane=None, outward=None, info=None):
    """Split a mask into k pieces by k-means on centres (optionally in a 2-D plane 'xy' / 'xz' / 'yz').
    outward (press rows): when the keys stand as clear islands above the panel, split by those islands instead (their count
    may differ a little from k); otherwise k-means as before."""
    from sklearn.cluster import KMeans
    idx = np.flatnonzero(m)
    if len(idx) < k:
        return [m]
    lab = None
    if outward is not None and os.environ.get("ARISE_PRESS_ISLANDS", "1") != "0":
        try:
            lab = press_islands(idx, o, int(k), np.asarray(outward, float), info)
        except Exception as e:  # noqa: BLE001   weak / failed evidence keeps k-means
            lab = None
            if info is not None:
                info["error"] = repr(e)[:120]
    if lab is not None:
        k = int(lab.max()) + 1
        if info is not None:
            info["used"] = True
    else:
        F = o.xyz[idx][:, [AX[plane[0]], AX[plane[1]]]] if plane else o.xyz[idx]
        lab = KMeans(int(k), n_init=8, random_state=0).fit_predict(F)
    out = []
    for c in range(int(k)):
        mm = np.zeros(o.n, bool)
        mm[idx[lab == c]] = True
        out.append(mm)
    cen = [o.xyz[x].mean(0) for x in out]                   # stable order: by the split plane's first axis, then second
    keyax = [AX[plane[0]], AX[plane[1]]] if plane else [0, 1]
    order = sorted(range(len(out)), key=lambda i: (round(cen[i][keyax[0]] / (0.02 * o.diag)), cen[i][keyax[1]]))
    return [out[i] for i in order]


class Occupancy:
    """Voxel occupancy of a point set (for the collision test of the sense check)."""

    def __init__(self, pts, vox):
        self.vox = vox
        self.keys = set(map(tuple, np.floor(pts / vox).astype(np.int64)))

    def hits(self, pts):
        k = np.floor(pts / self.vox).astype(np.int64)
        return int(sum(tuple(x) in self.keys for x in k))


class SolidFill:
    """Voxel occupancy of a point set with its enclosed interior filled (for the solid sense check).  A voxel is solid when
    it is occupied (dilated by one voxel) or when an occupied voxel lies on it along all six axis directions.  Gaussians sit
    on surfaces only, so a door that swings into a hollow cabinet / drum meets no surface Gaussians: Occupancy cannot see it,
    the filled interior can."""

    def __init__(self, pts, vox, pad=3):
        from scipy import ndimage
        self.vox = vox
        self.lo = pts.min(0) - pad * vox
        k = np.floor((pts - self.lo) / vox).astype(np.int64)
        shape = tuple((k.max(0) + pad + 1).tolist())
        g = np.zeros(shape, bool)
        g[tuple(k.T)] = True
        g = ndimage.binary_dilation(g, iterations=1)
        enc = np.ones(shape, bool)
        for ax in range(3):
            enc &= np.maximum.accumulate(g, axis=ax)
            enc &= np.flip(np.maximum.accumulate(np.flip(g, ax), axis=ax), ax)
        self.solid = g | enc

    def frac(self, pts):
        k = np.floor((pts - self.lo) / self.vox).astype(np.int64)
        ok = np.all((k >= 0) & (k < np.array(self.solid.shape)), 1)
        r = np.zeros(len(pts), bool)
        r[ok] = self.solid[tuple(k[ok].T)]
        return float(r.mean()) if len(pts) else 0.0


SOLID_CFG = {"on": True, "vox": 0.02, "min_in": 0.4, "min_gap": 0.3, "min_pts": 30, "flat_ratio": 0.25, "max_axis_dot": 0.5}


_SOLID_CACHE = {}


def swings_out_of_plane(jt, P, cfg=SOLID_CFG):
    """True for a slide, or for a hinge whose part is a flat panel (door, lid, flap) turning about an axis that lies in its
    plane, so that the panel sweeps the space in front of / behind it.  A part turning in its own plane (knife tool, scissor
    blade, swing arm about its thin direction) sweeps sideways; the solid test says nothing about its sense."""
    if jt["type"] == "prismatic":
        return True
    w, V = np.linalg.eigh(np.cov((P - P.mean(0)).T))
    if w[1] <= 0 or w[0] / w[1] > cfg["flat_ratio"]:
        return False
    return abs(float(V[:, 0] @ vec(jt["axis"]))) < cfg["max_axis_dot"]


def rot(points, axis, origin, ang):
    a = vec(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
    return (points - origin) @ R.T + origin


# Edge-hinge pivot on the part's own hinge edge.  The old pivot took the extreme of the part along "edge" and, separately,
# the extreme along the third direction (normal to axis and edge) over the WHOLE part: a corner of the bounding box.  For a flat
# panel lying in the axis / edge plane that corner is on the panel; for a sloped lid (dumpster, sloped desk lid), a domed or
# bulging part it lies off the part (below the high back edge of a sloped lid, inside the bulge of a porthole door).  Here the
# third-direction extreme is read only from the Gaussians in the hinge-edge strip (the band of the part nearest its "edge"
# side), i.e. where the hinge actually is.  Weak evidence keeps the old pivot: too few strip points, or a shift below
# min_shift part sizes (flat doors / lids are bit-identical to before).
EDGE_CFG = {"on": os.environ.get("ARISE_EDGE_STRIP", "1") != "0", "band": 0.05, "min_pts": 10, "min_shift": 0.03}


def edge_strip_shift(P, e, third, q, cfg=EDGE_CFG):
    """-> (shift along `third` that moves the bounding-box pivot onto the hinge-edge strip, info dict).  0.0 = keep."""
    se, st = P @ e, P @ third
    hi = np.percentile(se, 98)
    strip = st[se >= hi - cfg["band"] * np.ptp(se)]
    info = {"strip_pts": int(len(strip))}
    if not cfg.get("on") or len(strip) < cfg["min_pts"]:
        return 0.0, dict(info, applied=False)
    d = float(np.percentile(strip, q) - np.percentile(st, q))
    size = float(np.ptp(P, 0).max()) or 1e-9
    info["shift_part_sizes"] = round(abs(d) / size, 4)
    if abs(d) / size <= cfg["min_shift"]:
        return 0.0, dict(info, applied=False)
    return d, dict(info, applied=True)


# Handle-side hinge check.  A door / flap carries its handle on the edge OPPOSITE its hinge.  For a flat panel
# hinged on the planner's "edge" side, the Gaussians standing just proud of the panel's outer face inside its footprint (the
# handle, from the part or the body) are read; when they form ONE compact cluster lying at the declared hinge edge, the hinge
# is on the wrong edge: the edge is swapped and the axis reversed (the door still opens outward).  Weak or unclear evidence
# (not a flat panel, no compact handle, handle spread across the panel or in its middle) keeps the planner's edge.
HANDLE_CFG = {"on": os.environ.get("ARISE_HANDLE_SIDE", "1") != "0", "flat": 0.25, "proud_lo": 0.006, "proud_hi": 0.08,
              "min_pts": 8, "max_share": 0.15, "max_spread": 0.3, "at_hinge": 0.8}


def handle_side(P, rest, A, e, diag, cfg=HANDLE_CFG):
    """-> (swap: bool, info).  P = part points, rest = everything else, A = hinge axis, e = unit side of the hinge (perp. to A)."""
    info = {}
    if not cfg.get("on") or len(P) < 50:
        return False, dict(info, why="off / small")
    third = np.cross(A, e)
    sa, se, st = P @ A, P @ e, P @ third
    a0, a1 = np.percentile(sa, [1, 99]); e0, e1 = np.percentile(se, [1, 99]); t0, t1 = np.percentile(st, [1, 99])
    w = e1 - e0
    if w <= 0 or (t1 - t0) > cfg["flat"] * w or (t1 - t0) > cfg["flat"] * (a1 - a0):
        return False, dict(info, why="not a flat panel")
    out = 1.0 if (P.mean(0) - rest.mean(0)) @ third >= 0 else -1.0     # outer face: away from the body
    front = np.median(out * st)
    X = np.vstack([P, rest])
    xa, xe, xt = X @ A, X @ e, out * (X @ third) - front
    cand = (xa > a0) & (xa < a1) & (xe > e0) & (xe < e1) & (xt > cfg["proud_lo"] * diag) & (xt < cfg["proud_hi"] * diag)
    n = int(cand.sum())
    info.update(handle_pts=n)
    if n < cfg["min_pts"] or n > cfg["max_share"] * len(P):
        return False, dict(info, why="no compact handle")
    he = xe[cand]
    u = float((np.median(he) - e0) / w)
    spread = float((np.percentile(he, 95) - np.percentile(he, 5)) / w)
    info.update(handle_pos=round(u, 3), handle_spread=round(spread, 3))
    if spread > cfg["max_spread"] or u < cfg["at_hinge"]:
        return False, dict(info, why="handle not at the hinge edge")
    return True, dict(info, why="compact handle at the declared hinge edge: hinge moved to the opposite edge")


def joint_from_template(j, P, rest, o: Obj, info=None):
    """Joint dict from a template and the part's points P (visible ones); rest = points of everything else (visible).
    info: optional dict that receives fit notes (edge_hinge: the hinge-edge strip pivot rule) for the receipt."""
    t = j["template"]
    c = P.mean(0)
    if t == "custom":
        out = {"type": j["type"], "axis": vec(j["axis"]).tolist(), "origin": list(map(float, j.get("origin", c)))}
        if j.get("limit") is not None:
            out["limits_predicted"] = [0.0, float(j["limit"])]
        return out
    if t == "edge_hinge":
        A = vec(j["axis"])
        e = vec(j["edge"])                                   # the side of the part the hinge is on
        e = e - (e @ A) * A
        e /= np.linalg.norm(e)
        try:
            swap, hinfo = handle_side(P, rest, A, e, o.diag)
        except Exception as ex:  # noqa: BLE001   a failed reading keeps the planner's edge
            swap, hinfo = False, {"why": "error " + repr(ex)[:100]}
        if swap:
            e, A = -e, -A
        if info is not None:
            info["handle_side"] = dict(hinfo, swapped=bool(swap))
        third = np.cross(A, e)
        s_e = P @ e
        s_t = P @ third
        # hinge line: at the extreme of the part along e; along the third direction, on the side nearer the rest of the object
        near_rest = np.sign(((rest.mean(0) - c) @ third) or 1.0)
        q = 98 if near_rest > 0 else 2
        origin = c + (np.percentile(s_e, 98) - c @ e) * e + (np.percentile(s_t, q) - c @ third) * third
        try:
            d, fit = edge_strip_shift(P, e, third, q)
        except Exception as ex:  # noqa: BLE001   a failed strip reading keeps the old pivot
            d, fit = 0.0, {"applied": False, "error": repr(ex)[:120]}
        origin = origin + d * third
        if info is not None:
            info["edge_strip"] = fit
        return {"type": "revolute", "axis": A.tolist(), "origin": origin.tolist(),
                "limits_predicted": [0.0, float(j.get("limit", 1.57))]}
    if t == "slide":
        D = vec(j["direction"])
        ext = np.ptp(P @ D)
        return {"type": "prismatic", "axis": D.tolist(), "origin": c.tolist(),
                "limits_predicted": [0.0, float(j.get("limit", 0.8 * max(ext, 0.05 * o.diag)))]}
    if t == "press":
        D = vec(j["direction"])
        ext = np.ptp(P @ D)
        return {"type": "prismatic", "axis": D.tolist(), "origin": c.tolist(), "kind": "press",
                "limits_predicted": [0.0, float(j.get("limit", max(0.3 * ext, 0.005 * o.diag)))]}
    if t == "spin":
        if j.get("axis", "auto") == "auto":
            w, V = np.linalg.eigh(np.cov((P - c).T))
            A = V[:, 0]                                      # thinnest direction (wheel, knob face)
            A = A * np.sign(A[np.argmax(np.abs(A))])
        else:
            A = vec(j["axis"])
        out = {"type": "continuous" if j.get("limit") is None else "revolute", "axis": A.tolist(),
               "origin": list(map(float, j.get("origin", c)))}
        if j.get("limit") is not None:
            out["limits_predicted"] = [0.0, float(j["limit"])]
        return out
    raise ValueError(f"unknown joint template {t!r}")


def sense_check(jt, P, occ: Occupancy, o: Obj, fixed_sign=False, rest=None):
    """Collision count of the part moved by +step and -step against the rest; flips the axis when - collides clearly less
    (and the template did not pin the direction).  continuous joints are left alone.
    Solid check (when rest is given): if the surface test did not flip, the moved part is also tested against the rest with
    its enclosed interior filled (SolidFill); the axis is flipped when + puts clearly more of the part inside the body than -
    (a door / lid / drawer that opens into a hollow body) and the surface test does not clearly favour +."""
    if jt["type"] == "continuous":
        return {"checked": False}
    A, org = np.asarray(jt["axis"]), np.asarray(jt["origin"])
    lim = (jt.get("limits_predicted") or [0, 1.0])[1]
    if jt["type"] == "revolute":
        step = min(0.5, 0.5 * lim)
        mv = lambda s: rot(P, A, org, s * step)
    else:
        step = 0.5 * lim
        mv = lambda s: P + s * step * A
    hp, hm = occ.hits(mv(+1)), occ.hits(mv(-1))
    flip = (not fixed_sign) and hm < 0.7 * hp and hp - hm > 0.02 * len(P)
    out = {"checked": True, "hits_plus": hp, "hits_minus": hm, "flipped": bool(flip), "n_part": int(len(P))}
    c = SOLID_CFG
    if (not flip) and (not fixed_sign) and c.get("on") and rest is not None and len(P) >= c["min_pts"] and len(rest) >= 50 \
            and swings_out_of_plane(jt, P, c):
        try:
            key = (id(o), len(rest), round(float(rest.sum()), 4), round(float(c["vox"] * o.diag), 6))
            sf = _SOLID_CACHE.get(key)
            if sf is None:                   # rebuilds re-execute the same plan: the fill of an unchanged rest is reused
                if len(_SOLID_CACHE) > 64:
                    _SOLID_CACHE.clear()
                sf = _SOLID_CACHE[key] = SolidFill(rest, c["vox"] * o.diag)
            fp, fm = sf.frac(mv(+1)), sf.frac(mv(-1))
            out.update({"solid_plus": round(fp, 3), "solid_minus": round(fm, 3)})
            if fp >= c["min_in"] and fp - fm >= c["min_gap"] and hm <= 1.5 * hp + 0.02 * len(P):
                flip = True
                out.update({"flipped": True, "flip_rule": "solid"})
        except Exception as e:  # noqa: BLE001   a failed solid check leaves the joint unchanged
            out["solid_error"] = repr(e)[:120]
    if flip:
        jt["axis"] = (-A).tolist()
    return out


def execute(plan, o: Obj, precedence="later_wins"):
    """Plan -> (labels (N,) int, parts list for articulation.json, per-part report).  Later parts take precedence."""
    labels = np.zeros(o.n, np.int64)
    specs = []                                               # (name, mask, joint spec, parent, item)
    bad = []
    split_info = {}                                          # part name -> press-island reading of its split row
    for p in plan.get("parts", []):
        try:                                                 # v5: a bad part is skipped and reported, the rest still executes
            m = eval_mask(p["mask"], o)
        except Exception as e:  # noqa: BLE001
            bad.append({"name": p.get("name"), "error": f"mask: {type(e).__name__}: {e}"[:200]})
            continue
        if p.get("split"):
            outward = None
            if p["joint"].get("template") == "press" and p["joint"].get("direction"):
                outward = -vec(p["joint"]["direction"])      # a key is pressed INTO the body: proud side is opposite
            sinfo = {}
            ms = split_mask(m, o, p["split"]["k"], p["split"].get("plane"), outward=outward, info=sinfo)
            for i in range(1, len(ms) + 1):
                if sinfo:
                    split_info[f"{p['name']}_{i}"] = sinfo
            for i, mm in enumerate(ms, 1):
                specs.append((f"{p['name']}_{i}", mm, p["joint"], p.get("parent", "base"), p.get("item")))
        else:
            specs.append((p["name"], m, p["joint"], p.get("parent", "base"), p.get("item")))
    order = list(enumerate(specs, 1))
    if precedence == "small_wins":                      # R&D option: smaller parts are painted last, so a big part cannot eat them
        order.sort(key=lambda kv: -int(kv[1][1].sum()))
    for k, (_, m, _, _, _) in order:
        labels[m] = k
    report, parts = list(bad), []
    vox = 0.012 * o.diag
    names = {s[0]: k for k, s in enumerate(specs, 1)}
    trims = {}
    for k, (name, _, _, parent, _) in enumerate(specs, 1):   # proud trim: a small part mounted on a part (handle on a drawer)
        kp = names.get(parent)                                # keeps only its Gaussians standing proud of the parent's face
        if kp is None or kp == k:
            continue
        keep, tinfo = PT.proud_mask(o.xyz, o.vis, labels == k, labels == kp, o.diag)
        if keep is not None:
            labels[(labels == k) & ~keep] = kp
        trims[name] = tinfo
    for k, (name, _, j, parent, item) in enumerate(specs, 1):
        mine = (labels == k)
        Pv = o.xyz[mine & o.vis]
        if len(Pv) < 10:
            report.append({"label": k, "name": name, "n": int(mine.sum()), "error": "part has (almost) no Gaussians after precedence"})
            continue
        rest = o.xyz[(labels != k) & o.vis]                  # a child is tested against everything else, its parent included
        fit = {}
        jt = joint_from_template(j, Pv, rest, o, info=fit)
        sc = sense_check(jt, Pv, Occupancy(rest, vox), o, fixed_sign=bool(j.get("fixed_sign")) or j.get("template") == "press",
                         rest=rest)
        parts.append({"label": k, "name": name, "parent": parent if parent in names or parent == "base" else "base",
                      "item": item, "joint": jt})
        report.append({"label": k, "name": name, "item": item, "n": int(mine.sum()), "template": j["template"], "joint": jt,
                       "sense": sc, **({"fit": fit} if fit else {}),
                       **({"split_islands": split_info[name]} if name in split_info else {}),
                       **({"proud_trim": trims[name]} if name in trims else {}), "bbox_min": np.round(Pv.min(0), 4).tolist(), "bbox_max": np.round(Pv.max(0), 4).tolist()})
    # drop labels whose part failed
    ok = {p["label"] for p in parts}
    labels[~np.isin(labels, list(ok))] = 0
    return labels, parts, report


def check_pack(plan, o: Obj, labels, parts, report, d: Path, tag="s2", defer=False):
    """Stage 2 images + facts for the review call.  defer=True: also returns the background-figure handles (join before use)."""
    d.mkdir(parents=True, exist_ok=True)
    col = np.tile([[0.80, 0.80, 0.80]], (o.n, 1))
    for i, p in enumerate(parts):
        col[labels == p["label"]] = pal(i)
    legend = [(f"{p['label']} {p['name']} ({p['joint']['type']})", pal(i)) for i, p in enumerate(parts)]
    hs = [bg(ortho_sheet, o, d / f"{tag}_labels.png", colors=col, names=legend[:30],
             annotate=[(str(p["label"]), o.xyz[(labels == p["label"]) & o.vis].mean(0)) for p in parts],
             title="result: parts in colour, base grey (labels at part centres)")]
    n_show = min(len(parts), 20)
    if n_show:
        hs.append(bg(_motion_sheet, o, labels, parts, n_show, d / f"{tag}_motion.png"))
    render_sheet(o, d / f"{tag}_labels_render.png", colors=col, title="result rendered with part colours")
    # checklist reconciliation and uncovered candidates
    items = plan.get("checklist", [])
    rec = []
    for it in items:
        got = [p for p in parts if p.get("item") == it.get("item")]
        rec.append({"item": it.get("item"), "expected": it.get("count"), "found": len(got)})
    unc = []
    for c in o.cands:
        share = float((labels[c["_mask"]] > 0).mean())
        if share < 0.3:
            unc.append({"id": c["id"], "n": c["n"], "centroid": c["centroid"], "in_parts_share": round(share, 2)})
    imgs = [d / f"{tag}_labels.png", d / f"{tag}_labels_render.png"] + ([d / f"{tag}_motion.png"] if n_show else [])
    facts = {"parts": report, "checklist": rec, "uncovered_candidates": unc[:15],
             "parts_not_drawn_in_motion_sheet": max(0, len(parts) - n_show)}
    if defer:
        return imgs, facts, hs
    for h in hs:
        join(h)
    return imgs, facts


def _motion_sheet(o: Obj, labels, parts, n_show, out: Path):
    """Motion sheet: each part moved to 60 % of its limit (pink) over the object (grey), in the ortho view most perpendicular to its axis."""
    if n_show:
        cols = min(5, n_show)
        rows = int(np.ceil(n_show / cols))
        fig, axs = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.6 * rows))
        axs = np.atleast_1d(axs).ravel()
        for ax, p in zip(axs, parts[:n_show]):
            jt = p["joint"]
            A = np.asarray(jt["axis"])
            vname = ["x+", "y+", "z+"][int(np.argmax(np.abs(A)))]     # look along the axis (rotation plane visible)
            if jt["type"] == "prismatic":
                vname = ["x+", "y+", "z+"][int(np.argsort(np.abs(A))[0])]  # look across the slide direction
            h, vv, dd, _ = ORTHO[vname]
            m = (labels == p["label"]) & o.vis
            P = o.xyz[m]
            lim = (jt.get("limits_predicted") or [0, 1.0])[1]
            Q = rot(P, A, np.asarray(jt["origin"]), 0.6 * (lim if jt["type"] == "revolute" else 1.2)) if jt["type"] != "prismatic" \
                else P + 0.6 * lim * A
            B = o.xyz[o.vis & ~m]
            ax.scatter(B[:, AX[h]], B[:, AX[vv]], c=[[0.78, 0.78, 0.78]], s=0.5, linewidths=0)
            ax.scatter(P[:, AX[h]], P[:, AX[vv]], c=[[0.2, 0.4, 0.9]], s=0.7, linewidths=0)
            ax.scatter(Q[:, AX[h]], Q[:, AX[vv]], c=[[1.0, 0.1, 0.6]], s=0.7, linewidths=0)
            org = np.asarray(jt["origin"])
            ax.plot([org[AX[h]]], [org[AX[vv]]], "k+", ms=10, mew=2)
            ax.set_aspect("equal")
            ax.set_title(f"{p['label']} {p['name'][:18]} {jt['type'][:4]}\nview {vname}: blue rest, pink moved +", fontsize=7)
            ax.tick_params(labelsize=6)
        for ax in axs[n_show:]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out, dpi=70)
        plt.close(fig)


def write_output(o: Obj, labels, parts, out_dir: Path, meta=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "part_labels.npy", labels.astype(np.int16))
    art = {"n_gaussians": o.n, "frame": {"up": "+z", "unit": "asset"},
           "parts": [{"label": p["label"], "name": p["name"], "parent": p["parent"], "joint": p["joint"]} for p in parts],
           "trace": meta or {}}
    (out_dir / "articulation.json").write_text(json.dumps(art, indent=1))
