"""split_pieces skill, program side: a press part (button / key) that is really two buttons lying side by side.

Why: when a row of buttons is cut by k-means with too small a k, or an outline covers two neighbouring keys, one press part holds
two separate buttons.  The planner reads the image; the program sees it in 3D: the part is two connected pieces of nearly equal
size, separated by a gap, lying next to each other ACROSS the press direction (a drawer front + its box, or a button cap + its
stem, lie ALONG the motion direction and are left alone).

    twin_pieces(P, joint, vox, cfg)  -> None | dict(lab = piece index per point (0 / 1), shares, gap_vox, along)
    apply(xyz, labels, parts, select, vox, cfg) -> (labels, parts, report)

Calibrated on 50 development objects: fires on 3 parts (three remote 'btn_small_k' rows that each hold two round
buttons), on no other part of the 50 objects (drawers with front + back pieces, clock hands, fan heads with a guard ring,
buttons with a stray fleck are all left alone).
"""
from __future__ import annotations

import numpy as np

CFG = {"min_pts": 40,          # the part needs at least this many Gaussians
       "piece_min": 0.35,      # each of the two pieces holds at least this share of the part
       "balance_min": 0.6,     # smaller piece / larger piece
       "along_max": 0.35,      # |offset . press axis| / |offset| between the piece centres (side by side, not front / back)
       "gap_min_vox": 1.4,     # the two pieces are separated by at least this gap (voxels)
       "size_ratio_min": 0.5,  # the two pieces have similar footprints (smaller / larger extent across the axis)
       "max_share": 0.03}      # only small parts (buttons / keys): share of the object


def _components(P, vox):
    from scipy import ndimage
    q = np.floor((P - P.min(0)) / vox).astype(np.int64)
    dims = q.max(0) + 1
    if int(np.prod(dims)) > 2_000_000:
        return None, 0
    g = np.zeros(dims, bool)
    g[q[:, 0], q[:, 1], q[:, 2]] = True
    lab, n = ndimage.label(g, structure=np.ones((3, 3, 3), bool))
    return lab[q[:, 0], q[:, 1], q[:, 2]] - 1, n


def twin_pieces(P, joint, vox, cfg=None):
    """P: points of one part.  Returns the two-piece cut or None (with the old behaviour kept) when the evidence is weak."""
    c = {**CFG, **(cfg or {})}
    if (joint or {}).get("kind") != "press" or (joint or {}).get("type") != "prismatic" or len(P) < c["min_pts"]:
        return None
    a = np.asarray(joint.get("axis", [0, 0, 1]), float)
    a = a / (np.linalg.norm(a) + 1e-12)
    pl, n = _components(P, vox)
    if pl is None or n < 2:
        return None
    cnt = np.bincount(pl, minlength=n)
    order = np.argsort(-cnt)
    s0, s1 = cnt[order[0]] / len(P), cnt[order[1]] / len(P)
    if s1 < c["piece_min"] or s1 / s0 < c["balance_min"]:
        return None
    A, B = P[pl == order[0]], P[pl == order[1]]
    d = B.mean(0) - A.mean(0)
    along = float(abs(float(d @ a)) / (float(np.linalg.norm(d)) + 1e-12))
    if along > c["along_max"]:
        return None
    from scipy.spatial import cKDTree
    gap = float(cKDTree(A).query(B)[0].min()) / vox
    if gap < c["gap_min_vox"]:
        return None
    # footprint across the press axis: the two pieces must look like two buttons of similar size
    u = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(a, u)
    fa = np.sort([np.ptp(A @ u), np.ptp(A @ v)])
    fb = np.sort([np.ptp(B @ u), np.ptp(B @ v)])
    if min(fa[1], fb[1]) / max(fa[1], fb[1], 1e-12) < c["size_ratio_min"]:
        return None
    # every point (also the small crumbs) goes to the nearer of the two pieces
    ta, tb = cKDTree(A), cKDTree(B)
    lab = (tb.query(P)[0] < ta.query(P)[0]).astype(np.int64)
    return {"lab": lab, "shares": [round(float(s0), 2), round(float(s1), 2)], "gap_vox": round(gap, 2), "along": round(along, 2)}


def apply(xyz, labels, parts, select, vox, cfg=None, n_obj=None, suffix="_b"):
    """Cut every selected press part that the evidence shows to be two buttons.  The piece holding more Gaussians keeps the old name
    and label; the other becomes a new part (same parent, same press joint, origin at its own centre).  A part that cannot be cut
    stays unchanged and is reported."""
    c = {**CFG, **(cfg or {})}
    labels = labels.copy()
    out, rep = [], []
    nxt = int(max([int(labels.max())] + [int(p["label"]) for p in parts])) + 1
    names = {p["name"] for p in parts}
    n_obj = n_obj or len(xyz)
    for p in parts:
        if not select(p):
            out.append(p)
            continue
        m = labels == p["label"]
        P = xyz[m]
        if m.sum() > c["max_share"] * n_obj:
            out.append(p)
            rep.append({"part": p["name"], "split": False, "why": "part too large for a button"})
            continue
        cut = twin_pieces(P, p.get("joint") or {}, vox, c)
        if cut is None:
            out.append(p)
            rep.append({"part": p["name"], "split": False, "why": "not two side-by-side pieces"})
            continue
        lab = cut["lab"]
        keep = 0 if (lab == 0).sum() >= (lab == 1).sum() else 1
        idx = np.flatnonzero(m)
        new_idx = idx[lab != keep]
        nm = p["name"] + suffix
        while nm in names:
            nm += "_x"
        names.add(nm)
        labels[new_idx] = nxt
        j = dict(p["joint"])
        j["origin"] = xyz[new_idx].mean(0).tolist()
        jk = dict(p["joint"])
        jk["origin"] = xyz[idx[lab == keep]].mean(0).tolist()
        out.append({**p, "joint": jk})
        out.append({**{k: v for k, v in p.items() if k not in ("label", "name", "joint")}, "label": nxt, "name": nm, "joint": j})
        rep.append({"part": p["name"], "split": True, "new": nm, "shares": cut["shares"], "gap_vox": cut["gap_vox"], "along": cut["along"]})
        nxt += 1
    return labels, out, rep
