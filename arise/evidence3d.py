"""Fast 3D evidence for every movable part, from Gaussian centres only.  One shared voxel table per object; a few vectorised look-ups per part.

    ev = evidence(xyz, vis, labels, parts, diag)        -> {part name: {...}}   (parts = articulation rows: label, name, joint)

contact        Gaussians of the part that have Gaussians of anything else in a neighbouring voxel (voxel = 1.2 % of the diagonal):
               share of the part, shape of the contact set (line / face / compact / spread), which side of the part it is on, and,
               for a revolute joint, how far the hinge line runs from the contact (in part sizes) and its angle to a line contact.
separability   free: the world directions in which the part can be shifted by 3 voxels without entering occupied space
               (0 free = enclosed in the body, 6 free = touches nothing); pieces: connected components of the part itself that
               hold >= 8 % of it (2+ = the part is several separate pieces).
motion         collisions of the part moved by its written joint: share of the part that enters occupied space at 3 amplitudes in
               the written (+) sense and in the opposite (-) sense; continuous joints: self-symmetry residual (how far the part
               moves off itself when spun 30 / 90 deg about its axis, in voxels; a real wheel / knob stays near 0).
Nothing here changes a part or a joint; the numbers go into the receipt.
"""
from __future__ import annotations

import numpy as np

try:
    import piece_split as PS
except ImportError:                                          # imported as a package module
    from . import piece_split as PS

CFG = {"vox": 0.012, "shift_vox": 3, "free_max": 0.05, "piece_min": 0.08, "max_pts": 4000, "sym_pts": 600}
DIRS = {"+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0), "-y": (0, -1, 0), "+z": (0, 0, 1), "-z": (0, 0, -1)}
_OFF = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], np.int64)
_OFF2 = np.array([(i, j, k) for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3)], np.int64)


class Vox:
    """Voxel table of all visible Gaussians: sorted keys + the label of each voxel (-1 when several labels share it)."""

    def __init__(self, X, L, size):
        self.size, self.lo = float(size), X.min(0) - 4 * size
        ijk = self.ijk(X)
        self.dims = ijk.max(0) + 6
        key = self.key(ijk)
        order = np.argsort(key, kind="stable")
        ks, ls = key[order], L[order]
        self.keys, start = np.unique(ks, return_index=True)
        mn = np.minimum.reduceat(ls, start)
        mx = np.maximum.reduceat(ls, start)
        self.lab = np.where(mn == mx, mn, -1)

    def ijk(self, P):
        return np.floor((P - self.lo) / self.size).astype(np.int64) + 2

    def key(self, ijk):
        d = self.dims
        return (ijk[:, 0] * d[1] + ijk[:, 1]) * d[2] + ijk[:, 2]

    def other(self, ijk, label):
        """Per point: is the voxel occupied by something that is not `label` (or shared with something else)."""
        inside = np.all((ijk >= 0) & (ijk < self.dims), 1)
        k = self.key(np.where(inside[:, None], ijk, 0))
        i = np.searchsorted(self.keys, k)
        i = np.minimum(i, len(self.keys) - 1)
        return inside & (self.keys[i] == k) & (self.lab[i] != label)


def _rot(P, axis, origin, ang):
    a = np.asarray(axis, float)
    a = a / (np.linalg.norm(a) + 1e-12)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
    return (P - origin) @ R.T + origin


def _axis_name(v, tol_deg=20):
    v = np.asarray(v, float)
    v = v / (np.linalg.norm(v) + 1e-12)
    i = int(np.argmax(np.abs(v)))
    return "xyz"[i] if abs(v[i]) > np.cos(np.deg2rad(tol_deg)) else "oblique"


def _pieces(ijk, min_share):
    """Connected components (26-neighbourhood) of the part's voxels; point shares of the components >= min_share."""
    from scipy import ndimage
    q = ijk - ijk.min(0)
    dims = q.max(0) + 1
    if int(np.prod(dims)) > 4_000_000:
        return None
    g = np.zeros(dims, bool)
    g[q[:, 0], q[:, 1], q[:, 2]] = True
    lab, n = ndimage.label(g, structure=np.ones((3, 3, 3), bool))
    if n <= 1:
        return [1.0]
    c = np.bincount(lab[q[:, 0], q[:, 1], q[:, 2]], minlength=n + 1)[1:] / len(q)
    return sorted([round(float(x), 2) for x in c if x >= min_share], reverse=True) or [round(float(c.max()), 2)]


def _clean_joint(j):
    """A joint whose axis is zero / not finite, or whose origin is not finite, has no motion to
    test.  It is returned without axis and type and marked invalid, so the readings say so instead of rotating NaN points."""
    j = j or {}
    a = j.get("axis")
    bad = False
    if a is not None:
        a = np.asarray(a, float)
        bad = a.shape != (3,) or not np.isfinite(a).all() or np.linalg.norm(a) < 1e-9
    o = j.get("origin")
    if o is not None and not bad:
        o = np.asarray(o, float)
        bad = o.shape != (3,) or not np.isfinite(o).all()
    return ({**j, "axis": None, "origin": None, "type": None, "_invalid": True}, True) if bad else (j, False)


def evidence(xyz, vis, labels, parts, diag, cfg=None, rgb=None, tree=None):
    """rgb (per Gaussian) adds the seam readings (gap / colour change across the part boundary); tree = cKDTree of xyz[vis]."""
    c = {**CFG, **(cfg or {})}
    X, L = np.asarray(xyz, float)[vis], np.asarray(labels)[vis].astype(np.int64)
    V = Vox(X, L, c["vox"] * diag)
    rng = np.random.default_rng(0)
    out = {}
    for p in parts:
        lb = int(p["label"])
        P = X[L == lb]
        n = len(P)
        if n < 5:
            out[p["name"]] = {"n": n}
            continue
        if n > c["max_pts"]:
            P = P[rng.choice(n, c["max_pts"], replace=False)]
        ijk = V.ijk(P)
        cen = P.mean(0)
        ext = np.maximum(np.ptp(P, 0), 1e-9)
        size = float(ext.max())
        # ---------------------------------------------------------------- contact
        touch = np.zeros(len(P), bool)
        for o in _OFF:
            touch |= V.other(ijk + o, lb)
        C = P[touch]
        ev = {"contact": {"share": round(float(touch.mean()), 2)}}
        if len(C) < 8:                                       # hardly any contact: look two voxels wide for the support (stem)
            wide = np.zeros(len(P), bool)
            for o2 in _OFF2:
                wide |= V.other(ijk + o2, lb)
            if 3 <= wide.sum():
                C = P[wide]
                ev["contact"]["wide"] = True
        j, bad_axis = _clean_joint(p.get("joint"))
        if bad_axis:
            ev["axis_invalid"] = True
        if len(C) >= 8 or (ev["contact"].get("wide") and len(C) >= 3):
            cc = C.mean(0)
            ev["contact"]["cc"] = [round(float(v), 4) for v in cc]
            if j.get("axis") is not None:                    # where along the joint axis the contact sits: -1 / +1 = at an end of the part
                a_ = np.asarray(j["axis"], float)
                a_ = a_ / (np.linalg.norm(a_) + 1e-12)
                ev["contact"]["axis_end"] = round(float(((cc - cen) @ a_) / max(0.5 * np.ptp(P @ a_), 1e-9)), 2)
            w, U = np.linalg.eigh(np.cov((C - cc).T))
            w = np.maximum(w[::-1], 1e-12)
            U = U[:, ::-1]
            rc, rp = float(np.sqrt(w.sum())), float(np.sqrt(((P - cen) ** 2).sum(1).mean()))
            shape = "compact" if rc < 0.3 * rp else "line" if w[1] / w[0] < 0.08 else "face" if w[2] / w[1] < 0.08 else "spread"
            rel = (cc - cen) / (0.5 * ext)
            k = int(np.argmax(np.abs(rel)))
            ev["contact"].update(shape=shape + (" along " + _axis_name(U[:, 0]) if shape == "line" else ""),
                                 side=("+" if rel[k] > 0 else "-") + "xyz"[k] if abs(rel[k]) > 0.5 else "middle")
            if j.get("type") == "revolute":
                a = np.asarray(j["axis"], float)
                a /= np.linalg.norm(a) + 1e-12
                d = (cc - np.asarray(j["origin"], float))
                ev["contact"]["hinge_off"] = round(float(np.linalg.norm(d - (d @ a) * a) / size), 2)
                if shape == "line":
                    ev["contact"]["hinge_vs_line_deg"] = int(round(np.degrees(np.arccos(min(1.0, abs(float(a @ U[:, 0])))))))
        # ---------------------------------------------------------------- separability
        at_rest = V.other(ijk, lb)
        free = [nm for nm, d in DIRS.items()
                if float((V.other(ijk + c["shift_vox"] * np.array(d), lb) & ~at_rest).mean()) <= c["free_max"]]
        ev["separability"] = {"free": free, "pieces": _pieces(ijk, c["piece_min"])}
        if j.get("kind") == "press" and n <= PS.CFG["max_share"] * len(X):     # 0.4.0: a press part that is two buttons side by side
            tw = PS.twin_pieces(P, j, V.size)
            if tw is not None:
                ev["separability"]["twin"] = {k: tw[k] for k in ("shares", "gap_vox", "along")}
        # ---------------------------------------------------------------- motion
        t = j.get("type")
        if t in ("revolute", "prismatic"):
            lim = float((j.get("limits_predicted") or [0, 1.57 if t == "revolute" else 0.3 * size])[1])
            a, org = np.asarray(j["axis"], float), np.asarray(j.get("origin", cen), float)
            steps = [min(lim, x) for x in (0.26, 0.79, 1.57)] if t == "revolute" else [0.25 * lim, 0.5 * lim, lim]
            mv = (lambda s: _rot(P, a, org, s)) if t == "revolute" else (lambda s: P + s * a / (np.linalg.norm(a) + 1e-12))
            hit = lambda s: round(float((V.other(V.ijk(mv(s)), lb) & ~at_rest).mean()), 2)
            ev["motion"] = {"plus": [hit(s) for s in steps], "minus": [hit(-s) for s in steps[:2]]}
        elif t == "continuous":
            from scipy.spatial import cKDTree
            a, org = np.asarray(j["axis"], float), np.asarray(j.get("origin", cen), float)
            Q = P if len(P) <= c["sym_pts"] else P[rng.choice(len(P), c["sym_pts"], replace=False)]
            T = cKDTree(P)
            ev["motion"] = {"spin_off_vox": [round(float(np.median(T.query(_rot(Q, a, org, np.deg2rad(g)))[0]) / V.size), 2) for g in (30, 90)]}
        # ---------------------------------------------------------------- breakage: does the part stay connected while it moves
        if t in ("revolute", "continuous") and touch.any():
            a, org = np.asarray(j["axis"], float), np.asarray(j.get("origin", cen), float)
            dc = np.linalg.norm(_rot(P[touch], a, org, 0.26) - P[touch], axis=1) / V.size
            dp = np.linalg.norm(_rot(P, a, org, 0.26) - P, axis=1) / V.size
            ev["breakage"] = {"anchor_min_vox": round(float(np.percentile(dc, 5)), 2), "anchor_hold": round(float((dc < 1.0).mean()), 2),
                              "part_move_vox": round(float(np.median(dp)), 2)}
        elif t == "prismatic" and touch.any():
            a = np.asarray(j["axis"], float)
            a = a / (np.linalg.norm(a) + 1e-12)
            lim = float((j.get("limits_predicted") or [0, 0.3 * size])[1])
            mi = V.ijk(P[touch] + 0.25 * lim * a)
            kept = np.zeros(len(mi), bool)
            for o in _OFF:
                kept |= V.other(mi + o, lb)
            ev["breakage"] = {"contact_kept": round(float(kept.mean()), 2), "slide_vox": round(float(0.25 * lim / V.size), 2)}
        ev["n"] = n
        out[p["name"]] = ev
    if rgb is not None and out:
        sm = seam(X, L, np.asarray(rgb, float)[vis], parts, tree, vox=V.size)
        for k, v in sm.items():
            if k in out and "contact" in out[k]:
                out[k]["seam"] = v
    return out


# ------------------------------------------------------------------------------------------------ seam evidence
def seam(X, L, RGB, parts, tree=None, k=12, vox=None):
    """Is the boundary of a part a real seam?  For the part's boundary Gaussians (those whose k nearest neighbours include another
    label): gap = distance to the nearest Gaussian of another label / distance to the nearest Gaussian of the own label (a seam
    leaves a gap, a cut through a continuous surface does not); colour = RGB distance between the boundary Gaussians and their
    nearest other-label neighbours; cut = share of boundary Gaussians with gap < 1.5 and colour < 0.08 (continuous surface on both
    sides: the part was probably cut out of something it belongs to).  -> {name: {boundary, gap, colour, cut}}"""
    from scipy.spatial import cKDTree
    tree = tree or cKDTree(X)
    out = {}
    for p in parts:
        idx = np.flatnonzero(L == int(p["label"]))
        if len(idx) < 5:
            out[p["name"]] = {}
            continue
        if len(idx) > 3000:
            idx = np.random.default_rng(0).choice(idx, 3000, replace=False)
        d, nb = tree.query(X[idx], k=k + 1)
        other = L[nb[:, 1:]] != int(p["label"])
        has = other.any(1)
        if has.sum() < 5:
            out[p["name"]] = {"boundary": round(float(has.mean()), 2)}
            continue
        dd, nn, oo = d[has][:, 1:], nb[has][:, 1:], other[has]
        first_o = oo.argmax(1)
        d_out = dd[np.arange(len(dd)), first_o]
        same = ~oo
        d_in = np.where(same.any(1), dd[np.arange(len(dd)), same.argmax(1)], dd[:, 0])
        gap = d_out / np.maximum(d_in, 1e-9)
        col = np.linalg.norm(RGB[idx[has]] - RGB[nn[np.arange(len(nn)), first_o]], axis=1)
        r = {"boundary": round(float(has.mean()), 2), "gap": round(float(np.median(gap)), 2), "colour": round(float(np.median(col)), 3),
             "cut": round(float(((gap < 1.5) & (col < 0.08)).mean()), 2)}
        # what the part mostly touches (label of the nearest other-label neighbour of its boundary Gaussians): parent check
        lo_ = L[nn[np.arange(len(nn)), first_o]]
        u, cnt = np.unique(lo_, return_counts=True)
        r["touches"] = {"label": int(u[cnt.argmax()]), "share": round(float(cnt.max() / cnt.sum()), 2)}
        # tear: boundary Gaussians with no seam (same surface continues) that the joint's motion pulls away by more than 2 voxels
        j = _clean_joint(p.get("joint"))[0]
        if vox and j.get("axis") is not None and j.get("type") in ("revolute", "continuous", "prismatic"):
            B = X[idx[has]]
            a = np.asarray(j["axis"], float)
            if j["type"] == "prismatic":
                lim = float((j.get("limits_predicted") or [0, 0.1])[1])
                disp = np.full(len(B), 0.25 * lim / vox)
            else:
                disp = np.linalg.norm(_rot(B, a, np.asarray(j.get("origin", B.mean(0)), float), 0.26) - B, axis=1) / vox
            r["tear"] = round(float(((gap < 1.5) & (col < 0.08) & (disp > 2.0)).mean()), 2)
        out[p["name"]] = r
    return out


# ------------------------------------------------------------------------------------------------ judgements for the receipt
JUDGE = {"attached_min": 0.01, "hinge_on_max": 0.35, "blocked_min": 0.30, "spin_in_place_max": 1.0}


def judge(ev, joint, cfg=None):
    """Readings of one part -> the three judgements a skill reports in its receipt (contact / separability / motion)."""
    t = {**JUDGE, **(cfg or {})}
    if "contact" not in ev:
        return {"contact": "too few Gaussians", "separability": "n/a", "motion": "n/a", "flags": ["tiny"]}
    c, s, m = ev["contact"], ev["separability"], ev.get("motion") or {}
    flags = ["axis_invalid"] if ev.get("axis_invalid") else []
    if c["share"] < t["attached_min"]:
        contact = f"detached (touches nothing: {c['share']:.2f})"
        flags.append("detached")
    else:
        contact = f"attached {c['share']:.2f}" + (f", {c['shape']}" if c.get("shape") else "") + (f" at {c['side']}" if c.get("side") else "")
        if "hinge_off" in c:
            on = c["hinge_off"] <= t["hinge_on_max"]
            contact += f"; hinge {'on' if on else 'OFF'} the contact ({c['hinge_off']:.2f} part sizes)"
            if not on:
                flags.append("hinge_off_contact")
    free, pieces = s["free"], s["pieces"] or [1.0]
    sep = ("enclosed (no free direction)" if not free else "free " + " ".join(free)) + (f"; {len(pieces)} separate pieces {pieces}" if len(pieces) > 1 else "; one piece")
    if not free:
        flags.append("enclosed")
    if len(pieces) > 1:
        flags.append("several_pieces")
    if "plus" in m:
        bp, bm = m["plus"][1] > t["blocked_min"], m["minus"][1] > t["blocked_min"]
        motion = ("blocked both ways" if bp and bm else "blocked in the written direction, clear the other way" if bp else "clear") + f" (+{m['plus']} -{m['minus']})"
        if bp:
            flags.append("motion_blocked")
    elif "spin_off_vox" in m:
        ok = m["spin_off_vox"][1] <= t["spin_in_place_max"]
        motion = ("spins in place" if ok else "sweeps: not symmetric about its axis") + f" ({m['spin_off_vox']} voxels off at 30 / 90 deg)"
        if not ok:
            flags.append("spin_sweeps")
    else:
        motion = "invalid axis (zero or not finite): no motion test" if ev.get("axis_invalid") else "n/a"
    b = ev.get("breakage") or {}
    if "anchor_min_vox" in b:
        motion += f"; anchor: the nearest contact point moves {b['anchor_min_vox']} voxels when the part turns 15 deg ({b['anchor_hold']:.2f} of the contact stays put)"
    elif "contact_kept" in b:
        motion += f"; {b['contact_kept']:.2f} of the contact is kept after a quarter slide"
    return {"contact": contact, "separability": sep, "motion": motion, "flags": flags}


# ------------------------------------------------------------------------------------------------ verdicts
# FAIL rules (fixed thresholds, the same for every object):
#   joint FAIL "stem_spin": continuous joint, contact share < 0.05, 90-deg spin residual > 0.825 voxels (a part carried by a thin
#       column, e.g. a swivel seat); fix = stem_joint.
#   part FAIL "twin_press": a press part (n <= 3 % of the object) made of two connected pieces of nearly equal size (each >= 35 %,
#       ratio >= 0.6) that lie side by side ACROSS the press axis (|offset . axis| <= 0.35 |offset|), >= 1.4 voxels apart and of
#       similar footprint (two buttons in one part); fix = split_pieces (piece_split.py).
#   part FAIL "tiny": fewer than part_min_pts Gaussians; no fixing skill.
#   motion FAIL "blocked": the written direction runs into the body (not for press parts); no fixing skill.
#   motion FAIL "hinge_breaks": revolute joint, when the part turns 15 deg no Gaussian of its contact stays within one voxel
#       (anchor_min_vox > 1); no fixing skill.
# A FAIL without a fixing skill stays in the receipt.  Every other reading stays a measurement ("no objection").
VERDICT = {"part_min_pts": 10, "anchor_break_min": 1.0, "stem_contact_max": 0.05, "stem_spin_min": 0.825, "stem_end_min": 0.5, "blocked_min": 0.30, "lift_frac": 0.04}


def verdicts(ev, joint, cfg=None):
    """-> {"part", "joint", "motion": "no objection" | "pass ..." | "FAIL ...", "fails": [{"layer", "rule", "fix"}]}."""
    t = {**VERDICT, **(cfg or {})}
    out = {"part": "no objection", "joint": "no objection", "motion": "no objection", "fails": []}
    if "contact" not in ev:
        return out
    m, c = ev.get("motion") or {}, ev["contact"]
    if ev.get("n", 99) < t["part_min_pts"]:
        out["part"] = f"FAIL: only {ev.get('n')} Gaussians"
        out["fails"].append({"layer": "part", "rule": "tiny", "fix": None})
    tw = (ev.get("separability") or {}).get("twin")
    if tw and t.get("twin_press", True):
        out["part"] = (f"FAIL: two separate pieces of nearly equal size ({tw['shares']}) side by side across the press direction, "
                       f"{tw['gap_vox']} voxels apart: two buttons in one part")
        out["fails"].append({"layer": "part", "rule": "twin_press", "fix": "split_pieces"})
    if joint.get("type") == "continuous" and not joint.get("dofs") and c["share"] < t["stem_contact_max"] \
            and (m.get("spin_off_vox") or [0, 0])[1] > t["stem_spin_min"]:
        out["joint"] = "FAIL: carried by a thin stem and not symmetric about its spin axis: one spin joint does not describe it"
        out["fails"].append({"layer": "joint", "rule": "stem_spin", "fix": "stem_joint"})
    if "plus" in m and joint.get("kind") != "press":         # a button is pressed INTO the body by design
        if m["plus"][1] > t["blocked_min"]:
            out["motion"] = "FAIL: the written direction runs into the body"
            out["fails"].append({"layer": "motion", "rule": "blocked", "fix": None})
        else:
            out["motion"] = "pass: the written direction is clear"
    b = ev.get("breakage") or {}
    if joint.get("type") == "revolute" and b.get("anchor_min_vox", 0) > t["anchor_break_min"]:
        txt = "FAIL: it breaks off when it turns: no point of its contact with the body stays in place (the hinge is not on the contact)"
        out["motion"] = txt if not out["motion"].startswith("FAIL") else out["motion"] + "; " + txt[6:]
        out["fails"].append({"layer": "motion", "rule": "hinge_breaks", "fix": None})
    elif out["motion"].startswith("pass") and "anchor_min_vox" in b:
        out["motion"] += " and the part stays attached while it turns"
    return out


def cylindrical(joint, ev, diag, cfg=None):
    """stem_joint skill: a part carried by a column gets a cylindrical joint = spin about the column + slide along it toward the
    support (telescoping), both through the centre of the contact.  -> (joint dict, "") or (None, reason)."""
    t = {**VERDICT, **(cfg or {})}
    c = ev.get("contact") or {}
    if "cc" not in c or "axis_end" not in c:
        return None, "no contact with a support"
    if abs(c["axis_end"]) < t["stem_end_min"]:
        return None, f"the contact is not at an end of the part along its axis ({c['axis_end']})"
    a = np.asarray(joint["axis"], float)
    a = a / (np.linalg.norm(a) + 1e-12)
    d = a * (1.0 if c["axis_end"] > 0 else -1.0)
    org = [float(v) for v in c["cc"]]
    return {**{k: v for k, v in joint.items() if k != "dofs"}, "origin": org, "kind": "cylindrical",
            "dofs": [{"kind": "rot", "axis": a.tolist(), "origin": org, "range": None},
                     {"kind": "trans", "axis": d.tolist(), "origin": org, "range": [0.0, float(t["lift_frac"] * diag)]}]}, ""
