"""split_chain skill, program side.

Why: after the two Opus turns ~57 % of the GT parts still missing are NOT in the base; they sit inside a found part that is
physically two links in series (79 of 147 and 270 of 462 missing parts in two development batches).  The dominant case is the caster: the flow makes
one part "caster_k" with the wheel's axle joint, the GT has  base -> swivel connector (continuous, vertical) -> wheel
(continuous, axle).

caster template (GT-free, from the part's own Gaussians):
  axle a      = 0.1.0 ("axle": "planner"): the part's current joint axis made horizontal (continuous, within 35 deg of horizontal)
                0.1.1 ("axle": "corner"): computed from the part (corner_axle), the planner's axis is not used
  wheel disc  = in the plane normal to a (u = horizontal, z = up): the wheel touches the floor, so its radius is
                R = min(half the u-extent of the part's lower 60 %, half the part height) and its centre is at z_floor + R
  wheel       = Gaussians within RADIUS_TOL * R of the axle line; swivel connector = the rest of the part
                hooded caster (nothing outside the disc): connector = the upper shell (above the axle, radius >= SHELL_R * R)
  joints      = wheel: continuous about a through the disc centre, parent = connector
                connector: continuous about +z through the xy centre of its top quarter (the stem), parent = the old parent
The wheel keeps the old name and label (it is what the old part was matched to), the connector is a new part.
0.1.2 (card exec "hood_mirror"): a wheel is mirror-symmetric about the horizontal plane through its axle (and its lower half
touches the floor, so it is wheel only).  Wheel Gaussians clearly above the axle whose mirror image has no wheel Gaussian near it
(the fork's hood / housing over the wheel, inside the disc radius) go to the connector.  The joints are those of 0.1.1 (computed
before the move).  Guards: at most hood_max_frac of the wheel moves, the wheel keeps >= min_wheel_frac of the part, else no move.

    apply(o_xyz, labels, parts, select) -> (labels, parts, report)        parts = articulation.json rows (label, name, parent, joint)
"""
from __future__ import annotations

import numpy as np

CFG = {"horiz_max_z": 0.57,      # |axis_z| below this = horizontal axle (35 deg)
       "low_frac": 0.6, "radius_tol": 1.08, "shell_r": 0.8,
       "min_conn": 12, "min_conn_frac": 0.06, "min_wheel_frac": 0.35,
       "hood_mirror": False, "hood_eps": 0.12, "hood_band": 0.1, "hood_max_frac": 0.6, "hood_min": 3, "hood_min_wheel": 80}


def hood_points(P, wheel, a, uc, zc, cfg=None):
    """Wheel Gaussians that break the wheel's mirror symmetry about the horizontal plane through its axle (GT-free).
    P: part points, wheel: bool mask over P, a: horizontal axle, (uc, zc): disc centre in (u, z).  -> bool mask over P (subset
    of wheel) of the points to give to the connector, and a short reason."""
    from scipy.spatial import cKDTree
    c = {**CFG, **(cfg or {})}
    out = np.zeros(len(P), bool)
    u_dir = np.array([-a[1], a[0], 0.0])
    W = np.flatnonzero(wheel)
    u, z, s = P[W] @ u_dir, P[W, 2], P[W] @ a
    rad = np.hypot(u - uc, z - zc)
    if len(W) < c["hood_min_wheel"]:       # a sparse wheel has no reliable mirror partners
        return out, "wheel too sparse"
    R = float(np.percentile(rad, 95))
    if R <= 0:
        return out, "flat wheel"
    h = z - zc
    lower = h < 0
    upper = np.flatnonzero(h > c["hood_band"] * R)
    if lower.sum() < 20 or len(upper) < c["hood_min"]:
        return out, "no upper / lower half"
    Q = np.stack([u, s, h], 1)
    refl = Q[upper] * np.array([1.0, 1.0, -1.0])
    d, _ = cKDTree(Q[lower]).query(refl)
    mv = upper[d > c["hood_eps"] * R]
    if len(mv) < c["hood_min"]:
        return out, "symmetric"
    if len(mv) > c["hood_max_frac"] * len(W):
        return out, f"too many asymmetric points ({len(mv)} of {len(W)})"
    if len(W) - len(mv) < c["min_wheel_frac"] * len(P):
        return out, "wheel would get too small"
    out[W[mv]] = True
    return out, "hood"


def corner_axle(P, cfg=None, step=3):
    """Horizontal axle direction of a caster from its own points (GT-free).  Seen along the axle, a wheel is a disc that touches
    the floor, so the lower corners of its bounding square are empty; seen across the axle it is a rectangle that fills them.
    For every horizontal direction: fit the floor-touching disc as in caster_cut and take the direction with the smallest share
    of lower-half points outside the disc.  Checked against GT wheel axles (evaluation only): within 15 deg on 45 of 47 and
    174 of 206 casters in two development batches, vs 23 and 137 for the planner's axis."""
    c = {**CFG, **(cfg or {})}
    z = P[:, 2]
    z0 = np.percentile(z, 1)
    H = np.percentile(z, 99) - z0
    low = z <= z0 + c["low_frac"] * H
    best = (2.0, np.array([1.0, 0.0, 0.0]))
    for th in np.deg2rad(np.arange(0, 180, step)):
        a = np.array([np.cos(th), np.sin(th), 0.0])
        u = P @ np.array([-a[1], a[0], 0.0])
        ul, uh = np.percentile(u[low], 2), np.percentile(u[low], 98)
        R = min(0.5 * (uh - ul), 0.5 * H)
        uc, zc = 0.5 * (ul + uh), z0 + R
        lo = z <= zc
        f = float((np.hypot(u[lo] - uc, z[lo] - zc) > 1.05 * R).mean()) if lo.sum() > 5 else 1.0
        if f < best[0]:
            best = (f, a)
    return best[1], best[0]


def caster_cut(P, joint, cfg=None):
    """P: (n, 3) points of the part.  -> dict(wheel=bool mask over P, wheel_joint, conn_joint) or (None, reason)."""
    c = {**CFG, **(cfg or {})}
    a = np.asarray(joint.get("axis", [0, 0, 1]), float)
    a = a / (np.linalg.norm(a) + 1e-12)
    if c.get("axle", "planner") == "corner":
        # 0.1.1: the axle from the part itself (the planner's "auto" axis is tilted or vertical on ~1/3 of the casters and its
        # review no longer straightens it once the row is declared a caster)
        a, _ = corner_axle(P, c)
    else:
        if joint.get("type") != "continuous":
            return None, "no horizontal continuous axle"
        if abs(a[2]) > c["horiz_max_z"]:
            # the planner's joint is not the axle (it wrote the swivel, or an oblique axis).  Optional fallback: a caster's axle
            # is tangential to the object's vertical centre line (it trails), i.e. normal to the radial direction of the part
            ctr = c.get("centre_xy") if c.get("axle_fallback", "tangential") == "tangential" else None
            if ctr is None:
                return None, "no horizontal continuous axle"
            r = P[:, :2].mean(0) - np.asarray(ctr, float)
            if np.linalg.norm(r) < 1e-6:
                return None, "no horizontal continuous axle"
            a = np.array([-r[1], r[0], 0.0])
        a[2] = 0.0
        a /= np.linalg.norm(a)
    u_dir = np.array([-a[1], a[0], 0.0])
    u, z, s = P @ u_dir, P[:, 2], P @ a
    z0, z1 = np.percentile(z, 1), np.percentile(z, 99)
    H = z1 - z0
    if H <= 0:
        return None, "flat part"
    low = z <= z0 + c["low_frac"] * H
    ul, uh = np.percentile(u[low], 2), np.percentile(u[low], 98)
    R = min(0.5 * (uh - ul), 0.5 * H)
    uc, zc = 0.5 * (ul + uh), z0 + R
    rad = np.hypot(u - uc, z - zc)
    wheel, rule = rad <= c["radius_tol"] * R, "radial"
    n = len(P)
    if n - int(wheel.sum()) < max(c["min_conn"], c["min_conn_frac"] * n):
        # hooded caster: the connector is a shell hugging the top of the wheel, so nothing lies outside the disc.
        # connector = the upper shell (above the axle, in the outer ring of the disc)
        wheel, rule = ~((z >= zc) & (rad >= c["shell_r"] * R)), "upper_shell"
    nw = int(wheel.sum())
    nc = n - nw
    if nc < max(c["min_conn"], c["min_conn_frac"] * n):
        return None, f"connector too small ({nc} of {n})"
    if nw < c["min_wheel_frac"] * n:
        return None, f"wheel too small ({nw} of {n})"
    C = P[~wheel]
    top = C[C[:, 2] >= np.percentile(C[:, 2], 75)]
    wheel_origin = uc * u_dir + float(np.median(s[wheel])) * a + np.array([0, 0, zc])
    n_hood = 0
    if c.get("hood_mirror"):           # 0.1.2: the hood over the wheel goes to the connector (joints above are unchanged)
        hood, _ = hood_points(P, wheel, a, uc, zc, c)
        n_hood = int(hood.sum())
        wheel = wheel & ~hood
    return {"wheel": wheel, "R": float(R), "rule": rule, "n_hood": n_hood,
            "wheel_joint": {"type": "continuous", "axis": a.tolist(), "origin": wheel_origin.tolist()},
            "conn_joint": {"type": "continuous", "axis": [0.0, 0.0, 1.0],
                           "origin": [float(top[:, 0].mean()), float(top[:, 1].mean()), float(C[:, 2].max())]}}, ""


def apply(xyz, labels, parts, select, cfg=None, suffix="_swivel"):
    """Split every part for which select(part, P) is true.  Returns new (labels, parts, report rows)."""
    labels = labels.copy()
    out, rep = [], []
    nxt = int(max([int(labels.max())] + [int(p["label"]) for p in parts])) + 1
    names = {p["name"] for p in parts}
    for p in parts:
        m = labels == p["label"]
        P = xyz[m]
        if len(P) < 20 or not select(p, P):
            out.append(p)
            continue
        cut, why = caster_cut(P, p["joint"], cfg)
        if cut is None:
            out.append(p)
            rep.append({"part": p["name"], "split": False, "why": why})
            continue
        idx = np.flatnonzero(m)
        cname = p["name"] + suffix
        while cname in names:
            cname += "_x"
        names.add(cname)
        labels[idx[~cut["wheel"]]] = nxt
        out.append({"label": nxt, "name": cname, "parent": p.get("parent") or "base", "joint": cut["conn_joint"]})
        out.append({**p, "parent": cname, "joint": cut["wheel_joint"]})
        rep.append({"part": p["name"], "split": True, "connector": cname, "n_wheel": int(cut["wheel"].sum()),
                    "n_connector": int((~cut["wheel"]).sum()), "R": cut["R"], "rule": cut["rule"], "n_hood": cut.get("n_hood", 0)})
        nxt += 1
    return labels, out, rep


def select_named(p, P):
    """Proxy for 'the planner declared this part a caster': the planner's own part name."""
    return "caster" in p["name"].lower()


def make_select_geom(xyz, floor_tol=0.03, max_h=0.15):
    """GT-free geometric rule: a small part with a horizontal continuous axle that touches the object's floor."""
    zlo, zhi = float(np.percentile(xyz[:, 2], 0.5)), float(np.percentile(xyz[:, 2], 99.5))
    Hobj = zhi - zlo

    def sel(p, P):
        j = p["joint"]
        if j.get("type") != "continuous":
            return False
        a = np.asarray(j["axis"], float)
        if abs(a[2]) / (np.linalg.norm(a) + 1e-12) > CFG["horiz_max_z"]:
            return False
        return (np.percentile(P[:, 2], 1) - zlo) < floor_tol * Hobj and np.ptp(P[:, 2]) < max_h * Hobj
    return sel
