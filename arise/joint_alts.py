"""Joint alternatives of a final part: the candidate set the Curator chooses from.

Wrong joints are mostly choices between a few geometric readings of the SAME part (axis, sense, pivot, type); the joint skills
offer those readings as cards and the Curator picks one or keeps the current joint.

    alts = variants(p, P, rest, o)      -> {variant: joint dict}    (P = visible points of the part, rest = the other visible points)
    table = describe(st)                -> {part: {"current": {...}, variant: {"joint", "desc", "contact", "motion"}}}
    features(table, rows, front)        -> {part: {choice: numeric 3D evidence}}  (the numbers the Curator reads)

Variants (each only when it differs from the current joint):
  hinge (revolute)   flip (other sense) | opp_edge (hinge on the opposite edge) | swap_p / swap_n (hinge along the other in-plane
                     direction, on either side) | contact (hinge = the line of the part's contact with the rest) |
                     as_spin (same axis, continuous) | as_slide (slides out along its thin direction)
  slide (prismatic)  flip | axis_1 / axis_2 (the two other object axes, pointing outward) | snap (nearest object axis) |
                     contact (a hinge on its contact line) | as_spin (spins about its slide axis)
  spin (continuous)  snap (nearest object axis) | axis_1 / axis_2 (the two other object axes) | thin / long (thinnest / longest
                     direction of the part) | as_hinge (same axis, limited) | as_slide (slides along its axis)
A new hinge / slide gets the same collision sense check as an executed plan row (wu_lib.sense_check).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import evidence3d as E3
import wu_lib as W

ORDER = ("flip", "opp_edge", "swap_p", "swap_n", "contact", "snap", "axis_1", "axis_2", "thin", "long", "as_spin", "as_hinge", "as_slide")
TEXT = {"flip": "the same joint moving in the opposite sense",
        "opp_edge": "the hinge moved to the opposite edge of the part",
        "swap_p": "a hinge along the other in-plane direction of the part, on its + side",
        "swap_n": "a hinge along the other in-plane direction of the part, on its - side",
        "contact": "a hinge on the line where the part touches the rest of the object",
        "snap": "the same joint with its axis set to the nearest object axis",
        "axis_1": "the same joint type about / along another object axis (first)",
        "axis_2": "the same joint type about / along another object axis (second)",
        "thin": "a spin about the thinnest direction of the part",
        "long": "a spin about the longest direction of the part",
        "as_spin": "a free spin about the same axis instead",
        "as_hinge": "a limited hinge about the same axis instead",
        "as_slide": "a slide instead"}
# use: the variants offered as joint-skill cards (opp_edge, swap_p, swap_n and contact are computed but not offered).
CFG = {"same_deg": 5.0, "contact_vox": 1.5, "contact_min": 8, "line_ratio": 0.15, "max_pts": 4000, "min_pts": 15,
       "use": ("flip", "snap", "axis_1", "axis_2", "thin", "long", "as_spin", "as_hinge", "as_slide"),
       # rays: free space ahead of the part along its + / - motion.  The GS shell is hollow, so the swept-volume
       # collision of evidence3d hardly differs between the two senses (median 0.01 both ways); a ray into the body crosses the
       # cavity and hits the far wall, a ray out of it leaves the object.  0 = off (features keep the old length).
       "rays": 0, "ray_pts": 300, "ray_max": 0.5, "ray_start": 2,
       # flip guard (session 3): a slide (not a press) is not offered the flip when the flipped sense clearly drives the part into
       # the body: rays from the part along the flipped direction hit the rest for >= flip_guard_hit of the points and for
       # >= flip_guard_diff more of them than along the current sense.  Calibrated on e1dev (scratch/rayflip.py, 697 slides): no
       # credited non-press slide meets the three conditions; the 3 wrong drawer flips the Curator executed had a difference of
       # +0.50..+0.83 with the current sense free (hit 0.13-0.25).
       # Press joints (buttons, keys) move into the body by design and are never guarded.  0 = off.
       # the current sense must also be clearly free (rays along it hit the rest for <= flip_guard_free of the points): a sliding
       # door hits the body both ways (credited one: 0.95 / 0.54) and keeps its flip card.
       "flip_guard_diff": 0.3, "flip_guard_hit": 0.6, "flip_guard_free": 0.3}


def flip_blocked(j, P, rest, diag, cfg=None):
    """None when the flip may be offered; else the ray readings [hit+, dist+, hit-, dist-, d_hit, d_dist] of the FLIPPED slide that
    show it moves into the body.  Only for slides that are not presses; weak evidence (few points, no hits) keeps the flip."""
    c = {**CFG, **(cfg or {})}
    if not c["flip_guard_diff"] or j.get("type") != "prismatic" or j.get("kind") == "press" or len(P) < 20 or len(rest) < 20:
        return None
    try:
        V = E3.Vox(np.asarray(rest, float), np.zeros(len(rest), np.int64), E3.CFG["vox"] * diag)
        r = rays(V, np.asarray(P, float), 1, dict(j, axis=(-_unit(j["axis"])).tolist()), diag, c)
    except Exception:  # noqa: BLE001   a failed reading keeps the old behaviour
        return None
    if r is None or r[0] < c["flip_guard_hit"] or r[4] < c["flip_guard_diff"] or r[2] > c["flip_guard_free"]:
        return None
    return r


def rays(V, P, label, j, diag, cfg=None):
    """[hit+, dist+, hit-, dist-, hit+ - hit-, dist+ - dist-]: share of part points whose straight ray along the motion direction
    (slide: the axis; hinge: the tangent of the turn at that point) meets another part within ray_max * diag, and the median first-hit
    distance in diag units (ray_max when free).  None for spins / unknown types."""
    c = {**CFG, **(cfg or {})}
    t = j.get("type")
    if t not in ("revolute", "prismatic") or len(P) < 5:
        return None
    rng = np.random.default_rng(0)
    if len(P) > c["ray_pts"]:
        P = P[rng.choice(len(P), c["ray_pts"], replace=False)]
    a = _unit(j["axis"])
    if t == "prismatic":
        D = np.repeat(a[None], len(P), 0)
    else:
        D = np.cross(a, P - np.asarray(j.get("origin", P.mean(0)), float))
        nrm = np.linalg.norm(D, axis=1)
        keep = nrm > 1e-6 * diag
        if keep.sum() < 5:
            return None
        P, D = P[keep], D[keep] / nrm[keep, None]
    n_steps = int(c["ray_max"] * diag / V.size)
    out = []
    for sgn in (1.0, -1.0):
        first = np.full(len(P), np.inf)
        for s in range(c["ray_start"], n_steps + 1):
            todo = ~np.isfinite(first)
            if not todo.any():
                break
            q = P[todo] + sgn * s * V.size * D[todo]
            h = V.other(V.ijk(q), label)
            idx = np.flatnonzero(todo)[h]
            first[idx] = s * V.size / diag
        hit = np.isfinite(first)
        out += [float(hit.mean()), float(np.median(np.where(hit, first, c["ray_max"])))]
    return [round(x, 3) for x in out + [out[0] - out[2], out[1] - out[3]]]


def _unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


def _ang(a, b, signed=False):
    d = float(np.clip(_unit(a) @ _unit(b), -1, 1))
    return float(np.degrees(np.arccos(d if signed else abs(d))))


def _snap(a):
    k = int(np.argmax(np.abs(a)))
    e = np.zeros(3)
    e[k] = 1.0 if a[k] >= 0 else -1.0
    return e


def _others(a):
    k = int(np.argmax(np.abs(a)))
    return [np.eye(3)[i] for i in range(3) if i != k]


def _outward(d, c, centre):
    return d if d @ (c - centre) >= 0 else -d


def variants(p, P, rest, o, cfg=None):
    c_ = {**CFG, **(cfg or {})}
    j = p["joint"]
    t = j.get("type")
    if t not in ("revolute", "prismatic", "continuous") or len(P) < c_["min_pts"] or j.get("dofs"):
        return {}                                       # fixed parts and two-freedom joints (stem_joint) have no alternatives here
    if len(P) > c_["max_pts"]:
        P = P[np.random.default_rng(0).choice(len(P), c_["max_pts"], replace=False)]
    a = _unit(j["axis"])
    c = P.mean(0)
    centre = 0.5 * (o.lo + o.hi)
    org = np.asarray(j.get("origin", c), float)
    lim = (j.get("limits_predicted") or [0.0, 1.57 if t != "prismatic" else 0.0])[1]
    w, V = np.linalg.eigh(np.cov((P - c).T))            # V[:, 0] thinnest, V[:, 2] longest
    out, occ = {}, [None]
    use = set(c_["use"])

    def sensed(jt, fixed=False):
        if occ[0] is None:
            occ[0] = W.Occupancy(rest, 0.012 * o.diag)
        try:
            W.sense_check(jt, P, occ[0], o, fixed_sign=fixed, rest=rest)
        except Exception:  # noqa: BLE001   a failed check keeps the written sense
            pass
        return jt

    def tpl(q):
        return W.joint_from_template(q, P, rest, o)

    def contact_hinge():
        if len(rest) < c_["contact_min"]:
            return None
        from scipy.spatial import cKDTree
        d = cKDTree(rest).query(P)[0]
        C = P[d <= c_["contact_vox"] * 0.012 * o.diag]
        if len(C) < c_["contact_min"]:
            return None
        cc = C.mean(0)
        wc, Vc = np.linalg.eigh(np.cov((C - cc).T))
        if wc[2] <= 0 or wc[1] / wc[2] > c_["line_ratio"]:
            return None                                 # the contact is not a line
        d0 = Vc[:, 2]
        return sensed({"type": "revolute", "axis": d0.tolist(), "origin": cc.tolist(), "limits_predicted": [0.0, float(lim if t == "revolute" else 1.57)]})

    if t == "revolute":
        out["flip"] = dict(j, axis=(-a).tolist())
        d = org - c
        out["opp_edge"] = dict(j, origin=(org - 2 * (d - (d @ a) * a)).tolist())
        n = V[:, 0] - (V[:, 0] @ a) * a                 # the part's thin direction, made perpendicular to the hinge
        if np.linalg.norm(n) > 0.3 and use & {"swap_p", "swap_n"}:
            e = _unit(np.cross(_unit(n), a))            # the other in-plane direction
            for nm, sgn in (("swap_p", 1.0), ("swap_n", -1.0)):
                try:
                    out[nm] = sensed(tpl({"template": "edge_hinge", "axis": e.tolist(), "edge": (sgn * a).tolist(), "limit": lim}))
                except Exception:  # noqa: BLE001
                    pass
        ch = contact_hinge() if "contact" in use else None
        if ch is not None and (_ang(ch["axis"], a) > c_["same_deg"] or np.linalg.norm(np.cross(np.asarray(ch["origin"]) - org, a)) > 0.1 * np.ptp(P, 0).max()):
            out["contact"] = ch
        out["as_spin"] = {"type": "continuous", "axis": a.tolist(), "origin": org.tolist()}
        try:
            out["as_slide"] = sensed(tpl({"template": "slide", "direction": _outward(_unit(V[:, 0]), c, centre).tolist()}))
        except Exception:  # noqa: BLE001
            pass
    elif t == "prismatic":
        if flip_blocked(j, P, rest, o.diag, c_) is None:
            out["flip"] = dict(j, axis=(-a).tolist())
        s = _snap(a)
        if _ang(s, a, signed=True) > c_["same_deg"]:
            out["snap"] = dict(j, axis=s.tolist())
        for nm, d in zip(("axis_1", "axis_2"), _others(a)):
            try:
                out[nm] = sensed(tpl({"template": "slide", "direction": _outward(d, c, centre).tolist()}))
            except Exception:  # noqa: BLE001
                pass
        ch = contact_hinge() if "contact" in use else None
        if ch is not None:
            out["contact"] = ch
        out["as_spin"] = {"type": "continuous", "axis": a.tolist(), "origin": c.tolist()}
    else:                                               # continuous
        s = _snap(a)
        if _ang(s, a) > c_["same_deg"]:
            out["snap"] = dict(j, axis=s.tolist())
        for nm, d in zip(("axis_1", "axis_2"), _others(a)):
            out[nm] = dict(j, axis=d.tolist())
        for nm, d in (("thin", V[:, 0]), ("long", V[:, 2])):
            if all(_ang(d, x) > c_["same_deg"] for x in [a, s] + _others(a)):
                out[nm] = dict(j, axis=_unit(d).tolist(), origin=c.tolist())
        out["as_hinge"] = {"type": "revolute", "axis": a.tolist(), "origin": org.tolist(), "limits_predicted": [0.0, 1.57]}
        try:
            out["as_slide"] = sensed(tpl({"template": "slide", "direction": _outward(s, c, centre).tolist()}))
        except Exception:  # noqa: BLE001
            pass
    return {k: json.loads(json.dumps(out[k])) for k in ORDER if k in out and k in use}


def geometry(P, o, n_obj):
    """Shape facts of a part that do not depend on its joint: size share, flatness / elongation, its thin and long directions."""
    c = P.mean(0)
    w, V = np.linalg.eigh(np.cov((P - c).T))
    sd = np.sqrt(np.maximum(w, 1e-18))
    rel = (c - o.lo) / np.maximum(o.hi - o.lo, 1e-9)
    return {"centre": c.tolist(), "outward": _unit(c - 0.5 * (o.lo + o.hi)).tolist(),
            "share": round(float(len(P) / max(n_obj, 1)), 4), "thin_over_long": round(float(sd[0] / sd[2]), 2), "mid_over_long": round(float(sd[1] / sd[2]), 2),
            "thin_dir": V[:, 0].tolist(), "long_dir": V[:, 2].tolist(), "centre_rel": np.round(rel, 2).tolist(),
            "size_rel": np.round(np.ptp(P, 0) / np.maximum(o.hi - o.lo, 1e-9), 2).tolist()}


def _shape_text(g):
    kind = "flat panel" if g["thin_over_long"] < 0.2 and g["mid_over_long"] > 0.4 else "rod" if g["mid_over_long"] < 0.35 else "disc / block" if g["thin_over_long"] < 0.45 else "compact"
    return (f"{kind} (thin/long {g['thin_over_long']}, mid/long {g['mid_over_long']}), {100 * g['share']:.1f} % of the object, "
            f"centre at {g['centre_rel']} of the bounding box, size {g['size_rel']} of it")


def opening(j, g):
    """Where the part goes under + motion: the direction its centre moves (slide: the axis; hinge: tangent of the turn), and how far
    that points outward from the object centre (+1 away from the object, -1 into it) and upward."""
    a = _unit(j["axis"])
    if j.get("type") == "prismatic":
        d = a
    elif j.get("type") == "revolute":
        r = np.asarray(g["centre"], float) - np.asarray(j.get("origin", g["centre"]), float)
        d = np.cross(a, r)
        if np.linalg.norm(d) < 1e-9:
            return None
        d = _unit(d)
    else:
        return None
    return {"dir": np.round(d, 3).tolist(), "outward": round(float(d @ np.asarray(g["outward"])), 2), "up": round(float(d[2]), 2)}


def _rel_text(j, g):
    return f"axis is {_ang(j['axis'], g['thin_dir']):.0f} deg from the part's thin direction and {_ang(j['axis'], g['long_dir']):.0f} deg from its long direction"


def _jdesc(j):
    t = {"revolute": "hinge", "prismatic": "slide", "continuous": "spin"}.get(j.get("type"), str(j.get("type")))
    a = np.round(_unit(j["axis"]), 2)
    k = int(np.argmax(np.abs(a)))
    ax = ("+" if a[k] > 0 else "-") + "xyz"[k] if abs(a[k]) > 0.94 else str(a.tolist())
    return f"{t} axis {ax}"


def describe(st, cfg=None):
    """Alternatives of every final part with the evidence3d judgement (contact / motion) of the current joint and of each
    alternative: the text the Curator reads.  One voxel table per object for all of them."""
    o = st.o
    rows, pseudo = {}, []
    for p in st.parts:
        m = (st.labels == p["label"]) & o.vis
        if m.sum() < CFG["min_pts"]:
            continue
        alts = variants(p, o.xyz[m], o.xyz[(~m) & o.vis], o, cfg)
        if not alts:
            continue
        g = geometry(o.xyz[m], o, int(o.vis.sum()))
        rows[p["name"]] = {"current": {"joint": p["joint"], "geom": g, "shape": _shape_text(g), "parent": p.get("parent")},
                           **{k: {"joint": v} for k, v in alts.items()}}
        for k, r in rows[p["name"]].items():
            pseudo.append({"label": p["label"], "name": f"{p['name']}|{k}", "joint": r["joint"]})
    if not pseudo:
        return rows
    ev = st.evidence(pseudo)
    ecfg = st.exec_all.get("evidence3d") or {}
    V, lab_of = None, {p["name"]: p["label"] for p in st.parts}
    if CFG["rays"]:
        V = E3.Vox(o.xyz[o.vis], np.asarray(st.labels)[o.vis].astype(np.int64), E3.CFG["vox"] * o.diag)
    for name, d in rows.items():
        P = o.xyz[(st.labels == lab_of[name]) & o.vis] if V is not None else None
        for k, r in d.items():
            jd = E3.judge(ev.get(f"{name}|{k}", {}), r["joint"], ecfg)
            r.update(desc=_jdesc(r["joint"]) + ("" if k == "current" else f" ({TEXT[k]})"), contact=jd["contact"], motion=jd["motion"],
                     axis_rel=_rel_text(r["joint"], d["current"]["geom"]), readings=ev.get(f"{name}|{k}", {}),
                     opening=opening(r["joint"], d["current"]["geom"]))
            if V is not None:
                r["rays"] = rays(V, P, lab_of[name], r["joint"], o.diag)
    return rows


# ------------------------------------------------------------------------------------------------ numbers for the Curator head
# Candidates that differ only in numbers are hard to separate from text alone, so features() gives the evidence as a numeric
# vector per (part, choice); training and inference read exactly the same numbers.
FEAT_ORDER = ("current",) + ORDER
TYPES = ("revolute", "prismatic", "continuous")
TPL = ("edge_hinge", "slide", "press", "spin", "custom")
WORDS = ("door", "drawer", "lid", "knob", "wheel", "button", "handle", "lever", "switch", "dial", "cap", "flap", "panel", "leg", "seat", "arm",
         "key", "slider", "caster", "fork", "blade", "screen", "cover", "tray", "shelf", "pedal", "hinge", "window", "fan", "tap")
NAN = float("nan")


def _ev_num(r):
    c, m, b, s, sm = r.get("contact") or {}, r.get("motion") or {}, r.get("breakage") or {}, r.get("separability") or {}, r.get("seam") or {}
    pl, mi, sp = m.get("plus") or [NAN] * 3, m.get("minus") or [NAN] * 2, m.get("spin_off_vox") or [NAN] * 2
    return [c.get("share", NAN), c.get("hinge_off", NAN), c.get("hinge_vs_line_deg", NAN), c.get("axis_end", NAN), *pl[:3], *mi[:2], *sp[:2],
            b.get("anchor_min_vox", NAN), b.get("anchor_hold", NAN), b.get("contact_kept", NAN), b.get("part_move_vox", NAN),
            len(s.get("free") or []), len(s.get("pieces") or []), sm.get("gap", NAN), sm.get("colour", NAN), sm.get("cut", NAN),
            {"line": 0, "face": 1, "compact": 2, "spread": 3}.get(str(c.get("shape", "")).split(" ")[0], NAN)]


def _stem(n):
    return n.rstrip("0123456789").rstrip("_") or n


def _dirvec(x):
    if isinstance(x, str) and x.strip("+-") in ("x", "y", "z"):
        return np.eye(3)["xyz".index(x.strip("+-"))] * (-1 if x.startswith("-") else 1)
    if isinstance(x, (list, tuple)) and len(x) == 3:
        return _unit(x)
    return None


def _agree(a, others):
    """Agreement of an axis with the current axes of other parts: count, share parallel, mean signed cosine."""
    if not others:
        return [0.0, NAN, NAN]
    d = np.array([float(a @ b) for b in others])
    return [float(len(d)), float((np.abs(d) > 0.94).mean()), float(d.mean())]


def declared(st):
    """{name: the planner's joint declaration} of the plan rows and of the close-up outlines (for features / the request)."""
    rows = [{"name": r.get("name"), "joint": r.get("joint")} for r in (st.plan or {}).get("parts", [])]
    rows += [{"name": e["name"], "joint": e.get("decl")} for e in st.extras]
    return rows


def decl_of(name, rows):
    best = None
    for r in rows:
        n = str(r.get("name"))
        if (name == n or name.startswith(n + "_")) and (best is None or len(n) > len(str(best.get("name")))):
            best = r
    return (best or {}).get("joint") or {}


def features(table, rows, front):
    """{part: {choice: [numbers]}} for every part of the table (choice "current" = keep).  rows = declared(st); front = plan front."""
    fv = _dirvec(front)
    out = {}
    for name, t in table.items():
        cur, g = t["current"], t["current"]["geom"]
        pj = decl_of(name, rows)
        pax = pj.get("axis") if pj.get("axis") is not None else pj.get("direction")
        pvec = _dirvec(pax)
        ca = _unit(cur["joint"]["axis"])
        sib = [q["current"] for n, q in table.items() if n != name and _stem(n) == _stem(name)]
        same = [q["current"] for n, q in table.items() if n != name and q["current"]["joint"]["type"] == cur["joint"]["type"]]
        sib_out = [x for x in ((q.get("opening") or {}).get("outward") for q in sib) if x is not None]
        low = name.lower()
        common = [g["share"], g["thin_over_long"], g["mid_over_long"], *g["centre_rel"], *g["size_rel"], *np.abs(_unit(g["thin_dir"])), *np.abs(_unit(g["long_dir"])),
                  *[float(pj.get("template") == k) for k in TPL], float(not pj), float(pax == "auto"), *[float(w in low) for w in WORDS],
                  *[float(cur["joint"]["type"] == k) for k in TYPES], *_ev_num(cur.get("readings") or {}),
                  float(np.mean(sib_out)) if sib_out else NAN, float(len(table))]
        out[name] = {}
        for k in FEAT_ORDER:
            if k not in t:
                continue
            v = t[k]
            a = _unit(v["joint"]["axis"])
            op = v.get("opening") or {}
            x = [*[float(k == n) for n in FEAT_ORDER], *[float(v["joint"]["type"] == n) for n in TYPES], *np.abs(a), float(a[2]), float(np.max(np.abs(a))),
                 _ang(a, g["thin_dir"]), _ang(a, g["long_dir"]), _ang(a, ca), float(a @ ca),
                 float(abs(a @ pvec)) if pvec is not None else NAN, float(a @ pvec) if pvec is not None else NAN,
                 float(a @ (np.asarray(g["centre_rel"]) - 0.5)), *_ev_num(v.get("readings") or {}),
                 *_agree(a, [_unit(q["joint"]["axis"]) for q in sib]), *_agree(a, [_unit(q["joint"]["axis"]) for q in same]),
                 op.get("outward", NAN), op.get("up", NAN), float(np.asarray(op["dir"]) @ fv) if op.get("dir") is not None and fv is not None else NAN,
                 float(a @ fv) if fv is not None else NAN]
            if CFG["rays"]:                     # appended last, so the earlier columns keep their positions
                x = x + common + (v.get("rays") or [NAN] * 6)
            else:
                x = x + common
            out[name][k] = [float(z) for z in x]
    return out


# ------------------------------------------------------------------------------------------------ joint script skills
# variant -> (skill card, its param).  The five script skills flip_joint / snap_axis / swap_axis / part_axis_spin / retype_joint are
# the joint alternatives above packaged as library skills; the Curator scores one card per (skill, target part, param).
SKILL_OF = {"flip": ("flip_joint", None), "snap": ("snap_axis", None), "axis_1": ("swap_axis", "first"), "axis_2": ("swap_axis", "second"),
            "thin": ("part_axis_spin", "thin"), "long": ("part_axis_spin", "long"), "as_spin": ("retype_joint", "as_spin"),
            "as_hinge": ("retype_joint", "as_hinge"), "as_slide": ("retype_joint", "as_slide")}


def card_text(skill_desc, variant, part, cur_joint, new_joint=None):
    """Text of one skill card (variant None = the part's STOP / keep card); the same string offline and in the loop."""
    if variant is None:
        return f"STOP for part {part}: keep its joint ({_jdesc(cur_joint)})"
    sk, prm = SKILL_OF[variant]
    return (f"skill {sk}{'' if prm is None else f' ({prm})'}: {skill_desc} | target part: {part} | joint now: {_jdesc(cur_joint)}"
            f" | joint after: {_jdesc(new_joint)}")
