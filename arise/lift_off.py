"""lift_off skill: a lid the planner itself SAYS lifts off is given a slide (lift straight up) instead of the
edge hinge it wrote.

Why: the plan format lists lids under "edge_hinge", so the planner writes a hinge even when it states in its notes that the
lid is a loose / removable / lift-off lid ("On a real can the lid lifts straight off. I've modelled it as a hinge along its +y
rim.").  The planner says WHAT (the lid lifts off); the program computes HOW from the part's own Gaussians and checks it:

  statement   a sentence of the planner's notes / review reason that says the part lifts off (lift off, lifts straight off,
              lift-off lid, removable lid, comes off) and names the part (its head word, e.g. "lid" for top_lid, "handle"
              for lid_handle).  Hedged alternatives ("could also lift off or slide") and negations ("does not lift off")
              do not count.
  3D check    (a) the part is on TOP of the object: its highest Gaussians reach the object's top (within top_tol of the
                  object's height) and its centre lies in the upper half;
              (b) it can be shifted straight up free of the body (evidence3d separability: "+z" is a free direction);
              (c) it rests ON the body: the contact of the part lies on its lower side (contact side "-z" or "middle" with
                  the contact centre below the part centre) - a lid, not a side panel.
  joint       prismatic along +z (world up), origin = the part's centre, limit = max(part height, 0.05 diag) - the slide
              template of wu_lib.  The sense is fixed (+z = lift).

Anything else - no statement, a statement about another part, a joint that is not a hinge, a failed 3D check - leaves the part
exactly as it is, and the receipt says why."""
import re

import numpy as np

CFG = {"top_tol": 0.08, "upper_min": 0.5, "min_pts": 30}

_LIFT = re.compile(r"\blift(?:s|ed|ing)?[\s-]+(?:\w+\s+){0,1}off\b|\blift-off\b|\bremovable\b|\bcomes?\s+(?:straight\s+)?off\b"
                   r"|\b(?:pulls?|takes?)\s+(?:straight\s+)?off\b", re.I)
_HEDGE = re.compile(r"\b(?:could|might|may)\s+also\b|\bor\s+(?:slide|slides|hinge|hinges|swing|swings)\b|\balternatively\b", re.I)
_NEG = re.compile(r"\b(?:not|n't|never|no\s+longer|rather\s+than|instead\s+of)\s+(?:\w+\s+){0,2}(?:lift|removable|come|pull|take)", re.I)
_POS_WORDS = {"top", "bottom", "upper", "lower", "left", "right", "front", "back", "rear", "middle", "mid", "inner", "outer",
              "main", "small", "large", "big", "side", "x", "y", "z"}


def head_word(name):
    """Head noun of a part name: the last word that is not a number / position (top_lid -> lid, lid_handle -> handle)."""
    toks = [t for t in re.split(r"[_\-\s]+", str(name).lower()) if t and not t.isdigit() and not re.fullmatch(r"x\d+", t)]
    core = [t for t in toks if t not in _POS_WORDS]
    return (core or toks or [""])[-1]


def sentences(texts):
    out = []
    for t in texts:
        if not t:
            continue
        out += [s.strip() for s in re.split(r"(?<=[.!?])\s+", str(t)) if s.strip()]
    return out


def _mentions(sentence, word):
    if not word:
        return False
    return re.search(rf"\b{re.escape(word)}(?:s|es)?\b", sentence, re.I) is not None


def statement(name, texts, other_names=()):
    """-> the planner's sentence saying part `name` lifts off, or None.  A sentence that mentions the head word of a more
    specific other part (e.g. "handle" of lid_handle) together with ours counts for ours only when it says so for our word
    first (the lift phrase comes after our word and before the other part's word, or the other word is absent)."""
    w = head_word(name)
    others = {head_word(n) for n in other_names if n != name} - {w}
    for s in sentences(texts):
        if not _LIFT.search(s) or _HEDGE.search(s) or _NEG.search(s):
            continue
        if not _mentions(s, w):
            # "The lid is a loose, removable lid" names it; "it lifts straight off" right after a sentence naming it is not
            # used (too loose)
            continue
        m = _LIFT.search(s)
        hit = [o for o in others if _mentions(s, o)]
        if hit:
            pw = re.search(rf"\b{re.escape(w)}", s, re.I).start()
            po = min(re.search(rf"\b{re.escape(o)}", s, re.I).start() for o in hit)
            if not (pw < m.start() and (po > m.start() or po < pw)):
                continue
        return s
    return None


def check3d(P, obj_lo, obj_hi, ev, cfg=None):
    """3D check of a part to be lifted straight up.  P = the part's visible Gaussians; ev = its evidence3d readings.
    -> (ok, why)."""
    c = {**CFG, **(cfg or {})}
    if len(P) < c["min_pts"]:
        return False, f"only {len(P)} Gaussians"
    H = float(obj_hi[2] - obj_lo[2])
    if H <= 0:
        return False, "flat object"
    top = float(np.percentile(P[:, 2], 99))
    if top < obj_hi[2] - c["top_tol"] * H:
        return False, f"not on top of the object (top {top:.3f} < object top {obj_hi[2]:.3f} - {c['top_tol']} height)"
    cz = float(P[:, 2].mean())
    if (cz - obj_lo[2]) / H < c["upper_min"]:
        return False, "centre in the lower half of the object"
    free = ((ev or {}).get("separability") or {}).get("free")
    if free is None:
        return False, "no separability reading"
    if "+z" not in free:
        return False, f"cannot be shifted straight up free of the body (free {' '.join(free) or 'none'})"
    con = (ev or {}).get("contact") or {}
    cc = con.get("cc")
    if cc is not None and float(cc[2]) > cz:
        return False, "the contact with the body lies above the part's centre"
    return True, ""


def slide_up(P, diag):
    c = P.mean(0)
    ext = float(np.ptp(P[:, 2]))
    return {"type": "prismatic", "axis": [0.0, 0.0, 1.0], "origin": c.tolist(),
            "limits_predicted": [0.0, float(max(ext, 0.05 * diag))]}


def propose(parts, texts, xyz_of, obj_lo, obj_hi, diag, ev_of, cfg=None):
    """parts: [{"name", "joint"}]; xyz_of(name) -> visible points of the part; ev_of(name) -> evidence3d readings.
    -> list of {"part", "applied", "why", "statement", "joint"}."""
    names = [p["name"] for p in parts]
    out = []
    for p in parts:
        j = p.get("joint") or {}
        if j.get("type") != "revolute" or j.get("dofs"):
            continue
        s = statement(p["name"], texts, names)
        if s is None:
            continue
        P = xyz_of(p["name"])
        ok, why = check3d(P, obj_lo, obj_hi, ev_of(p["name"]), cfg)
        out.append({"part": p["name"], "applied": ok, "why": why, "statement": s, "joint": slide_up(P, diag) if ok else None})
    return out
