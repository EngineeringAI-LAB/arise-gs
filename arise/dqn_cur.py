"""Description-conditioned DQN Curator.

At every decision after the first plan the Curator sees the state s_t (planner goal, current part / joint hypothesis, prior
decisions, preceding receipt) and the eligible skill cards + no-op.  The Q head served at ARISE_DQN_URL (dqn_server.py) scores
Q(s_t, d_a) for each card from its description (and its numeric 3D evidence when it has one) and the best card is executed.
No-op leaves the structure unchanged for that decision.  Every decision (state text, cards, Q values, chosen card) is written
to objects/<id>/decisions.jsonl.

Decision levels: planner (next planner skill or stop), queue (review operations), chain (two-level parts), evidence (evidence
repairs), joint (joint skills), late (lift_off).
"""
import json
import os

LEVELS = ("planner", "queue", "chain", "evidence", "joint", "late")
NONE = {"id": "NONE", "skill": "NONE", "text": "no-op: leave the current structure unchanged for this decision", "num": None}


def _short(j):
    if not j:
        return "-"
    t = {"revolute": "hinge", "prismatic": "slide", "continuous": "spin"}.get(j.get("type"), str(j.get("type")))
    a = j.get("axis") or [0, 0, 0]
    k = max(range(3), key=lambda i: abs(a[i]))
    return f"{t} {('+' if a[k] > 0 else '-') + 'xyz'[k] if abs(a[k]) > 0.94 else [round(x, 2) for x in a]}"


def state_text(st, level, extra=""):
    """s_t: goal, hypothesis, attempts, preceding receipt (compact text the encoder reads)."""
    plan = st.plan or {}
    parts = "; ".join(f"{p['name']}<-{p.get('parent') or 'base'}:{_short(p.get('joint'))}" for p in st.parts[:30])
    done = [d["chosen"] for d in getattr(st, "decisions", [])][-12:]
    rc = st.receipts[-1] if st.receipts else {}
    rec = {k: rc.get(k) for k in ("decision", "applied", "added", "checklist_short", "n_uncovered") if rc.get(k) is not None}
    ev = len(rc.get("evidence_fails") or [])
    return (f"level: {level} | object: {plan.get('object', '?')} | checklist: {json.dumps(plan.get('checklist'))[:300]} | "
            f"hypothesis: {len(st.parts)} parts: {parts[:900]} | attempts: {', '.join(done)} | last receipt: {json.dumps(rec)[:300]} "
            f"evidence FAILs {ev} | {extra}")[:2000]


def _q(state, cards):
    import urllib.request
    url = os.environ.get("ARISE_DQN_URL", "http://127.0.0.1:8822") + "/q"
    body = {"state": state, "cards": [{"text": c["text"], "num": c.get("num")} for c in cards]}
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=120).read())["q"]


def decide(st, level, cards, default="NONE", extra=""):
    """cards: [{id, skill, text, num}] of the eligible skills at this decision (no-op is added).  -> chosen id.
    default = the choice used only when the DQN server cannot be reached (recorded as such)."""
    if not hasattr(st, "decisions"):
        st.decisions = []
    menu = list(cards) + [NONE]
    s = state_text(st, level, extra)
    q = None
    try:
        q = _q(s, menu)
        chosen, how = menu[max(range(len(menu)), key=lambda i: q[i])]["id"], "dqn"
    except Exception as e:  # noqa: BLE001
        chosen, how = default, f"dqn server failed ({e!r})"[:120]
    st.decisions.append({"n": len(st.decisions), "level": level, "state": s,
                         "cards": [{k: c.get(k) for k in ("id", "skill", "text", "num")} for c in menu],
                         "q": q, "chosen": chosen, "how": how})
    return chosen


def dump(st, od):
    with open(os.path.join(str(od), "decisions.jsonl"), "w") as f:
        for d in getattr(st, "decisions", []):
            f.write(json.dumps(d) + "\n")
