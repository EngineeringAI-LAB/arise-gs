"""Curator decision points after the planner calls.

The review planner call (review_closeup) answers with a decision, a complete revised plan and close-up outlines.  The program
splits that answer into single operations relative to the current plan; the DQN Curator decides for each one whether to execute
it or take the no-op, the Executor applies it and writes a receipt.  The later decision levels follow the same pattern:
two-level parts (split_chain), evidence repairs, joint skills, and the late lift_off repair.

Operation kinds (each with a stable id, the state version it refers to and a short description for the Curator):
  set_header     plan-level fields that changed (object, front, checklist, notes ...)
  add_part       a plan row that is new in the revision (inserted at its position in the revised plan)
  remove_part    a plan row the revision dropped
  change_part    a plan row whose mask / joint / parent / split / item changed (the whole new row)
  replace_part   a removed row and an added row with the same mask (a rename): applied or skipped together
  add_outline    one close-up outline (lifted to Gaussians against the labels at the time it is applied)
Row order: the revised plan's order, with rows the revision removed kept at their old place while their removal is not
applied (later rows take precedence in execution, so order matters).
"""
from __future__ import annotations

import json

KEYS = ("mask", "joint", "parent", "split", "item")


def _js(x):
    return json.dumps(x, sort_keys=True)


def split_ops(base_plan, params):
    """-> (ops, ctx).  ctx carries what apply_op needs (revised plan, merged row order, base plan)."""
    ops = []
    plan = params.get("plan")
    revise = params.get("decision") == "revise" and isinstance(plan, dict) and bool(plan.get("parts"))
    base = json.loads(json.dumps(base_plan or {"parts": []}))
    ctx = {"base": base, "revised": json.loads(json.dumps(plan)) if revise else None, "order": [], "rows": {}}
    if revise:
        a = {p["name"]: p for p in base.get("parts", [])}
        b = {p["name"]: p for p in plan.get("parts", [])}
        # merged order: revised order; a removed base row is kept right after its nearest kept predecessor in the base order
        order = [p["name"] for p in plan["parts"]]
        base_names = [p["name"] for p in base.get("parts", [])]
        for i, nm in enumerate(base_names):
            if nm in b:
                continue
            prev = next((base_names[j] for j in range(i - 1, -1, -1) if base_names[j] in order), None)
            order.insert(order.index(prev) + 1 if prev else 0, nm)
        ctx["order"] = order
        hdr = {k: v for k, v in plan.items() if k != "parts" and _js(v) != _js(base.get(k))}
        gone = [k for k in base if k != "parts" and k not in plan]
        if hdr or gone:
            ops.append({"kind": "set_header", "fields": hdr, "drop": gone,
                        "desc": "plan header: " + ", ".join(sorted(list(hdr) + gone))})
        removed = [n for n in a if n not in b]
        added = [n for n in b if n not in a]
        pairs = {}
        for r in removed:
            m = next((x for x in added if x not in pairs.values() and _js(b[x].get("mask")) == _js(a[r].get("mask"))), None)
            if m:
                pairs[r] = m
        for r, m in pairs.items():
            ops.append({"kind": "replace_part", "old": r, "name": m, "row": b[m], "desc": f"replace part {r} by {m}"})
        for n in added:
            if n not in pairs.values():
                ops.append({"kind": "add_part", "name": n, "row": b[n], "desc": f"add part {n} ({(b[n].get('joint') or {}).get('template')})"})
        for n in removed:
            if n not in pairs:
                ops.append({"kind": "remove_part", "name": n, "desc": f"remove part {n}"})
        for n in b:
            if n in a and _js(a[n]) != _js(b[n]):
                ch = [k for k in KEYS if _js(a[n].get(k)) != _js(b[n].get(k))] or ["other"]
                ops.append({"kind": "change_part", "name": n, "row": b[n], "fields": ch, "desc": f"change {n}: {', '.join(ch)}"})
    for q in params.get("new_parts") or []:
        ops.append({"kind": "add_outline", "name": q.get("name"), "outline": q,
                    "desc": f"add outlined part {q.get('name')} (view {q.get('view')}, parent {q.get('parent')})"})
    # order of application = the old whole-answer order: header, plan rows in revised order, then outlines
    pos = {n: i for i, n in enumerate(ctx["order"])}
    rank = {"set_header": 0, "replace_part": 1, "add_part": 1, "remove_part": 1, "change_part": 1, "add_outline": 2}
    ops.sort(key=lambda o: (rank[o["kind"]], pos.get(o.get("name"), pos.get(o.get("old"), 0)) if rank[o["kind"]] == 1 else 0))
    for i, o in enumerate(ops):
        o["id"] = f"op{i}"
    return ops, ctx


def plan_rows(ctx, state):
    """Rows of the working plan for the set of applied ops (state = {"rows": {name: row|None}})."""
    base_rows = {p["name"]: p for p in ctx["base"].get("parts", [])}
    rows = []
    for nm in ctx["order"]:
        if nm in state["rows"]:
            if state["rows"][nm] is not None:
                rows.append(state["rows"][nm])
        elif nm in base_rows:
            rows.append(base_rows[nm])
    return rows


def _stage(state, op):
    """Write one plan-row / header op into the working state; -> the row names it touches."""
    if op["kind"] == "set_header":
        state["header"].update(op["fields"])
        for k in op.get("drop", []):
            state["header"][k] = "__drop__"
        return []
    if op["kind"] == "replace_part":
        state["rows"][op["old"]] = None
        state["rows"][op["name"]] = op["row"]
        return [op["old"], op["name"]]
    if op["kind"] == "remove_part":
        state["rows"][op["name"]] = None
        return [op["name"]]
    state["rows"][op["name"]] = op["row"]   # add_part / change_part
    return [op["name"]]


def apply_review_op(st, ctx, state, op, X):
    """Apply one plan-row / header op through the executors (rebuild + receipt); revert it when execution fails."""
    return apply_review_ops(st, ctx, state, [op], X)


def apply_review_ops(st, ctx, state, ops, X):
    """Apply several plan-row / header ops together in ONE execution (rebuild + receipt); revert all when execution fails."""
    old_plan = json.loads(json.dumps(st.plan))
    old_rows = dict(state["rows"])
    old_hdr = dict(state.setdefault("header", {}))
    touched = []
    for op in ops:
        touched += _stage(state, op)
    plan = {k: v for k, v in ctx["base"].items() if k != "parts"}
    for k, v in state["header"].items():
        if v == "__drop__":
            plan.pop(k, None)
        else:
            plan[k] = v
    plan["parts"] = plan_rows(ctx, state)
    st.plan = plan
    for n in touched:                        # a joint override survives only while its row is unchanged
        st.overrides.pop(n, None)
    err = X._execute_checked(st, "revise_plan", f"s{len(st.receipts) + 1}")
    if err:
        st.plan = old_plan
        state["rows"], state["header"] = old_rows, old_hdr
        st.rebuild()
        X.mark_check(st, f"s{len(st.receipts) + 1}r")
    return st.receipt("revise_plan", {"applied": [(op["kind"], op.get("name")) for op in ops], "decision": "revise",
                                      "op": ops[0]["id"] if len(ops) == 1 else "+".join(op["id"] for op in ops), "error": err})


def apply_op(st, ctx, state, op, X):
    if op["kind"] == "add_outline":
        rc = X.run_closeup_outline(st, {"new_parts": [op["outline"]]})
        rc["op"] = op["id"]
        return rc
    return apply_review_op(st, ctx, state, op, X)


# ------------------------------------------------------------------------------------------------ DQN Curator decisions
import dqn_cur as DC  # noqa: E402

SKILL_TEXT = {
    "add_part": "find_part: add a movable part the structure is missing",
    "change_part": "refine: change a part's mask or joint (boundary / joint fix)",
    "replace_part": "refine: replace a part by a corrected one",
    "remove_part": "remove_part: delete a part that is not a real movable part",
    "set_header": "update_info: change object-level plan fields",
    "add_outline": "find_part: lift a close-up outline of a missed part into the Gaussians",
    "split_chain": "split_chain: split a declared two-level part (caster) into swivel fork + wheel",
    "stem_joint": "stem_joint: cylindrical joint for a spinning part on a thin column (evidence FAIL stem_spin)",
    "split_pieces": "split_pieces: cut a press part that is two side-by-side pieces (evidence FAIL twin_press)",
}
RC_KEYS = ("error", "applied", "added", "skipped", "checklist_short", "n_uncovered", "evidence_flags")


def op_text(op):
    """Skill description + target of one repair operation (the text the Curator encodes)."""
    return f"skill {SKILL_TEXT.get(op['kind'], op['kind'])} | target: {op.get('desc', '')}"[:600]


def _card(op, skill):
    return [{"id": op["id"], "skill": skill, "text": op_text(op), "num": None}]


def run(st, params, X, log=None):
    """Review operations: the Curator executes each operation or takes the no-op."""
    if hasattr(X, "note_statements"):
        X.note_statements(st, params)
    ops, ctx = split_ops(st.plan, params)
    state = {"rows": {}, "header": {}}
    summary = {"ops": len(ops), "applied": [], "skipped": [], "failed": [], "decision": params.get("decision"), "error": None}
    for op in ops:
        if DC.decide(st, "queue", _card(op, op["kind"]), default=op["id"]) != op["id"]:
            summary["skipped"].append(op["id"])
            if log:
                log({"op": op["id"], "kind": op["kind"], "desc": op["desc"], "curator": "no-op"})
            continue
        rc = apply_op(st, ctx, state, op, X)
        summary["failed" if rc.get("error") else "applied"].append(op["id"])
        if log:
            log({"op": op["id"], "kind": op["kind"], "desc": op["desc"], "curator": "execute", "receipt": {k: rc.get(k) for k in RC_KEYS}})
    summary["added"] = sorted(st.added_names)
    return summary


def run_chains(st, X, log=None):
    """Two-level parts the planner declared (plan rows with "chain"): one split_chain operation per row."""
    summary = {"ops": 0, "applied": [], "skipped": [], "failed": []}
    if "split_chain" not in st.exec_all or st.plan is None:
        return summary
    for r in X.chain_rows(st):
        if not r["pieces"] or all(n in st.chains for n in r["pieces"]):
            continue
        op = {"id": f"chain:{r['row']}", "kind": "split_chain", "row": r["row"],
              "desc": f"split the {len(r['pieces'])} piece(s) of row {r['row']} into two links each ({r['template']}: swivel fork + wheel)"}
        summary["ops"] += 1
        if DC.decide(st, "chain", _card(op, "split_chain"), default=op["id"]) != op["id"]:
            summary["skipped"].append(op["id"])
            if log:
                log({"op": op["id"], "kind": op["kind"], "desc": op["desc"], "curator": "no-op"})
            continue
        st.cur_exec = st.exec_all.get("split_chain", {})
        rc = X.run_split_chain(st, {"row": r["row"], "template": r["template"]})
        summary["applied" if rc.get("split") else "failed"].append(op["id"])
        if log:
            log({"op": op["id"], "kind": op["kind"], "desc": op["desc"], "curator": "execute",
                 "receipt": {k: rc.get(k) for k in ("split", "refused", "added", "evidence_flags")}})
    return summary


EV_DESC = {"stem_joint": "give part {part} a cylindrical joint (spin about its column + slide along it): the evidence failed its single spin joint",
           "split_pieces": "cut part {part} into its two side-by-side buttons: the evidence found two separate equal pieces across the press direction"}


def run_evidence_ops(st, X, log=None):
    """Parts whose native-3D evidence verdict is FAIL and for which the library has a fixing skill: one operation per failed part."""
    summary = {"ops": 0, "applied": [], "skipped": [], "failed": [], "open_fails": []}
    if "evidence3d" not in st.exec_all or not st.receipts:
        return summary
    for f in list(st.receipts[-1].get("evidence_fails") or []):
        fix = f.get("fix")
        if not fix or fix not in st.exec_all:
            summary["open_fails"].append(f)
            continue
        op = {"id": f"ev:{fix}:{f['part']}", "kind": fix, "part": f["part"], "desc": EV_DESC[fix].format(part=f["part"])}
        summary["ops"] += 1
        if DC.decide(st, "evidence", _card(op, fix), default=op["id"]) != op["id"]:
            summary["skipped"].append(op["id"])
            if log:
                log({"op": op["id"], "kind": op["kind"], "desc": op["desc"], "curator": "no-op"})
            continue
        st.cur_exec = st.exec_all.get(fix, {})
        rc = X.RUN[fix](st, {"part": f["part"]})
        summary["applied" if rc.get("applied") else "failed"].append(op["id"])
        if log:
            log({"op": op["id"], "kind": op["kind"], "desc": op["desc"], "curator": "execute", "why": f"evidence verdict: {f['layer']} FAIL ({f['rule']})",
                 "receipt": {k: rc.get(k) for k in ("part", "applied", "why", "evidence_fails")}})
    summary["open_fails"] += [f for f in (st.receipts[-1].get("evidence_fails") or []) if f.get("fix") and f["fix"] in st.exec_all]
    return summary


def run_skill_cards(st, X, log=None):
    """Joint skills (flip_joint / snap_axis / swap_axis / part_axis_spin / retype_joint): one decision per part, menu = that part's
    cards (skill description + target + joint now / after, with the part's numeric 3D evidence) + no-op."""
    import joint_alts as JA
    import lib as L
    summary = {"parts": 0, "cards": 0, "executed": []}
    if not st.parts:
        return summary
    cards = L.load_library()
    with X.tick(st, "skill_cards"):
        table = JA.describe(st)
        F = JA.features(table, JA.declared(st), (st.plan or {}).get("front"))
        by = {p["name"]: p for p in st.parts}
        for n in F:
            menu = [{"id": f"{JA.SKILL_OF[v][0]}:{v}:{n}", "skill": JA.SKILL_OF[v][0],
                     "text": JA.card_text(cards[JA.SKILL_OF[v][0]]["description"], v, n, table[n]["current"]["joint"], table[n][v]["joint"]),
                     "num": F[n][v]} for v in F[n] if v != "current" and v in JA.SKILL_OF and JA.SKILL_OF[v][0] in cards]
            if not menu:
                continue
            summary["parts"] += 1
            summary["cards"] += len(menu)
            ch = DC.decide(st, "joint", menu, default="NONE", extra=f"part {n}: {table[n]['current']['desc']}")
            if ch == "NONE":
                continue
            v = ch.split(":")[1]
            st.jalt[n] = table[n][v]["joint"]
            by[n]["joint"] = json.loads(json.dumps(table[n][v]["joint"]))
            summary["executed"].append({"skill": ch.split(":")[0], "part": n, "variant": v})
            if log:
                log({"op": ch, "kind": ch.split(":")[0], "desc": f"{ch} on {n}", "curator": "execute"})
    if summary["executed"]:
        X.mark_check(st, f"s{len(st.receipts) + 1}")
    return summary


def run_lift_off(st, X, log=None):
    """lift_off skill (lift_off.py), the last decision: a hinged part the planner said lifts off and that passes the 3D check
    gets a slide straight up; every other part stays as it is."""
    summary = {"applied": [], "report": []}
    if "lift_off" not in st.exec_all or not st.parts:
        return summary
    st.cur_exec = st.exec_all.get("lift_off", {})
    import lib as L
    desc = L.load_library()["lift_off"]["description"]
    if DC.decide(st, "late", [{"id": "lift_off", "skill": "lift_off", "text": "skill lift_off: " + desc, "num": None}], default="lift_off") != "lift_off":
        return summary
    rc = X.run_lift_off(st, {})
    summary["applied"] = rc.get("parts") or []
    summary["report"] = rc.get("report") or []
    if log and summary["report"]:
        log({"op": "lift_off", "kind": "lift_off", "desc": "slide straight up for the parts the planner said lift off",
             "curator": "execute", "receipt": {k: rc.get(k) for k in ("parts", "report", "why")}})
    return summary
