"""One ARISE-GS recovery: Plan -> Curator -> Executor -> Receipt.

Per object:
  overview (program) -> two planner calls, as turns of one session: whole_plan (part / joint plan from rendered views), then
  review_closeup (check on close-up views: decision, revised plan, outlines of missed parts) -> executor -> receipt.
  The review answer is split into operations; the DQN Curator executes each one or takes the no-op, and then decides the later
  levels: two-level parts, evidence repairs, joint skills, lift_off.
  export flat/<id> (part_labels.npy, articulation.json); steps.jsonl, decisions.jsonl, budget.json, result.json.
Cards are bound through the registry (lib.load_library refuses a card without a row for its exact sha).

    python loop.py one ID ASSET --out OUT            python loop.py many OBJECTS.json --out OUT [--lanes N] [--gpus 0,1]
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lib as L  # noqa: E402
import executors as X  # noqa: E402
import candidates as C  # noqa: E402
import dqn_cur as DC  # noqa: E402

PLANNER = ("whole_plan", "review_closeup")     # the two planner calls of a recovery, in this order


def run_one(oid, asset, out: Path):
    od = out / "objects" / oid
    if (od / "result.json").exists():
        return json.loads((od / "result.json").read_text())
    od.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cards = L.load_library()
    if X.GR.server_on():                    # ARISE_RENDER_SERVER=1: one persistent rasterizer per object process, warmed now
        X.GR.warm_server_async()
    st = X.State(oid, asset, od)
    st.defer = os.environ.get("WU_PAR", "1") != "0"
    st.exec_all = {sid: dict(c.get("exec") or {}) for sid, c in cards.items()}
    sess = None
    budget = L.Budget()
    X.overview(st)
    log = open(od / "steps.jsonl", "a")
    steps = []

    def _oplog(d):
        steps.append(dict(d, step=len(steps), skill="op:" + d["kind"]))
        log.write(json.dumps(steps[-1]) + "\n")
    for k, ch in enumerate(PLANNER):
        ok, why = X.applicable(ch, cards[ch], st)
        if ok and k == 0:
            ok, bad = budget.fits(cards[ch]["cost_estimate"])
            why = "" if ok else f"budget: {bad}"
        if not ok:
            steps.append({"step": k, "skill": "STOP", "by": f"{ch} not applicable", "why": why})
            log.write(json.dumps(steps[-1]) + "\n")
            break
        why = "planner step"
        card = cards[ch]
        tv = time.time()
        if card.get("closeup") or ch == "closeup_outline":
            st.close_size, st.close_n = X.closeup_spec(card)
        for fn in dict.fromkeys(X.VIEW_BUILDERS[v] for v in card["views"] if v in X.VIEW_BUILDERS):
            fn(st)
        X.join_pending(st)
        imgs = [st.images[v] for v in card["views"] if st.images.get(v)]
        text = X.prompt_for(ch, card, st)
        t_views = time.time() - tv
        tc = time.time()
        try:
            if sess is None:
                sess = L.Session(od, L.union_schema(cards), effort=card["llm"]["effort"])
            fields = ", ".join(f'"{f}"' for f in card["param_schema"].get("properties", {}))
            params, rec = sess.send(text + f"\nAnswer with these JSON fields only: {fields}.", imgs, f"{ch}_{k}", max_side=card["llm"]["max_side"])
        except Exception as e:  # noqa: BLE001
            params, rec = None, f"planner call failed: {e!r}"[:300]
        st.uses[ch] = st.uses.get(ch, 0) + 1
        for c in card.get("counts_as", []):
            st.uses[c] = st.uses.get(c, 0) + 1
        if params is None and isinstance(rec, str):
            steps.append({"step": k, "skill": ch, "error": rec})
            log.write(json.dumps(steps[-1]) + "\n")
            continue
        t_calls = time.time() - tc
        budget.charge(rec)
        (od / f"params_{k}_{ch}.json").write_text(json.dumps(params, indent=1))
        te = time.time()
        st.cur_exec = st.exec_all.get(ch, {})
        if ch == "review_closeup":
            rc = C.run(st, params or {}, X, log=_oplog)
        else:
            rc = X.RUN[ch](st, params or {})
        t_exec = time.time() - te
        steps.append({"step": k, "skill": ch, "card": f"{ch}@{card['version']}#{card['card_sha']}", "why": why, "planner_call": rec,
                      "time": {"views": round(t_views, 2), "calls": round(t_calls, 2), "exec": round(t_exec, 2)},
                      "receipt": {kk: rc.get(kk) for kk in ("error", "applied", "decision", "added", "skipped", "checklist_short",
                                                            "n_uncovered", "evidence_flags")}})
        log.write(json.dumps(steps[-1]) + "\n")
        log.flush()
    if sess is not None:
        sess.close()
    chain_sum = ev_sum = skill_sum = lift_sum = None
    if st.plan is not None:                 # later Curator decisions
        te = time.time()
        chain_sum = C.run_chains(st, X, log=_oplog)                # declared two-level parts
        ev_sum = C.run_evidence_ops(st, X, log=_oplog)             # evidence verdicts FAIL -> repairs
        st.timing["split_chain_total"] += time.time() - te
        skill_sum = C.run_skill_cards(st, X, log=_oplog)           # joint skills
        lift_sum = C.run_lift_off(st, X, log=_oplog)               # parts the planner said lift off -> slide up
        log.flush()
    X.join_pending(st)
    X.write_evidence(st, od)                 # evidence3d: contact / separability / motion of the final parts
    tw = time.time()
    X.W.write_output(st.o, st.labels, st.parts, out / "flat" / oid, meta={"cards": {s: c["card_sha"] for s, c in cards.items()}})
    timing = {"wall_s": round(time.time() - t0, 2),
              "model_calls_s": round(sum((s.get("time") or {}).get("calls", 0) for s in steps), 2),
              "views_s": round(sum((s.get("time") or {}).get("views", 0) for s in steps), 2),
              "exec_s": round(sum((s.get("time") or {}).get("exec", 0) for s in steps), 2),
              "write_output_s": round(time.time() - tw, 2), "program_stages_s": {kk: round(v, 2) for kk, v in st.timing.items()}}
    res = {"object": oid, "skills": [s["skill"] for s in steps], "n_parts": len(st.parts), "added": sorted(st.added_names),
           "budget": {"counted": budget.used, "caps": budget.caps},
           "within_caps": all(budget.used[k] <= budget.caps[k] + 1e-9 for k in budget.caps), "wall_s": round(time.time() - t0, 1),
           "timing": timing, "chains": chain_sum, "evidence_ops": ev_sum, "skill_cards": skill_sum, "lift_off": lift_sum,
           "chain_declared": [r.get("name") for r in (st.plan or {}).get("parts", []) if r.get("chain")]}
    DC.dump(st, od)
    (od / "budget.json").write_text(json.dumps(res["budget"], indent=1))
    (od / "result.json").write_text(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("a")
    ap.add_argument("b", nargs="?")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lanes", type=int, default=6)
    ap.add_argument("--gpus", default="")
    x = ap.parse_args()
    out = Path(x.out)
    if x.cmd == "one":
        r = run_one(x.a, x.b, out)
        print(json.dumps({k: r[k] for k in ("object", "skills", "n_parts", "within_caps", "wall_s")} | {"counted": r["budget"]["counted"]}))
        return
    objs = json.load(open(x.a))["objects"]
    (out / "logs").mkdir(parents=True, exist_ok=True)
    gpus = itertools.cycle(x.gpus.split(",") if x.gpus else [None])

    def one(o):
        env = dict(os.environ, OMP_NUM_THREADS="3", OPENBLAS_NUM_THREADS="3", MKL_NUM_THREADS="3")
        g = next(gpus)
        if g is not None:
            env["CUDA_VISIBLE_DEVICES"] = g
        with open(out / "logs" / f"{o['id']}.log", "a") as lg:
            p = subprocess.run([sys.executable, __file__, "one", o["id"], o["asset"], "--out", str(out)], stdout=lg, stderr=subprocess.STDOUT, env=env)
        print(o["id"], "ok" if p.returncode == 0 else f"FAILED rc {p.returncode}", flush=True)
    with ThreadPoolExecutor(x.lanes) as ex:
        list(ex.map(one, objs))


if __name__ == "__main__":
    main()
