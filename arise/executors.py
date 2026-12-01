"""Skill loop v5 executors: the program side of the four planner skills, their views, self-checks and receipts.  No model calls.

State per object: the plan (whole_plan params, patched by revise_plan), extra parts from closeup_outline (Gaussian masks + joints,
re-applied after every re-execution of the plan) and joint overrides (by part name).  rebuild() =
execute(plan) -> + extras -> + overrides, so the skills compose in any order the Curator picks.
"""
from __future__ import annotations

import json
import string
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "core"))
import wu_lib as W  # noqa: E402  (core/wu_lib.py: plan execution, joints, checks, output)
from plan_spec import PLAN_SPEC, PLAN_SPECS  # noqa: E402  (template full plan format, whole_plan >= 0.1.2; v2 = "chain" field)
import chain_split as CS  # noqa: E402  (split_chain skill: two-level parts)
import evidence3d as E3  # noqa: E402  (contact / separability / motion evidence of every part, in every receipt)
import piece_split as PS  # noqa: E402  (split_pieces skill: a press part that is two buttons side by side)
from gs_native_graph import render as GR  # noqa: E402

SPEC_MASKS = """Mask ops (world units): {"op":"candidate","ids":[..]} | {"op":"box","min":[x,y,z],"max":[..]} | {"op":"slab","normal":"z" or [..],"lo":a,"hi":b} |
{"op":"polygon","plane":"xz"|"yz"|"xy","points":[[u,v],..],"depth":[lo,hi]} | {"op":"cylinder","point":[..],"axis":"z","r_max":r,"h":[lo,hi]} |
{"op":"sphere","center":[..],"r":r} | {"op":"color","rgb":[r,g,b],"tol":0.12} | {"op":"and"|"or"|"minus","args":[..]}"""
SPEC_JOINTS = """Joint templates (program computes axis / pivot from the part): {"template":"edge_hinge","axis":"z","edge":"+y","limit":1.57} doors / lids
(axis parallel to the hinge, edge = side the hinge is on) | {"template":"slide","direction":"+x"} drawers (pull-out direction) |
{"template":"press","direction":"-z"} buttons (into the body) | {"template":"spin","axis":"auto"|"y"} wheels / knobs (continuous) |
{"template":"custom","type":..,"axis":[..],"origin":[..],"limit":v}. Directions "x".."-z" or a 3-vector. Positive motion OPENS the part."""
SPEC = SPEC_MASKS + "\n" + SPEC_JOINTS
SIZE = 768


@contextmanager
def tick(st, key):
    """Program-time accounting per stage (seconds), reported in result.json."""
    t0 = time.time()
    try:
        yield
    finally:
        st.timing[key] += time.time() - t0


class State:
    def __init__(self, oid, asset, odir: Path):
        self.oid, self.odir = oid, odir
        self.o = W.load(asset)
        self.plan, self.extras, self.overrides = None, [], {}
        self.labels, self.parts, self.report = np.zeros(self.o.n, np.int64), [], []
        self.uses, self.receipts, self.images = {}, [], {}
        self.added_names = set()
        self.chains, self.chain_report = {}, []     # split_chain: {part name: template} applied at the end of every rebuild
        self.splits, self.split_report = set(), []  # split_pieces: press parts cut into their two buttons at the end of every rebuild
        self.jalt = {}                              # joint choice: {part name: joint} taken by the Curator, re-applied at the end of every rebuild
        self.statements = []                        # lift_off: the planner's own sentences (plan notes, review reason / notes), in order
        self._ev_tree = None                        # evidence3d: one KD-tree of the visible Gaussians per object
        self.facts0 = None
        self.facts2 = {}
        self.timing = defaultdict(float)
        self.check_dirty, self.check_tag = False, "s0"
        self.defer, self.pending = False, []
        # executor settings from the cards ("exec"), tunable by R&D; empty = the old behaviour.  exec_all: {skill: dict};
        # cur_exec: the settings of the skill being executed now (outline lifting reads it)
        self.exec_all, self.cur_exec = {}, {}      # defer: check figures drawn in background children, joined before a call

    # ---------------------------------------------------------------------------------------------- structure
    def rebuild(self):
        o = self.o
        if self.plan:
            with tick(self, "execute_plan"):
                labels, parts, report = W.execute(self.plan, o, precedence=(self.exec_all.get("whole_plan") or {}).get("precedence", "later_wins"))
        else:
            labels, parts, report = np.zeros(o.n, np.int64), [], []
        nxt = max([0] + [p["label"] for p in parts]) + 1
        names = {p["name"]: p["label"] for p in parts}
        for e in self.extras:
            par = e["parent"] if e["parent"] in names else "base"
            allowed = (labels == 0) | ((labels == names[par]) if par in names else False)
            m = e["mask"] & allowed
            if (m & o.vis).sum() < LIFT_DEFAULTS["min_pts"]:
                continue
            labels[m] = nxt
            if par in names:               # proud trim (as for plan rows in W.execute): an outline mounted on a part keeps only
                keep, e["proud_trim"] = W.PT.proud_mask(o.xyz, o.vis, labels == nxt, labels == names[par], o.diag)
                if keep is not None:       # its Gaussians standing proud of the parent's face; the rest go back to the parent
                    labels[(labels == nxt) & ~keep] = names[par]
            parts.append({"label": nxt, "name": e["name"], "parent": par, "joint": json.loads(json.dumps(e["joint"])),
                          **({"item": e["item"]} if e.get("item") else {})})
            names[e["name"]] = nxt
            nxt += 1
        present = set(np.unique(labels).tolist())
        parts = [p for p in parts if p["label"] in present]
        for p in parts:
            if p["name"] in self.overrides:
                p["joint"] = json.loads(json.dumps(self.overrides[p["name"]]))
        self.chain_report = []
        if self.chains:                    # split_chain: accepted two-level parts are cut after everything else is in place
            cfg = dict(self.exec_all.get("split_chain") or {})
            cfg["centre_xy"] = (0.5 * (o.lo[:2] + o.hi[:2])).tolist()
            with tick(self, "split_chain"):
                labels, parts, self.chain_report = CS.apply(o.xyz, labels, parts, lambda p, P: p["name"] in self.chains, cfg)
        self.split_report = []
        if self.splits:                    # split_pieces: press parts the evidence showed to be two buttons side by side
            with tick(self, "split_pieces"):
                labels, parts, self.split_report = PS.apply(o.xyz, labels, parts, lambda p: p["name"] in self.splits,
                                                            float((self.exec_all.get("evidence3d") or {}).get("vox", 0.012)) * o.diag,
                                                            self.exec_all.get("split_pieces") or {}, n_obj=int(o.vis.sum()))
        for p in parts:                    # joint choice: the alternative the Curator took for a finished part
            if p["name"] in self.jalt:
                p["joint"] = json.loads(json.dumps(self.jalt[p["name"]]))
        self.labels, self.parts, self.report = labels, parts, report
        return labels, parts, report

    def evidence(self, parts):
        """evidence3d readings (contact / separability / motion / seam) of the given parts in the current state."""
        o = self.o
        if self._ev_tree is None:
            self._ev_tree = cKDTree(o.xyz[o.vis])
        return E3.evidence(o.xyz, o.vis, self.labels, parts, o.diag, self.exec_all.get("evidence3d") or {}, rgb=o.rgb, tree=self._ev_tree)

    def receipt(self, skill, extra=None):
        o = self.o
        rep = {r["name"]: r for r in self.report if "name" in r}
        rows = []
        for p in self.parts:
            j = p["joint"]
            r = rep.get(p["name"], {})
            s = r.get("sense") or {}
            rows.append({"name": p["name"], "n": int((self.labels == p["label"]).sum()), "type": j["type"],
                         "axis": np.round(j["axis"], 2).tolist(), "hits+-": [s.get("hits_plus"), s.get("hits_minus")] if s.get("checked") else None,
                         "added": p["name"] in self.added_names})
            es = (r.get("fit") or {}).get("edge_strip") or {}
            if es.get("applied"):          # hinge pivot moved from the bounding-box corner onto the hinge-edge strip
                rows[-1]["pivot_rule"] = f"hinge-edge strip (shift {es.get('shift_part_sizes')} part sizes)"
        ev_flags, ev_fails = {}, []
        if "evidence3d" in self.exec_all and self.parts:     # evidence3d skill: three judgements per part, in every receipt
            with tick(self, "evidence3d"):
                cfg = self.exec_all.get("evidence3d") or {}
                # a part is re-judged when it is new or its size / joint changed since the last receipt; the others keep their
                # judgement (one voxel table per receipt, built only when something changed)
                prev = {r["name"]: r for r in (self.receipts[-1].get("parts", []) if self.receipts else []) if r.get("evidence")}
                for row, p in zip(rows, self.parts):       # what a judgement depends on: size, joint type / axis / pivot / dofs
                    row["ev_key"] = json.dumps([row["n"], row["type"], row["axis"], np.round(p["joint"].get("origin", [0, 0, 0]), 3).tolist(),
                                                bool(p["joint"].get("dofs"))])
                todo = [p for row, p in zip(rows, self.parts) if row["name"] not in prev or prev[row["name"]].get("ev_key") != row["ev_key"]]
                ev = self.evidence(todo) if todo else {}
                for row, p in zip(rows, self.parts):
                    if p["name"] in ev:
                        jd = E3.judge(ev[p["name"]], p["joint"], cfg)
                        vd = E3.verdicts(ev[p["name"]], p["joint"], cfg)
                        row["evidence"], row["evidence_flags"] = {k: jd[k] for k in ("contact", "separability", "motion")}, jd["flags"]
                        row["verdict"], row["verdict_fails"] = {k: vd[k] for k in ("part", "joint", "motion")}, vd["fails"]
                    else:
                        q = prev[row["name"]]
                        row["evidence"], row["evidence_flags"] = q["evidence"], q.get("evidence_flags", [])
                        row["verdict"], row["verdict_fails"] = q.get("verdict"), q.get("verdict_fails", [])
                    for f in row["evidence_flags"]:
                        ev_flags.setdefault(f, []).append(p["name"])
                    for f in row["verdict_fails"]:
                        ev_fails.append(dict(f, part=p["name"]))
        failed = [r for r in self.report if r.get("error")]
        items = (self.plan or {}).get("checklist", [])
        found = {}                         # parts that actually came out of execution (a failed / empty part does not count)
        for p in self.parts:
            if p.get("item") is not None:
                found[p["item"]] = found.get(p["item"], 0) + 1
        check = [{"item": it.get("item"), "expected": it.get("count"), "planned": found.get(it.get("item"), 0)} for it in items]
        unc = []
        for c in o.cands:
            share = float((self.labels[c["_mask"]] > 0).mean())
            if share < 0.3:
                unc.append({"id": c["id"], "n": c["n"], "centroid": c["centroid"]})
        rc = {"skill": skill, "parts": rows, "failed": [{"name": r.get("name"), "error": r.get("error")} for r in failed],
              "checklist": check, "checklist_short": [c for c in check if c["planned"] < (c["expected"] or 0)],
              "uncovered": unc[:6], "n_uncovered": len(unc)}
        if "evidence3d" in self.exec_all:
            rc["evidence_flags"], rc["evidence_fails"] = ev_flags, ev_fails
        if extra:
            rc.update(extra)
        self.receipts.append(rc)
        return rc

    def summary(self):
        """Short text state for the Curator and the prompts."""
        if not self.receipts:
            return "no structure yet"
        rc = self.receipts[-1]
        lines = [f"object: {(self.plan or {}).get('object')}; parts {len(self.parts)} (added by close-up {len(self.added_names)})"]
        lines.append("checklist short: " + (json.dumps(rc["checklist_short"]) if rc["checklist_short"] else "none"))
        lines.append(f"uncovered candidate regions: {rc['n_uncovered']}; failed parts: {len(rc['failed'])}")
        flip = [r["name"] for r in rc["parts"] if r["hits+-"] and r["hits+-"][0] is not None and r["hits+-"][0] > 2 * (r["hits+-"][1] or 0) + 20]
        lines.append(f"parts whose + motion runs into the body: {flip[:8]}")
        lines.append("last skills: " + ", ".join(r["skill"] for r in self.receipts))
        return "\n".join(lines)


# -------------------------------------------------------------------------------------------------- views
def overview(st: State):
    with tick(st, "overview_render"):
        imgs, facts = W.overview(st.o, st.odir)
    st.facts0 = facts
    st.images.update(render=imgs[0], ortho=imgs[1], profiles=imgs[2], candidates=imgs[3])


def mark_check(st: State, tag):
    """Check images are rendered only when a chosen skill needs them (labels / labels_render / motion views)."""
    st.check_dirty, st.check_tag = True, tag


def ensure_check(st: State):
    if st.check_dirty:
        check_views(st, st.check_tag)


def join_pending(st: State):
    with tick(st, "figure_wait"):
        for h in st.pending:
            W.join(h)
    st.pending = []


def check_views(st: State, tag):
    st.check_dirty = False
    with tick(st, "check_render"):
        if st.defer:
            imgs, facts2, hs = W.check_pack(st.plan or {"parts": []}, st.o, st.labels, st.parts, st.report, st.odir, tag=tag, defer=True)
            st.pending += hs
        else:
            imgs, facts2 = W.check_pack(st.plan or {"parts": []}, st.o, st.labels, st.parts, st.report, st.odir, tag=tag)
    st.facts2 = facts2
    st.images["labels"] = imgs[0]
    st.images["labels_render"] = imgs[1] if len(imgs) > 1 else imgs[0]
    st.images["motion"] = imgs[2] if len(imgs) > 2 else imgs[0]


def _rz(a):
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def _front(front):
    try:
        if isinstance(front, str) and front.strip().startswith("["):
            front = json.loads(front.strip())
        f = W.vec(front) if front not in (None, "") and str(front).strip() else np.array([1.0, 0, 0])
    except (ValueError, TypeError):
        f = np.array([1.0, 0, 0])
    f = f - f[2] * np.array([0, 0, 1.0])
    return f / np.linalg.norm(f) if np.linalg.norm(f) > 1e-6 else np.array([1.0, 0, 0])


# (skill, card version) -> (px, n views) of older card versions; cards >= 0.2.0 carry "closeup": {"size", "n_views"}
CLOSE_SPEC = {("closeup_outline", "0.1.0"): (768, 2), ("closeup_outline", "0.2.0"): (1024, 4), ("closeup_outline", "0.2.1"): (768, 4),
              ("review_closeup", "0.1.0"): (768, 4), ("review_closeup", "0.1.1"): (768, 4), ("review_closeup", "0.2.0"): (768, 4),
              ("review_closeup", "0.2.1"): (768, 4), ("review_closeup", "0.2.2"): (768, 4)}


def closeup_spec(card=None, version=None, skill="closeup_outline"):
    if card is not None and card.get("closeup"):
        return int(card["closeup"]["size"]), int(card["closeup"]["n_views"])
    v = version or (card or {}).get("version")
    if (skill, v) in CLOSE_SPEC:
        return CLOSE_SPEC[(skill, v)]
    # a card version that is not in the table: the card of that version carries its own "closeup" spec (the
    # planner drew its outlines on close-ups of THAT size; lifting them with cameras of another size misplaces every outline)
    try:
        c = json.loads((Path(__file__).resolve().parent / "skills" / skill / "card.json").read_text())
        if c.get("version") == v and c.get("closeup"):
            return int(c["closeup"]["size"]), int(c["closeup"]["n_views"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return 1024, 4


def closeup_views(st: State):
    """T3 close-ups (>= 0.2.0: 4 views at 1024 px: front, top, front-left / front-right obliques; 0.1.0: front + top at 768 px)."""
    o = st.o
    size, n = getattr(st, "close_size", SIZE), getattr(st, "close_n", 2)
    if getattr(st, "_close_built", None) == (size, n, len(st.receipts)):
        return
    c = 0.5 * (o.lo + o.hi)
    dist = 1.08 * 0.5 * np.linalg.norm(o.hi - o.lo) / np.sin(np.deg2rad(20))
    f = _front((st.plan or {}).get("front"))
    up = np.array([0, 0, 1.0])

    def dirv(az, el):
        r = _rz(np.deg2rad(az)) @ f
        return np.cos(np.deg2rad(el)) * r + np.sin(np.deg2rad(el)) * up
    spec = [("front", dirv(0, 12), up), ("top", up, -f), ("front_left", dirv(45, 25), up), ("front_right", dirv(-45, 25), up)][:n]
    cams = [(name, GR.look_at(c + dist * d, c, u, 40.0, size, size)) for name, d, u in spec]
    col = o.rgb.copy()
    for i, p in enumerate(st.parts):
        m = st.labels == p["label"]
        col[m] = 0.45 * col[m] + 0.55 * W.pal(i)
    with tick(st, "closeup_render"):
        r = GR.render(o.asset, [cm for _, cm in cams], colors=col)
    for k, (name, _) in enumerate(cams):
        img = Image.fromarray(np.uint8(255 * np.clip(r["rgb"][k], 0, 1)))
        d = ImageDraw.Draw(img)
        for g in range(0, size + 1, 128):
            d.line([(g, 0), (g, size)], fill=(255, 255, 255), width=1)
            d.line([(0, g), (size, g)], fill=(255, 255, 255), width=1)
            d.text((g + 2, 2), str(g), fill=(255, 255, 0))
            d.text((2, g + 2), str(g), fill=(255, 255, 0))
        d.text((size // 2 - 40, size - 14), f"view {k}: {name.replace('_', '-')}", fill=(255, 255, 0))
        p = st.odir / f"close_{k}_{name}.png"
        img.save(p)
        st.images[f"closeup_{name}"] = p
    st.cams = cams
    st._close_built = (size, n, len(st.receipts))


VIEW_BUILDERS = {"closeup_front": closeup_views, "closeup_top": closeup_views, "closeup_front_left": closeup_views,
                 "closeup_front_right": closeup_views,
                 "labels": ensure_check, "labels_render": ensure_check, "motion": ensure_check}


# -------------------------------------------------------------------------------------------------- prompts
def _r3(x):
    if isinstance(x, float):
        return round(x, 3)
    if isinstance(x, dict):
        return {k: _r3(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_r3(v) for v in x]
    return x


def _js(x, compact):
    """Cards with "compact": true get JSON without indentation and floats at 3 decimals (same content, fewer tokens)."""
    return json.dumps(_r3(x), separators=(",", ":")) if compact else json.dumps(x, indent=1)


def _review_fields(card, st: State):
    f, f2 = st.facts0 or {}, st.facts2 or {}
    cp = bool(card.get("compact"))
    last = ("This is the last review: if you revise, the revised plan is executed and used without another look."
            if st.uses.get("revise_plan", 0) + 1 >= card.get("max_uses_review", card.get("max_uses", 1)) else
            "If you revise, the program executes the revised plan and you may get one more look.")
    return dict(bbox_min=f["bbox_min"], bbox_max=f["bbox_max"], diag=f["diag"], candidates_full=f["candidates"],
                plan_full=_js(st.plan, cp), parts_full=_js(f2.get("parts", []), cp), checklist_full=json.dumps(f2.get("checklist", [])),
                uncovered_full=_js(f2.get("uncovered_candidates", []), cp), plan_spec=PLAN_SPEC, last=last)


def _closeup_fields(st: State):
    have = "\n".join(f"  - {p['name']} ({(p.get('joint') or {}).get('type')})" for p in st.parts) or "  (none)"
    return dict(category=(st.plan or {}).get("object", "object"), have=have, front=(st.plan or {}).get("front") or "?",
                front_t3=(st.plan or {}).get("front") or "unknown", size=getattr(st, "close_size", SIZE),
                joints=SPEC_JOINTS, joints_full=PLAN_SPEC.split("## Joint templates")[1])


def prompt_for(skill, card, st: State):
    T = string.Template(card["prompt"])
    f = st.facts0 or {}
    if skill == "whole_plan":
        cand = "\n".join(l for l in f["candidates"].splitlines()[1:16])
        return T.safe_substitute(n=f["n_gaussians"], bbox_min=f["bbox_min"], bbox_max=f["bbox_max"], diag=f["diag"],
                                 gaps=json.dumps(f["gaps"]), groups=json.dumps(f["repeat_groups"]), candidates=cand, spec=SPEC,
                                 candidates_full=f["candidates"], plan_spec=PLAN_SPECS[card.get("plan_spec", "v1")])
    if skill == "review_closeup":
        return T.safe_substitute(**_review_fields(card, st), **_closeup_fields(st))
    if skill == "revise_plan" and card.get("compact"):
        return T.safe_substitute(**_review_fields(card, st))
    if skill == "revise_plan":
        compact = {p["name"]: {k: p[k] for k in ("item", "parent", "mask", "split", "joint") if k in p} for p in (st.plan or {}).get("parts", [])}
        rc = st.receipts[-1]
        rc_c = {"parts": rc["parts"], "failed": rc["failed"], "checklist": rc["checklist"], "uncovered": rc["uncovered"]}
        f2 = st.facts2 or {}
        last = ("This is the last review: if you revise, the revised plan is executed and used without another look."
                if st.uses.get("revise_plan", 0) + 1 >= card.get("max_uses", 1) else
                "If you revise, the program executes the revised plan and you may get one more look.")
        return T.safe_substitute(bbox_min=f["bbox_min"], bbox_max=f["bbox_max"], plan=json.dumps(compact, separators=(",", ":")),
                                 receipt=json.dumps(rc_c, separators=(",", ":")), spec=SPEC,
                                 diag=f["diag"], candidates_full=f["candidates"], plan_full=json.dumps(st.plan, indent=1),
                                 parts_full=json.dumps(f2.get("parts", []), indent=1), checklist_full=json.dumps(f2.get("checklist", [])),
                                 uncovered_full=json.dumps(f2.get("uncovered_candidates", [])), plan_spec=PLAN_SPEC, last=last)
    if skill == "closeup_outline":
        have = "\n".join(f"  - {p['name']} ({(p.get('joint') or {}).get('type')})" for p in st.parts) or "  (none)"
        return T.safe_substitute(category=(st.plan or {}).get("object", "object"), have=have, front=(st.plan or {}).get("front") or "?",
                                 front_t3=(st.plan or {}).get("front") or "unknown", size=getattr(st, "close_size", SIZE),
                                 joints=SPEC_JOINTS, joints_full=PLAN_SPEC.split("## Joint templates")[1])
    raise KeyError(skill)


# -------------------------------------------------------------------------------------------------- executors
def _execute_checked(st: State, skill, tag):
    try:
        st.rebuild()
        err = None
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"[:300]
    if err is None:
        mark_check(st, tag)
    return err


def note_statements(st: State, params):
    """lift_off: keep the planner's own words (plan notes, review reason, revised notes) for skills that act on what it said."""
    if not isinstance(params, dict):
        return
    for t in (params.get("notes"), params.get("reason"), (params.get("plan") or {}).get("notes") if isinstance(params.get("plan"), dict) else None):
        if isinstance(t, str) and t.strip() and t not in st.statements:
            st.statements.append(t)


def run_whole_plan(st: State, params):
    note_statements(st, params)
    st.plan = params
    err = _execute_checked(st, "whole_plan", "s1")
    if err:
        st.plan = None
        st.rebuild()
    return st.receipt("whole_plan", {"error": err})


def run_revise_plan(st: State, params):
    note_statements(st, params)
    if "decision" in params:          # >= 0.2.0: template review (accept, or a COMPLETE revised plan)
        return _run_review(st, params)
    old = json.loads(json.dumps(st.plan))
    rows = {p["name"]: p for p in st.plan["parts"]}
    applied = []
    for ch in params.get("changes", []):
        if ch.get("name") in rows:
            for k in ("mask", "joint", "parent", "split"):
                if k in ch:
                    rows[ch["name"]][k] = ch[k]
            st.overrides.pop(ch["name"], None)
            applied.append(("change", ch["name"]))
    for nm in params.get("remove", []):
        if nm in rows:
            st.plan["parts"] = [p for p in st.plan["parts"] if p["name"] != nm]
            applied.append(("remove", nm))
    for a in params.get("add", []):
        st.plan["parts"].append(a)
        applied.append(("add", a.get("name")))
    err = _execute_checked(st, "revise_plan", f"s{len(st.receipts) + 1}")
    if err:
        st.plan = old
        st.rebuild()
    return st.receipt("revise_plan", {"applied": applied, "error": err})


def _run_review(st: State, params):
    plan = params.get("plan")
    if params.get("decision") != "revise" or not isinstance(plan, dict) or not plan.get("parts"):
        return st.receipt("revise_plan", {"applied": [], "decision": "accept", "error": None})
    old = json.loads(json.dumps(st.plan))
    before = {p["name"]: json.dumps(p, sort_keys=True) for p in old.get("parts", [])}
    st.plan = plan
    for p in plan["parts"]:            # a joint override survives only when its plan row is unchanged
        if before.get(p.get("name")) != json.dumps(p, sort_keys=True):
            st.overrides.pop(p.get("name"), None)
    err = _execute_checked(st, "revise_plan", f"s{len(st.receipts) + 1}")
    if err:
        st.plan = old
        st.rebuild()
        mark_check(st, f"s{len(st.receipts) + 1}r")
    applied = [("revise", n) for n in sorted(set(before) | {p.get("name") for p in plan["parts"]})
               if before.get(n) != next((json.dumps(p, sort_keys=True) for p in plan["parts"] if p.get("name") == n), None)]
    return st.receipt("revise_plan", {"applied": applied, "decision": "revise", "error": err})


LIFT_DEFAULTS = {"dilate_px": 4.0, "sigma_px": 30.0, "min_votes": 2, "seed_min": 0.05, "seed_ratio": 1.5, "depth_pad": 0.5,
                 "depth_pad_min": 0.01, "min_pts": 6, "take_from": "base_or_parent",
                 "small_margin_px": 1.0, "small_band_px": 10.0, "small_min_pts": 15}


def lift_cfg(st):
    return {**LIFT_DEFAULTS, **{k: v for k, v in (st.cur_exec or {}).items() if k in LIFT_DEFAULTS}}


def _small_votes(cam, poly, P, dtol, margin, band):
    """GR.polygon_votes with the same vote rules (inside >= margin px, outside margin..band px, surface gate), every pixel,
    but only over the outline's bounding box grown by band: a tiny outline costs a few hundred pixels instead of a
    full-image signed-distance pass."""
    poly = np.asarray(poly, float)
    u0, v0 = np.floor(poly.min(0) - band).astype(int)
    u1, v1 = np.ceil(poly.max(0) + band).astype(int)
    u0, v0 = max(u0, 0), max(v0, 0)
    u1, v1 = min(u1, cam.width - 1), min(v1, cam.height - 1)
    if u1 < u0 or v1 < v0:
        return np.zeros(0, int), np.zeros(0), np.zeros(0)
    us, vs = np.meshgrid(np.arange(u0, u1 + 1), np.arange(v0, v1 + 1))
    uv = np.stack([us.ravel() + 0.5, vs.ravel() + 0.5], 1)
    sd = GR.polygon_signed_distance(poly, uv)
    acc = ({}, {})
    for (u, v), sv in zip(uv[sd >= -band], sd[sd >= -band]):
        if -margin < sv < margin:
            continue
        gi, w, _ = GR.composite_pixel(P, int(u), int(v))
        gi, w = GR.surface_gate(P, gi, w, dtol)
        tgt = acc[0] if sv >= margin else acc[1]
        for i, wv in zip(gi.tolist(), w.tolist()):
            tgt[i] = tgt.get(i, 0.0) + wv
    ids = np.array(sorted(set(acc[0]) | set(acc[1])), int)
    return ids, np.array([acc[0].get(i, 0.0) for i in ids]), np.array([acc[1].get(i, 0.0) for i in ids])


def _lift(o, cam, poly, P, dtol, cfg=None, info=None):
    c = cfg or LIFT_DEFAULTS
    ids, wi, wo, _ = GR.polygon_votes(o.asset, cam, poly, c["dilate_px"], c["sigma_px"], int(c["min_votes"]), P=P, depth_tol=dtol)
    seed = ids[(wi > c["seed_min"]) & (wi > c["seed_ratio"] * wo)]
    if len(seed) == 0 and c.get("small_margin_px") is not None:
        # tiny outline: a button drawn a few pixels wide has (almost) no pixel dilate_px inside its outline, so nothing
        # votes "inside" and the outline lifted to 0 Gaussians.  Only then: vote again with a 1 px margin on every pixel.  The
        # inside / outside ratio test is unchanged, so an outline on nothing in particular still lifts to nothing.
        # The outside ring is narrowed to small_band_px so the per-pixel vote stays cheaper than the normal lift.
        ids, wi, wo = _small_votes(cam, poly, P, dtol, float(c["small_margin_px"]), float(c["small_band_px"]))
        seed = ids[(wi > c["seed_min"]) & (wi > c["seed_ratio"] * wo)]
        if info is not None:
            info["small_retry"] = True
    m = np.zeros(o.n, bool)
    if len(seed) == 0:
        return m
    m[seed] = True
    uv, z = GR.project_points(cam, o.xyz)
    from matplotlib.path import Path as MP
    inside = MP(np.asarray(poly, float)).contains_points(uv)
    zs = z[seed]
    lo, hi = np.percentile(zs, 5), np.percentile(zs, 95)
    pad = max(c["depth_pad"] * (hi - lo), c["depth_pad_min"] * o.diag)
    return m | (inside & (z >= lo - pad) & (z <= hi + pad))


def run_closeup_outline(st: State, params):
    """Lift every outline, then rebuild ONCE.  Same ownership rule as
    before: a new part takes Gaussians from the base or its parent, earlier outlines in this call win."""
    o = st.o
    dtol = GR.default_depth_tol(o.asset)
    cfg = lift_cfg(st)
    Pc, added, skipped = {}, [], []
    labels = st.labels.copy()
    names = {p["name"]: p["label"] for p in st.parts}
    nxt = max([0] + list(names.values()) + [int(labels.max())]) + 1
    for q in params.get("new_parts", []):
        k = int(q.get("view", -1))
        if not (0 <= k < len(st.cams)) or len(q.get("polygon") or []) < 3:
            skipped.append({"name": q.get("name"), "why": "bad view / polygon"})
            continue
        cam = st.cams[k][1]
        with tick(st, "closeup_lift"):
            if k not in Pc:
                Pc[k] = GR.project(o.asset, cam)
            linfo = {}
            m = _lift(o, cam, q["polygon"], Pc[k], dtol, cfg, info=linfo)
        par = q.get("parent") or "base"
        allowed = (labels == 0) | ((labels == names[par]) if par in names else False)
        if cfg["take_from"] == "any":
            allowed = np.ones(o.n, bool)
        raw = m
        m = raw & allowed
        floor = max(cfg["min_pts"], cfg["small_min_pts"]) if linfo.get("small_retry") else cfg["min_pts"]
        if (m & o.vis).sum() < floor:
            ow = np.unique(labels[raw & o.vis], return_counts=True)
            skipped.append({"name": q.get("name"), "why": f"lift gave {int(m.sum())} Gaussians",
                            "outline_pts": int((raw & o.vis).sum()), "owners": {int(a): int(b) for a, b in zip(*ow)},
                            **({"small_retry": True} if linfo.get("small_retry") else {})})
            continue
        P, rest = o.xyz[m & o.vis], o.xyz[(~m) & o.vis]
        try:
            with tick(st, "closeup_joint"):
                jt = W.joint_from_template(q["joint"], P, rest, o)
                W.sense_check(jt, P, W.Occupancy(rest, 0.012 * o.diag), o,
                              fixed_sign=bool(q["joint"].get("fixed_sign")) or q["joint"].get("template") == "press", rest=rest)
        except Exception as e:  # noqa: BLE001
            skipped.append({"name": q.get("name"), "why": f"joint: {e!r}"[:160]})
            continue
        name = q["name"] if q["name"] not in names else f"{q['name']}_x{len(st.extras)}"
        items = [it.get("item") for it in (st.plan or {}).get("checklist", []) if it.get("item")]
        item = next((it for it in sorted(items, key=len, reverse=True) if it in name or name.split("_")[0] in it), None)
        st.extras.append({"name": name, "mask": m, "joint": jt, "parent": par, "item": item,    # item: credited to the checklist
                          "decl": q["joint"]})                                                   # decl: the planner's joint declaration (joint_alts)
        st.added_names.add(name)
        added.append(name)
        labels[m] = nxt
        names[name] = nxt
        nxt += 1
    if added:
        with tick(st, "closeup_rebuild"):
            st.rebuild()
    mark_check(st, f"s{len(st.receipts) + 1}")
    return st.receipt("closeup_outline", {"added": added, "skipped": skipped})


def run_review_closeup(st: State, params):
    """One call = template review (accept / complete revised plan) + close-up outlines of missed parts.  The review is applied
    first; the outlines (drawn on the pre-review close-ups) are then lifted against the reviewed labels."""
    note_statements(st, params)
    r1 = _run_review(st, {"decision": params.get("decision"), "reason": params.get("reason"), "plan": params.get("plan")})
    r2 = run_closeup_outline(st, {"new_parts": params.get("new_parts") or []})
    return dict(r2, applied=r1.get("applied"), decision=r1.get("decision"), error=r1.get("error"))


def write_evidence(st: State, od):
    """evidence3d skill at export: readings + judgements of every final part -> <object dir>/evidence3d.json."""
    if "evidence3d" not in st.exec_all or not st.parts:
        return None
    with tick(st, "evidence3d"):
        cfg = st.exec_all.get("evidence3d") or {}
        ev = st.evidence(st.parts)
        out = {p["name"]: {"verdict": E3.verdicts(ev.get(p["name"], {}), p["joint"], cfg), "judgement": E3.judge(ev.get(p["name"], {}), p["joint"], cfg),
                           "readings": ev.get(p["name"], {})} for p in st.parts}
    (Path(od) / "evidence3d.json").write_text(json.dumps(out, indent=1))
    return out


CHAIN_BY_NAME = __import__("os").environ.get("ARISE_CHAIN_BY_NAME", "0") == "1"   # test only: rows named / itemised "caster" count as declared


def chain_rows(st: State):
    """Plan rows the planner marked as two-level parts ("chain"), with the names of their pieces that exist now."""
    present = {p["name"] for p in st.parts}
    out = []
    for r in (st.plan or {}).get("parts", []):
        tpl = r.get("chain")
        if not tpl and CHAIN_BY_NAME and "caster" in f"{r.get('name', '')} {r.get('item', '')}".lower():
            tpl = "caster"
        if not tpl:
            continue
        k = (r.get("split") or {}).get("k")
        names = [f"{r['name']}_{i}" for i in range(1, int(k) + 1)] if k else [r["name"]]
        out.append({"row": r["name"], "template": tpl, "pieces": [n for n in names if n in present]})
    return out


def run_split_chain(st: State, params):
    """Split every piece of one plan row into parent + child (chain_split.py).  A piece that cannot be cut stays as it was."""
    row = next((r for r in chain_rows(st) if r["row"] == params.get("row")), None)
    tpl = params.get("template") or (row or {}).get("template")
    if row is None or tpl != "caster":
        return st.receipt("split_chain", {"row": params.get("row"), "split": [], "added": [],
                                          "refused": [{"name": params.get("row"), "why": "no such chain row" if row is None else f"unknown template {tpl!r}"}]})
    for n in row["pieces"]:
        st.chains[n] = tpl
    st.rebuild()
    rep = {r["part"]: r for r in st.chain_report}
    done = [n for n in row["pieces"] if rep.get(n, {}).get("split")]
    refused = [{"name": n, "why": rep.get(n, {}).get("why", "part too small")} for n in row["pieces"] if n not in done]
    for n in row["pieces"]:
        if n not in done:
            st.chains.pop(n, None)          # an uncut piece was left unchanged by the rebuild
    mark_check(st, f"s{len(st.receipts) + 1}")
    return st.receipt("split_chain", {"row": row["row"], "split": done, "refused": refused,
                                      "added": [rep[n]["connector"] for n in done]})


def run_stem_joint(st: State, params):
    """Repair of a joint the evidence failed (stem_spin): a part carried by a column gets a cylindrical joint (evidence3d.cylindrical)."""
    p = next((x for x in st.parts if x["name"] == params.get("part")), None)
    if p is None:
        return st.receipt("stem_joint", {"part": params.get("part"), "applied": False, "why": "no such part"})
    ev = st.evidence([p]).get(p["name"], {})
    jt, why = E3.cylindrical(p["joint"], ev, st.o.diag, st.exec_all.get("evidence3d") or {})
    if jt is None:
        return st.receipt("stem_joint", {"part": p["name"], "applied": False, "why": why})
    st.overrides[p["name"]] = jt
    st.rebuild()
    mark_check(st, f"s{len(st.receipts) + 1}")
    return st.receipt("stem_joint", {"part": p["name"], "applied": True, "why": ""})


def run_split_pieces(st: State, params):
    """Repair of a part the evidence failed (twin_press): the press part is cut into its two side-by-side pieces, one press joint
    each (piece_split.py).  A part that cannot be cut stays unchanged and the receipt says why."""
    name = params.get("part")
    if name not in {x["name"] for x in st.parts}:
        return st.receipt("split_pieces", {"part": name, "applied": False, "why": "no such part"})
    st.splits.add(name)
    st.rebuild()
    rep = next((r for r in st.split_report if r["part"] == name), {})
    if not rep.get("split"):
        st.splits.discard(name)
        st.rebuild()
        return st.receipt("split_pieces", {"part": name, "applied": False, "why": rep.get("why", "part not found after rebuild")})
    mark_check(st, f"s{len(st.receipts) + 1}")
    return st.receipt("split_pieces", {"part": name, "applied": True, "why": "", "added": [rep["new"]], "shares": rep.get("shares")})


def run_lift_off(st: State, params=None):
    """lift_off skill (lift_off.py): a hinged part the planner itself said lifts off (a loose / removable / lift-off lid) and that
    the 3D check confirms (on top of the object, free to move straight up, resting on the body) gets a slide straight up.  The
    new joint is kept in st.jalt (re-applied at every rebuild).  A part the check refuses stays unchanged; the receipt says why."""
    import lift_off as LO
    o = st.o
    texts = list(st.statements) + [(st.plan or {}).get("notes")]
    only = (params or {}).get("part")
    parts = [p for p in st.parts if only in (None, p["name"])]
    with tick(st, "lift_off"):
        cand = [p for p in parts if (p.get("joint") or {}).get("type") == "revolute"
                and LO.statement(p["name"], texts, [q["name"] for q in st.parts])]
        ev = st.evidence(cand) if cand else {}
        res = LO.propose(cand, texts, lambda n: o.xyz[(st.labels == next(q["label"] for q in st.parts if q["name"] == n)) & o.vis],
                         o.lo, o.hi, o.diag, lambda n: ev.get(n, {}), st.exec_all.get("lift_off") or {})
    done = []
    for r in res:
        if r["applied"]:
            st.jalt[r["part"]] = r["joint"]
            done.append(r["part"])
    if done:
        st.rebuild()
        mark_check(st, f"s{len(st.receipts) + 1}")
    return st.receipt("lift_off", {"applied": bool(done), "parts": done,
                                   "report": [{k: r[k] for k in ("part", "applied", "why", "statement")} for r in res],
                                   "why": "" if done else ("no part the planner said lifts off" if not res else "; ".join(f"{r['part']}: {r['why']}" for r in res))})


RUN = {"whole_plan": run_whole_plan, "revise_plan": run_revise_plan, "closeup_outline": run_closeup_outline,
       "review_closeup": run_review_closeup, "split_chain": run_split_chain,
       "stem_joint": run_stem_joint, "split_pieces": run_split_pieces, "lift_off": run_lift_off}


def applicable(skill, card, st: State):
    if card.get("kind") == "script_skill":
        return False, "script skill: runs from the repair queue, not as a planner step"
    if st.uses.get(skill, 0) >= card.get("max_uses", 1):
        return False, "already used"
    a = card["applicable"]
    if a == "no_structure":
        return (st.plan is None, "structure exists" if st.plan is not None else "")
    if st.plan is None:
        return False, "no structure yet"
    if a == "has_movable" and not st.parts:
        return False, "no movable part"
    return True, ""
