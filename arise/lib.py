"""Shared pieces of the loop: model calls, image shrinking, the per-object budget guard, card / registry binding.

Budget: Opus calls, tokens AND cost per object at most half of what a free-form Opus agent without skills spends on the same
objects (10.01 calls, 146,310 tokens, 6,337 output tokens, $0.2511 per object).  Prices: $4 / M input, $20 / M output.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
MODEL = os.environ.get("ARISE_MODEL", "claude-opus-5-5")
PRICE_IN, PRICE_OUT = 4e-6, 20e-6
FREE_PER_OBJECT = {"calls": 10.01, "tokens": 146310.0, "out_tokens": 6336.6, "cost": 0.2511}
CAPS = {k: v / 2 for k, v in FREE_PER_OBJECT.items()}
# The rule is batch-level (half of the same batch's free inference).  CAPS stay the per-object TARGET (reported as within_caps);
# the hard per-object guard used to admit a skill is CAPS x ARISE_CAP_SLACK (default 1.0 = the old behaviour).
CAP_SLACK = float(os.environ.get("ARISE_CAP_SLACK", "1.0"))
SYSTEM = ("You are an expert in 3D articulated-object understanding. You read rendered views of a static 3D Gaussian Splatting "
          "object and answer only with the requested JSON, concisely.")


# ------------------------------------------------------------------------------------------------ images
def shrink(path: Path, max_side: int) -> bytes:
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, "PNG", optimize=True)
        return buf.getvalue()


def image_tokens(path: Path, max_side: int) -> int:
    with Image.open(path) as im:
        w, h = im.size
    s = min(1.0, max_side / max(w, h))
    return int(w * s * h * s / 750) + 1


# ------------------------------------------------------------------------------------------------ model call
def call(text, images, schema, cwd: Path, purpose: str, effort="medium", max_side=1000, system=SYSTEM):
    """One headless Opus call: no tools, images inline, --json-schema, prompt caching off.  Returns (structured output, record)."""
    content = [{"type": "text", "text": text}]
    for p in images:
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                     "data": base64.b64encode(shrink(Path(p), max_side)).decode()}})
    msg = json.dumps({"type": "user", "message": {"role": "user", "content": content}})
    cmd = [shutil.which("claude") or "claude", "-p", "--input-format", "stream-json", "--output-format",
           "stream-json", "--verbose", "--model", MODEL, "--effort", effort, "--system-prompt", system, "--tools", "",
           "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}', "--no-session-persistence", "--setting-sources", "",
           "--disable-slash-commands", "--max-turns", "3", "--json-schema", json.dumps(schema)]
    env = dict(os.environ, DISABLE_PROMPT_CACHING="1")
    t0 = time.time()
    p = subprocess.run(cmd, input=msg, capture_output=True, text=True, cwd=cwd, timeout=1200, env=env)
    res = None
    for line in p.stdout.splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if d.get("type") == "result":
            res = d
    if res is None or res.get("is_error"):
        raise RuntimeError(f"{purpose}: claude failed rc {p.returncode}: {(p.stderr or '')[-600:]} {json.dumps(res or {})[-600:]}")
    u = res.get("usage") or {}
    rec = {"purpose": purpose, "effort": effort, "max_side": max_side, "wall_s": round(time.time() - t0, 1),
           "num_turns": res.get("num_turns"), "cost_usd": float(res.get("total_cost_usd") or 0.0),
           "input_tokens": int(u.get("input_tokens") or 0) + int(u.get("cache_creation_input_tokens") or 0) + int(u.get("cache_read_input_tokens") or 0),
           "output_tokens": int(u.get("output_tokens") or 0), "n_images": len(images), "prompt_chars": len(text)}
    rec["total_tokens"] = rec["input_tokens"] + rec["output_tokens"]
    return res.get("structured_output"), rec


class Session:
    """One headless Opus session per object: every planner call is the next user turn of the same conversation.
    Turn k reads turns < k from the prompt cache (5-minute tier: FORCE_PROMPT_CACHING_5M, writes $5/M instead of $8/M for the
    1-hour tier), so a later prompt can refer to the earlier images and answers instead of repeating them.  One process, one
    --json-schema: the union of the planner cards' schemas with nothing required (each turn's prompt names its fields).
    Usage per turn comes from the turn's result event; total_cost_usd is cumulative, so a turn's cost is the difference."""

    def __init__(self, cwd: Path, schema, effort="medium", system=SYSTEM, turn_timeout=1200):
        cmd = [shutil.which("claude") or "claude", "-p", "--input-format", "stream-json", "--output-format",
               "stream-json", "--verbose", "--model", MODEL, "--effort", effort, "--system-prompt", system, "--tools", "",
               "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}', "--no-session-persistence", "--setting-sources", "",
               "--disable-slash-commands", "--max-turns", "40", "--json-schema", json.dumps(schema)]
        env = {k: v for k, v in os.environ.items() if k != "DISABLE_PROMPT_CACHING"}
        env["FORCE_PROMPT_CACHING_5M"] = "1"
        self.effort, self.timeout, self.cost, self.k = effort, turn_timeout, 0.0, 0
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
                                  cwd=cwd, env=env)

    def send(self, text, images, purpose: str, max_side=1000):
        import threading
        content = [{"type": "text", "text": text}]
        for q in images:
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                         "data": base64.b64encode(shrink(Path(q), max_side)).decode()}})
        t0 = time.time()
        timer = threading.Timer(self.timeout, self.p.kill)
        timer.start()
        try:
            self.p.stdin.write(json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n")
            self.p.stdin.flush()
            res = None
            while res is None:
                line = self.p.stdout.readline()
                if not line:
                    raise RuntimeError(f"{purpose}: session ended: {(self.p.stderr.read() or '')[-600:]}")
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if d.get("type") == "result":
                    res = d
        finally:
            timer.cancel()
        if res.get("is_error"):
            raise RuntimeError(f"{purpose}: claude turn failed: {json.dumps(res)[-600:]}")
        total = float(res.get("total_cost_usd") or 0.0)
        u = res.get("usage") or {}
        self.k += 1
        rec = {"purpose": purpose, "effort": self.effort, "max_side": max_side, "wall_s": round(time.time() - t0, 1), "session_turn": self.k,
               "num_turns": res.get("num_turns"), "cost_usd": round(total - self.cost, 6),
               "input_tokens": int(u.get("input_tokens") or 0) + int(u.get("cache_creation_input_tokens") or 0) + int(u.get("cache_read_input_tokens") or 0),
               "uncached_input_tokens": int(u.get("input_tokens") or 0), "cache_write_tokens": int(u.get("cache_creation_input_tokens") or 0),
               "cache_read_tokens": int(u.get("cache_read_input_tokens") or 0),
               "output_tokens": int(u.get("output_tokens") or 0), "n_images": len(images), "prompt_chars": len(text)}
        rec["total_tokens"] = rec["input_tokens"] + rec["output_tokens"]
        self.cost = total
        return res.get("structured_output"), rec

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=30)
        except Exception:  # noqa: BLE001
            self.p.kill()


def union_schema(cards):
    props = {}
    for c in cards.values():
        props.update((c.get("param_schema") or {}).get("properties", {}))
    return {"type": "object", "properties": props, "required": []}


# ------------------------------------------------------------------------------------------------ budget
class Budget:
    """Per-object ledger of the COUNTED calls (planner calls of skills).  Curator calls are kept apart and never counted."""

    def __init__(self, caps=None):
        self.caps = dict(caps or CAPS)
        self.used = {"calls": 0, "tokens": 0, "out_tokens": 0, "cost": 0.0}
        self.curator = {"calls": 0, "tokens": 0, "out_tokens": 0, "cost": 0.0}

    def remaining(self):
        return {k: round(self.caps[k] * CAP_SLACK - self.used[k], 4) for k in self.caps}

    def fits(self, est):
        """est = {input_tokens, output_tokens} of the next counted call; True when all four caps hold after it."""
        cost = est["input_tokens"] * PRICE_IN + est["output_tokens"] * PRICE_OUT
        after = {"calls": self.used["calls"] + 1, "tokens": self.used["tokens"] + est["input_tokens"] + est["output_tokens"],
                 "out_tokens": self.used["out_tokens"] + est["output_tokens"], "cost": self.used["cost"] + cost}
        bad = [k for k in self.caps if after[k] > self.caps[k] * CAP_SLACK + 1e-9]
        return not bad, bad

    def charge(self, rec, curator=False):
        t = self.curator if curator else self.used
        t["calls"] += 1
        t["tokens"] += rec["total_tokens"]
        t["out_tokens"] += rec["output_tokens"]
        t["cost"] += rec["cost_usd"]


# ------------------------------------------------------------------------------------------------ cards / registry
def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def card_files(skill: str):
    d = HERE / "skills" / skill
    return [d / "card.json", d / "prompt.md"]


def card_sha(skill: str) -> str:
    h = hashlib.sha256()
    for p in card_files(skill):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def registry_rows():
    p = HERE / "registry.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def load_library():
    """Active skills: library.json {skill: version}; every card must have a registry row with its exact card sha (else refused)."""
    lib = json.loads((HERE / os.environ.get("ARISE_LIBRARY", "library.json")).read_text())
    rows = registry_rows()
    out = {}
    for skill, ver in lib["skills"].items():
        card = json.loads((HERE / "skills" / skill / "card.json").read_text())
        if card["version"] != ver:
            raise SystemExit(f"{skill}: library wants v{ver}, card is v{card['version']}")
        s = card_sha(skill)
        if not any(r["skill"] == skill and r["version"] == ver and r["card_sha"] == s for r in rows):
            raise SystemExit(f"{skill}@{ver}: no registry row with card sha {s} (the card was changed after its release)")
        card["prompt"] = (HERE / "skills" / skill / "prompt.md").read_text()
        card["card_sha"] = s
        out[skill] = card
    return out
