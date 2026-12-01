"""Text feature of a skill card for the Curator.

Frozen Qwen3.5-0.8B + the Curator's LoRA adapter, mean of the last hidden layer over the
card's tokens, 1024 numbers per text.  The DQN Curator server (dqn_server.py) calls embed() in its own process.

    python card_embed.py file TEXTS.json OUT.npy       # offline: embed a JSON list of strings
"""
import json
import os
import sys
from pathlib import Path

ENC = os.environ.get("ARISE_ENCODER", str(Path(__file__).resolve().parents[1] / "weights" / "encoder"))
# Maximum tokens per text: state texts run to about 480 tokens, cards to at most 115.
MAXLEN = int(os.environ.get("CARD_EMBED_MAXLEN", "1024"))
_M = {}


def _load():
    if not _M:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        run = json.loads((Path(ENC) / "run.json").read_text())
        tok = AutoTokenizer.from_pretrained(str(Path(ENC) / "tokenizer"))
        base = AutoModelForCausalLM.from_pretrained(run["base"], dtype=torch.bfloat16).to("cuda")
        m = PeftModel.from_pretrained(base, str(Path(ENC) / "adapter")).eval()
        _M.update(torch=torch, tok=tok, m=m)
    return _M


def embed(texts, bs=32):
    M = _load()
    torch, tok, m = M["torch"], M["tok"], M["m"]
    out = []
    tok.padding_side = "right"
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN).to("cuda")
        with torch.no_grad():
            h = m(**enc, output_hidden_states=True, use_cache=False, logits_to_keep=1).hidden_states[-1].float()
        msk = enc["attention_mask"].unsqueeze(-1).float()
        out += ((h * msk).sum(1) / msk.sum(1)).cpu().numpy().round(5).tolist()
    return out


if __name__ == "__main__":
    if sys.argv[1] == "file":
        import numpy as np
        t = json.loads(Path(sys.argv[2]).read_text())
        np.save(sys.argv[3], np.asarray(embed(t), np.float16))
        print("embedded", len(t))
