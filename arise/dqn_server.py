"""DQN Curator server.

Q_theta(s, d_a): the frozen Qwen3.5-0.8B + LoRA encoder (card_embed.embed: mean of the last hidden layer) encodes the state text s
and the skill description d_a separately; the action-value head scores [E(s) | E(d_a) | numeric 3D evidence of the card].  A card
is scored from its description, so new skills need no new output unit.

    python dqn_server.py HEAD_DIR PORT        # POST /q {"state": str, "cards": [{"text": str, "num": [..] | null}]} -> {"q": [..]}
"""
import hashlib
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
N_NUM = 138          # length of joint_alts.features
SD_FLOOR = 1e-2
Z_CLIP = 8.0


def _h(t):
    return hashlib.sha1(t.encode()).hexdigest()


class Enc:
    """Text features with an in-memory cache (the encoder is frozen, so a text's feature never changes)."""

    def __init__(self):
        self.c = {}

    def get(self, texts):
        miss = sorted({t for t in texts if _h(t) not in self.c})
        if miss:
            import card_embed as CE
            for t, e in zip(miss, CE.embed(miss)):
                self.c[_h(t)] = np.asarray(e, np.float32)
        return np.stack([self.c[_h(t)] for t in texts])


def num_vec(x):
    if x is None:
        return np.concatenate([np.zeros(N_NUM, np.float32), [0.0]]).astype(np.float32)
    a = np.asarray(list(x)[:N_NUM] + [np.nan] * max(0, N_NUM - len(x)), np.float32)
    return np.concatenate([np.nan_to_num(np.clip(a, -50, 50)), [1.0]]).astype(np.float32)


def build_net(torch, dim):
    nn = torch.nn
    return nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 1))


def featurize(enc, state, cards):
    E_s = enc.get([state])
    E_c = enc.get([c["text"] for c in cards])
    N = np.stack([num_vec(c.get("num")) for c in cards])
    return np.concatenate([np.repeat(E_s, len(cards), 0), E_c, N], 1)


def serve(head_dir, port):
    import torch
    ck = torch.load(Path(head_dir) / "head.pt", weights_only=False)
    net = build_net(torch, ck["dim"])
    net.load_state_dict(ck["net"])
    net.eval()
    sd = torch.where(ck["sd"] < SD_FLOOR, torch.ones_like(ck["sd"]), ck["sd"])
    enc = Enc()
    lock = threading.Lock()

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                x = ((torch.tensor(featurize(enc, body["state"], body["cards"])) - ck["mu"]) / sd).clamp(-Z_CLIP, Z_CLIP)
                with torch.no_grad():
                    q = net(x).squeeze(-1).tolist()
            data = json.dumps({"q": q}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass
    print("DQN Curator serving", head_dir, "on", port, flush=True)
    ThreadingHTTPServer(("127.0.0.1", int(port)), H).serve_forever()


if __name__ == "__main__":
    serve(sys.argv[1], sys.argv[2])
