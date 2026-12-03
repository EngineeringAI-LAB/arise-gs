# ARISE-GS

Code and weights for **Articulating Static Splats: Skill-Evolving Agents for Parameterized 3DGS via Replay-based Policy Improvement**.

[![arXiv](https://img.shields.io/badge/arXiv-2612.03233-b31b1b.svg)](https://arxiv.org/abs/2612.03233)
[![Project page](https://img.shields.io/badge/Project-page-blue.svg)](https://engineeringai-lab.github.io/arise-gs/)

**[Project page](https://engineeringai-lab.github.io/arise-gs/)** · **[arXiv](https://arxiv.org/abs/2612.03233)** · **[Paper (PDF)](https://arxiv.org/pdf/2612.03233)** · **[Citation](#citation)**

ARISE-GS takes one static, closed-state 3D Gaussian Splatting (3DGS) object and returns a Parameterized 3DGS: every input
Gaussian is assigned to a part, and every movable part gets a parent and a joint (type, axis, pivot, limits). The original
Gaussians are kept unchanged.

![examples](examples/tv_stand/preview.png)

## How it works

A recovery runs as Plan → Curator → Executor → Receipt:

1. **Planner** (an LLM, Claude Opus) writes a part / joint plan from rendered views (`whole_plan`), then checks it on close-up
   views (`review_closeup`). These are the only two model calls per object.
2. **Executor** turns the plan into part masks and joints on the Gaussians and measures native-3D evidence for every part
   (contact, separability, motion clearance; `evidence3d.py`).
3. **Curator** decides every later step. It is a description-conditioned DQN: for each eligible skill card it scores
   Q(s, d_a) from the state text, the skill description and the card's numeric 3D evidence, and executes the best card or the
   no-op. It decides the review operations, the two-level part splits, the evidence repairs, the joint skills and the late
   repairs. The text encoder is Qwen3.5-0.8B with a LoRA adapter (`weights/encoder/`); the Q head is in `weights/dqn_head/`.
4. Each step writes a **receipt** that the next decision reads.

The skill library (`arise/skills/`, 14 skills) is the final library of the paper.

## Installation

Two Python environments are used: the main one (geometry, rendering) and one for the DQN Curator server, whose text
encoder (Qwen3.5) needs a recent `transformers`. One environment works if it satisfies both files.

```bash
# main environment (Python 3.10, CUDA 12.8 tested)
pip install -r requirements-main.txt
pip install git+https://github.com/graphdeco-inria/diff-gaussian-rasterization   # the 3DGS rasterizer

# encoder environment
pip install -r requirements-encoder.txt
```

The planner is called through the [Claude Code](https://docs.claude.com/en/docs/claude-code) CLI (`claude -p`), so `claude`
must be on `PATH` and logged in (or `ANTHROPIC_API_KEY` set). The model is `claude-opus-5-5`; set `ARISE_MODEL` to change it.
The Qwen3.5-0.8B base model is downloaded from Hugging Face on first use.

Tell the scripts which interpreters and GPU to use:

```bash
export ARISE_PY=/path/to/main/env/bin/python
export ARISE_ENC_PY=/path/to/encoder/env/bin/python
export ARISE_GPU=0
```

## Quick start: the examples

`examples/` holds five objects of ARISE-GS-500 with their 3DGS input (`gs.ply`, 65,536 Gaussians), the result of the paper's
run (`reference/`) and a rendering of it (`preview.png`: input | parts | parts moved along their joints). The example data
keep the licences of their source models (CC BY 4.0, Apache-2.0, or CC BY-NC 4.0 for `bookcase` and `tv_stand`); see
[examples/LICENSE.md](examples/LICENSE.md).

| Example | Source | Movable parts | Correct joints | Part mIoU |
|---|---|---|---|---|
| `bookcase` | ACD | 8 | 8 / 8 | 0.844 |
| `tv_stand` | Artiverse | 4 | 4 / 4 | 0.968 |
| `lidded_bin` | Artiverse | 3 | 3 / 3 | 0.846 |
| `coffee_table` | ArtVIP | 6 | 6 / 6 | 0.864 |
| `skateboard` | Artiverse | 4 | 4 / 4 | 0.989 |

Start the DQN Curator server (in a separate terminal, or in the background), then run the examples:

```bash
scripts/serve_dqn.sh              # DQN Curator with its text encoder, port 8822, ~2 GB GPU memory

scripts/run_examples.sh out/examples              # all five; or: scripts/run_examples.sh out/examples tv_stand skateboard
```

Results go to `out/examples/flat/<name>/` and renderings to `out/examples/preview/<name>.png`. The planner is an LLM, so a new
run can differ from `reference/`. Each example takes about 20–45 s and two planner calls (about 0.10 USD).

| | |
|---|---|
| ![bookcase](examples/bookcase/preview.png) | ![lidded_bin](examples/lidded_bin/preview.png) |
| ![coffee_table](examples/coffee_table/preview.png) | ![skateboard](examples/skateboard/preview.png) |

## Running on your own objects

Input: a 3DGS `.ply` in the standard Inria layout, closed state, z up.

```bash
# OBJECTS.json = {"objects": [{"id": "my_object", "asset": "/abs/path/gs.ply"}, ...]}
scripts/run.sh OBJECTS.json out/my_run 4          # 4 objects in parallel
python scripts/show_result.py /abs/path/gs.ply out/my_run/flat/my_object my_object.png
```

`scripts/make_objects.py` writes `OBJECTS.json` from an object-id list and a folder `ASSET_ROOT/<object_id>/gs.ply`.

Output per object:

- `flat/<id>/part_labels.npy`: int16 part label of every input Gaussian (0 = base).
- `flat/<id>/articulation.json`: per part `label`, `name`, `parent`, `joint` (`type` revolute / prismatic / continuous,
  `axis`, `origin`, `limits_predicted`).
- `objects/<id>/`: planner outputs (`params_*.json`), steps and receipts (`steps.jsonl`), Curator decisions with their Q values
  (`decisions.jsonl`), native-3D evidence, cost (`budget.json`) and timing (`result.json`).

## Data

- `data/arise_gs_500_objects.csv`: the 500 objects of ARISE-GS-500 (source, category, selection tier).
- `data/arise_gs_s100_objects.csv`: the 100-object subset used for the ablations.

## Layout

```
arise/                 method code
  loop.py              one recovery: planner calls, Curator, executor
  candidates.py        Curator decision points after the planner calls
  dqn_cur.py           DQN Curator client (state text, decisions);  dqn_server.py = Q head server
  card_embed.py        text encoder of the Curator (Qwen3.5-0.8B + LoRA)
  executors.py         plan -> parts / joints on the Gaussians, receipts
  evidence3d.py        native-3D evidence per part
  joint_alts.py        joint-skill cards (flip / snap / swap axis / spin / retype)
  skills/              skill cards and planner prompts (library.json = active versions, registry.jsonl = card hashes)
  gs_native_graph/     3DGS I/O and rendering
weights/               DQN Curator head, LoRA encoder
examples/              five example objects with reference results
data/                  ARISE-GS-500 and S100 object lists
scripts/               servers, run, examples, rendering
```

## License

The code (`arise/`, `scripts/`) and our trained weights (`weights/`: the LoRA adapter and the DQN head) are released under
the [MIT License](LICENSE). The Qwen3.5-0.8B base model is downloaded from Hugging Face and keeps its own licence. The example
data in `examples/` keep the licences of their source models, listed in [examples/LICENSE.md](examples/LICENSE.md); `bookcase`
and `tv_stand` are for non-commercial use only.

## Citation

```bibtex
@article{wu2026arisegs,
  title   = {Articulating Static Splats: Skill-Evolving Agents for Parameterized 3DGS via Replay-based Policy Improvement},
  author  = {Wu, Ruoyu and Wang, Beier and Wang, Zhongju and Wang, Junyan and Chen, Yawen and van den Hengel, Anton and Mo, Huadong and Sun, Zhenhong},
  journal = {arXiv preprint arXiv:2612.03233},
  year    = {2026}
}
```
