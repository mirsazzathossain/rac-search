# RAC: majority-vote RL for search agents, anchored at the reading turn

Label-free GRPO for a search agent on one 80 GB GPU. All results, logs and checkpoints are saved to your **private Hugging Face
dataset repo** (`<you>/evigate-runs`, the one that holds the November runs). Google Drive is not used.

## Colab

**Cell 1, setup.** Needs one Colab secret: `HF_TOKEN` with write access, notebook access on.
```python
import os
from google.colab import userdata
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
!git clone -q https://github.com/mirsazzathossain/rac-search.git /content/rac-search
%cd /content/rac-search
```

**Cell 2, GPU sessions only.**
```python
!pip -q install vllm peft
!pip -q uninstall -y torchaudio torchao
```

**Cell 3, in every A100 session:**
```python
!python -m rac next --setup closed
```
This works through the paper's runs in order. It saves and stops 11 h 15 min after the session started, before Colab's 12 h limit.
Start a new session and run the same cell: it continues the unfinished run. Open several sessions if you have the GPUs. A run that is
finished, or active in another session, is never started again. If a session is killed without saving, its run is picked up 90 minutes
after its last sign of life, from its last checkpoint (every 50 steps).

**One Wikipedia session, once the closed-corpus runs you need are done** (90 GB of free disk):
```python
!python -m rac evalwiki
```
It tests every finished run on the seven Search-R1 benchmarks with Wikipedia retrieval, without training. Checkpoints that were already
tested are skipped, so run it again whenever new runs have finished. The two runs that train on Wikipedia need `next --setup wiki`.

**Cell 4, release the GPU** when cell 3 has ended:
```python
from google.colab import runtime; runtime.unassign()
```

## A GPU server with Docker (one or more 80 GB GPUs per machine)

Needs an NVIDIA driver 580 or newer, the NVIDIA container toolkit, and about 80 GB of disk. Run this on every machine. The machines need no
connection to each other: the queue on Hugging Face gives each GPU a different run, and Colab sessions can work on it at the same time.
```bash
git clone https://github.com/mirsazzathossain/rac-search.git && cd rac-search
export HF_TOKEN=...             # write access
./docker/run.sh build           # before the GPU time starts, if the machine is reachable
./docker/run.sh fetch           # also before: downloads the model and the datasets
./docker/run.sh doctor          # must end with READY
./docker/run.sh start 10        # trains for 10 hours on every GPU, then saves and stops
./docker/run.sh logs            # follow it (Ctrl+C only leaves the log)
```
Give `start` about 30 minutes less than the time you have. An unfinished run is saved and continues anywhere, on this server or on Colab.

## Order of the runs (28 left after the five November runs)

1. Our method: anchor on reading only, search only, answer span only, reasoning only, voters by evidence set
2. Training on Wikipedia: vote and RAC
3. Remaining ablations and direct fixes
4. Other label-free methods: Intuitor, EMPO, OM-GRPO, Co-rewarding, SIOP
5. Sensitivity ($\beta$ = 0.01, 0.16; $\theta_c$ = 0.5, 1.0) and RAC to 600 steps
6. Other backbones: Qwen2.5-3B, Llama-3.2-3B (accept the Llama license on Hugging Face first)
7. Extra, only with `--stage 7`: finer grids, gold on the other backbones and on Wikipedia, seeds 2 and 3

How one run serves several tables:
- The main table is filled by `evalwiki`: trained on the closed multi-hop corpus, tested on the seven benchmarks. Say so in the paper.
- `vote_iv` is RAC with $\beta=0$. RAC with $\theta_c=1$ is also the exact-match ablation.
- `omgrpo` is also the answer-masking fix. `vote_akl` (KL on the answer span) serves the direct fixes and the coverage ablation, where it
  is compared with `vote_rkl`, because both use the plain vote.

Speed, with the same gradients: no attention mask (padding is on the right), activations are kept in as many layers as the GPU has room
for, and the untrained model is not evaluated again in every run (November's step 0 is used). The log line `[speed]` shows what was chosen.

`python -m rac plan` lists every run with its state and the estimated hours left. `--stage 1,2` limits `next` to some stages.

## Commands

| Command | What it does | Machine |
|---|---|---|
| `next` | the next runs of the plan until the session's time is up | A100 80 GB, High-RAM |
| `plan`, `status` | progress of every run; storage used | CPU |
| `train rac:1 [--setup wiki] [--beta 0.08] [--model 3b]` | one chosen run | A100 80 GB, High-RAM |
| `report` | curves, per-set LaTeX rows, stability, paired intervals, label-free stopping, signals | CPU |
| `excess` | excess reward of the vote at step 0 | A100 |
| `evalwiki` | every finished run on the seven Wikipedia benchmarks, no training | A100, High-RAM, 90 GB free disk |
| `swap` | searcher x reader swaps, with gold passages and matched search counts | A100 |
| `coverage` | labels at group sizes 6, 12, 24 | A100 |
| `samplevote base` | majority vote over 12 samples of the untrained agent | A100 |
| `judge [--setup wiki]` | LLM-judge accuracy of the saved answers (Qwen2.5-14B-Instruct) | A100 |
| `smoke` | the whole pipeline on a toy model, about 5 minutes | CPU |

All commands start with `python -m rac`.

## Which run fills which table

| Table | Runs or command |
|---|---|
| Excess at step 0 | `excess` |
| Main results (7 sets) | `evalwiki`, `samplevote base --setup wiki`; stage 2 for training on Wikipedia |
| Long training, signals, per set | November runs, stage 4, the 600-step run of stage 5, `report` |
| Placement of the anchor | `vote`, `vote_skl`, `vote_rkl`, `vote_kl` |
| Direct fixes | `omgrpo`, `vote_len`, `vote_copy`, `vote_akl`, `vote_ent`, `vote_emakl` |
| Model size and family | stage 6 |
| LLM judge | `judge --setup wiki` |
| Group size | `coverage` |
| Swaps | `swap` |
| Ablations | `vote_akl`, `rac_reason`, `rac_frozen`, `vote_rkl`, `rac_evidence`, `rac_soft`, `rac_klreward`, `vote_iv_rkl_t1` |
| Sensitivity | `vote_iv`, `vote_iv_rkl_b*`, `vote_iv_rkl_t*` |

## Baselines: what differs from the papers

All methods use the same agent, retriever, rollouts, learning rate and Dr. GRPO update, so only the training signal differs. State this
in the paper.

| Arm | Signal | Not reproduced |
|---|---|---|
| `intuitor` | self-certainty of the generated tokens, standardized in the group | their optimizer settings |
| `empo` | share of the group with the same answer | model-based clustering (we use token F1); entropy thresholds (no values published): only questions with no agreement are dropped |
| `omgrpo` | share of the group plus a format reward, answer span masked, KL weight 0.005 | the contrast-augmented extra answers (CAR) |
| `corewarding` | majority answer of an EMA teacher's rollouts (Co-rewarding-II), KL weight 0.001 | the EMA is taken over LoRA factors, not full weights |
| `siop` | turn-level gain in the likelihood of the rollout's own answer cluster | the entailment model (clustering and evidence reliability); one reference answer per cluster |

The direct fixes use fixed values that were not tuned: length floor 2 words, copy penalty 0.25, entropy weight 0.01 (`rac/config.py`).

## Same experiment as November

`train` reads the settings from the November run's `config.json` on Hugging Face and prints any that differ from the defaults, so new
runs use the same model, data, batch and learning rate. The loss and rewards were compared with the original `evigate.py` on a toy
model: `vote`, `gold`, `vote_kl` and `vote_iv` give the same weights up to rounding. The original file for `vote_iv_rkl` was not available, so that
arm follows its written definition in the 5 November draft.

## Layout

```
rac/__main__.py   commands              rac/rewards.py    votes, voters, rewards
rac/plan.py       runs and queue        rac/baselines.py  signals of the other methods
rac/config.py     defaults and arms     rac/tokens.py     search, reading and answer positions
rac/trainer.py    GRPO + KL anchor      rac/inference.py  swaps, votes, excess, judge
rac/agent.py      agent and vLLM        rac/report.py     tables
rac/data.py       closed corpus         rac/hub.py        Hugging Face storage
rac/wiki.py       Wikipedia setup       rac/retriever.py  E5 search
tests/            end-to-end and queue tests
```
