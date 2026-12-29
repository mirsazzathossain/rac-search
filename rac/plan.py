"""Every training run the paper needs, in the order they should be done, and the bookkeeping that keeps sessions from repeating or
sharing a run. `hours` are A100 estimates: 7B closed-corpus runs from the November logs, everything else guessed from them."""
import json, os, tempfile, time
from .config import ARMS, MODELS, ONLY, run_name, runs_dir

STALE = 90 * 60          # a run whose last sign of life is older than this belongs to a dead session and may be continued


def _e(stage, arm, seed=1, setup="closed", model="7b", steps=300, **cfg):
    base = {"closed": 12.0, "wiki": 15.0}[setup] * (0.6 if model == "3b" else 1.0)
    slow = 1.6 if ARMS[arm].get("ema") and ARMS[arm]["reward"] == "teacher" else 1.3 if arm in ("siop", "intuitor", "rac_klreward") else 1.0
    return dict(stage=stage, arm=arm, seed=seed, setup=setup, model=model, steps=steps, cfg=cfg, hours=base * slow * (1 if steps == 300 else (steps - 300) / 300),
                name=run_name(arm, seed, cfg), folder=runs_dir(setup, model))


STAGES = {1: "our method: placement of the anchor and main ablations", 2: "training on Wikipedia", 3: "remaining ablations and direct fixes",
          4: "other label-free methods", 5: "sensitivity and long training",
          6: "second model family: RAC, vote, gold (for a machine with RAC_MODELS set, or with --stage 6)",
          7: "extra (optional: only with --stage 7)",
          8: "second model family: placement of the anchor, other label-free methods (only with --stage 8)",
          9: "second model family: second and third runs (only with --stage 9)"}
OPTIONAL = {6, 7, 8, 9}
LATER = {8, 9}           # never started unless --stage names it, also on a machine that runs the second model only
SECOND = next((m for m in ONLY if m != "7b"), "llama8b")
PLAN = (
    # 1. vote, gold, vote_kl, vote_iv_rkl and vote_iv exist from November
    [_e(1, a) for a in ("vote", "gold", "vote_kl", "vote_iv_rkl", "vote_iv", "vote_rkl", "vote_skl", "vote_akl", "rac_reason", "rac_evidence")]
    # 2. the seven benchmarks are filled for every method by `evalwiki`; these two show the collapse when training on Wikipedia
    + [_e(2, a, 1, "wiki") for a in ("vote", "vote_iv_rkl")]
    + [_e(3, a) for a in ("rac_frozen", "vote_len", "vote_copy", "vote_emakl", "vote_ent", "rac_soft", "rac_klreward")]
    + [_e(4, a) for a in ("intuitor", "empo", "omgrpo", "corewarding", "siop")]
    # 5. theta = 1 is also the exact-match ablation; beta = 0 is vote_iv
    + [_e(5, "vote_iv_rkl", theta=1.0), _e(5, "vote_iv_rkl", kl_beta=0.16), _e(5, "vote_iv_rkl", kl_beta=0.01),
       _e(5, "vote_iv_rkl", theta=0.5), _e(5, "vote_iv_rkl", steps=600)]
    # 6. what the paper needs from the second model: does the vote collapse, does RAC stay stable, and the reference with labels
    + [_e(6, a, 1, "closed", SECOND) for a in ("vote_iv_rkl", "vote", "gold")]
    # 7
    + [_e(7, a) for a in ("rac_answer", "vote_noans")] + [_e(7, "vote_iv_rkl", min_votes=3)]
    + [_e(7, "vote_iv_rkl", kl_beta=b) for b in (0.02, 0.08)] + [_e(7, "vote_iv_rkl", theta=t) for t in (0.6, 0.9)]
    + [_e(7, a, 1, "closed", "3b") for a in ("vote", "vote_iv_rkl", "gold")] + [_e(7, "gold", 1, "wiki")]
    + [_e(7, a, s) for s in (2, 3) for a in ("vote_iv_rkl", "vote", "vote_kl", "gold")]
    # 8. the rest of one run per arm on the second model; the paper reports these arms on the first model only
    + [_e(8, a, 1, "closed", SECOND) for a in ("vote_rkl", "vote_skl", "vote_kl", "omgrpo", "siop", "intuitor")]
    # 9. a second run of every arm of the paper's tables (for the standard deviations), then a third of the two main arms
    + [_e(9, a, 2, "closed", SECOND) for a in ("vote", "vote_iv_rkl", "vote_rkl", "vote_kl", "vote_skl", "gold")]
    + [_e(9, a, 3, "closed", SECOND) for a in ("vote", "vote_iv_rkl")]
)


class LocalApi:
    """the few calls of the Hugging Face API that the queue needs, on a folder shared by all jobs of a machine without internet"""
    def __init__(self, folder):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)

    def list_repo_files(self, *a, **k):
        return [os.path.relpath(os.path.join(d, f), self.folder) for d, _, ff in os.walk(self.folder) for f in ff if not f.endswith(".part")]

    def upload_file(self, path_or_fileobj, path_in_repo, **k):
        dst = os.path.join(self.folder, path_in_repo)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        data = path_or_fileobj if isinstance(path_or_fileobj, bytes) else open(path_or_fileobj, "rb").read()
        with open(f"{dst}.{os.getpid()}.part", "wb") as f:
            f.write(data)
        os.replace(f"{dst}.{os.getpid()}.part", dst)


class Board:
    """state of every run, read from Hugging Face"""
    def __init__(self, api, repo):
        self.api, self.repo = api, repo
        self.refresh()

    def refresh(self):
        self.files = set(self.api.list_repo_files(self.repo, repo_type="dataset"))

    def _json(self, path):
        if path not in self.files:
            return {}
        if isinstance(self.api, LocalApi):
            return json.load(open(os.path.join(self.api.folder, path)))
        from huggingface_hub import hf_hub_download
        try:
            return json.load(open(hf_hub_download(self.repo, path, repo_type="dataset")))
        except Exception as e:
            raise RuntimeError(f"cannot read {path} on Hugging Face: {str(e)[:150]}")

    def state(self, folder, name, steps, owner=None, model=None):
        """('done' | 'running' | 'paused' | 'new' | 'blocked', step reached). Blocked: the folder holds a run of another model."""
        r = f"{folder}/{name}"
        have = self._json(f"{r}/config.json").get("model") if model else None
        if have and have != model:
            return "blocked", 0
        need = ("DONE", f"eval/step{steps:04d}.jsonl.gz", "train_log.jsonl", "ckpt/adapter_model.safetensors")
        if all(f"{r}/{f}" in self.files for f in need):
            return "done", steps
        at, hb = self._json(f"{r}/state.json").get("step", 0), self._json(f"{r}/heartbeat.json")
        if hb and not hb.get("stopped") and time.time() - hb["time"] < STALE and hb.get("owner") != owner:
            return "running", max(at, hb.get("step", 0))
        return ("paused", at) if at else ("new", 0)

    def claim(self, folder, name, owner, wait=8):
        """reserve a run for this session; false if another session got there first"""
        path = f"{folder}/{name}/heartbeat.json"
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(dict(time=time.time(), step=0, owner=owner, stopped=False), f)
        self.api.upload_file(path_or_fileobj=f.name, path_in_repo=path, repo_id=self.repo, repo_type="dataset", commit_message=f"claim {name}")
        os.unlink(f.name)
        time.sleep(wait)                                  # the last writer wins; everyone checks who that was
        self.refresh()
        return self._json(path).get("owner") == owner

    def release(self, folder, name, owner):
        """give a run back after a failure, so that no session has to wait for the claim to expire"""
        self.refresh()
        path = f"{folder}/{name}/heartbeat.json"
        hb = self._json(path)
        if hb.get("owner") == owner and not hb.get("stopped"):
            self.api.upload_file(path_or_fileobj=json.dumps(dict(hb, stopped=True)).encode(), path_in_repo=path, repo_id=self.repo,
                                 repo_type="dataset", commit_message=f"release {name}")


def wanted(stages=None, setup=None):
    if ONLY:
        return [e for e in PLAN if e["model"] in ONLY and (e["stage"] in stages if stages else e["stage"] not in LATER)
                and (not setup or e["setup"] == setup)]
    return [e for e in PLAN if (e["stage"] in stages if stages else e["stage"] not in OPTIONAL) and (not setup or e["setup"] == setup)]


def pick(board, runs, owner, skip=()):
    """the run this session should do: a half-finished one if there is any, otherwise the first that nobody started"""
    st = [(e, *board.state(e["folder"], e["name"], e["steps"], owner, MODELS[e["model"]])) for e in runs if (e["folder"], e["name"], e["steps"]) not in skip]
    half = [e for e, s, at in st if s == "paused" and at % 300]            # at 300 of a 600-step extension is not half-finished
    new = [e for e, s, at in st if s in ("new", "paused")]
    return (half or new or [None])[0]
