"""Command line. Examples:
  python -m rac next                            do the next runs of the paper until the session's time is up (start this everywhere)
  python -m rac plan                            every run of the paper: done, running, paused or not started
  python -m rac train rac:2                     one chosen run (arm:seed)
  python -m rac report                          all tables, from Hugging Face
  python -m rac swap | samplevote | excess | coverage | judge       inference-only experiments
  python -m rac evalwiki                        test every finished closed-corpus run on the seven Wikipedia benchmarks (no training)
  python -m rac status                          runs and storage on Hugging Face
  python -m rac smoke                           test of the whole pipeline on a toy model (CPU)"""
import argparse, json, os, subprocess, sys, time, uuid
from .config import ALIAS, ARMS, DEFAULTS, MODELS, run_name, runs_dir
from .plan import OPTIONAL, STAGES, Board, pick, wanted

# settings that must equal the November 2026 runs for a new seed to count as the same experiment
MATCH = ["model", "retriever", "data_seed", "n_train_hotpot", "n_train_musique_by_hop", "n_hotpot_corpus_train", "n_eval", "doc_words",
         "e5_maxlen", "max_turns", "max_search", "topk", "max_tokens_per_turn", "max_model_len", "temperature", "batch_q", "group", "lr",
         "warmup_steps", "min_votes", "grad_clip", "tis_cap", "lora_r", "lora_alpha", "sr1_train", "sr1_eval"]
REFERENCE = {"closed": ["runs7b/vote_iv_rkl_s1"], "wiki": ["runs_sr1/vote_s1", "runs_sr1/gold_s1", "runs7b/vote_iv_rkl_s1"]}


def hf(args):
    from huggingface_hub import HfApi
    assert os.environ.get("HF_TOKEN"), "HF_TOKEN is not set (see the first cell in the README)"
    api = HfApi(token=os.environ["HF_TOKEN"])
    return api, args.repo or f"{api.whoami()['name']}/evigate-runs"


def parse_runs(specs):
    out = []
    for s in specs:
        arm, _, seed = s.partition(":")
        arm = ALIAS.get(arm, arm)
        if arm not in ARMS or not seed.isdigit():
            raise SystemExit(f"cannot read '{s}': use arm:seed with arm in {sorted(ARMS) + sorted(ALIAS)}")
        out.append((arm, int(seed)))
    return out


def reference_settings(api, repo, setup, skip):
    """settings of the November run, so that new seeds are the same experiment; differences from the defaults are printed"""
    if skip:
        print("[config] --no-match: using the defaults in rac/config.py")
        return {}
    from huggingface_hub import hf_hub_download
    files = set(api.list_repo_files(repo, repo_type="dataset"))
    for r in REFERENCE[setup]:
        if f"{r}/config.json" in files:
            old = json.load(open(hf_hub_download(repo, f"{r}/config.json", repo_type="dataset")))
            got = {k: old[k] for k in MATCH if k in old}
            for k, v in got.items():
                if v != DEFAULTS.get(k):
                    print(f"[config] {k}: {v} (from {r}; default is {DEFAULTS.get(k)})")
            print(f"[config] settings matched to {r}")
            return got
    raise SystemExit(f"no config.json of {REFERENCE[setup]} in {repo}. Pass the right --repo, or --no-match to use the defaults")


def worker(cfg, *args, tries=1, owner=""):
    """run one stage in its own process. Returns False if training stopped at the session limit (saved, to be continued)."""
    os.makedirs(cfg["local_root"], exist_ok=True)
    path = os.path.join(cfg["local_root"], "config.json")
    with open(path, "w") as f:
        json.dump(cfg, f, indent=1)
    env = dict(os.environ, RAC_CONFIG=path, RAC_OWNER=owner, VLLM_WORKER_MULTIPROC_METHOD="spawn", TOKENIZERS_PARALLELISM="false",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", HF_HUB_DISABLE_PROGRESS_BARS="1", VLLM_LOGGING_LEVEL="WARNING")
    for t in range(tries):
        rc = subprocess.run([sys.executable, "-u", "-m", "rac.worker", *map(str, args)], env=env).returncode
        if rc in (0, 75):
            return rc == 0
        print(f"!!! {args} failed ({t + 1}/{tries})", flush=True)
        time.sleep(20 if t + 1 < tries else 0)
    raise SystemExit(1)


def session_deadline(hours):
    """when this session must have saved: `hours` after the machine's container started"""
    try:
        start = os.stat("/proc/1").st_ctime
    except OSError:
        start = time.time()
    return start + hours * 3600


def gpu_gb():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True)
        return float(o.stdout.split()[0]) / 1024
    except (OSError, IndexError, ValueError):
        return 0.0


def status(api, repo):
    from huggingface_hub import hf_hub_download
    files = set(api.list_repo_files(repo, repo_type="dataset"))
    print(f"repo {repo}")
    try:
        used = api.dataset_info(repo, expand=["usedStorage"]).used_storage
        print(f"storage used, history included: {used / 1e9:.1f} GB (each 300-step run adds roughly 6 GB; check it against your account's private limit)")
    except Exception as e:
        print(f"storage: could not read it ({str(e)[:100]})")
    for r in sorted({"/".join(f.split("/")[:2]) for f in files if f.endswith("/config.json") and f.count("/") == 2}):
        ev = sorted(int(f[-13:-9]) for f in files if f.startswith(f"{r}/eval/step"))
        st = json.load(open(hf_hub_download(repo, f"{r}/state.json", repo_type="dataset")))["step"] if f"{r}/state.json" in files else 0
        print(f"  {r:<28} {'DONE' if f'{r}/DONE' in files else 'not finished':<13} checkpoint {st:>4} | evals {ev}")
    print("other folders:", sorted({f.split("/")[0] for f in files if "/" in f} - {"runs", "runs7b", "runs_sr1"}))


def smoke():
    from tests.smoke import main
    main()


def show_plan(board):
    left = {}
    for k, title in STAGES.items():
        print(f"\n{k}. {title}")
        for e in wanted([k]):
            st, at = board.state(e["folder"], e["name"], e["steps"], model=MODELS[e["model"]])
            left[k] = left.get(k, 0) + (0 if st == "done" else e["hours"] * (1 - (at % 300) / 300))
            print(f"   {st:<8} {at:>4}/{e['steps']}  {e['setup']:<7}{e['model']:<6} {e['name']}")
        print(f"   hours left, estimated: {left[k]:.0f}")
    print(f"\nestimated A100 hours left, without the optional stage: {sum(v for k, v in left.items() if k not in OPTIONAL):.0f}")


def train_one(e, a, api, repo, owner, refs):
    """prepare the data and train one run. Returns True if it finished, False if the session limit stopped it."""
    key = (e["setup"],)
    if key not in refs:
        refs[key] = reference_settings(api, repo, e["setup"], a.no_match)
    cfg = dict(refs[key], hf_repo=repo, local_root=a.root, setup="sr1" if e["setup"] == "wiki" else "closed", runs_dir=e["folder"],
               steps=e["steps"], model=MODELS[e["model"]], deadline=session_deadline(a.hours),
               # at step 0 every 7B run is the same untrained model, already evaluated in November
               eval_from=100 if e["setup"] == "closed" and e["model"] == "7b" else 0, **e["cfg"])
    print(f"\n######## {e['folder']}/{e['name']} to step {e['steps']} | {(cfg['deadline'] - time.time()) / 3600:.1f} h left in this session", flush=True)
    board = Board(api, repo)
    try:
        worker(cfg, "prepare", tries=2)
        if not board.claim(e["folder"], e["name"], owner):       # preparing can take long; make sure the run is still ours
            print("another session took this run meanwhile; leaving it alone")
            return True
        return worker(cfg, "train", e["arm"], e["seed"], tries=3, owner=owner)
    except BaseException:
        board.release(e["folder"], e["name"], owner)
        raise


def do_next(a, api, repo):
    owner, refs, skip = uuid.uuid4().hex[:12], {}, set()
    runs = wanted([int(x) for x in a.stage.split(",")] if a.stage else None, a.setup)
    while session_deadline(a.hours) - time.time() > 3600:        # less than an hour left is not worth a start
        board = Board(api, repo)
        e = pick(board, runs, owner, skip)
        if e is None:
            print("nothing left to start: every run is done or active in another session")
            return
        if not board.claim(e["folder"], e["name"], owner):
            continue
        if not train_one(e, a, api, repo, owner, refs):
            return
        skip.add((e["folder"], e["name"], e["steps"]))
    print("less than an hour left in this session: stopping here. Start `python -m rac next` in a new session")


def main():
    p = argparse.ArgumentParser(prog="rac", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["next", "plan", "train", "report", "swap", "samplevote", "excess", "coverage", "judge", "evalwiki", "status", "smoke"])
    p.add_argument("runs", nargs="*", help="train: arm:seed. swap, samplevote: base or run@step. judge: run names")
    p.add_argument("--setup", choices=["closed", "wiki"])
    p.add_argument("--stage", help="next: only these stages of the plan, for example 1 or 1,2")
    p.add_argument("--hours", type=float, default=11.25, help="save and stop this long after the session started (Colab ends it at 12 h)")
    p.add_argument("--model", choices=sorted(MODELS), default="7b")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--beta", type=float, help="KL weight"); p.add_argument("--theta", type=float, help="answer clustering threshold")
    p.add_argument("--min-votes", type=int, help="voters a label needs")
    p.add_argument("--samples", type=int, default=12)
    p.add_argument("--judge-model", default="Qwen/Qwen2.5-14B-Instruct")
    p.add_argument("--repo", help="Hugging Face dataset repo (default <you>/evigate-runs)")
    p.add_argument("--root", default="/content/rac", help="scratch folder on the machine's disk")
    p.add_argument("--no-match", action="store_true", help="do not copy the settings of the November runs")
    a = p.parse_args()
    if a.cmd == "smoke":
        return smoke()
    specs = parse_runs(a.runs) if a.cmd == "train" else []
    if a.cmd == "train" and not specs:
        raise SystemExit("name at least one run, for example: python -m rac train rac:2")
    api, repo = hf(a)
    if a.cmd == "status":
        return status(api, repo)
    if a.cmd == "plan":
        return show_plan(Board(api, repo))
    if a.cmd == "report":
        return worker(dict(hf_repo=repo, local_root=a.root), "report")
    gb = gpu_gb()
    if gb < (70 if a.cmd in ("next", "train") else 38):
        raise SystemExit(f"GPU memory {gb:.0f} GB is too small: training needs an 80 GB A100, inference at least 40 GB")
    if a.cmd == "next":
        return do_next(a, api, repo)
    setup = "wiki" if a.cmd == "evalwiki" else a.setup or "closed"
    if a.cmd == "train":
        owner, refs = uuid.uuid4().hex[:12], {}
        cfg = {k: v for k, v in (("kl_beta", a.beta), ("theta", a.theta), ("min_votes", a.min_votes)) if v is not None}
        for arm, seed in specs:
            e = dict(arm=arm, seed=seed, setup=setup, model=a.model, steps=a.steps, cfg=cfg, name=run_name(arm, seed, cfg), folder=runs_dir(setup, a.model))
            board = Board(api, repo)
            st, at = board.state(e["folder"], e["name"], a.steps, owner, MODELS[a.model])
            if st in ("done", "running", "blocked"):
                print(f"{e['folder']}/{e['name']}: {st} (step {at}); not started" + (". It holds a run of another model" if st == "blocked" else " again"))
                continue
            if board.claim(e["folder"], e["name"], owner) and not train_one(e, a, api, repo, owner, refs):
                return
        return
    cfg = dict(reference_settings(api, repo, setup, a.no_match), hf_repo=repo, local_root=a.root, setup="sr1" if setup == "wiki" else "closed",
               runs_dir=runs_dir(setup, a.model), steps=a.steps, model=MODELS[a.model])
    if a.cmd != "excess":
        cfg["gpu_mem"] = 0.8
    if a.cmd == "evalwiki":                    # Wikipedia questions and index, closed-corpus checkpoints
        cfg.update(runs_dir=runs_dir("closed", a.model), deadline=session_deadline(a.hours))
    if a.cmd == "judge":
        cfg["judge_model"] = a.judge_model
    worker(cfg, "prepare", tries=2)
    if a.cmd == "swap":
        d = ["base", f"gold_s1@{a.steps}", f"vote_s1@{a.steps}", f"vote_iv_rkl_s1@{a.steps}", f"vote_kl_s1@{a.steps}", "vote_s1@150"]
        worker(cfg, "swap", *(a.runs or d))
    elif a.cmd == "samplevote":
        worker(cfg, "samplevote", a.samples, *(a.runs or ["base"]))
    elif a.cmd == "evalwiki":
        files = Board(api, repo).files
        done = sorted({f.split("/")[1] for f in files if f.startswith(cfg["runs_dir"] + "/") and f.endswith(f"/eval/step{a.steps:04d}.jsonl.gz")})
        first = ["vote_s1", "vote_iv_rkl_s1", "gold_s1", "vote_kl_s1"]
        todo = a.runs or ["base"] + [f"{n}@{a.steps}" for n in sorted(done, key=lambda n: (first.index(n) if n in first else 9, n))] + ["vote_s1@150"]
        worker(cfg, "evalwiki", *todo)
    elif a.cmd == "judge":
        worker(cfg, "judge", *a.runs)
    else:
        worker(cfg, a.cmd)


if __name__ == "__main__":
    main()
