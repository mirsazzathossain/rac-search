"""Command line. Examples:
  python -m rac next                            do the next runs of the paper until the session's time is up (start this everywhere)
  python -m rac launch --gpus 0,1,2,3           the same on a server: one `next` per GPU, all sharing one data folder
  python -m rac fetch | doctor                  download everything; check the machine (before GPU time starts)
  python -m rac plan                            every run of the paper: done, running, paused or not started
  python -m rac train rac:2                     one chosen run (arm:seed)
  python -m rac report                          all tables, from Hugging Face
  python -m rac swap | samplevote | excess | coverage | judge       inference-only experiments
  python -m rac evalwiki                        test every finished closed-corpus run on the seven Wikipedia benchmarks (no training)
  python -m rac status                          runs and storage on Hugging Face
  python -m rac smoke                           test of the whole pipeline on a toy model (CPU)"""
import argparse, json, os, shutil, subprocess, sys, time, uuid
from .config import ALIAS, ARMS, DEFAULTS, MODELS, ONLY, run_name, runs_dir
from .plan import OPTIONAL, STAGES, Board, LocalApi, pick, wanted

# settings that must equal the November 2026 runs for a new seed to count as the same experiment
MATCH = ["model", "retriever", "data_seed", "n_train_hotpot", "n_train_musique_by_hop", "n_hotpot_corpus_train", "n_eval", "doc_words",
         "e5_maxlen", "max_turns", "max_search", "topk", "max_tokens_per_turn", "max_model_len", "temperature", "batch_q", "group", "lr",
         "warmup_steps", "min_votes", "grad_clip", "tis_cap", "lora_r", "lora_alpha", "sr1_train", "sr1_eval"]
REFERENCE = {"closed": ["runs7b/vote_iv_rkl_s1"], "wiki": ["runs_sr1/vote_s1", "runs_sr1/gold_s1", "runs7b/vote_iv_rkl_s1"]}


def hub_dir(args):
    """folder that replaces Hugging Face with --offline"""
    return os.path.join(args.root, "hub") if args.offline else None


def hf(args):
    if args.offline:
        return LocalApi(hub_dir(args)), "offline"
    from huggingface_hub import HfApi
    assert os.environ.get("HF_TOKEN"), "HF_TOKEN is not set (see the first cell in the README)"
    api = HfApi(token=os.environ["HF_TOKEN"])
    if args.repo:
        return api, args.repo
    try:
        return api, f"{api.whoami()['name']}/evigate-runs"
    except Exception as e:
        raise SystemExit(f"Hugging Face did not accept HF_TOKEN, or it cannot be reached from here: {str(e)[:200]}")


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
    files = set(api.list_repo_files(repo, repo_type="dataset"))
    def hf_hub_download(repo, f, **k):
        if isinstance(api, LocalApi):
            return os.path.join(api.folder, f)
        from huggingface_hub import hf_hub_download as get
        return get(repo, f, **k)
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
    path = os.path.join(cfg["local_root"], f"config_{os.getpid()}.json")      # several GPUs share this folder
    with open(path, "w") as f:
        json.dump(cfg, f, indent=1)
    env = dict(os.environ, RAC_CONFIG=path, RAC_OWNER=owner, VLLM_WORKER_MULTIPROC_METHOD="spawn", TOKENIZERS_PARALLELISM="false",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", HF_HUB_DISABLE_PROGRESS_BARS="1", VLLM_LOGGING_LEVEL="WARNING")
    if cfg.get("hub_dir"):
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    for t in range(tries):
        rc = subprocess.run([sys.executable, "-u", "-m", "rac.worker", *map(str, args)], env=env).returncode
        if rc in (0, 75):
            return rc == 0
        print(f"!!! {args} failed ({t + 1}/{tries})", flush=True)
        time.sleep(20 if t + 1 < tries else 0)
    raise SystemExit(1)


COLAB, STARTED = os.path.isdir("/content"), time.time()


def session_deadline(hours):
    """when this session must have saved, or None if nothing limits it. Colab: 11.25 h after the machine started, unless --hours says
    otherwise. Slurm: 20 minutes before the job's end. Other machines: --hours after this command started, if given."""
    if COLAB:
        return os.stat("/proc/1").st_ctime + (hours or 11.25) * 3600
    ends = [float(os.environ["SLURM_JOB_END_TIME"]) - 1200] if os.environ.get("SLURM_JOB_END_TIME") else []
    if hours:
        ends.append(STARTED + hours * 3600)
    return min(ends) if ends else None


def time_left(a):
    d = session_deadline(a.hours)
    return float("inf") if d is None else d - time.time()


def gpu_gb():
    """memory of the GPU this process will use"""
    dev = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0]
    try:
        o = subprocess.run(["nvidia-smi", *(["-i", dev] if dev else []), "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True)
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
        if not wanted([k]):
            continue
        print(f"\n{k}. {title}")
        for e in wanted([k]):
            st, at = board.state(e["folder"], e["name"], e["steps"], model=MODELS[e["model"]])
            left[k] = left.get(k, 0) + (0 if st == "done" else e["hours"] * (1 - (at % 300) / 300))
            print(f"   {st:<8} {at:>4}/{e['steps']}  {e['setup']:<7}{e['model']:<6} {e['name']}")
        print(f"   hours left, estimated: {left[k]:.0f}")
    print(f"\nestimated A100 hours left, without the optional stage: {sum(v for k, v in left.items() if ONLY or k not in OPTIONAL):.0f}")


def train_one(e, a, api, repo, owner, refs):
    """prepare the data and train one run. Returns True if it finished, False if the session limit stopped it."""
    key = (e["setup"],)
    if key not in refs:
        refs[key] = reference_settings(api, repo, e["setup"], a.no_match)
    cfg = dict(refs[key], hf_repo=repo, local_root=a.root, hub_dir=hub_dir(a), setup="sr1" if e["setup"] == "wiki" else "closed", runs_dir=e["folder"],
               steps=e["steps"], model=MODELS[e["model"]], deadline=session_deadline(a.hours),
               # at step 0 every 7B run is the same untrained model, already evaluated in November
               eval_from=100 if e["setup"] == "closed" and e["model"] == "7b" else 0, **e["cfg"])
    print(f"\n######## {e['folder']}/{e['name']} to step {e['steps']} | time left: {time_left(a) / 3600:.1f} h", flush=True)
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
    owner, refs, skip, failed = uuid.uuid4().hex[:12], {}, set(), 0
    runs = wanted([int(x) for x in a.stage.split(",")] if a.stage else None, a.setup)
    while time_left(a) > 3600:        # less than an hour left is not worth a start
        board = Board(api, repo)
        e = pick(board, runs, owner, skip)
        if e is None:
            print("nothing left to start: every run is done or active in another session")
            return
        if not board.claim(e["folder"], e["name"], owner):
            continue
        try:
            if not train_one(e, a, api, repo, owner, refs):
                return
            failed = 0
        except SystemExit:
            failed += 1
            print(f"!!! {e['name']} failed and is left for later ({failed} in a row)", flush=True)
            if failed == 2:           # two different runs failing means the machine or the setup is broken, not the run
                raise
        skip.add((e["folder"], e["name"], e["steps"]))
    print("less than an hour left: stopping here. Start the same command again in a new session")


def doctor(a, api, repo):
    """checks everything that would otherwise fail in the first minutes of paid GPU time"""
    bad = []
    def say(ok, what, fix=""):
        print(f"  {'ok  ' if ok else 'FAIL'}  {what}" + ("" if ok else f"  ->  {fix}"), flush=True)
        if not ok:
            bad.append(what)
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
    except OSError:
        smi = ""
    print(smi or "nvidia-smi shows no GPU")
    code = ("import torch; assert torch.cuda.is_available(), 'PyTorch cannot use the GPU'\nfor i in range(torch.cuda.device_count()):\n"
            " x = torch.randn(2048, 2048, device=f'cuda:{i}', dtype=torch.bfloat16); (x @ x).sum().item()\nimport vllm, peft\n"
            "print(f'torch {torch.__version__}, vLLM {vllm.__version__}, peft {peft.__version__}, {torch.cuda.device_count()} GPU(s)')")
    t = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    say(t.returncode == 0, "GPU computes: " + (t.stdout.strip().splitlines() or [""])[-1],
        (t.stderr.strip().splitlines() or ["?"])[-1][:200] + " (the driver must be 580 or newer; the container needs --gpus)")
    for line in smi.splitlines():
        i, _, tot, used, _ = [x.strip() for x in line.split(",")]
        if not tot[0].isdigit():
            say(False, f"GPU {i} reports no memory size", "a sliced (MIG) GPU is too small; ask for a whole one")
            continue
        say(float(tot.split()[0]) > 70000, f"GPU {i} has {tot}", "training needs 80 GB")
        say(float(used.split()[0]) < 2000, f"GPU {i} is free ({used} in use)", "another process is using it")
    os.makedirs(a.root, exist_ok=True)
    free = shutil.disk_usage(a.root).free / 1e9
    say(free > 60, f"disk: {free:.0f} GB free at {a.root}", "60 GB needed; set SCRATCH to a bigger disk")
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    say(ram > 60, f"memory: {ram:.0f} GB", "at least 60 GB is advisable")
    model = MODELS[(ONLY or ["7b"])[0]]
    try:
        api.upload_file(path_or_fileobj=time.ctime().encode(), path_in_repo="doctor.txt", repo_id=repo, repo_type="dataset", commit_message="doctor")
        say(True, f"results folder {hub_dir(a)} is writable" if a.offline else f"Hugging Face: can write to {repo}")
    except Exception as e:
        say(False, f"cannot write to {hub_dir(a) or repo}", str(e)[:200])
    try:
        reference_settings(api, repo, "closed", a.no_match)
        board = Board(api, repo)
        open_ = [e["name"] for e in wanted(None, "closed") if board.state(e["folder"], e["name"], e["steps"], model=MODELS[e["model"]])[0] in ("new", "paused")]
        say(True, f"queue: {len(open_)} closed-corpus runs to do, first: {', '.join(open_[:4])}")
    except (Exception, SystemExit) as e:
        say(False, "queue", str(e)[:200])
    from huggingface_hub import try_to_load_from_cache
    say(isinstance(try_to_load_from_cache(model, "config.json"), str), f"{model} is downloaded", "run fetch first")
    say(os.path.exists(os.path.join(a.root, "data", "TEXT")), "questions and passages are ready", "run fetch first")
    print("\nREADY" if not bad else f"\n{len(bad)} problem(s) to fix before starting")
    raise SystemExit(bool(bad))


def launch(a):
    """one `next` per GPU, each with its own log file. The queue on Hugging Face keeps them on different runs."""
    gpus, logs = [g.strip() for g in a.gpus.split(",") if g.strip()], os.path.join(a.root, "logs")
    if a.gpus == "all" and os.environ.get("CUDA_VISIBLE_DEVICES"):      # the GPUs the scheduler gave this job
        gpus = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    elif a.gpus == "all":
        o = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True, text=True)
        gpus = o.stdout.split()
    if not gpus:
        raise SystemExit("no GPU found")
    os.makedirs(logs, exist_ok=True)
    free = shutil.disk_usage(a.root).free / 1e9
    print(f"{len(gpus)} GPUs | scratch {a.root} ({free:.0f} GB free) | time left {time_left(a) / 3600:.1f} h | logs {logs}/gpu*.log", flush=True)
    args = [sys.executable, "-u", "-m", "rac", "next", "--root", a.root]
    for k in ("setup", "stage", "hours", "repo"):
        if getattr(a, k):
            args += [f"--{k}", str(getattr(a, k))]
    args += [f for f, on in (("--no-match", a.no_match), ("--offline", a.offline)) if on]
    ps = []
    for g in gpus:
        f = open(os.path.join(logs, f"gpu{g}.log"), "a")
        ps.append(subprocess.Popen(args, env=dict(os.environ, CUDA_VISIBLE_DEVICES=g), stdout=f, stderr=subprocess.STDOUT))
        time.sleep(a.stagger)             # so that two processes do not claim the same run at the same moment
    codes = [p.wait() for p in ps]
    for g, c in zip(gpus, codes):
        print(f"gpu {g}: {'finished' if c == 0 else f'stopped with an error, see {logs}/gpu{g}.log'}")
    raise SystemExit(int(any(codes)))


def main():
    p = argparse.ArgumentParser(prog="rac", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["next", "launch", "fetch", "doctor", "sync", "plan", "train", "report", "swap", "samplevote", "excess", "coverage", "judge", "evalwiki", "status", "smoke"])
    p.add_argument("runs", nargs="*", help="train: arm:seed. swap, samplevote: base or run@step. judge: run names")
    p.add_argument("--setup", choices=["closed", "wiki"])
    p.add_argument("--stage", help="next: only these stages of the plan, for example 1 or 1,2")
    p.add_argument("--hours", type=float, help="save and stop after this many hours (default: 11.25 on Colab, no limit elsewhere)")
    p.add_argument("--gpus", default="all", help="launch: GPU numbers, for example 0,1 (default: all)")
    p.add_argument("--stagger", type=float, default=30, help=argparse.SUPPRESS)
    p.add_argument("--model", choices=sorted(MODELS), default=(ONLY or ["7b"])[0])
    p.add_argument("--offline", action="store_true", help="no internet: keep results in <root>/hub until `sync` uploads them")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--beta", type=float, help="KL weight"); p.add_argument("--theta", type=float, help="answer clustering threshold")
    p.add_argument("--min-votes", type=int, help="voters a label needs")
    p.add_argument("--samples", type=int, default=12)
    p.add_argument("--judge-model", default="meta-llama/Llama-3.1-8B-Instruct" if ONLY else "Qwen/Qwen2.5-14B-Instruct")
    p.add_argument("--repo", help="Hugging Face dataset repo (default <you>/evigate-runs)")
    p.add_argument("--root", default=os.environ.get("RAC_ROOT") or ("/content/rac" if COLAB else os.path.expanduser("~/rac_scratch")), help="scratch folder on the machine's disk")
    p.add_argument("--no-match", action="store_true", help="do not copy the settings of the November runs")
    a = p.parse_args()
    if a.cmd == "smoke":
        return smoke()
    specs = parse_runs(a.runs) if a.cmd == "train" else []
    if a.cmd == "train" and not specs:
        raise SystemExit("name at least one run, for example: python -m rac train rac:2")
    api, repo = hf(a)
    if a.cmd == "status":
        return show_plan(Board(api, repo)) if a.offline else status(api, repo)
    if a.cmd == "plan":
        return show_plan(Board(api, repo))
    if a.cmd == "report":
        return worker(dict(hf_repo=repo, local_root=a.root, hub_dir=hub_dir(a), model=MODELS[a.model]), "report")
    if a.cmd == "launch":
        return launch(a)
    if a.cmd == "fetch":                       # with internet: models, data, November's settings and what exists of this model's runs
        ref, hub = reference_settings(api, repo, "closed", a.no_match), os.path.join(a.root, "hub")
        from huggingface_hub import snapshot_download
        snapshot_download(repo, repo_type="dataset", local_dir=hub, allow_patterns=[f"{REFERENCE['closed'][0]}/config.json", f"{runs_dir('closed', a.model)}/**"])
        return worker(dict(ref, hf_repo=repo, local_root=a.root, model=MODELS[a.model]), "fetch", tries=3)
    if a.cmd == "sync":                        # with internet: upload what the offline jobs produced
        hub = os.path.join(a.root, "hub")
        folders = sorted({runs_dir(s, m) for s in ("closed", "wiki") for m in MODELS if m != "7b"} & set(os.listdir(hub)))
        for f in folders:
            api.upload_folder(folder_path=os.path.join(hub, f), path_in_repo=f, repo_id=repo, repo_type="dataset", commit_message=f"sync {f}",
                              ignore_patterns=["*.part"])
            print(f"uploaded {f} to {repo}")
        return print("nothing to upload yet") if not folders else None
    if a.cmd == "doctor":
        return doctor(a, api, repo)
    gb = gpu_gb()
    if gb < (70 if a.cmd in ("next", "train") else 38):
        raise SystemExit(f"GPU memory {gb:.0f} GB is too small: training needs an 80 GB A100 or H100, inference at least 40 GB")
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
    cfg = dict(reference_settings(api, repo, setup, a.no_match), hub_dir=hub_dir(a), hf_repo=repo, local_root=a.root, setup="sr1" if setup == "wiki" else "closed",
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
