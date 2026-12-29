"""Tables from everything on Hugging Face: accuracy curves, final results over seeds, paired differences, label-free stopping,
training signals. Reads the November 2026 runs and the new ones alike. CPU only."""
import collections, glob, json, os, statistics
from .config import ARMS, CFG, ROOT
from .hub import Hub
from .utils import bootstrap, mkd, read_jsonl, read_jsonl_gz

STOP_WINDOW, STOP_TAUS = 20, (0.3, 0.4, 0.5)
ORDER = ["gold", "vote", "vote_kl", "vote_skl", "vote_rkl", "vote_iv_rkl"] + [a for a in ARMS if a.startswith("rac_")] + list(ARMS)


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else float("nan")


def macro(rows, key):
    """mean over evaluation sets of the per-set means"""
    by = collections.defaultdict(list)
    for r in rows:
        if r.get(key) is not None:
            by[r["set"]].append(r[key])
    return mean([mean(v) for v in by.values()])


def pm(v, n=3):
    v = [x for x in v if x == x]
    if not v:
        return "-"
    return f"{mean(v):.{n}f}" + (f"±{statistics.stdev(v):.{n}f}" if len(v) > 1 else "")


def load(folder):
    """{run: dict(arm, seed, evals={step: rows}, log=[...], done)}"""
    runs = {}
    for d in sorted(glob.glob(os.path.join(folder, "*"))):
        name = os.path.basename(d)
        if "_s" not in name or not name.rsplit("_s", 1)[1].isdigit():
            continue
        arm, seed = name.rsplit("_s", 1)
        ev = {int(os.path.basename(f)[4:8]): read_jsonl_gz(f) for f in sorted(glob.glob(os.path.join(d, "eval", "step*.jsonl.gz")))}
        lg = {r["step"]: r for r in read_jsonl(os.path.join(d, "train_log.jsonl"))}   # a resumed run repeats steps: keep the last
        if ev:
            runs[name] = dict(arm=arm, seed=int(seed), evals=ev, log=[lg[s] for s in sorted(lg)], done=os.path.exists(os.path.join(d, "DONE")))
    return runs


def stop_step(run, tau):
    """label-free early stopping: the last evaluated step before the share of dead groups, averaged over STOP_WINDOW steps, first
    reaches tau; the last step if it never does"""
    dead, last = [r["dead"] for r in run["log"]], max(run["evals"])
    for i in range(STOP_WINDOW - 1, len(dead)):
        if mean(dead[i - STOP_WINDOW + 1:i + 1]) >= tau:
            return max([s for s in run["evals"] if s <= run["log"][i]["step"]] or [0])
    return last


def paired(runs, a, sa, b, sb, key):
    """mean difference a - b over questions, averaged over the seeds both arms have; bootstrap CI over questions"""
    A = {r["seed"]: r for r in runs.values() if r["arm"] == a}
    B = {r["seed"]: r for r in runs.values() if r["arm"] == b}
    diffs, seeds = collections.defaultdict(list), []
    for s in sorted(set(A) & set(B)):
        ra, rb = A[s]["evals"].get(sa), B[s]["evals"].get(sb(B[s]) if callable(sb) else sb)
        if ra is None or rb is None:
            continue
        seeds.append(s)
        rb = {(r["set"], r["qid"]): r[key] for r in rb}
        for r in ra:
            if (r["set"], r["qid"]) in rb:
                diffs[(r["set"], r["qid"])].append(r[key] - rb[(r["set"], r["qid"])])
    if not diffs:
        return None
    m, lo, hi = bootstrap([mean(v) for v in diffs.values()])
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}] (seeds {','.join(map(str, seeds))}, n={len(diffs)})"


def section(P, title, runs, last):
    arms = sorted({r["arm"] for r in runs.values()}, key=lambda a: (ORDER.index(a) if a in ORDER else 99, a))
    by = {a: [r for r in runs.values() if r["arm"] == a] for a in arms}
    P(f"\n################ {title}")
    for n, r in runs.items():
        P(f"  {n:<20} last eval {max(r['evals']):>4} | train log to {r['log'][-1]['step'] if r['log'] else 0:>4} | {'DONE' if r['done'] else 'NOT FINISHED'}")
    steps = sorted({s for r in runs.values() for s in r["evals"]})
    for key in ("acc", "em"):
        P(f"\n== {key} by training step (mean over sets; ± is the sd over seeds)")
        P(f"  {'arm':<18}" + "".join(f"{s:>13}" for s in steps))
        for a in arms:
            P(f"  {a:<18}" + "".join(f"{pm([macro(r['evals'][s], key) for r in by[a] if s in r['evals']]):>13}" for s in steps))
    sets = list(dict.fromkeys(x["set"] for r in runs.values() for x in next(iter(r["evals"].values()))))
    for key in ("em", "acc"):
        P(f"\n== {key} per set at step {last}, LaTeX rows ({' & '.join(sets)} & Avg.)")
        for a in arms:
            rr = [r["evals"][last] for r in by[a] if last in r["evals"]]
            if rr:
                c = [f"{mean([mean([x[key] for x in rows if x['set'] == s]) for rows in rr]):.3f}" for s in sets]
                avg = pm([macro(rows, key) for rows in rr]).replace("±", " {\\scriptsize$\\pm$") + ("}" if len(rr) > 1 else "")
                P(f"  {a} & " + " & ".join(c + [avg]) + r" \\")
    P("\n== search and reading by step: searches | full chain | grounded | answered | answer words")
    words = lambda rows: mean([len(x["answer"].split()) for x in rows if x.get("answer")])
    for a in arms:
        for s in steps:
            rr = [r["evals"][s] for r in by[a] if s in r["evals"]]
            if rr:
                P(f"  {a:<18}{s:>5}  " + " | ".join(f"{mean([macro(x, k) for x in rr]):.3f}" for k in ("n_search", "gold_all", "grounded", "answered")) +
                  f" | {mean([words(x) for x in rr]):.2f}")
    P(f"\n== TTRL stopped without labels: dead-group share over {STOP_WINDOW} steps reaches tau. Choose tau on seed 1, report it on the others")
    for r in by.get("vote", []):
        pk = max(r["evals"], key=lambda s: macro(r["evals"][s], "acc"))
        P(f"  vote_s{r['seed']}: best step with gold {pk} acc {macro(r['evals'][pk], 'acc'):.3f} | " + " | ".join(
            f"tau {t}: step {stop_step(r, t)} acc {macro(r['evals'][stop_step(r, t)], 'acc'):.3f}" for t in STOP_TAUS))
    P(f"\n== paired differences, RAC (vote_iv_rkl) at step {last} minus:")
    best = lambda r: max(r["evals"], key=lambda s: macro(r["evals"][s], "acc"))
    for key in ("acc", "em"):
        for b, sb, lab in [("vote", last, "vote, last step"), ("vote", best, "vote, best step (picked with gold)"),
                           *[("vote", (lambda r, t=t: stop_step(r, t)), f"vote, label-free stop tau {t}") for t in STOP_TAUS],
                           ("vote_kl", last, "KL on all tokens"), ("vote_rkl", last, "RAC without the voter rule"),
                           ("vote_skl", last, "KL on the search only"), ("gold", last, "gold")]:
            d = paired(runs, "vote_iv_rkl", last, b, sb, key)
            if d:
                P(f"  {key:<4}{lab:<38}{d}")
    P(f"\n== stability to step {last} (mean over seeds): peak | final | change from step 100 | first step more than .03 below the peak | stable")
    for a in arms:
        rr = [r for r in by[a] if last in r["evals"] and 100 in r["evals"]]
        if rr:
            v = [{s: macro(r["evals"][s], "acc") for s in r["evals"] if s <= last} for r in rr]
            drop = [next((s for s in sorted(x) if s > max(x, key=x.get) and x[s] < max(x.values()) - 0.03), None) for x in v]
            P(f"  {a:<18}{pm([max(x.values()) for x in v]):>12} | {pm([x[last] for x in v]):>12} | {mean([x[last] - x[100] for x in v]):+.3f} | "
              f"{', '.join('-' if d is None else str(d) for d in drop)} | {'yes' if all(x[last] >= x[100] - 0.03 for x in v) else 'NO'}")
    P("\n== training signals, mean after step 100: agreement | label acc | dead groups | searches | KL")
    for a in arms:
        f = lambda k: mean([x.get(k) for r in by[a] for x in r["log"] if x["step"] > 100])
        P(f"  {a:<18}" + " | ".join(f"{f(k):.3f}" for k in ("agreement", "maj_correct", "dead", "searches", "kl")))


def report():
    rep, out = mkd(os.path.join(ROOT, "report")), []
    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)
    hub = Hub(CFG["hf_repo"])
    folders = sorted({f.split("/")[0] for f in hub.files() if f.startswith(("runs7b", "runs_sr1")) and "/eval/" in f})
    hub.pull([f"{d}/*/{x}" for d in folders for x in ("eval/*", "train_log.jsonl", "DONE", "config.json")], rep)
    for d in folders:
        runs = load(os.path.join(rep, d))
        if not runs:
            P(f"\n################ {d}: no runs found")
            continue
        ends = {max(r["evals"]) for r in runs.values()}
        section(P, d, runs, 300 if any(300 in r["evals"] for r in runs.values()) else max(ends))
        if 600 in ends:
            section(P, d + ", long runs only", {n: r for n, r in runs.items() if 600 in r["evals"]}, 600)
        cf = sorted(glob.glob(os.path.join(rep, d, "*", "config.json")))
        if cf:
            c = json.load(open(cf[-1]))
            P("\n== settings:", {k: c.get(k) for k in ("model", "steps", "batch_q", "group", "lr", "lora_r", "kl_beta", "min_votes", "topk", "max_search")})
    hub.pull(["wikieval_*/rows_*"], rep)
    for d in sorted(glob.glob(os.path.join(rep, "wikieval_*"))):
        T = {os.path.basename(f)[5:-9]: read_jsonl_gz(f) for f in sorted(glob.glob(os.path.join(d, "rows_*")))}
        sets = list(dict.fromkeys(r["set"] for r in next(iter(T.values()))))
        P(f"\n################ {os.path.basename(d)}: trained on the closed corpus, tested on Wikipedia, EM ({' & '.join(sets)} & Avg.)")
        for n, rows in T.items():
            P(f"  {n} & " + " & ".join(f"{mean([r['em'] for r in rows if r['set'] == s]):.3f}" for s in sets) + f" & {macro(rows, 'em'):.3f}" + r" \\")
        ref = next((n for n in T if n.startswith("vote_iv_rkl_s1-")), None)
        for n in T if ref else ():
            if n != ref:
                b = {(r["set"], r["qid"]): r["em"] for r in T[n]}
                m, lo, hi = bootstrap([r["em"] - b[r["set"], r["qid"]] for r in T[ref] if (r["set"], r["qid"]) in b])
                P(f"  {ref} minus {n:<24}{m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    od = mkd(os.path.join(ROOT, "report_out"))
    with open(os.path.join(od, "report.txt"), "w") as f:
        f.write("\n".join(out))
    hub.push(od, "report", ["report.txt"])
    print(f"\nsaved: {od}/report.txt and report/report.txt on Hugging Face")
