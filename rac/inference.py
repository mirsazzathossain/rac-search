"""Inference-only experiments: searcher x reader swaps, majority vote over samples, step-0 excess, label coverage, LLM judge."""
import collections, glob, json, os, random, time
from .agent import ANSWER_RE, Agent, FakeGen, Traj, VLLMGen, _load_tok, read_with, reading_context
from .config import CFG, DATA, FAKE, ROOT
from .hub import Hub
from .retriever import load_corpus, make_retriever
from .rewards import cluster_answers, grounded, iv_label, majority_label, voter_keys
from .tokens import _logits_batch, _pack, answer_token_positions
from .utils import _from_pretrained, bootstrap, log, mkd, norm_answer, read_jsonl_gz, score_answer, set_log, write_jsonl_gz


def _mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else float("nan")


def adapter_at(hub, run, step):
    """adapter of `run` at `step`: the latest checkpoint if it is at that step, else the Hugging Face commit that held it"""
    RD = CFG["runs_dir"]
    dst = os.path.join(ROOT, "adapters", f"{run}_{step}")
    st, ck = f"{RD}/{run}/state.json", f"{RD}/{run}/ckpt"
    files = [f"{ck}/adapter_config.json", f"{ck}/adapter_model.safetensors"]
    named = f"{RD}/{run}/ckpts/step{step:04d}"
    if f"{named}/adapter_model.safetensors" in set(hub.files()):      # runs since 30 December keep every checkpoint by name
        hub.pull([f"{named}/*"], dst)
        return os.path.join(dst, named)
    if hub.local is not None:
        hub.pull([st] + files, dst)
        p = os.path.join(dst, st)
        return os.path.join(dst, ck) if os.path.exists(p) and json.load(open(p))["step"] == step else None
    from huggingface_hub import hf_hub_download
    def state(rev):
        try:
            return json.load(open(hf_hub_download(hub.repo, st, repo_type="dataset", revision=rev)))["step"]
        except Exception as e:
            log(f"[adapter] {run}@{str(rev)[:8]}: {str(e)[:120]}")
            return None
    rev = None
    if state(None) != step:
        rev = next((c.commit_id for c in hub.api.list_repo_commits(hub.repo, repo_type="dataset")
                    if c.title.startswith(f"{RD}/{run} ") and state(c.commit_id) == step), None)
        if rev is None:
            return None
    for f in files:
        hf_hub_download(hub.repo, f, repo_type="dataset", revision=rev, local_dir=dst)
    return os.path.join(dst, ck)


def _setup(out, specs):
    """log folder, hub, policies [(name, adapter path, adapter id)] and the agent. A missing checkpoint is skipped, loudly."""
    od = mkd(os.path.join(ROOT, out))
    set_log(os.path.join(od, "log.txt"))
    hub = Hub(CFG["hf_repo"])
    pol = []
    for k, s in enumerate(specs):
        if s == "base":
            pol.append(("base", None, None))
            continue
        run, step = s.split("@")
        d = adapter_at(hub, run, int(step))
        if d is None:
            log(f"[{out}] !!! {s}: checkpoint not found on Hugging Face; skipped")
        else:
            pol.append((s, d, k + 1))
    corpus, tok = load_corpus(), _load_tok()
    agent = Agent(tok, FakeGen(tok) if FAKE else VLLMGen(0), make_retriever(corpus), corpus)
    return od, hub, pol, agent, read_jsonl_gz(os.path.join(DATA, "eval.jsonl.gz"))


def _report(lines, od, hub, out):
    print("\n".join(lines), flush=True)
    with open(os.path.join(od, "report.txt"), "w") as f:
        f.write("\n".join(lines))
    if not hub.push(od, out, ["report.txt", "rows*.jsonl.gz", "log.txt"]):
        raise RuntimeError("upload failed; do not close this session. Run the same command again")


def _oracle(agent, questions):
    """transcripts whose only search returned the gold passages (at most two per supporting title)"""
    want = {t for q in questions for t in q.get("gold_titles") or []}
    by = collections.defaultdict(list)
    for d in range(len(agent.corpus)):
        t = agent.corpus[d]["title"]
        if t in want and len(by[t]) < 2:
            by[t].append(d)
    out = []
    for q in questions:
        t, docs = Traj(q, agent.prompt_ids(q["question"])), [d for x in q["gold_titles"] for d in by[x]]
        text = f"<search> {q['question']} </search>"
        t.segs += [dict(kind="gen", ids=agent.tok(text, add_special_tokens=False)["input_ids"], text=text, lps=None),
                   dict(kind="info", ids=agent.info_ids(docs), docs=docs), dict(kind="gen", ids=[], text="", lps=None)]
        t.docs, t.n_search = docs, 1
        out.append(t)
    return out


def swap(specs):
    """Rows search, columns read (greedy, held-out questions). A reader gets the searcher's transcript up to its last retrieval
    and writes the final turn once; asking for another search instead of answering counts as no answer."""
    out = f"swap_{CFG['runs_dir']}"
    od, hub, pol, agent, ev = _setup(out, specs)
    rows, t0 = [], time.time()
    who = list(pol)
    if all(q.get("gold_titles") for q in ev):
        who.append(("oracle evidence", None, None))
    for sname, sp, sid in who:
        trajs = _oracle(agent, ev) if sname == "oracle evidence" else agent.rollout(ev, 1, 0.0, sp, sid)
        ctx = [reading_context(t) for t in trajs]
        for rname, rp, rid in pol:
            for t, (_, text, _) in zip(trajs, agent.gen.generate(ctx, 0.0, rp, rid)):
                m = ANSWER_RE.findall(text) if text.rstrip().endswith("</answer>") else []
                a = m[-1].strip() if m else None
                em, f1, acc = score_answer(a, t.q["golds"])
                titles, gt = set(agent.corpus[d]["title"] for d in t.docs), t.q.get("gold_titles")
                rows.append(dict(searcher=sname, reader=rname, set=t.q["set"], qid=t.q["qid"], answer=a, em=em, f1=f1, acc=acc,
                                 own=score_answer(t.answer, t.q["golds"])[2], n_search=t.n_search, n_docs=len(set(t.docs)),
                                 chain=float(all(g in titles for g in gt)) if gt else None))
        log(f"[swap] searcher {sname} done ({(time.time() - t0) / 60:.1f} min)")
        write_jsonl_gz(os.path.join(od, "rows.jsonl.gz"), rows)
        hub.push(od, out, ["rows.jsonl.gz", "log.txt"])
    names = [n for n, _, _ in pol]
    srch = [n for n, _, _ in who]
    sel = lambda s, r: [x for x in rows if x["searcher"] == s and x["reader"] == r]
    cell = lambda s, r, k: _mean([x[k] for x in sel(s, r)])
    def matched(s, r, k):
        """the searcher's mean, reweighted to the first policy's distribution of the number of searches (0, 1, 2, 3, 4+)"""
        bin_, ref = lambda x: min(x["n_search"], 4), collections.Counter(min(x["n_search"], 4) for x in sel(names[0], names[0]))
        g = collections.defaultdict(list)
        for x in sel(s, r):
            g[bin_(x)].append(x[k])
        use = [b for b in ref if b in g]
        return sum(ref[b] * _mean(g[b]) for b in use) / max(1, sum(ref[b] for b in use))
    L = []
    for k in ("acc", "em"):
        L.append(f"\n== {k}: rows search, columns read ({len(ev)} questions)")
        L.append(" " * 22 + "".join(f"{n:>22}" for n in names))
        L += [f"{s:<22}" + "".join(f"{cell(s, r, k):22.3f}" for r in names) for s in srch]
    L.append(f"\n== acc, reweighted to the number of searches of {names[0]}")
    L += [f"{s:<22}" + "".join(f"{matched(s, r, 'acc'):22.3f}" for r in names) for s in names]
    L.append("\n== full chain, reweighted the same way: " + " | ".join(f"{s} {matched(s, names[0], 'chain'):.3f}" for s in names))
    L.append("\n== search quality: full chain | searches | distinct passages | own accuracy")
    L += [f"{s:<22}{cell(s, names[0], 'chain'):.3f} | {cell(s, names[0], 'n_search'):.2f} | {cell(s, names[0], 'n_docs'):.2f} | "
          f"{cell(s, names[0], 'own'):.3f}" for s in names]
    _report(L, od, hub, out)


def sample_vote(specs, k):
    """accuracy of the majority answer over k sampled rollouts, next to the mean single-sample accuracy"""
    out = f"samplevote_{CFG['runs_dir']}"
    od, hub, pol, agent, ev = _setup(out, specs)
    L = [f"== majority vote over {k} sampled rollouts ({len(ev)} questions): vote acc | vote em | single-sample acc | em"]
    for name, p, i in pol:
        rows = []
        for a in range(0, len(ev), 100):
            qs = ev[a:a + 100]
            trajs = agent.rollout(qs, k, 1.0, p, i)
            for j, q in enumerate(qs):
                g = trajs[j * k:(j + 1) * k]
                cl = cluster_answers([t.answer for t in g])
                lab = majority_label(cl, 1)
                ans = next((t.answer for t, c in zip(g, cl) if lab is not None and c == lab), None)
                em, _, acc = score_answer(ans, q["golds"])
                sc = [score_answer(t.answer, q["golds"]) for t in g]
                rows.append(dict(policy=name, set=q["set"], qid=q["qid"], answer=ans, em=em, acc=acc,
                                 s_acc=_mean([x[2] for x in sc]), s_em=_mean([x[0] for x in sc])))
            log(f"[vote] {name}: {min(a + 100, len(ev))}/{len(ev)}")
        write_jsonl_gz(os.path.join(od, f"rows_{name.replace('@', '_')}.jsonl.gz"), rows)
        sets = list(dict.fromkeys(r["set"] for r in rows))
        m = lambda key: _mean([_mean([r[key] for r in rows if r["set"] == s]) for s in sets])
        L.append(f"{name:<22}{m('acc'):.3f} | {m('em'):.3f} | {m('s_acc'):.3f} | {m('s_em'):.3f}")
    _report(L, od, hub, out)


def eval_wiki(specs):
    """greedy accuracy of closed-corpus checkpoints on the seven benchmarks with Wikipedia retrieval. One file per checkpoint on
    Hugging Face; checkpoints that have one are skipped, and the loop stops before the session's time is up."""
    out = f"wikieval_{CFG['runs_dir']}"
    fname = lambda s: f"rows_{s.replace('@', '-')}.jsonl.gz"
    have = {os.path.basename(f) for f in Hub(CFG["hf_repo"]).files() if f.startswith(out + "/")}
    specs = [s for s in dict.fromkeys(specs) if fname(s) not in have]
    if not specs:
        print("every checkpoint already has its Wikipedia evaluation")
        return
    od, hub, pol, agent, ev = _setup(out, specs)
    slow = 0.0
    for name, p, i in pol:
        t0 = time.time()
        if CFG.get("deadline") and t0 + 1.5 * slow > CFG["deadline"]:
            log("[evalwiki] session limit: run the same command in a new session for the rest")
            return
        trajs = agent.rollout(ev, 1, 0.0, p, i)
        if name.startswith("rac_frozen"):          # this arm reads with the untrained model, also at test time
            trajs = read_with(agent.gen, trajs, 0.0)
        rows = [dict(set=t.q["set"], qid=t.q["qid"], answer=t.answer, n_search=t.n_search,
                     **dict(zip(("em", "f1", "acc"), score_answer(t.answer, t.q["golds"])))) for t in trajs]
        write_jsonl_gz(os.path.join(od, fname(name)), rows)
        if not hub.push(od, out, [fname(name), "log.txt"]):
            raise RuntimeError("upload failed; run the same command again")
        slow = max(slow, time.time() - t0)
        sets = list(dict.fromkeys(r["set"] for r in rows))
        log(f"[evalwiki] {name}: EM {_mean([_mean([r['em'] for r in rows if r['set'] == s]) for s in sets]):.3f} ({slow / 60:.1f} min)")


def excess(per_set=150, G=12):
    """Table "excess": per question, the covariance of (vote - gold) reward with a standardized trajectory feature, on the untrained
    model; mean over questions with a label, bootstrap interval. Features: searches, answer in own passages, answer length, and how
    much the rollout's own passages raise the answer's log-probability over random passages (PMI)."""
    import numpy as np, torch
    from transformers import AutoModelForCausalLM
    out = f"excess_{CFG['runs_dir']}"
    od, hub, _, agent, _ = _setup(out, [])
    rng, pool = random.Random(CFG["data_seed"] + 11), collections.defaultdict(list)
    for q in read_jsonl_gz(os.path.join(DATA, "train.jsonl.gz")):
        pool[q["set"]].append(q)
    qs = [q for s in sorted(pool) for q in rng.sample(pool[s], min(per_set, len(pool[s])))]
    trajs = agent.rollout(qs, G, 1.0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = _from_pretrained(AutoModelForCausalLM, CFG["model"], torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
    seqs, pos, tgt, own = [], [], [], []
    for i, t in enumerate(trajs):
        ap = sorted(answer_token_positions(t, agent.tok))
        if not ap or not t.docs:
            continue
        ids, last = t.ids(), len(reading_context(t))
        fake = [x for s in t.segs[:-1] for x in (agent.info_ids([rng.randrange(len(agent.corpus)) for _ in s["docs"]]) if s["kind"] == "info" else s["ids"])]
        for ctx in (ids[:last], fake):
            seqs.append(ctx + ids[last:]); pos.append([p - last + len(ctx) for p in ap]); tgt.append([ids[p] for p in ap]); own.append(i)
    lp = [0.0] * len(seqs)
    with torch.no_grad():
        for mb in _pack([len(x) for x in seqs], CFG["fwd_budget"]):
            for j, lg in zip(mb, _logits_batch(model, [seqs[j] for j in mb], [pos[j] for j in mb])):
                lp[j] = -torch.nn.functional.cross_entropy(lg.float(), torch.tensor(tgt[j], device=lg.device), reduction="sum").item()
    pmi = [0.0] * len(trajs)
    for j in range(0, len(seqs), 2):
        pmi[own[j]] = lp[j] - lp[j + 1]
    F = {"number of searches": [t.n_search for t in trajs], "answer in own passages": [float(grounded(t, agent.corpus)) for t in trajs],
         "answer length": [len(norm_answer(t.answer or "").split()) for t in trajs], "evidence PMI of answer": pmi}
    # search-side features, so that "no excess along the search" rests on more than the number of searches
    import difflib
    keys = [k for g0 in range(0, len(trajs), G) for k in voter_keys(trajs[g0:g0 + G])]
    dups = [c for g0 in range(0, len(trajs), G) for c in [collections.Counter(keys[g0:g0 + G])] * G]
    def _qsim(t, k):
        nq = norm_answer(t.q["question"])
        return float(np.mean([difflib.SequenceMatcher(None, q, nq).ratio() for q in k])) if k else 0.0
    def _chain(t):
        gt, titles = t.q.get("gold_titles") or [], set(agent.corpus[d]["title"] for d in t.docs)
        return float(bool(gt) and all(g in titles for g in gt))
    F.update({"repeats another rollout's queries": [float(c[k] > 1) for c, k in zip(dups, keys)],
              "query similar to the question": [_qsim(t, k) for t, k in zip(trajs, keys)],
              "distinct passages retrieved": [len(set(t.docs)) for t in trajs],
              "full evidence chain retrieved": [_chain(t) for t in trajs]})
    L = [f"== excess at step 0, {CFG['model']}, {len(qs)} questions x {G} rollouts: vote - gold [95% CI] | gold | same sign on"]
    rows = []
    for name, v in F.items():
        v = np.asarray(v, float)
        z, ex, gd = (v - v.mean()) / (v.std() + 1e-12), [], []
        for g0 in range(0, len(trajs), G):
            grp = trajs[g0:g0 + G]
            cl = cluster_answers([t.answer for t in grp])
            lab = majority_label(cl, CFG["min_votes"])
            if lab is None:
                continue
            c = lambda r: float(np.mean((r - r.mean()) * (z[g0:g0 + G] - z[g0:g0 + G].mean())))
            rv = np.array([float(x == lab) for x in cl]); rg = np.array([score_answer(t.answer, t.q["golds"])[0] for t in grp])
            ex.append(c(rv) - c(rg)); gd.append(c(rg))
        m, lo, hi = bootstrap(ex)
        nz = [x for x in ex if abs(x) > 1e-12]
        rows.append(dict(feature=name, excess=ex, gold=gd))
        L.append(f"{name:<36}{m:+.3f} [{lo:+.3f}, {hi:+.3f}] | {_mean(gd):+.3f} | {_mean([float(x * m > 0) for x in nz]):.2f} of {len(nz)} questions")
    write_jsonl_gz(os.path.join(od, "rows.jsonl.gz"), rows)
    _report(L, od, hub, out)


def coverage(per_set=100, sizes=(6, 12, 24)):
    """Table "group size": how many questions get a label, and how often it is right, for groups of 6, 12 and 24 base rollouts"""
    out = f"coverage_{CFG['runs_dir']}"
    od, hub, _, agent, _ = _setup(out, [])
    rng, pool = random.Random(CFG["data_seed"] + 31), collections.defaultdict(list)
    for q in read_jsonl_gz(os.path.join(DATA, "train.jsonl.gz")):
        pool[q["set"]].append(q)
    qs, K = [q for s in sorted(pool) for q in rng.sample(pool[s], min(per_set, len(pool[s])))], max(sizes)
    trajs, R = agent.rollout(qs, K, 1.0), collections.defaultdict(list)
    for j, q in enumerate(qs):
        for G in sizes:
            for a in range(0, K, G):                      # all disjoint groups of this size
                g = trajs[j * K + a:j * K + a + G]
                cl = cluster_answers([t.answer for t in g])
                for rule, lab in (("vote", majority_label(cl, CFG["min_votes"])), ("voter rule", iv_label(cl, voter_keys(g), CFG["min_votes"]))):
                    R[rule, G, "cov"].append(float(lab is not None))
                    if lab is not None:
                        R[rule, G, "acc"].append(score_answer(next(t.answer for t, c in zip(g, cl) if c == lab), q["golds"])[2])
    L = [f"== group size, {len(qs)} questions, untrained {CFG['model']}", f"{'':<28}" + "".join(f"G={G:<8}" for G in sizes)]
    L += [f"{'label ' + n + ', ' + rule:<28}" + "".join(f"{_mean(R[rule, G, k]):<10.3f}" for G in sizes)
          for k, n in (("cov", "coverage"), ("acc", "accuracy")) for rule in ("vote", "voter rule")]
    _report(L, od, hub, out)


JUDGE = ("Question: {q}\nCorrect answer(s): {g}\nProposed answer: {a}\n\nDoes the proposed answer mean the same as one of the correct "
         "answers? Reply with only yes or no.")


def judge(names):
    """LLM-judge accuracy of the saved greedy answers at CFG['steps'] (nothing is generated again)"""
    out = f"judge_{CFG['runs_dir']}"
    od, RD, st = mkd(os.path.join(ROOT, out)), CFG["runs_dir"], f"step{CFG['steps']:04d}.jsonl.gz"
    set_log(os.path.join(od, "log.txt"))
    hub = Hub(CFG["hf_repo"])
    wiki = CFG["setup"] == "sr1" and not names      # with --setup wiki: also the closed-corpus runs tested by evalwiki
    hub.pull([f"{RD}/{n}/eval/{st}" for n in names] if names else [f"{RD}/*/eval/{st}"] + (["wikieval_runs7b/rows_*"] if wiki else []), od)
    ev = {(q["set"], q["qid"]): q for q in read_jsonl_gz(os.path.join(DATA, "eval.jsonl.gz"))}
    jobs, rows = [], collections.defaultdict(list)
    found = {f.split(os.sep)[-3]: f for f in glob.glob(os.path.join(od, RD, "*", "eval", st))}
    found.update({"closed_" + os.path.basename(f)[5:-9]: f for f in glob.glob(os.path.join(od, "wikieval_runs7b", "rows_*"))})
    for name, f in sorted(found.items()):
        for r in read_jsonl_gz(f):
            q = ev[r["set"], r["qid"]]
            row = dict(set=r["set"], qid=r["qid"], em=r["em"], acc=r["acc"], answer=r["answer"], judge=0.0)
            rows[name].append(row)
            if r["answer"]:
                jobs.append((row, JUDGE.format(q=q["question"], g="; ".join(q["golds"][:10]), a=r["answer"])))
    assert jobs, f"no {st} found under {RD}"
    if FAKE:
        texts = [random.choice(["yes", "no"]) for _ in jobs]
    else:
        from vllm import LLM, SamplingParams
        llm = LLM(model=CFG["judge_model"], gpu_memory_utilization=0.9, max_model_len=2048, dtype="bfloat16")
        tk = llm.get_tokenizer()
        ps = [tk.apply_chat_template([dict(role="user", content=p)], tokenize=False, add_generation_prompt=True) for _, p in jobs]
        texts = [o.outputs[0].text for o in llm.generate(ps, SamplingParams(temperature=0.0, max_tokens=4))]
    for (r, _), x in zip(jobs, texts):
        r["judge"] = float(x.strip().lower().startswith("yes"))
    single = {"nq", "triviaqa", "popqa"}
    L = [f"== judge {CFG.get('judge_model')} on {RD} at step {CFG['steps']}: single-hop | multi-hop | average over sets | EM"]
    for n, rr in rows.items():
        by = {s: [r for r in rr if r["set"] == s] for s in {r["set"] for r in rr}}
        m = lambda ss, k="judge": _mean([_mean([r[k] for r in by[s]]) for s in ss])
        L.append(f"{n:<24}{m([s for s in by if s in single]):.3f} | {m([s for s in by if s not in single]):.3f} | {m(list(by)):.3f} | {m(list(by), 'em'):.3f}")
        write_jsonl_gz(os.path.join(od, f"rows_{n}.jsonl.gz"), rr)
    _report(L, od, hub, out)
