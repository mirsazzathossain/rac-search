"""Questions and the closed multi-hop corpus (HotpotQA + MuSiQue + 2WikiMultiHopQA)."""
import os, json, random, collections
from .config import CFG, DATA, EVAL_SETS, FAKE, SETUP
from .fake import fake_datasets
from .retriever import Retriever
from .utils import log, mkd, write_jsonl_gz, read_jsonl_gz
from .wiki import prepare_sr1


def _hf_file(repo, fname):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, fname, repo_type="dataset")


def _seq(x):
    return list(x) if x is not None else []


def load_hotpot(split):
    """hotpotqa/hotpot_qa distractor parquet files, read with pandas (no dataset script)."""
    import pandas as pd
    from huggingface_hub import HfApi
    files = [f for f in HfApi().list_repo_files("hotpotqa/hotpot_qa", repo_type="dataset")
             if f.startswith(f"distractor/{split}-") and f.endswith(".parquet")]
    assert files, f"no hotpot parquet files for split {split}"
    df = pd.concat([pd.read_parquet(_hf_file("hotpotqa/hotpot_qa", f)) for f in sorted(files)], ignore_index=True)
    out = []
    for r in df.to_dict("records"):
        ctx, sf = r["context"], r["supporting_facts"]
        if isinstance(ctx, dict):
            paras = [(t, " ".join(_seq(s))) for t, s in zip(_seq(ctx["title"]), _seq(ctx["sentences"]))]
        else:
            paras = [(c["title"], " ".join(_seq(c["sentences"]))) for c in ctx]
        gold_t = sorted(set(_seq(sf["title"]) if isinstance(sf, dict) else [s["title"] for s in sf]))
        out.append(dict(qid="hp_" + r["id"], question=r["question"], golds=[r["answer"]], hops=2, gold_titles=gold_t, paras=paras))
    return out


def load_musique(split):
    out = []
    with open(_hf_file("dgslibisey/MuSiQue", f"musique_ans_v1.0_{split}.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            if not r.get("answerable", True):
                continue
            try:
                hops = int(r["id"].split("hop")[0])
            except Exception:
                hops = len(r.get("question_decomposition", [])) or 2
            paras = [(p["title"], p["paragraph_text"]) for p in r["paragraphs"]]
            gold_t = sorted(set(p["title"] for p in r["paragraphs"] if p.get("is_supporting")))
            golds = [r["answer"]] + list(r.get("answer_aliases") or [])
            inter = [d.get("answer") for d in (r.get("question_decomposition") or [])[:-1] if d.get("answer")]
            out.append(dict(qid="mq_" + r["id"], question=r["question"], golds=golds, hops=hops, gold_titles=gold_t, paras=paras,
                            inter=inter))
    return out


def load_2wiki(split):
    import pandas as pd
    df = pd.read_parquet(_hf_file("xanhho/2WikiMultihopQA", f"{split}.parquet"))
    out = []
    for r in df.to_dict("records"):
        ctx = json.loads(r["context"]) if isinstance(r["context"], str) else r["context"]
        sf = json.loads(r["supporting_facts"]) if isinstance(r["supporting_facts"], str) else r["supporting_facts"]
        paras = [(c[0], " ".join(c[1])) for c in ctx]
        gold_t = sorted(set(s[0] for s in sf))
        out.append(dict(qid="2w_" + str(r["_id"]), question=r["question"], golds=[r["answer"]],
                        hops=2, gold_titles=gold_t, paras=paras))
    return out


def prepare(text_only=False):
    """questions and corpus, then the passage embeddings (needs the GPU). text_only: stop before the embeddings"""
    if os.path.exists(os.path.join(DATA, "DONE")):
        log("[prepare] cached:", open(os.path.join(DATA, "DONE")).read()[:300])
        return
    if SETUP == "sr1":
        return prepare_sr1()
    mkd(DATA)
    if not os.path.exists(os.path.join(DATA, "TEXT")):
        prepare_text()
    if text_only:
        return
    corpus, train, evals = (list(read_jsonl_gz(os.path.join(DATA, f"{x}.jsonl.gz"))) for x in ("corpus", "train", "eval"))
    if not FAKE:
        import torch
        r = Retriever(corpus, build=True)
        torch.save(r.emb.cpu(), os.path.join(DATA, "e5_emb.pt"))
        del r
    info = dict(corpus=len(corpus), train=len(train), eval=len(evals),
                train_by_set=dict(collections.Counter(q["set"] for q in train)),
                eval_by_set=dict(collections.Counter(q["set"] for q in evals)))
    json.dump(info, open(os.path.join(DATA, "DONE"), "w"))
    log("[prepare] done", info)


def prepare_text():
    rng = random.Random(CFG["data_seed"])
    W = CFG["doc_words"]
    if FAKE:
        allq = fake_datasets()
        train = [dict(q, set="fake") for q in allq[:40]]
        evals = []
        for s in EVAL_SETS:
            evals += [dict(q, set=s) for q in rng.sample(allq[40:], 6)]
        corpus_src = [allq]
    else:
        log("[prepare] loading HotpotQA")
        hp_tr, hp_dev = load_hotpot("train"), load_hotpot("validation")
        log("[prepare] loading MuSiQue")
        mq_tr, mq_dev = load_musique("train"), load_musique("dev")
        log("[prepare] loading 2Wiki")
        tw_dev = load_2wiki("dev")
        rng.shuffle(hp_tr)
        train = [dict(q, set="hotpot") for q in hp_tr[:CFG["n_train_hotpot"]]]
        for h, n in CFG["n_train_musique_by_hop"].items():
            pool = [q for q in mq_tr if q["hops"] == int(h)]
            rng.shuffle(pool)
            train += [dict(q, set=f"musique_{h}hop") for q in pool[:n]]
        n = CFG["n_eval"]
        evals = [dict(q, set="hotpot") for q in rng.sample(hp_dev, n)]
        for h in (2, 3, 4):
            evals += [dict(q, set=f"musique_{h}hop") for q in rng.sample([q for q in mq_dev if q["hops"] == h], n)]
        evals += [dict(q, set="2wiki") for q in rng.sample(tw_dev, n)]
        corpus_src = [hp_tr[:CFG["n_hotpot_corpus_train"]], hp_dev, mq_tr, mq_dev, tw_dev]
    # closed corpus: every paragraph of the sources, deduplicated on (title, shown text)
    seen, corpus = {}, []
    for src in corpus_src:
        for q in src:
            for t, txt in q["paras"]:
                shown = " ".join(str(txt).split()[:W])
                key = (t, shown)
                if key not in seen:
                    seen[key] = len(corpus)
                    corpus.append(dict(title=t, text=shown))
    for q in train + evals:   # every gold paragraph must be retrievable
        for t, txt in q["paras"]:
            assert (t, " ".join(str(txt).split()[:W])) in seen
    strip = lambda q: {k: v for k, v in q.items() if k != "paras"}
    write_jsonl_gz(os.path.join(DATA, "corpus.jsonl.gz"), corpus)
    write_jsonl_gz(os.path.join(DATA, "train.jsonl.gz"), [strip(q) for q in train])
    write_jsonl_gz(os.path.join(DATA, "eval.jsonl.gz"), [strip(q) for q in evals])
    log(f"[prepare] corpus {len(corpus)} passages | train {len(train)} | eval {len(evals)}")
    open(os.path.join(DATA, "TEXT"), "w").close()
