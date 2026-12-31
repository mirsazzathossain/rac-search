"""Search-R1 setup: 2018 Wikipedia (21M passages), E5 flat index, seven evaluation sets."""
import os, json, time, gzip, random, collections, shutil, struct
from .config import CFG, DATA, FAKE, ROOT, SR1_SETS
from .fake import fake_datasets, fake_embed
from .retriever import BlobCorpus
from .utils import SR1_BLOB, SR1_OFFS, SR1_VEC, SR1_VEC_META, _from_pretrained, _mem_available_gb, log, mkd, write_jsonl_gz


FR_DIRS = {"nq": "nq", "triviaqa": "triviaqa", "popqa": "popqa", "hotpotqa": "hotpotqa", "2wiki": "2wikimultihopqa",
           "musique": "musique", "bamboogle": "bamboogle"}


SR1_EVAL_SPLIT = {"nq": "test", "triviaqa": "test", "popqa": "test", "hotpotqa": "dev", "2wiki": "dev", "musique": "dev",
                  "bamboogle": "test"}


def _sr1_fetch(repo, fname, local_dir):
    """one file of a HF dataset repo, downloaded into local_dir (a real file, so it can be deleted after use)"""
    if FAKE:
        return os.path.join(CFG["fake_sr1_dir"], repo.replace("/", "__"), fname)
    from huggingface_hub import hf_hub_download
    for t in range(5):
        try:
            return hf_hub_download(repo, fname, repo_type="dataset", local_dir=local_dir)
        except Exception as e:
            log(f"[prepare] download of {repo}/{fname} failed ({t + 1}/5): {str(e)[:200]}")
            time.sleep(20 * (t + 1))
    raise RuntimeError(f"cannot download {repo}/{fname}")


def load_flashrag(name, split):
    rows = []
    path = _sr1_fetch("RUC-NLPIR/FlashRAG_datasets", f"{FR_DIRS[name]}/{split}.jsonl", os.path.join(DATA, "flashrag"))
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            q = str(r["question"]).strip()
            golds = [str(g) for g in (r.get("golden_answers") or []) if str(g).strip()]
            if not q or not golds:
                continue
            if q[-1] != "?":
                q += "?"
            hops = 1 if name in ("nq", "triviaqa", "popqa") else 2
            if name == "musique":
                try:
                    hops = int(str(r["id"]).split("hop")[0])
                except Exception:
                    pass
            rows.append(dict(qid=f"{name}_{r['id']}", question=q, golds=golds, hops=hops, gold_titles=[]))
    return rows


def _disk_free_gb(path):
    return shutil.disk_usage(mkd(path)).free / 2**30


def _corpus_lines(src):
    """the lines of wiki-18.jsonl.gz. The hosted file is a gzipped tar archive with one member, not a plain gzipped jsonl:
    read as plain gzip, the first line starts with the 512-byte tar header and the zero padding at the end counts as a line.
    Read the member when the tar magic is there, and the plain gzip stream otherwise."""
    with gzip.open(src, "rb") as g:
        head = g.read(512)
    if len(head) == 512 and head[257:262] == b"ustar":
        import tarfile
        with tarfile.open(src, "r|gz") as tar:
            for m in tar:
                if m.isfile():
                    yield from tar.extractfile(m)
                    return
        raise RuntimeError(f"no file inside the tar archive {src}")
    with gzip.open(src, "rb") as g:
        yield from g


def build_sr1_corpus():
    """wiki-18.jsonl.gz -> one blob of raw lines + int64 line offsets (row i = line i = index row i)"""
    import numpy as np
    from array import array
    blob, offs = os.path.join(DATA, SR1_BLOB), os.path.join(DATA, SR1_OFFS)
    if os.path.exists(blob) and os.path.exists(offs):
        with open(blob, "rb") as f:
            if f.read(1) == b"{":
                return
        # written by a version that read the tar archive as plain gzip: line 0 carries the tar header. Build it again
        log("[prepare] the stored passages start with a tar header; building the passage file again")
        os.remove(blob)
        os.remove(offs)
        meta_p = os.path.join(DATA, SR1_VEC_META)
        if os.path.exists(meta_p):
            meta = json.load(open(meta_p))
            if meta.pop("offset", None) is not None:
                json.dump(meta, open(meta_p, "w"))
    t0 = time.time()
    src = _sr1_fetch("PeterJinGo/wiki-18-corpus", "wiki-18.jsonl.gz", os.path.join(DATA, "dl"))
    off, pos = array("q"), 0
    with open(blob + ".tmp", "wb") as out:
        for line in _corpus_lines(src):
            if not line.strip(b"\x00 \t\r\n"):
                continue
            assert line[:1] == b"{", f"passage {len(off)} is not a JSON line: {line[:60]!r}"
            off.append(pos)
            out.write(line)
            pos += len(line)
    off.append(pos)
    np.save(offs, np.frombuffer(off, dtype=np.int64))
    os.replace(blob + ".tmp", blob)
    if not FAKE:
        os.remove(src)
    log(f"[prepare] corpus: {len(off) - 1} passages in {(time.time() - t0) / 60:.1f} min")


def build_sr1_vectors():
    """stream the faiss IndexFlatIP file (part_aa + part_ab, never concatenated on disk) into an fp16 matrix.
    File layout (checked): fourcc 'IxFI', int32 d, int64 ntotal, 2 x int64, uint8 is_trained, int32 metric, [float metric_arg if
    metric > 1], uint64 number of floats (= ntotal * d), then the float32 rows."""
    import numpy as np, struct
    out, meta = os.path.join(DATA, SR1_VEC), os.path.join(DATA, SR1_VEC_META)
    if os.path.exists(out) and os.path.exists(meta):
        return
    t0 = time.time()
    buf, mm, n, d, written, total_bytes = bytearray(), None, None, None, 0, 0
    for part in ["part_aa", "part_ab"]:
        path = _sr1_fetch("PeterJinGo/wiki-18-e5-index", part, os.path.join(DATA, "dl"))
        total_bytes += os.path.getsize(path)
        with open(path, "rb") as f:
            while True:
                chunk = f.read(256 << 20)
                if not chunk:
                    break
                buf += chunk
                if mm is None:
                    if len(buf) < 64:
                        continue
                    assert bytes(buf[:4]) == b"IxFI", f"not a faiss IndexFlatIP file (fourcc {bytes(buf[:4])})"
                    d, n = struct.unpack("<i", buf[4:8])[0], struct.unpack("<q", buf[8:16])[0]
                    metric = struct.unpack("<i", buf[33:37])[0]
                    h = 37 + (4 if metric > 1 else 0)
                    nfloat = struct.unpack("<Q", buf[h:h + 8])[0]
                    assert nfloat == n * d, f"index header: {nfloat} floats for {n} x {d}"
                    del buf[:h + 8]
                    mm = np.memmap(out + ".tmp", dtype=np.float16, mode="w+", shape=(n, d))
                    log(f"[prepare] flat index: {n} vectors of dim {d}, metric {metric}")
                rb = 4 * d
                k = min(len(buf) // rb, n - written)
                if k:
                    mm[written:written + k] = np.frombuffer(bytes(buf[:k * rb]), dtype=np.float32).reshape(k, d).astype(np.float16)
                    written += k
                    del buf[:k * rb]
        if not FAKE:
            os.remove(path)
        log(f"[prepare] {part}: {written} of {n} rows converted, {(time.time() - t0) / 60:.1f} min")
    assert mm is not None and written == n and len(buf) == 0, f"index stream ended at row {written} of {n}, {len(buf)} bytes left"
    mm.flush()
    del mm
    os.replace(out + ".tmp", out)
    json.dump(dict(n=n, d=d), open(meta, "w"))
    log(f"[prepare] vectors: {n} x {d} fp16 in {(time.time() - t0) / 60:.1f} min")


def make_fake_sr1(root):
    """tiny stand-ins for the Search-R1 files (FlashRAG jsonl, wiki-18.jsonl.gz, a real faiss-format flat index split mid-row)"""
    qs = fake_datasets()
    paras = qs[0]["paras"]
    d = CFG.get("fake_dim", 32)
    vec = fake_embed([f'passage: "{t}"\n{x}' for t, x in paras], d)
    cdir = mkd(os.path.join(root, "PeterJinGo__wiki-18-corpus"))
    extra = json.dumps(dict(id="extra", contents='"Extra line"\nnot in the index')) + "\n"
    text = (extra if CFG.get("fake_extra") == "start" else "") + "".join(
        json.dumps(dict(id=str(i), contents=f'"{t}"\n{x}')) + "\n" for i, (t, x) in enumerate(paras)) + (extra if CFG.get("fake_extra") == "end" else "")
    if CFG.get("fake_tar", True):              # as hosted: a tar archive with one member inside the gzip
        import io, tarfile
        raw = text.encode()
        with tarfile.open(os.path.join(cdir, "wiki-18.jsonl.gz"), "w:gz", format=tarfile.GNU_FORMAT) as tar:
            info = tarfile.TarInfo("data00/flashrag_indexes/wiki_dpr_100w/wiki_dump.jsonl")
            info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))
    else:
        with gzip.open(os.path.join(cdir, "wiki-18.jsonl.gz"), "wt") as f:
            f.write(text)
    raw = b"IxFI" + struct.pack("<iqqqBi", d, len(vec), 1 << 20, 1 << 20, 1, 0) + struct.pack("<Q", vec.size) + vec.astype("<f4").tobytes()
    idir = mkd(os.path.join(root, "PeterJinGo__wiki-18-e5-index"))
    cut = 45 + 4 * d * (len(vec) // 2) + 7   # split inside a row, as `split` would
    open(os.path.join(idir, "part_aa"), "wb").write(raw[:cut])
    open(os.path.join(idir, "part_ab"), "wb").write(raw[cut:])
    for name, dr in FR_DIRS.items():
        fdir = mkd(os.path.join(root, "RUC-NLPIR__FlashRAG_datasets", dr))
        for split in ("train", "dev", "test"):
            with open(os.path.join(fdir, f"{split}.jsonl"), "w") as f:
                for i, q in enumerate(qs):
                    qid = f"{(i % 3) + 2}hop__{i}" if name == "musique" else f"{split}_{i}"
                    f.write(json.dumps(dict(id=qid, question=q["question"], golden_answers=q["golds"], metadata={})) + "\n")
    return root


def prepare_sr1():
    mkd(DATA)
    if FAKE:
        CFG["fake_sr1_dir"] = make_fake_sr1(os.path.join(ROOT, "fake_sr1_hub"))
    free = _disk_free_gb(DATA)
    log(f"[prepare] Search-R1 setup | disk free {free:.0f} GB | RAM available {_mem_available_gb():.0f} GB")
    if not FAKE and free < CFG["sr1_min_disk_gb"]:
        raise RuntimeError(f"needs about {CFG['sr1_min_disk_gb']} GB of free disk, found {free:.0f} GB")
    rng = random.Random(CFG["data_seed"])
    train = []
    for name, n in CFG["sr1_train"].items():
        pool = load_flashrag(name, "train")
        rng.shuffle(pool)
        train += [dict(q, set=name) for q in pool[:n]]
    evals = []
    for name in SR1_SETS:
        pool = load_flashrag(name, SR1_EVAL_SPLIT[name])
        evals += [dict(q, set=name) for q in rng.sample(pool, min(CFG["sr1_eval"], len(pool)))]
    write_jsonl_gz(os.path.join(DATA, "train.jsonl.gz"), train)
    write_jsonl_gz(os.path.join(DATA, "eval.jsonl.gz"), evals)
    log(f"[prepare] train {len(train)} | eval {len(evals)}")
    build_sr1_corpus()
    build_sr1_vectors()
    align_sr1()
    corpus = BlobCorpus()
    info = dict(setup="sr1", corpus=len(corpus), train=len(train), eval=len(evals), offset=corpus.offset,
                train_by_set=dict(collections.Counter(q["set"] for q in train)),
                eval_by_set=dict(collections.Counter(q["set"] for q in evals)), sample=corpus[0])
    json.dump(info, open(os.path.join(DATA, "DONE"), "w"))
    log("[prepare] done", info)


def align_sr1():
    """Which corpus line belongs to index row i? Re-encode passages with E5 ("passage: " + contents, as the index was built)
    and compare with the stored vectors. The corpus and the index should have the same number of rows (21015324); if the corpus
    has one line more, both offsets 0 and 1 are tried (row i <-> line i + offset) and the clearly better one is kept.
    Refuses if no offset fits."""
    import numpy as np
    meta_p = os.path.join(DATA, SR1_VEC_META)
    meta = json.load(open(meta_p))
    if "offset" in meta:
        return meta["offset"]
    off = np.load(os.path.join(DATA, SR1_OFFS))
    n_lines, n = len(off) - 1, meta["n"]
    assert 0 <= n_lines - n <= 1, f"index has {n} rows but the corpus has {n_lines} lines"
    vec = np.memmap(os.path.join(DATA, SR1_VEC), dtype=np.float16, mode="r", shape=(n, meta["d"]))
    f = open(os.path.join(DATA, SR1_BLOB), "rb")
    def contents(j):
        f.seek(int(off[j]))
        return json.loads(f.read(int(off[j + 1] - off[j])))["contents"]
    rng = random.Random(5)
    rows = sorted(set([0, 1, 2, n // 2, n - 2, n - 1] + [rng.randrange(1, n - 1) for _ in range(26)]))
    offsets = [0, 1] if n_lines > n else [0]
    if FAKE:
        enc = lambda texts: fake_embed(texts, meta["d"])
    else:
        import torch
        from transformers import AutoTokenizer, AutoModel
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        tk = AutoTokenizer.from_pretrained(CFG["retriever"])
        md = _from_pretrained(AutoModel, CFG["retriever"], torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
        def enc(texts):
            b = tk(texts, max_length=512, padding=True, truncation=True, return_tensors="pt").to(dev)
            with torch.no_grad():
                h = md(**b).last_hidden_state
                m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
                e = (h * m).sum(1) / m.sum(1).clamp(min=1)
                return torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()
    res = {}
    for o in offsets:
        rs = [i for i in rows if i + o < n_lines]
        e = enc([f"passage: {contents(i + o)}" for i in rs])
        v = np.asarray(vec[rs], np.float32)
        v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
        res[o] = float(np.mean(np.sum(e * v, axis=1)))
    log("[prepare] alignment check (mean cosine of re-encoded passages with stored vectors): " +
        ", ".join(f"line i+{o} -> {c:.3f}" for o, c in res.items()))
    best = max(res, key=res.get)
    assert res[best] > 0.9 and all(res[best] - c > 0.05 for o, c in res.items() if o != best), \
        f"corpus and index do not line up (cosines {res}); stopping instead of training on wrong passages"
    meta["offset"] = best
    json.dump(meta, open(meta_p, "w"))
    log(f"[prepare] index row i = corpus line i + {best}; {n_lines - n} unused line(s)")
    return best
