"""Small helpers: logging, jsonl files, answer normalization and scoring, bootstrap."""
import os, re, json, time, gzip, string, collections


_LOG = [None]

def set_log(path):
    _LOG[0] = path

def log(*a):
    msg = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(msg, flush=True)
    if _LOG[0]:
        with open(_LOG[0], "a") as f:
            f.write(msg + "\n")


def mkd(p):
    os.makedirs(p, exist_ok=True)
    return p


def write_jsonl_gz(path, rows):
    mkd(os.path.dirname(path))
    tmp = path + ".tmp"
    with gzip.open(tmp, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


def read_jsonl_gz(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(l) for l in f]


def read_jsonl(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def append_jsonl(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def norm_answer(s):
    s = (s or "").lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1_tokens(a, b):
    ta, tb = a.split(), b.split()
    if not ta or not tb:
        return float(ta == tb)
    common = collections.Counter(ta) & collections.Counter(tb)
    k = sum(common.values())
    if k == 0:
        return 0.0
    p, r = k / len(ta), k / len(tb)
    return 2 * p * r / (p + r)


def score_answer(pred, golds):
    """em, f1, acc. acc is the lenient match used in all earlier checks: EM, containment either way, or token F1 >= 0.5."""
    p = norm_answer(pred)
    if not p:
        return 0.0, 0.0, 0.0
    em = f1 = acc = 0.0
    for g in golds:
        g = norm_answer(g)
        if not g:
            continue
        e = float(p == g)
        f = f1_tokens(p, g)
        a = float(e or (f" {g} " in f" {p} ") or (f" {p} " in f" {g} ") or f >= 0.5)   # word-level containment
        em, f1, acc = max(em, e), max(f1, f), max(acc, a)
    return em, f1, acc


def bootstrap(v, n=2000, seed=0):
    import numpy as np
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    bs = rng.choice(v, (n, len(v))).mean(1)
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def _from_pretrained(cls, name, dtype):
    """transformers >= 4.56 uses `dtype`, older versions `torch_dtype`."""
    try:
        m = cls.from_pretrained(name, dtype=dtype)
    except TypeError:
        m = cls.from_pretrained(name, torch_dtype=dtype)
    return m.to(dtype)   # older versions may silently ignore `dtype`


def _mem_available_gb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    except Exception:
        pass
    return float("nan")


SR1_VEC, SR1_VEC_META = "e5_fp16.bin", "e5_fp16.json"


SR1_BLOB, SR1_OFFS = "wiki18.blob", "wiki18.offsets.npy"
