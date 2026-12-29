"""Corpus access and E5 retrieval (closed corpus, or exact search over the Wikipedia index)."""
import os, json, time, random
from .config import CFG, DATA, FAKE, SETUP
from .fake import fake_embed
from .utils import SR1_BLOB, SR1_OFFS, SR1_VEC, SR1_VEC_META, _from_pretrained, _mem_available_gb, log, norm_answer, read_jsonl_gz


class BlobCorpus:
    """passage i of wiki-18 (title = first line without quotes, text = the rest), read on demand from the blob.
    Index row i is corpus line i + offset (offset fixed by align_sr1)."""
    def __init__(self):
        import numpy as np
        self.off = np.load(os.path.join(DATA, SR1_OFFS))
        self.f = open(os.path.join(DATA, SR1_BLOB), "rb")
        meta = json.load(open(os.path.join(DATA, SR1_VEC_META)))
        assert "offset" in meta, "run prepare first (corpus/index alignment not checked)"
        self.offset, self.n = int(meta["offset"]), int(meta["n"])
        self.cache = {}
    def __len__(self):
        return self.n
    def __getitem__(self, i):
        i = int(i)
        if i in self.cache:
            return self.cache[i]
        if not 0 <= i < len(self):
            raise IndexError(i)
        j = i + self.offset
        self.f.seek(int(self.off[j]))
        c = json.loads(self.f.read(int(self.off[j + 1] - self.off[j])))["contents"]
        lines = c.split("\n")
        p = dict(title=lines[0].strip().strip('"'), text="\n".join(lines[1:]))
        if len(self.cache) > 200000:
            self.cache.clear()
        self.cache[i] = p
        return p


def load_corpus():
    return BlobCorpus() if SETUP == "sr1" else read_jsonl_gz(os.path.join(DATA, "corpus.jsonl.gz"))


def make_retriever(corpus):
    return FlatRetriever(corpus) if SETUP == "sr1" else Retriever(corpus)


class Retriever:
    """E5-base-v2 dense retrieval over the closed corpus (embeddings kept on the GPU in fp16). Lexical overlap in fake mode."""
    def __init__(self, corpus, build=False):
        self.corpus = corpus
        if FAKE:
            self.toks = [set(norm_answer(p["title"] + " " + p["text"]).split()) for p in corpus]
            return
        import torch
        from transformers import AutoTokenizer, AutoModel
        self.dev = "cuda"
        self.tok = AutoTokenizer.from_pretrained(CFG["retriever"])
        self.enc = _from_pretrained(AutoModel, CFG["retriever"], torch.float16).to(self.dev).eval()
        ep = os.path.join(DATA, "e5_emb.pt")
        if not build and os.path.exists(ep):
            self.emb = torch.load(ep).to(self.dev)
        else:
            t0 = time.time()
            texts = [f"passage: {p['title']}. {p['text']}" for p in corpus]
            self.emb = torch.cat([self._encode(texts[i:i + CFG["e5_bs"]]) for i in range(0, len(texts), CFG["e5_bs"])])
            log(f"[retriever] encoded {len(texts)} passages in {(time.time() - t0) / 60:.1f} min")

    def _encode(self, texts):
        import torch
        b = self.tok(texts, max_length=CFG["e5_maxlen"], padding=True, truncation=True, return_tensors="pt").to(self.dev)
        with torch.no_grad():
            h = self.enc(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
            e = (h * m).sum(1) / m.sum(1).clamp(min=1)
            return torch.nn.functional.normalize(e.float(), dim=-1).half()

    def search(self, queries, k):
        if not queries:
            return []
        if FAKE:
            out = []
            for q in queries:
                qt = set(norm_answer(q).split())
                sc = [len(qt & t) + 1e-6 * random.random() for t in self.toks]
                out.append(sorted(range(len(sc)), key=lambda i: -sc[i])[:k])
            return out
        import torch
        q = torch.cat([self._encode([f"query: {x}" for x in queries[i:i + 256]]) for i in range(0, len(queries), 256)])
        return (q @ self.emb.T).topk(k, dim=-1).indices.tolist()


class FlatRetriever(Retriever):
    """exact inner-product search over the fp16 wiki-18 matrix: each search scans the matrix through the GPU in chunks and keeps
    a running top-k in fp32. The matrix sits in CPU RAM when it fits, otherwise it is memory-mapped from disk (slower)."""
    def __init__(self, corpus):
        import numpy as np, torch
        self.corpus = corpus
        meta = json.load(open(os.path.join(DATA, SR1_VEC_META)))
        self.n, self.d = meta["n"], meta["d"]
        mm = np.memmap(os.path.join(DATA, SR1_VEC), dtype=np.float16, mode="r", shape=(self.n, self.d))
        need = self.n * self.d * 2 / 2**30
        avail = _mem_available_gb()
        t0 = time.time()
        if avail == avail and avail > need + 12:
            self.vec = np.empty((self.n, self.d), np.float16)
            for i in range(0, self.n, 1 << 22):
                self.vec[i:i + (1 << 22)] = mm[i:i + (1 << 22)]
            log(f"[retriever] {self.n} vectors loaded into RAM ({need:.1f} GB) in {(time.time() - t0) / 60:.1f} min")
        else:
            self.vec = mm
            log(f"[retriever] WARNING: only {avail:.0f} GB RAM available for {need:.1f} GB of vectors; searching from disk (slow)")
        self.dev = "cuda" if (not FAKE and torch.cuda.is_available()) else "cpu"
        if not FAKE:
            from transformers import AutoTokenizer, AutoModel
            self.tok = AutoTokenizer.from_pretrained(CFG["retriever"])
            self.enc = _from_pretrained(AutoModel, CFG["retriever"], torch.float16).to(self.dev).eval()

    def _queries(self, queries):
        import torch
        if FAKE:
            return torch.from_numpy(fake_embed(queries, self.d)).to(self.dev)
        return torch.cat([self._encode([f"query: {x}" for x in queries[i:i + 256]]) for i in range(0, len(queries), 256)]).float()

    def search(self, queries, k):
        import numpy as np, torch
        if not queries:
            return []
        q = self._queries(queries)                       # [m, d] fp32, unit norm
        m, R, QB = len(queries), CFG["sr1_scan_rows"], CFG["sr1_qbatch"]
        best_s = torch.full((m, k), -float("inf"), device=self.dev)
        best_i = torch.zeros((m, k), dtype=torch.long, device=self.dev)
        for s0 in range(0, self.n, R):
            chunk = self.vec[s0:s0 + R]
            if not chunk.flags.writeable:   # memory-mapped from disk
                chunk = np.array(chunk)
            blk = torch.from_numpy(chunk).to(self.dev).float()   # [r, d]
            kk = min(k, blk.shape[0])
            for a in range(0, m, QB):
                sc = q[a:a + QB] @ blk.T
                v, ix = sc.topk(kk, dim=1)
                cs = torch.cat([best_s[a:a + QB], v], 1)
                ci = torch.cat([best_i[a:a + QB], ix + s0], 1)
                top = cs.topk(k, dim=1)
                best_s[a:a + QB], best_i[a:a + QB] = top.values, ci.gather(1, top.indices)
                del sc
            del blk
        return best_i.tolist()
