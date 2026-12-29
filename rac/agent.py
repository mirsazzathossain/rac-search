"""The search agent: prompt, rollouts, vLLM generation."""
import random, re
from .config import CFG, FAKE
from .utils import log


PROMPT = ("Answer the given question. You must conduct reasoning inside <think> and </think> first every time you get new information. "
          "After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> and it will "
          "return the top searched results between <information> and </information>. You can search as many times as your want. "
          "If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, "
          "without detailed illustrations. For example, <answer> Beijing </answer>. Question: {q}\n")


SEARCH_RE = re.compile(r"<search>(.*?)</search>", re.S)


ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.S)


def render_info(docs, corpus):
    body = "\n".join(f"Doc {j + 1}(Title: {corpus[d]['title']}) {corpus[d]['text']}" for j, d in enumerate(docs))
    return f"\n\n<information>{body}</information>\n\n"


class Traj:
    __slots__ = ("q", "segs", "n_search", "answer", "docs", "done")
    def __init__(self, q, prompt_ids):
        self.q = q
        self.segs = [dict(kind="prompt", ids=list(prompt_ids))]   # kind: prompt | gen | info
        self.n_search, self.answer, self.docs, self.done = 0, None, [], False

    def ids(self):
        return [t for s in self.segs for t in s["ids"]]

    def gen_text(self):
        return "".join(s["text"] for s in self.segs if s["kind"] == "gen")


class VLLMGen:
    def __init__(self, seed=0):
        from vllm import LLM
        import torch
        tot = torch.cuda.get_device_properties(0).total_memory / 2**30
        log(f"[vllm] GPU {tot:.0f} GB, memory fraction {CFG['gpu_mem']}")
        self.llm = LLM(model=CFG["model"], gpu_memory_utilization=CFG["gpu_mem"], max_model_len=CFG["max_model_len"],
                       enable_lora=True, max_lora_rank=CFG["lora_r"], max_loras=1, dtype="bfloat16",
                       enable_prefix_caching=True, seed=seed)

    def generate(self, prompts, temperature, lora_path=None, lora_id=None):
        from vllm import SamplingParams
        lreq = None
        if lora_path:
            from vllm.lora.request import LoRARequest
            lreq = LoRARequest(f"a{lora_id}", lora_id, lora_path)
        sp = SamplingParams(temperature=temperature, top_p=1.0, max_tokens=CFG["max_tokens_per_turn"],
                            stop=["</search>", "</answer>"], include_stop_str_in_output=True,
                            logprobs=0 if temperature > 0 else None)
        outs = self.llm.generate([{"prompt_token_ids": p} for p in prompts], sp, lora_request=lreq, use_tqdm=False)
        res = []
        for o in outs:
            c = o.outputs[0]
            ids = list(c.token_ids)
            lps = None
            if c.logprobs:
                lps = [float(d[t].logprob) if t in d else float("nan") for d, t in zip(c.logprobs, ids)]
            res.append((ids, c.text, lps))
        return res

class FakeGen:
    """Scripted policy for dry runs: searches 0 to 3 times, then answers with a word from its evidence or a guess."""
    def __init__(self, tok):
        self.tok = tok

    def generate(self, prompts, temperature, lora_path=None, lora_id=None):
        res = []
        for p in prompts:
            text = self.tok.decode(p)
            q = text.split("Question:")[-1].split("\n")[0].strip()
            if text.rstrip().endswith("<answer>"):   # closed-book prompt
                out = f" {random.choice(['country0', 'country1', 'country2', 'city3'])} </answer>"
                ids = self.tok(out, add_special_tokens=False)["input_ids"]
                res.append((ids, out, [-random.random() for _ in ids]))
                continue
            n_info = text.split("Question:")[-1].count("<information>")
            r = random.random()
            if n_info < 3 and (n_info == 0 and r < 0.8 or r < 0.5):
                words = q.split()
                out = f"<think> need more </think> <search> {' '.join(random.sample(words, min(3, len(words))))} </search>"
            else:
                cands = re.findall(r"(country\d+|city\d+)", text.split("Question:")[-1]) or ["country0", "country1"]
                out = f"<think> found it </think> <answer> {random.choice(cands[-4:])} </answer>"
            ids = self.tok(out, add_special_tokens=False)["input_ids"]
            res.append((ids, out, [-random.random() for _ in ids]))
        return res

class Agent:
    def __init__(self, tok, gen, retriever, corpus):
        self.tok, self.gen, self.ret, self.corpus = tok, gen, retriever, corpus
        self._cache = {}

    def prompt_ids(self, question):
        if question not in self._cache:
            msgs = [{"role": "user", "content": PROMPT.format(q=question)}]
            s = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            self._cache[question] = self.tok(s, add_special_tokens=False)["input_ids"]
        return self._cache[question]

    def info_ids(self, docs):
        return self.tok(render_info(docs, self.corpus), add_special_tokens=False)["input_ids"]

    def rollout(self, questions, n, temperature, lora_path=None, lora_id=None):
        trajs = [Traj(q, self.prompt_ids(q["question"])) for q in questions for _ in range(n)]
        active = list(trajs)
        for turn in range(CFG["max_turns"]):
            if not active:
                break
            outs = self.gen.generate([t.ids() for t in active], temperature, lora_path, lora_id)
            need = []
            for t, (ids, text, lps) in zip(active, outs):
                t.segs.append(dict(kind="gen", ids=ids, text=text, lps=lps))
                if text.rstrip().endswith("</answer>"):
                    m = ANSWER_RE.findall(text)
                    t.answer = m[-1].strip() if m else None
                    t.done = True
                elif text.rstrip().endswith("</search>") and t.n_search < CFG["max_search"]:
                    m = SEARCH_RE.findall(text)
                    query = m[-1].strip() if m else ""
                    if query:
                        need.append((t, query))
                    else:
                        t.done = True
                else:
                    t.done = True
            if need:
                hits = self.ret.search([qq for _, qq in need], CFG["topk"])
                for (t, _), docs in zip(need, hits):
                    ids = self.info_ids(docs)
                    t.segs.append(dict(kind="info", ids=ids, docs=list(docs)))
                    t.docs.extend(docs)
                    t.n_search += 1
                    if len(t.ids()) + CFG["max_tokens_per_turn"] > CFG["max_model_len"]:
                        t.done = True
            active = [t for t in active if not t.done]
        return trajs


def _load_tok():
    from transformers import AutoTokenizer
    if FAKE:
        from transformers import PreTrainedTokenizerFast
        return PreTrainedTokenizerFast.from_pretrained(CFG["model"])
    return AutoTokenizer.from_pretrained(CFG["model"])


def reading_context(t):
    """ids up to the start of the last generated segment: the question, the searches and all retrieved passages"""
    last = max(k for k, s in enumerate(t.segs) if s["kind"] == "gen")
    return [x for s in t.segs[:last] for x in s["ids"]]


def read_with(gen, trajs, temperature, lora_path=None, lora_id=None):
    """replace every rollout's last turn by one written by another policy (no adapter: the frozen base model)"""
    outs = gen.generate([reading_context(t) for t in trajs], temperature, lora_path, lora_id)
    for t, (ids, text, lps) in zip(trajs, outs):
        last = max(k for k, s in enumerate(t.segs) if s["kind"] == "gen")
        t.segs = t.segs[:last] + [dict(kind="gen", ids=ids, text=text, lps=lps)]
        m = ANSWER_RE.findall(text) if text.rstrip().endswith("</answer>") else []
        t.answer = m[-1].strip() if m else None
    return trajs
