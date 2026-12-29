"""Label-free GRPO for a search agent. The arms (config.ARMS) differ in the reward, in where a KL penalty acts and in small extras.

One GPU holds both vLLM (rollouts) and a PEFT copy of the policy (updates); the adapter is reloaded into vLLM every step.
Every run is mirrored to a private Hugging Face dataset repo and resumes from its last checkpoint there."""
import collections, contextlib, glob, json, math, os, random, shutil, time
from .agent import Agent, FakeGen, VLLMGen, _load_tok, read_with
from .baselines import reading_log_ratio, self_certainty, siop_advantages
from .config import ARMS, CFG, DATA, EVAL_SETS, FAKE, ROOT, run_name
from .hub import Hub
from .retriever import load_corpus, make_retriever
from .rewards import batch_answer_marginal, grounded, group_dependence, group_rewards
from .tokens import _logits_batch, _pack, answer_token_positions, final_segment_positions, kl_positions, layout
from .utils import _from_pretrained, append_jsonl, log, mkd, norm_answer, read_jsonl, read_jsonl_gz, score_answer, set_log, write_jsonl_gz

LOG_FILES = ["heartbeat.json", "train_log.jsonl", "eval.jsonl", "log.txt", "samples.txt", "config.json", "DONE", "eval/*.jsonl.gz"]


def _mean(v):
    return float(sum(v) / len(v)) if v else None


class Trainer:
    def __init__(self, arm, seed):
        import numpy as np, torch
        self.arm, self.seed, self.spec = arm, seed, ARMS[arm]
        self.name = run_name(arm, seed)
        self.rdir = mkd(os.path.join(ROOT, CFG["runs_dir"], self.name))
        set_log(os.path.join(self.rdir, "log.txt"))
        self.hub = Hub(CFG["hf_repo"])
        self.hub_path = f"{CFG['runs_dir']}/{self.name}"
        self._resume_from_hub()
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        self.corpus = load_corpus()
        self.train_q = read_jsonl_gz(os.path.join(DATA, "train.jsonl.gz"))
        self.eval_q = read_jsonl_gz(os.path.join(DATA, "eval.jsonl.gz"))
        with open(os.path.join(self.rdir, "config.json"), "w") as f:
            json.dump(dict(CFG, arm=arm, seed=seed, spec=self.spec), f, indent=1)
        self.tok = _load_tok()
        self.gen = FakeGen(self.tok) if FAKE else VLLMGen(seed)   # vLLM first: it reserves its share of the GPU
        self.agent = Agent(self.tok, self.gen, make_retriever(self.corpus), self.corpus)
        self._build_model()
        self.step, self.lora_path = 0, None
        st = os.path.join(self.rdir, "state.json")
        if os.path.exists(st):
            self.step = json.load(open(st))["step"]
            self._load_adapter(os.path.join(self.rdir, "ckpt"))
            log(f"[train {self.name}] resumed at step {self.step}")

    def _build_model(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.dev == "cuda" else torch.float32
        base = _from_pretrained(AutoModelForCausalLM, CFG["model"], dtype).to(self.dev)
        base.config.use_cache = False
        if self.dev == "cuda":
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            base.enable_input_require_grads()
        lc = LoraConfig(r=CFG["lora_r"], lora_alpha=CFG["lora_alpha"], lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        self.model = get_peft_model(base, lc)
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.layers = [m for m in base.modules() if type(m).__name__.endswith("DecoderLayer")]
        if self.dev == "cuda":
            self._fit_memory()
        self.opt = torch.optim.AdamW(self.params, lr=CFG["lr"], weight_decay=0.0)
        self.ema = [p.detach().clone() for p in self.params] if self.spec.get("ema") else None

    # ---------------------------------------------------------------- speed: recompute activations only where memory is short
    def _keep(self, k):
        """the first k layers keep their activations; the gradients are the same either way"""
        for i, m in enumerate(self.layers):
            m.gradient_checkpointing = i >= k
        self.kept = k

    def _fit_memory(self):
        """largest number of layers that can keep their activations for a full micro-batch with 5 GB to spare"""
        import torch
        n, want = len(self.layers), CFG["keep_activations"]
        if not n or not hasattr(self.layers[0], "gradient_checkpointing"):
            self.layers, self.kept = [], 0
            log("[speed] this transformers version sets recomputation for the whole model only; keeping it on")
            return
        for k in ([want] if want != "auto" else [n, 3 * n // 4, n // 2, n // 4, 0]):
            self._keep(k)
            ok = True
            try:
                L = CFG["train_budget"] // 6
                seqs = [[(7 * i + j) % 5000 + 10 for j in range(L)] for i in range(6)]
                loss = sum(x.float().logsumexp(-1).sum() for x in _logits_batch(self.model, seqs, [list(range(L // 2, L))] * 6))
                loss.backward()
                del loss
                ok = torch.cuda.mem_get_info()[0] > 5 * 2 ** 30
            except torch.cuda.OutOfMemoryError:
                ok = False
            self.model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            if ok:
                break
        log(f"[speed] {self.kept} of {n} layers keep their activations")

    # ---------------------------------------------------------------- EMA copy of the adapter (Co-rewarding, EMA anchor)
    @contextlib.contextmanager
    def _ema_weights(self):
        """the model with the EMA adapter; the trained adapter is put back unchanged"""
        live = [p.data for p in self.params]
        for p, e in zip(self.params, self.ema):
            p.data = e
        try:
            yield
        finally:
            for p, d in zip(self.params, live):
                p.data = d

    def _update_ema(self):
        lo, hi = CFG["ema_start"], CFG["ema_end"]
        a = 1 - (hi - lo) / 2 * (1 + math.cos(math.pi * min(self.step, CFG["steps"]) / CFG["steps"]))
        for e, p in zip(self.ema, self.params):
            e.mul_(a).add_(p.detach(), alpha=1 - a)

    def _reference(self):
        return self._ema_weights() if self.spec.get("kl_ref") == "ema" else self.model.disable_adapter()

    # ---------------------------------------------------------------- saving and resuming (Hugging Face only)
    def _resume_from_hub(self):
        """use the hub's copy unless the local one is at least as far (a server keeps its disk; the run may have moved on elsewhere)"""
        st = os.path.join(self.rdir, "state.json")
        files = [f for f in self.hub.files() if f.startswith(self.hub_path + "/")]   # raises if the hub is unreachable
        if f"{self.hub_path}/state.json" in files:
            tmp = os.path.join(ROOT, "hub_state")
            self.hub.pull([f"{self.hub_path}/state.json"], tmp)
            far = json.load(open(os.path.join(tmp, self.hub_path, "state.json")))["step"]
            if os.path.exists(st) and json.load(open(st))["step"] >= far:
                return
        elif os.path.exists(st):
            return
        if files:
            shutil.rmtree(self.rdir, ignore_errors=True); mkd(self.rdir)
            self.hub.pull([self.hub_path + "/*", self.hub_path + "/**"], ROOT, ignore=[self.hub_path + "/ckpts/*"])
            log(f"[train {self.name}] pulled {len(files)} files from the hub")
            if os.path.exists(st) and not os.path.exists(os.path.join(self.rdir, "ckpt", "adapter_model.safetensors")):
                raise RuntimeError("state.json pulled without its checkpoint; refusing to resume")

    def _load_adapter(self, path):
        import torch
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        res = set_peft_model_state_dict(self.model, load_file(os.path.join(path, "adapter_model.safetensors")))
        bad = list(getattr(res, "unexpected_keys", []) or [])
        assert not bad, f"adapter keys not loaded: {bad[:5]}"
        op = os.path.join(path, "optimizer.pt")
        if os.path.exists(op):
            self.opt.load_state_dict(torch.load(op, map_location=self.dev))
        else:
            log("[train] no optimizer state in the checkpoint; AdamW restarts")
        if self.ema is not None:
            self.ema = [e.to(p) for e, p in zip(torch.load(os.path.join(path, "ema.pt"), map_location=self.dev), self.params)]
        self.lora_path = self._export_adapter()

    def _export_adapter(self):
        """write the current adapter where vLLM loads it from"""
        p = os.path.join(ROOT, "lora_tmp", self.name, f"step{self.step:04d}")
        shutil.rmtree(p, ignore_errors=True)
        self.model.save_pretrained(p)
        for old in glob.glob(os.path.join(ROOT, "lora_tmp", self.name, "step*")):
            if old != p:
                shutil.rmtree(old, ignore_errors=True)
        return p

    def _checkpoint(self):
        """adapter + optimizer, swapped in atomically; state.json is written last"""
        import torch
        ck, tmp, old = (os.path.join(self.rdir, x) for x in ("ckpt", "ckpt.tmp", "ckpt.old"))
        shutil.rmtree(tmp, ignore_errors=True)
        self.model.save_pretrained(tmp)
        torch.save(self.opt.state_dict(), os.path.join(tmp, "optimizer.pt"))
        if self.ema is not None:
            torch.save([e.cpu() for e in self.ema], os.path.join(tmp, "ema.pt"))
        shutil.rmtree(old, ignore_errors=True)
        if os.path.exists(ck):
            os.replace(ck, old)
        os.replace(tmp, ck)
        shutil.rmtree(old, ignore_errors=True)
        if CFG["step_ckpts"]:             # named copy of this step's adapter; the optimizer stays with the latest checkpoint only
            dst = mkd(os.path.join(self.rdir, "ckpts", f"step{self.step:04d}"))
            for f in ("adapter_config.json", "adapter_model.safetensors"):
                shutil.copy(os.path.join(ck, f), os.path.join(dst, f))
        st = os.path.join(self.rdir, "state.json")
        with open(st + ".tmp", "w") as f:
            json.dump(dict(step=self.step), f)
        os.replace(st + ".tmp", st)

    def _out_of_time(self):
        """true if the next step (and the evaluation due after it) might not fit before the session's deadline"""
        end = CFG.get("deadline")
        if not end:
            return False
        need = 1.5 * self.t_step + (1.3 * self.t_eval if (self.step + 1) % CFG["eval_every"] == 0 else 0)
        return time.time() + need > end

    def push(self, ckpt=False, stopped=False):
        """state.json goes up only together with its checkpoint, so the two always match on the hub"""
        with open(os.path.join(self.rdir, "heartbeat.json"), "w") as f:      # tells `next` in other sessions that this run is alive
            json.dump(dict(time=time.time(), step=self.step, owner=os.environ.get("RAC_OWNER"), stopped=stopped), f)
        ck = ["ckpt/*"] if CFG["hub_optimizer"] else ["ckpt/adapter_*", "ckpt/README.md", "ckpt/ema.pt"]
        ok = self.hub.push(self.rdir, self.hub_path, LOG_FILES + (ck + ["ckpts/*/*", "state.json"] if ckpt else []))
        if ok and ckpt:                    # the named copies are stored now; this disk keeps only the latest checkpoint
            shutil.rmtree(os.path.join(self.rdir, "ckpts"), ignore_errors=True)
        return ok

    # ---------------------------------------------------------------- one update
    def _lora(self):
        return (self.lora_path, self.step + 1) if self.lora_path else (None, None)

    def _rollout(self, qs, n, temperature):
        trajs = self.agent.rollout(qs, n, temperature, *self._lora())
        return read_with(self.gen, trajs, temperature) if self.spec.get("frozen_reader") else trajs

    def _teacher_answers(self, qs):
        """answers of the EMA teacher's own rollouts, one list per question"""
        G, p = CFG["group"], os.path.join(ROOT, "lora_tmp", self.name + "_ema")
        shutil.rmtree(p, ignore_errors=True)
        with self._ema_weights():
            self.model.save_pretrained(p)
        t = self.agent.rollout(qs, G, CFG["temperature"], p, 10 ** 6 + self.step)
        return [[x.answer for x in t[g:g + G]] for g in range(0, len(t), G)]

    def _extra(self, qs, trajs):
        """per-group inputs of the reward that need the model"""
        G, kind = CFG["group"], self.spec["reward"]
        if kind == "teacher":
            return self._teacher_answers(qs)
        if kind == "certainty":
            c = self_certainty(self.model, trajs)
            return [c[g:g + G] for g in range(0, len(c), G)]
        return [None] * len(qs)

    def _rewards(self, qs, trajs):
        """one advantage per rollout, and the statistics to log"""
        import numpy as np
        G, A, S, spec = CFG["group"], [], collections.defaultdict(list), self.spec
        extra = self._extra(qs, trajs)
        ratio = reading_log_ratio(self.model, trajs) if spec.get("kl_in_reward") else None
        for n, g0 in enumerate(range(0, len(trajs), G)):
            grp = trajs[g0:g0 + G]
            r, lab, agree, ans = group_rewards(grp, spec, CFG["min_votes"], extra[n])
            r = np.asarray(r, float)
            gr = [float(grounded(t, self.corpus)) for t in grp]
            if spec.get("copy_penalty"):              # answers that appear verbatim in the rollout's own passages pay a fee
                r = r - CFG["copy_penalty"] * np.asarray(gr)
            if ratio is not None:
                r = r - CFG["kl_beta"] * np.asarray(ratio[g0:g0 + G])
            a = r - r.mean()
            if spec.get("std_norm") and r.std() > 1e-8:
                a = a / r.std()
            A += a.tolist()
            dup, copy, jac = group_dependence(grp, grp[0].q["question"])
            S["reward"] += r.tolist()
            S["acc"] += [score_answer(t.answer, t.q["golds"])[2] for t in grp]
            S["agreement"].append(agree)
            S["labeled"].append(float(lab is not None))
            S["dead"].append(float(np.all(a == 0)))
            S["dup"].append(dup)
            S["grounded"] += gr
            if lab is not None and ans is not None:
                S["maj_correct"].append(score_answer(ans, grp[0].q["golds"])[2])
            if copy is not None:
                S["q_copy"].append(copy)
            if jac is not None:
                S["doc_jacc"].append(jac)
        return A, S

    def _sampler_logps(self, t, pos):
        """log-probabilities recorded by vLLM at the generated positions, for truncated importance weights"""
        o, lp = 0, {}
        for s in t.segs:
            if s["kind"] == "gen" and s.get("lps"):
                lp.update({o + j: v for j, v in enumerate(s["lps"])})
            o += len(s["ids"])
        return [lp.get(p, float("nan")) for p in pos] if lp else None

    def _items(self, trajs, adv):
        """one tuple per scored rollout: (rollout, positions, KL positions, entropy positions, advantage per position). A rollout
        without policy gradient still pays the penalties, so then only the penalized positions are scored."""
        out, spec = [], self.spec
        for i, (t, a) in enumerate(zip(trajs, adv)):
            pos = layout(t)[0]
            kp = sorted(kl_positions(t, spec["kl"], self.tok)) if spec.get("kl") else []
            ep = sorted(final_segment_positions(t)) if spec.get("ent_bonus") else []
            skip = {"answer": answer_token_positions(t, self.tok), "read": final_segment_positions(t)}[spec["mask"]] if spec.get("mask") else ()
            if isinstance(a, list):        # one advantage per turn
                turn = [a[n] for n, s in enumerate(x for x in t.segs if x["kind"] == "gen") for _ in s["ids"]]
            else:
                turn = [a] * len(pos)
            at = {p: 0.0 if p in skip else x for p, x in zip(pos, turn)}
            use = pos if any(x != 0 for x in turn) else sorted(set(kp) | set(ep))
            if use:
                out.append((i, use, kp, ep, [at[p] for p in use]))
        return out

    def train_step(self):
        import torch
        t0 = time.time()
        qs = random.Random(7919 * self.seed + self.step).sample(self.train_q, CFG["batch_q"])
        trajs = self._rollout(qs, CFG["group"], CFG["temperature"])
        t_gen = time.time() - t0
        A, S = self._rewards(qs, trajs)
        if self.spec["reward"] == "siop":
            A = siop_advantages(self.model, self.tok, trajs, CFG["group"])
        N = max(1, sum(len(layout(t)[0]) for t in trajs))      # all generated tokens: the denominator of every loss term
        items, ids = self._items(trajs, A), [t.ids() for t in trajs]
        beta, items_done = self.spec.get("beta", CFG["kl_beta"]), False
        self.model.train()
        try:
            tis, mism, kls = self._accumulate(trajs, items, ids, N, beta)
        except torch.cuda.OutOfMemoryError:
            if not self.kept:
                raise
            log("[speed] out of memory: recomputing activations in every layer from now on; this update is redone")
            self._keep(0)
        else:
            items_done = True
        if not items_done:
            self.opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            tis, mism, kls = self._accumulate(trajs, items, ids, N, beta)
        gn = torch.nn.utils.clip_grad_norm_(self.params, CFG["grad_clip"]).item() if items else 0.0
        for pg in self.opt.param_groups:
            pg["lr"] = CFG["lr"] * min(1.0, (self.step + 1) / max(1, CFG["warmup_steps"]))
        if items:
            self.opt.step()
        self.step += 1
        if self.ema is not None:
            self._update_ema()
        self.lora_path = self._export_adapter()
        self._log_step(trajs, S, N, gn, tis, mism, kls, t_gen, time.time() - t0)

    def _accumulate(self, trajs, items, ids, N, beta):
        """gradients of the loss over all micro-batches"""
        import torch
        import torch.nn.functional as F
        self.opt.zero_grad(set_to_none=True)
        tis, mism, kls = [], [], []
        for mb in _pack([len(ids[it[0]]) for it in items], CFG["train_budget"]):
            sel = [items[j] for j in mb]
            logits = _logits_batch(self.model, [ids[it[0]] for it in sel], [it[1] for it in sel])
            ref, anchored = {}, [(it[0], it[2]) for it in sel if it[2]]
            if anchored:
                with torch.no_grad(), self._reference():
                    ref = dict(zip([i for i, _ in anchored],
                                   _logits_batch(self.model, [ids[i] for i, _ in anchored], [kp for _, kp in anchored])))
            loss = 0.0
            for (i, pos, kp, ep, adv), lg in zip(sel, logits):
                tgt = torch.tensor([ids[i][p] for p in pos], device=lg.device)
                logp = -F.cross_entropy(lg.float(), tgt, reduction="none")
                w = torch.ones_like(logp)
                v = self._sampler_logps(trajs[i], pos)
                if CFG["tis_cap"] and v is not None:
                    v = torch.tensor(v, device=logp.device)
                    ok = torch.isfinite(v)
                    w = torch.where(ok, torch.exp(logp.detach() - v), torch.ones_like(v)).clamp(max=CFG["tis_cap"])
                    tis.append(w.mean().item())
                    if ok.any():
                        mism.append((logp.detach() - v)[ok].abs().mean().item())
                loss = loss - (w * torch.tensor(adv, device=logp.device, dtype=logp.dtype) * logp).sum() / N
                at = {p: k for k, p in enumerate(pos)}
                if i in ref:        # k3 estimator of the KL to the reference model, per anchored token
                    ix = torch.tensor([at[p] for p in kp], device=logp.device)
                    d = -F.cross_entropy(ref[i].float(), tgt[ix], reduction="none") - logp[ix]
                    k3 = torch.exp(d) - d - 1.0
                    loss = loss + beta * k3.sum() / N
                    kls.append(k3.detach().mean().item())
                if ep:
                    lp = torch.log_softmax(lg[torch.tensor([at[p] for p in ep], device=lg.device)].float(), -1)
                    loss = loss + CFG["ent_coef"] * (lp.exp() * lp).sum() / N
            loss.backward()
            del logits, ref, loss
        return tis, mism, kls

    def _log_step(self, trajs, S, N, gn, tis, mism, kls, t_gen, t_all):
        G = CFG["group"]
        answered = [t for t in trajs if t.answer is not None and norm_answer(t.answer)]
        marg = batch_answer_marginal([trajs[g:g + G] for g in range(0, len(trajs), G)])
        st = dict(step=self.step, **{k: _mean(S[k]) for k in ("reward", "acc", "maj_correct", "agreement", "labeled", "dead", "dup",
                                                              "q_copy", "doc_jacc", "grounded")},
                  searches=_mean([t.n_search for t in trajs]), answered=_mean([float(t.answer is not None) for t in trajs]),
                  distinct=len(marg) / max(1, len(answered)), ans_words=_mean([len(norm_answer(t.answer).split()) for t in answered]),
                  gen_tokens=N, grad_norm=gn, tis=_mean(tis), mismatch=_mean(mism), kl=_mean(kls),
                  t_gen=round(t_gen, 1), t_all=round(t_all, 1))
        append_jsonl(os.path.join(self.rdir, "train_log.jsonl"), st)
        if self.step % 5 == 0 or self.step == 1:
            f = lambda k, n=2: "-" if st[k] is None else f"{st[k]:.{n}f}"
            log(f"[train {self.name}] {self.step}/{CFG['steps']} acc {f('acc')} label {f('maj_correct')} agree {f('agreement')} "
                f"dead {f('dead')} searches {f('searches')} words {f('ans_words', 1)} distinct {f('distinct')} dup {f('dup')} "
                f"kl {f('kl', 4)} gn {f('grad_norm')} | {t_all:.0f}s")

    # ---------------------------------------------------------------- greedy evaluation on held-out questions
    def evaluate(self):
        t0 = time.time()
        trajs = self._rollout(self.eval_q, 1, 0.0)
        rows = []
        for t in trajs:
            em, f1, acc = score_answer(t.answer, t.q["golds"])
            titles = set(self.corpus[d]["title"] for d in t.docs)
            gt = t.q.get("gold_titles")
            rows.append(dict(set=t.q["set"], qid=t.q["qid"], hops=t.q["hops"], answer=t.answer, em=em, f1=f1, acc=acc,
                             n_search=t.n_search, answered=float(t.answer is not None), n_docs=len(set(t.docs)),
                             gold_all=float(all(g in titles for g in gt)) if gt else None,
                             grounded=float(grounded(t, self.corpus))))
        write_jsonl_gz(os.path.join(self.rdir, "eval", f"step{self.step:04d}.jsonl.gz"), rows)
        summ = {s: {k: _mean([r[k] for r in rows if r["set"] == s and r[k] is not None])
                    for k in ("acc", "em", "f1", "n_search", "answered", "gold_all", "grounded")}
                for s in EVAL_SETS if any(r["set"] == s for r in rows)}
        append_jsonl(os.path.join(self.rdir, "eval.jsonl"), dict(step=self.step, final=self.step >= CFG["steps"], summary=summ))
        with open(os.path.join(self.rdir, "samples.txt"), "a") as f:
            for t in trajs[:CFG["n_samples_log"]]:
                f.write(f"===== step {self.step} {t.q['qid']} gold={t.q['golds'][:3]}\n{self.tok.decode(t.ids()[len(t.segs[0]['ids']):])}\n")
        log(f"[eval {self.name} step {self.step}] mean acc {_mean([v['acc'] for v in summ.values()]):.3f} em "
            f"{_mean([v['em'] for v in summ.values()]):.3f} | " + " ".join(f"{s} {v['acc']:.3f}" for s, v in summ.items()) +
            f" ({(time.time() - t0) / 60:.1f} min)")

    def run(self):
        done = {e["step"] for e in read_jsonl(os.path.join(self.rdir, "eval.jsonl"))}
        flag = os.path.join(self.rdir, "DONE")
        if os.path.exists(flag):
            if self.step >= CFG["steps"]:
                log(f"[train {self.name}] already finished; hub upload {'OK' if self.push(ckpt=True) else 'FAILED'}")
                return
            os.remove(flag)
        t0, self.t_step, self.t_eval = time.time(), 150.0, 900.0
        while True:
            due = self.step % CFG["eval_every"] == 0 and self.step >= CFG["eval_from"]
            if (due or self.step >= CFG["steps"]) and self.step not in done:
                t1 = time.time()
                self.evaluate(); done.add(self.step)
                self.t_eval = time.time() - t1
                self.push()
            if self.step >= CFG["steps"]:
                break
            if self._out_of_time():
                self._checkpoint()
                if not self.push(ckpt=True, stopped=True):
                    raise RuntimeError("could not upload the checkpoint before the session limit")
                log(f"[train {self.name}] session limit: saved at step {self.step}; the next session continues from here")
                raise SystemExit(75)
            t1 = time.time()
            self.train_step()
            self.t_step = max(time.time() - t1, 0.7 * self.t_step)
            if self.step % CFG["ckpt_every"] == 0:
                self._checkpoint(); self.push(ckpt=True)
            elif self.step % CFG["push_every"] == 0:
                self.push()
        self._checkpoint()
        with open(flag, "w") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S"))
        ok = self.push(ckpt=True, stopped=True)
        log(f"[train {self.name}] finished in {(time.time() - t0) / 60:.1f} min; hub upload {'OK' if ok else 'FAILED'}")
        if not ok:
            raise RuntimeError("the final upload failed; do not close this session. Run the same command again to retry")
