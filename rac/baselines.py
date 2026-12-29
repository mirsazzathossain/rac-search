"""Quantities the published label-free baselines need from the model: self-certainty (Intuitor), log-ratios to the base model
(KL in the reward) and the turn-level potentials of SIOP."""
import numpy as np
from .config import CFG
from .rewards import cluster_answers
from .tokens import _logits_batch, _pack, final_segment_positions, layout


def _each(model, seqs, positions, budget):
    """yields (index, logits at positions) over micro-batches, no gradient"""
    import torch
    idx = [i for i, p in enumerate(positions) if p]
    with torch.no_grad():
        for mb in _pack([len(seqs[i]) for i in idx], budget):
            ii = [idx[j] for j in mb]
            for i, lg in zip(ii, _logits_batch(model, [seqs[i] for i in ii], [positions[i] for i in ii])):
                yield i, lg


def _logp(lg, targets):
    import torch
    import torch.nn.functional as F
    return -F.cross_entropy(lg.float(), torch.tensor(targets, device=lg.device), reduction="none")


def self_certainty(model, trajs):
    """mean over generated tokens of KL(uniform || policy) = logsumexp(z) - mean(z) - log V, z the logits"""
    import math, torch
    ids, out = [t.ids() for t in trajs], [0.0] * len(trajs)
    for i, lg in _each(model, ids, [layout(t)[0] for t in trajs], CFG["train_budget"]):
        v = [(torch.logsumexp(c, -1) - c.mean(-1)).sum().item() for c in (x.float() for x in lg.split(128))]
        out[i] = sum(v) / lg.shape[0] - math.log(lg.shape[-1])
    return out


def reading_log_ratio(model, trajs):
    """sum over the reading turn of log pi(y) - log pi_base(y)"""
    ids, pos = [t.ids() for t in trajs], [sorted(final_segment_positions(t)) for t in trajs]
    tgt = [[x[p] for p in pp] for x, pp in zip(ids, pos)]
    a, b = [0.0] * len(trajs), [0.0] * len(trajs)
    for i, lg in _each(model, ids, pos, CFG["train_budget"]):
        a[i] = _logp(lg, tgt[i]).sum().item()
    with model.disable_adapter():
        for i, lg in _each(model, ids, pos, CFG["train_budget"]):
            b[i] = _logp(lg, tgt[i]).sum().item()
    return [x - y for x, y in zip(a, b)]


def siop_advantages(model, tok, trajs, G):
    """Self-Induced Outcome Potential, with the answer clusters of this paper and no entailment model (their eta = 0) and one
    reference answer per cluster. For a rollout in cluster c with share q(c), turn t earns
    q(c) * [log p(ref | prefix_t) - log p(ref | prefix_{t-1})], the last turn also earns q(c); rewards are standardized over all
    turns of the question and a turn's advantage is the sum of its own and later rewards. One list of turn advantages per rollout."""
    seqs, pos, tgt, key, share = [], [], [], [], [0.0] * len(trajs)
    for g0 in range(0, len(trajs), G):
        grp = trajs[g0:g0 + G]
        cl = cluster_answers([t.answer for t in grp])
        for k, (t, c) in enumerate(zip(grp, cl)):
            if c < 0:
                continue
            share[g0 + k] = sum(x == c for x in cl) / G
            ref = next(u.answer for u, x in zip(grp, cl) if x == c)
            tail = tok(f"<answer> {ref} </answer>", add_special_tokens=False)["input_ids"]
            gens = [j for j, s in enumerate(t.segs) if s["kind"] == "gen"]
            last = t.segs[gens[-1]]
            before = tok(last["text"].rsplit("<answer>", 1)[0], add_special_tokens=False)["input_ids"]
            pre = [t.segs[0]["ids"]] + [[x for s in t.segs[:j] for x in s["ids"]] for j in gens[1:]]
            pre.append([x for s in t.segs[:gens[-1]] for x in s["ids"]] + before)      # after the final reasoning, before the answer
            for n, p in enumerate(pre):
                seqs.append(p + tail); pos.append(list(range(len(p), len(p) + len(tail)))); tgt.append(tail); key.append((g0 + k, n))
    lp = {}
    for i, lg in _each(model, seqs, pos, CFG["fwd_budget"]):
        lp[key[i]] = _logp(lg, tgt[i]).sum().item()
    lam, out = CFG["siop_lambda"], []
    for g0 in range(0, len(trajs), G):
        R = []
        for i in range(g0, g0 + G):
            T = sum(s["kind"] == "gen" for s in trajs[i].segs)
            r = [lam * share[i] * (lp[(i, n + 1)] - lp[(i, n)]) if (i, 0) in lp else 0.0 for n in range(T)]
            r[-1] += (1 - lam) * share[i]
            R.append(r)
        flat = np.array([x for r in R for x in r])
        sd = flat.std()
        for r in R:
            z = (np.array(r) - flat.mean()) / sd if sd > 1e-8 else np.zeros(len(r))
            out.append(np.cumsum(z[::-1])[::-1].tolist())
    return out
