"""Majority vote, evidence-aware voters, and voter diagnostics."""
import collections
from .agent import SEARCH_RE
from .config import CFG
from .utils import f1_tokens, norm_answer, score_answer


def cluster_answers(answers, theta=None):
    """Union-find over normalized answers: same string, or token F1 >= theta (1.0: same string only). Returns cluster id per rollout (-1 = no answer)."""
    theta = CFG["theta"] if theta is None else theta
    keys = [norm_answer(a) if a else "" for a in answers]
    uniq = sorted(set(k for k in keys if k))
    par = {k: k for k in uniq}
    def find(k):
        while par[k] != k:
            par[k] = par[par[k]]
            k = par[k]
        return k
    for i, a in enumerate(uniq):
        for b in uniq[i + 1:]:
            if theta < 1 and f1_tokens(a, b) >= theta:
                par[find(b)] = find(a)
    roots = sorted(set(find(k) for k in uniq))
    rid = {r: j for j, r in enumerate(roots)}
    return [rid[find(k)] if k else -1 for k in keys]


def grounded(t, corpus):
    a = norm_answer(t.answer)
    if not a:
        return False
    return f" {a} " in " " + norm_answer(" ".join(corpus[d]["title"] + " " + corpus[d]["text"] for d in t.docs)) + " "


def batch_answer_marginal(groups):
    """m(s) = (1/N) sum_q share of question q's rollouts whose normalized answer is s (the batch marginal p(a))"""
    N = len(groups)
    m = collections.Counter()
    for grp in groups:
        for t in grp:
            k = norm_answer(t.answer) if t.answer else ""
            if k:
                m[k] += 1.0 / (len(grp) * N)
    return m


def traj_queries(t):
    """the search queries of a trajectory, in order (normalized)"""
    out = []
    for sg in t.segs:
        if sg["kind"] == "gen" and sg.get("text", "").rstrip().endswith("</search>"):
            m = SEARCH_RE.findall(sg["text"])
            if m and m[-1].strip():
                out.append(norm_answer(m[-1]) or m[-1].strip().lower())
    return tuple(out)


def voter_keys(group):
    """two rollouts are the same voter if they issued the same sequence of (normalized) search queries: retrieval is
    deterministic, so they saw the same evidence. Rollouts that never searched share the prior and form one voter."""
    return [traj_queries(t) for t in group]


def independent_support(cl, keys):
    """number of distinct voters per answer cluster, and per-rollout duplicate counts d_i"""
    dcount = collections.Counter(keys)
    sup = collections.defaultdict(set)
    for c, k in zip(cl, keys):
        if c >= 0:
            sup[c].add(k)
    return {c: len(v) for c, v in sup.items()}, [dcount[k] for k in keys]


def group_dependence(group, question):
    """label-free diagnostics of voter dependence: share of rollouts duplicating another rollout's query sequence, mean
    similarity of queries to the question, mean pairwise Jaccard of retrieved passage sets"""
    import difflib
    keys = voter_keys(group)
    dc = collections.Counter(keys)
    dup = sum(1 for k in keys if dc[k] > 1) / len(group)
    nq = norm_answer(question)
    qs = [q for k in keys for q in k]
    copy = float(sum(difflib.SequenceMatcher(None, q, nq).ratio() for q in qs) / len(qs)) if qs else None
    sets = [set(t.docs) for t in group if t.docs]
    jac = [len(a & b) / len(a | b) for i, a in enumerate(sets) for b in sets[i + 1:] if a | b]
    return dup, copy, (float(sum(jac) / len(jac)) if jac else None)


def iv_label(cl, keys, min_votes):
    """the cluster with the most distinct voters (at least min_votes); ties go to the larger raw count"""
    e, _ = independent_support(cl, keys)
    cnt = collections.Counter(c for c in cl if c >= 0)
    cands = [c for c, n in e.items() if n >= min_votes]
    return max(cands, key=lambda c: (e[c], cnt[c], -c)) if cands else None


def majority_label(cl, min_votes):
    """the largest answer cluster (at least min_votes)"""
    cnt = collections.Counter(c for c in cl if c >= 0)
    if not cnt:
        return None
    top, nv = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    return top if nv >= min_votes else None


def evidence_keys(group):
    """two rollouts are the same voter if they retrieved the same set of passages"""
    return [frozenset(t.docs) for t in group]


def same_answer(a, b):
    """would the clustering put these two answers together?"""
    a, b = norm_answer(a or ""), norm_answer(b or "")
    return bool(a and b) and (a == b or (CFG["theta"] < 1 and f1_tokens(a, b) >= CFG["theta"]))


def group_rewards(group, spec, min_votes, extra=None):
    """rewards of one question's rollouts. `extra` holds what the group itself does not give: per-rollout scores (certainty) or
    the teacher's answers. Returns rewards, label (or None), agreement, answer string of the label."""
    kind = spec["reward"]
    cl = cluster_answers([t.answer for t in group])
    cnt = collections.Counter(c for c in cl if c >= 0)
    G = len(group)
    lab, ans = majority_label(cl, min_votes), None
    if kind in ("iv", "iv_soft"):
        keys = evidence_keys(group) if spec.get("voter") == "evidence" else voter_keys(group)
        lab = iv_label(cl, keys, min_votes)
        e, d = independent_support(cl, keys)
        if kind == "iv":     # copies of one voter split its credit
            r = [float(lab is not None and c == lab) / di for c, di in zip(cl, d)]
        else:
            r = [e.get(c, 0) / len(set(keys)) / di for c, di in zip(cl, d)]
    elif kind == "gold":
        r = [score_answer(t.answer, t.q["golds"])[0] for t in group]
    elif kind == "soft":
        r = [cnt[c] / G if c >= 0 else 0.0 for c in cl]
        if spec.get("min_share") and lab is None:      # no two rollouts agree: the question is dropped as too uncertain
            r = [0.0] * G
    elif kind == "certainty":
        r = list(extra)
    elif kind == "teacher":
        tl = cluster_answers(extra)
        top = majority_label(tl, min_votes)
        ans = next((a for a, c in zip(extra, tl) if top is not None and c == top), None)
        r = [float(ans is not None and same_answer(t.answer, ans)) for t in group]
        lab = top
    else:                                              # vote, and siop (whose turn rewards are computed in baselines.py)
        r = [float(lab is not None and c == lab) for c in cl]
    if spec.get("format_reward"):
        r = [x + float(t.answer is not None) for x, t in zip(r, group)]
    if spec.get("len_floor"):                          # answers shorter than the floor earn nothing
        r = [x if len(norm_answer(t.answer or "").split()) >= CFG["len_floor"] else 0.0 for x, t in zip(r, group)]
    agree = cnt.most_common(1)[0][1] / G if cnt else 0.0
    if ans is None and kind != "teacher":
        ans = next((t.answer for t, c in zip(group, cl) if lab is not None and c == lab), None)
    return r, lab, agree, ans
