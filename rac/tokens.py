"""Token positions (search turns, reading turn, answer span) and batched logits."""


def layout(t):
    """positions of generated tokens, of the first information block, and of answer-content tokens."""
    pos, first_info, o = [], None, 0
    for s in t.segs:
        n = len(s["ids"])
        if s["kind"] == "gen":
            pos.extend(range(o, o + n))
        elif s["kind"] == "info" and first_info is None:
            first_info = o
        o += n
    return pos, first_info


def answer_token_positions(t, tok):
    """positions of tokens inside <answer>...</answer> of the final generated segment (approximate, via offsets)."""
    o, last = 0, None
    for s in t.segs:
        if s["kind"] == "gen":
            last = (o, s)
        o += len(s["ids"])
    if last is None or t.answer is None:
        return set()
    start, s = last
    pieces = [tok.decode([tid]) for tid in s["ids"]]
    text = "".join(pieces)
    a0 = text.rfind("<answer>")
    if a0 < 0:
        return set()
    c0 = a0 + len("<answer>")
    c1 = text.find("</answer>", c0)
    c1 = len(text) if c1 < 0 else c1
    out, pos = set(), 0
    for j, pc in enumerate(pieces):   # tokens lying fully inside the answer content (closing-tag pieces excluded)
        b, e = pos, pos + len(pc)
        if b >= c0 - 1 and e <= c1 and pc.strip():
            out.add(start + j)
        pos = e
    return out


def final_segment_positions(t):
    """positions of the last generated segment (the answer turn)."""
    o, last = 0, []
    for s in t.segs:
        n = len(s["ids"])
        if s["kind"] == "gen":
            last = list(range(o, o + n))
        o += n
    return set(last)


def kl_positions(t, where, tok=None):
    """generated positions the KL penalty acts on (see config.ARMS)"""
    pos, read = set(layout(t)[0]), final_segment_positions(t)
    if where == "all":
        return pos
    if where == "read":
        return read
    if where == "search":
        return pos - read
    ans = answer_token_positions(t, tok)
    return {"answer": ans, "read_noanswer": read - ans, "all_noanswer": pos - ans}[where]


def _logits_at(model, ids, positions):
    """logits predicting the tokens at `positions` (computed at positions-1), only for those positions."""
    import torch
    dev = next(model.parameters()).device
    x = torch.tensor([ids], device=dev)
    keep = torch.tensor([p - 1 for p in positions], device=dev)
    try:
        out = model(input_ids=x, logits_to_keep=keep, use_cache=False)
    except TypeError:
        out = model(input_ids=x, use_cache=False)
    lg = out.logits[0]
    if lg.shape[0] != len(positions):   # older transformers ignore logits_to_keep and return every position
        lg = lg[keep]
    return lg


def _logits_batch(model, seqs, positions):
    """logits predicting positions[i] of seqs[i] for a right-padded micro-batch; list of [n_i, V] tensors.
    Runs the decoder body once and applies the LM head only at the requested positions."""
    import torch
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    body, head = getattr(base, "model", None), getattr(base, "lm_head", None)
    if len(seqs) == 1 or body is None or head is None:
        return [_logits_at(model, s, p) for s, p in zip(seqs, positions)]
    dev = next(model.parameters()).device
    L = max(len(x) for x in seqs)
    x = torch.zeros((len(seqs), L), dtype=torch.long, device=dev)
    for i, sq in enumerate(seqs):
        x[i, :len(sq)] = torch.tensor(sq, device=dev)
    # no attention mask: padding is on the right and attention is causal, so no real token ever sees it, and without a mask
    # PyTorch can use its fastest attention kernel
    h = body(input_ids=x, use_cache=False).last_hidden_state
    rows = torch.cat([torch.full((len(p),), i, dtype=torch.long, device=dev) for i, p in enumerate(positions)])
    cols = torch.cat([torch.tensor([q - 1 for q in p], dtype=torch.long, device=dev) for p in positions])
    return list(torch.split(head(h[rows, cols]), [len(p) for p in positions]))


def _pack(lengths, budget):
    """micro-batches (lists of indices, sorted by length) whose padded size n * max_len stays within `budget` tokens."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    batches, cur, mx = [], [], 0
    for i in order:
        m = max(mx, lengths[i])
        if cur and m * (len(cur) + 1) > budget:
            batches.append(cur)
            cur, m = [], lengths[i]
        cur.append(i)
        mx = m
    if cur:
        batches.append(cur)
    return batches
