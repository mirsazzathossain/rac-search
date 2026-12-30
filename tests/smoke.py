"""End-to-end test on a toy model and synthetic data. No GPU, network or Hugging Face account needed. About 5 minutes."""
import json, os, shutil, tempfile, time
from .test_queue import main as queue
from .toy import build


def main():
    import torch
    from rac.__main__ import worker
    from rac.config import ARMS
    queue()
    tmp = tempfile.mkdtemp(prefix="rac_smoke_")
    base = dict(fake=True, model=build(os.path.join(tmp, "toy")), local_root=os.path.join(tmp, "w"), lr=1e-2, eval_every=2, ckpt_every=50,
                steps=4, runs_dir="runs7b", judge_model="toy")
    step = lambda n: json.load(open(f"{base['local_root']}/runs7b/{n}/state.json"))["step"]
    worker(base, "prepare")
    for arm in ARMS:
        assert worker(base, "train", arm, 1) and step(f"{arm}_s1") == 4, arm
    # a session limit: the run saves itself, stops, and continues in a new session from Hugging Face alone
    for arm in ("vote_iv_rkl", "corewarding"):
        assert not worker(dict(base, deadline=time.time() + 1), "train", arm, 2)
        shutil.rmtree(f"{base['local_root']}/runs7b/{arm}_s2")
        assert worker(base, "train", arm, 2) and step(f"{arm}_s2") == 4
    worker(dict(base, kl_beta=0.08), "train", "vote_iv_rkl", 1)
    worker(dict(base, theta=1.0, min_votes=3), "train", "vote_iv_rkl", 1)
    assert step("vote_iv_rkl_b0.08_s1") == step("vote_iv_rkl_t1_m3_s1") == 4
    worker(base, "swap", "base", "vote_s1@4", "vote_iv_rkl_s1@4")
    worker(base, "samplevote", 4, "base")
    for cmd in ("excess", "coverage", "judge", "report"):
        worker(base, cmd)
    # placement: with equal rollouts, grad(KL on all) = grad(KL on reading) + grad(KL on search)
    c, g = dict(base, steps=2, grad_clip=1e9, kl_beta=5.0, local_root=os.path.join(tmp, "g")), {}
    worker(c, "prepare")
    for arm in ("vote", "vote_kl", "vote_rkl", "vote_skl"):
        worker(c, "train", arm, 1)
        st = torch.load(f"{c['local_root']}/runs7b/{arm}{'' if arm == 'vote' else '_b5'}_s1/ckpt/optimizer.pt", weights_only=False)["state"]
        g[arm] = torch.cat([st[k]["exp_avg"].flatten() for k in sorted(st)])
    al, rd, se = (g[k] - g["vote"] for k in ("vote_kl", "vote_rkl", "vote_skl"))
    al, rd, se = al.float(), rd.float(), se.float()
    err, gap = ((al - rd - se).norm() / al.norm()).item(), (min(rd.norm(), se.norm()) / al.norm()).item()
    # a GPU trains in bfloat16, which rounds after three digits: measured 1e-3 on an A100, 2e-7 in float32 on a CPU.
    # A penalty on the wrong turns gives an error of `gap`, 0.1 or more
    tol = 1e-2 if torch.cuda.is_available() else 1e-4
    assert gap > 10 * tol and err < tol, f"KL placement: error {err:.1e} (limit {tol:.0e}), a misplaced term would give {gap:.1e}"
    # the Wikipedia code path, on a toy index
    w = dict(base, setup="sr1", runs_dir="runs_sr1", steps=2, local_root=os.path.join(tmp, "wiki"))
    worker(w, "prepare")
    worker(w, "train", "vote_iv_rkl", 1)
    worker(w, "swap", "base", "vote_iv_rkl_s1@2")
    # closed-corpus checkpoints on the Wikipedia questions; the second call must find nothing to do
    shutil.copytree(f"{base['local_root']}/_hub_mirror/runs7b", f"{w['local_root']}/_hub_mirror/runs7b")
    for _ in range(2):
        worker(dict(w, runs_dir="runs7b"), "evalwiki", "base", "vote_s1@4", "vote_iv_rkl_s1@4", "rac_frozen_s1@4")
    worker(w, "judge")
    worker(w, "report")
    shutil.rmtree(tmp)
    print(f"\nSMOKE TEST PASSED (KL placement error {err:.1e})")
