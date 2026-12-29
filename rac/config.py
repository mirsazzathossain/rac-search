"""Defaults, arms and the active configuration.

Settings come from a JSON file named by $RAC_CONFIG, written by the command line (python -m rac ...). Keys in it override
DEFAULTS. Gold answers are used only for logging and evaluation, except in the `gold` arm."""
import json, os

DEFAULTS = dict(
    model="Qwen/Qwen2.5-7B-Instruct", retriever="intfloat/e5-base-v2",
    local_root="/content/rac", hf_repo=None, hub_dir=None, runs_dir="runs7b", fake=False, data_seed=0,
    setup="closed",                      # "closed" (HotpotQA + MuSiQue + 2Wiki passages) or "sr1" (2018 Wikipedia, 7 test sets)
    # closed setup
    n_train_hotpot=400, n_train_musique_by_hop={"2": 500, "3": 500, "4": 500},
    n_hotpot_corpus_train=20000, n_eval=200, doc_words=150, e5_maxlen=256, e5_bs=512,
    # Search-R1 setup
    sr1_train={"nq": 4000, "hotpotqa": 4000}, sr1_eval=300, sr1_scan_rows=524288, sr1_qbatch=512, sr1_min_disk_gb=90,
    # agent
    max_turns=7, max_search=6, topk=3, max_tokens_per_turn=384, max_model_len=8192, temperature=1.0,
    # Dr. GRPO: advantage r - mean(r), one on-policy update per batch, loss divided by all generated tokens N
    steps=300, batch_q=12, group=12, lr=2e-5, warmup_steps=5, min_votes=2, grad_clip=1.0, tis_cap=2.0,
    lora_r=32, lora_alpha=64, gpu_mem=0.45, fwd_budget=32768, train_budget=12288,
    kl_beta=0.04, theta=0.75,            # KL weight; answers with token F1 >= theta are the same answer (1.0: exact match)
    # baselines and direct fixes
    ema_start=0.99, ema_end=0.9999,      # EMA teacher, cosine schedule of Co-rewarding
    siop_lambda=0.5, len_floor=2, copy_penalty=0.25, ent_coef=0.01,
    # evaluation and saving
    eval_every=50, eval_from=0, ckpt_every=50, push_every=10, n_samples_log=3,
    step_ckpts=True,                     # keep the adapter of every checkpoint under ckpts/step<N> (the hub's history is not needed to find it)
    hub_optimizer=True,                  # False: the optimizer state stays on this machine's disk (a third of the storage; a run that
                                         # continues on another machine then restarts AdamW's moments)
    keep_activations="auto",             # layers that keep their activations instead of recomputing them; auto: as many as fit
)

# One entry per training arm. Every arm uses the same update (Dr. GRPO: advantage r - mean(r), loss divided by all generated tokens N).
#   reward       vote | iv (one voter per evidence path, credit split) | gold | soft (share of the group with the same answer)
#                | iv_soft (share of the voters) | teacher (majority of an EMA teacher's rollouts) | certainty | siop (turn-level)
#   voter        query (same query sequence) | evidence (same set of retrieved passages)
#   kl           where the KL penalty acts: None | all | read | search | answer | read_noanswer | all_noanswer
#   kl_ref       base (frozen initial model) | ema;  kl_in_reward: subtract the reading KL from the reward instead of the loss
#   mask         tokens without policy gradient: answer | read
ARMS = {
    # core
    "vote":         dict(reward="vote"),
    "gold":         dict(reward="gold"),
    "vote_kl":      dict(reward="vote", kl="all"),
    "vote_iv_rkl":  dict(reward="iv", kl="read"),                       # RAC
    "vote_rkl":     dict(reward="vote", kl="read"),                     # RAC without the voter rule
    "vote_skl":     dict(reward="vote", kl="search"),                   # control: anchor the search turns only
    "vote_iv":      dict(reward="iv"),                                  # voter rule without an anchor
    # published label-free methods, on our agent and estimator (differences from the papers: README, "Baselines")
    "empo":         dict(reward="soft", min_share=True),
    "intuitor":     dict(reward="certainty", std_norm=True),
    "corewarding":  dict(reward="teacher", ema=True, kl="all", beta=0.001),
    "omgrpo":       dict(reward="soft", format_reward=True, mask="answer", kl="all_noanswer", beta=0.005),
    "siop":         dict(reward="siop", kl="all", beta=0.005),
    # direct fixes for the excess, applied to the plain vote
    "vote_noans":   dict(reward="vote", mask="answer"),
    "vote_len":     dict(reward="vote", len_floor=True),
    "vote_copy":    dict(reward="vote", copy_penalty=True),
    "vote_akl":     dict(reward="vote", kl="answer"),
    "vote_ent":     dict(reward="vote", ent_bonus=True),
    "vote_emakl":   dict(reward="vote", kl="read", kl_ref="ema", ema=True),
    # ablations: RAC with one change
    "rac_answer":   dict(reward="iv", kl="answer"),
    "rac_reason":   dict(reward="iv", kl="read_noanswer"),
    "rac_frozen":   dict(reward="iv", frozen_reader=True, mask="read"),
    "rac_evidence": dict(reward="iv", voter="evidence", kl="read"),
    "rac_soft":     dict(reward="iv_soft", kl="read"),
    "rac_klreward": dict(reward="iv", kl_in_reward=True),
}
ALIAS = {"ttrl": "vote", "rac": "vote_iv_rkl", "rac_novoter": "vote_rkl", "search_anchor": "vote_skl"}
MODELS = {"7b": "Qwen/Qwen2.5-7B-Instruct", "3b": "Qwen/Qwen2.5-3B-Instruct",
          "llama8b": "meta-llama/Llama-3.1-8B-Instruct", "mistral": "mistralai/Mistral-7B-Instruct-v0.3"}
# RAC_MODELS=llama8b on a machine where only some models are allowed: nothing else can be downloaded, loaded or queued there
ONLY = [m for m in os.environ.get("RAC_MODELS", "").split(",") if m]
assert all(m in MODELS for m in ONLY), f"RAC_MODELS must name models from {sorted(MODELS)}"


CFG = dict(DEFAULTS)
if os.environ.get("RAC_CONFIG") and os.path.exists(os.environ["RAC_CONFIG"]):
    CFG.update(json.load(open(os.environ["RAC_CONFIG"])))
FAKE = bool(CFG["fake"])
if ONLY and os.environ.get("RAC_CONFIG") and not FAKE and CFG["model"] not in [MODELS[m] for m in ONLY]:
    raise SystemExit(f"{CFG['model']} is not allowed on this machine (RAC_MODELS={','.join(ONLY)})")
ROOT = CFG["local_root"]
SETUP = CFG["setup"]
assert SETUP in ("closed", "sr1"), f"unknown setup {SETUP}"
DATA = os.path.join(ROOT, "data" if SETUP == "closed" else "data_sr1")
SR1_SETS = ["nq", "triviaqa", "popqa", "hotpotqa", "2wiki", "musique", "bamboogle"]
EVAL_SETS = SR1_SETS if SETUP == "sr1" else ["hotpot", "musique_2hop", "musique_3hop", "musique_4hop", "2wiki"]


def runs_dir(setup, model="7b"):
    """folder on Hugging Face; the 7B folders are the ones of the November runs"""
    if model == "7b":
        return "runs7b" if setup == "closed" else "runs_sr1"
    return f"runs_{model}" if setup == "closed" else f"runs_sr1_{model}"


def run_name(arm, seed, cfg=None):
    """<arm><changed settings>_s<seed>, for example vote_iv_rkl_b0.08_s1"""
    c, tag = CFG if cfg is None else dict(DEFAULTS, **cfg), ""
    if ARMS[arm].get("kl") and c["kl_beta"] != DEFAULTS["kl_beta"]:
        tag += f"_b{c['kl_beta']:g}"
    if c["theta"] != DEFAULTS["theta"]:
        tag += f"_t{c['theta']:g}"
    if c["min_votes"] != DEFAULTS["min_votes"]:
        tag += f"_m{c['min_votes']}"
    return f"{arm}{tag}_s{seed}"
