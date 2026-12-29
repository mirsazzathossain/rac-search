"""Runs one stage in its own process, so the GPU memory is released between stages. Called by the command line."""
import sys


def main():
    stage, args = sys.argv[1], sys.argv[2:]
    if stage == "prepare":
        import fcntl, os
        from .config import DATA
        from .data import prepare
        os.makedirs(os.path.dirname(DATA), exist_ok=True)
        with open(DATA + ".lock", "w") as f:       # on a server the first process prepares the data and the others wait for it
            fcntl.flock(f, fcntl.LOCK_EX)
            prepare()
    elif stage == "fetch":
        from huggingface_hub import snapshot_download
        from .config import CFG
        from .data import load_2wiki, load_hotpot, load_musique
        for m in (CFG["model"], CFG["retriever"]):
            print("model", m, flush=True)
            snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
        for f, x in ((load_hotpot, "train"), (load_hotpot, "validation"), (load_musique, "train"), (load_musique, "dev"), (load_2wiki, "dev")):
            print(f.__name__, x, len(f(x)), "questions", flush=True)
        print("everything is downloaded")
    elif stage == "train":
        from .trainer import Trainer
        Trainer(args[0], int(args[1])).run()
    elif stage == "swap":
        from .inference import swap
        swap(args)
    elif stage == "samplevote":
        from .inference import sample_vote
        sample_vote(args[1:], int(args[0]))
    elif stage == "judge":
        from .inference import judge
        judge(args)
    elif stage == "evalwiki":
        from .inference import eval_wiki
        eval_wiki(args)
    elif stage in ("excess", "coverage"):
        from . import inference
        getattr(inference, stage)()
    elif stage == "report":
        from .report import report
        report()
    else:
        raise SystemExit(f"unknown stage {stage}")


if __name__ == "__main__":
    main()
