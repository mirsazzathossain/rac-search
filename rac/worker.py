"""Runs one stage in its own process, so the GPU memory is released between stages. Called by the command line."""
import sys


def main():
    stage, args = sys.argv[1], sys.argv[2:]
    if stage == "prepare":
        from .data import prepare
        prepare()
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
