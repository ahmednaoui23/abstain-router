"""Train every variant with every seed. Finished runs are skipped."""

import argparse

from common import CHECKPOINTS, DEVICE, RESULTS, SEEDS, setup, write_json

from abstain_router.model import NULL_HEADS
from abstain_router.router import Router
from abstain_router.training import train

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--heads", nargs="+", default=list(NULL_HEADS), choices=NULL_HEADS)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()
    ctx = setup()
    for seed in args.seeds:
        for head in args.heads:
            name = f"{head}_seed{seed}"
            log_path = RESULTS / "training" / f"{name}.json"
            if log_path.exists() and (CHECKPOINTS / name / "model.safetensors").exists():
                continue
            model, info = train(head, seed, ctx["queries"]["train"], ctx["splits"]["seen"],
                                ctx["tools"], ctx["neighbours"], ctx["val"],
                                epochs=args.epochs, device=DEVICE,
                                log=lambda text: print(text, flush=True))
            Router.save(CHECKPOINTS / name, model, info["best"]["threshold"])
            write_json(log_path, info)
