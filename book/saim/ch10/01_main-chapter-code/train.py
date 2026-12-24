"""Train the Chapter 10 example and save a versioned checkpoint."""
import argparse
from dataclasses import replace
from pathlib import Path

import torch

from config import DenseBaselineConfig, MiniDeepSeekMoESmokeConfig
from step_04_train import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--run", choices=("dense", "aux", "bias", "both"), default="bias")
    parser.add_argument("--capacity", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=.1)
    parser.add_argument("--gamma", type=float, default=.01)
    args = parser.parse_args()
    if args.steps < 1 or args.capacity < 1:
        parser.error("Steps and capacity must be positive")
    torch.set_num_threads(1)
    if args.run == "dense":
        cfg = DenseBaselineConfig()
    else:
        cfg = replace(MiniDeepSeekMoESmokeConfig(), balance=args.run,
                      capacity=args.capacity, alpha=args.alpha, gamma=args.gamma)
    with args.output.open("xb") as stream:
        train(cfg, stream, args.steps)
    print("Saved", args.output)


if __name__ == "__main__":
    main()
