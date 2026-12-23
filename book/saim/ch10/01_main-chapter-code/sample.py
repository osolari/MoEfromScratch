"""Continue a prompt in the Chapter 2 alphabet from a saved CPU model."""
import argparse
from pathlib import Path

import torch

from step_04_train import restore, sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--prompt", default="ada ")
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model, step = restore(args.checkpoint)
    text = sample(model, args.prompt, args.count, args.temperature, args.seed)
    print("Checkpoint step", step)
    print("Text", repr(text))


if __name__ == "__main__":
    main()
