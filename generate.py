"""CLI: python generate.py "your prompt here" -o out.png"""
from __future__ import annotations

import argparse
from pathlib import Path

from pipeline import generate


def main() -> None:
    parser = argparse.ArgumentParser(description="Z-Image-Turbo text-to-image CLI")
    parser.add_argument("prompt", help="Text prompt (English or Chinese)")
    parser.add_argument("-o", "--out", default="out.png", help="Output image path")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=9)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    image = generate(
        prompt=args.prompt,
        width=args.width,
        height=args.height,
        num_inference_steps=args.steps,
        seed=args.seed,
    )
    out = Path(args.out)
    image.save(out)
    print(f"saved -> {out.resolve()}")


if __name__ == "__main__":
    main()
