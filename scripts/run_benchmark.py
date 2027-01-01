from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from anime_lab.benchmark import run_distill_benchmark  # noqa: E402
from anime_lab.config import load_config  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark base vs custom LoRA vs LCM-6 vs Lightning-4.")
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--lora-path", type=str, default=None)
    args = p.parse_args()
    cfg = load_config(args.config)
    run_distill_benchmark(cfg, lora_path=args.lora_path)


if __name__ == "__main__":
    main()
