from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from anime_lab.config import load_config, validate_config  # noqa: E402
from anime_lab.train_lora import run_lora_training  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Train SDXL Anime LoRA with cached latents & Min-SNR-gamma.")
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--dataset-dir", type=str, default=None)
    p.add_argument("--trigger-word", type=str, default=None)
    p.add_argument("--train-steps", type=int, default=None)
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.dataset_dir is not None:
        cfg.dataset_dir = args.dataset_dir
    if args.trigger_word is not None:
        cfg.trigger_word = args.trigger_word
    if args.train_steps is not None:
        cfg.train_steps = args.train_steps
    validate_config(cfg)
    run_lora_training(cfg)


if __name__ == "__main__":
    main()
