from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from anime_lab.plot import generate_anime_plots  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Generate comparison_grid, speed_vs_clipscore, and training_loss PNGs.")
    p.add_argument("--results-dir", type=str, default="results")
    p.add_argument("--out-dir", type=str, default=None)
    args = p.parse_args()
    for path in generate_anime_plots(args.results_dir, args.out_dir):
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
