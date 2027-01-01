"""Generate 3 portfolio PNGs: comparison_grid.png, speed_vs_clipscore.png, training_loss.png."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

if "matplotlib.pyplot" not in sys.modules:
    import matplotlib

    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def _plot_training_loss(res_dir: Path, out_dir: Path) -> Path | None:
    mf = res_dir / "train_metrics.jsonl"
    if not mf.exists():
        return None
    rows = [json.loads(l) for l in mf.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if isinstance(r.get("loss"), (int, float))]
    if not rows:
        return None
    steps = [r["step"] for r in rows]
    losses = [r["loss"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    try:
        ax.plot(steps, losses, marker="o", linewidth=2.0, color="#0072B2")
        ax.set_xlabel("Optimizer Step")
        ax.set_ylabel("Min-SNR-gamma Diffusion MSE Loss ↓")
        ax.set_title("Animagine XL 4.0 LoRA Training Curve", fontsize=12, fontweight="bold")
        ax.grid(True, alpha=0.25)
        out = out_dir / "training_loss.png"
        fig.savefig(out, dpi=160, bbox_inches="tight")
        return out
    finally:
        plt.close(fig)


def _plot_speed_vs_clip(bench: dict[str, Any], out_dir: Path) -> Path | None:
    recs = bench.get("records", [])
    if not recs:
        return None
    names = [r["name"] for r in recs]
    secs = [r["mean_sec_per_img"] for r in recs]
    clips = [r.get("clip_score_mean", 0.0) for r in recs]
    speedups = [r.get("speedup_vs_base", 1.0) for r in recs]
    colors = ["#6c757d", "#0072B2", "#E69F00", "#009E73"][: len(recs)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5))
    try:
        for n, s, c, col in zip(names, secs, clips, colors):
            ax1.scatter(s, c, s=130, color=col, zorder=4)
            ax1.annotate(n, (s, c), textcoords="offset points", xytext=(6, 6), fontsize=8.5, fontweight="bold")
        ax1.set_xlabel("Latency (sec / image) ↓")
        ax1.set_ylabel("CLIPScore (cosine × 100) ↑")
        ax1.set_title("Speed vs Prompt Alignment Pareto", fontsize=11.5, fontweight="bold")
        ax1.grid(True, alpha=0.25)

        y = np.arange(len(names))
        bars = ax2.barh(y, speedups, color=colors)
        for bar, sp in zip(bars, speedups):
            ax2.text(bar.get_width() + 0.08, bar.get_y() + bar.get_height() / 2, f"{sp:.2f}×", va="center", fontsize=9)
        ax2.set_yticks(y)
        ax2.set_yticklabels(names, fontsize=9)
        ax2.invert_yaxis()
        ax2.set_xlim(0, max(speedups, default=1.0) * 1.25)
        ax2.set_xlabel("Speedup vs 28-Step Base ↑")
        ax2.set_title("Step-Distillation Acceleration", fontsize=11.5, fontweight="bold")
        ax2.grid(axis="x", alpha=0.25)

        fig.tight_layout()
        out = out_dir / "speed_vs_clipscore.png"
        fig.savefig(out, dpi=160, bbox_inches="tight")
        return out
    finally:
        plt.close(fig)


def _plot_comparison_grid(res_dir: Path, bench: dict[str, Any], out_dir: Path) -> Path | None:
    recs = bench.get("records", [])
    prompts = bench.get("eval_prompts", [])
    if not recs or not prompts:
        return None
    n_rows = len(prompts)
    n_cols = len(recs)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 4.1 * n_rows), squeeze=False)
    try:
        for ri in range(n_rows):
            for ci, rec in enumerate(recs):
                ax = axes[ri][ci]
                paths = rec.get("image_paths", [])
                if ri < len(paths) and (res_dir / paths[ri]).exists():
                    with Image.open(res_dir / paths[ri]) as im:
                        ax.imshow(im.convert("RGB"))
                if ri == 0:
                    ax.set_title(f"{rec['name']}\n{rec['mean_sec_per_img']:.2f}s | CLIP {rec.get('clip_score_mean', 0):.1f}", fontsize=9.5, fontweight="bold")
                if ci == 0:
                    ax.set_ylabel(f"P{ri + 1}: {prompts[ri][:28]}...", fontsize=8.5)
                ax.set_xticks([])
                ax.set_yticks([])
        fig.tight_layout()
        out = out_dir / "comparison_grid.png"
        fig.savefig(out, dpi=140, bbox_inches="tight")
        return out
    finally:
        plt.close(fig)


def generate_anime_plots(results_dir: str | Path, out_dir: str | Path | None = None) -> list[Path]:
    res_dir = Path(results_dir)
    if not res_dir.exists():
        return []
    target = Path(out_dir) if out_dir is not None else res_dir / "figures"
    target.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    lp = _plot_training_loss(res_dir, target)
    if lp is not None:
        created.append(lp)
    bf = res_dir / "benchmark.json"
    if bf.exists():
        bench = json.loads(bf.read_text(encoding="utf-8"))
        for p in (_plot_speed_vs_clip(bench, target), _plot_comparison_grid(res_dir, bench, target)):
            if p is not None:
                created.append(p)
    return created
