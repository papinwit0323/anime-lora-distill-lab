"""Dataset loading (custom folder OR Hugging Face anime captions) + trigger-word formatting."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp"})


@dataclass(frozen=True)
class TrainingSample:
    image: Image.Image
    caption: str


def apply_trigger_word(caption: str, trigger_word: str) -> str:
    tw = trigger_word.strip()
    cap = " ".join((caption or "").strip().split())
    if not tw:
        return cap
    if not cap:
        return tw
    if tw.lower() in cap.lower():
        return cap
    return f"{tw}, {cap}"


def resize_and_center_crop(img: Image.Image, resolution: int) -> Image.Image:
    """EXIF-safe aspect-preserving resize + center crop to ``(resolution, resolution)``."""
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    w, h = rgb.size
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image size: {rgb.size}")
    scale = resolution / min(w, h)
    nw, nh = max(resolution, round(w * scale)), max(resolution, round(h * scale))
    resized = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
    left = (nw - resolution) // 2
    top = (nh - resolution) // 2
    return resized.crop((left, top, left + resolution, top + resolution))


def load_local_image_dataset(
    dataset_dir: str | Path,
    *,
    trigger_word: str = "sks_anime",
    max_images: int = 60,
    resolution: int = 1024,
    seed: int = 42,
) -> list[TrainingSample]:
    root = Path(dataset_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    paths = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not paths:
        raise ValueError(f"No supported images ({sorted(IMAGE_EXTS)}) found in {root}")
    if max_images > 0 and len(paths) > max_images:
        rng = random.Random(seed)
        paths = sorted(rng.sample(paths, max_images))

    samples: list[TrainingSample] = []
    for p in paths:
        txt_path = p.with_suffix(".txt")
        raw_cap = txt_path.read_text(encoding="utf-8").strip() if txt_path.exists() else ""
        with Image.open(p) as im:
            cropped = resize_and_center_crop(im, resolution)
        samples.append(TrainingSample(image=cropped, caption=apply_trigger_word(raw_cap, trigger_word)))
    return samples


def load_hf_anime_dataset(
    hf_id: str,
    *,
    trigger_word: str = "sks_anime",
    max_images: int = 60,
    resolution: int = 1024,
    seed: int = 42,
) -> list[TrainingSample]:
    from datasets import load_dataset

    ds = load_dataset(hf_id, split="train")
    indices = list(range(len(ds)))
    if max_images > 0 and len(indices) > max_images:
        rng = random.Random(seed)
        indices = sorted(rng.sample(indices, max_images))

    samples: list[TrainingSample] = []
    for i in indices:
        row: dict[str, Any] = ds[i]
        img = row["image"]
        raw_cap = str(row.get("text") or row.get("caption") or "").strip()
        cropped = resize_and_center_crop(img, resolution)
        samples.append(TrainingSample(image=cropped, caption=apply_trigger_word(raw_cap, trigger_word)))
    return samples
