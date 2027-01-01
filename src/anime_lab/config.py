"""Configuration dataclass, YAML coercion, and strict validation."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

_SCI_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?[eE][+-]?\d+$")
_INT_FIELDS = (
    "max_train_images",
    "resolution",
    "lora_r",
    "lora_alpha",
    "train_steps",
    "batch_size",
    "grad_accum_steps",
    "log_every_steps",
    "seed",
    "eval_width",
    "eval_height",
)
_FLOAT_FIELDS = ("lora_dropout", "learning_rate", "weight_decay", "snr_gamma", "custom_lora_weight")


@dataclass
class AnimeLabConfig:
    run_name: str
    base_model_name: str = "cagliostrolab/animagine-xl-4.0"
    dataset_hf_id: str = "lambda/naruto-blip-captions"
    dataset_dir: str | None = None
    trigger_word: str = "sks_anime"
    max_train_images: int = 60
    resolution: int = 1024
    lora_r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    snr_gamma: float = 5.0
    train_steps: int = 250
    batch_size: int = 1
    grad_accum_steps: int = 4
    log_every_steps: int = 10
    seed: int = 42
    eval_width: int = 832
    eval_height: int = 1216
    custom_lora_weight: float = 0.8
    lcm_repo: str = "latent-consistency/lcm-lora-sdxl"
    lightning_repo: str = "ByteDance/SDXL-Lightning"
    lightning_filename: str = "sdxl_lightning_4step_lora.safetensors"
    clip_model_name: str = "openai/clip-vit-base-patch32"
    eval_prompts: list[str] = field(default_factory=list)
    negative_prompt: str = "lowres, bad anatomy, bad hands, blurry, worst quality, low quality"
    output_dir: str = "outputs"
    results_dir: str = "results"


_KNOWN_KEYS = frozenset(f.name for f in fields(AnimeLabConfig))


def validate_config(cfg: AnimeLabConfig) -> None:
    if not cfg.run_name.strip() or not cfg.base_model_name.strip():
        raise ValueError("run_name and base_model_name must be non-empty.")
    for name in _INT_FIELDS:
        val = getattr(cfg, name)
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            raise ValueError(f"{name} must be positive int, got {val!r}")
    for dim_name in ("resolution", "eval_width", "eval_height"):
        if getattr(cfg, dim_name) % 64 != 0:
            raise ValueError(f"{dim_name} must be divisible by 64 for SDXL VAE/UNet.")
    for name in _FLOAT_FIELDS:
        val = getattr(cfg, name)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ValueError(f"{name} must be finite float, got {val!r}")
    if cfg.learning_rate <= 0.0:
        raise ValueError("learning_rate must be > 0.")
    if not (0.0 <= cfg.lora_dropout < 1.0):
        raise ValueError("lora_dropout must be in [0, 1).")
    if cfg.snr_gamma < 0.0:
        raise ValueError("snr_gamma must be >= 0 (0 disables Min-SNR weighting).")
    if not (0.0 <= cfg.custom_lora_weight <= 2.0):
        raise ValueError("custom_lora_weight must be in [0, 2].")
    if not cfg.eval_prompts:
        raise ValueError("eval_prompts must be non-empty.")


def load_config(path: str | Path) -> AnimeLabConfig:
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {p}")
    unknown = sorted(set(raw) - _KNOWN_KEYS)
    if unknown:
        raise ValueError(f"Unknown config key(s): {unknown}")
    data = dict(raw)
    for k in _FLOAT_FIELDS:
        v = data.get(k)
        if isinstance(v, str) and _SCI_RE.match(v.strip()):
            data[k] = float(v.strip())
    cfg = AnimeLabConfig(**data)
    validate_config(cfg)
    return cfg


def config_to_dict(cfg: AnimeLabConfig) -> dict[str, Any]:
    return asdict(cfg)
