"""Run your Colab-trained Animagine XL 4.0 LoRA locally on RTX 4050 Laptop (6 GB VRAM)!

Usage:
    python scripts/generate_local.py --prompt "sks_anime, 1girl, silver hair, neon night" \
        --lora-path pytorch_lora_weights.safetensors --lightning --steps 4
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description="Low-VRAM (6GB) local anime generator for RTX 4050.")
    p.add_argument("--prompt", type=str, required=True)
    p.add_argument("--negative-prompt", type=str, default="lowres, bad anatomy, bad hands, blurry, worst quality")
    p.add_argument("--base-model", type=str, default="cagliostrolab/animagine-xl-4.0")
    p.add_argument("--lora-path", type=str, default=None)
    p.add_argument("--lora-weight", type=float, default=0.8)
    p.add_argument("--lightning", action="store_true", help="Enable ByteDance SDXL-Lightning 4-step speedup")
    p.add_argument("--steps", type=int, default=None, help="Defaults to 4 with --lightning else 28")
    p.add_argument("--cfg", type=float, default=None)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--height", type=int, default=1216)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=str, default="output_anime.png")
    args = p.parse_args()

    import torch
    from diffusers import EulerDiscreteScheduler, StableDiffusionXLPipeline
    from huggingface_hub import hf_hub_download

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    try:
        pipe = StableDiffusionXLPipeline.from_pretrained(args.base_model, dtype=dtype)
    except TypeError as exc:
        if "dtype" not in str(exc):
            raise
        pipe = StableDiffusionXLPipeline.from_pretrained(args.base_model, torch_dtype=dtype)

    names: list[str] = []
    weights: list[float] = []
    if args.lora_path:
        lp = Path(args.lora_path)
        if not lp.exists():
            raise FileNotFoundError(f"LoRA not found: {lp}")
        pipe.load_lora_weights(str(lp), adapter_name="custom")
        names.append("custom")
        weights.append(args.lora_weight)

    if args.lightning:
        lf = hf_hub_download("ByteDance/SDXL-Lightning", "sdxl_lightning_4step_lora.safetensors")
        pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
        pipe.load_lora_weights(lf, adapter_name="lightning")
        names.append("lightning")
        weights.append(1.0)

    if names:
        pipe.set_adapters(names, adapter_weights=weights)

    # 6 GB VRAM optimization stack AFTER LoRA loading (avoids accelerate offload hook conflict!)
    if hasattr(pipe, "vae"):
        pipe.vae.enable_slicing()
        pipe.vae.enable_tiling()
    pipe.enable_model_cpu_offload()

    steps = args.steps if args.steps is not None else (4 if args.lightning else 28)
    cfg_scale = args.cfg if args.cfg is not None else (0.0 if args.lightning else 6.0)
    gen = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(args.seed)
    img = pipe(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt if cfg_scale > 1.0 else None,
        num_inference_steps=steps,
        guidance_scale=cfg_scale,
        width=args.width,
        height=args.height,
        generator=gen,
    ).images[0]
    img.save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
