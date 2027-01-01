"""4-regime SDXL anime benchmark: base 28-step vs LoRA 28-step vs LCM 6-step vs Lightning 4-step."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from anime_lab.config import AnimeLabConfig


def _load_pipeline(base_model_name: str, dtype: Any) -> Any:
    from diffusers import StableDiffusionXLPipeline

    try:
        return StableDiffusionXLPipeline.from_pretrained(base_model_name, dtype=dtype)
    except TypeError as exc:
        if "dtype" not in str(exc):
            raise
        return StableDiffusionXLPipeline.from_pretrained(base_model_name, torch_dtype=dtype)


def _compute_clip_scores_batch(
    all_images_by_regime: dict[str, list[Any]],
    prompts: list[str],
    clip_model_name: str,
    device: Any,
) -> dict[str, list[float]]:
    """Load CLIP once and compute exact cosine CLIPScore (x100) for all regimes."""
    import torch
    from transformers import CLIPModel, CLIPProcessor

    model = CLIPModel.from_pretrained(clip_model_name).to(device).eval()
    proc = CLIPProcessor.from_pretrained(clip_model_name)
    out_scores: dict[str, list[float]] = {}
    with torch.no_grad():
        for reg_name, images in all_images_by_regime.items():
            scores: list[float] = []
            for img, txt in zip(images, prompts):
                inp = proc(text=[txt], images=[img], return_tensors="pt", padding=True, truncation=True).to(device)
                out = model(**inp)
                im_f = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                tx_f = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                cos = float((im_f * tx_f).sum(dim=-1).item())
                scores.append(round(cos * 100.0, 2))
            out_scores[reg_name] = scores
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_scores


def run_distill_benchmark(
    cfg: AnimeLabConfig,
    *,
    lora_path: str | Path | None = None,
) -> dict[str, Any]:
    """Benchmark 4 generation regimes on identical prompts & seeds using clean adapter hot-swapping."""
    import torch
    from diffusers import EulerDiscreteScheduler, LCMScheduler
    from huggingface_hub import hf_hub_download

    res_dir = Path(cfg.results_dir)
    img_dir = res_dir / "samples"
    img_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device.type == "cuda" else torch.float32

    pipe = _load_pipeline(cfg.base_model_name, dtype).to(device)
    if hasattr(pipe, "vae"):
        # Animagine XL 4.0 enables force_upcast=true in vae/config.json; do NOT force float32 manually
        # or diffusers skips CUDA upcasting and raises latent/bias dtype mismatch!
        pipe.vae.enable_slicing()
    pipe.set_progress_bar_config(disable=True)

    # Save exact base scheduler config for clean restoration per regime
    base_euler_cfg = dict(pipe.scheduler.config)
    lightning_file = hf_hub_download(repo_id=cfg.lightning_repo, filename=cfg.lightning_filename)

    resolved_lora: Path | None = Path(lora_path) if lora_path else (Path(cfg.output_dir) / cfg.run_name / "lora" / "pytorch_lora_weights.safetensors")
    has_custom_lora = resolved_lora is not None and resolved_lora.exists()
    if lora_path and not has_custom_lora:
        raise FileNotFoundError(f"Requested LoRA path not found: {resolved_lora}")

    prefix = "lora_" if has_custom_lora else ""
    regimes = [
        {"name": "base_28step", "steps": 28, "cfg": 6.0, "scheduler": "euler", "use_custom": False, "accel": None},
        {"name": "lora_28step", "steps": 28, "cfg": 6.0, "scheduler": "euler", "use_custom": has_custom_lora, "accel": None},
        {"name": f"{prefix}lcm_6step", "steps": 6, "cfg": 1.5, "scheduler": "lcm", "use_custom": has_custom_lora, "accel": "lcm"},
        {"name": f"{prefix}lightning_4step", "steps": 4, "cfg": 0.0, "scheduler": "euler_trailing", "use_custom": has_custom_lora, "accel": "lightning"},
    ]

    records: list[dict[str, Any]] = []
    base_sec: float | None = None
    all_images_by_regime: dict[str, list[Any]] = {}
    adapters_loaded = False

    for reg in regimes:
        if reg["name"] == "lora_28step" and not has_custom_lora:
            print("[bench] Skipping lora_28step (no custom LoRA found)", flush=True)
            continue

        # Clean adapter unload only after adapters were loaded
        if adapters_loaded and hasattr(pipe, "unload_lora_weights"):
            pipe.unload_lora_weights()
            adapters_loaded = False
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if reg["scheduler"] == "lcm":
            pipe.scheduler = LCMScheduler.from_config(base_euler_cfg)
        elif reg["scheduler"] == "euler_trailing":
            pipe.scheduler = EulerDiscreteScheduler.from_config(base_euler_cfg, timestep_spacing="trailing")
        else:
            pipe.scheduler = EulerDiscreteScheduler.from_config(base_euler_cfg)

        names: list[str] = []
        weights: list[float] = []
        if reg["use_custom"] and resolved_lora is not None:
            pipe.load_lora_weights(str(resolved_lora), adapter_name="custom")
            names.append("custom")
            weights.append(float(cfg.custom_lora_weight))
        if reg["accel"] == "lcm":
            pipe.load_lora_weights(cfg.lcm_repo, adapter_name="accel")
            names.append("accel")
            weights.append(1.0)
        elif reg["accel"] == "lightning":
            pipe.load_lora_weights(lightning_file, adapter_name="accel")
            names.append("accel")
            weights.append(1.0)
        if names:
            pipe.set_adapters(names, adapter_weights=weights)
            adapters_loaded = True

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        # Warmup 1 pass (unmeasured)
        w_gen = torch.Generator(device=device).manual_seed(cfg.seed)
        _ = pipe(
            prompt=cfg.eval_prompts[0],
            negative_prompt=cfg.negative_prompt if reg["cfg"] > 1.0 else None,
            num_inference_steps=reg["steps"],
            guidance_scale=reg["cfg"],
            width=cfg.eval_width,
            height=cfg.eval_height,
            generator=w_gen,
        ).images[0]

        gen_images: list[Any] = []
        latencies: list[float] = []
        saved_paths: list[str] = []
        for pi, prompt in enumerate(cfg.eval_prompts):
            gen = torch.Generator(device=device).manual_seed(cfg.seed + pi * 101)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            img = pipe(
                prompt=prompt,
                negative_prompt=cfg.negative_prompt if reg["cfg"] > 1.0 else None,
                num_inference_steps=reg["steps"],
                guidance_scale=reg["cfg"],
                width=cfg.eval_width,
                height=cfg.eval_height,
                generator=gen,
            ).images[0]
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            latencies.append(time.perf_counter() - t0)
            p_out = img_dir / f"{reg['name']}_p{pi}.png"
            img.save(p_out)
            saved_paths.append(str(p_out.relative_to(res_dir)).replace("\\", "/"))
            gen_images.append(img)

        mean_sec = float(np.mean(latencies))
        if reg["name"] == "base_28step":
            base_sec = mean_sec
        speedup = (base_sec / mean_sec) if (base_sec and mean_sec > 0) else 1.0
        peak_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0
        all_images_by_regime[reg["name"]] = gen_images

        records.append({
            "name": reg["name"],
            "steps": reg["steps"],
            "cfg": reg["cfg"],
            "mean_sec_per_img": round(mean_sec, 3),
            "speedup_vs_base": round(speedup, 2),
            "peak_vram_gb": peak_vram,
            "image_paths": saved_paths,
        })
        print(f"[bench] {reg['name']:<22s} {mean_sec:5.2f}s/img  speedup={speedup:4.2f}x  vram={peak_vram:.2f}GB", flush=True)

    del pipe
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Compute CLIPScore ONCE after freeing SDXL pipeline (keeps VRAM tiny!)
    clip_map = _compute_clip_scores_batch(all_images_by_regime, cfg.eval_prompts, cfg.clip_model_name, device)
    for rec in records:
        c_scores = clip_map[rec["name"]]
        rec["clip_scores"] = c_scores
        rec["clip_score_mean"] = round(float(np.mean(c_scores)), 2)
        print(f"[clip ] {rec['name']:<22s} mean CLIPScore={rec['clip_score_mean']:.2f}", flush=True)

    out_payload = {
        "run_name": cfg.run_name,
        "base_model_name": cfg.base_model_name,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "eval_prompts": list(cfg.eval_prompts),
        "eval_size": [cfg.eval_width, cfg.eval_height],
        "custom_lora_used": has_custom_lora,
        "records": records,
    }
    (res_dir / "benchmark.json").write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    return out_payload
