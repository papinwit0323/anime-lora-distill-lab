"""Memory-safe SDXL LoRA trainer for Animagine XL 4.0:

1. Pre-encodes all training images via SDXL VAE in float32 (zero fp16 NaN risk!).
2. Pre-encodes all captions via BOTH CLIP-L and CLIP-G text encoders.
3. Frees VAE + both text encoders BEFORE UNet LoRA training (~6-8 GB VRAM saved!).
4. Trains UNet attention LoRA with Min-SNR-gamma weighting (Hang et al., ICCV 2023).
5. Exports ComfyUI/Forge-compatible ``pytorch_lora_weights.safetensors`` (~50-120 MB).
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from anime_lab.config import AnimeLabConfig, config_to_dict, validate_config
from anime_lab.dataset import load_hf_anime_dataset, load_local_image_dataset
from anime_lab.snr import min_snr_weights_torch


def peft_key_to_kohya_key(peft_key: str) -> str | None:
    """Convert a PEFT UNet LoRA key to Kohya/ComfyUI ``lora_unet_*`` key format.

    Example:
        ``down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0.lora_A.weight``
        -> ``lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_out_0.lora_down.weight``
    """
    if ".lora_A." in peft_key:
        base, suffix = peft_key.split(".lora_A.", 1)
        kind = "lora_down"
    elif ".lora_B." in peft_key:
        base, suffix = peft_key.split(".lora_B.", 1)
        kind = "lora_up"
    else:
        return None
    if base.startswith("unet."):
        base = base[len("unet.") :]
    # Match Kohya naming: replace dots inside module path with underscores
    kohya_base = "lora_unet_" + base.replace(".", "_")
    return f"{kohya_base}.{kind}.{suffix}"


def build_kohya_lora_state_dict(peft_state: dict[str, Any], lora_alpha: float) -> dict[str, Any]:
    """Build a ComfyUI/Kohya-compatible LoRA state dict including ``.alpha`` scalar tensors."""
    import torch

    out: dict[str, Any] = {}
    alphas_added: set[str] = set()
    for k, v in peft_state.items():
        kk = peft_key_to_kohya_key(k)
        if kk is None:
            continue
        out[kk] = v.detach().cpu().contiguous()
        kohya_prefix = kk.rsplit(".", 2)[0]
        if kohya_prefix not in alphas_added:
            out[f"{kohya_prefix}.alpha"] = torch.tensor(float(lora_alpha), dtype=v.dtype)
            alphas_added.add(kohya_prefix)
    return out


def _load_sdxl_component(cls: Any, repo: str, subfolder: str, dtype: Any) -> Any:
    try:
        return cls.from_pretrained(repo, subfolder=subfolder, dtype=dtype)
    except TypeError as exc:
        if "dtype" not in str(exc):
            raise
        return cls.from_pretrained(repo, subfolder=subfolder, torch_dtype=dtype)


def _pil_to_vae_tensor(img: Any, torch_mod: Any) -> Any:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
    return torch_mod.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def _encode_sdxl_prompt(
    caption: str,
    tok1: Any,
    tok2: Any,
    enc1: Any,
    enc2: Any,
    device: Any,
    torch_mod: Any,
) -> tuple[Any, Any]:
    with torch_mod.no_grad():
        t1 = tok1(caption, padding="max_length", max_length=tok1.model_max_length, truncation=True, return_tensors="pt").input_ids.to(device)
        t2 = tok2(caption, padding="max_length", max_length=tok2.model_max_length, truncation=True, return_tensors="pt").input_ids.to(device)
        o1 = enc1(t1, output_hidden_states=True)
        o2 = enc2(t2, output_hidden_states=True)
        h1 = o1.hidden_states[-2]
        h2 = o2.hidden_states[-2]
        prompt_embeds = torch_mod.cat([h1, h2], dim=-1).detach().cpu()
        pooled = o2[0].detach().cpu()
    return prompt_embeds, pooled


def run_lora_training(cfg: AnimeLabConfig) -> Path:
    import torch
    import torch.nn.functional as F
    from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
    from peft import LoraConfig, get_peft_model_state_dict
    from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

    validate_config(cfg)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    t0 = time.monotonic()

    out_dir = Path(cfg.output_dir) / cfg.run_name
    res_dir = Path(cfg.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = res_dir / "train_metrics.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()

    if torch.cuda.is_available():
        device = torch.device("cuda")
        use_bf16 = torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        use_scaler = not use_bf16
        torch.cuda.reset_peak_memory_stats()
    else:
        device = torch.device("cpu")
        amp_dtype = torch.float32
        use_scaler = False

    # 1. Load images & captions
    if cfg.dataset_dir:
        samples = load_local_image_dataset(
            cfg.dataset_dir,
            trigger_word=cfg.trigger_word,
            max_images=cfg.max_train_images,
            resolution=cfg.resolution,
            seed=cfg.seed,
        )
    else:
        samples = load_hf_anime_dataset(
            cfg.dataset_hf_id,
            trigger_word=cfg.trigger_word,
            max_images=cfg.max_train_images,
            resolution=cfg.resolution,
            seed=cfg.seed,
        )
    print(f"[train] Loaded {len(samples)} anime images @ {cfg.resolution}px", flush=True)

    # 2. Pre-encode latents with SDXL VAE strictly in float32 (prevents fp16 NaN overflow!)
    print("[train] Caching VAE latents (fp32)...", flush=True)
    vae = _load_sdxl_component(AutoencoderKL, cfg.base_model_name, "vae", torch.float32).to(device).eval()
    scaling = float(getattr(vae.config, "scaling_factor", 0.13025))
    latents_cache: list[Any] = []
    with torch.no_grad():
        for s in samples:
            px = _pil_to_vae_tensor(s.image, torch).to(device=device, dtype=torch.float32)
            lat = vae.encode(px).latent_dist.sample() * scaling
            latents_cache.append(lat.detach().cpu())
    del vae
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Pre-encode captions with dual SDXL text encoders (CLIP-L + CLIP-G)
    print("[train] Caching CLIP-L + CLIP-G text embeddings...", flush=True)
    tok1 = CLIPTokenizer.from_pretrained(cfg.base_model_name, subfolder="tokenizer")
    tok2 = CLIPTokenizer.from_pretrained(cfg.base_model_name, subfolder="tokenizer_2")
    enc1 = _load_sdxl_component(CLIPTextModel, cfg.base_model_name, "text_encoder", amp_dtype).to(device).eval()
    enc2 = _load_sdxl_component(CLIPTextModelWithProjection, cfg.base_model_name, "text_encoder_2", amp_dtype).to(device).eval()
    text_cache: list[tuple[Any, Any]] = []
    for s in samples:
        text_cache.append(_encode_sdxl_prompt(s.caption, tok1, tok2, enc1, enc2, device, torch))
    del enc1, enc2, tok1, tok2
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. Load UNet + attach fp32 LoRA adapter (freezes UNet backbone)
    print(f"[train] Loading UNet ({amp_dtype}) + LoRA r={cfg.lora_r}...", flush=True)
    unet = _load_sdxl_component(UNet2DConditionModel, cfg.base_model_name, "unet", amp_dtype).to(device)
    unet.requires_grad_(False)
    unet.enable_gradient_checkpointing()
    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    unet.add_adapter(lora_cfg)
    # Guarantee trainable LoRA parameters remain float32 for stable AdamW updates
    for p in unet.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    trainable = [p for p in unet.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None
    scheduler = DDPMScheduler.from_pretrained(cfg.base_model_name, subfolder="scheduler")
    pred_type = str(getattr(scheduler.config, "prediction_type", "epsilon"))
    time_ids = torch.tensor([[cfg.resolution, cfg.resolution, 0, 0, cfg.resolution, cfg.resolution]], device=device, dtype=torch.float32)

    # 5. Min-SNR-gamma Diffusion LoRA Training Loop
    unet.train()
    n_samples = len(samples)
    rng_np = np.random.default_rng(cfg.seed)
    running_loss = 0.0
    n_logged = 0

    for step in range(1, cfg.train_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(cfg.grad_accum_steps):
            idxs = rng_np.integers(0, n_samples, size=cfg.batch_size).tolist()
            lat_b = torch.cat([latents_cache[i] for i in idxs], dim=0).to(device=device, dtype=torch.float32)
            pe_b = torch.cat([text_cache[i][0] for i in idxs], dim=0).to(device=device, dtype=amp_dtype)
            pool_b = torch.cat([text_cache[i][1] for i in idxs], dim=0).to(device=device, dtype=amp_dtype)
            tids_b = time_ids.repeat(len(idxs), 1).to(dtype=amp_dtype)

            noise = torch.randn_like(lat_b)
            ts = torch.randint(0, int(scheduler.config.num_train_timesteps), (lat_b.shape[0],), device=device, dtype=torch.long)
            noisy_lat = scheduler.add_noise(lat_b, noise, ts).to(dtype=amp_dtype)

            if pred_type == "epsilon":
                target = noise
            elif pred_type == "v_prediction":
                target = scheduler.get_velocity(lat_b, noise, ts)
            else:
                raise ValueError(f"Unsupported scheduler prediction_type: {pred_type!r}")

            ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if (device.type == "cuda" and amp_dtype != torch.float32) else torch.amp.autocast("cpu", enabled=False)
            with ctx:
                model_pred = unet(
                    noisy_lat,
                    ts,
                    encoder_hidden_states=pe_b,
                    added_cond_kwargs={"text_embeds": pool_b, "time_ids": tids_b},
                ).sample
                per_sample_mse = F.mse_loss(model_pred.float(), target.float(), reduction="none").mean(dim=(1, 2, 3))
                snr_w = min_snr_weights_torch(scheduler.alphas_cumprod, ts, gamma=cfg.snr_gamma, prediction_type=pred_type)
                loss = (per_sample_mse * snr_w).mean() / float(cfg.grad_accum_steps)

            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            step_loss += float(loss.detach().item())

        if scaler is not None and scaler.is_enabled():
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()

        if math.isfinite(step_loss):
            running_loss += step_loss
            n_logged += 1
        if step % cfg.log_every_steps == 0 or step == 1 or step == cfg.train_steps:
            avg_l = (running_loss / n_logged) if n_logged > 0 else float("nan")
            elapsed = time.monotonic() - t0
            vram = round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0
            rec = {
                "step": step,
                "loss": round(avg_l, 5) if math.isfinite(avg_l) else None,
                "peak_vram_gb": vram,
                "elapsed_sec": round(elapsed, 2),
            }
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[train] step {step:3d}/{cfg.train_steps} | loss={avg_l:.4f} | vram={vram:.2f}GB | {elapsed:.1f}s", flush=True)
            running_loss = 0.0
            n_logged = 0

    # 6. Export BOTH Diffusers-format AND Kohya/ComfyUI-format (.alpha included!) safetensors LoRA
    from diffusers.utils import convert_state_dict_to_diffusers
    from safetensors.torch import save_file

    raw_peft_state = get_peft_model_state_dict(unet)
    diffusers_lora_state = convert_state_dict_to_diffusers(raw_peft_state)
    lora_dir = out_dir / "lora"
    lora_dir.mkdir(parents=True, exist_ok=True)
    StableDiffusionXLPipeline.save_lora_weights(save_directory=str(lora_dir), unet_lora_layers=diffusers_lora_state, safe_serialization=True)

    kohya_state = build_kohya_lora_state_dict(raw_peft_state, lora_alpha=float(cfg.lora_alpha))
    comfy_file = lora_dir / "comfyui_lora.safetensors"
    save_file(kohya_state, str(comfy_file))

    lora_file = lora_dir / "pytorch_lora_weights.safetensors"
    size_mb = round(lora_file.stat().st_size / (1024**2), 2) if lora_file.exists() else 0.0
    comfy_size_mb = round(comfy_file.stat().st_size / (1024**2), 2) if comfy_file.exists() else 0.0
    elapsed = time.monotonic() - t0
    meta = {
        "run_name": cfg.run_name,
        "base_model_name": cfg.base_model_name,
        "prediction_type": pred_type,
        "num_train_images": n_samples,
        "train_steps": cfg.train_steps,
        "lora_r": cfg.lora_r,
        "lora_alpha": cfg.lora_alpha,
        "lora_size_mb": size_mb,
        "comfyui_lora_size_mb": comfy_size_mb,
        "elapsed_sec": round(elapsed, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "config": config_to_dict(cfg),
    }
    (res_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[train] Exported {lora_file} ({size_mb:.1f} MB) + {comfy_file} ({comfy_size_mb:.1f} MB) in {elapsed:.1f}s", flush=True)
    return lora_file
