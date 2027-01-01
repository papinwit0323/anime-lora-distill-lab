# Anime LoRA + Step-Distillation Lab (`Animagine XL 4.0` → RTX 4050 6GB)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/papinwit0323/anime-lora-distill-lab/blob/main/notebooks/colab_anime_lora_distill.ipynb)

> **Status:** Codebase, Min-SNR-γ cached-latent trainer, 4-regime distillation benchmark, ComfyUI 4-step workflow, RTX 4050 6GB local generator, Thai guide, and turnkey Colab notebook are complete and CPU-tested. Live benchmark numbers are pending (`TBD`).

A **Cloud-Train → Local-Run** anime generation lab training a **custom style/character LoRA** on **`cagliostrolab/animagine-xl-4.0`** (non-gated, Open RAIL++-M) using **pre-cached `fp32` VAE latents + dual `CLIP-L`/`CLIP-G` embeddings + Min-SNR-γ (`γ=5.0`)**, benchmarking **`28-step` vs `LCM 6-step` vs `SDXL-Lightning 4-step`** with **CLIPScore + Latency**, and exporting a tiny `.safetensors` LoRA + **ComfyUI workflow** tuned for an **RTX 4050 Laptop (6 GB VRAM)**.

---

## Workflow

```mermaid
flowchart LR
    A["Anime Images + Captions\n(HF demo or custom folder)"] --> B["Pre-Cache fp32 VAE Latents\n+ Dual CLIP-L / CLIP-G"]
    B --> C["Colab UNet LoRA Train\nMin-SNR-gamma (r=16)"]
    C --> D["4-Regime Benchmark\nbase_28 | lora_28 | LCM_6 | Lightning_4"]
    D --> E["CLIPScore & Latency Grid\n+ 3 Diagnostic PNGs"]
    C --> F["RTX 4050 6GB Local Run\nComfyUI Workflow / generate_local.py"]
```

Deep-dive Thai guide: [docs/LEARN_ANIME_LORA_DISTILL.md](docs/LEARN_ANIME_LORA_DISTILL.md).

---

## Results (Placeholder — Pending Live Colab Run)

| Regime | Steps | CFG | Scheduler | `sec / img` (Colab) | Speedup | CLIPScore | Peak VRAM |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `base_28step` | 28 | 6.0 | `Euler` | TBD | 1.00× | TBD | TBD |
| `lora_28step` | 28 | 6.0 | `Euler` | TBD | TBD | TBD | TBD |
| `lora_lcm_6step` | 6 | 1.5 | `LCM` | TBD | TBD | TBD | TBD |
| `lora_lightning_4step` | 4 | 0.0 | `Euler (trailing)` | TBD | TBD | TBD | TBD |

---

## Local Inference on RTX 4050 Laptop (6 GB VRAM)

```bash
python scripts/generate_local.py \
  --prompt "sks_anime, 1girl, solo, silver hair, neon tokyo night, rain, masterpiece, best quality" \
  --lora-path pytorch_lora_weights.safetensors \
  --lightning --steps 4
```

Or drag **`comfyui/animagine_xl4_4step_workflow.json`** straight into ComfyUI.

---

## Companion Anime Video Notebook (`Animagine XL 4.0` → `Wan 2.1` / `CogVideoX-5B-I2V`)

[![Open Video Lab In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/papinwit0323/anime-lora-distill-lab/blob/main/notebooks/colab_anime_to_video.ipynb)

Turn SFW anime keyframes from **`cagliostrolab/animagine-xl-4.0`** (with optional custom LoRA from `papinwit/anime-lora-distill-lab`) or text prompts into `.mp4` clips:

| `VIDEO_MODE` | Model (non-gated Diffusers) | Recommended GPU | Default Full Settings |
| --- | --- | --- | --- |
| `t2v_wan_1.3b` | `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` | **T4 / L4 / A100** | `832×480`, `49 frames`, `30 steps`, `16 fps` |
| `i2v_cogvideox_5b` | `THUDM/CogVideoX-5b-I2V` | **L4 (24 GB) / A100** | `720×480`, `49 frames`, `50 steps`, `8 fps` |
| `i2v_wan_14b_480p` | `Wan-AI/Wan2.1-I2V-14B-480P-Diffusers` | **A100 (40/80 GB)** | `~832×480`, `81 frames`, `40 steps`, `16 fps` |

### Test Commands

```bash
# Local CPU unit & notebook validation tests (no GPU needed)
python -m compileall -q src scripts tests
pytest -c pyproject.toml tests -v -W error

# Windows PowerShell with repo venv
.\.venv\Scripts\python.exe -m compileall -q src scripts tests
.\.venv\Scripts\pytest.exe -c pyproject.toml tests -v -W error
```

In **`notebooks/colab_anime_to_video.ipynb`**:
- **Single-shot mode:** leave **`SMOKE_TEST = True`** in Cell 4 for a fast `17-frame` verification saved under `results/smoke/video/`, then switch to **`SMOKE_TEST = False`** for full generation and automatic GitHub / Hugging Face backup under `results/video/`.
- **Multi-shot 1-clip Storyboard mode (Cell 6):** run **Cell 1 → Cell 2 → Cell 6** directly to generate the **12-shot ~1-minute** fight episode **`configs/storyboards/rooftop_rain_12shot_1min.json`** (*Rooftop Rain* / คืนฝนพรำบนดาดฟ้า — ~`60.75s` on A100, ~`73.5s` on L4, ~`36.75s` on T4; or switch to `rooftop_rain_4shot.json` for a quick 4-shot teaser), auto-selecting the model for your GPU (`VIDEO_MODE_SB = 'auto'`), saving resumable shot clips, and merging them into one browser-friendly H.264 MP4 via `ffmpeg`. Keep **`SMOKE_TEST_SB = True`** first, then switch to **`False`** for the full combined clip and automatic backup under `results/storyboard/`.

---

## AI Engineer Portfolio (12 Projects)

1. [text2sql-rlvr-lab](https://github.com/papinwit0323/text2sql-rlvr-lab) — LLM Reasoning RLVR (`GRPO` / `Dr. GRPO` / `GSPO`, SQLite)
2. [vlm-chart-rlvr-lab](https://github.com/papinwit0323/vlm-chart-rlvr-lab) — Multimodal VLM RLVR (`Qwen3-VL-8B` + `ChartQA`)
3. [thai-whisper-asr-lab](https://github.com/papinwit0323/thai-whisper-asr-lab) — Speech / Audio AI (`whisper-large-v3-turbo` Thai LoRA)
4. [rag-matryoshka-lab](https://github.com/papinwit0323/rag-matryoshka-lab) — RAG Vector Search (`MatryoshkaLoss`, 12× RAM)
5. [prompt-guardrail-lab](https://github.com/papinwit0323/prompt-guardrail-lab) — AI Safety Firewall *(real **+0.207 OOD AUC** measured on Colab)*
6. [tool-calling-dpo-lab](https://github.com/papinwit0323/tool-calling-dpo-lab) — AI Agent Function Calling (`SFT → DPO`)
7. [llm-distill-speedup-lab](https://github.com/papinwit0323/llm-distill-speedup-lab) — LLM Compression (`Qwen2.5-3B → 0.5B` Logit KD)
8. [code-rlvr-sandbox-lab](https://github.com/papinwit0323/code-rlvr-sandbox-lab) — Autonomous Code RLVR (`Qwen2.5-Coder-7B` bf16, Sandbox, `pass@k`)
9. [eg-sdpo-lab](https://github.com/papinwit0323/eg-sdpo-lab) — Research Fusion (`OPSD` + `SDPO` + `80/20 Rule`)
10. [visual-rag-colpali-lab](https://github.com/papinwit0323/visual-rag-colpali-lab) — OCR-Free Visual Document RAG (`ColQwen2` × `Light-ColPali`, 1-bit, Thai Demo)
11. [evo-merge-pareto-lab](https://github.com/papinwit0323/evo-merge-pareto-lab) — Multi-Objective Evolutionary Merging (`Evo-L2S` NSGA-II)
12. **`anime-lora-distill-lab`** — Anime LoRA (`Animagine XL 4.0`, Min-SNR-γ) + 4/6-Step Distillation → RTX 4050 6GB
