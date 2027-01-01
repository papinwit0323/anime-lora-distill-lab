# คู่มือเจาะลึก: เทรน Anime LoRA บน Colab แล้วเร่ง 4-Step รันบน RTX 4050 (6 GB)

โปรเจกต์ **`anime-lora-distill-lab`** ออกแบบให้เชื่อม **Cloud Training (Colab A100/L4)** กับ **Local Inference (RTX 4050 Laptop 6 GB VRAM)** ได้อย่างลงตัวและเป็นระบบวิศวกรรมจริงครับ

---

## 1. 3 ทริกวิศวกรรมใน `train_lora.py` ที่ทำให้เทรน SDXL เร็วและไม่ OOM
1. **Pre-Cached `fp32` VAE Latents:**
   - **ปัญหาคลาสสิกของ SDXL:** ตัว VAE มักเกิด NaN / ภาพดำถ้า encode ใน `fp16`!
   - **วิธีแก้:** Encode รูปทั้งหมดผ่าน VAE ใน **`float32`** ครั้งเดียว แล้ว **`del vae` + `torch.cuda.empty_cache()`** คืน VRAM ทันที
2. **Pre-Cached Dual Text Encoders (`CLIP-L` + `CLIP-G`):**
   - SDXL มี text encoder 2 ตัวรวมกันกิน VRAM หลาย GB — เรา encode caption ทั้งหมดเก็บเป็น tensor CPU ครั้งเดียวแล้วลบทิ้งก่อนเริ่มเทรน UNet! (ประหยัด VRAM **~6–8 GB**, เร็วขึ้น **~3×**)
3. **Min-SNR-γ Weighting (Hang et al., ICCV 2023, `γ = 5.0`):**
   - ถ่วงน้ำหนัก MSE loss แต่ละ timestep ด้วย $w_t = \min(\text{SNR}(t), \gamma) / \text{SNR}(t)$ (สำหรับ `epsilon`) หรือ $/ (\text{SNR}(t) + 1)$ (สำหรับ `v_prediction`) เพื่อไม่ให้ noise ช่วงต้น/ปลายกลบ gradient ของรายละเอียดลายเส้น!
   - เก็บ trainable LoRA params เป็น **`float32`** เสมอแม้ตอนรัน `bf16`/`fp16` autocast

---

## 2. Step Distillation: 28 Steps → 6 Steps (`LCM`) → 4 Steps (`SDXL-Lightning`)
หลังได้ไฟล์ **`pytorch_lora_weights.safetensors`** (~50–120 MB) เราใช้ **multi-adapter hot-swapping (`set_adapters`)** เทียบ 4 โหมดบน prompt & seed เดียวกันเป๊ะ:

| โหมด | Steps | CFG | Scheduler | จุดเด่น |
|---|---|---|---|---|
| `base_28step` | 28 | 6.0 | `EulerDiscrete` | เพดานคุณภาพของ `Animagine XL 4.0` เดิม |
| `lora_28step` | 28 | 6.0 | `EulerDiscrete` | ภาพสไตล์ใหม่ที่เทรนเพิ่ม |
| `lora_lcm_6step` | 6 | 1.5 | `LCMScheduler` | เร็วขึ้น ~4× (Latent Consistency Model) |
| `lora_lightning_4step` | 4 | **0.0** | `EulerDiscrete (trailing)` | เร็วขึ้น **~5–6×** (Progressive Adversarial Distillation — บน **RTX 4050 6GB** เหลือ ~3–6 วิ/รูป!) |

---

## 3. เอามารันบนเครื่อง RTX 4050 Laptop (6 GB VRAM) ของคุณอย่างไร?

### วิธี A: ผ่าน Python (`scripts/generate_local.py`)
```bash
python scripts/generate_local.py \
  --prompt "sks_anime, 1girl, solo, silver hair, neon tokyo night, rain, masterpiece, best quality" \
  --lora-path pytorch_lora_weights.safetensors \
  --lightning --steps 4
```
สคริปต์เปิด **`enable_model_cpu_offload()` + `vae.enable_slicing()` + `vae.enable_tiling()` + `vae.to(float32)`** ให้อัตโนมัติ รันใน 6 GB VRAM ได้เสถียร!

### วิธี B: ผ่าน ComfyUI (GUI ลากวาง!)
1. วาง `animagine-xl-4.0.safetensors` ใน `ComfyUI/models/checkpoints/`
2. วาง **`comfyui_lora.safetensors`** (รูปแบบ Kohya/ComfyUI พร้อม `.alpha` tensors!) และ `sdxl_lightning_4step_lora.safetensors` ใน `ComfyUI/models/loras/` *(ส่วน `pytorch_lora_weights.safetensors` ใช้กับ `diffusers` / `generate_local.py`)*
3. ลากไฟล์ **`comfyui/animagine_xl4_4step_workflow.json`** ลงหน้า ComfyUI แล้วกด **Queue Prompt**! (ตั้ง `steps=4`, `cfg=1.0`, `euler`, `sgm_uniform`, `strength_clip=0.0` สำหรับ UNet-only LoRA ไว้ให้แล้ว)
