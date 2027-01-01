import ast
import json
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from anime_lab.config import load_config, validate_config
from anime_lab.dataset import apply_trigger_word, load_local_image_dataset, resize_and_center_crop
from anime_lab.plot import generate_anime_plots
from anime_lab.snr import compute_snr_np, min_snr_weights_np

ROOT = Path(__file__).resolve().parent.parent
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_configs_and_lazy_imports():
    d = load_config(ROOT / "configs" / "default.yaml")
    s = load_config(ROOT / "configs" / "smoke.yaml")
    assert d.base_model_name == "cagliostrolab/animagine-xl-4.0"
    assert d.resolution == 1024 and d.snr_gamma == 5.0
    assert s.results_dir == "results/smoke" and s.output_dir == "outputs/smoke"
    s.resolution = 750  # not divisible by 64
    with pytest.raises(ValueError, match="divisible by 64"):
        validate_config(s)

    for rel in ("src/anime_lab/train_lora.py", "src/anime_lab/benchmark.py"):
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert a.name.split(".")[0] not in {"torch", "diffusers", "transformers", "peft", "datasets"}
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in {"torch", "diffusers", "transformers", "peft", "datasets"}


def test_min_snr_gamma_exact_math():
    alphas = np.array([0.99, 0.5, 0.1], dtype=np.float64)
    ts = np.array([0, 1, 2], dtype=np.int64)
    snr = compute_snr_np(alphas, ts)
    assert math.isclose(snr[0], 99.0, rel_tol=1e-6)
    assert math.isclose(snr[1], 1.0, rel_tol=1e-6)

    w_eps = min_snr_weights_np(alphas, ts, gamma=5.0, prediction_type="epsilon")
    assert math.isclose(w_eps[0], 5.0 / 99.0, rel_tol=1e-5)
    assert math.isclose(w_eps[1], 1.0, rel_tol=1e-5)
    assert math.isclose(w_eps[2], 1.0, rel_tol=1e-5)

    w_v = min_snr_weights_np(alphas, ts, gamma=5.0, prediction_type="v_prediction")
    assert math.isclose(w_v[0], 5.0 / 100.0, rel_tol=1e-5)
    assert math.isclose(w_v[1], 1.0 / 2.0, rel_tol=1e-5)
    assert np.all(min_snr_weights_np(alphas, ts, gamma=0.0) == 1.0)


def test_dataset_trigger_and_local_loader(tmp_path: Path):
    assert apply_trigger_word("1girl, blue eyes", "sks_anime") == "sks_anime, 1girl, blue eyes"
    assert apply_trigger_word("sks_anime, 1boy", "sks_anime") == "sks_anime, 1boy"
    assert apply_trigger_word("", "sks_anime") == "sks_anime"

    cropped = resize_and_center_crop(Image.new("RGB", (400, 200), color=(20, 40, 60)), 128)
    assert cropped.size == (128, 128) and cropped.mode == "RGB"

    Image.new("RGB", (320, 240), color="red").save(tmp_path / "a.png")
    (tmp_path / "a.txt").write_text("1girl, smiling", encoding="utf-8")
    Image.new("RGB", (240, 320), color="blue").save(tmp_path / "b.png")  # no caption file -> trigger only
    samples = load_local_image_dataset(tmp_path, trigger_word="sks_test", resolution=128)
    assert len(samples) == 2
    assert samples[0].caption == "sks_test, 1girl, smiling"
    assert samples[1].caption == "sks_test"


def test_plots_comfyui_and_colab_notebook(tmp_path: Path):
    (tmp_path / "train_metrics.jsonl").write_text(
        json.dumps({"step": 1, "loss": 0.19}) + "\n" + json.dumps({"step": 10, "loss": 0.11}) + "\n",
        encoding="utf-8",
    )
    sample_dir = tmp_path / "samples"
    sample_dir.mkdir()
    recs = []
    prompts = ["prompt 1", "prompt 2"]
    for name, sec, sp, clip in (("base_28step", 6.0, 1.0, 31.2), ("lora_28step", 6.2, 0.97, 32.0), ("lora_lcm_6step", 1.5, 4.0, 30.8), ("lora_lightning_4step", 1.1, 5.45, 31.0)):
        paths = []
        for pi in range(len(prompts)):
            p = sample_dir / f"{name}_p{pi}.png"
            Image.new("RGB", (128, 160), color=(40 * (pi + 1), 100, 160)).save(p)
            paths.append(f"samples/{p.name}")
        recs.append({"name": name, "mean_sec_per_img": sec, "speedup_vs_base": sp, "clip_score_mean": clip, "image_paths": paths})
    (tmp_path / "benchmark.json").write_text(json.dumps({"eval_prompts": prompts, "records": recs}), encoding="utf-8")

    created = generate_anime_plots(tmp_path)
    assert {p.name for p in created} == {"training_loss.png", "speed_vs_clipscore.png", "comparison_grid.png"}
    for p in created:
        assert p.read_bytes().startswith(PNG_MAGIC)

    # Kohya/ComfyUI key conversion test
    from anime_lab.train_lora import peft_key_to_kohya_key

    assert (
        peft_key_to_kohya_key("down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0.lora_A.weight")
        == "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_out_0.lora_down.weight"
    )
    assert (
        peft_key_to_kohya_key("unet.up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q.lora_B.weight")
        == "lora_unet_up_blocks_0_attentions_0_transformer_blocks_0_attn2_to_q.lora_up.weight"
    )

    # ComfyUI workflow graph link IDs consistency
    wf = json.loads((ROOT / "comfyui" / "animagine_xl4_4step_workflow.json").read_text(encoding="utf-8"))
    link_ids = [lnk[0] for lnk in wf["links"]]
    assert wf["last_link_id"] == max(link_ids)
    assert len(link_ids) == len(set(link_ids))

    # Colab notebook checks
    nb = json.loads((ROOT / "notebooks" / "colab_anime_lora_distill.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    full = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "HF_REPO_ID = 'papinwit/anime-lora-distill-lab'" in full
    assert "'diff', '--cached', '--name-only'" in full
    assert "results/smoke/train_meta.json" in full
    first_code = next(c for c in nb["cells"] if c["cell_type"] == "code")
    first_src = "".join(first_code["source"])
    assert first_src.index("pip install") < first_src.index("import torch")
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        lines = [
            (l[: len(l) - len(l.lstrip())] + "pass") if l.lstrip().startswith(("!", "%")) else l
            for l in "".join(cell["source"]).splitlines()
        ]
        ast.parse("\n".join(lines), filename=f"cell_{idx}.py")


def test_anime_to_video_notebook_valid():
    nb = json.loads((ROOT / "notebooks" / "colab_anime_to_video.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    full = "\n".join("".join(c["source"]) for c in nb["cells"])

    # Identity, backup hardening, smoke separation, and verified Diffusers repo IDs
    assert "HF_REPO_ID = 'papinwit/anime-lora-distill-lab'" in full
    assert "def backup_now(" in full
    assert "'diff', '--cached', '--name-only'" in full
    assert "'rev-list', '--count', 'origin/main..HEAD'" in full
    assert "results/smoke" in full
    assert "SMOKE_TEST = True" in full
    assert "cagliostrolab/animagine-xl-4.0" in full
    assert "Wan-AI/Wan2.1-T2V-1.3B-Diffusers" in full
    assert "THUDM/CogVideoX-5b-I2V" in full
    assert "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers" in full

    # Never manually cast SDXL CUDA pipeline VAE to float32
    assert "pipe.vae.to(torch.float32)" not in full
    assert "sdxl_pipe.vae.to(torch.float32)" not in full

    # SDXL default keyframe dimensions must both be divisible by 64
    assert "KEYFRAME_WIDTH = 896" in full
    assert "KEYFRAME_HEIGHT = 512" in full

    # Multi-shot storyboard runner (Cell 6) checks
    assert "configs/storyboards/rooftop_rain_12shot_1min.json" in full
    assert "SMOKE_TEST_SB = True" in full
    assert "smoke/storyboard" in full
    assert "write_concat_and_merge" in full
    assert "FORCE_REGEN" in full
    assert "sdxl_sb.vae.to(torch.float32)" not in full

    # First code cell must install packages before importing torch
    first_code = next(c for c in nb["cells"] if c["cell_type"] == "code")
    first_src = "".join(first_code["source"])
    assert first_src.index("pip install") < first_src.index("import torch")
    assert "imageio-ffmpeg" in first_src and "ftfy" in first_src
    assert "protobuf" in first_src and "sentencepiece" in first_src

    # Every code cell must parse cleanly as Python after stripping IPython magic lines
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        lines = [
            (l[: len(l) - len(l.lstrip())] + "pass") if l.lstrip().startswith(("!", "%")) else l
            for l in "".join(cell["source"]).splitlines()
        ]
        ast.parse("\n".join(lines), filename=f"video_cell_{idx}.py")


def test_storyboard_preset_and_ffmpeg_helpers(tmp_path: Path):
    from anime_lab.storyboard import build_concat_list_text, build_ffmpeg_concat_cmd, load_storyboard

    sb = load_storyboard(ROOT / "configs" / "storyboards" / "rooftop_rain_4shot.json")
    assert sb.title == "Rooftop Rain"
    assert len(sb.shots) == 4
    assert len({s.id for s in sb.shots}) == 4
    import re

    for shot in sb.shots:
        assert "{anchor}" not in shot.keyframe_prompt
        assert "{anchor}" not in shot.video_prompt
        assert sb.character_anchor in shot.keyframe_prompt
        assert len(re.findall(r"[A-Za-z0-9']+|[.,!?;:-]", shot.keyframe_prompt)) <= 70

    sb12 = load_storyboard(ROOT / "configs" / "storyboards" / "rooftop_rain_12shot_1min.json")
    assert len(sb12.shots) == 12
    assert len({s.id for s in sb12.shots}) == 12
    assert len({s.seed_offset for s in sb12.shots}) == 12
    for shot in sb12.shots:
        for ph in ("{anchor}", "{hero}", "{rival}", "{style}"):
            assert ph not in shot.keyframe_prompt
            assert ph not in shot.video_prompt
        assert "webtoon anime" in shot.keyframe_prompt
        assert len(re.findall(r"[A-Za-z0-9']+|[.,!?;:-]", shot.keyframe_prompt)) <= 70

    c1 = tmp_path / "shot's_01.mp4"
    c2 = tmp_path / "shot_02.mp4"
    c1.write_bytes(b"fake1")
    c2.write_bytes(b"fake2")
    concat_txt = build_concat_list_text([c1, c2])
    assert "'\\''" in concat_txt
    assert "shot_02.mp4" in concat_txt
    assert "\\" not in concat_txt or "'\\''" in concat_txt

    cmd = build_ffmpeg_concat_cmd(tmp_path / "list.txt", tmp_path / "final.mp4", ffmpeg_exe="ffmpeg")
    assert cmd[0] == "ffmpeg"
    assert "libx264" in cmd and "yuv420p" in cmd and "+faststart" in cmd

    # Invalid storyboard schema check
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"title": "Empty", "shots": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty 'shots'"):
        load_storyboard(bad)
