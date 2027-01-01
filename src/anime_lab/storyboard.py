"""Multi-shot anime storyboard loader and ffmpeg concatenation helpers (pure Python, zero GPU imports)."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class StoryboardShot:
    id: str
    name: str
    keyframe_prompt: str
    video_prompt: str
    seed_offset: int = 0


@dataclass(frozen=True)
class Storyboard:
    title: str
    title_th: str
    character_anchor: str
    negative_prompt: str
    video_negative_prompt: str
    shots: tuple[StoryboardShot, ...]


def _expand_placeholders(text: str, placeholders: dict[str, str]) -> str:
    out = text
    for key, val in placeholders.items():
        out = out.replace("{" + key + "}", val)
    return out.strip()


def load_storyboard(path: str | Path) -> Storyboard:
    """Load and validate a storyboard JSON file, expanding ``{anchor}`` and ``characters`` placeholders."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    title = str(raw.get("title", "")).strip()
    if not title:
        raise ValueError("Storyboard must define a non-empty 'title'.")
    anchor = str(raw.get("character_anchor", "")).strip()
    placeholders: dict[str, str] = {"anchor": anchor}
    chars_raw = raw.get("characters")
    if isinstance(chars_raw, dict):
        for k, v in chars_raw.items():
            placeholders[str(k)] = str(v).strip()
    shots_raw = raw.get("shots")
    if not isinstance(shots_raw, list) or not shots_raw:
        raise ValueError("Storyboard must contain a non-empty 'shots' list.")

    seen_ids: set[str] = set()
    shots: list[StoryboardShot] = []
    for idx, item in enumerate(shots_raw):
        sid = str(item.get("id", "")).strip()
        if not sid or "/" in sid or "\\" in sid:
            raise ValueError(f"Invalid shot id at index {idx}: {sid!r}")
        if sid in seen_ids:
            raise ValueError(f"Duplicate shot id: {sid!r}")
        seen_ids.add(sid)

        kf = _expand_placeholders(str(item.get("keyframe_prompt", "")), placeholders)
        vp = _expand_placeholders(str(item.get("video_prompt", "")), placeholders)
        if not kf or not vp:
            raise ValueError(f"Shot {sid!r} must have non-empty keyframe_prompt and video_prompt.")
        shots.append(
            StoryboardShot(
                id=sid,
                name=str(item.get("name", sid)).strip(),
                keyframe_prompt=kf,
                video_prompt=vp,
                seed_offset=int(item.get("seed_offset", idx)),
            )
        )

    return Storyboard(
        title=title,
        title_th=str(raw.get("title_th", title)).strip(),
        character_anchor=anchor,
        negative_prompt=str(raw.get("negative_prompt", "")).strip(),
        video_negative_prompt=str(raw.get("video_negative_prompt", "")).strip(),
        shots=tuple(shots),
    )


def build_concat_list_text(clip_paths: list[Path]) -> str:
    """Format an ffmpeg concat demuxer file using POSIX paths and escaped single quotes."""
    if not clip_paths:
        raise ValueError("clip_paths must not be empty.")
    lines: list[str] = []
    for p in clip_paths:
        posix = p.resolve().as_posix().replace("'", "'\\''")
        lines.append(f"file '{posix}'")
    return "\n".join(lines) + "\n"


def resolve_ffmpeg_exe() -> str:
    """Return system ``ffmpeg`` or the binary bundled with ``imageio-ffmpeg``."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise RuntimeError(
            "ffmpeg not found. Install system ffmpeg or `pip install imageio-ffmpeg`."
        ) from exc


def build_ffmpeg_concat_cmd(list_path: Path, output_path: Path, ffmpeg_exe: str = "ffmpeg") -> list[str]:
    """Build an ffmpeg command that concatenates clips into browser-friendly H.264 MP4."""
    return [
        ffmpeg_exe,
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-preset",
        "medium",
        "-movflags",
        "+faststart",
        "-an",
        str(output_path),
    ]


def write_concat_and_merge(
    clip_paths: list[Path],
    output_path: Path,
    *,
    ffmpeg_exe: str | None = None,
) -> Path:
    """Write a concat list next to ``output_path`` and merge clips into one MP4."""
    for p in clip_paths:
        if not p.is_file() or p.stat().st_size == 0:
            raise FileNotFoundError(f"Shot clip missing or empty: {p}")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    list_path = output_path.with_suffix(".concat.txt")
    list_path.write_text(build_concat_list_text(clip_paths), encoding="utf-8")

    exe = ffmpeg_exe or resolve_ffmpeg_exe()
    cmd = build_ffmpeg_concat_cmd(list_path, output_path, ffmpeg_exe=exe)
    res = subprocess.run(cmd, text=True, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg concat failed (exit {res.returncode}):\n{res.stderr.strip()}")
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError(f"ffmpeg completed but output file is empty: {output_path}")
    return output_path
