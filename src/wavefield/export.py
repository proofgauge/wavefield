"""Frame sequences and file export (PNG, GIF, MP4) for wavefield."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
from PIL import Image

from wavefield.presets import WaterPreset
from wavefield.render import WaterScene, to_uint8

FORMATS = ("png", "gif", "mp4")


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def _require_ffmpeg() -> None:
    if not ffmpeg_available():
        raise RuntimeError("ffmpeg was not found on PATH; install ffmpeg for GIF/MP4 export")


def infer_format(output: str | Path, fmt: str | None = None) -> str:
    if fmt:
        if fmt not in FORMATS:
            raise ValueError(f"unknown format {fmt!r}; choose from {', '.join(FORMATS)}")
        return fmt
    ext = Path(output).suffix.lower()
    if ext == ".png":
        return "png"
    if ext == ".gif":
        return "gif"
    if ext in (".mp4", ".m4v", ".mov"):
        return "mp4"
    raise ValueError(f"cannot infer format from {output!r}; pass --format png|gif|mp4")


def _check_size(width: int, height: int) -> None:
    if width < 16 or height < 16 or width > 7680 or height > 4320:
        raise ValueError("resolution must be between 16x16 and 7680x4320")


def frame_times(duration: float, fps: float) -> list[float]:
    if duration <= 0 or fps <= 0:
        raise ValueError("duration and fps must be positive")
    n = max(1, int(round(duration * fps)))
    return [i / fps for i in range(n)]


def iter_frames(
    preset: str | WaterPreset = "pacific-swell",
    *,
    width: int = 1280,
    height: int = 720,
    duration: float = 6.0,
    fps: float = 24.0,
    seed: int | None = None,
    progress: Callable[[int, int], None] | None = None,
    **overrides,
) -> Iterator[np.ndarray]:
    """Yield uint8 RGB frames of one seamlessly looping animation."""
    _check_size(width, height)
    times = frame_times(duration, fps)
    scene = WaterScene(preset, seed=seed, loop_seconds=duration, **overrides)
    for i, t in enumerate(times):
        yield to_uint8(scene.render(t, width, height))
        if progress is not None:
            progress(i + 1, len(times))


def render_still(
    preset: str | WaterPreset = "pacific-swell",
    *,
    width: int = 1280,
    height: int = 720,
    time: float = 0.0,
    seed: int | None = None,
    loop_seconds: float = 6.0,
    **overrides,
) -> np.ndarray:
    _check_size(width, height)
    scene = WaterScene(preset, seed=seed, loop_seconds=loop_seconds, **overrides)
    return to_uint8(scene.render(time, width, height))


def _encode_mp4(seq_dir: Path, out: Path, fps: float) -> None:
    _require_ffmpeg()
    cmd = [
        "ffmpeg", "-v", "error", "-y", "-framerate", f"{fps}", "-i", str(seq_dir / "frame_%05d.png"),
        "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-movflags", "+faststart", str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def _encode_gif(seq_dir: Path, out: Path, fps: float) -> None:
    _require_ffmpeg()
    vf = ("split[a][b];[a]palettegen=max_colors=256:stats_mode=diff[p];"
          "[b][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle")
    cmd = ["ffmpeg", "-v", "error", "-y", "-framerate", f"{fps}", "-i", str(seq_dir / "frame_%05d.png"),
           "-vf", vf, "-loop", "0", str(out)]
    subprocess.run(cmd, check=True, capture_output=True)


def render_to_file(
    output: str | Path,
    preset: str | WaterPreset = "pacific-swell",
    *,
    fmt: str | None = None,
    width: int = 1280,
    height: int = 720,
    duration: float = 6.0,
    fps: float = 24.0,
    time: float = 0.0,
    seed: int | None = None,
    progress: Callable[[int, int], None] | None = None,
    **overrides,
) -> dict:
    """Render a still or animation to ``output`` and return a small report dict."""
    out = Path(output)
    kind = infer_format(out, fmt)
    out.parent.mkdir(parents=True, exist_ok=True)
    started = __import__('time').perf_counter()
    if kind == "png":
        img = render_still(preset, width=width, height=height, time=time, seed=seed,
                           loop_seconds=duration, **overrides)
        Image.fromarray(img).save(out, optimize=True)
        frames = 1
    else:
        _require_ffmpeg()
        frames = 0
        with tempfile.TemporaryDirectory(prefix="wavefield-") as tmp:
            seq = Path(tmp)
            for i, frame in enumerate(iter_frames(preset, width=width, height=height, duration=duration,
                                                  fps=fps, seed=seed, progress=progress, **overrides)):
                Image.fromarray(frame).save(seq / f"frame_{i:05d}.png", compress_level=1)
                frames += 1
            if kind == "mp4":
                _encode_mp4(seq, out, fps)
            else:
                _encode_gif(seq, out, fps)
    name = preset if isinstance(preset, str) else preset.name
    return {
        "preset": name,
        "output": str(out),
        "format": kind,
        "frames": frames,
        "resolution": f"{width}x{height}",
        "fps": fps,
        "duration": duration if kind != "png" else 0.0,
        "seconds": round(__import__('time').perf_counter() - started, 3),
    }
