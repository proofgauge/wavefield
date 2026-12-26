"""Proof sheet (3x2 showcase of the six water presets) and the demo GIF montage."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from wavefield.export import _encode_gif
from wavefield.presets import PRESET_NAMES, PRESETS
from wavefield.render import WaterScene, to_uint8

BG = (8, 12, 18)
PANEL = (13, 19, 28)
LINE = (32, 44, 58)
TEXT = (234, 240, 244)
MUTED = (138, 156, 172)
ACCENT = (86, 196, 214)

_SANS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]
_SANS_BOLD = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]
_SERIF = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
]


def font(size: int, kind: str = "sans") -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    paths = {"sans": _SANS, "bold": _SANS_BOLD, "serif": _SERIF}[kind]
    for path in paths:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def tracked(draw: ImageDraw.ImageDraw, xy, text: str, fnt, fill, spacing: float = 2.0) -> float:
    x, y = xy
    for ch in text:
        draw.text((x, y), ch, font=fnt, fill=fill)
        x += draw.textlength(ch, font=fnt) + spacing
    return x


def _wrap(draw: ImageDraw.ImageDraw, text: str, fnt, max_w: float) -> list[str]:
    lines: list[str] = []
    cur = ""
    for word in text.split():
        trial = (cur + " " + word).strip()
        if draw.textlength(trial, font=fnt) > max_w and cur:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines


def build_proof_sheet(
    output: str | Path,
    *,
    cell_width: int = 800,
    seed: int | None = None,
    time: float = 1.5,
    columns: int = 3,
) -> Path:
    """Render every preset at ``time`` and lay them out as a labelled grid."""
    if cell_width < 160:
        raise ValueError("cell_width must be at least 160")
    cw = cell_width
    ch = round(cw * 9 / 16)
    cols = max(1, columns)
    names = list(PRESET_NAMES)
    rows = (len(names) + cols - 1) // cols
    pad = round(cw * 0.05)
    gap = round(cw * 0.03)
    cap_h = round(cw * 0.105)
    header_h = round(cw * 0.19)
    footer_h = round(cw * 0.05)
    width = pad * 2 + cols * cw + (cols - 1) * gap
    height = header_h + rows * (ch + cap_h) + (rows - 1) * gap + footer_h

    canvas = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(canvas)
    s = cw / 800.0
    tracked(d, (pad, pad * 0.55), "WAVEFIELD  ·  PROOF SHEET  ·  v1.0.0", font(round(20 * s), "bold"), ACCENT, 3.0 * s)
    d.text((pad - 2, pad * 0.55 + 30 * s), "Six procedural water surfaces", font=font(round(50 * s), "serif"), fill=TEXT)
    sub = "Gerstner + spectral FFT waves  ·  Fresnel sky reflection  ·  specular glitter paths  ·  foam  ·  caustics  ·  rain ripples"
    d.text((pad, header_h - 34 * s), sub, font=font(round(17 * s)), fill=MUTED)
    d.line([(pad, header_h - 10 * s), (width - pad, header_h - 10 * s)], fill=LINE, width=1)

    f_idx = font(round(14 * s), "bold")
    f_name = font(round(26 * s), "serif")
    f_desc = font(round(14 * s))
    for i, name in enumerate(names):
        r, c = divmod(i, cols)
        x = pad + c * (cw + gap)
        y = header_h + r * (ch + cap_h + gap)
        scene = WaterScene(name, seed=seed)
        img = Image.fromarray(to_uint8(scene.render(time, cw, ch)))
        canvas.paste(img, (x, y))
        d.rectangle([x, y, x + cw - 1, y + ch - 1], outline=LINE, width=1)
        p = PRESETS[name]
        cy = y + ch + 10 * s
        tracked(d, (x + 2, cy + 8 * s), f"{i + 1:02d}", f_idx, ACCENT, 1.5 * s)
        d.text((x + 34 * s, cy - 2 * s), p.title, font=f_name, fill=TEXT)
        desc = _wrap(d, p.description, f_desc, cw - 40 * s)
        if desc:
            d.text((x + 36 * s, cy + 34 * s), desc[0], font=f_desc, fill=MUTED)

    foot = "proofgauge / wavefield   ·   CPU-only procedural renderer   ·   MIT"
    d.text((pad, height - footer_h + 4 * s), foot, font=font(round(14 * s)), fill=MUTED)
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, optimize=True)
    return out


def build_demo_gif(
    output: str | Path,
    *,
    width: int = 480,
    fps: int = 12,
    seconds_per_preset: float = 3.0,
    presets: tuple[str, ...] | None = None,
    seed: int | None = None,
) -> Path:
    """Animated montage: each preset plays a short loop, cross-faded into the next."""
    names = list(presets or PRESET_NAMES)
    height = round(width * 9 / 16)
    n = max(2, int(round(seconds_per_preset * fps)))
    fade = max(1, int(round(0.5 * fps)))
    clips: list[list[np.ndarray]] = []
    for name in names:
        scene = WaterScene(name, seed=seed, loop_seconds=seconds_per_preset)
        clips.append([to_uint8(scene.render(i / fps, width, height)).astype(np.float32) for i in range(n)])
    frames: list[np.ndarray] = []
    k = len(clips)
    for ci, clip in enumerate(clips):
        nxt = clips[(ci + 1) % k]
        for i in range(n):
            f = clip[i]
            if i >= n - fade:
                a = (i - (n - fade) + 1) / (fade + 1)
                f = f * (1 - a) + nxt[i - (n - fade)] * a
            frames.append(f)
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="wavefield-demo-") as tmp:
        seq = Path(tmp)
        for i, f in enumerate(frames):
            Image.fromarray(np.clip(f + 0.5, 0, 255).astype(np.uint8)).save(seq / f"frame_{i:05d}.png", compress_level=1)
        _encode_gif(seq, out, fps, len(frames))
    return out
