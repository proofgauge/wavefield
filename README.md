# wavefield

**Procedural ocean, river and caustic water surface simulator** — a CPU-only renderer that turns directional Gerstner swells and Phillips-spectrum FFT wave fields into cinematic water: Fresnel sky reflections, deep-water absorption with turquoise subsurface scattering through crests, sun and moon specular glitter paths, breaking-crest foam and spray, refracted underwater caustics, and expanding raindrop ripples. Every animation is periodic in time, so loops are seamless. Includes a local dark-mode web UI, `wavefield studio`.

![wavefield demo montage cycling through the six water presets](docs/demo.gif)

---

## Proof Sheet

All six curated water presets.

![wavefield proof sheet: six procedural water surfaces in a 3x2 grid](docs/proof-sheet.png)

---

## Presets

| # | Preset | Look |
| --- | --- | --- |
| 01 | `pacific-swell` | Deep indigo open-ocean swell with sunlit turquoise crests and whitecap foam |
| 02 | `golden-harbor` | Calm sunset harbor with a shimmering amber and gold specular glitter path |
| 03 | `moonlit-sea` | Midnight silver moonlight path across rolling dark swells |
| 04 | `emerald-caustics` | Top-down crystal-clear shallow lagoon with refracted light caustics on the sandy floor |
| 05 | `rain-pond` | Tranquil dark pond with expanding concentric raindrop ripples and soft reflections |
| 06 | `storm-gale` | Steep choppy North Atlantic storm waves with spray and foam streaks |

## How it renders

- **Waves**: a cascade of directional Gerstner components (analytic height, slope and Jacobian) plus tileable Tessendorf-style spectral FFT fields for wind detail and capillary micro-detail, sampled with periodic bicubic interpolation. Frequencies are quantised to the loop length. Foam, spray and glitter textures cross whole tiles per loop.
- **Optics**: Schlick Fresnel with water's F0 ≈ 0.02, sky-dome reflection along the mirrored view ray, absorption-based body colour, view- and light-dependent subsurface scattering on crests, GGX sun specular with resolved microfacet glitter, and a reflected sun/moon disc.
- **Foam & spray**: breaking potential from crest height, slope and Jacobian folding, thresholded against wind-stretched turbulent noise for lacy whitecaps, streaks and spindrift; airborne spray haze in storms.
- **Caustics**: sunlight refracted through the lagoon surface (Snell's law) and splatted onto the sandy floor, so focusing produces the bright caustic network.
- **Rain**: concentric ripple rings from drops with randomised impact times, echoed across the loop boundary for seamless looping.
- **Finish**: bloom, ACES filmic tonemapping, vignette, saturation and fine film grain.
- **Pure CPU**: NumPy + Pillow for pixels, ffmpeg for GIF/MP4 encoding. No GPU, no network.

## Installation

```bash
pip install -e .
# with dev tools (pytest, ruff):
pip install -e ".[dev]"
```

Requires Python 3.11+. Install `ffmpeg` on `PATH` for GIF and MP4 output.

## Quick Start

```bash
# Still frame
wavefield render -p pacific-swell -o swell.png --resolution 1920x1080

# Seamless 6-second loop
wavefield render -p golden-harbor -o harbor.mp4 --duration 6 --fps 24 --resolution 1920x1080
wavefield render -p rain-pond -o pond.gif --resolution 640x360 --fps 15

# Shape the sea
wavefield render -p storm-gale -o gale.mp4 --wind 24 --swell 1.3 --choppiness 1.1 --sun-elevation 12

# Proof sheet and demo montage
wavefield sheet -o docs/proof-sheet.png
wavefield demo -o docs/demo.gif

# Interactive studio
wavefield studio --open
```

## CLI Reference

```
wavefield render [-p PRESET] [-o OUTPUT] [-f png|gif|mp4] [--seed N]
                 [--wind M/S] [--swell MULT] [--choppiness C]
                 [--sun-elevation DEG] [--sun-azimuth DEG] [--foam AMOUNT]
                 [--time SEC] [--duration SEC] [--fps FPS] [--resolution WxH]
                 [--progress] [--json]
wavefield sheet  [-o proof-sheet.png] [--cell-width PX] [--seed N] [--time SEC]
wavefield demo   [-o demo.gif] [--width PX] [--fps N]
wavefield studio [--host 127.0.0.1] [--port 8765] [--open]
wavefield list
```

The output format is inferred from the extension (`.png`, `.gif`, `.mp4`) unless `-f` is given. `--time` picks the moment of a still; `--duration` is the loop length for animations.

## Python API

```python
from wavefield import WaterScene, render_frame, to_uint8
from wavefield.export import iter_frames, render_to_file
from PIL import Image

# One frame as float RGB in [0, 1]
frame = render_frame("moonlit-sea", t=1.5, width=1280, height=720, seed=7)
Image.fromarray(to_uint8(frame)).save("moon.png")

# Reuse one scene for a seamless loop with overrides
scene = WaterScene("storm-gale", seed=3, loop_seconds=4.0, wind_speed=22.0)
for i in range(96):
    img = scene.render(i / 24, 1280, 720)

# Export directly
render_to_file("lagoon.mp4", "emerald-caustics", width=1920, height=1080, duration=5, fps=24)
```

`WaterScene` accepts any `WaterPreset` field as a keyword override (`wind_speed`, `swell_amplitude`, `choppiness`, `sun_elevation_deg`, `foam`, `exposure`, …).

## Checking wave direction and crest compression

Coordinates are in metres and time in seconds. The direction angle is measured from +x toward +z and denotes travel **toward** that heading. For a single Gerstner wave with phase θ, the height is A sin θ and the displacement along the heading is q A cos θ. At the crest the projected area contracts by a factor of 1 − q A k. The signed horizontal Jacobian tracks that compression.

```python
import math
import numpy as np
from wavefield.waves import GerstnerWave, eval_gerstner

wave = GerstnerWave((1, 0), 2 * math.pi, 0.4, 0.5, math.pi / 2, 1)

def sample(x):
    return eval_gerstner([wave], np.array([x]), np.zeros(1), 0)

eps = 1e-5
area = 1 + (sample(eps).dx - sample(-eps).dx) / (2 * eps)
np.testing.assert_allclose(area, sample(0.0).jacobian, atol=1e-9)
```

The original displaced geometry gave 1.2 while the analytic determinant gave 0.8. Both now give 0.8. In the Fourier tile the temporal phase follows NumPy's inverse transform convention. Its amplitude parameter scales power, so quadrupling it doubles normalised height. The displacement scale applies to each derivative before taking the determinant. Zero wind yields a flat wind-detail spectrum. Independent swell and capillary layers can still be present.

This is a visual model. The renderer approximates inverse displacement in one step. It quantises frequencies to fit a loop, which changes deep-water phase speeds. Changes to displacement and texture drift can change the appearance of earlier seeds. The gallery shows the original release.

## Loop and export checks

Run `python -m pytest -q tests/test_wave_contract.py`. The tests measure derivatives with finite differences, locate known Fourier peaks and compare the final instant **before** a loop boundary to the first frame. Comparing only 0 and the wrapped endpoint misses discontinuities.

A clip has `N = max(1, round(duration * fps))` uniformly spaced phases with the endpoint excluded. The JSON report retains requested size and duration alongside the encoded values. MP4 may add one pixel on the right or bottom. GIF delays are quantised to centiseconds. A successful render replaces the output after encoding completes. Use FFmpeg with libx264 and ffprobe to run the MP4 decoder check.

## wavefield studio

```bash
wavefield studio --port 8765 --open
```

Opens a local dark-mode UI (stdlib `http.server`, bound to 127.0.0.1) with a preset picker, sliders for wind, swell, choppiness, sun elevation/azimuth and foam, a seed field, a timeline scrubber with play/pause preview, and PNG / GIF / MP4 export.

## Reusing wave data

`WaterScene` constructs only the Fourier fields needed by the selected
view. A pond uses its small ripple field. A lagoon uses the larger caustic
field. Reuse the scene across frames to avoid rebuilding those fields.
For a custom water query, `field.sample_profile(x, z, t)` returns height,
`dhdx` and `dhdz` with three inverse Fourier transforms. Use `field.sample`
for horizontal displacement and the full Jacobian. Requesting full geometry
after a profile at the same time recomputes the maps.

Run `python -m pytest -q tests/test_spectral_resources.py` to compare the
two samplers on odd and even grids, confirm field selection and check
transform counts. Full-resolution image buffers and active wave fields
still contribute to peak memory during rendering.

## Development

```bash
ruff check .
pytest
```

## License

MIT © 2026 proofgauge

### Check keyboard access and preview sizing

The check verifies form labels and confirms that the preview and controls fit at eight window widths, including 320 px.

Start Studio on the loopback interface. With Node.js, Playwright and its Chromium
browser installed for testing, run this command in another terminal from the
repository root, substituting the local URL printed by Studio.

```sh
node tests/check-studio.cjs http://127.0.0.1:8000/
```

Set `STUDIO_BROWSER` to `firefox` or `webkit` to run the same test with the
corresponding installed Playwright browser.
