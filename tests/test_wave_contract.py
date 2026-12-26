"""Analytical and decoder checks independent of the scene's appearance."""

import json
import math
import shutil
import subprocess

import numpy as np
import pytest

from wavefield import WaterScene
from wavefield.export import frame_times, render_to_file
from wavefield.studio import _resolution
from wavefield.waves import GerstnerWave, SpectralField, eval_gerstner


def test_displacement_derivatives_agree_with_compressed_area():
    waves = [GerstnerWave((1, 0), 2 * math.pi, 0.4, 0.5, math.pi / 2, 1.0),
             GerstnerWave((0.6, 0.8), 3.0, 0.1, 0.6, -0.4, 2.0)]
    x, z = np.meshgrid(np.linspace(-5, 5, 17), np.linspace(-3, 3, 13))

    def at(dx, dz):
        s = eval_gerstner(waves, x + dx, z + dz, 0.3)
        return np.stack([x + dx + s.dx, z + dz + s.dz, s.height])

    step = 1e-5
    xx, zx, hx = (at(step, 0) - at(-step, 0)) / (2 * step)
    xz, zz, hz = (at(0, step) - at(0, -step)) / (2 * step)
    sample = eval_gerstner(waves, x, z, 0.3)
    np.testing.assert_allclose(sample.jacobian, xx * zz - xz * zx, atol=1e-9)
    np.testing.assert_allclose(sample.dhdx, hx, atol=1e-9)
    np.testing.assert_allclose(sample.dhdz, hz, atol=1e-9)


def test_crest_trough_and_integer_broadcast_inputs():
    wave = GerstnerWave((1, 0), 2, 0.2, 0.5, math.pi / 2, 1)
    result = eval_gerstner([wave], np.array([[0, 1]]), np.zeros((3, 1), int), 0)
    assert result.height.shape == (3, 2)
    assert np.all(result.jacobian[:, 0] < 1)
    assert np.all(result.jacobian[:, 1] > 1)


@pytest.mark.parametrize("scale", [0, 0.5, 1, 2, 4])
def test_two_known_fourier_modes_and_scaled_area(scale):
    # h = 0.2 cos(x - pi*t/2) + 0.3 cos(z - pi*t/2)
    f = SpectralField(size=32, tile=math.tau, loop_seconds=4)
    f._norm = 1
    f.h0.fill(0)
    f.h0_conj_neg.fill(0)
    f.h0[0, 1] = f.h0_conj_neg[0, -1] = 0.1
    f.h0[1, 0] = f.h0_conj_neg[-1, 0] = 0.15
    f.omega.fill(math.pi / 2)
    s = f.sample(np.zeros(1), np.zeros(1), 0, scale)
    assert s.height[0] == pytest.approx(scale * 0.5)
    assert s.jacobian[0] == pytest.approx((1 - scale * 0.2) * (1 - scale * 0.3), abs=1e-7)
    # A positive frequency mode moves a quarter tile downwind in one second.
    assert np.argmax(f._maps(1)["height"][0]) == 8


def test_calm_spectrum_is_flat_and_finite():
    with np.errstate(all="raise"):
        field = SpectralField(size=32, wind_speed=0)
        s = field.sample(np.arange(4), np.zeros(4), 0.5)
    np.testing.assert_array_equal(s.height, 0)
    np.testing.assert_array_equal(s.dx, 0)
    np.testing.assert_array_equal(s.jacobian, 1)


def test_spectral_power_multiplier_survives_normalisation():
    a, b = (SpectralField(size=32, amplitude=power, seed=4) for power in (1, 4))
    np.testing.assert_allclose(b._maps(1.3)["height"], 2 * a._maps(1.3)["height"], atol=1e-10)


@pytest.mark.parametrize("kwargs", [{"tile": 0}, {"wind_speed": -1}, {"amplitude": -1},
                                    {"loop_seconds": 0}, {"choppiness": math.nan}, {"size": 1}])
def test_invalid_spectrum(kwargs):
    with pytest.raises(ValueError):
        SpectralField(**kwargs)


@pytest.mark.parametrize("preset", ["storm-gale", "pacific-swell", "moonlit-sea"])
def test_loop_limit_from_the_left(preset):
    # Comparing t=0 with t=T alone cannot catch a texture reset at the seam.
    s = WaterScene(preset, loop_seconds=4)
    a = s.render(0, 128, 72)
    b = s.render(4 - 1e-7, 128, 72)
    assert np.abs(a - b).mean() < 1e-5
    # A single grazing ray can cross a bisection bin over a finite interval.
    # At the last representable phase the largest difference should remain
    # below one output code value, even at the brightest glints.
    before = s.render(np.nextafter(4.0, 0.0), 128, 72)
    assert np.abs(a - before).max() < 1 / 255


def test_intersection_height_agrees_with_full_surface():
    s = WaterScene("golden-harbor", loop_seconds=4)
    x, z = np.meshgrid(np.linspace(-5, 5, 17), np.linspace(-3, 3, 13))
    np.testing.assert_allclose(s._height_xz(x, z, 0.2), s.surface_xz(x, z, 0.2)[0], atol=1e-12)


def test_uniform_frame_times_include_wrap_interval():
    times = frame_times(0.26, 10)
    np.testing.assert_allclose(np.diff([*times, 0.26]), [0.26 / 3] * 3)
    assert _resolution({"resolution": "1080x1920"}, 960) == (540, 960)


def test_preserve_existing_file_on_format_conflict_and_failure(tmp_path, monkeypatch):
    from wavefield import export

    path = tmp_path / "sea.mp4"
    path.write_bytes(b"existing")
    with pytest.raises(ValueError):
        render_to_file(path, fmt="png")

    def fail(seq, out, fps):
        out.write_bytes(b"partial")
        raise subprocess.CalledProcessError(1, "ffmpeg", stderr=b"failed test")

    monkeypatch.setattr(export, "_require_ffmpeg", lambda: None)
    monkeypatch.setattr(export, "_encode_mp4", fail)
    with pytest.raises(RuntimeError, match="failed test"):
        render_to_file(path, width=64, height=36, duration=0.25, fps=4)
    assert path.read_bytes() == b"existing"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.skipif(not all(map(shutil.which, ("ffmpeg", "ffprobe"))), reason="ffmpeg tools required")
def test_mp4_encoded_dimensions_and_duration(tmp_path):
    path = tmp_path / "sea.mp4"
    report = render_to_file(path, width=97, height=55, duration=0.26, fps=10)
    raw = subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-show_entries",
                                   "stream=width,height,duration,nb_read_frames", "-of", "json", str(path)])
    stream, = json.loads(raw)["streams"]
    assert (stream["width"], stream["height"]) == (98, 56)
    assert int(stream["nb_read_frames"]) == report["frames"] == 3
    assert report["resolution"] == "98x56"
    assert float(stream["duration"]) == report["duration"] == 0.3
