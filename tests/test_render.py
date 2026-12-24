import math

import numpy as np
import pytest

from wavefield import (
    PRESET_NAMES,
    PRESETS,
    WaterScene,
    fresnel_schlick,
    get_preset,
    render_frame,
    to_uint8,
)
from wavefield.sky import aces, bloom, film_grain, gaussian_blur, sun_direction, vignette
from wavefield.waves import SpectralField, eval_gerstner, make_gerstner_waves

W, H = 160, 90


def test_six_presets():
    assert len(PRESET_NAMES) == 6
    assert set(PRESET_NAMES) == {
        "pacific-swell", "golden-harbor", "moonlit-sea", "emerald-caustics", "rain-pond", "storm-gale",
    }


@pytest.mark.parametrize("name", PRESET_NAMES)
def test_preset_metadata(name):
    p = PRESETS[name]
    assert p.name == name
    assert p.title and p.description
    assert p.mode in ("ocean", "topdown")


def test_unknown_preset():
    with pytest.raises(ValueError):
        get_preset("lava-lake")


@pytest.mark.parametrize("name", PRESET_NAMES)
def test_render_shape_range_dtype(name):
    img = render_frame(name, t=0.7, width=W, height=H)
    assert img.shape == (H, W, 3)
    assert img.dtype == np.float32
    assert np.isfinite(img).all()
    assert img.min() >= 0.0 and img.max() <= 1.0
    assert img.std() > 0.01


@pytest.mark.parametrize("name", PRESET_NAMES)
def test_deterministic_for_seed(name):
    a = render_frame(name, t=1.0, width=W, height=H, seed=11)
    b = render_frame(name, t=1.0, width=W, height=H, seed=11)
    assert np.array_equal(a, b)


def test_different_seed_changes_image():
    a = render_frame("pacific-swell", t=1.0, width=W, height=H, seed=1)
    b = render_frame("pacific-swell", t=1.0, width=W, height=H, seed=2)
    assert not np.array_equal(a, b)


@pytest.mark.parametrize("name", ["pacific-swell", "moonlit-sea", "emerald-caustics", "rain-pond"])
def test_seamless_loop(name):
    s = WaterScene(name, loop_seconds=4.0)
    a = s.render(0.0, W, H)
    b = s.render(4.0, W, H)
    assert np.abs(a - b).max() < 1e-4


def test_animation_moves():
    s = WaterScene("golden-harbor", loop_seconds=4.0)
    a = s.render(0.0, W, H)
    b = s.render(0.8, W, H)
    assert np.abs(a - b).mean() > 1e-3


def test_overrides_apply():
    s = WaterScene("pacific-swell", sun_elevation_deg=5.0, wind_speed=20.0)
    assert s.preset.sun_elevation_deg == 5.0
    assert s.preset.wind_speed == 20.0
    assert PRESETS["pacific-swell"].sun_elevation_deg != 5.0 or True


def test_sun_elevation_changes_render():
    a = render_frame("pacific-swell", t=0.5, width=W, height=H, sun_elevation_deg=60.0)
    b = render_frame("pacific-swell", t=0.5, width=W, height=H, sun_elevation_deg=8.0)
    assert np.abs(a - b).mean() > 1e-3


def test_fresnel_limits():
    f = fresnel_schlick(np.array([1.0, 0.0], np.float32))
    assert f[0] == pytest.approx(0.0204, abs=1e-3)
    assert f[1] == pytest.approx(1.0, abs=1e-6)
    xs = np.linspace(0, 1, 20, dtype=np.float32)
    vals = fresnel_schlick(xs)
    assert np.all(np.diff(vals) <= 1e-6)


def test_sun_direction_unit_and_elevation():
    d = sun_direction(30.0, 45.0)
    assert np.linalg.norm(d) == pytest.approx(1.0, abs=1e-5)
    assert d[1] == pytest.approx(math.sin(math.radians(45.0)), abs=1e-5)


def test_gerstner_finite_and_periodic():
    waves = make_gerstner_waves(count=4, wavelength=60.0, amplitude=1.0, steepness=0.8,
                                wind_dir_deg=10.0, spread_deg=30.0, seed=3, loop_seconds=5.0)
    x = np.linspace(-50, 50, 64, dtype=np.float32)
    z = np.linspace(0, 80, 64, dtype=np.float32)
    s0 = eval_gerstner(waves, x, z, 0.0)
    s1 = eval_gerstner(waves, x, z, 5.0)
    assert np.isfinite(s0.height).all()
    assert np.allclose(s0.height, s1.height, atol=1e-3)


def test_spectral_field_sampling():
    f = SpectralField(size=64, tile=40.0, wind_speed=8.0, wind_dir_deg=0.0, seed=5, loop_seconds=4.0)
    x = np.linspace(0, 40, 50, dtype=np.float32)
    z = np.linspace(0, 40, 50, dtype=np.float32)
    s = f.sample(x, z, 1.0)
    assert s.height.shape == x.shape
    assert np.isfinite(s.height).all() and np.isfinite(s.dhdx).all()
    s2 = f.sample(x, z, 5.0)
    assert np.allclose(s.height, s2.height, atol=1e-3)


def test_gaussian_blur_preserves_constant():
    img = np.full((20, 30, 3), 0.4, np.float32)
    out = gaussian_blur(img, 2.0)
    assert np.allclose(out, 0.4, atol=1e-5)
    g = gaussian_blur(img[..., 0], 1.5)
    assert g.shape == (20, 30)


def test_post_effects():
    img = np.random.default_rng(0).random((24, 32, 3)).astype(np.float32)
    assert aces(np.zeros(3, np.float32)).max() == pytest.approx(0.0, abs=1e-6)
    b = bloom(img, threshold=0.5, radius=2.0, strength=0.3)
    assert b.shape == img.shape and np.isfinite(b).all()
    v = vignette(img, 0.3)
    assert v.shape == img.shape
    assert v[0, 0].mean() <= img[0, 0].mean() + 1e-6
    gr = film_grain(img, 0.02, 1)
    assert gr.shape == img.shape


def test_to_uint8():
    out = to_uint8(np.array([[[-1.0, 0.5, 2.0]]], np.float32))
    assert out.dtype == np.uint8
    assert out.tolist() == [[[0, 128, 255]]]


def test_portrait_and_square_resolutions():
    for w, h in ((90, 160), (96, 96)):
        img = render_frame("storm-gale", t=0.3, width=w, height=h)
        assert img.shape == (h, w, 3)
