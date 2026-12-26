import numpy as np
import pytest

from wavefield import WaterScene
from wavefield.waves import SpectralField


@pytest.mark.parametrize(("name", "used"), [
    ("pacific-swell", {"detail", "micro"}),
    ("rain-pond", {"micro"}),
    ("emerald-caustics", {"lagoon_field"}),
])
def test_only_active_fields_are_constructed(name, used):
    scene = WaterScene(name)
    fields = {"sparkle_field", "micro", "lagoon_field", "detail"}
    assert not fields.intersection(vars(scene))
    first = scene.render(0.4, 96, 54)
    assert fields.intersection(vars(scene)) == used
    assert np.array_equal(first, scene.render(0.4, 96, 54))


@pytest.mark.parametrize("size", [31, 32, 64])
def test_profile_matches_full_geometry_before_and_after_cache_upgrade(size):
    field = SpectralField(size=size, seed=8)
    x = np.linspace(-40, 40, 17)
    z = x / -2
    profile = field.sample_profile(x, z, 0.5)
    assert set(field._cache) == {"height", "dhdx", "dhdz"}
    full = field.sample(x, z, 0.5)
    assert "dxx" in field._cache
    for name in ("height", "dhdx", "dhdz"):
        assert np.array_equal(getattr(profile, name), getattr(full, name))
    assert np.array_equal(field.sample_height(x, z, 0.5), full.height)
    assert np.array_equal(field.sample_profile(x, z, 0.5).dhdx, full.dhdx)


def test_height_and_normals_need_only_three_inverse_transforms(monkeypatch):
    field = SpectralField(size=32)
    old = np.fft.ifft2
    calls = []

    def counted(*args, **kwargs):
        calls.append(True)
        return old(*args, **kwargs)

    monkeypatch.setattr(np.fft, "ifft2", counted)
    x = np.arange(20)
    field.sample_height(x, x, 0.1)
    field.sample_profile(x, x, 0.1)
    assert len(calls) == 3


@pytest.mark.parametrize("overrides", [dict(detail_tile=0), dict(wind_speed=-1), dict(seed=0.1)])
def test_deferred_spectra_still_validate_inputs(overrides):
    with pytest.raises(ValueError):
        WaterScene(**overrides)
