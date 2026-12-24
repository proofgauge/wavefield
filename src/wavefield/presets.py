"""Six curated water presets."""

from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class WaterPreset:
    name: str
    title: str
    description: str
    mode: str = "ocean"  # "ocean" | "topdown"

    # camera (ocean mode)
    camera_height: float = 6.0
    fov_deg: float = 55.0
    horizon: float = 0.40  # fraction from top of frame where the horizon sits
    yaw_deg: float = 0.0

    # waves
    wind_dir_deg: float = 20.0
    wind_speed: float = 9.0
    swell_wavelength: float = 70.0
    swell_amplitude: float = 1.1
    swell_count: int = 4
    swell_spread_deg: float = 28.0
    choppiness: float = 0.8
    detail_amplitude: float = 0.25
    detail_tile: float = 48.0
    detail_choppy: float = 1.1
    micro_amplitude: float = 0.35  # pixel-footprint normal detail strength
    time_scale: float = 1.0

    # light
    sun_azimuth_deg: float = 0.0
    sun_elevation_deg: float = 35.0
    sun_color: tuple[float, float, float] = (1.0, 0.95, 0.85)
    sun_intensity: float = 3.0
    specular_roughness: float = 0.09
    glitter: float = 1.0
    specular_knee: float = 0.0  # >0: soft-clip the GGX highlight so broad lobes break into streaks

    # water body
    deep_color: tuple[float, float, float] = (0.006, 0.035, 0.075)
    scatter_color: tuple[float, float, float] = (0.02, 0.28, 0.30)
    crest_scatter: tuple[float, float, float] = (0.05, 0.55, 0.50)
    reflection_strength: float = 1.0

    # foam
    foam: float = 0.6
    foam_threshold: float = 0.62
    foam_streaks: float = 0.0
    spray: float = 0.0

    # sky
    sky_zenith: tuple[float, float, float] = (0.10, 0.30, 0.70)
    sky_horizon: tuple[float, float, float] = (0.62, 0.76, 0.90)
    sky_glow: tuple[float, float, float] = (1.0, 0.85, 0.6)
    sky_glow_strength: float = 0.25
    sky_glow_width: float = 0.35
    clouds: float = 0.25
    cloud_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    cloud_shadow: tuple[float, float, float] = (0.55, 0.60, 0.68)
    disc_strength: float = 12.0
    disc_radius_deg: float = 0.55
    stars: float = 0.0
    haze: float = 0.7
    haze_distance: float = 900.0

    # top-down modes
    floor_depth: float = 3.0
    sand_color: tuple[float, float, float] = (0.78, 0.72, 0.56)
    caustic_strength: float = 1.0
    caustic_scale: float = 9.0
    rain_rate: float = 0.0
    ripple_speed: float = 0.55

    exposure: float = 1.0
    saturation: float = 1.0
    bloom: float = 0.35
    vignette: float = 0.22
    grain: float = 0.012
    seed: int = 7
    tags: tuple[str, ...] = field(default_factory=tuple)


PRESETS: dict[str, WaterPreset] = {
    "pacific-swell": WaterPreset(
        name="pacific-swell",
        title="Pacific Swell",
        description="Deep indigo open-ocean swell with sunlit turquoise crests and whitecap foam",
        camera_height=7.0,
        fov_deg=52.0,
        horizon=0.38,
        wind_dir_deg=12.0,
        wind_speed=10.0,
        swell_wavelength=95.0,
        swell_amplitude=1.5,
        swell_count=4,
        choppiness=0.85,
        detail_amplitude=0.35,
        detail_tile=55.0,
        sun_azimuth_deg=-28.0,
        sun_elevation_deg=38.0,
        sun_color=(1.0, 0.96, 0.88),
        sun_intensity=3.2,
        specular_roughness=0.075,
        deep_color=(0.004, 0.022, 0.070),
        scatter_color=(0.010, 0.16, 0.24),
        crest_scatter=(0.04, 0.62, 0.56),
        foam=0.75,
        foam_threshold=0.66,
        sky_zenith=(0.07, 0.25, 0.66),
        sky_horizon=(0.66, 0.80, 0.93),
        clouds=0.35,
        disc_strength=10.0,
        haze=0.75,
        tags=("ocean", "daylight", "whitecaps"),
    ),
    "golden-harbor": WaterPreset(
        name="golden-harbor",
        title="Golden Harbor",
        description="Calm sunset harbor with a shimmering amber and gold specular glitter path",
        camera_height=3.2,
        fov_deg=48.0,
        horizon=0.42,
        wind_dir_deg=90.0,
        wind_speed=4.0,
        swell_wavelength=26.0,
        swell_amplitude=0.10,
        swell_count=3,
        swell_spread_deg=70.0,
        choppiness=0.35,
        detail_amplitude=0.6,
        detail_tile=10.0,
        detail_choppy=0.6,
        micro_amplitude=1.0,
        sun_azimuth_deg=0.0,
        sun_elevation_deg=4.5,
        sun_color=(1.0, 0.62, 0.28),
        sun_intensity=4.5,
        specular_roughness=0.06,
        glitter=1.4,
        deep_color=(0.020, 0.022, 0.040),
        scatter_color=(0.10, 0.07, 0.06),
        crest_scatter=(0.35, 0.20, 0.08),
        foam=0.0,
        reflection_strength=1.1,
        sky_zenith=(0.16, 0.18, 0.40),
        sky_horizon=(0.98, 0.55, 0.26),
        sky_glow=(1.0, 0.62, 0.25),
        sky_glow_strength=1.4,
        sky_glow_width=0.55,
        clouds=0.35,
        cloud_color=(1.0, 0.70, 0.48),
        cloud_shadow=(0.36, 0.24, 0.34),
        disc_strength=30.0,
        disc_radius_deg=1.1,
        haze=0.5,
        exposure=1.05,
        bloom=0.55,
        tags=("harbor", "sunset", "glitter"),
    ),
    "moonlit-sea": WaterPreset(
        name="moonlit-sea",
        title="Moonlit Sea",
        description="Midnight silver moonlight path across rolling dark swells",
        camera_height=5.0,
        fov_deg=52.0,
        horizon=0.40,
        wind_dir_deg=8.0,
        wind_speed=6.5,
        swell_wavelength=60.0,
        swell_amplitude=0.9,
        choppiness=0.6,
        detail_amplitude=0.4,
        micro_amplitude=2.6,
        detail_tile=40.0,
        sun_azimuth_deg=0.0,
        sun_elevation_deg=17.0,
        sun_color=(0.72, 0.82, 1.0),
        sun_intensity=2.6,
        specular_roughness=0.055,
        glitter=1.3,
        specular_knee=2.0,
        deep_color=(0.002, 0.006, 0.016),
        scatter_color=(0.006, 0.020, 0.045),
        crest_scatter=(0.02, 0.06, 0.11),
        foam=0.25,
        foam_threshold=0.8,
        sky_zenith=(0.004, 0.008, 0.025),
        sky_horizon=(0.035, 0.055, 0.11),
        sky_glow=(0.35, 0.45, 0.70),
        sky_glow_strength=0.35,
        sky_glow_width=0.35,
        clouds=0.18,
        cloud_color=(0.12, 0.14, 0.20),
        cloud_shadow=(0.03, 0.04, 0.07),
        disc_strength=22.0,
        disc_radius_deg=0.9,
        stars=0.9,
        haze=0.6,
        exposure=1.15,
        bloom=0.6,
        grain=0.018,
        tags=("night", "moonlight"),
    ),
    "emerald-caustics": WaterPreset(
        name="emerald-caustics",
        title="Emerald Caustics",
        description="Top-down crystal-clear shallow lagoon with refracted light caustics on the sandy floor",
        mode="topdown",
        wind_speed=3.0,
        sun_elevation_deg=62.0,
        sun_azimuth_deg=30.0,
        floor_depth=2.6,
        sand_color=(0.86, 0.80, 0.63),
        caustic_strength=1.3,
        caustic_scale=7.5,
        exposure=0.8,
        bloom=0.2,
        saturation=1.5,
        grain=0.006,
        tags=("lagoon", "top-down", "caustics"),
    ),
    "rain-pond": WaterPreset(
        name="rain-pond",
        title="Rain Pond",
        description="Tranquil dark pond with expanding concentric raindrop ripples and soft reflections",
        mode="topdown",
        wind_speed=1.5,
        rain_rate=1.0,
        ripple_speed=0.5,
        deep_color=(0.010, 0.020, 0.022),
        exposure=1.0,
        bloom=0.2,
        vignette=0.35,
        tags=("pond", "rain", "ripples"),
    ),
    "storm-gale": WaterPreset(
        name="storm-gale",
        title="Storm Gale",
        description="Steep choppy North Atlantic storm waves with heavy spray and foam streaks",
        camera_height=9.0,
        fov_deg=58.0,
        horizon=0.36,
        wind_dir_deg=25.0,
        wind_speed=20.0,
        swell_wavelength=80.0,
        swell_amplitude=2.6,
        swell_count=5,
        swell_spread_deg=35.0,
        choppiness=1.0,
        detail_amplitude=0.9,
        detail_tile=60.0,
        detail_choppy=1.4,
        micro_amplitude=0.45,
        sun_azimuth_deg=-40.0,
        sun_elevation_deg=25.0,
        sun_color=(0.75, 0.78, 0.82),
        sun_intensity=1.2,
        specular_roughness=0.16,
        deep_color=(0.006, 0.018, 0.024),
        scatter_color=(0.025, 0.075, 0.085),
        crest_scatter=(0.08, 0.20, 0.20),
        foam=0.55,
        foam_threshold=0.42,
        foam_streaks=0.6,
        spray=0.8,
        sky_zenith=(0.16, 0.19, 0.23),
        sky_horizon=(0.46, 0.49, 0.52),
        sky_glow_strength=0.1,
        clouds=0.9,
        cloud_color=(0.55, 0.57, 0.60),
        cloud_shadow=(0.20, 0.22, 0.25),
        disc_strength=0.0,
        haze=0.85,
        haze_distance=600.0,
        exposure=1.0,
        bloom=0.2,
        grain=0.02,
        tags=("storm", "foam", "spray"),
    ),
}

PRESET_NAMES = tuple(PRESETS)


def get_preset(name: str) -> WaterPreset:
    try:
        return PRESETS[name]
    except KeyError as exc:
        raise ValueError(f"unknown preset {name!r}; choose from {', '.join(PRESET_NAMES)}") from exc


def with_overrides(preset: WaterPreset, **kwargs) -> WaterPreset:
    clean = {k: v for k, v in kwargs.items() if v is not None}
    return replace(preset, **clean) if clean else preset
