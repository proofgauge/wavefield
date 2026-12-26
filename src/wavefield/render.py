"""Water surface rendering: perspective ocean shading and top-down lagoon / pond views."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from wavefield.noise import TileableFBM
from wavefield.presets import WaterPreset, get_preset, with_overrides
from wavefield.sky import (
    Sky,
    bloom,
    film_grain,
    gaussian_blur,
    normalize,
    smoothstep,
    sun_direction,
    tonemap,
    vignette,
)
from wavefield.waves import SpectralField, eval_gerstner, make_gerstner_waves

WATER_IOR = 1.333
F0_WATER = ((WATER_IOR - 1.0) / (WATER_IOR + 1.0)) ** 2


@dataclass
class RenderOptions:
    width: int = 1280
    height: int = 720
    duration: float = 6.0
    fps: float = 24.0
    seed: int | None = None
    time: float | None = None


def fresnel_schlick(cos_theta: np.ndarray, f0: float = F0_WATER) -> np.ndarray:
    c = np.clip(1.0 - cos_theta, 0.0, 1.0)
    return f0 + (1.0 - f0) * c**5


class WaterScene:
    """Pre-built wave fields and sky for one preset/seed/loop, rendered frame by frame."""

    def __init__(self, preset: WaterPreset | str = "pacific-swell", *, seed: int | None = None,
                 loop_seconds: float = 6.0, **overrides):
        if isinstance(preset, str):
            preset = get_preset(preset)
        self.preset = with_overrides(preset, **overrides)
        seed = self.preset.seed if seed is None else seed
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValueError("seed must be a non-negative integer")
        self.seed = int(seed)
        self.loop_seconds = float(loop_seconds)
        p = self.preset
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if not all(math.isfinite(value) for value in (p.wind_dir_deg, p.sun_elevation_deg, p.sun_azimuth_deg,
                                                       p.foam, p.time_scale)):
            raise ValueError("scene settings must be finite")
        # Validate the deferred fields before starting an export.
        if not math.isfinite(p.wind_speed) or p.wind_speed < 0:
            raise ValueError("wind speed must be finite and non-negative")
        if not math.isfinite(p.detail_tile) or p.detail_tile <= 0 or not math.isfinite(p.detail_choppy):
            raise ValueError("detail tile must be finite and positive and choppiness finite")
        self.sun = sun_direction(p.sun_azimuth_deg, p.sun_elevation_deg)
        self.swells = make_gerstner_waves(
            count=p.swell_count,
            wavelength=p.swell_wavelength,
            amplitude=p.swell_amplitude,
            steepness=p.choppiness,
            wind_dir_deg=p.wind_dir_deg,
            spread_deg=p.swell_spread_deg,
            loop_seconds=loop_seconds,
            seed=self.seed + 1,
        )
        # wind_dir_deg is the azimuth the waves travel toward; preset directions are in world xz
        self.sky = Sky(
            zenith=p.sky_zenith,
            horizon=p.sky_horizon,
            glow_color=p.sky_glow,
            glow_strength=p.sky_glow_strength,
            glow_width=p.sky_glow_width,
            sun_dir=self.sun,
            disc_color=p.sun_color,
            disc_radius_deg=p.disc_radius_deg,
            disc_strength=p.disc_strength,
            clouds=p.clouds,
            cloud_color=p.cloud_color,
            cloud_shadow=p.cloud_shadow,
            stars=p.stars,
            seed=self.seed,
        )
        self.sparkle_noise = TileableFBM(self.seed + 47, octaves=3, base_period=16, gain=0.6)
        self.foam_noise = TileableFBM(self.seed + 41, octaves=5, base_period=4, gain=0.55)
        self.foam_fine = TileableFBM(self.seed + 43, octaves=4, base_period=8, gain=0.5)
        self.max_height = p.swell_amplitude * 1.9 + p.detail_amplitude * 3.0 + 0.2

    @cached_property
    def detail(self) -> SpectralField:
        p = self.preset
        return SpectralField(
            size=256,
            tile=p.detail_tile,
            wind_speed=p.wind_speed,
            wind_dir_deg=p.wind_dir_deg,
            choppiness=p.detail_choppy,
            loop_seconds=self.loop_seconds,
            seed=self.seed + 2,
        )

    @cached_property
    def micro(self) -> SpectralField:
        p = self.preset
        return SpectralField(
            size=256,
            tile=p.detail_tile * 0.21,
            wind_speed=max(p.wind_speed * 0.6, 2.0),
            wind_dir_deg=p.wind_dir_deg + 15.0,
            choppiness=0.5,
            loop_seconds=self.loop_seconds,
            seed=self.seed + 3,
            small_wave_cutoff=0.02,
        )

    @cached_property
    def lagoon_field(self) -> SpectralField:
        return SpectralField(
            size=512,
            tile=30.0,
            wind_speed=8.0,
            wind_dir_deg=20.0,
            choppiness=0.0,
            loop_seconds=self.loop_seconds,
            seed=self.seed + 3,
            small_wave_cutoff=0.35,
        )

    @cached_property
    def sparkle_field(self) -> SpectralField:
        p = self.preset
        return SpectralField(
            size=256,
            tile=p.detail_tile * 0.21 / 7.0 * 3.0,
            wind_speed=max(p.wind_speed * 0.6, 2.0),
            wind_dir_deg=p.wind_dir_deg + 40.0,
            choppiness=0.5,
            loop_seconds=self.loop_seconds,
            seed=self.seed + 5,
            small_wave_cutoff=0.005,
        )

    # ------------------------------------------------------------------ waves
    def surface(self, x: np.ndarray, z: np.ndarray, t: float, detail: float = 1.0):
        p = self.preset
        g = eval_gerstner(self.swells, x, z, t)
        d = self.detail.sample_profile(x, z, t)
        ds = p.detail_amplitude / max(self.detail.slope_rms, 1e-6)
        h = g.height + d.height * ds
        sx = g.dhdx + d.dhdx * ds * detail
        sz = g.dhdz + d.dhdz * ds * detail
        jac = g.jacobian
        return h, sx, sz, jac, g.height

    def surface_xz(self, x: np.ndarray, z: np.ndarray, t: float):
        """Sample with one inverse-displacement step so Gerstner crests pinch correctly."""
        g = eval_gerstner(self.swells, x, z, t)
        return self.surface(x - g.dx, z - g.dz, t)

    def _height_xz(self, x: np.ndarray, z: np.ndarray, t: float) -> np.ndarray:
        # The bisection needs just one Fourier channel. Interpolate the
        # displacement derivatives only once at the final intersection.
        g = eval_gerstner(self.swells, x, z, t)
        x, z = x - g.dx, z - g.dz
        height = eval_gerstner(self.swells, x, z, t).height
        scale = self.preset.detail_amplitude / max(self.detail.slope_rms, 1e-6)
        return height + self.detail.sample_height(x, z, t) * scale

    # ----------------------------------------------------------------- public
    def render(self, t: float, width: int, height: int) -> np.ndarray:
        if type(width) is not int or type(height) is not int or min(width, height) < 2:
            raise ValueError("width and height must be at least two whole pixels")
        if not math.isfinite(t):
            raise ValueError("time must be finite")
        t = (t * self.preset.time_scale) % self.loop_seconds
        if self.preset.mode == "topdown":
            if self.preset.name == "rain-pond":
                hdr = self._render_pond(t, width, height)
            else:
                hdr = self._render_lagoon(t, width, height)
        else:
            hdr = self._render_ocean(t, width, height)
        p = self.preset
        hdr = bloom(hdr, threshold=0.9, radius=max(width / 220.0, 2.0), strength=p.bloom)
        img = tonemap(hdr, exposure=p.exposure)
        img = vignette(img, p.vignette)
        if p.saturation != 1.0:
            lum = (img * np.array([0.2126, 0.7152, 0.0722], np.float32)).sum(axis=-1, keepdims=True)
            img = np.clip(lum + (img - lum) * p.saturation, 0.0, 1.0)
        grain_steps = max(1, round(self.loop_seconds * 24))
        grain_index = round(t / self.loop_seconds * grain_steps) % grain_steps
        img = film_grain(img, p.grain, self.seed + grain_index)
        return img

    # ------------------------------------------------------------------ ocean
    def _camera_rays(self, width: int, height: int):
        p = self.preset
        fov = math.radians(p.fov_deg)
        aspect = width / height
        th = math.tan(fov / 2)
        tw = th * aspect
        px = (np.arange(width, dtype=np.float32) + 0.5) / width * 2 - 1
        py = 1 - (np.arange(height, dtype=np.float32) + 0.5) / height * 2
        gx, gy = np.meshgrid(px * tw, py * th)
        # tilt so that the horizon sits at the requested fraction of the frame
        horizon_ndc = 1 - 2 * p.horizon
        pitch = math.atan(horizon_ndc * th)
        cp, sp = math.cos(pitch), math.sin(pitch)
        dy = gy * cp - sp
        dz = gy * sp + cp
        dx = gx
        yaw = math.radians(p.yaw_deg)
        cy, sy = math.cos(yaw), math.sin(yaw)
        rx = dx * cy + dz * sy
        rz = -dx * sy + dz * cy
        dirs = np.stack([rx, dy, rz], axis=-1).astype(np.float32)
        return normalize(dirs)

    def _render_ocean(self, t: float, width: int, height: int) -> np.ndarray:
        p = self.preset
        dirs = self._camera_rays(width, height)
        cam = np.array([0.0, p.camera_height, 0.0], np.float32)
        out = self.sky.radiance(dirs)

        dy = dirs[..., 1]
        water = dy < -1e-4
        if not water.any():
            return out
        d = dirs[water]
        ox, oy, oz = cam
        ddx, ddy, ddz = d[:, 0], d[:, 1], d[:, 2]

        # ray/heightfield intersection by bisection between the y=+hmax and y=-hmax planes
        hm = self.max_height
        t_top = np.where(ddy < 0, (hm - oy) / np.minimum(ddy, -1e-6), 0.0)
        t_bot = (-hm - oy) / np.minimum(ddy, -1e-6)
        t0 = np.maximum(t_top, 0.0).astype(np.float32)
        t1 = np.maximum(t_bot, t0).astype(np.float32)
        for _ in range(18):
            tm = 0.5 * (t0 + t1)
            x = ox + tm * ddx
            z = oz + tm * ddz
            y = oy + tm * ddy
            h = self._height_xz(x, z, t)
            above = y > h
            t0 = np.where(above, tm, t0)
            t1 = np.where(above, t1, tm)
        th_ = 0.5 * (t0 + t1)
        x = (ox + th_ * ddx).astype(np.float32)
        z = (oz + th_ * ddz).astype(np.float32)
        y = (oy + th_ * ddy).astype(np.float32)
        dist = th_

        # footprint-aware detail: fade small waves with distance to avoid shimmer/aliasing
        foot = dist * (2.0 * math.tan(math.radians(p.fov_deg) / 2) / height)
        h, sx, sz, jac, gh = self.surface_xz(x, z, t)
        micro_fade = np.clip(1.0 - foot / 0.35, 0.0, 1.0)
        detail_fade = np.clip(1.0 - foot / 2.5, 0.15, 1.0)
        m = self.micro.sample_profile(x, z, t)
        ms = p.micro_amplitude / max(self.micro.slope_rms, 1e-6) * 0.12
        sx = sx + m.dhdx * ms * micro_fade * micro_fade
        sz = sz + m.dhdz * ms * micro_fade * micro_fade
        # reduce macro detail slope far away as well (keeps horizon calm and clean)
        sx = sx * (0.55 + 0.45 * detail_fade)
        sz = sz * (0.55 + 0.45 * detail_fade)

        n = normalize(np.stack([-sx, np.ones_like(sx), -sz], axis=-1))
        v = -d  # toward camera
        ndotv = np.clip(np.sum(n * v, axis=-1), 1e-3, 1.0)
        # flip normals facing away (rare at grazing angles)
        fres = fresnel_schlick(ndotv) * p.reflection_strength
        fres = np.clip(fres, 0.0, 1.0)

        # reflection
        rdn = np.sum(d * n, axis=-1, keepdims=True)
        refl = d - 2.0 * rdn * n
        refl[..., 1] = np.abs(refl[..., 1]) * 0.98 + 0.004
        refl = normalize(refl)
        sky_refl = self.sky.radiance(refl, include_disc=False)

        L = self.sun
        sun_col = np.array(p.sun_color, np.float32) * p.sun_intensity

        # body colour: deep water + subsurface scattering through crests toward the sun
        hmax = max(p.swell_amplitude * 1.2, 1e-3)
        hn = np.clip(h / hmax * 0.5 + 0.5, 0.0, 1.0)
        deep = np.array(p.deep_color, np.float32)
        scat = np.array(p.scatter_color, np.float32)
        crest = np.array(p.crest_scatter, np.float32)
        lh = np.array([L[0], 0.0, L[2]], np.float32)
        lh = lh / max(np.linalg.norm(lh), 1e-6)
        back = np.clip(np.sum(d * lh, axis=-1), 0.0, 1.0)  # looking toward the light
        sun_up = np.clip(L[1], 0.0, 1.0)
        sss = (hn**2.2) * (0.25 + 0.75 * back**2) * (0.35 + 0.65 * sun_up)
        # light travelling through the wave: slope facing away from the light
        facing = np.clip(-(n[:, 0] * L[0] + n[:, 2] * L[2]) / np.maximum(np.hypot(L[0], L[2]), 1e-3), 0, 1)
        sss = sss * (0.6 + 0.6 * facing)
        body = deep + (scat - deep) * (0.35 + 0.4 * ndotv)[..., None] + crest * sss[..., None] * 1.2
        body = body * (0.35 + 0.65 * max(float(L[1]), 0.15) + 0.25)
        sky_amb = self.sky.radiance(np.array([[0.0, 1.0, 0.0]], np.float32), include_disc=False)[0]
        body = body + sky_amb * 0.04

        col = body * (1.0 - fres[..., None]) + sky_refl * fres[..., None]

        # specular sun glitter (GGX) with distance-dependent roughness for the glitter path
        hv = normalize(v + L)
        ndoth = np.clip(np.sum(n * hv, axis=-1), 0.0, 1.0)
        rough = p.specular_roughness + 0.10 * (1.0 - micro_fade) + 0.05 * (1.0 - detail_fade)
        a2 = rough**4
        denom = ndoth * ndoth * (a2 - 1.0) + 1.0
        ggx = a2 / (math.pi * denom * denom + 1e-9)
        ndotl = np.clip(np.sum(n * L, axis=-1), 0.0, 1.0)
        spec_f = fresnel_schlick(np.clip(np.sum(hv * v, axis=-1), 0, 1))
        spec = ggx * spec_f * ndotl / np.maximum(4.0 * ndotv * np.maximum(ndotl, 1e-3), 1e-3)
        # sparkle: microfacet glitter resolved as bright pinpoints
        # irregular capillary glitter: two rotated fbm layers, sparse bright pinpoints
        drift = t / self.loop_seconds
        g1 = self.sparkle_noise((x / 0.55 + drift).astype(np.float32), (z / 0.55).astype(np.float32))
        ca_, sa_ = math.cos(0.7), math.sin(0.7)
        xr = (x * ca_ - z * sa_) / 0.37 - drift
        zr = (x * sa_ + z * ca_) / 0.37
        g2 = self.sparkle_noise(xr.astype(np.float32) + 0.31, zr.astype(np.float32) - 0.17)
        sh_ = g1 * 0.55 + g2 * 0.45
        sp = smoothstep(0.60, 0.70, sh_)
        sparkle = sp**2 * micro_fade
        align = np.clip(np.sum(refl * L, axis=-1), 0, 1) ** (60.0 / max(p.sun_elevation_deg, 3.0) * 4.0 + 20)
        spec = spec * (1.0 + p.glitter * 2.5 * sparkle) + align * sparkle * p.glitter * 3.0
        if p.specular_knee > 0:
            spec = p.specular_knee * (1.0 - np.exp(-spec / p.specular_knee))
        visible = L[1] > -0.02
        if visible:
            col = col + sun_col * (spec * 0.25)[..., None]
            # sun disc reflection: mirror direction close to sun
            ang = np.arccos(np.clip(np.sum(refl * L, axis=-1), -1, 1))
            disc = (1.0 - smoothstep(math.radians(p.disc_radius_deg) * 0.8,
                                     math.radians(p.disc_radius_deg) * 3.0, ang))
            col = col + np.array(p.sun_color, np.float32) * (disc * p.disc_strength * 0.6 * fres)[..., None]

        # foam
        if p.foam > 0:
            foam = self._foam(x, z, t, h, hn, jac, sx, sz, foot, gh)
            foam_col = self._foam_color(n, L, sky_amb, sun_col)
            col = col * (1 - foam[..., None]) + foam_col * foam[..., None]

        # atmospheric haze
        fog = 1.0 - np.exp(-((dist / p.haze_distance) ** 1.3) * p.haze * 2.0)
        horizon_dir = d.copy()
        horizon_dir[:, 1] = 0.012
        haze_col = self.sky.radiance(horizon_dir, include_disc=False)
        col = col * (1 - fog[..., None]) + haze_col * fog[..., None]

        if p.spray > 0:
            col = self._spray(col, x, z, t, h, hn, dist, d, width)

        out[water] = col
        # soften the horizon line: blend a 1px transition
        return out

    def _foam(self, x, z, t, h, hn, jac, sx, sz, foot, gh):
        p = self.preset
        wd = math.radians(p.wind_dir_deg)
        wx, wz = math.cos(wd), math.sin(wd)
        # wind-aligned coordinates; streaks stretch along the wind direction
        u = (x * wx + z * wz)
        v = (-x * wz + z * wx)
        drift = t / self.loop_seconds
        stretch = 1.0 + 5.0 * p.foam_streaks

        def tex_at(scale, st, off, seed_shift):
            uu = (u / scale / st - drift + off).astype(np.float32)
            vv = (v / scale + off * 0.7).astype(np.float32)
            return uu, vv

        uu, vv = tex_at(14.0, stretch, 0.0, 0)
        n1 = self.foam_noise(uu, vv, 1.0)
        uu, vv = tex_at(5.0, 1.0 + 2.0 * p.foam_streaks, 0.37, 1)
        n2 = self.foam_fine(uu, vv, 1.0)
        uu, vv = tex_at(1.8, 1.0, 0.71, 2)
        n3 = self.foam_fine(uu, vv, 1.0)
        tex = n1 * 0.5 + n2 * 0.32 + n3 * 0.18

        # breaking potential: tall swell crests that are steep / folding
        ghn = np.clip(gh / max(p.swell_amplitude * 1.25, 1e-3) * 0.5 + 0.5, 0.0, 1.0)
        crest = smoothstep(0.62, 0.97, ghn)
        fold = smoothstep(0.95, 0.55, jac)
        steep = smoothstep(0.25, 0.75, np.hypot(sx, sz))
        drive = np.clip(crest * (0.45 + 0.55 * steep) + fold * crest * 0.8, 0.0, 1.3)
        drive = drive * p.foam
        # threshold against turbulent texture -> lacy, broken whitecap edges
        level = 0.92 - 0.75 * drive
        foam = smoothstep(level, level + 0.16, tex)
        # dense core where breaking is strongest
        core = smoothstep(level - 0.22, level - 0.02, tex) * smoothstep(0.55, 1.0, drive)
        foam = np.clip(foam * 0.8 + core * 0.35, 0.0, 1.0)
        # bubble texture inside foam
        bubbles = 0.82 + 0.18 * n3
        foam = foam * bubbles

        if p.foam_streaks > 0:
            su = (u / 60.0 - drift).astype(np.float32)
            sv = (v / 5.0).astype(np.float32)
            sn = self.foam_noise(su, sv, 1.0)
            sn2 = self.foam_fine((u / 22.0 - drift).astype(np.float32), (v / 2.2).astype(np.float32), 1.0)
            streak_tex = sn * 0.6 + sn2 * 0.4
            trail = smoothstep(0.52, 0.74, streak_tex) * smoothstep(0.25, 0.75, ghn * 0.7 + crest * 0.5)
            foam = np.maximum(foam, trail * p.foam_streaks * 0.8)
            # spindrift patches
            foam = np.clip(foam + smoothstep(0.7, 0.9, streak_tex) * p.foam_streaks * 0.25, 0, 1)
        fade = np.clip(1.0 - foot / 4.0, 0.45, 1.0)
        return np.clip(foam * fade, 0, 1) * 0.92

    def _foam_color(self, n, L, sky_amb, sun_col):
        ndotl = np.clip(n @ L, 0, 1)
        base = np.array([0.86, 0.90, 0.92], np.float32)
        lit = sky_amb * 0.9 + sun_col * (0.12 + 0.22 * ndotl)[..., None]
        return base * lit

    def _spray(self, col, x, z, t, h, hn, dist, d, width):
        p = self.preset
        # A periodic texture must traverse whole tiles during each loop.
        phase = t / self.loop_seconds
        fine_drift = phase * max(1, round(self.loop_seconds * 0.8))
        broad_drift = phase * max(1, round(self.loop_seconds * 0.3))
        rng_phase = phase * 2 * math.pi
        n = self.foam_fine(((x / 9.0) + np.sin(rng_phase) * 0.3).astype(np.float32),
                           ((z / 9.0) - fine_drift).astype(np.float32), 1.0)
        n2 = self.foam_noise((x / 23.0).astype(np.float32), ((z / 23.0) - broad_drift).astype(np.float32), 1.0)
        crest = smoothstep(0.7, 1.0, hn)
        mist = smoothstep(0.55, 0.85, n * 0.6 + n2 * 0.4) * (0.25 + 0.75 * crest)
        mist *= np.exp(-dist / 260.0)
        # airborne haze band near the horizon
        band = np.exp(-np.clip(-d[:, 1], 0, None) * 9.0) * 0.35
        haze_amt = np.clip(mist * 0.55 * p.spray + band * p.spray, 0, 0.8)
        spray_col = np.array([0.72, 0.75, 0.77], np.float32)
        return col * (1 - haze_amt[..., None]) + spray_col * haze_amt[..., None]

    # ---------------------------------------------------------------- topdown
    def _topdown_grid(self, width, height, extent):
        aspect = width / height
        xs = (np.arange(width, dtype=np.float32) + 0.5) / width - 0.5
        ys = (np.arange(height, dtype=np.float32) + 0.5) / height - 0.5
        gx, gy = np.meshgrid(xs * extent * aspect, ys * extent)
        return gx, gy

    def _lagoon_height(self, x, z, t):
        p = self.preset
        f = p.caustic_scale / 7.5
        a = self.lagoon_field.sample_profile(x / f, z / f, t)
        slope = 0.42
        return a.height * slope * f, a.dhdx * slope, a.dhdz * slope

    def _render_lagoon(self, t: float, width: int, height: int) -> np.ndarray:
        p = self.preset
        extent = 14.0
        gx, gy = self._topdown_grid(width, height, extent)
        x = gx.ravel()
        z = gy.ravel()
        h, hx, hz = self._lagoon_height(x, z, t)
        n = normalize(np.stack([-hx, np.ones_like(hx), -hz], axis=-1))

        # refract sunlight through the surface onto the sandy floor
        L = self.sun  # toward the sun
        ray = -L  # direction light travels
        eta = 1.0 / WATER_IOR
        cosi = np.clip(-(n @ ray), 0, 1)
        k = 1 - eta * eta * (1 - cosi * cosi)
        T = eta * ray + (eta * cosi - np.sqrt(np.clip(k, 0, None)))[:, None] * n
        T = normalize(T)
        depth = p.floor_depth - h
        tt = depth / np.maximum(-T[:, 1], 0.1)
        fx = x + T[:, 0] * tt
        fz = z + T[:, 2] * tt

        # accumulate light density on the floor (photon splat) -> focusing = caustics
        res = max(width, 640)
        gw = res
        gh = int(round(res * height / width))
        aspect = width / height
        margin = 4.0
        ex = extent * aspect + margin * 2
        ez = extent + margin * 2
        # dense sample grid
        ss = 2
        sw, sh = gw * ss, gh * ss
        sxs = (np.arange(sw, dtype=np.float32) + 0.5) / sw * ex - ex / 2
        szs = (np.arange(sh, dtype=np.float32) + 0.5) / sh * ez - ez / 2
        sxg, szg = np.meshgrid(sxs, szs)
        sxf, szf = sxg.ravel(), szg.ravel()
        sh_, shx, shz = self._lagoon_height(sxf, szf, t)
        sn = normalize(np.stack([-shx, np.ones_like(shx), -shz], axis=-1))
        cosi2 = np.clip(-(sn @ ray), 0, 1)
        k2 = 1 - eta * eta * (1 - cosi2 * cosi2)
        T2 = eta * ray + (eta * cosi2 - np.sqrt(np.clip(k2, 0, None)))[:, None] * sn
        T2 = normalize(T2)
        tt2 = (p.floor_depth - sh_) / np.maximum(-T2[:, 1], 0.1)
        px = sxf + T2[:, 0] * tt2
        pz = szf + T2[:, 2] * tt2
        ix = (px + ex / 2) / ex * gw - 0.5
        iy = (pz + ez / 2) / ez * gh - 0.5
        x0 = np.floor(ix)
        y0 = np.floor(iy)
        wx1 = ix - x0
        wy1 = iy - y0
        acc = np.zeros(gw * gh, np.float32)
        for ox_, wxx in ((0, 1 - wx1), (1, wx1)):
            for oy_, wy in ((0, 1 - wy1), (1, wy1)):
                xi = (x0 + ox_).astype(np.int64)
                yi = (y0 + oy_).astype(np.int64)
                ok = (xi >= 0) & (xi < gw) & (yi >= 0) & (yi < gh)
                np.add.at(acc, (yi[ok] * gw + xi[ok]), (wy * wxx)[ok])
        dens = acc.reshape(gh, gw) / (ss * ss)
        dens = gaussian_blur(dens[..., None], 0.9)[..., 0]
        caustic = np.clip(dens, 0, None) ** 1.6

        # sample caustic map at the refracted floor positions (view from above, slight refraction)
        view_shift_x = hx * 0.35
        view_shift_z = hz * 0.35
        cx = fx - view_shift_x
        cz = fz - view_shift_z
        cix = np.clip((cx + ex / 2) / ex * gw - 0.5, 0, gw - 1.001)
        ciy = np.clip((cz + ez / 2) / ez * gh - 0.5, 0, gh - 1.001)
        c = _bilinear_img(caustic, cix, ciy)

        # sand floor
        sand_n = self.foam_noise((cx / 6.0).astype(np.float32), (cz / 6.0).astype(np.float32), 1.0)
        sand_f = self.foam_fine((cx / 1.3).astype(np.float32), (cz / 1.3).astype(np.float32), 1.0)
        ripple = np.sin((cx * 0.9 + cz * 0.4) * 2.2 + sand_n * 9.0) * 0.5 + 0.5
        sand_base = np.array(p.sand_color, np.float32)
        shade = 0.82 + 0.22 * sand_n + 0.10 * (sand_f - 0.5) + 0.06 * (ripple - 0.5)
        sand = sand_base * shade[..., None]
        # occasional darker patches / sea grass hints
        patch = smoothstep(0.62, 0.78, self.foam_noise((cx / 9.0 + 3.3).astype(np.float32), (cz / 9.0 - 1.7).astype(np.float32)))
        sand = sand * (1 - 0.35 * patch[..., None]) + np.array([0.20, 0.36, 0.26], np.float32) * (0.35 * patch[..., None])

        # water absorption: red absorbed first
        absorb = np.exp(-depth[:, None] * np.array([0.17, 0.045, 0.035], np.float32))
        water_tint = np.array([0.02, 0.42, 0.40], np.float32)
        # compress extreme focusing so filaments stay bright but never clip to flat white
        cn = c / (c + 1.0)
        cn = cn / max(float(np.median(cn)), 1e-3)
        dev = cn - 1.0
        light = 0.70 + p.caustic_strength * np.where(dev > 0, dev * 1.35, dev * 0.75)
        light = np.clip(light, 0.22, 3.0)
        # caustic light is warm sunlight; shadowed floor takes on the water's turquoise
        warm = np.array([1.0, 0.98, 0.90], np.float32)
        floor_light = sand * absorb * light[..., None] * warm
        shade_t = np.clip(1.0 - light, 0.0, 1.0)[..., None]
        floor_col = floor_light + water_tint * (1 - absorb) * 0.22 * (0.6 + 0.4 * shade_t)

        # surface reflection of sky (top-down -> near vertical, low Fresnel)
        v = np.array([0.0, 1.0, 0.0], np.float32)
        ndotv = np.clip(n @ v, 0, 1)
        fres = fresnel_schlick(ndotv)
        rdn = (n @ v)[:, None]
        refl = normalize(-v + 2 * rdn * n)
        sky_refl = self.sky.radiance(refl, include_disc=False)
        col = floor_col * (1 - fres[..., None]) + sky_refl * fres[..., None] * 1.0

        # sun glints on the surface
        hv = normalize(v + L)
        ndoth = np.clip(n @ hv, 0, 1)
        rough = 0.05
        a2 = rough**4
        dd = ndoth * ndoth * (a2 - 1) + 1
        spec = a2 / (math.pi * dd * dd)
        col = col + np.array(p.sun_color, np.float32) * (spec * 0.0 * (fres + 0.02))[..., None]
        return col.reshape(height, width, 3)

    # ------------------------------------------------------------------- pond
    def _rain_drops(self):
        p = self.preset
        rng = np.random.default_rng(self.seed + 77)
        count = int(26 * max(p.rain_rate, 0.05))
        drops = []
        T = self.loop_seconds
        for _ in range(count):
            drops.append((rng.uniform(-0.55, 0.55), rng.uniform(-0.55, 0.55), rng.uniform(0, T),
                          rng.uniform(0.6, 1.0)))
        return drops

    def _render_pond(self, t: float, width: int, height: int) -> np.ndarray:
        p = self.preset
        extent = 6.0
        gx, gy = self._topdown_grid(width, height, extent)
        aspect = width / height
        x = gx
        z = gy
        hx = np.zeros_like(x)
        hz = np.zeros_like(x)
        h = np.zeros_like(x)
        T = self.loop_seconds
        speed = p.ripple_speed * 2.2
        wavelength = 0.22
        k = 2 * math.pi / wavelength
        life = 3.2
        for (dxr, dzr, t0, amp) in self._rain_drops():
            cx = dxr * extent * aspect
            cz = dzr * extent
            age = (t - t0) % T
            # include a previous-loop echo so ripples persist across the loop boundary
            for a in (age, age + T):
                if a > life + 1.0:
                    continue
                rx = x - cx
                rz = z - cz
                r = np.sqrt(rx * rx + rz * rz) + 1e-4
                front = speed * a
                behind = front - r
                env = np.exp(-a / 1.3) * np.exp(-r * 0.55) / (1.0 + r * 2.5)
                packet = np.where(behind > 0, np.exp(-behind * 2.2), np.exp(behind * 9.0))
                phase = k * r - k * speed * a * 1.0
                amp_r = amp * 0.010 * env * packet * 60.0
                wave = np.sin(phase) * amp_r
                # derivative wrt r
                dwdr = np.cos(phase) * k * amp_r
                h += wave
                hx += dwdr * rx / r
                hz += dwdr * rz / r
            # impact crown: small bright ring right after impact
        # gentle ambient drift
        amb = self.micro.sample_profile(x * 1.2, z * 1.2, t)
        ascale = 0.05 / max(self.micro.slope_rms, 1e-6)
        hx += amb.dhdx * ascale
        hz += amb.dhdz * ascale
        h += amb.height * ascale * 0.3

        n = normalize(np.stack([-hx, np.ones_like(hx), -hz], axis=-1))
        # soft reflected environment: overcast dusk sky with dark tree silhouettes around the pond
        v = np.array([0.0, 1.0, 0.0], np.float32)
        rdn = n[..., 1:2]
        refl = normalize(-v + 2 * rdn * n)
        # tilt reflection toward lower sky so trees/shore appear
        refl_env = refl.copy()
        refl_env[..., 1] = np.clip(refl_env[..., 1] * 0.55 - 0.02, -0.2, 1)
        sky = Sky(
            zenith=(0.20, 0.27, 0.36),
            horizon=(0.46, 0.50, 0.55),
            glow_color=(0.7, 0.65, 0.6),
            glow_strength=0.2,
            clouds=0.6,
            cloud_color=(0.55, 0.58, 0.62),
            cloud_shadow=(0.30, 0.33, 0.38),
            seed=self.seed + 9,
        )
        env = sky.radiance(refl_env, include_disc=False)
        # shoreline trees: dark shapes near the edges, mirrored by reflection direction
        ang = np.arctan2(refl_env[..., 0], refl_env[..., 2])
        tree_n = self.foam_noise(((ang / (2 * math.pi)) * 6 + 3).astype(np.float32) % 6 / 6 * 4,
                                 (refl_env[..., 1] * 3).astype(np.float32), 1.0)
        edge = np.clip(np.sqrt((x / (extent * aspect / 2)) ** 2 + (z / (extent / 2)) ** 2), 0, 1.5)
        tree_line = 0.10 + 0.16 * tree_n
        trees = smoothstep(tree_line + 0.05, tree_line - 0.03, refl_env[..., 1]) * smoothstep(0.25, 0.95, edge)
        env = env * (1 - 0.88 * trees[..., None]) + np.array([0.02, 0.035, 0.03], np.float32) * (0.88 * trees[..., None])

        ndotv = np.clip(n[..., 1], 0, 1)
        fres = fresnel_schlick(ndotv)
        fres = np.clip(0.25 + fres * 1.6, 0, 1)  # pond viewed from above but reflections dominate visually
        deep = np.array(p.deep_color, np.float32)
        body = deep + np.array([0.012, 0.022, 0.020], np.float32) * (0.5 + 0.5 * np.clip(h * 20, -1, 1))[..., None]
        col = body * (1 - fres[..., None]) + env * fres[..., None]

        # specular sheen on ripple crests
        L = sun_direction(140.0, 30.0)
        hv = normalize(v + L)
        ndoth = np.clip(n @ hv, 0, 1)
        rough = 0.12
        a2 = rough**4
        dd = ndoth * ndoth * (a2 - 1) + 1
        spec = a2 / (math.pi * dd * dd)
        col = col + np.array([0.8, 0.85, 0.9], np.float32) * (spec * 0.012)[..., None]

        # raindrop impact flashes
        for (dxr, dzr, t0, amp) in self._rain_drops():
            cx = dxr * extent * aspect
            cz = dzr * extent
            age = (t - t0) % T
            if age < 0.35:
                r = np.sqrt((x - cx) ** 2 + (z - cz) ** 2)
                flash = np.exp(-(r / 0.035) ** 2) * (1 - age / 0.35) * amp
                ring = np.exp(-((r - 0.05 - age * 0.25) / 0.012) ** 2) * (1 - age / 0.35) * amp
                col = col + np.array([0.75, 0.82, 0.88], np.float32) * (flash * 0.9 + ring * 0.5)[..., None]
        return col


def _bilinear_img(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = img.shape
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    a = img[y0, x0]
    b = img[y0, x1]
    c = img[y1, x0]
    d = img[y1, x1]
    return (a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy


def render_frame(
    preset: str | WaterPreset = "pacific-swell",
    t: float = 0.0,
    width: int = 1280,
    height: int = 720,
    seed: int | None = None,
    loop_seconds: float = 6.0,
    **overrides,
) -> np.ndarray:
    """Render one frame as float RGB in [0, 1]."""
    scene = WaterScene(preset, seed=seed, loop_seconds=loop_seconds, **overrides)
    return scene.render(t, width, height)


def to_uint8(img: np.ndarray) -> np.ndarray:
    return np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)
