"""Procedural sky domes, star fields and image-space post effects."""

from __future__ import annotations

import math

import numpy as np

from wavefield.noise import TileableFBM


def smoothstep(a: float, b: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def normalize(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def sun_direction(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    return np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)], dtype=np.float32)


class Sky:
    """Gradient sky with horizon haze, optional cloud deck, stars and sun/moon disc."""

    def __init__(
        self,
        *,
        zenith: tuple[float, float, float],
        horizon: tuple[float, float, float],
        ground: tuple[float, float, float] | None = None,
        glow_color: tuple[float, float, float] = (1.0, 0.8, 0.55),
        glow_strength: float = 0.0,
        glow_width: float = 0.35,
        sun_dir: np.ndarray | None = None,
        disc_color: tuple[float, float, float] = (1.0, 0.95, 0.85),
        disc_radius_deg: float = 0.6,
        disc_strength: float = 0.0,
        clouds: float = 0.0,
        cloud_color: tuple[float, float, float] = (1.0, 1.0, 1.0),
        cloud_shadow: tuple[float, float, float] = (0.5, 0.5, 0.55),
        stars: float = 0.0,
        seed: int = 0,
        haze_power: float = 0.55,
    ):
        self.zenith = np.array(zenith, np.float32)
        self.horizon = np.array(horizon, np.float32)
        self.ground = np.array(ground if ground is not None else horizon, np.float32) * 0.55
        self.glow_color = np.array(glow_color, np.float32)
        self.glow_strength = glow_strength
        self.glow_width = glow_width
        self.sun_dir = sun_dir
        self.disc_color = np.array(disc_color, np.float32)
        self.disc_radius = math.radians(disc_radius_deg)
        self.disc_strength = disc_strength
        self.clouds = clouds
        self.cloud_color = np.array(cloud_color, np.float32)
        self.cloud_shadow = np.array(cloud_shadow, np.float32)
        self.stars = stars
        self.seed = seed
        self.haze_power = haze_power
        self._cloud = TileableFBM(seed + 11, octaves=6, base_period=3, gain=0.55)
        self._cloud2 = TileableFBM(seed + 29, octaves=4, base_period=6, gain=0.5)
        if stars > 0:
            rng = np.random.default_rng(seed + 5)
            n = 900
            az = rng.uniform(0, 2 * math.pi, n)
            el = np.arcsin(rng.uniform(0.02, 1.0, n))
            self._star_dirs = np.stack(
                [np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)], axis=-1
            ).astype(np.float32)
            self._star_b = (rng.random(n) ** 3 * 0.9 + 0.1).astype(np.float32)
        else:
            self._star_dirs = None

    def radiance(self, d: np.ndarray, include_disc: bool = True, clouds: bool = True) -> np.ndarray:
        d = normalize(d)
        y = d[..., 1]
        up = np.clip(y, 0.0, 1.0)
        t = up ** self.haze_power
        col = self.horizon + (self.zenith - self.horizon) * t[..., None]
        below = np.clip(-y, 0.0, 1.0)
        col = col + (self.ground - col) * smoothstep(0.0, 0.08, below)[..., None]

        if self.sun_dir is not None and self.glow_strength > 0:
            cosang = np.clip(np.sum(d * self.sun_dir, axis=-1), -1.0, 1.0)
            ang = np.arccos(cosang)
            glow = np.exp(-(ang / self.glow_width) ** 1.5) * np.exp(-np.clip(y, 0, None) * 1.2)
            col = col + self.glow_color * (glow * self.glow_strength)[..., None]

        if clouds and self.clouds > 0:
            # project onto a cloud plane; compress near horizon
            yy = np.maximum(y, 0.015)
            px = d[..., 0] / yy
            pz = d[..., 2] / yy
            u = px * 0.18 + 0.37
            v = pz * 0.18 + 0.11
            n = self._cloud(u.astype(np.float32), v.astype(np.float32), 1.0)
            n2 = self._cloud2(u.astype(np.float32) * 0.5, v.astype(np.float32) * 0.5, 1.0)
            dens = smoothstep(0.48, 0.72, n * 0.7 + n2 * 0.3) * self.clouds
            dens *= smoothstep(0.0, 0.12, y)
            shade = smoothstep(0.4, 0.75, n)
            cc = self.cloud_shadow + (self.cloud_color - self.cloud_shadow) * shade[..., None]
            if self.sun_dir is not None:
                lit = np.clip(np.sum(d * self.sun_dir, axis=-1), 0, 1) ** 2
                cc = cc + self.glow_color * (lit * 0.35 * self.glow_strength)[..., None]
            col = col * (1 - dens[..., None]) + cc * dens[..., None]

        if self._star_dirs is not None:
            col = col + self._star_layer(d)

        if include_disc and self.sun_dir is not None and self.disc_strength > 0:
            cosang = np.sum(d * self.sun_dir, axis=-1)
            ang = np.arccos(np.clip(cosang, -1, 1))
            disc = 1.0 - smoothstep(self.disc_radius * 0.85, self.disc_radius * 1.15, ang)
            halo = np.exp(-ang / (self.disc_radius * 6.0)) * 0.35
            col = col + self.disc_color * ((disc + halo) * self.disc_strength)[..., None]
        return col.astype(np.float32)

    def _star_layer(self, d: np.ndarray) -> np.ndarray:
        out = np.zeros(d.shape, np.float32)
        # splat stars: compare directions via dot product threshold ~ small angle
        flat = d.reshape(-1, 3)
        acc = np.zeros(flat.shape[0], np.float32)
        thr = math.cos(math.radians(0.09))
        for i in range(0, len(self._star_dirs), 150):
            sd = self._star_dirs[i : i + 150]
            dots = flat @ sd.T
            hit = np.clip((dots - thr) / (1 - thr), 0, 1) ** 0.5
            acc += hit @ self._star_b[i : i + 150]
        acc *= self.stars
        tint = np.array([0.85, 0.9, 1.0], np.float32)
        out = acc.reshape(d.shape[:-1])[..., None] * tint
        return out


def gaussian_blur(img: np.ndarray, radius: float) -> np.ndarray:
    """Separable Gaussian blur (pure NumPy) for HxW or HxWxC float images."""
    if radius <= 0:
        return img
    sigma = float(radius)
    r = max(1, int(math.ceil(sigma * 3.0)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k = (k / k.sum()).astype(np.float32)
    squeeze = img.ndim == 2
    src = img[..., None] if squeeze else img
    out = src.astype(np.float32)
    for axis in (0, 1):
        pad = [(0, 0)] * out.ndim
        pad[axis] = (r, r)
        padded = np.pad(out, pad, mode="edge")
        acc = np.zeros_like(out)
        n = out.shape[axis]
        for i, w in enumerate(k):
            sl = [slice(None)] * out.ndim
            sl[axis] = slice(i, i + n)
            acc += w * padded[tuple(sl)]
        out = acc
    return out[..., 0] if squeeze else out


def bloom(img: np.ndarray, threshold: float = 1.0, radius: float = 6.0, strength: float = 0.35) -> np.ndarray:
    bright = np.clip(img - threshold, 0.0, None)
    b1 = gaussian_blur(bright, radius)
    b2 = gaussian_blur(bright, radius * 3.0)
    return img + strength * (b1 * 0.6 + b2 * 0.4)


def aces(x: np.ndarray) -> np.ndarray:
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)


def tonemap(hdr: np.ndarray, exposure: float = 1.0, gamma: float = 1.0 / 2.2) -> np.ndarray:
    ldr = aces(np.maximum(hdr, 0.0) * exposure)
    return np.clip(ldr, 0, 1) ** gamma


def vignette(img: np.ndarray, strength: float = 0.25) -> np.ndarray:
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / max(w - 1, 1) - 0.5) * 2
    ny = (yy / max(h - 1, 1) - 0.5) * 2
    r = np.sqrt(nx * nx + ny * ny) / math.sqrt(2)
    v = 1.0 - strength * smoothstep(0.45, 1.0, r)
    return img * v[..., None]


def film_grain(img: np.ndarray, amount: float, seed: int) -> np.ndarray:
    if amount <= 0:
        return img
    rng = np.random.default_rng(seed)
    g = rng.standard_normal(img.shape[:2]).astype(np.float32) * amount
    lum = img.mean(axis=-1)
    weight = 1.0 - np.abs(lum - 0.5) * 1.2
    return np.clip(img + g[..., None] * np.clip(weight, 0.2, 1)[..., None], 0, 1)
