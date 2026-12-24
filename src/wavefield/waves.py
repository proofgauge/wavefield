"""Directional Gerstner swells and Tessendorf-style spectral wave fields.

All fields are periodic in space and in the loop duration, so animations loop
seamlessly and the spectral field can be sampled anywhere in the world plane.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

G = 9.81


@dataclass(frozen=True)
class GerstnerWave:
    direction: tuple[float, float]
    wavelength: float
    amplitude: float
    steepness: float
    phase: float
    omega: float


@dataclass
class SurfaceSample:
    height: np.ndarray
    dx: np.ndarray  # horizontal displacement along x
    dz: np.ndarray  # horizontal displacement along z
    dhdx: np.ndarray
    dhdz: np.ndarray
    jacobian: np.ndarray  # folding measure of the horizontal displacement (<1 = compressed)


def make_gerstner_waves(
    *,
    count: int,
    wavelength: float,
    amplitude: float,
    steepness: float,
    wind_dir_deg: float,
    spread_deg: float,
    loop_seconds: float,
    seed: int,
    wavelength_ratio: float = 0.62,
    amplitude_ratio: float = 0.62,
) -> list[GerstnerWave]:
    """A cascade of directional Gerstner components with loop-quantised frequencies."""
    rng = np.random.default_rng(seed)
    waves: list[GerstnerWave] = []
    base = 2.0 * math.pi / max(loop_seconds, 1e-3)
    for i in range(count):
        wl = wavelength * wavelength_ratio**i
        amp = amplitude * amplitude_ratio**i
        ang = math.radians(wind_dir_deg + rng.uniform(-spread_deg, spread_deg) * (0.35 + 0.65 * i / max(count - 1, 1)))
        k = 2.0 * math.pi / wl
        omega = math.sqrt(G * k)
        cycles = max(1, round(omega / base))
        q = min(steepness / max(k * amp * count, 1e-6), 1.0)
        waves.append(
            GerstnerWave(
                direction=(math.cos(ang), math.sin(ang)),
                wavelength=wl,
                amplitude=amp,
                steepness=q,
                phase=float(rng.uniform(0.0, 2.0 * math.pi)),
                omega=cycles * base,
            )
        )
    return waves


def eval_gerstner(waves: list[GerstnerWave], x: np.ndarray, z: np.ndarray, t: float) -> SurfaceSample:
    h = np.zeros_like(x)
    dx = np.zeros_like(x)
    dz = np.zeros_like(x)
    dhdx = np.zeros_like(x)
    dhdz = np.zeros_like(x)
    jxx = np.ones_like(x)
    jzz = np.ones_like(x)
    jxz = np.zeros_like(x)
    for w in waves:
        k = 2.0 * math.pi / w.wavelength
        dirx, dirz = w.direction
        theta = k * (dirx * x + dirz * z) - w.omega * t + w.phase
        s = np.sin(theta)
        c = np.cos(theta)
        h += w.amplitude * s
        qa = w.steepness * w.amplitude
        dx -= qa * dirx * c
        dz -= qa * dirz * c
        dhdx += w.amplitude * k * dirx * c
        dhdz += w.amplitude * k * dirz * c
        qka_s = w.steepness * w.amplitude * k * s
        jxx -= qka_s * dirx * dirx
        jzz -= qka_s * dirz * dirz
        jxz -= qka_s * dirx * dirz
    jac = jxx * jzz - jxz * jxz
    return SurfaceSample(h, dx, dz, dhdx, dhdz, jac)


class SpectralField:
    """Phillips-spectrum FFT ocean tile with analytic derivatives (periodic, looping)."""

    def __init__(
        self,
        *,
        size: int = 256,
        tile: float = 60.0,
        wind_speed: float = 10.0,
        wind_dir_deg: float = 0.0,
        amplitude: float = 1.0,
        choppiness: float = 1.0,
        loop_seconds: float = 6.0,
        seed: int = 0,
        small_wave_cutoff: float = 0.15,
        directional_power: float = 2.0,
    ):
        self.size = size
        self.tile = tile
        self.choppiness = choppiness
        rng = np.random.default_rng(seed)
        n = np.fft.fftfreq(size) * size
        kx, kz = np.meshgrid(2.0 * math.pi * n / tile, 2.0 * math.pi * n / tile)
        k = np.hypot(kx, kz)
        k_safe = np.where(k == 0.0, 1.0, k)

        L = wind_speed * wind_speed / G
        wx, wz = math.cos(math.radians(wind_dir_deg)), math.sin(math.radians(wind_dir_deg))
        kdotw = (kx * wx + kz * wz) / k_safe
        phillips = amplitude * np.exp(-1.0 / (k_safe * L) ** 2) / k_safe**4 * np.abs(kdotw) ** directional_power
        phillips *= np.exp(-(k_safe * small_wave_cutoff) ** 2)
        phillips[k == 0.0] = 0.0
        # damp waves travelling against the wind
        phillips = np.where(kdotw < 0.0, phillips * 0.25, phillips)

        xi = rng.standard_normal((size, size)) + 1j * rng.standard_normal((size, size))
        self.h0 = xi * np.sqrt(phillips / 2.0)
        # conjugate of h0(-k)
        self.h0_conj_neg = np.conj(np.roll(np.flip(self.h0, axis=(0, 1)), shift=(1, 1), axis=(0, 1)))

        omega = np.sqrt(G * k)
        base = 2.0 * math.pi / max(loop_seconds, 1e-3)
        self.omega = np.round(omega / base) * base
        self.kx, self.kz, self.k_safe = kx, kz, k_safe
        self._cache_t: float | None = None
        self._cache: dict[str, np.ndarray] = {}
        # normalise so the RMS slope is predictable across seeds
        probe = self._maps(0.0)
        rms = float(np.sqrt(np.mean(probe["dhdx"] ** 2 + probe["dhdz"] ** 2)))
        self.slope_rms = rms
        self._norm = 1.0 / rms if rms > 1e-9 else 1.0
        self._cache_t = None

    def _maps(self, t: float) -> dict[str, np.ndarray]:
        if self._cache_t == t:
            return self._cache
        phase = np.exp(1j * self.omega * t)
        h = self.h0 * phase + self.h0_conj_neg * np.conj(phase)
        n2 = self.size * self.size
        height = np.real(np.fft.ifft2(h)) * n2
        dhdx = np.real(np.fft.ifft2(1j * self.kx * h)) * n2
        dhdz = np.real(np.fft.ifft2(1j * self.kz * h)) * n2
        lam = self.choppiness
        disp_x = np.real(np.fft.ifft2(-1j * self.kx / self.k_safe * h)) * n2 * lam
        disp_z = np.real(np.fft.ifft2(-1j * self.kz / self.k_safe * h)) * n2 * lam
        dxx = np.real(np.fft.ifft2(self.kx * self.kx / self.k_safe * h)) * n2 * lam
        dzz = np.real(np.fft.ifft2(self.kz * self.kz / self.k_safe * h)) * n2 * lam
        dxz = np.real(np.fft.ifft2(self.kx * self.kz / self.k_safe * h)) * n2 * lam
        nrm = getattr(self, "_norm", 1.0)
        self._cache = dict(
            height=height * nrm,
            dhdx=dhdx * nrm,
            dhdz=dhdz * nrm,
            disp_x=disp_x * nrm,
            disp_z=disp_z * nrm,
            dxx=dxx * nrm,
            dzz=dzz * nrm,
            dxz=dxz * nrm,
        )
        c = self._cache
        c["jac"] = (1.0 + c["dxx"]) * (1.0 + c["dzz"]) - c["dxz"] ** 2
        self._cache_t = t
        return self._cache

    def _bilinear(self, m: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Periodic bicubic (Catmull-Rom) sampling; C1 continuous, no lattice creases."""
        size = self.size
        x0 = np.floor(u)
        y0 = np.floor(v)
        fx = (u - x0).astype(np.float32)
        fy = (v - y0).astype(np.float32)
        ix = x0.astype(np.int64)
        iy = y0.astype(np.int64)

        def weights(f: np.ndarray) -> list[np.ndarray]:
            f2 = f * f
            f3 = f2 * f
            return [
                0.5 * (-f3 + 2.0 * f2 - f),
                0.5 * (3.0 * f3 - 5.0 * f2 + 2.0),
                0.5 * (-3.0 * f3 + 4.0 * f2 + f),
                0.5 * (f3 - f2),
            ]

        wx = weights(fx)
        wy = weights(fy)
        cols_x = [(ix + o) % size for o in (-1, 0, 1, 2)]
        rows_y = [(iy + o) % size for o in (-1, 0, 1, 2)]
        out = np.zeros(np.broadcast(u, v).shape, dtype=np.float32)
        for j in range(4):
            row = np.zeros_like(out)
            rj = rows_y[j]
            for i in range(4):
                row += wx[i] * m[rj, cols_x[i]]
            out += wy[j] * row
        return out

    def sample(self, x: np.ndarray, z: np.ndarray, t: float, scale: float = 1.0) -> SurfaceSample:
        m = self._maps(t)
        texel = self.tile / self.size
        u = x / texel
        v = z / texel
        s = scale
        return SurfaceSample(
            height=self._bilinear(m["height"], u, v) * s,
            dx=self._bilinear(m["disp_x"], u, v) * s,
            dz=self._bilinear(m["disp_z"], u, v) * s,
            dhdx=self._bilinear(m["dhdx"], u, v) * s,
            dhdz=self._bilinear(m["dhdz"], u, v) * s,
            jacobian=1.0 + (self._bilinear(m["jac"], u, v) - 1.0) * min(s, 3.0),
        )
