"""Tileable periodic noise utilities (pure NumPy)."""

from __future__ import annotations

import numpy as np


def _hash_grid(rng: np.random.Generator, period: int) -> np.ndarray:
    return rng.random((period, period)).astype(np.float32)


def periodic_value_noise(x: np.ndarray, y: np.ndarray, period: int, grid: np.ndarray) -> np.ndarray:
    """Smooth value noise on a lattice that repeats every `period` cells."""
    x0 = np.floor(x)
    y0 = np.floor(y)
    fx = x - x0
    fy = y - y0
    sx = fx * fx * (3.0 - 2.0 * fx)
    sy = fy * fy * (3.0 - 2.0 * fy)
    ix0 = x0.astype(np.int64) % period
    iy0 = y0.astype(np.int64) % period
    ix1 = (ix0 + 1) % period
    iy1 = (iy0 + 1) % period
    a = grid[iy0, ix0]
    b = grid[iy0, ix1]
    c = grid[iy1, ix0]
    d = grid[iy1, ix1]
    top = a + (b - a) * sx
    bot = c + (d - c) * sx
    return top + (bot - top) * sy


class TileableFBM:
    """Fractal value noise whose base lattice tiles every `base_period` units."""

    def __init__(self, seed: int, octaves: int = 5, base_period: int = 4, lacunarity: int = 2,
                 gain: float = 0.5):
        rng = np.random.default_rng(seed)
        self.octaves = octaves
        self.base_period = base_period
        self.lacunarity = lacunarity
        self.gain = gain
        self.grids = []
        p = base_period
        for _ in range(octaves):
            self.grids.append(_hash_grid(rng, p))
            p *= lacunarity

    def __call__(self, u: np.ndarray, v: np.ndarray, stretch_u: float = 1.0) -> np.ndarray:
        """`u`, `v` in tile units (1.0 == one full tile period)."""
        total = np.zeros(np.broadcast(u, v).shape, dtype=np.float32)
        amp = 1.0
        norm = 0.0
        freq = 1
        for grid in self.grids:
            period = grid.shape[0]
            x = u * self.base_period * freq / stretch_u * (stretch_u and 1.0)
            # stretched sampling: scale coordinate, keep integer lattice period consistent
            x = u * period / stretch_u
            y = v * period
            total += amp * periodic_value_noise(x, y, period, grid)
            norm += amp
            amp *= self.gain
            freq *= self.lacunarity
        return total / norm


def fbm(u: np.ndarray, v: np.ndarray, seed: int, octaves: int = 5, base_period: int = 4,
        gain: float = 0.5, stretch_u: float = 1.0) -> np.ndarray:
    return TileableFBM(seed, octaves, base_period, gain=gain)(u, v, stretch_u)
