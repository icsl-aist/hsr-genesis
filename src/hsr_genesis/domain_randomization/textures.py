"""Seamless procedural and external CC0 texture pool for domain randomization.

All procedural generators are implemented in pure NumPy (with Pillow used only
for loading external image files) and released under the BSD-3-Clause License
(see ``LICENSE.txt``). No external copyrighted texture assets are bundled.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image

from .config import TexturePoolConfig

IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def _grid_01(size: int) -> tuple[np.ndarray, np.ndarray]:
    coords = np.arange(size, dtype=np.float32) / float(size)
    return np.meshgrid(coords, coords, indexing="ij")


def _tileable_fbm(size: int, rng: np.random.Generator, octaves: tuple[tuple[int, float], ...]) -> np.ndarray:
    """Periodic multi-octave noise using FFT-filtered Gaussian spectrum (strictly tileable)."""
    fy = np.fft.fftfreq(size)[:, None] * float(size)
    fx = np.fft.fftfreq(size)[None, :] * float(size)
    radius = np.sqrt(fx * fx + fy * fy)
    acc = np.zeros((size, size), dtype=np.float32)
    for cutoff, amp in octaves:
        phase = rng.uniform(0.0, 2.0 * math.pi, size=(size, size))
        mag = rng.standard_normal((size, size)).astype(np.float32)
        envelope = np.exp(-0.5 * (radius / max(float(cutoff), 1.0)) ** 2).astype(np.float32)
        envelope[0, 0] = 0.0
        spectrum = mag * envelope * (np.cos(phase) + 1j * np.sin(phase))
        field = np.fft.ifft2(spectrum).real.astype(np.float32)
        std = float(np.std(field))
        if std > 1e-6:
            field = field / std
        acc += float(amp) * field
    lo, hi = float(acc.min()), float(acc.max())
    if hi - lo < 1e-6:
        return np.full((size, size), 0.5, dtype=np.float32)
    return (acc - lo) / (hi - lo)


def _pack_rgba(rgb_float01: np.ndarray) -> np.ndarray:
    h, w, _ = rgb_float01.shape
    out = np.empty((h, w, 4), dtype=np.uint8)
    out[..., :3] = np.clip(rgb_float01 * 255.0, 0.0, 255.0).astype(np.uint8)
    out[..., 3] = 255
    return out


def _random_pair_colors(rng: np.random.Generator, *, min_contrast: float = 0.35) -> tuple[np.ndarray, np.ndarray]:
    for _ in range(16):
        c1 = rng.uniform(0.08, 0.96, size=3).astype(np.float32)
        c2 = rng.uniform(0.08, 0.96, size=3).astype(np.float32)
        if float(np.linalg.norm(c1 - c2)) >= min_contrast:
            return c1, c2
    return np.array([0.85, 0.85, 0.85], np.float32), np.array([0.2, 0.25, 0.35], np.float32)


def generate_checkerboard(size: int, rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    cells = int(rng.choice([4, 8, 16]))
    step = max(1, size // cells)
    mask = ((xx // step) + (yy // step)) % 2 == 0
    c1, c2 = _random_pair_colors(rng)
    rgb = np.where(mask[..., None], c1, c2)
    return _pack_rgba(rgb)


def generate_wood(size: int, rng: np.random.Generator) -> np.ndarray:
    yy, xx = _grid_01(size)
    freq = int(rng.integers(6, 14))
    warp_k = int(rng.integers(1, 4))
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    warp = 0.05 * np.sin(2.0 * math.pi * warp_k * yy + phase)
    n = _tileable_fbm(size, rng, ((3, 0.7), (10, 0.3)))
    rings = 0.5 + 0.5 * np.sin(2.0 * math.pi * (freq * xx + warp + 0.25 * n))
    # Warm wood palette variation
    dark = rng.uniform([0.18, 0.10, 0.05], [0.42, 0.25, 0.12]).astype(np.float32)
    light = np.clip(dark + rng.uniform([0.18, 0.14, 0.08], [0.40, 0.32, 0.20]).astype(np.float32), 0.0, 0.95)
    t = rings[..., None]
    return _pack_rgba(dark * (1.0 - t) + light * t)


def generate_stripes(size: int, rng: np.random.Generator) -> np.ndarray:
    yy, xx = _grid_01(size)
    # Integer wave vector guarantees strict periodicity on [0, 1)^2.
    kx = int(rng.integers(0, 9))
    ky = int(rng.integers(-6, 7))
    if kx == 0 and ky == 0:
        kx = 6
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    val = np.sin(2.0 * math.pi * (kx * xx + ky * yy) + phase)
    mask = val >= 0.0
    c1, c2 = _random_pair_colors(rng)
    rgb = np.where(mask[..., None], c1, c2)
    return _pack_rgba(rgb)


def generate_tile(size: int, rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    tiles = int(rng.choice([2, 4, 8]))
    step = max(4, size // tiles)
    grout_px = max(1, int(size // (tiles * 20)))
    # Symmetric border keeps opposite edges identical when tiled.
    gx = np.minimum(xx % step, step - 1 - (xx % step)) < grout_px
    gy = np.minimum(yy % step, step - 1 - (yy % step)) < grout_px
    grout = gx | gy
    tile_base = rng.uniform(0.45, 0.92, size=3).astype(np.float32)
    grout_col = np.clip(tile_base * rng.uniform(0.25, 0.55), 0.05, 0.45).astype(np.float32)
    subtle = _tileable_fbm(size, rng, ((4, 0.6), (12, 0.4)))
    rgb = tile_base[None, None, :] * (0.90 + 0.16 * subtle[..., None])
    rgb = np.where(grout[..., None], grout_col, rgb)
    return _pack_rgba(rgb)


def generate_marble(size: int, rng: np.random.Generator) -> np.ndarray:
    yy, xx = _grid_01(size)
    kx = int(rng.integers(1, 4))
    ky = int(rng.integers(1, 4))
    noise = _tileable_fbm(size, rng, ((2, 1.0), (5, 0.5), (12, 0.25)))
    vein = 0.5 + 0.5 * np.sin(2.0 * math.pi * (kx * xx + ky * yy + 1.6 * noise))
    t = np.power(vein, 0.7)[..., None]
    c1, c2 = _random_pair_colors(rng, min_contrast=0.4)
    return _pack_rgba(c2 * (1.0 - t) + c1 * t)


def generate_noise(size: int, rng: np.random.Generator) -> np.ndarray:
    r = _tileable_fbm(size, rng, ((4, 0.6), (12, 0.4)))
    g = _tileable_fbm(size, rng, ((4, 0.6), (12, 0.4)))
    b = _tileable_fbm(size, rng, ((4, 0.6), (12, 0.4)))
    rgb = np.stack([r, g, b], axis=-1)
    # Mix gently with a base tint for natural visual diversity
    gain = rng.uniform(0.55, 1.0, size=(1, 1, 3)).astype(np.float32)
    bias = rng.uniform(0.0, 0.25, size=(1, 1, 3)).astype(np.float32)
    return _pack_rgba(rgb * gain + bias)


def generate_fabric(size: int, rng: np.random.Generator) -> np.ndarray:
    yy, xx = _grid_01(size)
    freq = int(rng.choice([16, 24, 32]))
    warp = 0.5 + 0.5 * np.sin(2.0 * math.pi * freq * xx)
    weft = 0.5 + 0.5 * np.sin(2.0 * math.pi * freq * yy)
    weave = 0.5 * (warp * (0.65 + 0.35 * weft) + weft * (0.65 + 0.35 * warp))
    c1, c2 = _random_pair_colors(rng, min_contrast=0.25)
    t = weave[..., None]
    return _pack_rgba(c2 * (1.0 - t) + c1 * t)


def generate_brushed_metal(size: int, rng: np.random.Generator) -> np.ndarray:
    yy, xx = _grid_01(size)
    # Fine horizontal streaks tile seamlessly in both axes.
    row_noise = _tileable_fbm(size, rng, ((2, 0.2), (16, 0.8)))
    acc = np.zeros((size, size), dtype=np.float32)
    shifts = list(range(0, max(2, size // 8), max(1, size // 64)))
    for s in shifts:
        acc += np.roll(row_noise, shift=s, axis=1)
    streaks = acc / float(len(shifts))
    base_hue = rng.uniform([0.55, 0.56, 0.58], [0.85, 0.82, 0.78]).astype(np.float32)
    # Slight directional sheen along x (periodic)
    sheen = 0.08 * np.sin(2.0 * math.pi * xx + float(rng.uniform(0, 6.28)))
    lum = (0.72 + 0.35 * (streaks - 0.5) + sheen)[..., None]
    return _pack_rgba(base_hue[None, None, :] * lum)


def generate_concrete(size: int, rng: np.random.Generator) -> np.ndarray:
    coarse = _tileable_fbm(size, rng, ((3, 0.8), (8, 0.5), (20, 0.3)))
    speckle = _tileable_fbm(size, rng, ((24, 0.6), (48, 0.4)))
    base = rng.uniform(0.35, 0.72, size=3).astype(np.float32)
    tint = rng.uniform(-0.04, 0.04, size=3).astype(np.float32)
    val = 0.78 + 0.28 * coarse + 0.10 * (speckle - 0.5)
    rgb = (base + tint)[None, None, :] * val[..., None]
    return _pack_rgba(rgb)


PROCEDURAL_GENERATORS: dict[str, Callable[[int, np.random.Generator], np.ndarray]] = {
    "checkerboard": generate_checkerboard,
    "wood": generate_wood,
    "stripes": generate_stripes,
    "tile": generate_tile,
    "marble": generate_marble,
    "noise": generate_noise,
    "fabric": generate_fabric,
    "brushed_metal": generate_brushed_metal,
    "concrete": generate_concrete,
}


@dataclass(frozen=True)
class TextureEntry:
    """Single RGBA uint8 texture entry in a :class:`TextureLibrary`."""

    name: str
    pattern: str
    source: str
    rgba: np.ndarray


class TextureLibrary:
    """Collection of seamless procedural and optional external CC0 textures."""

    def __init__(
        self,
        config: TexturePoolConfig | None = None,
        *,
        seed: int = 0,
        base_dir: str | Path | None = None,
    ) -> None:
        self.config = config or TexturePoolConfig()
        self.seed = int(seed)
        self.base_dir = Path(base_dir).resolve() if base_dir is not None else None
        self._entries: list[TextureEntry] = []
        self._by_pattern: dict[str, list[TextureEntry]] = {}
        self._build()

    def _add(self, entry: TextureEntry) -> None:
        self._entries.append(entry)
        self._by_pattern.setdefault(entry.pattern, []).append(entry)

    def _build(self) -> None:
        rng = np.random.default_rng(self.seed)
        res = self.config.resolution

        for pattern in self.config.procedural_patterns:
            gen = PROCEDURAL_GENERATORS.get(pattern)
            if gen is None:
                available = ", ".join(sorted(PROCEDURAL_GENERATORS))
                raise ValueError(f"Unknown procedural texture pattern {pattern!r}. Available: {available}")
            for variant_idx in range(self.config.variants_per_pattern):
                rgba = gen(res, rng)
                self._add(
                    TextureEntry(
                        name=f"proc_{pattern}_{variant_idx}",
                        pattern=pattern,
                        source="procedural",
                        rgba=np.ascontiguousarray(rgba, dtype=np.uint8),
                    )
                )

        for raw_dir in self.config.external_dirs:
            dir_path = Path(raw_dir)
            if not dir_path.is_absolute() and self.base_dir is not None:
                candidate = self.base_dir / dir_path
                if candidate.exists():
                    dir_path = candidate
            if not dir_path.is_dir():
                raise FileNotFoundError(f"External texture directory not found: {raw_dir!r} (resolved: {dir_path})")
            files = sorted(
                p for p in dir_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            for idx, img_path in enumerate(files):
                with Image.open(img_path) as im:
                    rgba_im = im.convert("RGBA").resize((res, res), Image.Resampling.BILINEAR)
                    rgba = np.ascontiguousarray(np.asarray(rgba_im, dtype=np.uint8))
                self._add(
                    TextureEntry(
                        name=f"ext_{dir_path.name}_{idx}_{img_path.stem}",
                        pattern="external",
                        source=str(img_path),
                        rgba=rgba,
                    )
                )

    def all_entries(self) -> list[TextureEntry]:
        return list(self._entries)

    def entries_for_patterns(self, patterns: Sequence[str] | None = None) -> list[TextureEntry]:
        if not patterns:
            return list(self._entries)
        out: list[TextureEntry] = []
        for pat in patterns:
            out.extend(self._by_pattern.get(pat, ()))
        return out

    def sample(
        self,
        rng: np.random.Generator,
        patterns: Sequence[str] | None = None,
    ) -> TextureEntry | None:
        candidates = self.entries_for_patterns(patterns)
        if not candidates:
            return None
        return candidates[int(rng.integers(0, len(candidates)))]

    def summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {k: len(v) for k, v in self._by_pattern.items()}
        return {
            "total": len(self._entries),
            "resolution": self.config.resolution,
            "by_pattern": counts,
            "external_dirs": list(self.config.external_dirs),
        }
