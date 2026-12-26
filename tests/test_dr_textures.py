"""Unit tests for seamless procedural and external CC0 texture pool."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from hsr_genesis.domain_randomization.config import DEFAULT_PROCEDURAL_PATTERNS, TexturePoolConfig
from hsr_genesis.domain_randomization.textures import PROCEDURAL_GENERATORS, TextureLibrary


def test_all_procedural_patterns_shape_dtype_variance_and_determinism() -> None:
    cfg = TexturePoolConfig(
        resolution=64,
        procedural_patterns=DEFAULT_PROCEDURAL_PATTERNS,
        variants_per_pattern=2,
    )
    lib1 = TextureLibrary(cfg, seed=123)
    lib2 = TextureLibrary(cfg, seed=123)

    entries1 = lib1.all_entries()
    entries2 = lib2.all_entries()
    assert len(entries1) == len(DEFAULT_PROCEDURAL_PATTERNS) * 2
    assert set(PROCEDURAL_GENERATORS) == set(DEFAULT_PROCEDURAL_PATTERNS)

    for e1, e2 in zip(entries1, entries2):
        assert e1.name == e2.name
        assert e1.rgba.shape == (64, 64, 4)
        assert e1.rgba.dtype == np.uint8
        assert np.all(e1.rgba[..., 3] == 255)
        assert float(np.std(e1.rgba[..., :3])) > 1.0
        assert np.array_equal(e1.rgba, e2.rgba)


def test_periodic_patterns_have_seamless_edges() -> None:
    rng = np.random.default_rng(0)
    # Fourier / integer-period patterns must have smooth wraparound relative to interior gradients.
    for name in ("marble", "noise", "fabric", "brushed_metal", "concrete", "wood"):
        rgba = PROCEDURAL_GENERATORS[name](128, rng)[..., :3].astype(np.float32)
        seam_y = float(np.mean(np.abs(rgba[0] - rgba[-1])))
        seam_x = float(np.mean(np.abs(rgba[:, 0] - rgba[:, -1])))
        interior_y = float(np.mean(np.abs(rgba[1:] - rgba[:-1])))
        interior_x = float(np.mean(np.abs(rgba[:, 1:] - rgba[:, :-1])))
        assert seam_y <= max(3.5 * interior_y, 12.0), f"{name} seam_y={seam_y} vs interior={interior_y}"
        assert seam_x <= max(3.5 * interior_x, 12.0), f"{name} seam_x={seam_x} vs interior={interior_x}"


def test_external_directory_loading_and_filtering(tmp_path) -> None:
    tex_dir = tmp_path / "cc0_textures"
    tex_dir.mkdir()
    Image.fromarray(np.full((32, 32, 3), [200, 50, 50], dtype=np.uint8)).save(tex_dir / "a_red.png")
    Image.fromarray(np.full((48, 24, 3), [40, 180, 70], dtype=np.uint8)).save(tex_dir / "b_green.jpg")
    (tex_dir / "ignore.txt").write_text("not an image", encoding="utf-8")

    cfg = TexturePoolConfig(
        resolution=64,
        procedural_patterns=("checkerboard",),
        variants_per_pattern=1,
        external_dirs=("cc0_textures",),
    )
    lib = TextureLibrary(cfg, seed=0, base_dir=tmp_path)
    ext = lib.entries_for_patterns(["external"])
    assert len(ext) == 2
    assert all(e.rgba.shape == (64, 64, 4) for e in ext)
    assert all(e.source.startswith(str(tex_dir)) for e in ext)

    summary = lib.summary()
    assert summary["total"] == 3
    assert summary["by_pattern"] == {"checkerboard": 1, "external": 2}

    rng = np.random.default_rng(1)
    assert lib.sample(rng, ["checkerboard"]).pattern == "checkerboard"  # type: ignore[union-attr]
    assert lib.sample(rng, ["nonexistent"]) is None

    with pytest.raises(FileNotFoundError):
        TextureLibrary(TexturePoolConfig(external_dirs=(str(tmp_path / "missing"),)))
    with pytest.raises(ValueError):
        TextureLibrary(TexturePoolConfig(procedural_patterns=("unknown_pat",)))
