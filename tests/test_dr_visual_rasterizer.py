"""GPU tests for RasterizerVisualRandomizer."""

from __future__ import annotations

import gc

import genesis as gs
import numpy as np
import pytest
import torch

from hsr_genesis.domain_randomization.config import (
    DirectionalLightDRConfig,
    EntityAppearanceDRConfig,
    LightingDRConfig,
    PointLightDRConfig,
    RangeSpec,
    TexturePoolConfig,
    VisualDRConfig,
)
from hsr_genesis.domain_randomization.textures import TextureLibrary
from hsr_genesis.domain_randomization.visual_rasterizer import RasterizerVisualRandomizer


def _read_rgb(cam) -> np.ndarray:
    rgb = cam.read().rgb
    if isinstance(rgb, torch.Tensor):
        if rgb.ndim == 4:
            rgb = rgb[0]
        return rgb.detach().cpu().numpy().astype(np.uint8).copy()
    arr = np.asarray(rgb, dtype=np.uint8)
    return arr[0].copy() if arr.ndim == 4 else arr.copy()


def _l1(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))


def test_rasterizer_visual_dr_mutates_and_restores() -> None:
    if not getattr(gs, "_initialized", False):
        gs.init(backend=gs.gpu, precision="32", logging_level="warning")

    scene = gs.Scene(
        show_viewer=False,
        sim_options=gs.options.SimOptions(dt=0.02),
        vis_options=gs.options.VisOptions(
            ambient_light=(0.2, 0.2, 0.2),
            background_color=(0.1, 0.15, 0.2),
        ),
        rigid_options=gs.options.RigidOptions(use_gjk_collision=True),
    )
    floor = scene.add_entity(gs.morphs.Plane(), name="floor")
    wall = scene.add_entity(
        gs.morphs.Box(pos=(1.5, 0.0, 0.6), size=(0.05, 2.5, 1.2), fixed=True),
        surface=gs.surfaces.Default(color=(0.8, 0.8, 0.8, 1.0)),
        name="back_wall",
    )
    obj = scene.add_entity(
        gs.morphs.Box(pos=(0.6, 0.0, 0.1), size=(0.2, 0.2, 0.2), fixed=False),
        surface=gs.surfaces.Default(color=(0.9, 0.2, 0.2, 1.0)),
        name="target_object",
    )
    cam = scene.add_sensor(
        gs.sensors.RasterizerCameraOptions(
            res=(128, 96),
            pos=(-0.3, 0.0, 0.7),
            lookat=(0.7, 0.0, 0.25),
            fov=50,
        )
    )
    scene.build()
    for _ in range(3):
        scene.step()

    try:
        baseline = _read_rgb(cam)
    except Exception:
        pytest.skip("rasterizer rendering not available on this platform")
    cfg = VisualDRConfig(
        backend="rasterizer",
        lighting=LightingDRConfig(
            directional=DirectionalLightDRConfig(
                azimuth_deg=RangeSpec.uniform(0.0, 360.0),
                elevation_deg=RangeSpec.uniform(20.0, 80.0),
                intensity=RangeSpec.uniform(1.0, 5.0),
            ),
            point=PointLightDRConfig(enabled=True, intensity=RangeSpec.uniform(0.5, 2.5)),
        ),
        textures=TexturePoolConfig(
            resolution=64,
            procedural_patterns=("checkerboard", "wood", "stripes", "tile"),
            variants_per_pattern=1,
        ),
        objects=(EntityAppearanceDRConfig(target="target_*", texture_probability=0.8),),
        environment=(
            EntityAppearanceDRConfig(target="floor", texture_probability=1.0),
            EntityAppearanceDRConfig(target="back_wall", texture_probability=1.0),
        ),
    )
    lib = TextureLibrary(cfg.textures, seed=1)
    vr = RasterizerVisualRandomizer(
        scene=scene,
        entities={"floor": floor, "back_wall": wall, "target_object": obj},
        cameras=[cam],
        config=cfg,
        texture_library=lib,
    )

    rng = np.random.default_rng(7)
    imgs = []
    for _ in range(3):
        snap = vr.randomize(rng)
        assert snap["backend"] == "rasterizer"
        assert "target_object" in snap["entities"]
        assert "floor" in snap["entities"]
        imgs.append(_read_rgb(cam))

    assert _l1(imgs[0], imgs[1]) > 5.0
    assert _l1(imgs[1], imgs[2]) > 5.0
    assert _l1(baseline, imgs[0]) > 5.0

    vr.restore_nominal()
    restored = _read_rgb(cam)
    assert _l1(baseline, restored) < 5.0

    del scene, cam, vr
    gc.collect()
