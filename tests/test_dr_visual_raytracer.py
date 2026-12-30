"""Raytracer DR configuration, motion history, and optional CUDA integration."""

import importlib.util
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from hsr_genesis.domain_randomization import (
    DomainRandomizationConfig,
    DomainRandomizer,
    MotionBlurDRConfig,
)
from hsr_genesis.domain_randomization.visual_raytracer import _Motion


def test_shutter_config():
    cfg = DomainRandomizationConfig.from_yaml("configs/domain_randomization/raytracer.yaml")
    assert cfg.visual.motion_blur.enabled
    assert DomainRandomizationConfig.from_dict(cfg.to_dict()).to_dict() == cfg.to_dict()
    assert not MotionBlurDRConfig().enabled
    with pytest.raises(ValueError, match="samples"):
        MotionBlurDRConfig(samples=1)


def test_motion_uses_distinct_steps_and_resets():
    calls = []
    rt = SimpleNamespace(
        sim=SimpleNamespace(cur_step_global=3),
        get_transform=lambda matrix: SimpleNamespace(set_motion=lambda *args: calls.append(args)),
        update_scene=lambda force: None,
    )
    motion = _Motion(rt)
    matrix = np.eye(4)
    motion.transform("box", matrix)
    matrix[0, 3] = 2
    rt.sim.cur_step_global = 5
    motion.transform("box", matrix)
    motion.transform("box", matrix)
    assert calls[-1][1:] == (5, 2)
    np.testing.assert_array_equal(calls[-1][0], np.eye(4))
    motion.transform("camera", matrix)
    np.testing.assert_array_equal(calls[-1][0], matrix)
    rt.sim.cur_step_global = 0
    motion.transform("box", matrix)
    np.testing.assert_array_equal(calls[-1][0], matrix)


def test_auto_selects_raytracer_and_checks_native_support(monkeypatch):
    rt = SimpleNamespace(_scene=object(), lights=[], cameras=[], update_scene=lambda force: None)
    scene = SimpleNamespace(visualizer=SimpleNamespace(raytracer=rt, context=object()))
    cfg = DomainRandomizationConfig.from_dict(
        {
            "physics": {"enabled": False},
            "visual": {
                "lighting": {"enabled": False},
                "motion_blur": {"enabled": True, "shutter_steps": 1},
                "trigger": {"mode": "manual"},
            },
        }
    )
    dr = DomainRandomizer(scene=scene, config=cfg)
    assert dr.visual_rasterizer is None
    dr.visual_raytracer.motion.history["a"] = 1
    assert dr.on_reset() == {}
    assert not dr.visual_raytracer.motion.history
    monkeypatch.setitem(sys.modules, "LuisaRenderPy", SimpleNamespace(Camera=object))
    with pytest.raises(RuntimeError, match="shutter.patch"):
        dr.randomize()


@pytest.mark.slow
def test_native_shutter_and_restore(tmp_path):
    if importlib.util.find_spec("LuisaRenderPy") is None:
        pytest.skip("LuisaRenderPy not installed")
    import LuisaRenderPy as luisa
    import torch
    from PIL import Image

    if not torch.cuda.is_available() or not hasattr(luisa.Camera, "set_shutter"):
        pytest.skip("Requires CUDA and the native shutter patch")
    # Isolate Luisa's process-wide renderer from the other Genesis tests.
    subprocess.run(
        [
            sys.executable,
            "examples/domain_randomization/raytracer_motion_blur.py",
            "--output-dir",
            str(tmp_path),
        ],
        check=True,
    )

    def read(name):
        return np.asarray(Image.open(tmp_path / f"{name}.png"), dtype=float)

    moving, stopped = read("moving"), read("stopped")
    # At the trailing edge the moving box partially covers the dark floor.
    assert moving[125:210, 212:245].mean() > stopped[125:210, 212:245].mean() + 10
    assert np.abs(read("camera_stopped") - read("camera_motion")).mean() > 1
    assert np.abs(read("resampled") - read("restored")).mean() > 5
    assert read("restored").mean() > 10
    assert np.abs(read("nominal") - read("restored")).mean() < 3
