"""Unified DomainRandomizer orchestrating visual and physics DR.

License: BSD-3-Clause (see ``LICENSE.txt``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .config import DomainRandomizationConfig
from .physics import PhysicsRandomizer
from .textures import TextureLibrary
from .visual_batch_renderer import (
    BatchRendererPoolHandle,
    BatchRendererVisualRandomizer,
    make_batch_vis_lights,
    prepare_batch_renderer,
)
from .visual_raytracer import RaytracerVisualRandomizer
from .visual_rasterizer import RasterizerVisualRandomizer, unwrap_camera_sensor


def _normalize_cameras(cameras: Any) -> list[Any]:
    if cameras is None:
        return []
    if isinstance(cameras, Mapping):
        return [c for c in cameras.values() if c is not None]
    if isinstance(cameras, Sequence) and not isinstance(cameras, (str, bytes)):
        return [c for c in cameras if c is not None]
    return [cameras]


def _load_config(config: DomainRandomizationConfig | str | Path) -> DomainRandomizationConfig:
    if isinstance(config, DomainRandomizationConfig):
        return config
    return DomainRandomizationConfig.from_yaml(config)


class DomainRandomizer:
    """High-level facade coordinating camera visual DR and physics DR."""

    @staticmethod
    def prepare_scene(
        config: DomainRandomizationConfig | str | Path,
        *,
        texture_library: TextureLibrary | None = None,
    ) -> BatchRendererPoolHandle:
        """Return a context manager to install before ``scene.build()`` when using BatchRenderer."""
        cfg = _load_config(config)
        if not cfg.visual.enabled or cfg.visual.backend in ("rasterizer", "raytracer"):
            return BatchRendererPoolHandle(noop=True)
        lib = texture_library or TextureLibrary(
            cfg.visual.textures, seed=cfg.seed, base_dir=cfg.config_dir
        )
        return prepare_batch_renderer(cfg.visual, lib)

    @staticmethod
    def vis_lights(config: DomainRandomizationConfig | str | Path) -> list[Any]:
        """Return ``gs.options.vis`` light objects compatible with ``BatchRenderer`` DR."""
        cfg = _load_config(config)
        return make_batch_vis_lights(cfg.visual)

    def __init__(
        self,
        *,
        scene: Any,
        config: DomainRandomizationConfig | str | Path,
        hsr: Any | None = None,
        entities: Mapping[str, Any] | None = None,
        cameras: Any = None,
        seed: int | None = None,
        texture_library: TextureLibrary | None = None,
    ) -> None:
        self.scene = scene
        self.config = _load_config(config)
        self.hsr = hsr
        self.entities = dict(entities) if entities else {}
        self.cameras = _normalize_cameras(cameras)
        effective_seed = self.config.seed if seed is None else int(seed)
        self.seed = effective_seed
        self._rng = np.random.default_rng(effective_seed)
        self._last_state: dict[str, Any] = {}

        self.texture_library = texture_library or TextureLibrary(
            self.config.visual.textures,
            seed=effective_seed,
            base_dir=self.config.config_dir,
        )

        self.visual_raytracer: RaytracerVisualRandomizer | None = None
        self.visual_rasterizer: RasterizerVisualRandomizer | None = None
        self.visual_batch_renderer: BatchRendererVisualRandomizer | None = None
        self.physics: PhysicsRandomizer | None = None

        if self.config.visual.enabled:
            cam_types = {unwrap_camera_sensor(c).__class__.__name__ for c in self.cameras}
            backend = self.config.visual.backend
            want_ray = backend == "raytracer" or (
                backend == "auto" and (
                    "RaytracerCameraSensor" in cam_types
                    or (getattr(getattr(scene, "visualizer", None), "raytracer", None) is not None
                        and not cam_types.intersection({"RasterizerCameraSensor", "BatchRendererCameraSensor"}))
                )
            )
            if want_ray:
                self.visual_raytracer = RaytracerVisualRandomizer(
                    scene=scene, entities=self.entities, cameras=self.cameras,
                    config=self.config.visual, texture_library=self.texture_library,
                )
            want_rast = backend == "rasterizer" or (
                backend == "auto"
                and (
                    "RasterizerCameraSensor" in cam_types
                    or (
                        not want_ray and "BatchRendererCameraSensor" not in cam_types
                        and getattr(getattr(scene, "visualizer", None), "context", None) is not None
                    )
                )
            )
            want_batch = backend == "batch_renderer" or (
                backend == "auto" and "BatchRendererCameraSensor" in cam_types
            )
            if want_rast:
                self.visual_rasterizer = RasterizerVisualRandomizer(
                    scene=scene,
                    entities=self.entities,
                    cameras=self.cameras,
                    config=self.config.visual,
                    texture_library=self.texture_library,
                )
            if want_batch:
                self.visual_batch_renderer = BatchRendererVisualRandomizer(
                    scene=scene,
                    entities=self.entities,
                    cameras=self.cameras,
                    config=self.config.visual,
                    texture_library=self.texture_library,
                )

        if self.config.physics.enabled:
            self.physics = PhysicsRandomizer(
                scene=scene,
                hsr=hsr,
                entities=self.entities,
                config=self.config.physics,
            )

    @property
    def last_state(self) -> dict[str, Any]:
        """Most recent applied randomization parameters snapshot."""
        return self._last_state

    def randomize(
        self,
        *,
        envs_idx: Any = None,
        visual: bool = True,
        physics: bool = True,
    ) -> dict[str, Any]:
        """Force-apply visual and/or physics DR regardless of trigger mode."""
        snapshot: dict[str, Any] = {}
        if visual and self.config.visual.enabled:
            vis_out: dict[str, Any] = {}
            if self.visual_raytracer is not None:
                vis_out["raytracer"] = self.visual_raytracer.randomize(self._rng)
            if self.visual_rasterizer is not None:
                vis_out["rasterizer"] = self.visual_rasterizer.randomize(self._rng)
            if self.visual_batch_renderer is not None:
                vis_out["batch_renderer"] = self.visual_batch_renderer.randomize(
                    self._rng, envs_idx=envs_idx
                )
            if vis_out:
                snapshot["visual"] = vis_out
        if physics and self.config.physics.enabled and self.physics is not None:
            snapshot["physics"] = self.physics.randomize(self._rng, envs_idx=envs_idx)
        if snapshot:
            self._last_state = snapshot
        return snapshot

    def on_reset(self, *, envs_idx: Any = None) -> dict[str, Any]:
        """Apply DR blocks whose trigger fires on episode reset."""
        if self.visual_raytracer is not None:
            self.visual_raytracer.clear_history()
        vis_fire = self.config.visual.enabled and self.config.visual.trigger.should_trigger(
            "reset", 0, self._rng
        )
        phy_fire = self.config.physics.enabled and self.config.physics.trigger.should_trigger(
            "reset", 0, self._rng
        )
        return self.randomize(envs_idx=envs_idx, visual=vis_fire, physics=phy_fire)

    def on_step(self, step: int, *, envs_idx: Any = None) -> dict[str, Any]:
        """Apply DR blocks whose trigger fires at simulation ``step``."""
        vis_fire = self.config.visual.enabled and self.config.visual.trigger.should_trigger(
            "step", int(step), self._rng
        )
        phy_fire = self.config.physics.enabled and self.config.physics.trigger.should_trigger(
            "step", int(step), self._rng
        )
        return self.randomize(envs_idx=envs_idx, visual=vis_fire, physics=phy_fire)

    def restore_nominal(self, *, envs_idx: Any = None) -> None:
        """Restore both visual and physics parameters to nominal build-time values."""
        if self.visual_raytracer is not None:
            self.visual_raytracer.restore_nominal()
        if self.visual_rasterizer is not None:
            self.visual_rasterizer.restore_nominal()
        if self.visual_batch_renderer is not None:
            self.visual_batch_renderer.restore_nominal(envs_idx=envs_idx)
        if self.physics is not None:
            self.physics.restore_nominal(envs_idx=envs_idx)
