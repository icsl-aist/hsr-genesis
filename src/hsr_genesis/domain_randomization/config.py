"""Configuration schema, distributions, and trigger rules for HSR domain randomization.

License: BSD-3-Clause (see ``LICENSE.txt``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import yaml

DistributionType = Literal["uniform", "log_uniform", "normal", "choice", "constant"]
TriggerMode = Literal["on_reset", "every_n_steps", "manual"]
VisualBackend = Literal["auto", "rasterizer", "batch_renderer", "raytracer"]

DEFAULT_PROCEDURAL_PATTERNS: tuple[str, ...] = (
    "checkerboard",
    "wood",
    "stripes",
    "tile",
    "marble",
    "noise",
    "fabric",
    "brushed_metal",
    "concrete",
)


def _as_optional_float(val: Any, name: str) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return f


@dataclass(frozen=True)
class RangeSpec:
    """Sampling specification for a scalar domain randomization parameter."""

    distribution: DistributionType = "uniform"
    low: float | None = None
    high: float | None = None
    mean: float | None = None
    std: float | None = None
    clip_low: float | None = None
    clip_high: float | None = None
    choices: tuple[Any, ...] | None = None
    value: Any = None

    def __post_init__(self) -> None:
        dist = str(self.distribution).lower().strip()
        if dist not in ("uniform", "log_uniform", "normal", "choice", "constant"):
            raise ValueError(f"Unsupported distribution: {self.distribution!r}")
        object.__setattr__(self, "distribution", dist)

        if dist == "uniform":
            if self.low is None or self.high is None:
                raise ValueError("uniform distribution requires 'low' and 'high'")
            low = _as_optional_float(self.low, "low")
            high = _as_optional_float(self.high, "high")
            assert low is not None and high is not None
            if low > high:
                raise ValueError(f"uniform requires low <= high, got low={low}, high={high}")
            object.__setattr__(self, "low", low)
            object.__setattr__(self, "high", high)
        elif dist == "log_uniform":
            if self.low is None or self.high is None:
                raise ValueError("log_uniform distribution requires 'low' and 'high'")
            low = _as_optional_float(self.low, "low")
            high = _as_optional_float(self.high, "high")
            assert low is not None and high is not None
            if low <= 0.0 or low > high:
                raise ValueError(
                    f"log_uniform requires 0 < low <= high, got low={low}, high={high}"
                )
            object.__setattr__(self, "low", low)
            object.__setattr__(self, "high", high)
        elif dist == "normal":
            if self.mean is None or self.std is None:
                raise ValueError("normal distribution requires 'mean' and 'std'")
            mean = _as_optional_float(self.mean, "mean")
            std = _as_optional_float(self.std, "std")
            assert mean is not None and std is not None
            if std < 0.0:
                raise ValueError(f"normal requires std >= 0, got std={std}")
            clip_low = _as_optional_float(self.clip_low, "clip_low")
            clip_high = _as_optional_float(self.clip_high, "clip_high")
            if clip_low is not None and clip_high is not None and clip_low > clip_high:
                raise ValueError(
                    f"normal requires clip_low <= clip_high, got {clip_low} > {clip_high}"
                )
            object.__setattr__(self, "mean", mean)
            object.__setattr__(self, "std", std)
            object.__setattr__(self, "clip_low", clip_low)
            object.__setattr__(self, "clip_high", clip_high)
        elif dist == "choice":
            if self.choices is None or len(self.choices) == 0:
                raise ValueError("choice distribution requires non-empty 'choices'")
            object.__setattr__(self, "choices", tuple(self.choices))
        elif dist == "constant":
            if self.value is None:
                raise ValueError("constant distribution requires 'value'")

    @classmethod
    def uniform(cls, low: float, high: float) -> "RangeSpec":
        return cls(distribution="uniform", low=float(low), high=float(high))

    @classmethod
    def from_raw(cls, raw: Any) -> "RangeSpec":
        if isinstance(raw, RangeSpec):
            return raw
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            return cls(distribution="constant", value=float(raw))
        if isinstance(raw, (list, tuple)):
            if len(raw) != 2:
                raise ValueError(
                    f"Sequence shorthand for RangeSpec must have length 2 ([low, high]), got {raw!r}"
                )
            return cls(distribution="uniform", low=float(raw[0]), high=float(raw[1]))
        if isinstance(raw, Mapping):
            data = dict(raw)
            dist = str(data.get("distribution", "")).lower().strip()
            if not dist:
                if "low" in data and "high" in data:
                    dist = "uniform"
                elif "mean" in data and "std" in data:
                    dist = "normal"
                elif "choices" in data:
                    dist = "choice"
                elif "value" in data:
                    dist = "constant"
                else:
                    raise ValueError(f"Cannot infer RangeSpec distribution from {raw!r}")
            choices = data.get("choices")
            return cls(
                distribution=dist,  # type: ignore[arg-type]
                low=data.get("low"),
                high=data.get("high"),
                mean=data.get("mean"),
                std=data.get("std"),
                clip_low=data.get("clip_low"),
                clip_high=data.get("clip_high"),
                choices=tuple(choices) if choices is not None else None,
                value=data.get("value"),
            )
        raise ValueError(f"Unsupported RangeSpec value: {raw!r}")

    def sample(self, rng: np.random.Generator, shape: tuple[int, ...] = ()) -> np.ndarray:
        if self.distribution == "uniform":
            assert self.low is not None and self.high is not None
            out = rng.uniform(self.low, self.high, size=shape if shape else None)
            return np.asarray(out, dtype=np.float64)
        if self.distribution == "log_uniform":
            assert self.low is not None and self.high is not None
            log_val = rng.uniform(math.log(self.low), math.log(self.high), size=shape if shape else None)
            return np.asarray(np.exp(log_val), dtype=np.float64)
        if self.distribution == "normal":
            assert self.mean is not None and self.std is not None
            out = rng.normal(self.mean, self.std, size=shape if shape else None)
            arr = np.asarray(out, dtype=np.float64)
            if self.clip_low is not None or self.clip_high is not None:
                arr = np.clip(arr, self.clip_low, self.clip_high)
            return arr
        if self.distribution == "choice":
            assert self.choices is not None
            size = shape if shape else None
            idx = rng.integers(0, len(self.choices), size=size)
            if not shape:
                return np.asarray(self.choices[int(idx)])
            flat_idx = np.asarray(idx).reshape(-1)
            selected = [self.choices[int(i)] for i in flat_idx]
            return np.asarray(selected).reshape(shape)
        # constant
        if not shape:
            return np.asarray(self.value, dtype=np.float64 if isinstance(self.value, (int, float)) else None)
        return np.full(shape, self.value)

    def to_dict(self) -> dict[str, Any]:
        if self.distribution == "uniform":
            return {"distribution": "uniform", "low": self.low, "high": self.high}
        if self.distribution == "log_uniform":
            return {"distribution": "log_uniform", "low": self.low, "high": self.high}
        if self.distribution == "normal":
            out: dict[str, Any] = {"distribution": "normal", "mean": self.mean, "std": self.std}
            if self.clip_low is not None:
                out["clip_low"] = self.clip_low
            if self.clip_high is not None:
                out["clip_high"] = self.clip_high
            return out
        if self.distribution == "choice":
            assert self.choices is not None
            return {"distribution": "choice", "choices": list(self.choices)}
        return {"distribution": "constant", "value": self.value}


def _parse_optional_range(raw: Any) -> RangeSpec | None:
    if raw is None:
        return None
    return RangeSpec.from_raw(raw)


def _parse_vec3_range(raw: Any, default: tuple[RangeSpec, RangeSpec, RangeSpec]) -> tuple[RangeSpec, RangeSpec, RangeSpec]:
    if raw is None:
        return default
    if not isinstance(raw, Sequence) or len(raw) != 3:
        raise ValueError(f"Expected 3-element sequence of RangeSpec values, got {raw!r}")
    return (
        RangeSpec.from_raw(raw[0]),
        RangeSpec.from_raw(raw[1]),
        RangeSpec.from_raw(raw[2]),
    )


def _parse_optional_vec3_range(raw: Any) -> tuple[RangeSpec, RangeSpec, RangeSpec] | None:
    if raw is None:
        return None
    if not isinstance(raw, Sequence) or len(raw) != 3:
        raise ValueError(f"Expected 3-element sequence of RangeSpec values, got {raw!r}")
    return (
        RangeSpec.from_raw(raw[0]),
        RangeSpec.from_raw(raw[1]),
        RangeSpec.from_raw(raw[2]),
    )


def _vec3_to_list(v: tuple[RangeSpec, RangeSpec, RangeSpec] | None) -> list[dict[str, Any]] | None:
    if v is None:
        return None
    return [x.to_dict() for x in v]


@dataclass(frozen=True)
class TriggerConfig:
    """When and how often a randomization block should fire."""

    mode: TriggerMode = "on_reset"
    interval_steps: int = 1
    probability: float = 1.0
    enabled: bool = True

    def __post_init__(self) -> None:
        mode = str(self.mode).lower().strip()
        if mode not in ("on_reset", "every_n_steps", "manual"):
            raise ValueError(f"Unsupported trigger mode: {self.mode!r}")
        interval = int(self.interval_steps)
        if interval < 1:
            raise ValueError(f"interval_steps must be >= 1, got {interval}")
        prob = float(self.probability)
        if not (0.0 <= prob <= 1.0):
            raise ValueError(f"probability must be in [0, 1], got {prob}")
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "interval_steps", interval)
        object.__setattr__(self, "probability", prob)
        object.__setattr__(self, "enabled", bool(self.enabled))

    @classmethod
    def from_raw(cls, raw: Any) -> "TriggerConfig":
        if raw is None:
            return cls()
        if isinstance(raw, TriggerConfig):
            return raw
        if not isinstance(raw, Mapping):
            raise ValueError(f"TriggerConfig expects mapping, got {raw!r}")
        return cls(
            mode=raw.get("mode", "on_reset"),
            interval_steps=raw.get("interval_steps", 1),
            probability=raw.get("probability", 1.0),
            enabled=raw.get("enabled", True),
        )

    def should_trigger(
        self,
        event: Literal["reset", "step", "manual"],
        step: int,
        rng: np.random.Generator,
        *,
        respect_probability: bool = False,
    ) -> bool:
        if not self.enabled:
            return False
        if event == "manual":
            if respect_probability and self.probability < 1.0:
                return bool(rng.random() <= self.probability)
            return True
        if event == "reset":
            return self.mode == "on_reset" and bool(rng.random() <= self.probability)
        if event == "step":
            return (
                self.mode == "every_n_steps"
                and step > 0
                and (step % self.interval_steps == 0)
                and bool(rng.random() <= self.probability)
            )
        raise ValueError(f"Unknown trigger event: {event!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "interval_steps": self.interval_steps,
            "probability": self.probability,
            "enabled": self.enabled,
        }


# ---------------------------------------------------------------------------
# Visual DR configuration
# ---------------------------------------------------------------------------

def _default_dir_color() -> tuple[RangeSpec, RangeSpec, RangeSpec]:
    return (
        RangeSpec.uniform(0.75, 1.0),
        RangeSpec.uniform(0.75, 1.0),
        RangeSpec.uniform(0.75, 1.0),
    )


def _default_point_color() -> tuple[RangeSpec, RangeSpec, RangeSpec]:
    return (
        RangeSpec.uniform(0.6, 1.0),
        RangeSpec.uniform(0.6, 1.0),
        RangeSpec.uniform(0.6, 1.0),
    )


def _default_ambient_color() -> tuple[RangeSpec, RangeSpec, RangeSpec]:
    return (
        RangeSpec.uniform(0.08, 0.35),
        RangeSpec.uniform(0.08, 0.35),
        RangeSpec.uniform(0.08, 0.35),
    )


def _default_bg_color() -> tuple[RangeSpec, RangeSpec, RangeSpec]:
    return (
        RangeSpec.uniform(0.04, 0.85),
        RangeSpec.uniform(0.04, 0.85),
        RangeSpec.uniform(0.04, 0.85),
    )


def _default_entity_color() -> tuple[RangeSpec, RangeSpec, RangeSpec]:
    return (
        RangeSpec.uniform(0.15, 1.0),
        RangeSpec.uniform(0.15, 1.0),
        RangeSpec.uniform(0.15, 1.0),
    )


@dataclass(frozen=True)
class DirectionalLightDRConfig:
    enabled: bool = True
    azimuth_deg: RangeSpec = field(default_factory=lambda: RangeSpec.uniform(0.0, 360.0))
    elevation_deg: RangeSpec = field(default_factory=lambda: RangeSpec.uniform(25.0, 85.0))
    intensity: RangeSpec = field(default_factory=lambda: RangeSpec.uniform(1.0, 5.0))
    color_rgb: tuple[RangeSpec, RangeSpec, RangeSpec] = field(default_factory=_default_dir_color)

    @classmethod
    def from_raw(cls, raw: Any) -> "DirectionalLightDRConfig":
        if raw is None:
            return cls()
        if isinstance(raw, DirectionalLightDRConfig):
            return raw
        d = dict(raw)
        return cls(
            enabled=bool(d.get("enabled", True)),
            azimuth_deg=RangeSpec.from_raw(d["azimuth_deg"]) if "azimuth_deg" in d else RangeSpec.uniform(0.0, 360.0),
            elevation_deg=RangeSpec.from_raw(d["elevation_deg"]) if "elevation_deg" in d else RangeSpec.uniform(25.0, 85.0),
            intensity=RangeSpec.from_raw(d["intensity"]) if "intensity" in d else RangeSpec.uniform(1.0, 5.0),
            color_rgb=_parse_vec3_range(d.get("color_rgb"), _default_dir_color()),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "azimuth_deg": self.azimuth_deg.to_dict(),
            "elevation_deg": self.elevation_deg.to_dict(),
            "intensity": self.intensity.to_dict(),
            "color_rgb": _vec3_to_list(self.color_rgb),
        }


@dataclass(frozen=True)
class PointLightDRConfig:
    enabled: bool = False
    pos_x: RangeSpec = field(default_factory=lambda: RangeSpec.uniform(-1.5, 1.5))
    pos_y: RangeSpec = field(default_factory=lambda: RangeSpec.uniform(-1.5, 1.5))
    pos_z: RangeSpec = field(default_factory=lambda: RangeSpec.uniform(0.8, 2.5))
    intensity: RangeSpec = field(default_factory=lambda: RangeSpec.uniform(0.0, 2.5))
    color_rgb: tuple[RangeSpec, RangeSpec, RangeSpec] = field(default_factory=_default_point_color)

    @classmethod
    def from_raw(cls, raw: Any) -> "PointLightDRConfig":
        if raw is None:
            return cls()
        if isinstance(raw, PointLightDRConfig):
            return raw
        d = dict(raw)
        return cls(
            enabled=bool(d.get("enabled", False)),
            pos_x=RangeSpec.from_raw(d["pos_x"]) if "pos_x" in d else RangeSpec.uniform(-1.5, 1.5),
            pos_y=RangeSpec.from_raw(d["pos_y"]) if "pos_y" in d else RangeSpec.uniform(-1.5, 1.5),
            pos_z=RangeSpec.from_raw(d["pos_z"]) if "pos_z" in d else RangeSpec.uniform(0.8, 2.5),
            intensity=RangeSpec.from_raw(d["intensity"]) if "intensity" in d else RangeSpec.uniform(0.0, 2.5),
            color_rgb=_parse_vec3_range(d.get("color_rgb"), _default_point_color()),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "pos_x": self.pos_x.to_dict(),
            "pos_y": self.pos_y.to_dict(),
            "pos_z": self.pos_z.to_dict(),
            "intensity": self.intensity.to_dict(),
            "color_rgb": _vec3_to_list(self.color_rgb),
        }


@dataclass(frozen=True)
class LightingDRConfig:
    enabled: bool = True
    trigger: TriggerConfig = field(default_factory=TriggerConfig)
    directional: DirectionalLightDRConfig = field(default_factory=DirectionalLightDRConfig)
    point: PointLightDRConfig = field(default_factory=PointLightDRConfig)
    ambient_rgb: tuple[RangeSpec, RangeSpec, RangeSpec] = field(default_factory=_default_ambient_color)
    background_rgb: tuple[RangeSpec, RangeSpec, RangeSpec] = field(default_factory=_default_bg_color)

    @classmethod
    def from_raw(cls, raw: Any) -> "LightingDRConfig":
        if raw is None:
            return cls()
        if isinstance(raw, LightingDRConfig):
            return raw
        d = dict(raw)
        return cls(
            enabled=bool(d.get("enabled", True)),
            trigger=TriggerConfig.from_raw(d.get("trigger")),
            directional=DirectionalLightDRConfig.from_raw(d.get("directional")),
            point=PointLightDRConfig.from_raw(d.get("point")),
            ambient_rgb=_parse_vec3_range(d.get("ambient_rgb"), _default_ambient_color()),
            background_rgb=_parse_vec3_range(d.get("background_rgb"), _default_bg_color()),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "trigger": self.trigger.to_dict(),
            "directional": self.directional.to_dict(),
            "point": self.point.to_dict(),
            "ambient_rgb": _vec3_to_list(self.ambient_rgb),
            "background_rgb": _vec3_to_list(self.background_rgb),
        }


@dataclass(frozen=True)
class TexturePoolConfig:
    resolution: int = 256
    procedural_patterns: tuple[str, ...] = DEFAULT_PROCEDURAL_PATTERNS
    variants_per_pattern: int = 2
    external_dirs: tuple[str, ...] = ()
    solid_color_pool_size: int = 16

    def __post_init__(self) -> None:
        res = int(self.resolution)
        if res < 8:
            raise ValueError(f"texture resolution must be >= 8, got {res}")
        variants = int(self.variants_per_pattern)
        if variants < 0:
            raise ValueError(f"variants_per_pattern must be >= 0, got {variants}")
        solid_n = int(self.solid_color_pool_size)
        if solid_n < 0:
            raise ValueError(f"solid_color_pool_size must be >= 0, got {solid_n}")
        object.__setattr__(self, "resolution", res)
        object.__setattr__(self, "procedural_patterns", tuple(str(p) for p in self.procedural_patterns))
        object.__setattr__(self, "variants_per_pattern", variants)
        object.__setattr__(self, "external_dirs", tuple(str(p) for p in self.external_dirs))
        object.__setattr__(self, "solid_color_pool_size", solid_n)

    @classmethod
    def from_raw(cls, raw: Any) -> "TexturePoolConfig":
        if raw is None:
            return cls()
        if isinstance(raw, TexturePoolConfig):
            return raw
        d = dict(raw)
        return cls(
            resolution=d.get("resolution", 256),
            procedural_patterns=tuple(d.get("procedural_patterns", DEFAULT_PROCEDURAL_PATTERNS)),
            variants_per_pattern=d.get("variants_per_pattern", 2),
            external_dirs=tuple(d.get("external_dirs", ())),
            solid_color_pool_size=d.get("solid_color_pool_size", 16),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "resolution": self.resolution,
            "procedural_patterns": list(self.procedural_patterns),
            "variants_per_pattern": self.variants_per_pattern,
            "external_dirs": list(self.external_dirs),
            "solid_color_pool_size": self.solid_color_pool_size,
        }


@dataclass(frozen=True)
class EntityAppearanceDRConfig:
    target: str
    enabled: bool = True
    color_rgb: tuple[RangeSpec, RangeSpec, RangeSpec] = field(default_factory=_default_entity_color)
    roughness: RangeSpec = field(default_factory=lambda: RangeSpec.uniform(0.1, 0.95))
    metallic: RangeSpec = field(default_factory=lambda: RangeSpec.uniform(0.0, 0.8))
    texture_probability: float = 0.7
    texture_patterns: tuple[str, ...] = ()
    uv_scale: float = 1.0

    def __post_init__(self) -> None:
        if not self.target or not str(self.target).strip():
            raise ValueError("EntityAppearanceDRConfig.target must be non-empty")
        prob = float(self.texture_probability)
        if not (0.0 <= prob <= 1.0):
            raise ValueError(f"texture_probability must be in [0, 1], got {prob}")
        uv = float(self.uv_scale)
        if not math.isfinite(uv) or uv <= 0.0:
            raise ValueError(f"uv_scale must be finite and > 0, got {uv}")
        object.__setattr__(self, "target", str(self.target))
        object.__setattr__(self, "texture_probability", prob)
        object.__setattr__(self, "texture_patterns", tuple(str(p) for p in self.texture_patterns))
        object.__setattr__(self, "uv_scale", uv)

    @classmethod
    def from_raw(cls, raw: Any) -> "EntityAppearanceDRConfig":
        if isinstance(raw, EntityAppearanceDRConfig):
            return raw
        d = dict(raw)
        if "target" not in d:
            raise ValueError(f"EntityAppearanceDRConfig missing required 'target': {raw!r}")
        return cls(
            target=d["target"],
            enabled=bool(d.get("enabled", True)),
            color_rgb=_parse_vec3_range(d.get("color_rgb"), _default_entity_color()),
            roughness=RangeSpec.from_raw(d["roughness"]) if "roughness" in d else RangeSpec.uniform(0.1, 0.95),
            metallic=RangeSpec.from_raw(d["metallic"]) if "metallic" in d else RangeSpec.uniform(0.0, 0.8),
            texture_probability=d.get("texture_probability", 0.7),
            texture_patterns=tuple(d.get("texture_patterns", ())),
            uv_scale=d.get("uv_scale", 1.0),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "enabled": self.enabled,
            "color_rgb": _vec3_to_list(self.color_rgb),
            "roughness": self.roughness.to_dict(),
            "metallic": self.metallic.to_dict(),
            "texture_probability": self.texture_probability,
            "texture_patterns": list(self.texture_patterns),
            "uv_scale": self.uv_scale,
        }


@dataclass(frozen=True)
class MotionBlurDRConfig:
    """Native shutter duration in simulation steps and temporal samples per exposure."""

    enabled: bool = False
    shutter_steps: RangeSpec = field(default_factory=lambda: RangeSpec.uniform(0.2, 1.0))
    samples: int = 8

    def __post_init__(self) -> None:
        if type(self.samples) is not int or self.samples < 2:
            raise ValueError("motion_blur.samples must be an integer >= 2")

    @classmethod
    def from_raw(cls, raw: Any) -> "MotionBlurDRConfig":
        if raw is None:
            return cls()
        if isinstance(raw, cls):
            return raw
        return cls(
            enabled=bool(raw.get("enabled", False)),
            shutter_steps=RangeSpec.from_raw(raw.get("shutter_steps", [0.2, 1.0])),
            samples=raw.get("samples", 8),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"enabled": self.enabled, "shutter_steps": self.shutter_steps.to_dict(), "samples": self.samples}


@dataclass(frozen=True)
class VisualDRConfig:
    enabled: bool = True
    trigger: TriggerConfig = field(default_factory=TriggerConfig)
    backend: VisualBackend = "auto"
    lighting: LightingDRConfig = field(default_factory=LightingDRConfig)
    textures: TexturePoolConfig = field(default_factory=TexturePoolConfig)
    objects: tuple[EntityAppearanceDRConfig, ...] = ()
    environment: tuple[EntityAppearanceDRConfig, ...] = ()
    motion_blur: MotionBlurDRConfig = field(default_factory=MotionBlurDRConfig)

    def __post_init__(self) -> None:
        backend = str(self.backend).lower().strip()
        if backend not in ("auto", "rasterizer", "batch_renderer", "raytracer"):
            raise ValueError(f"Unsupported visual backend: {self.backend!r}")
        object.__setattr__(self, "backend", backend)
        object.__setattr__(self, "objects", tuple(self.objects))
        object.__setattr__(self, "environment", tuple(self.environment))

    @classmethod
    def from_raw(cls, raw: Any) -> "VisualDRConfig":
        if raw is None:
            return cls()
        if isinstance(raw, VisualDRConfig):
            return raw
        d = dict(raw)
        return cls(
            enabled=bool(d.get("enabled", True)),
            trigger=TriggerConfig.from_raw(d.get("trigger")),
            backend=d.get("backend", "auto"),
            motion_blur=MotionBlurDRConfig.from_raw(d.get("motion_blur")),
            lighting=LightingDRConfig.from_raw(d.get("lighting")),
            textures=TexturePoolConfig.from_raw(d.get("textures")),
            objects=tuple(EntityAppearanceDRConfig.from_raw(x) for x in d.get("objects", ())),
            environment=tuple(EntityAppearanceDRConfig.from_raw(x) for x in d.get("environment", ())),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "trigger": self.trigger.to_dict(),
            "backend": self.backend,
            "lighting": self.lighting.to_dict(),
            "motion_blur": self.motion_blur.to_dict(),
            "textures": self.textures.to_dict(),
            "objects": [o.to_dict() for o in self.objects],
            "environment": [e.to_dict() for e in self.environment],
        }


# ---------------------------------------------------------------------------
# Physics DR configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GraspObjectPhysicsDRConfig:
    target: str = "target_object"
    enabled: bool = True
    mass: RangeSpec | None = None
    mass_scale: RangeSpec | None = None
    com_offset_xyz: tuple[RangeSpec, RangeSpec, RangeSpec] | None = None
    friction_ratio: RangeSpec | None = None
    couple_gripper_friction: bool = True
    strict_com: bool = False
    pos_jitter_xyz: tuple[RangeSpec, RangeSpec, RangeSpec] | None = None
    yaw_jitter_rad: RangeSpec | None = None

    def __post_init__(self) -> None:
        if not self.target or not str(self.target).strip():
            raise ValueError("GraspObjectPhysicsDRConfig.target must be non-empty")
        if self.mass is not None and self.mass_scale is not None:
            raise ValueError("Specify either 'mass' or 'mass_scale', not both")
        object.__setattr__(self, "target", str(self.target))

    @classmethod
    def from_raw(cls, raw: Any) -> "GraspObjectPhysicsDRConfig":
        if isinstance(raw, GraspObjectPhysicsDRConfig):
            return raw
        d = dict(raw)
        return cls(
            target=d.get("target", "target_object"),
            enabled=bool(d.get("enabled", True)),
            mass=_parse_optional_range(d.get("mass")),
            mass_scale=_parse_optional_range(d.get("mass_scale")),
            com_offset_xyz=_parse_optional_vec3_range(d.get("com_offset_xyz")),
            friction_ratio=_parse_optional_range(d.get("friction_ratio")),
            couple_gripper_friction=bool(d.get("couple_gripper_friction", True)),
            strict_com=bool(d.get("strict_com", False)),
            pos_jitter_xyz=_parse_optional_vec3_range(d.get("pos_jitter_xyz")),
            yaw_jitter_rad=_parse_optional_range(d.get("yaw_jitter_rad")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "enabled": self.enabled,
            "mass": self.mass.to_dict() if self.mass is not None else None,
            "mass_scale": self.mass_scale.to_dict() if self.mass_scale is not None else None,
            "com_offset_xyz": _vec3_to_list(self.com_offset_xyz),
            "friction_ratio": self.friction_ratio.to_dict() if self.friction_ratio is not None else None,
            "couple_gripper_friction": self.couple_gripper_friction,
            "strict_com": self.strict_com,
            "pos_jitter_xyz": _vec3_to_list(self.pos_jitter_xyz),
            "yaw_jitter_rad": self.yaw_jitter_rad.to_dict() if self.yaw_jitter_rad is not None else None,
        }


@dataclass(frozen=True)
class JointGroupDRConfig:
    enabled: bool = False
    joints: tuple[str, ...] = ()
    kp_scale: RangeSpec | None = None
    kv_scale: RangeSpec | None = None
    damping: RangeSpec | None = None
    frictionloss: RangeSpec | None = None
    armature: RangeSpec | None = None
    force_limit_scale: RangeSpec | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "joints", tuple(str(j) for j in self.joints))

    @classmethod
    def from_raw(cls, raw: Any) -> "JointGroupDRConfig":
        if raw is None:
            return cls()
        if isinstance(raw, JointGroupDRConfig):
            return raw
        d = dict(raw)
        return cls(
            enabled=bool(d.get("enabled", False)),
            joints=tuple(d.get("joints", ())),
            kp_scale=_parse_optional_range(d.get("kp_scale")),
            kv_scale=_parse_optional_range(d.get("kv_scale")),
            damping=_parse_optional_range(d.get("damping")),
            frictionloss=_parse_optional_range(d.get("frictionloss")),
            armature=_parse_optional_range(d.get("armature")),
            force_limit_scale=_parse_optional_range(d.get("force_limit_scale")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "joints": list(self.joints),
            "kp_scale": self.kp_scale.to_dict() if self.kp_scale is not None else None,
            "kv_scale": self.kv_scale.to_dict() if self.kv_scale is not None else None,
            "damping": self.damping.to_dict() if self.damping is not None else None,
            "frictionloss": self.frictionloss.to_dict() if self.frictionloss is not None else None,
            "armature": self.armature.to_dict() if self.armature is not None else None,
            "force_limit_scale": self.force_limit_scale.to_dict() if self.force_limit_scale is not None else None,
        }


@dataclass(frozen=True)
class GraspRobotPhysicsDRConfig:
    enabled: bool = True
    finger_friction_ratio: RangeSpec | None = None
    arm_joints: JointGroupDRConfig = field(default_factory=JointGroupDRConfig)
    gripper_motor: JointGroupDRConfig = field(default_factory=JointGroupDRConfig)
    gripper_springs: JointGroupDRConfig = field(default_factory=JointGroupDRConfig)

    @classmethod
    def from_raw(cls, raw: Any) -> "GraspRobotPhysicsDRConfig":
        if raw is None:
            return cls()
        if isinstance(raw, GraspRobotPhysicsDRConfig):
            return raw
        d = dict(raw)
        return cls(
            enabled=bool(d.get("enabled", True)),
            finger_friction_ratio=_parse_optional_range(d.get("finger_friction_ratio")),
            arm_joints=JointGroupDRConfig.from_raw(d.get("arm_joints")),
            gripper_motor=JointGroupDRConfig.from_raw(d.get("gripper_motor")),
            gripper_springs=JointGroupDRConfig.from_raw(d.get("gripper_springs")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "finger_friction_ratio": (
                self.finger_friction_ratio.to_dict() if self.finger_friction_ratio is not None else None
            ),
            "arm_joints": self.arm_joints.to_dict(),
            "gripper_motor": self.gripper_motor.to_dict(),
            "gripper_springs": self.gripper_springs.to_dict(),
        }


@dataclass(frozen=True)
class BasePhysicsDRConfig:
    enabled: bool = True
    wheel_friction_ratio: RangeSpec | None = None
    floor_friction_ratio: RangeSpec | None = None
    payload_mass_kg: RangeSpec | None = None
    base_com_offset_xyz: tuple[RangeSpec, RangeSpec, RangeSpec] | None = None
    drive_wheels: JointGroupDRConfig = field(default_factory=JointGroupDRConfig)
    steer_joint: JointGroupDRConfig = field(default_factory=JointGroupDRConfig)

    @classmethod
    def from_raw(cls, raw: Any) -> "BasePhysicsDRConfig":
        if raw is None:
            return cls()
        if isinstance(raw, BasePhysicsDRConfig):
            return raw
        d = dict(raw)
        return cls(
            enabled=bool(d.get("enabled", True)),
            wheel_friction_ratio=_parse_optional_range(d.get("wheel_friction_ratio")),
            floor_friction_ratio=_parse_optional_range(d.get("floor_friction_ratio")),
            payload_mass_kg=_parse_optional_range(d.get("payload_mass_kg")),
            base_com_offset_xyz=_parse_optional_vec3_range(d.get("base_com_offset_xyz")),
            drive_wheels=JointGroupDRConfig.from_raw(d.get("drive_wheels")),
            steer_joint=JointGroupDRConfig.from_raw(d.get("steer_joint")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "wheel_friction_ratio": (
                self.wheel_friction_ratio.to_dict() if self.wheel_friction_ratio is not None else None
            ),
            "floor_friction_ratio": (
                self.floor_friction_ratio.to_dict() if self.floor_friction_ratio is not None else None
            ),
            "payload_mass_kg": self.payload_mass_kg.to_dict() if self.payload_mass_kg is not None else None,
            "base_com_offset_xyz": _vec3_to_list(self.base_com_offset_xyz),
            "drive_wheels": self.drive_wheels.to_dict(),
            "steer_joint": self.steer_joint.to_dict(),
        }


@dataclass(frozen=True)
class PhysicsDRConfig:
    enabled: bool = True
    trigger: TriggerConfig = field(default_factory=TriggerConfig)
    objects: tuple[GraspObjectPhysicsDRConfig, ...] = ()
    grasp_robot: GraspRobotPhysicsDRConfig = field(default_factory=GraspRobotPhysicsDRConfig)
    mobile_base: BasePhysicsDRConfig = field(default_factory=BasePhysicsDRConfig)

    def __post_init__(self) -> None:
        object.__setattr__(self, "objects", tuple(self.objects))

    @classmethod
    def from_raw(cls, raw: Any) -> "PhysicsDRConfig":
        if raw is None:
            return cls()
        if isinstance(raw, PhysicsDRConfig):
            return raw
        d = dict(raw)
        return cls(
            enabled=bool(d.get("enabled", True)),
            trigger=TriggerConfig.from_raw(d.get("trigger")),
            objects=tuple(GraspObjectPhysicsDRConfig.from_raw(x) for x in d.get("objects", ())),
            grasp_robot=GraspRobotPhysicsDRConfig.from_raw(d.get("grasp_robot")),
            mobile_base=BasePhysicsDRConfig.from_raw(d.get("mobile_base")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "trigger": self.trigger.to_dict(),
            "objects": [o.to_dict() for o in self.objects],
            "grasp_robot": self.grasp_robot.to_dict(),
            "mobile_base": self.mobile_base.to_dict(),
        }


@dataclass(frozen=True)
class DomainRandomizationConfig:
    """Top-level domain randomization configuration."""

    seed: int = 0
    visual: VisualDRConfig = field(default_factory=VisualDRConfig)
    physics: PhysicsDRConfig = field(default_factory=PhysicsDRConfig)
    config_dir: str | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, config_dir: str | None = None) -> "DomainRandomizationConfig":
        if not isinstance(data, Mapping):
            raise ValueError(f"Configuration root must be a mapping, got {type(data).__name__}")
        return cls(
            seed=int(data.get("seed", 0)),
            visual=VisualDRConfig.from_raw(data.get("visual")),
            physics=PhysicsDRConfig.from_raw(data.get("physics")),
            config_dir=config_dir,
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "DomainRandomizationConfig":
        p = Path(path).resolve()
        with p.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        if raw is None:
            raw = {}
        return cls.from_dict(raw, config_dir=str(p.parent))

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "visual": self.visual.to_dict(),
            "physics": self.physics.to_dict(),
        }

    def to_yaml(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False, allow_unicode=True)
