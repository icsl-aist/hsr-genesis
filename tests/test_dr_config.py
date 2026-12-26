"""Unit tests for domain randomization config schema, distributions, and triggers."""

from __future__ import annotations

import numpy as np
import pytest

from hsr_genesis.domain_randomization.config import (
    BasePhysicsDRConfig,
    DomainRandomizationConfig,
    EntityAppearanceDRConfig,
    GraspObjectPhysicsDRConfig,
    JointGroupDRConfig,
    RangeSpec,
    TriggerConfig,
)


def test_rangespec_shorthand_and_validation() -> None:
    rng = np.random.default_rng(123)
    assert RangeSpec.from_raw(2.5).distribution == "constant"
    assert float(RangeSpec.from_raw(2.5).sample(rng)) == pytest.approx(2.5)

    u = RangeSpec.from_raw([0.2, 0.8])
    assert u.distribution == "uniform"
    samples = u.sample(rng, shape=(200,))
    assert samples.shape == (200,)
    assert np.all((samples >= 0.2) & (samples <= 0.8))

    lu = RangeSpec(distribution="log_uniform", low=0.01, high=10.0)
    ls = lu.sample(rng, shape=(200,))
    assert np.all((ls >= 0.01) & (ls <= 10.0))

    nm = RangeSpec(distribution="normal", mean=1.0, std=0.5, clip_low=0.5, clip_high=1.5)
    ns = nm.sample(rng, shape=(200,))
    assert np.all((ns >= 0.5) & (ns <= 1.5))

    ch = RangeSpec(distribution="choice", choices=("a", "b", "c"))
    cs = ch.sample(rng, shape=(50,))
    assert set(cs.tolist()).issubset({"a", "b", "c"})

    with pytest.raises(ValueError):
        RangeSpec(distribution="uniform", low=2.0, high=1.0)
    with pytest.raises(ValueError):
        RangeSpec(distribution="log_uniform", low=0.0, high=1.0)
    with pytest.raises(ValueError):
        RangeSpec(distribution="normal", mean=0.0, std=-0.1)
    with pytest.raises(ValueError):
        RangeSpec(distribution="choice", choices=())
    with pytest.raises(ValueError):
        GraspObjectPhysicsDRConfig(mass=RangeSpec.uniform(0.1, 0.5), mass_scale=RangeSpec.uniform(0.8, 1.2))
    with pytest.raises(ValueError):
        EntityAppearanceDRConfig(target="floor", texture_probability=1.5)


def test_trigger_modes_and_probability() -> None:
    rng = np.random.default_rng(7)
    t_reset = TriggerConfig(mode="on_reset", probability=1.0)
    assert t_reset.should_trigger("reset", 0, rng) is True
    assert t_reset.should_trigger("step", 10, rng) is False
    assert t_reset.should_trigger("manual", 0, rng) is True

    t_step = TriggerConfig(mode="every_n_steps", interval_steps=5, probability=1.0)
    assert t_step.should_trigger("reset", 0, rng) is False
    assert t_step.should_trigger("step", 0, rng) is False
    assert t_step.should_trigger("step", 4, rng) is False
    assert t_step.should_trigger("step", 5, rng) is True
    assert t_step.should_trigger("step", 10, rng) is True

    t_manual = TriggerConfig(mode="manual", probability=1.0)
    assert t_manual.should_trigger("reset", 0, rng) is False
    assert t_manual.should_trigger("step", 5, rng) is False
    assert t_manual.should_trigger("manual", 0, rng) is True

    t_disabled = TriggerConfig(mode="on_reset", enabled=False)
    assert t_disabled.should_trigger("reset", 0, rng) is False
    assert t_disabled.should_trigger("manual", 0, rng) is False

    t_prob = TriggerConfig(mode="on_reset", probability=0.0)
    assert t_prob.should_trigger("reset", 0, rng) is False

    with pytest.raises(ValueError):
        TriggerConfig(interval_steps=0)
    with pytest.raises(ValueError):
        TriggerConfig(probability=1.2)


def test_yaml_round_trip_and_determinism(tmp_path) -> None:
    cfg = DomainRandomizationConfig.from_dict(
        {
            "seed": 42,
            "visual": {
                "enabled": True,
                "backend": "rasterizer",
                "trigger": {"mode": "on_reset", "probability": 1.0},
                "lighting": {
                    "directional": {"azimuth_deg": [0, 180], "intensity": [1.5, 4.0]},
                    "point": {"enabled": True, "intensity": [0.2, 1.5]},
                },
                "textures": {"resolution": 128, "variants_per_pattern": 1},
                "objects": [{"target": "brick*", "roughness": [0.2, 0.8], "texture_probability": 0.5}],
                "environment": [{"target": "floor", "texture_patterns": ["wood", "tile"]}],
            },
            "physics": {
                "enabled": True,
                "objects": [
                    {
                        "target": "brick*",
                        "mass": {"distribution": "log_uniform", "low": 0.05, "high": 1.5},
                        "com_offset_xyz": [[-0.02, 0.02], [-0.02, 0.02], [-0.01, 0.01]],
                        "friction_ratio": [0.2, 2.0],
                        "couple_gripper_friction": True,
                    }
                ],
                "mobile_base": {
                    "wheel_friction_ratio": [0.2, 1.5],
                    "payload_mass_kg": [0.0, 20.0],
                    "drive_wheels": {"enabled": True, "kv_scale": [0.5, 1.5]},
                },
            },
        }
    )
    out = tmp_path / "dr.yaml"
    cfg.to_yaml(out)
    loaded = DomainRandomizationConfig.from_yaml(out)
    assert loaded.to_dict() == cfg.to_dict()
    assert loaded.config_dir == str(tmp_path.resolve())
    assert isinstance(loaded.physics.mobile_base, BasePhysicsDRConfig)
    assert isinstance(loaded.physics.mobile_base.drive_wheels, JointGroupDRConfig)

    # Determinism check
    s1 = loaded.physics.objects[0].mass.sample(np.random.default_rng(loaded.seed), (8,))  # type: ignore[union-attr]
    s2 = loaded.physics.objects[0].mass.sample(np.random.default_rng(loaded.seed), (8,))  # type: ignore[union-attr]
    assert np.allclose(s1, s2)
