"""Integration tests for DomainRandomizer, YAML presets, and WRS2020 visual DR."""

from __future__ import annotations

import gc
from pathlib import Path

import genesis as gs
import numpy as np
import pytest
import torch

from hsr_genesis.domain_randomization import DomainRandomizationConfig, DomainRandomizer

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs" / "domain_randomization"
URDF_PATH = REPO_ROOT / "data" / "urdf" / "hsrb4s.urdf"
WRS_WORLD_PATH = (
    REPO_ROOT / "data" / "tmc_wrs_gazebo" / "tmc_wrs_gazebo_worlds" / "worlds" / "wrs2020.world.xacro"
)


def _ensure_gpu_init() -> None:
    if not getattr(gs, "_initialized", False):
        gs.init(backend=gs.gpu, precision="32", logging_level="warning")


def test_all_yaml_presets_load_and_round_trip() -> None:
    expected = {
        "default.yaml",
        "visual_only.yaml",
        "grasp_physics.yaml",
        "base_physics.yaml",
        "wrs2020_visual.yaml",
    }
    found = {p.name for p in CONFIG_DIR.glob("*.yaml")}
    assert expected.issubset(found)

    for name in sorted(expected):
        cfg = DomainRandomizationConfig.from_yaml(CONFIG_DIR / name)
        reloaded = DomainRandomizationConfig.from_dict(cfg.to_dict())
        assert reloaded.to_dict() == cfg.to_dict()


def test_integrated_triggers_and_seed_reproducibility() -> None:
    _ensure_gpu_init()
    from hsr_genesis.hsr_rigid_entity import HSRBURDF

    scene = gs.Scene(
        show_viewer=False,
        sim_options=gs.options.SimOptions(dt=0.02, substeps=2),
        vis_options=gs.options.VisOptions(ambient_light=(0.25, 0.25, 0.25)),
        rigid_options=gs.options.RigidOptions(use_gjk_collision=True),
    )
    entities = {
        "floor": scene.add_entity(gs.morphs.Plane(), name="floor"),
        "back_wall": scene.add_entity(
            gs.morphs.Box(pos=(1.5, 0.0, 0.6), size=(0.05, 2.5, 1.2), fixed=True),
            surface=gs.surfaces.Default(color=(0.8, 0.8, 0.8, 1.0)),
            name="back_wall",
        ),
        "target_object": scene.add_entity(
            gs.morphs.Box(pos=(0.5, 0.0, 0.1), size=(0.1, 0.1, 0.1), fixed=False),
            surface=gs.surfaces.Default(color=(0.9, 0.2, 0.2, 1.0)),
            name="target_object",
        ),
    }
    hsr = scene.add_entity(
        HSRBURDF(
            file=str(URDF_PATH),
            fixed=False,
            recompute_inertia=True,
            links_to_keep=["head_center_camera_gazebo_frame", "head_center_camera_frame"],
            robot="hsrb",
            base_mode="planar",
            use_base_controller=False,
        ),
        name="hsr",
    )
    cam = scene.add_sensor(
        gs.sensors.RasterizerCameraOptions(
            res=(96, 72),
            pos=(-0.2, 0.0, 0.8),
            lookat=(0.7, 0.0, 0.25),
            fov=50,
        )
    )
    scene.build()
    scene.step()
    try:
        _ = cam.read()
    except Exception:
        pytest.skip("rasterizer rendering not available on this platform")

    cfg = DomainRandomizationConfig.from_dict(
        {
            "seed": 99,
            "visual": {
                "enabled": True,
                "backend": "rasterizer",
                "trigger": {"mode": "every_n_steps", "interval_steps": 3, "probability": 1.0},
                "textures": {"resolution": 64, "procedural_patterns": ["checkerboard", "wood"], "variants_per_pattern": 1},
                "objects": [{"target": "target_object", "texture_probability": 0.5}],
                "environment": [{"target": "floor", "texture_probability": 1.0}],
            },
            "physics": {
                "enabled": True,
                "trigger": {"mode": "on_reset", "probability": 1.0},
                "objects": [{"target": "target_object", "mass": [0.2, 1.0], "friction_ratio": [0.5, 1.5], "couple_gripper_friction": False}],
                "grasp_robot": {"enabled": False},
                "mobile_base": {"enabled": False},
            },
        }
    )

    dr1 = DomainRandomizer(scene=scene, config=cfg, hsr=hsr, entities=entities, cameras=[cam], seed=99)
    r_reset = dr1.on_reset()
    assert "physics" in r_reset and "visual" not in r_reset
    assert dr1.on_step(1) == {}
    assert dr1.on_step(2) == {}
    r_step = dr1.on_step(3)
    assert "visual" in r_step and "physics" not in r_step

    dr2 = DomainRandomizer(scene=scene, config=cfg, hsr=hsr, entities=entities, cameras=[cam], seed=99)
    r_reset_2 = dr2.on_reset()
    assert np.allclose(
        r_reset["physics"]["objects"]["target_object"]["mass_kg"],
        r_reset_2["physics"]["objects"]["target_object"]["mass_kg"],
    )

    del scene, cam, dr1, dr2
    gc.collect()


def test_wrs2020_visual_dr_smoke() -> None:
    if not WRS_WORLD_PATH.exists():
        pytest.skip("tmc_wrs_gazebo submodule not initialized")
    _ensure_gpu_init()
    from hsr_genesis.hsr_rigid_entity import HSRBURDF
    from hsr_genesis.sdf_world import parse_sdf_world, spawn_sdf_world
    from hsr_genesis.sensor_manager import URDFSensorManager

    world = parse_sdf_world(WRS_WORLD_PATH)
    scene = gs.Scene(
        show_viewer=False,
        sim_options=gs.options.SimOptions(dt=0.02, substeps=2),
        vis_options=gs.options.VisOptions(ambient_light=(0.3, 0.3, 0.3)),
        rigid_options=gs.options.RigidOptions(use_gjk_collision=True),
    )
    entities = spawn_sdf_world(scene, WRS_WORLD_PATH, world=world)
    hsr = scene.add_entity(
        HSRBURDF(
            file=str(URDF_PATH),
            pos=(-2.1, 1.2, 0.0),
            euler=(0.0, 0.0, -90.0),
            fixed=False,
            recompute_inertia=True,
            links_to_keep=["head_center_camera_gazebo_frame", "head_center_camera_frame"],
            robot="hsrb",
            base_mode="planar",
            use_base_controller=False,
        ),
        name="hsr",
    )
    sensors = URDFSensorManager(scene=scene, entity=hsr).create_from_urdf(
        URDF_PATH,
        create_lidar=False,
        create_cameras=True,
        create_depth_cameras=False,
        create_imu=False,
        create_force_torque=False,
        camera_backend="rasterizer",
        enabled_sensor_names=("head_center_camera",),
    )
    scene.build()
    tilt_idx = int(hsr.get_joint("head_tilt_joint").dofs_idx_local[0])
    hsr.set_dofs_position(torch.tensor([-0.35], device=gs.device), dofs_idx_local=[tilt_idx])
    scene.step()
    cam = sensors["head_center_camera"]
    try:
        _ = cam.read()
    except Exception:
        pytest.skip("rasterizer rendering not available on this platform")

    cfg = DomainRandomizationConfig.from_yaml(CONFIG_DIR / "wrs2020_visual.yaml")
    dr = DomainRandomizer(scene=scene, config=cfg, hsr=hsr, entities=entities, cameras=sensors, seed=5)
    s0 = dr.randomize(visual=True, physics=False)
    img0 = cam.read().rgb.detach().cpu().numpy().astype(np.float32)
    if img0.ndim == 4:
        img0 = img0[0]
    s1 = dr.randomize(visual=True, physics=False)
    img1 = cam.read().rgb.detach().cpu().numpy().astype(np.float32)
    if img1.ndim == 4:
        img1 = img1[0]

    assert "wrc_ground_plane" in s0["visual"]["rasterizer"]["entities"]
    assert "wrc_frame" in s1["visual"]["rasterizer"]["entities"]
    diff = float(np.mean(np.abs(img0 - img1)))
    assert diff > 5.0, f"WRS2020 visual DR produced insufficient diff: {diff}"

    del scene, sensors, dr
    gc.collect()
