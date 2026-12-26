"""Integrated visual + physics domain randomization demo driven by YAML config.

Example:
    PYTHONPATH=src .venv/bin/python examples/domain_randomization/integrated_dr_demo.py \
        --no-viewer --episodes 2 --steps-per-episode 30 --output-dir /tmp/hsr_dr_verify/integrated
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import genesis as gs

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

URDF_PATH = REPO_ROOT / "data" / "urdf" / "hsrb4s.urdf"
MODELS_DIR = REPO_ROOT / "data" / "tmc_wrs_gazebo" / "tmc_wrs_gazebo_worlds" / "models"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Integrated visual + physics DR demo.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(REPO_ROOT / "configs" / "domain_randomization" / "default.yaml"),
    )
    parser.add_argument("--backend", choices=("rasterizer", "batch_renderer"), default="rasterizer")
    parser.add_argument("--n-envs", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--steps-per-episode", type=int, default=30)
    parser.add_argument("--no-viewer", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=str, default="/tmp/hsr_dr_verify/integrated")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_envs = max(1, int(args.n_envs))

    gs.init(backend=gs.gpu, precision="32", logging_level="warning")

    from hsr_genesis.domain_randomization import DomainRandomizationConfig, DomainRandomizer
    from hsr_genesis.hsr_rigid_entity import HSRBURDF
    from hsr_genesis.sdf_parser import load_sdf_model
    from hsr_genesis.sensor_manager import URDFSensorManager

    cfg = DomainRandomizationConfig.from_yaml(args.config)
    vis_kwargs: dict = {"ambient_light": (0.25, 0.25, 0.25), "background_color": (0.12, 0.16, 0.22)}
    if args.backend == "batch_renderer":
        vis_kwargs["lights"] = DomainRandomizer.vis_lights(cfg)

    scene = gs.Scene(
        show_viewer=not args.no_viewer,
        sim_options=gs.options.SimOptions(dt=0.02, substeps=4),
        vis_options=gs.options.VisOptions(**vis_kwargs),
        rigid_options=gs.options.RigidOptions(
            use_gjk_collision=True,
            batch_links_info=True,
            batch_dofs_info=True,
            batch_joints_info=True,
        ),
        show_FPS=False,
    )
    entities = {
        "floor": scene.add_entity(gs.morphs.Plane(), name="floor"),
        "back_wall": scene.add_entity(
            gs.morphs.Box(pos=(1.8, 0.0, 0.8), size=(0.05, 3.0, 1.6), fixed=True),
            surface=gs.surfaces.Default(color=(0.8, 0.8, 0.8, 1.0)),
            name="back_wall",
        ),
        "table": scene.add_entity(
            gs.morphs.Box(pos=(0.75, 0.0, 0.15), size=(0.4, 0.6, 0.3), fixed=True),
            surface=gs.surfaces.Default(color=(0.6, 0.5, 0.4, 1.0)),
            name="table",
        ),
        "target_object": scene.add_entity(
            gs.morphs.URDF(
                file=load_sdf_model(MODELS_DIR / "ycb_061_foam_brick"),
                pos=(0.68, 0.0, 0.35),
                fixed=False,
                align=False,
            ),
            name="target_object",
        ),
        "distractor_0": scene.add_entity(
            gs.morphs.Box(pos=(0.78, 0.18, 0.35), size=(0.08, 0.08, 0.08), fixed=False),
            surface=gs.surfaces.Default(color=(0.2, 0.7, 0.3, 1.0)),
            name="distractor_0",
        ),
    }
    hsr = scene.add_entity(
        HSRBURDF(
            file=str(URDF_PATH),
            fixed=False,
            recompute_inertia=True,
            links_to_keep=[
                "head_center_camera_gazebo_frame",
                "head_center_camera_frame",
                "hand_palm_link",
            ],
            robot="hsrb",
            base_mode="planar",
            end_effector_frame="hand_palm_link",
            use_base_controller=True,
            base_control_mode="controller",
            optimizer="gpu",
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
        camera_backend=args.backend,
        enabled_sensor_names=("head_center_camera",),
    )

    if args.backend == "batch_renderer":
        with DomainRandomizer.prepare_scene(cfg):
            scene.build(n_envs=n_envs, env_spacing=(4.0, 4.0))
    else:
        scene.build(n_envs=n_envs, env_spacing=(4.0, 4.0))
    hsr._hsr_apply_default_gains()

    head_tilt_idx = int(hsr.get_joint("head_tilt_joint").dofs_idx_local[0])
    tilt = torch.full((n_envs, 1), -0.5, device=gs.device) if n_envs > 1 else torch.tensor([-0.5], device=gs.device)
    hsr.set_dofs_position(tilt, dofs_idx_local=[head_tilt_idx])
    hsr.control_dofs_position(tilt, dofs_idx_local=[head_tilt_idx])
    scene.step()
    _ = sensors["head_center_camera"].read()

    dr = DomainRandomizer(
        scene=scene,
        config=cfg,
        hsr=hsr,
        entities=entities,
        cameras=sensors,
        seed=args.seed,
    )

    history = []
    for ep in range(args.episodes):
        scene.reset()
        hsr.set_dofs_position(tilt, dofs_idx_local=[head_tilt_idx])
        hsr.control_dofs_position(tilt, dofs_idx_local=[head_tilt_idx])
        snap = dr.on_reset()
        for step in range(1, args.steps_per_episode + 1):
            scene.step()
            dr.on_step(step)
        rgb = sensors["head_center_camera"].read().rgb
        if isinstance(rgb, torch.Tensor):
            rgb_np = rgb.detach().cpu().numpy().astype(np.uint8)
        else:
            rgb_np = np.asarray(rgb, dtype=np.uint8)
        frame = rgb_np[0] if rgb_np.ndim == 4 else rgb_np
        img_path = out_dir / f"episode_{ep}.png"
        Image.fromarray(frame).save(img_path)
        history.append({"episode": ep, "image": str(img_path), "mean_brightness": float(frame.mean() / 255.0), "snapshot": snap})
        print(f"[integrated_dr] episode {ep}: saved {img_path}, brightness={frame.mean()/255.0:.3f}")

    (out_dir / "report.json").write_text(
        json.dumps({"config": str(Path(args.config)), "backend": args.backend, "episodes": history}, indent=2),
        encoding="utf-8",
    )

    del scene
    gc.collect()
    gs.destroy()


if __name__ == "__main__":
    main()
