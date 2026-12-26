"""Generate randomized HSR camera image datasets (Rasterizer or BatchRenderer).

Supports both the generic tabletop/wall test arena and the WRS2020 Gazebo arena
(``--wrs2020``), saving contact-sheet PNGs, individual frames, and a JSON
diversity report (pairwise L1 distances, latencies, applied parameters).

Examples:
    PYTHONPATH=src .venv/bin/python examples/domain_randomization/generate_visual_dataset.py \
        --backend rasterizer --n-samples 6 --output-dir /tmp/hsr_dr_verify/visual_rasterizer

    PYTHONPATH=src .venv/bin/python examples/domain_randomization/generate_visual_dataset.py \
        --backend batch_renderer --n-envs 4 --n-samples 2 --output-dir /tmp/hsr_dr_verify/visual_batch

    PYTHONPATH=src .venv/bin/python examples/domain_randomization/generate_visual_dataset.py \
        --backend rasterizer --wrs2020 --config configs/domain_randomization/wrs2020_visual.yaml \
        --n-samples 4 --output-dir /tmp/hsr_dr_verify/visual_wrs2020
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

import genesis as gs

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

URDF_PATH = REPO_ROOT / "data" / "urdf" / "hsrb4s.urdf"
MODELS_DIR = REPO_ROOT / "data" / "tmc_wrs_gazebo" / "tmc_wrs_gazebo_worlds" / "models"
WRS_WORLD_PATH = (
    REPO_ROOT / "data" / "tmc_wrs_gazebo" / "tmc_wrs_gazebo_worlds" / "worlds" / "wrs2020.world.xacro"
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate domain-randomized HSR camera images.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(REPO_ROOT / "configs" / "domain_randomization" / "visual_only.yaml"),
        help="Path to DR YAML configuration file.",
    )
    parser.add_argument(
        "--backend",
        choices=("rasterizer", "batch_renderer"),
        default="rasterizer",
        help="Camera rendering backend.",
    )
    parser.add_argument("--wrs2020", action="store_true", help="Load WRS2020 arena instead of generic tabletop.")
    parser.add_argument("--n-envs", type=int, default=1, help="Number of parallel envs (use >1 with batch_renderer).")
    parser.add_argument("--n-samples", type=int, default=6, help="Randomization rounds to capture.")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/tmp/hsr_dr_verify/visual_dataset",
        help="Output directory for PNGs and metadata.json.",
    )
    parser.add_argument("--save-frames", action="store_true", help="Save individual PNG frames in addition to grids.")
    return parser.parse_args()


def _l1(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))


def _make_grid(images: list[np.ndarray], labels: list[str], cols: int) -> np.ndarray:
    n = len(images)
    cols = max(1, min(cols, n))
    rows = (n + cols - 1) // cols
    h, w = images[0].shape[:2]
    canvas = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    for idx, (img, label) in enumerate(zip(images, labels)):
        r, c = divmod(idx, cols)
        pil = Image.fromarray(img)
        draw = ImageDraw.Draw(pil)
        draw.rectangle([(0, 0), (w, 22)], fill=(0, 0, 0))
        draw.text((6, 5), label, fill=(255, 255, 255))
        canvas[r * h : (r + 1) * h, c * w : (c + 1) * w] = np.asarray(pil)
    return canvas


def _read_rgb_batch(cam) -> np.ndarray:
    rgb = cam.read().rgb
    if isinstance(rgb, torch.Tensor):
        arr = rgb.detach().cpu().numpy().astype(np.uint8).copy()
    else:
        arr = np.asarray(rgb, dtype=np.uint8).copy()
    if arr.ndim == 3:
        arr = arr[None]
    return arr


def main() -> None:
    args = _parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_envs = max(1, int(args.n_envs))

    gs.init(backend=gs.gpu, precision="32", logging_level="warning")

    from hsr_genesis.domain_randomization import DomainRandomizationConfig, DomainRandomizer
    from hsr_genesis.hsr_rigid_entity import HSRBURDF
    from hsr_genesis.sdf_parser import load_sdf_model
    from hsr_genesis.sdf_world import parse_sdf_world, spawn_sdf_world
    from hsr_genesis.sensor_manager import URDFSensorManager

    cfg = DomainRandomizationConfig.from_yaml(args.config)
    vis_kwargs: dict = {
        "ambient_light": (0.25, 0.25, 0.25),
        "background_color": (0.12, 0.16, 0.22),
    }
    if args.backend == "batch_renderer":
        vis_kwargs["lights"] = DomainRandomizer.vis_lights(cfg)

    scene = gs.Scene(
        show_viewer=False,
        sim_options=gs.options.SimOptions(dt=0.02),
        vis_options=gs.options.VisOptions(**vis_kwargs),
        rigid_options=gs.options.RigidOptions(use_gjk_collision=True),
        show_FPS=False,
    )

    entities: dict = {}
    if args.wrs2020:
        world = parse_sdf_world(WRS_WORLD_PATH)
        entities.update(spawn_sdf_world(scene, WRS_WORLD_PATH, world=world))
        robot_pos = (-2.1, 1.2, 0.0)
        robot_euler = (0.0, 0.0, -90.0)
    else:
        entities["floor"] = scene.add_entity(gs.morphs.Plane(), name="floor")
        entities["back_wall"] = scene.add_entity(
            gs.morphs.Box(pos=(1.8, 0.0, 0.8), size=(0.05, 3.0, 1.6), fixed=True),
            surface=gs.surfaces.Default(color=(0.8, 0.8, 0.8, 1.0)),
            name="back_wall",
        )
        entities["side_wall"] = scene.add_entity(
            gs.morphs.Box(pos=(0.8, 1.2, 0.8), size=(2.5, 0.05, 1.6), fixed=True),
            surface=gs.surfaces.Default(color=(0.76, 0.78, 0.82, 1.0)),
            name="side_wall",
        )
        entities["table"] = scene.add_entity(
            gs.morphs.Box(pos=(0.75, 0.0, 0.15), size=(0.4, 0.6, 0.3), fixed=True),
            surface=gs.surfaces.Default(color=(0.6, 0.5, 0.4, 1.0)),
            name="table",
        )
        brick_urdf = load_sdf_model(MODELS_DIR / "ycb_061_foam_brick")
        entities["target_object"] = scene.add_entity(
            gs.morphs.URDF(file=brick_urdf, pos=(0.68, 0.0, 0.35), fixed=False, align=False),
            name="target_object",
        )
        entities["distractor_0"] = scene.add_entity(
            gs.morphs.Box(pos=(0.78, 0.18, 0.35), size=(0.08, 0.08, 0.08), fixed=False),
            surface=gs.surfaces.Default(color=(0.2, 0.7, 0.3, 1.0)),
            name="distractor_0",
        )
        robot_pos = (0.0, 0.0, 0.0)
        robot_euler = (0.0, 0.0, 0.0)

    hsr = scene.add_entity(
        HSRBURDF(
            file=str(URDF_PATH),
            pos=robot_pos,
            euler=robot_euler,
            fixed=False,
            recompute_inertia=True,
            links_to_keep=[
                "head_center_camera_gazebo_frame",
                "hand_camera_gazebo_frame",
                "head_center_camera_frame",
                "hand_camera_frame",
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

    enabled_cams = ("head_center_camera", "hand_camera")
    sensors = URDFSensorManager(scene=scene, entity=hsr).create_from_urdf(
        URDF_PATH,
        create_lidar=False,
        create_cameras=True,
        create_depth_cameras=False,
        create_imu=False,
        create_force_torque=False,
        camera_backend=args.backend,
        enabled_sensor_names=enabled_cams,
    )

    pool_ctx = DomainRandomizer.prepare_scene(cfg) if args.backend == "batch_renderer" else None
    if pool_ctx is not None:
        with pool_ctx:
            scene.build(n_envs=n_envs, env_spacing=(4.0, 4.0))
    else:
        scene.build(n_envs=n_envs, env_spacing=(4.0, 4.0))

    hsr._hsr_apply_default_gains()

    head_tilt_idx = int(hsr.get_joint("head_tilt_joint").dofs_idx_local[0])
    arm_lift_idx = int(hsr.get_joint("arm_lift_joint").dofs_idx_local[0])
    arm_flex_idx = int(hsr.get_joint("arm_flex_joint").dofs_idx_local[0])
    wrist_flex_idx = int(hsr.get_joint("wrist_flex_joint").dofs_idx_local[0])
    pose_dofs = [head_tilt_idx, arm_lift_idx, arm_flex_idx, wrist_flex_idx]
    pose_vals = torch.tensor([[-0.45 if args.wrs2020 else -0.55, 0.35, -0.8, -0.77]], device=gs.device)
    if n_envs > 1:
        pose_vals = pose_vals.expand(n_envs, -1).contiguous()
    hsr.set_dofs_position(pose_vals if n_envs > 1 else pose_vals[0], dofs_idx_local=pose_dofs)
    hsr.control_dofs_position(pose_vals if n_envs > 1 else pose_vals[0], dofs_idx_local=pose_dofs)
    for _ in range(10):
        scene.step()

    # Warm-read so Rasterizer standalone context is initialized before binding.
    head_cam = sensors["head_center_camera"]
    hand_cam = sensors["hand_camera"]
    _ = _read_rgb_batch(head_cam)
    _ = _read_rgb_batch(hand_cam)

    dr = DomainRandomizer(
        scene=scene,
        config=cfg,
        hsr=hsr,
        entities=entities,
        cameras=sensors,
        seed=args.seed,
    )

    head_tiles: list[np.ndarray] = []
    hand_tiles: list[np.ndarray] = []
    labels: list[str] = []
    samples_meta: list[dict] = []
    rand_ms: list[float] = []
    render_ms: list[float] = []

    for s_idx in range(args.n_samples):
        t0 = time.perf_counter()
        snap = dr.randomize(visual=True, physics=False)
        t1 = time.perf_counter()
        head_batch = _read_rgb_batch(head_cam)
        hand_batch = _read_rgb_batch(hand_cam)
        t2 = time.perf_counter()
        rand_ms.append((t1 - t0) * 1000.0)
        render_ms.append((t2 - t1) * 1000.0)
        samples_meta.append(snap)

        for e in range(head_batch.shape[0]):
            lbl = f"s{s_idx}_e{e}"
            head_tiles.append(head_batch[e])
            hand_tiles.append(hand_batch[e])
            labels.append(lbl)
            if args.save_frames:
                Image.fromarray(head_batch[e]).save(out_dir / f"head_{lbl}.png")
                Image.fromarray(hand_batch[e]).save(out_dir / f"hand_{lbl}.png")

    cols = n_envs if (args.backend == "batch_renderer" and n_envs > 1) else min(3, len(head_tiles))
    head_grid_path = out_dir / "head_grid.png"
    hand_grid_path = out_dir / "hand_grid.png"
    Image.fromarray(_make_grid(head_tiles, labels, cols=cols)).save(head_grid_path)
    Image.fromarray(_make_grid(hand_tiles, labels, cols=cols)).save(hand_grid_path)

    pw = [
        _l1(head_tiles[i], head_tiles[j])
        for i in range(len(head_tiles))
        for j in range(i + 1, len(head_tiles))
    ]
    report = {
        "backend": args.backend,
        "wrs2020": bool(args.wrs2020),
        "config": str(Path(args.config)),
        "seed": args.seed,
        "n_envs": n_envs,
        "n_samples": args.n_samples,
        "n_frames_captured": len(head_tiles),
        "head_grid": str(head_grid_path),
        "hand_grid": str(hand_grid_path),
        "image_shape": list(head_tiles[0].shape),
        "mean_brightness": [float(img.mean() / 255.0) for img in head_tiles],
        "pairwise_l1_head": {
            "min": float(min(pw)) if pw else 0.0,
            "mean": float(np.mean(pw)) if pw else 0.0,
            "max": float(max(pw)) if pw else 0.0,
        },
        "latency_ms": {
            "randomize_mean": float(np.mean(rand_ms)),
            "render_mean": float(np.mean(render_ms)),
        },
        "texture_pool": dr.texture_library.summary(),
        "samples": samples_meta,
    }
    meta_path = out_dir / "metadata.json"
    meta_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[visual_dr] saved {len(head_tiles)} frames -> {head_grid_path}")
    print(
        f"[visual_dr] pairwise L1 head: min={report['pairwise_l1_head']['min']:.2f}, "
        f"mean={report['pairwise_l1_head']['mean']:.2f}, max={report['pairwise_l1_head']['max']:.2f}"
    )
    print(
        f"[visual_dr] latency: randomize={report['latency_ms']['randomize_mean']:.2f} ms, "
        f"render={report['latency_ms']['render_mean']:.2f} ms"
    )

    del scene
    gc.collect()
    gs.destroy()


if __name__ == "__main__":
    main()
