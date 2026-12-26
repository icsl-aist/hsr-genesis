"""Verify mobile base physics domain randomization across parallel HSR envs.

Runs:
1. Controlled 8-env ablation (nominal, low wheel friction, elevated floor/caster
   friction, +30 kg payload, low wheel kv, low torque limit, high damping, high
   frictionloss) under identical forward + yaw-turn commands.
2. YAML-driven randomized rollout using ``configs/domain_randomization/base_physics.yaml``
   (or ``--config``).

Example:
    PYTHONPATH=src .venv/bin/python examples/domain_randomization/verify_base_dr.py \
        --n-envs 8 --output-json /tmp/hsr_dr_verify/base_verify.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

import genesis as gs

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
URDF_PATH = REPO_ROOT / "data" / "urdf" / "hsrb4s.urdf"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify HSR mobile base physics DR.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(REPO_ROOT / "configs" / "domain_randomization" / "base_physics.yaml"),
    )
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-json", type=str, default="/tmp/hsr_dr_verify/base_verify.json")
    return parser.parse_args()


def _yaw_from_quat_wxyz(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _wrap_pi(a: torch.Tensor) -> torch.Tensor:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _drive_profile(scene, hsr, bc, envs_all, n_envs: int, dt: float) -> dict:
    for _ in range(10):
        scene.step()
    p0 = hsr.get_pos(envs_idx=envs_all).clone()
    y0 = _yaw_from_quat_wxyz(hsr.get_quat(envs_idx=envs_all)).clone()

    fwd_cmd = torch.tensor([[0.3, 0.0, 0.0]] * n_envs, device=gs.device, dtype=gs.tc_float)
    for _ in range(100):
        bc.update_velocity_command_batch(fwd_cmd, envs_idx=envs_all)
        bc.step_batch(dt, envs_idx=envs_all)
        scene.step()
    p1 = hsr.get_pos(envs_idx=envs_all).clone()
    y1 = _yaw_from_quat_wxyz(hsr.get_quat(envs_idx=envs_all)).clone()

    turn_cmd = torch.tensor([[0.0, 0.0, 0.6]] * n_envs, device=gs.device, dtype=gs.tc_float)
    for _ in range(100):
        bc.update_velocity_command_batch(turn_cmd, envs_idx=envs_all)
        bc.step_batch(dt, envs_idx=envs_all)
        scene.step()
    p2 = hsr.get_pos(envs_idx=envs_all).clone()
    y2 = _yaw_from_quat_wxyz(hsr.get_quat(envs_idx=envs_all)).clone()

    return {
        "fwd_dx_m": (p1[:, 0] - p0[:, 0]).detach().cpu().tolist(),
        "fwd_dy_m": (p1[:, 1] - p0[:, 1]).detach().cpu().tolist(),
        "fwd_dyaw_rad": _wrap_pi(y1 - y0).detach().cpu().tolist(),
        "turn_dyaw_rad": _wrap_pi(y2 - y1).detach().cpu().tolist(),
        "total_dx_m": (p2[:, 0] - p0[:, 0]).detach().cpu().tolist(),
        "total_dyaw_rad": _wrap_pi(y2 - y0).detach().cpu().tolist(),
    }


def main() -> None:
    args = _parse_args()
    n_envs = max(2, int(args.n_envs))
    dt = 0.02

    gs.init(backend=gs.cuda, precision="32", logging_level="warning")

    from hsr_genesis.domain_randomization import DomainRandomizer
    from hsr_genesis.domain_randomization.physics import HSR_DRIVE_WHEEL_LINKS
    from hsr_genesis.hsr_rigid_entity import HSRBURDF

    scene = gs.Scene(
        show_viewer=False,
        sim_options=gs.options.SimOptions(dt=dt, substeps=4),
        rigid_options=gs.options.RigidOptions(
            use_gjk_collision=True,
            batch_links_info=True,
            batch_dofs_info=True,
            batch_joints_info=True,
        ),
        show_FPS=False,
    )
    floor = scene.add_entity(gs.morphs.Plane(), name="floor")
    hsr = scene.add_entity(
        HSRBURDF(
            file=str(URDF_PATH),
            fixed=False,
            recompute_inertia=True,
            links_to_keep=["hand_palm_link"],
            robot="hsrb",
            base_mode="planar",
            end_effector_frame="hand_palm_link",
            use_base_controller=True,
            base_control_mode="controller",
            optimizer="gpu",
        ),
        name="hsr",
    )
    scene.build(n_envs=n_envs, env_spacing=(4.0, 4.0))
    hsr._hsr_apply_default_gains()
    hsr._hsr_apply_passive_wheel_friction()
    hsr._hsr_apply_high_friction_links()

    envs_all = torch.arange(n_envs, device=gs.device, dtype=torch.int64)
    bc = hsr.get_base_controller()
    wheel_links = [int(hsr.get_link(n).idx_local) for n in HSR_DRIVE_WHEEL_LINKS]
    wheel_dofs = [
        int(hsr.get_joint("base_r_drive_wheel_joint").dofs_idx_local[0]),
        int(hsr.get_joint("base_l_drive_wheel_joint").dofs_idx_local[0]),
    ]
    base_link_idx = int(hsr.get_link("base_footprint").idx_local)
    nom_base_mass = hsr.get_links_mass(links_idx_local=[base_link_idx], envs_idx=envs_all).clone()
    nom_w_kv = hsr.get_dofs_kv(dofs_idx_local=wheel_dofs, envs_idx=envs_all).clone()
    nom_w_lo, nom_w_hi = hsr.get_dofs_force_range(dofs_idx_local=wheel_dofs, envs_idx=envs_all)
    nom_w_lo, nom_w_hi = nom_w_lo.clone(), nom_w_hi.clone()

    dr = DomainRandomizer(
        scene=scene,
        config=args.config,
        hsr=hsr,
        entities={"floor": floor},
        seed=args.seed,
    )

    # 1. Controlled 8-env ablation
    scene.reset()
    dr.restore_nominal()
    labels = [
        "nominal",
        "low_wheel_fr(0.01)",
        "high_floor_fr(100x=1.0)",
        "heavy_base(+30kg)",
        "low_wheel_kv(0.1x)",
        "low_wheel_flim(2Nm)",
        "high_wheel_damp(50)",
        "high_wheel_floss(40)",
    ]
    ab_labels = [labels[i % len(labels)] for i in range(n_envs)]
    w_fr = torch.tensor([0.01 if "low_wheel_fr" in lb else 1.0 for lb in ab_labels], device=gs.device).unsqueeze(1)
    f_fr = torch.tensor([100.0 if "high_floor_fr" in lb else 1.0 for lb in ab_labels], device=gs.device).unsqueeze(1)
    m_add = torch.tensor([30.0 if "heavy_base" in lb else 0.0 for lb in ab_labels], device=gs.device).unsqueeze(1)
    kv_scale = torch.tensor([0.1 if "low_wheel_kv" in lb else 1.0 for lb in ab_labels], device=gs.device).unsqueeze(1)
    flim = torch.tensor([2.0 if "low_wheel_flim" in lb else float(nom_w_hi[0, 0]) for lb in ab_labels], device=gs.device).unsqueeze(1)
    damp = torch.tensor([50.0 if "high_wheel_damp" in lb else 0.0 for lb in ab_labels], device=gs.device).unsqueeze(1)
    floss = torch.tensor([40.0 if "high_wheel_floss" in lb else 0.0 for lb in ab_labels], device=gs.device).unsqueeze(1)

    hsr.set_friction_ratio(w_fr.expand(n_envs, len(wheel_links)).contiguous(), links_idx_local=wheel_links, envs_idx=envs_all)
    floor.set_friction_ratio(f_fr, links_idx_local=[0], envs_idx=envs_all)
    hsr.set_links_mass((nom_base_mass + m_add).contiguous(), links_idx_local=[base_link_idx], envs_idx=envs_all)
    hsr.set_dofs_kv((nom_w_kv * kv_scale).contiguous(), dofs_idx_local=wheel_dofs, envs_idx=envs_all)
    hsr.set_dofs_force_range(
        -flim.expand(n_envs, len(wheel_dofs)).contiguous(),
        flim.expand(n_envs, len(wheel_dofs)).contiguous(),
        dofs_idx_local=wheel_dofs,
        envs_idx=envs_all,
    )
    hsr.set_dofs_damping(damp.expand(n_envs, len(wheel_dofs)).contiguous(), dofs_idx_local=wheel_dofs, envs_idx=envs_all)
    hsr.set_dofs_frictionloss(floss.expand(n_envs, len(wheel_dofs)).contiguous(), dofs_idx_local=wheel_dofs, envs_idx=envs_all)

    ab_res = _drive_profile(scene, hsr, bc, envs_all, n_envs, dt)
    ablation_table = [
        {
            "env": i,
            "label": ab_labels[i],
            "fwd_dx_m": ab_res["fwd_dx_m"][i],
            "fwd_dy_m": ab_res["fwd_dy_m"][i],
            "fwd_dyaw_rad": ab_res["fwd_dyaw_rad"][i],
            "turn_dyaw_rad": ab_res["turn_dyaw_rad"][i],
            "total_dx_m": ab_res["total_dx_m"][i],
            "total_dyaw_rad": ab_res["total_dyaw_rad"][i],
        }
        for i in range(n_envs)
    ]

    # 2. YAML-driven randomized rollout
    scene.reset()
    dr.restore_nominal()
    dr.randomize(visual=False, physics=True)  # warmup JIT
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    dr_snap = dr.randomize(visual=False, physics=True)
    torch.cuda.synchronize()
    dr_latency_ms = (time.perf_counter() - t0) * 1000.0
    rand_res = _drive_profile(scene, hsr, bc, envs_all, n_envs, dt)

    report = {
        "config": str(Path(args.config)),
        "n_envs": n_envs,
        "seed": args.seed,
        "command_profile": {"phase_a_fwd_2s": [0.3, 0.0, 0.0], "phase_b_turn_2s": [0.0, 0.0, 0.6]},
        "dr_steady_state_latency_ms": dr_latency_ms,
        "ablation": ablation_table,
        "randomized": {
            "fwd_dx_range_m": [float(min(rand_res["fwd_dx_m"])), float(max(rand_res["fwd_dx_m"]))],
            "total_dyaw_range_rad": [float(min(rand_res["total_dyaw_rad"])), float(max(rand_res["total_dyaw_rad"]))],
            "per_env": rand_res,
            "params": dr_snap,
        },
    }
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("[base_dr] Ablation results (cmd fwd=0.3 m/s 2s + turn=0.6 rad/s 2s):")
    for r in ablation_table:
        print(
            f"  env{r['env']} {r['label']:24s} fwd_dx={r['fwd_dx_m']:+.3f}m "
            f"fwd_dy={r['fwd_dy_m']:+.3f}m turn_dyaw={r['turn_dyaw_rad']:+.3f}rad total_dyaw={r['total_dyaw_rad']:+.3f}rad"
        )
    print(
        f"[base_dr] Randomized ({n_envs} envs): "
        f"fwd_dx={report['randomized']['fwd_dx_range_m']}, "
        f"total_dyaw={report['randomized']['total_dyaw_range_rad']} "
        f"(DR latency={dr_latency_ms:.2f} ms)"
    )

    del scene
    gc.collect()
    gs.destroy()


if __name__ == "__main__":
    main()
