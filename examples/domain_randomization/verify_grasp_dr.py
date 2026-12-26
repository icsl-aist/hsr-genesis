"""Verify grasping physics domain randomization using HSR's batched pick pipeline.

Compares:
1. Controlled ablation across 8 parallel envs (nominal, light, heavy, object-only
   low friction [un-coupled], object+finger low friction [coupled], high friction,
   weak arm kp, weak gripper force limit) — directly demonstrating Genesis's
   ``max(fric_a, fric_b)`` contact blending and the effect of
   ``couple_gripper_friction=True``.
2. YAML-driven randomized rollout using ``configs/domain_randomization/grasp_physics.yaml``
   (or ``--config``).

Example:
    PYTHONPATH=src .venv/bin/python examples/domain_randomization/verify_grasp_dr.py \
        --n-envs 8 --output-json /tmp/hsr_dr_verify/grasp_verify.json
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

import genesis as gs

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

URDF_PATH = REPO_ROOT / "data" / "urdf" / "hsrb4s.urdf"
MODELS_DIR = REPO_ROOT / "data" / "tmc_wrs_gazebo" / "tmc_wrs_gazebo_worlds" / "models"

PRE_GRASP_HEIGHT = 0.15
GRASP_OFFSET_Z = 0.02
LIFT_HEIGHT = 0.30
GRIPPER_EFFORT = 8.0
LIFT_THRESHOLD = 0.05
HAND_QUAT = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify HSR grasping physics DR.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(REPO_ROOT / "configs" / "domain_randomization" / "grasp_physics.yaml"),
    )
    parser.add_argument("--object", type=str, default="ycb_061_foam_brick")
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-json", type=str, default="/tmp/hsr_dr_verify/grasp_verify.json")
    return parser.parse_args()


def _dof_idx(entity, name: str) -> int:
    dofs = entity.get_joint(name).dofs_idx_local
    return int(dofs[0]) if isinstance(dofs, (list, tuple)) else int(dofs)


def _link_idx(entity, name: str) -> int:
    return int(entity.get_link(name).idx_local)


def _run_pick(scene, hsr, obj, solver, gripper, arm_dofs, motor_dof, spring_dofs, ee_link, envs_all, n_envs, dt):
    from hsr_genesis.analytic_ik import JOINT_ORDER
    from hsr_genesis.base_controller import Trajectory
    from hsr_genesis.grasp_planning import quat_rotate_batch
    from hsr_genesis.hsr_rigid_entity import JointTrajectory

    # Settle object on floor while holding robot arm and base.
    solver.settle(50, hold_arm=True)
    obj_z0 = obj.get_pos(envs_idx=envs_all)[:, 2].clone()
    obj_pos = obj.get_pos(envs_idx=envs_all).clone()

    hand_quat = torch.tensor(HAND_QUAT, device=gs.device, dtype=gs.tc_float).unsqueeze(0).expand(n_envs, -1)
    hand_open = torch.ones((n_envs, 1), device=gs.device, dtype=gs.tc_float)
    tip_offset = torch.tensor([0.0, 0.0, 0.09], device=gs.device, dtype=gs.tc_float)

    def _fingertip_pos() -> torch.Tensor:
        return ee_link.get_pos(envs_idx=envs_all) + quat_rotate_batch(
            ee_link.get_quat(envs_idx=envs_all), tip_offset
        )

    def _move(goal_pos, duration, *, init_qpos=None, move_base=True, open_hand=False, hold_gripper=False):
        qpos, _ik_ok = solver.solve(goal_pos, init_qpos=init_qpos, hand_quat=hand_quat)
        arm, base = solver.qpos_to_arm_and_base(qpos)
        t_vec = torch.tensor([duration], device=gs.device, dtype=gs.tc_float)
        arm_trajs = [
            JointTrajectory(positions=arm[i].unsqueeze(0), time_from_start=t_vec, joint_names=list(JOINT_ORDER))
            for i in range(n_envs)
        ]
        base_trajs = (
            [Trajectory(positions=base[i].unsqueeze(0), time_from_start=t_vec) for i in range(n_envs)]
            if move_base
            else None
        )
        hsr.set_whole_body_trajectory_batched(
            arm_trajectory=arm_trajs, base_trajectory=base_trajs, envs_idx=envs_all, start_time=None
        )
        n_steps = int(duration / dt) + 25
        for s in range(n_steps):
            if open_hand and s == 0:
                hsr.control_dofs_position(hand_open, dofs_idx_local=[motor_dof], envs_idx=envs_all)
            if hold_gripper:
                gripper.step_apply_force(dt, envs_idx=envs_all)
            hsr.step_whole_body_trajectory_batched(dt, envs_idx=envs_all)
            scene.step()

    pre = obj_pos.clone()
    pre[:, 2] += PRE_GRASP_HEIGHT
    _move(pre, 2.5, move_base=True, open_hand=True)
    ee_err_pre = (_fingertip_pos() - pre).norm(dim=-1)

    grp = obj_pos.clone()
    grp[:, 2] += GRASP_OFFSET_Z
    cur_q = hsr.get_qpos(envs_idx=envs_all)
    _move(grp, 1.5, init_qpos=cur_q, move_base=False)

    active = torch.ones(n_envs, device=gs.device, dtype=torch.bool)
    gripper.set_apply_force_goal(
        effort=torch.full((n_envs,), GRIPPER_EFFORT, device=gs.device, dtype=gs.tc_float),
        active_mask=active,
        envs_idx=envs_all,
    )
    grasp_status = None
    for _ in range(180):
        grasp_status = gripper.step_apply_force(dt, envs_idx=envs_all)
        hsr.step_whole_body_trajectory_batched(dt, envs_idx=envs_all)
        scene.step()

    motor_ctrl_force = hsr.get_dofs_control_force(dofs_idx_local=[motor_dof], envs_idx=envs_all)[:, 0].clone()
    spring_pos = hsr.get_dofs_position(dofs_idx_local=spring_dofs, envs_idx=envs_all).clone()
    spring_ctrl_force = hsr.get_dofs_control_force(dofs_idx_local=spring_dofs, envs_idx=envs_all).clone()
    measured_force = (
        grasp_status["measured_force"].clone()
        if grasp_status and "measured_force" in grasp_status
        else torch.zeros(n_envs, device=gs.device, dtype=gs.tc_float)
    )

    arm_lift_before = hsr.get_dofs_position(dofs_idx_local=[arm_dofs[0]], envs_idx=envs_all)[:, 0].clone()
    lift = obj_pos.clone()
    lift[:, 2] = LIFT_HEIGHT
    cur_q = hsr.get_qpos(envs_idx=envs_all)
    _move(lift, 1.5, init_qpos=cur_q, move_base=False, hold_gripper=True)

    for _ in range(50):
        gripper.step_apply_force(dt, envs_idx=envs_all)
        hsr.step_whole_body_trajectory_batched(dt, envs_idx=envs_all)
        scene.step()

    ee_err_lift = (_fingertip_pos() - lift).norm(dim=-1)
    obj_z1 = obj.get_pos(envs_idx=envs_all)[:, 2]
    arm_lift_after = hsr.get_dofs_position(dofs_idx_local=[arm_dofs[0]], envs_idx=envs_all)[:, 0]
    dz = obj_z1 - obj_z0
    return {
        "ee_err_pre_m": ee_err_pre.detach().cpu().tolist(),
        "ee_err_lift_m": ee_err_lift.detach().cpu().tolist(),
        "dz_m": dz.detach().cpu().tolist(),
        "lifted": (dz > LIFT_THRESHOLD).detach().cpu().tolist(),
        "arm_lift_delta_m": (arm_lift_after - arm_lift_before).detach().cpu().tolist(),
        "motor_ctrl_force_nm": motor_ctrl_force.detach().cpu().tolist(),
        "spring_pos_rad": spring_pos.detach().cpu().tolist(),
        "spring_ctrl_force_nm": spring_ctrl_force.detach().cpu().tolist(),
        "measured_force_n": measured_force.detach().cpu().tolist(),
    }


def main() -> None:
    args = _parse_args()
    n_envs = max(2, int(args.n_envs))
    dt = 0.02

    gs.init(backend=gs.cuda, precision="32", logging_level="warning")

    from hsr_genesis.domain_randomization import DomainRandomizer
    from hsr_genesis.domain_randomization.physics import HSR_FINGER_LINKS
    from hsr_genesis.grasp_planning import GraspSolver
    from hsr_genesis.hsr_rigid_entity import HSRBURDF
    from hsr_genesis.sdf_parser import load_sdf_model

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
            links_to_keep=["hand_palm_link", "hand_l_finger_tip_frame", "hand_r_finger_tip_frame"],
            robot="hsrb",
            base_mode="planar",
            end_effector_frame="hand_palm_link",
            use_base_controller=True,
            base_control_mode="controller",
            optimizer="gpu",
            use_base_yaw_ik=True,
        ),
        name="hsr",
    )
    brick_urdf = load_sdf_model(MODELS_DIR / args.object)
    obj = scene.add_entity(
        gs.morphs.URDF(file=brick_urdf, pos=(0.38, 0.0, 0.04), fixed=False, align=False),
        name="target_object",
    )
    scene.build(n_envs=n_envs, env_spacing=(4.0, 4.0))
    hsr._hsr_apply_default_gains()
    hsr._hsr_apply_passive_wheel_friction()
    hsr._hsr_apply_high_friction_links()

    envs_all = torch.arange(n_envs, device=gs.device, dtype=torch.int64)
    ee_link = hsr.get_link("hand_palm_link")
    hsr.end_effector_offset = [0.0, 0.0, 0.09]
    arm_dofs = list(hsr._hsr_arm_dofs_idx_local)
    motor_dof = _dof_idx(hsr, "hand_motor_joint")
    spring_dofs = [
        _dof_idx(hsr, "hand_l_spring_proximal_joint"),
        _dof_idx(hsr, "hand_r_spring_proximal_joint"),
    ]
    finger_links = [_link_idx(hsr, n) for n in HSR_FINGER_LINKS]
    obj_link_idx = int(obj.links[0].idx_local)
    gripper = hsr.get_gripper_batched()
    solver = GraspSolver(hsr, ee_link, scene, envs_all, arm_dofs, n_envs, dt=dt)

    dr = DomainRandomizer(
        scene=scene,
        config=args.config,
        hsr=hsr,
        entities={"floor": floor, "target_object": obj},
        seed=args.seed,
    )
    nom_arm_kp = hsr.get_dofs_kp(dofs_idx_local=arm_dofs, envs_idx=envs_all).clone()
    nom_motor_lo, nom_motor_hi = hsr.get_dofs_force_range(dofs_idx_local=[motor_dof], envs_idx=envs_all)
    nom_motor_lo, nom_motor_hi = nom_motor_lo.clone(), nom_motor_hi.clone()

    # 1. Controlled 8-env ablation (pad/slice if n_envs != 8)
    scene.reset()
    dr.restore_nominal()
    obj.set_pos(torch.tensor([[0.38, 0.0, 0.04]] * n_envs, device=gs.device), envs_idx=envs_all, zero_velocity=True)

    ablation_defs = [
        ("nominal(m=0.1,f=1/1)", 0.10, 1.0, 1.0, 1.0, 1.0),
        ("light(m=0.05,f=1/1)", 0.05, 1.0, 1.0, 1.0, 1.0),
        ("heavy(m=1.5,f=1/1)", 1.50, 1.0, 1.0, 1.0, 1.0),
        ("obj_only_low_f(m=0.3,f=0.02/1.0)", 0.30, 0.02, 1.0, 1.0, 1.0),
        ("coupled_low_f(m=0.3,f=0.02/0.02)", 0.30, 0.02, 0.02, 1.0, 1.0),
        ("coupled_high_f(m=0.5,f=2.0/2.0)", 0.50, 2.0, 2.0, 1.0, 1.0),
        ("weak_arm_kp(m=1.0,kp=0.1x)", 1.00, 1.0, 1.0, 0.10, 1.0),
        ("weak_gripper_flim(m=0.8,flim=0.20x)", 0.80, 1.0, 1.0, 1.0, 0.20),
    ]
    rows = [ablation_defs[i % len(ablation_defs)] for i in range(n_envs)]
    obj.set_mass(torch.tensor([r[1] for r in rows], device=gs.device), envs_idx=envs_all)
    obj.set_friction_ratio(torch.tensor([[r[2]] for r in rows], device=gs.device), links_idx_local=[obj_link_idx], envs_idx=envs_all)
    hsr.set_friction_ratio(
        torch.tensor([[r[3]] for r in rows], device=gs.device).expand(n_envs, len(finger_links)).contiguous(),
        links_idx_local=finger_links,
        envs_idx=envs_all,
    )
    kp_scale = torch.tensor([[r[4]] for r in rows], device=gs.device)
    hsr.set_dofs_kp((nom_arm_kp * kp_scale).contiguous(), dofs_idx_local=arm_dofs, envs_idx=envs_all)
    flim_scale = torch.tensor([[r[5]] for r in rows], device=gs.device)
    hsr.set_dofs_force_range(
        (nom_motor_lo * flim_scale).contiguous(),
        (nom_motor_hi * flim_scale).contiguous(),
        dofs_idx_local=[motor_dof],
        envs_idx=envs_all,
    )
    ablation_run = _run_pick(scene, hsr, obj, solver, gripper, arm_dofs, motor_dof, spring_dofs, ee_link, envs_all, n_envs, dt)
    ablation_table = [
        {
            "env": i,
            "label": rows[i][0],
            "mass_kg": rows[i][1],
            "obj_friction_ratio": rows[i][2],
            "finger_friction_ratio": rows[i][3],
            "arm_kp_scale": rows[i][4],
            "gripper_flim_scale": rows[i][5],
            "ee_err_pre_m": ablation_run["ee_err_pre_m"][i],
            "ee_err_lift_m": ablation_run["ee_err_lift_m"][i],
            "dz_m": ablation_run["dz_m"][i],
            "lifted": bool(ablation_run["lifted"][i]),
            "arm_lift_delta_m": ablation_run["arm_lift_delta_m"][i],
            "motor_ctrl_force_nm": ablation_run["motor_ctrl_force_nm"][i],
            "spring_pos_rad": ablation_run["spring_pos_rad"][i],
            "spring_ctrl_force_nm": ablation_run["spring_ctrl_force_nm"][i],
            "measured_force_n": ablation_run["measured_force_n"][i],
        }
        for i in range(n_envs)
    ]

    # 2. YAML-driven randomized rollout (also measure steady-state setter latency)
    scene.reset()
    dr.restore_nominal()
    obj.set_pos(torch.tensor([[0.38, 0.0, 0.04]] * n_envs, device=gs.device), envs_idx=envs_all, zero_velocity=True)
    dr.randomize(visual=False, physics=True)  # warmup JIT
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    dr_snap = dr.randomize(visual=False, physics=True)
    torch.cuda.synchronize()
    dr_latency_ms = (time.perf_counter() - t0) * 1000.0
    rand_run = _run_pick(scene, hsr, obj, solver, gripper, arm_dofs, motor_dof, spring_dofs, ee_link, envs_all, n_envs, dt)

    report = {
        "object": args.object,
        "config": str(Path(args.config)),
        "n_envs": n_envs,
        "seed": args.seed,
        "dr_steady_state_latency_ms": dr_latency_ms,
        "ablation": ablation_table,
        "randomized": {
            "success_rate": float(np.mean(rand_run["lifted"])),
            "n_success": int(np.sum(rand_run["lifted"])),
            "dz_m": rand_run["dz_m"],
            "lifted": rand_run["lifted"],
            "arm_lift_delta_m": rand_run["arm_lift_delta_m"],
            "ee_err_pre_m": rand_run["ee_err_pre_m"],
            "ee_err_lift_m": rand_run["ee_err_lift_m"],
            "params": dr_snap,
        },
    }
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("[grasp_dr] Ablation results:")
    for r in ablation_table:
        s_pos = r["spring_pos_rad"]
        s_cf = r["spring_ctrl_force_nm"]
        print(
            f"  env{r['env']} {r['label']:36s} err_pre={r['ee_err_pre_m']:.3f}m "
            f"err_lift={r['ee_err_lift_m']:.3f}m dz={r['dz_m']:+.4f}m "
            f"lifted={r['lifted']!s:5s} arm_dl={r['arm_lift_delta_m']:+.4f}m "
            f"m_cf={r['motor_ctrl_force_nm']:+.3f}Nm "
            f"s_pos=({s_pos[0]:+.4f},{s_pos[1]:+.4f}) "
            f"s_cf=({s_cf[0]:+.3f},{s_cf[1]:+.3f})Nm "
            f"meas={r['measured_force_n']:.2f}N"
        )
    print(
        f"[grasp_dr] Randomized ({n_envs} envs): "
        f"{report['randomized']['n_success']}/{n_envs} lifted "
        f"(DR latency={dr_latency_ms:.2f} ms)"
    )

    del scene
    gc.collect()
    gs.destroy()


if __name__ == "__main__":
    main()
