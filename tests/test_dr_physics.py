"""GPU tests for batched PhysicsRandomizer (grasping + mobile base)."""

from __future__ import annotations

import gc
import math
from pathlib import Path

import genesis as gs
import numpy as np
import pytest
import torch

from hsr_genesis.domain_randomization.config import (
    BasePhysicsDRConfig,
    GraspObjectPhysicsDRConfig,
    GraspRobotPhysicsDRConfig,
    JointGroupDRConfig,
    PhysicsDRConfig,
    RangeSpec,
)
from hsr_genesis.domain_randomization.physics import PhysicsRandomizer

REPO_ROOT = Path(__file__).resolve().parents[1]
URDF_PATH = REPO_ROOT / "data" / "urdf" / "hsrb4s.urdf"
MODELS_DIR = REPO_ROOT / "data" / "tmc_wrs_gazebo" / "tmc_wrs_gazebo_worlds" / "models"


def _ensure_gpu_init() -> None:
    if not getattr(gs, "_initialized", False):
        gs.init(backend=gs.gpu, precision="32", logging_level="warning")


def _require_gpu_backend() -> None:
    if gs.backend == gs.cpu or not torch.cuda.is_available():
        pytest.skip("Batched HSR physics DR test requires GPU backend")


def _yaw_from_quat_wxyz(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _wrap_pi(a: torch.Tensor) -> torch.Tensor:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def test_batched_physics_setter_getter_partial_reset_and_com_guard() -> None:
    _ensure_gpu_init()
    _require_gpu_backend()
    from hsr_genesis.hsr_rigid_entity import HSRBURDF
    from hsr_genesis.sdf_parser import load_sdf_model

    n_envs = 8
    scene = gs.Scene(
        show_viewer=False,
        sim_options=gs.options.SimOptions(dt=0.02, substeps=4),
        rigid_options=gs.options.RigidOptions(
            use_gjk_collision=True,
            batch_links_info=True,
            batch_dofs_info=True,
            batch_joints_info=True,
        ),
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
    brick_urdf = load_sdf_model(MODELS_DIR / "ycb_061_foam_brick")
    obj_align_false = scene.add_entity(
        gs.morphs.URDF(file=brick_urdf, pos=(0.40, 0.0, 0.05), fixed=False, align=False),
        name="target_object",
    )
    obj_align_true = scene.add_entity(
        gs.morphs.URDF(file=brick_urdf, pos=(0.65, 0.30, 0.05), fixed=False, align=True),
        name="aligned_object",
    )
    scene.build(n_envs=n_envs, env_spacing=(4.0, 4.0))
    hsr._hsr_apply_default_gains()
    hsr._hsr_apply_passive_wheel_friction()
    hsr._hsr_apply_high_friction_links()

    envs_all = torch.arange(n_envs, device=gs.device, dtype=torch.int64)
    nom_obj_mass = obj_align_false.get_mass(envs_idx=envs_all).clone()
    nom_base_mass = hsr.get_links_mass(
        links_idx_local=[int(hsr.get_link("base_footprint").idx_local)], envs_idx=envs_all
    ).clone()

    cfg = PhysicsDRConfig(
        objects=(
            GraspObjectPhysicsDRConfig(
                target="target_object",
                mass=RangeSpec.uniform(0.1, 1.4),
                com_offset_xyz=(
                    RangeSpec.uniform(-0.02, 0.02),
                    RangeSpec.uniform(-0.02, 0.02),
                    RangeSpec.uniform(-0.01, 0.01),
                ),
                friction_ratio=RangeSpec.uniform(0.1, 2.0),
                couple_gripper_friction=True,
            ),
        ),
        grasp_robot=GraspRobotPhysicsDRConfig(
            arm_joints=JointGroupDRConfig(
                enabled=True,
                kp_scale=RangeSpec.uniform(0.6, 1.4),
                kv_scale=RangeSpec.uniform(0.6, 1.4),
                damping=RangeSpec.uniform(0.1, 2.0),
                frictionloss=RangeSpec.uniform(0.0, 1.0),
                force_limit_scale=RangeSpec.uniform(0.5, 1.5),
            ),
            gripper_motor=JointGroupDRConfig(
                enabled=True,
                force_limit_scale=RangeSpec.uniform(0.5, 1.3),
            ),
        ),
        mobile_base=BasePhysicsDRConfig(
            wheel_friction_ratio=RangeSpec.uniform(0.2, 1.5),
            floor_friction_ratio=RangeSpec.uniform(0.5, 3.0),
            payload_mass_kg=RangeSpec.uniform(1.0, 20.0),
            base_com_offset_xyz=(
                RangeSpec.uniform(-0.04, 0.04),
                RangeSpec.uniform(-0.04, 0.04),
                RangeSpec.uniform(0.0, 0.05),
            ),
            drive_wheels=JointGroupDRConfig(
                enabled=True,
                kv_scale=RangeSpec.uniform(0.4, 1.4),
                damping=RangeSpec.uniform(0.0, 10.0),
                force_limit_scale=RangeSpec.uniform(0.4, 1.2),
            ),
        ),
    )

    pr = PhysicsRandomizer(
        scene=scene,
        hsr=hsr,
        entities={"floor": floor, "target_object": obj_align_false, "aligned_object": obj_align_true},
        config=cfg,
    )
    rng = np.random.default_rng(7)
    snap = pr.randomize(rng)
    assert snap["objects"]["target_object"]["com_applied"] is True
    assert snap["mobile_base"]["base_com_applied"] is True

    got_mass = obj_align_false.get_mass(envs_idx=envs_all)
    assert torch.allclose(got_mass, torch.tensor(snap["objects"]["target_object"]["mass_kg"], device=gs.device), atol=1e-4)

    # Partial restore must only affect specified envs.
    before_mass = got_mass.clone()
    pr.restore_nominal(envs_idx=[0, 3])
    after_mass = obj_align_false.get_mass(envs_idx=envs_all)
    assert torch.allclose(after_mass[[0, 3]], nom_obj_mass[[0, 3]], atol=1e-4)
    assert torch.allclose(after_mass[[1, 2, 4, 5, 6, 7]], before_mass[[1, 2, 4, 5, 6, 7]], atol=1e-6)

    # Restore all checks base mass back to nominal.
    pr.restore_nominal()
    base_mass_after = hsr.get_links_mass(
        links_idx_local=[int(hsr.get_link("base_footprint").idx_local)], envs_idx=envs_all
    )
    assert torch.allclose(base_mass_after, nom_base_mass, atol=1e-4)

    # Verify align=True COM handling: strict_com=False skips with warning, strict_com=True raises.
    pr_warn = PhysicsRandomizer(
        scene=scene,
        hsr=hsr,
        entities={"floor": floor, "aligned_object": obj_align_true},
        config=PhysicsDRConfig(
            objects=(
                GraspObjectPhysicsDRConfig(
                    target="aligned_object",
                    com_offset_xyz=(RangeSpec.uniform(-0.01, 0.01), RangeSpec.uniform(0.0, 0.0), RangeSpec.uniform(0.0, 0.0)),
                    strict_com=False,
                ),
            ),
            grasp_robot=GraspRobotPhysicsDRConfig(enabled=False),
            mobile_base=BasePhysicsDRConfig(enabled=False),
        ),
    )
    s_warn = pr_warn.randomize(rng)
    assert s_warn["objects"]["aligned_object"]["com_applied"] is False

    pr_strict = PhysicsRandomizer(
        scene=scene,
        hsr=hsr,
        entities={"floor": floor, "aligned_object": obj_align_true},
        config=PhysicsDRConfig(
            objects=(
                GraspObjectPhysicsDRConfig(
                    target="aligned_object",
                    com_offset_xyz=(RangeSpec.uniform(-0.01, 0.01), RangeSpec.uniform(0.0, 0.0), RangeSpec.uniform(0.0, 0.0)),
                    strict_com=True,
                ),
            ),
            grasp_robot=GraspRobotPhysicsDRConfig(enabled=False),
            mobile_base=BasePhysicsDRConfig(enabled=False),
        ),
    )
    with pytest.raises(gs.GenesisException):
        pr_strict.randomize(rng)

    # Base driving divergence check across 4 randomized wheel friction / torque / damping conditions.
    bc = hsr.get_base_controller()
    wheel_links = [int(hsr.get_link(n).idx_local) for n in ("base_r_drive_wheel_link", "base_l_drive_wheel_link")]
    wheel_dofs = [
        int(hsr.get_joint("base_r_drive_wheel_joint").dofs_idx_local[0]),
        int(hsr.get_joint("base_l_drive_wheel_joint").dofs_idx_local[0]),
    ]
    scene.reset()
    obj_align_false.set_pos(torch.tensor([[3.0, 3.0, 0.05]] * n_envs, device=gs.device), envs_idx=envs_all, zero_velocity=True)
    obj_align_true.set_pos(torch.tensor([[3.5, 3.0, 0.05]] * n_envs, device=gs.device), envs_idx=envs_all, zero_velocity=True)
    hsr.set_friction_ratio(
        torch.tensor([[1.0], [0.01], [1.0], [1.0], [1.0], [1.0], [1.0], [1.0]], device=gs.device).expand(n_envs, len(wheel_links)).contiguous(),
        links_idx_local=wheel_links,
        envs_idx=envs_all,
    )
    w_damp = torch.zeros((n_envs, len(wheel_dofs)), device=gs.device)
    w_damp[2] = 50.0
    hsr.set_dofs_damping(w_damp, dofs_idx_local=wheel_dofs, envs_idx=envs_all)

    for _ in range(5):
        scene.step()
    p0 = hsr.get_pos(envs_idx=envs_all).clone()
    cmd = torch.tensor([[0.3, 0.0, 0.0]] * n_envs, device=gs.device, dtype=gs.tc_float)
    for _ in range(60):
        bc.update_velocity_command_batch(cmd, envs_idx=envs_all)
        bc.step_batch(0.02, envs_idx=envs_all)
        scene.step()
    dx = hsr.get_pos(envs_idx=envs_all)[:, 0] - p0[:, 0]
    assert float(dx[0]) > 0.20
    assert float(dx[1]) < float(dx[0]) * 0.5  # severe wheel slip at friction ratio 0.01
    assert float(dx[2]) < float(dx[0]) * 0.6  # heavy damping slows drive

    del scene
    gc.collect()


def test_grasp_lift_coupled_friction_and_arm_kp() -> None:
    _ensure_gpu_init()
    _require_gpu_backend()
    from hsr_genesis.analytic_ik import JOINT_ORDER
    from hsr_genesis.base_controller import Trajectory
    from hsr_genesis.domain_randomization.physics import HSR_FINGER_LINKS
    from hsr_genesis.grasp_planning import GraspSolver
    from hsr_genesis.hsr_rigid_entity import HSRBURDF, JointTrajectory
    from hsr_genesis.sdf_parser import load_sdf_model

    n_envs = 4
    dt = 0.02
    scene = gs.Scene(
        show_viewer=False,
        sim_options=gs.options.SimOptions(dt=dt, substeps=4),
        rigid_options=gs.options.RigidOptions(
            use_gjk_collision=True,
            batch_links_info=True,
            batch_dofs_info=True,
            batch_joints_info=True,
        ),
    )
    scene.add_entity(gs.morphs.Plane(), name="floor")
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
    brick_urdf = load_sdf_model(MODELS_DIR / "ycb_061_foam_brick")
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
    motor_dof = int(hsr.get_joint("hand_motor_joint").dofs_idx_local[0])
    finger_links = [int(hsr.get_link(n).idx_local) for n in HSR_FINGER_LINKS]
    obj_link_idx = int(obj.links[0].idx_local)
    gripper = hsr.get_gripper_batched()
    solver = GraspSolver(hsr, ee_link, scene, envs_all, arm_dofs, n_envs, dt=dt)

    nom_arm_kp = hsr.get_dofs_kp(dofs_idx_local=arm_dofs, envs_idx=envs_all).clone()
    # env0: nominal, env1: obj_only_low_f, env2: coupled_low_f, env3: weak_arm_kp
    obj.set_mass(torch.tensor([0.10, 0.30, 0.30, 1.00], device=gs.device), envs_idx=envs_all)
    obj.set_friction_ratio(
        torch.tensor([[1.0], [0.02], [0.02], [1.0]], device=gs.device),
        links_idx_local=[obj_link_idx],
        envs_idx=envs_all,
    )
    hsr.set_friction_ratio(
        torch.tensor([[1.0], [1.0], [0.02], [1.0]], device=gs.device).expand(n_envs, len(finger_links)).contiguous(),
        links_idx_local=finger_links,
        envs_idx=envs_all,
    )
    kp_scale = torch.tensor([[1.0], [1.0], [1.0], [0.10]], device=gs.device)
    hsr.set_dofs_kp((nom_arm_kp * kp_scale).contiguous(), dofs_idx_local=arm_dofs, envs_idx=envs_all)

    solver.settle(50, hold_arm=True)
    obj_pos = obj.get_pos(envs_idx=envs_all).clone()
    obj_z0 = obj_pos[:, 2].clone()
    hand_quat = torch.tensor([0.0, 1.0, 0.0, 0.0], device=gs.device, dtype=gs.tc_float).unsqueeze(0).expand(n_envs, -1)
    hand_open = torch.ones((n_envs, 1), device=gs.device, dtype=gs.tc_float)

    def _move(goal_pos, duration, *, init_qpos=None, move_base=True, open_hand=False, hold_gripper=False):
        qpos, _ = solver.solve(goal_pos, init_qpos=init_qpos, hand_quat=hand_quat)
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
        for s in range(int(duration / dt) + 25):
            if open_hand and s == 0:
                hsr.control_dofs_position(hand_open, dofs_idx_local=[motor_dof], envs_idx=envs_all)
            if hold_gripper:
                gripper.step_apply_force(dt, envs_idx=envs_all)
            hsr.step_whole_body_trajectory_batched(dt, envs_idx=envs_all)
            scene.step()

    pre = obj_pos.clone()
    pre[:, 2] += 0.15
    _move(pre, 2.5, move_base=True, open_hand=True)

    grp = obj_pos.clone()
    grp[:, 2] += 0.02
    _move(grp, 1.5, init_qpos=hsr.get_qpos(envs_idx=envs_all), move_base=False)

    gripper.set_apply_force_goal(
        effort=torch.full((n_envs,), 3.0, device=gs.device, dtype=gs.tc_float),
        active_mask=torch.ones(n_envs, device=gs.device, dtype=torch.bool),
        envs_idx=envs_all,
    )
    for _ in range(180):
        gripper.step_apply_force(dt, envs_idx=envs_all)
        hsr.step_whole_body_trajectory_batched(dt, envs_idx=envs_all)
        scene.step()

    arm_l0 = hsr.get_dofs_position(dofs_idx_local=[arm_dofs[0]], envs_idx=envs_all)[:, 0].clone()
    lift = obj_pos.clone()
    lift[:, 2] = 0.30
    _move(lift, 1.5, init_qpos=hsr.get_qpos(envs_idx=envs_all), move_base=False, hold_gripper=True)

    for _ in range(50):
        gripper.step_apply_force(dt, envs_idx=envs_all)
        hsr.step_whole_body_trajectory_batched(dt, envs_idx=envs_all)
        scene.step()

    dz = (obj.get_pos(envs_idx=envs_all)[:, 2] - obj_z0).detach().cpu().tolist()
    arm_dl = (hsr.get_dofs_position(dofs_idx_local=[arm_dofs[0]], envs_idx=envs_all)[:, 0] - arm_l0).detach().cpu().tolist()

    assert dz[0] > 0.15, f"nominal failed to lift: dz={dz}"
    assert dz[1] > 0.15, f"obj_only_low_f should still lift under max() blending: dz={dz}"
    assert dz[2] < 0.05, f"coupled_low_f should slip/fail to lift: dz={dz}"
    assert arm_dl[3] < arm_dl[0] - 0.01, f"weak_arm_kp should sag relative to nominal: arm_dl={arm_dl}"

    del scene
    gc.collect()
