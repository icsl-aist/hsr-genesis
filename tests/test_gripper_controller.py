"""Unit and GPU integration tests for gripper spring PD, force estimation, and PID control."""

from __future__ import annotations

import gc
from pathlib import Path

import genesis as gs
import numpy as np
import pytest
import torch

from hsr_genesis.gripper_controller import (
    ActionState,
    ApplyForceGoal,
    DEFAULT_HAND_ARM_LENGTH,
    DEFAULT_HAND_SPRING_COEFF,
    HSRBGripperApplyForceAction,
    HSRBGripperApplyForceActionBatch,
    HSRBGripperApplyForceConfig,
    HrhGripperApplyForceCalculator,
    HrhGripperApplyForceCalculatorBatch,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
URDF_PATH = REPO_ROOT / "data" / "urdf" / "hsrb4s.urdf"
MODELS_DIR = REPO_ROOT / "data" / "tmc_wrs_gazebo" / "tmc_wrs_gazebo_worlds" / "models"


def _ensure_gpu_init() -> None:
    if not getattr(gs, "_initialized", False):
        gs.init(backend=gs.gpu, precision="32", logging_level="warning")


def _require_gpu_backend() -> None:
    if gs.backend == gs.cpu or not torch.cuda.is_available():
        pytest.skip("Batched HSR gripper GPU test requires GPU backend")


class _FakeGripperHW:
    def __init__(self, motor_pos: float = 0.6, motor_vel: float = 0.0, spring_pos: float = 0.0) -> None:
        self.motor_pos = float(motor_pos)
        self.motor_vel = float(motor_vel)
        self.left_spring = float(spring_pos)
        self.right_spring = float(spring_pos)
        self.last_cmd: float | None = None
        self.cmds: list[float] = []

    def get_motor_position(self) -> float:
        return self.motor_pos

    def get_motor_velocity(self) -> float:
        return self.motor_vel

    def get_left_spring_position(self) -> float:
        return self.left_spring

    def get_right_spring_position(self) -> float:
        return self.right_spring

    def command_motor_position(self, position: float) -> None:
        self.last_cmd = float(position)
        self.cmds.append(self.last_cmd)


class _FakeGripperBatchHW:
    def __init__(self, n_envs: int, device: str = "cpu") -> None:
        self.device = device
        self.motor_pos = torch.zeros(n_envs, dtype=torch.float32, device=device)
        self.motor_vel = torch.zeros(n_envs, dtype=torch.float32, device=device)
        self.left_spring = torch.zeros(n_envs, dtype=torch.float32, device=device)
        self.right_spring = torch.zeros(n_envs, dtype=torch.float32, device=device)
        self.last_cmd: torch.Tensor | None = None

    def get_motor_position(self, *, envs_idx=None) -> torch.Tensor:
        return self.motor_pos[envs_idx] if envs_idx is not None else self.motor_pos

    def get_motor_velocity(self, *, envs_idx=None) -> torch.Tensor:
        return self.motor_vel[envs_idx] if envs_idx is not None else self.motor_vel

    def get_left_spring_position(self, *, envs_idx=None) -> torch.Tensor:
        return self.left_spring[envs_idx] if envs_idx is not None else self.left_spring

    def get_right_spring_position(self, *, envs_idx=None) -> torch.Tensor:
        return self.right_spring[envs_idx] if envs_idx is not None else self.right_spring

    def command_motor_position(self, position: torch.Tensor, *, envs_idx) -> None:
        self.last_cmd = position.clone()


def test_force_calculator_defaults_and_overrides(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(gs, "device", "cpu", raising=False)
    monkeypatch.setattr(gs, "tc_float", torch.float32, raising=False)

    calc = HrhGripperApplyForceCalculator()
    calc_b = HrhGripperApplyForceCalculatorBatch()

    assert calc.hand_spring_coeff == pytest.approx(DEFAULT_HAND_SPRING_COEFF)
    assert calc.arm_length == pytest.approx(DEFAULT_HAND_ARM_LENGTH)
    assert calc.hand_spring_coeff == pytest.approx(100.0)
    assert calc.arm_length == pytest.approx(0.07)
    assert calc_b.hand_spring_coeff == pytest.approx(100.0)
    assert calc_b.arm_length == pytest.approx(0.07)

    spring_pos = 0.0056
    expected = spring_pos * 100.0 / 0.07
    assert calc.get_current_force(0.5, spring_pos, spring_pos) == pytest.approx(expected, rel=1e-6)
    got_b = calc_b.get_current_force(
        torch.tensor([0.5]), torch.tensor([spring_pos]), torch.tensor([spring_pos])
    )
    assert float(got_b[0]) == pytest.approx(expected, rel=1e-5)

    # Explicit constructor keyword overrides
    calc_kw = HrhGripperApplyForceCalculator(hand_spring_coeff=80.0, arm_length=0.05)
    calc_b_kw = HrhGripperApplyForceCalculatorBatch(hand_spring_coeff=80.0, arm_length=0.05)
    expected_kw = spring_pos * 80.0 / 0.05
    assert calc_kw.get_current_force(0.5, spring_pos, spring_pos) == pytest.approx(expected_kw, rel=1e-6)
    assert float(
        calc_b_kw.get_current_force(
            torch.tensor([0.5]), torch.tensor([spring_pos]), torch.tensor([spring_pos])
        )[0]
    ) == pytest.approx(expected_kw, rel=1e-5)

    # YAML calibration file overrides both keys
    calib_path = tmp_path / "gripper_calib.yaml"
    calib_path.write_text("hand_spring: 120.0\narm_length: 0.08\n", encoding="utf-8")
    calc_yaml = HrhGripperApplyForceCalculator(str(calib_path))
    calc_b_yaml = HrhGripperApplyForceCalculatorBatch(str(calib_path))
    expected_yaml = spring_pos * 120.0 / 0.08
    assert calc_yaml.hand_spring_coeff == pytest.approx(120.0)
    assert calc_yaml.arm_length == pytest.approx(0.08)
    assert calc_yaml.get_current_force(0.5, spring_pos, spring_pos) == pytest.approx(expected_yaml, rel=1e-6)
    assert float(
        calc_b_yaml.get_current_force(
            torch.tensor([0.5]), torch.tensor([spring_pos]), torch.tensor([spring_pos])
        )[0]
    ) == pytest.approx(expected_yaml, rel=1e-5)


def test_apply_force_derivative_sign_and_unilateral_ierr(monkeypatch) -> None:
    monkeypatch.setattr(gs, "device", "cpu", raising=False)
    monkeypatch.setattr(gs, "tc_float", torch.float32, raising=False)

    # 1. Derivative sign check: when current_force jumps above current_lpf with P=I=0, D>0,
    # delta must be positive (braking / opening), NOT negative.
    cfg_d = HSRBGripperApplyForceConfig(
        force_control_pgain=0.0,
        force_control_igain=0.0,
        force_control_dgain=0.1,
        force_ierr_max=150.0,
        force_lpf_coeff=0.5,
    )
    hw_d = _FakeGripperHW(motor_pos=0.5, spring_pos=0.007)  # F = 10.0 N
    act_d = HSRBGripperApplyForceAction(hw_d, config=cfg_d)
    act_d.set_goal(ApplyForceGoal(effort=5.0))
    act_d.step(0.02)
    assert hw_d.last_cmd is not None
    # lpf = 0.5 * 10.0 = 5.0; current - lpf = +5.0; delta = +0.5 -> cmd = 1.0
    assert hw_d.last_cmd == pytest.approx(1.0, rel=1e-6)

    hw_db = _FakeGripperBatchHW(n_envs=1, device="cpu")
    hw_db.motor_pos[:] = 0.5
    hw_db.left_spring[:] = 0.007
    hw_db.right_spring[:] = 0.007
    act_db = HSRBGripperApplyForceActionBatch(hw_db, n_envs=1, config=cfg_d)
    act_db.set_goal(
        effort=torch.tensor([5.0]),
        active_mask=torch.tensor([True]),
        env_ids=torch.tensor([0]),
    )
    act_db.step(0.02, env_ids=torch.tensor([0]))
    assert hw_db.last_cmd is not None
    assert float(hw_db.last_cmd[0]) == pytest.approx(hw_d.last_cmd, rel=1e-6)

    # 2. Unilateral integral clamp for ref_force >= 0 and single vs batch parity
    cfg = HSRBGripperApplyForceConfig()
    hw_s = _FakeGripperHW(motor_pos=0.5, spring_pos=0.01)  # ~14.29 N > ref 3.0 N
    hw_b = _FakeGripperBatchHW(n_envs=1, device="cpu")
    hw_b.motor_pos[:] = 0.5
    hw_b.left_spring[:] = 0.01
    hw_b.right_spring[:] = 0.01

    act_s = HSRBGripperApplyForceAction(hw_s, config=cfg)
    act_b = HSRBGripperApplyForceActionBatch(hw_b, n_envs=1, config=cfg)
    act_s.set_goal(ApplyForceGoal(effort=3.0))
    act_b.set_goal(
        effort=torch.tensor([3.0]),
        active_mask=torch.tensor([True]),
        env_ids=torch.tensor([0]),
    )
    for _ in range(10):
        act_s.step(0.02)
        act_b.step(0.02, env_ids=torch.tensor([0]))
        assert act_s._force_ierr <= 0.0
        assert float(act_b._force_ierr[0]) <= 0.0
        assert float(hw_b.last_cmd[0]) == pytest.approx(hw_s.last_cmd, rel=1e-6)

    # 3. Closed-loop convergence on a simple spring-contact fake plant
    q_contact = 0.52
    motor_pos = 0.60
    hw_p = _FakeGripperHW(motor_pos=motor_pos, spring_pos=0.0)
    act_p = HSRBGripperApplyForceAction(hw_p, config=HSRBGripperApplyForceConfig(stall_timeout=0.5))
    act_p.set_goal(ApplyForceGoal(effort=5.0))
    status = None
    for _ in range(250):
        status = act_p.step(0.02)
        assert hw_p.last_cmd is not None
        prev_pos = hw_p.motor_pos
        # Simple first-order motor tracking toward command
        hw_p.motor_pos = hw_p.motor_pos + 0.25 * (hw_p.last_cmd - hw_p.motor_pos)
        hw_p.motor_vel = (hw_p.motor_pos - prev_pos) / 0.02
        # Passive spring deflection proportional to over-closure into the object
        # (reflecting motor kp=10, spring kp=100, two fingers -> ~0.05 ratio)
        defl = max(0.0, (q_contact - hw_p.motor_pos) * 0.05)
        hw_p.left_spring = defl
        hw_p.right_spring = defl

    assert status is not None
    assert status.state == ActionState.SUCCEEDED
    assert abs(act_p._current_force_lpf - 5.0) < 0.1


def test_gripper_spring_pd_force_tracking_and_torque_limits() -> None:
    _ensure_gpu_init()
    _require_gpu_backend()
    from hsr_genesis.analytic_ik import JOINT_ORDER
    from hsr_genesis.base_controller import Trajectory
    from hsr_genesis.grasp_planning import GraspSolver
    from hsr_genesis.hsr_rigid_entity import HSRBURDF, JointTrajectory
    from hsr_genesis.sdf_parser import load_sdf_model

    n_envs = 5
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
        show_FPS=False,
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
    motor_dof = int(hsr.get_joint("hand_motor_joint").dofs_idx_local[0])
    spring_dofs = [
        int(hsr.get_joint("hand_l_spring_proximal_joint").dofs_idx_local[0]),
        int(hsr.get_joint("hand_r_spring_proximal_joint").dofs_idx_local[0]),
    ]

    # Check default force ranges applied by _hsr_apply_default_gains().
    m_lo, m_hi = hsr.get_dofs_force_range(dofs_idx_local=[motor_dof], envs_idx=envs_all)
    s_lo, s_hi = hsr.get_dofs_force_range(dofs_idx_local=spring_dofs, envs_idx=envs_all)
    assert torch.allclose(m_lo, torch.full_like(m_lo, -2.0), atol=1e-4)
    assert torch.allclose(m_hi, torch.full_like(m_hi, 2.0), atol=1e-4)
    assert torch.allclose(s_lo, torch.full_like(s_lo, -7.0), atol=1e-4)
    assert torch.allclose(s_hi, torch.full_like(s_hi, 7.0), atol=1e-4)

    # Explicitly reset scene to verify spring PD hold is re-applied after reset().
    scene.reset()
    obj.set_pos(
        torch.tensor([[0.38, 0.0, 0.04]] * n_envs, device=gs.device, dtype=gs.tc_float),
        envs_idx=envs_all,
        zero_velocity=True,
    )

    # env0: nominal (motor=2.0 Nm, spring=7.0 Nm, m=0.8 kg, effort=8.0 N)
    # env1: nominal lower target (motor=2.0 Nm, spring=7.0 Nm, m=0.2 kg, effort=3.0 N)
    # env2: weak motor 0.20x (0.40 Nm, m=0.8 kg, effort=8.0 N)
    # env3: very weak motor 0.02x (0.04 Nm, m=0.8 kg, effort=8.0 N)
    # env4: weak spring 0.02x (0.14 Nm, m=0.8 kg, effort=8.0 N)
    obj.set_mass(torch.tensor([0.8, 0.2, 0.8, 0.8, 0.8], device=gs.device), envs_idx=envs_all)
    motor_lim = torch.tensor([[2.0], [2.0], [0.40], [0.04], [2.0]], device=gs.device, dtype=gs.tc_float)
    spring_lim = torch.tensor(
        [[7.0, 7.0], [7.0, 7.0], [7.0, 7.0], [7.0, 7.0], [0.14, 0.14]],
        device=gs.device,
        dtype=gs.tc_float,
    )
    hsr.set_dofs_force_range(-motor_lim, motor_lim, dofs_idx_local=[motor_dof], envs_idx=envs_all)
    hsr.set_dofs_force_range(-spring_lim, spring_lim, dofs_idx_local=spring_dofs, envs_idx=envs_all)

    ee_link = hsr.get_link("hand_palm_link")
    hsr.end_effector_offset = [0.0, 0.0, 0.09]
    arm_dofs = list(hsr._hsr_arm_dofs_idx_local)
    gripper = hsr.get_gripper_batched()
    solver = GraspSolver(hsr, ee_link, scene, envs_all, arm_dofs, n_envs, dt=dt)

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

    efforts = torch.tensor([8.0, 3.0, 8.0, 8.0, 8.0], device=gs.device, dtype=gs.tc_float)
    gripper.set_apply_force_goal(
        effort=efforts,
        active_mask=torch.ones(n_envs, device=gs.device, dtype=torch.bool),
        envs_idx=envs_all,
    )
    grasp_status = {}
    for _ in range(180):
        grasp_status = gripper.step_apply_force(dt, envs_idx=envs_all)
        hsr.step_whole_body_trajectory_batched(dt, envs_idx=envs_all)
        scene.step()

    m_cf = hsr.get_dofs_control_force(dofs_idx_local=[motor_dof], envs_idx=envs_all)[:, 0].detach().cpu().tolist()
    s_pos = hsr.get_dofs_position(dofs_idx_local=spring_dofs, envs_idx=envs_all).detach().cpu().tolist()
    s_cf = hsr.get_dofs_control_force(dofs_idx_local=spring_dofs, envs_idx=envs_all).detach().cpu().tolist()
    meas = grasp_status["measured_force"].detach().cpu().tolist()

    lift = obj_pos.clone()
    lift[:, 2] = 0.30
    _move(lift, 1.5, init_qpos=hsr.get_qpos(envs_idx=envs_all), move_base=False, hold_gripper=True)

    for _ in range(50):
        gripper.step_apply_force(dt, envs_idx=envs_all)
        hsr.step_whole_body_trajectory_batched(dt, envs_idx=envs_all)
        scene.step()

    dz = (obj.get_pos(envs_idx=envs_all)[:, 2] - obj_z0).detach().cpu().tolist()

    # env0: nominal 0.8 kg, 8.0 N
    assert dz[0] > 0.15, f"env0 nominal failed to lift: dz={dz[0]}"
    assert s_cf[0][0] < -0.2 and s_cf[0][1] < -0.2, f"env0 springs inactive: s_cf={s_cf[0]}"
    assert s_pos[0][0] < 0.05 and s_pos[0][1] < 0.05, f"env0 springs hit limit: s_pos={s_pos[0]}"
    assert abs(meas[0] - 8.0) < 0.5, f"env0 force tracking error: meas={meas[0]}"
    assert abs(m_cf[0] - (s_cf[0][0] + s_cf[0][1])) < 0.15, (
        f"env0 motor/spring torque mismatch: m_cf={m_cf[0]}, s_cf={s_cf[0]}"
    )

    # env1: nominal 0.2 kg, 3.0 N
    assert dz[1] > 0.15, f"env1 nominal 3N failed to lift: dz={dz[1]}"
    assert abs(meas[1] - 3.0) < 0.5, f"env1 force tracking error: meas={meas[1]}"
    assert abs(m_cf[1]) < 0.7, f"env1 motor torque unexpectedly high: m_cf={m_cf[1]}"

    # env2: weak motor 0.20x (0.40 Nm)
    assert abs(m_cf[2] - (-0.40)) < 0.02, f"env2 motor torque did not saturate at -0.40 Nm: m_cf={m_cf[2]}"
    assert dz[2] < 0.05, f"env2 weak motor (0.40 Nm) unexpectedly lifted 0.8 kg brick: dz={dz[2]}"

    # env3: very weak motor 0.02x (0.04 Nm)
    assert abs(m_cf[3] - (-0.04)) < 0.01, f"env3 motor torque did not saturate at -0.04 Nm: m_cf={m_cf[3]}"
    assert dz[3] < 0.05, f"env3 very weak motor (0.04 Nm) unexpectedly lifted: dz={dz[3]}"

    # env4: weak spring 0.02x (0.14 Nm)
    assert min(s_cf[4][0], s_cf[4][1]) <= -0.135, f"env4 spring torque did not saturate at -0.14 Nm: s_cf={s_cf[4]}"
    assert dz[4] < 0.05, f"env4 weak spring (0.14 Nm) unexpectedly lifted: dz={dz[4]}"

    del scene
    gc.collect()
