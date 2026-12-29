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
    HSRBGenesisGripperInterface,
    HSRBGenesisGripperInterfaceBatch,
    HSRBGripperApplyForceAction,
    HSRBGripperApplyForceActionBatch,
    HSRBGripperApplyForceConfig,
    HSRBGripperController,
    HSRBGripperControllerBatch,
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


class _FakeJoint:
    def __init__(self, dof_idx: int) -> None:
        self.dofs_idx_local = [dof_idx]


class _FakeSolver:
    def __init__(self, n_envs: int) -> None:
        self.n_envs = int(n_envs)


class _FakeGripperEntity:
    def __init__(self, *, spring_stiffness: float = 140.0, n_envs: int = 0) -> None:
        self._joints = {
            "hand_motor_joint": _FakeJoint(0),
            "hand_l_spring_proximal_joint": _FakeJoint(1),
            "hand_r_spring_proximal_joint": _FakeJoint(2),
        }
        self._hsr_hand_spring_stiffness = spring_stiffness
        self._solver = _FakeSolver(n_envs)
        self.events: list[tuple] = []

    def get_joint(self, name: str) -> _FakeJoint:
        return self._joints[name]

    def get_dofs_position(self, *, dofs_idx_local, envs_idx=None) -> torch.Tensor:
        if envs_idx is None:
            return torch.zeros((len(dofs_idx_local),), dtype=torch.float32)
        if isinstance(envs_idx, int):
            return torch.zeros((len(dofs_idx_local),), dtype=torch.float32)
        return torch.zeros((len(envs_idx), len(dofs_idx_local)), dtype=torch.float32)

    def control_dofs_position(self, position, *, dofs_idx_local, envs_idx=None) -> None:
        pos_t = position.detach().clone() if isinstance(position, torch.Tensor) else torch.tensor(position)
        self.events.append(("control", list(dofs_idx_local), tuple(pos_t.shape), pos_t, envs_idx))


class _FakeGripperEntityWithHooks(_FakeGripperEntity):
    def _hsr_apply_default_gains(self) -> None:
        self.events.append(("gains",))

    def _hsr_apply_spring_hold(self, *, envs_idx=None) -> None:
        self.events.append(("spring_hold", envs_idx))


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


def test_force_calculator_calibration_table_asymmetry_and_missing_file(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(gs, "device", "cpu", raising=False)
    monkeypatch.setattr(gs, "tc_float", torch.float32, raising=False)

    # 1. Asymmetric left/right spring averaging without calibration tables
    calc = HrhGripperApplyForceCalculator()
    calc_b = HrhGripperApplyForceCalculatorBatch()
    expected_asym = 0.5 * (0.008 + 0.004) * 100.0 / 0.07
    assert calc.get_current_force(0.5, 0.008, 0.004) == pytest.approx(expected_asym, rel=1e-6)
    got_asym_b = calc_b.get_current_force(
        torch.tensor([0.5]), torch.tensor([0.008]), torch.tensor([0.004])
    )
    assert float(got_asym_b[0]) == pytest.approx(expected_asym, rel=1e-5)

    # 2. Piecewise-linear YAML calibration tables (below range, mid-segment, zero clamp)
    calib_path = tmp_path / "calib_tables.yaml"
    calib_path.write_text(
        "hand_spring: 100.0\n"
        "arm_length: 0.07\n"
        "hand_left_force:\n"
        "  - [0.2, 1.0]\n"
        "  - [0.6, 3.0]\n"
        "hand_right_force:\n"
        "  - [0.2, 0.5]\n"
        "  - [0.6, 2.5]\n",
        encoding="utf-8",
    )
    calc_t = HrhGripperApplyForceCalculator(str(calib_path))
    calc_tb = HrhGripperApplyForceCalculatorBatch(str(calib_path))

    cases = [
        # Below table range (motor=0.1 < 0.2): internal force = (1.0, 0.5)
        (
            0.1,
            0.002,
            0.002,
            0.5 * (max(0.0, 0.002 * 100.0 / 0.07 - 1.0) + max(0.0, 0.002 * 100.0 / 0.07 - 0.5)),
        ),
        # Mid-segment (motor=0.4): linearly interpolated internal force = (2.0, 1.5)
        (
            0.4,
            0.0035,
            0.0028,
            0.5 * (max(0.0, 0.0035 * 100.0 / 0.07 - 2.0) + max(0.0, 0.0028 * 100.0 / 0.07 - 1.5)),
        ),
        # Zero spring deflection: clamps to 0.0 (non-negative)
        (0.4, 0.0, 0.0, 0.0),
    ]
    for motor, l_sp, r_sp, expected in cases:
        val_s = calc_t.get_current_force(motor, l_sp, r_sp)
        val_b = float(
            calc_tb.get_current_force(
                torch.tensor([motor]), torch.tensor([l_sp]), torch.tensor([r_sp])
            )[0]
        )
        assert val_s == pytest.approx(expected, rel=1e-5, abs=1e-6)
        assert val_b == pytest.approx(val_s, rel=1e-5, abs=1e-6)

    # 3. Missing calibration file keeps default constants without raising
    missing = tmp_path / "does_not_exist.yaml"
    calc_m = HrhGripperApplyForceCalculator(str(missing))
    calc_mb = HrhGripperApplyForceCalculatorBatch(str(missing))
    assert calc_m.hand_spring_coeff == pytest.approx(100.0)
    assert calc_m.arm_length == pytest.approx(0.07)
    assert calc_mb.hand_spring_coeff == pytest.approx(100.0)
    assert calc_mb.arm_length == pytest.approx(0.07)


def test_controller_inherits_entity_spring_stiffness_and_overrides(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(gs, "device", "cpu", raising=False)
    monkeypatch.setattr(gs, "tc_float", torch.float32, raising=False)

    entity = _FakeGripperEntity(spring_stiffness=140.0, n_envs=2)
    hw_s = HSRBGenesisGripperInterface(entity)
    ctrl_s = HSRBGripperController(hw_s)
    ctrl_b = HSRBGripperControllerBatch(entity, n_envs=2)

    assert ctrl_s.apply_force_action.calculator.hand_spring_coeff == pytest.approx(140.0)
    assert ctrl_s.apply_force_action.calculator.arm_length == pytest.approx(0.07)
    assert ctrl_b.apply_force_action.calculator.hand_spring_coeff == pytest.approx(140.0)
    assert ctrl_b.apply_force_action.calculator.arm_length == pytest.approx(0.07)

    # YAML config overrides entity spring stiffness
    calib_path = tmp_path / "override_spring.yaml"
    calib_path.write_text("hand_spring: 125.0\n", encoding="utf-8")
    cfg = HSRBGripperApplyForceConfig(force_calib_data_path=str(calib_path))
    ctrl_sy = HSRBGripperController(hw_s, apply_force_config=cfg)
    ctrl_by = HSRBGripperControllerBatch(entity, n_envs=2, apply_force_config=cfg)
    assert ctrl_sy.apply_force_action.calculator.hand_spring_coeff == pytest.approx(125.0)
    assert ctrl_by.apply_force_action.calculator.hand_spring_coeff == pytest.approx(125.0)

    # Explicit calculator overrides both entity stiffness and YAML
    explicit_s = HrhGripperApplyForceCalculator(hand_spring_coeff=90.0, arm_length=0.05)
    explicit_b = HrhGripperApplyForceCalculatorBatch(hand_spring_coeff=90.0, arm_length=0.05)
    ctrl_se = HSRBGripperController(hw_s, apply_force_config=cfg, calculator=explicit_s)
    ctrl_be = HSRBGripperControllerBatch(entity, n_envs=2, apply_force_config=cfg, calculator=explicit_b)
    assert ctrl_se.apply_force_action.calculator is explicit_s
    assert ctrl_be.apply_force_action.calculator is explicit_b


def test_interface_commands_spring_zero_and_applies_default_gains(monkeypatch) -> None:
    monkeypatch.setattr(gs, "device", "cpu", raising=False)
    monkeypatch.setattr(gs, "tc_float", torch.float32, raising=False)

    # 1. With HSR hooks: single interface
    ent_s = _FakeGripperEntityWithHooks(n_envs=1)
    hw_s = HSRBGenesisGripperInterface(ent_s, envs_idx=0)
    hw_s.command_motor_position(0.45)
    assert len(ent_s.events) == 3
    assert ent_s.events[0] == ("gains",)
    assert ent_s.events[1] == ("spring_hold", [0])
    assert ent_s.events[2][0] == "control"
    assert ent_s.events[2][1] == [0]
    assert ent_s.events[2][4] == 0

    # 2. With HSR hooks: batch interface
    ent_b = _FakeGripperEntityWithHooks(n_envs=4)
    hw_b = HSRBGenesisGripperInterfaceBatch(ent_b)
    envs_idx = torch.tensor([1, 3], dtype=torch.int64)
    hw_b.command_motor_position(torch.tensor([0.4, 0.5]), envs_idx=envs_idx)
    assert len(ent_b.events) == 3
    assert ent_b.events[0] == ("gains",)
    assert ent_b.events[1][0] == "spring_hold"
    assert torch.equal(ent_b.events[1][1], envs_idx)
    assert ent_b.events[2][0] == "control"
    assert ent_b.events[2][1] == [0]
    assert torch.equal(ent_b.events[2][4], envs_idx)

    # 3. Fallback without _hsr_apply_spring_hold (n_envs=0 and n_envs>0)
    ent_fb0 = _FakeGripperEntity(n_envs=0)
    HSRBGenesisGripperInterface(ent_fb0).command_spring_zero()
    assert len(ent_fb0.events) == 1
    assert ent_fb0.events[0][0] == "control"
    assert ent_fb0.events[0][1] == [1, 2]
    assert ent_fb0.events[0][2] == (2,)
    assert torch.all(ent_fb0.events[0][3] == 0.0)

    ent_fb4 = _FakeGripperEntity(n_envs=4)
    HSRBGenesisGripperInterfaceBatch(ent_fb4).command_spring_zero(envs_idx=envs_idx)
    assert len(ent_fb4.events) == 1
    assert ent_fb4.events[0][0] == "control"
    assert ent_fb4.events[0][1] == [1, 2]
    assert ent_fb4.events[0][2] == (2, 2)
    assert torch.all(ent_fb4.events[0][3] == 0.0)
    assert torch.equal(ent_fb4.events[0][4], envs_idx)


def test_apply_force_open_slam_recovery_and_negative_effort_release(monkeypatch) -> None:
    monkeypatch.setattr(gs, "device", "cpu", raising=False)
    monkeypatch.setattr(gs, "tc_float", torch.float32, raising=False)

    # 1. Open-slam regression (single and batch): spike to 15 N, drop to 0 N, then contact plant
    q_contact = 0.50
    cfg = HSRBGripperApplyForceConfig(stall_timeout=0.5)
    hw_s = _FakeGripperHW(motor_pos=0.50, spring_pos=0.0105)  # 15.0 N
    hw_b = _FakeGripperBatchHW(n_envs=1, device="cpu")
    hw_b.motor_pos[:] = 0.50
    hw_b.left_spring[:] = 0.0105
    hw_b.right_spring[:] = 0.0105

    act_s = HSRBGripperApplyForceAction(hw_s, config=cfg)
    act_b = HSRBGripperApplyForceActionBatch(hw_b, n_envs=1, config=cfg)
    act_s.set_goal(ApplyForceGoal(effort=3.0))
    act_b.set_goal(
        effort=torch.tensor([3.0]),
        active_mask=torch.tensor([True]),
        env_ids=torch.tensor([0]),
    )
    env0 = torch.tensor([0], dtype=torch.int64)
    cmds_s: list[float] = []
    cmds_b: list[float] = []

    for _ in range(8):
        act_s.step(0.02)
        act_b.step(0.02, env_ids=env0)
        assert act_s._force_ierr <= 0.0
        assert float(act_b._force_ierr[0]) <= 0.0
        cmds_s.append(float(hw_s.last_cmd))
        cmds_b.append(float(hw_b.last_cmd[0]))

    # Drop spring force to 0 for 1 step
    hw_s.left_spring = hw_s.right_spring = 0.0
    hw_b.left_spring[:] = hw_b.right_spring[:] = 0.0
    act_s.step(0.02)
    act_b.step(0.02, env_ids=env0)
    assert act_s._force_ierr <= 0.0
    assert float(act_b._force_ierr[0]) <= 0.0
    cmds_s.append(float(hw_s.last_cmd))
    cmds_b.append(float(hw_b.last_cmd[0]))

    # Run closed-loop fake spring contact plant for 200 steps
    for _ in range(200):
        act_s.step(0.02)
        act_b.step(0.02, env_ids=env0)
        assert act_s._force_ierr <= 0.0
        assert float(act_b._force_ierr[0]) <= 0.0
        cmds_s.append(float(hw_s.last_cmd))
        cmds_b.append(float(hw_b.last_cmd[0]))

        prev_s = hw_s.motor_pos
        hw_s.motor_pos = hw_s.motor_pos + 0.25 * (hw_s.last_cmd - hw_s.motor_pos)
        hw_s.motor_vel = (hw_s.motor_pos - prev_s) / 0.02
        defl_s = max(0.0, (q_contact - hw_s.motor_pos) * 0.05)
        hw_s.left_spring = hw_s.right_spring = defl_s

        prev_b = hw_b.motor_pos.clone()
        hw_b.motor_pos = hw_b.motor_pos + 0.25 * (hw_b.last_cmd - hw_b.motor_pos)
        hw_b.motor_vel = (hw_b.motor_pos - prev_b) / 0.02
        defl_b = torch.clamp((q_contact - hw_b.motor_pos) * 0.05, min=0.0)
        hw_b.left_spring = defl_b
        hw_b.right_spring = defl_b

    assert max(cmds_s) < 0.65
    assert max(cmds_b) < 0.65
    assert abs(act_s._current_force_lpf - 3.0) < 0.1
    assert abs(float(act_b._current_force_lpf[0]) - 3.0) < 0.1

    # 2. Negative effort release: positive integral error must be permitted up to +force_ierr_max
    hw_ns = _FakeGripperHW(motor_pos=0.50, spring_pos=0.0)
    hw_nb = _FakeGripperBatchHW(n_envs=1, device="cpu")
    hw_nb.motor_pos[:] = 0.50
    cfg_n = HSRBGripperApplyForceConfig(force_ierr_max=5.0)
    act_ns = HSRBGripperApplyForceAction(hw_ns, config=cfg_n)
    act_nb = HSRBGripperApplyForceActionBatch(hw_nb, n_envs=1, config=cfg_n)
    act_ns.set_goal(ApplyForceGoal(effort=-2.0))
    act_nb.set_goal(
        effort=torch.tensor([-2.0]),
        active_mask=torch.tensor([True]),
        env_ids=env0,
    )
    for _ in range(5):
        act_ns.step(0.02)
        act_nb.step(0.02, env_ids=env0)
    assert act_ns._force_ierr > 0.0
    assert act_ns._force_ierr == pytest.approx(5.0, rel=1e-6)
    assert float(act_nb._force_ierr[0]) == pytest.approx(5.0, rel=1e-6)


def test_apply_force_state_machine_batch_and_single(monkeypatch) -> None:
    monkeypatch.setattr(gs, "device", "cpu", raising=False)
    monkeypatch.setattr(gs, "tc_float", torch.float32, raising=False)

    # 1. 4-env batch state machine: SUCCEEDED (8N), SUCCEEDED (3N), ABORTED (capped 2.8N), inactive
    n_envs = 4
    q_contact = 0.52
    cfg = HSRBGripperApplyForceConfig(stall_timeout=0.4)
    hw_b = _FakeGripperBatchHW(n_envs=n_envs, device="cpu")
    hw_b.motor_pos[:] = 0.60
    hw_b.motor_pos[3] = 0.77
    act_b = HSRBGripperApplyForceActionBatch(hw_b, n_envs=n_envs, config=cfg)
    act_b.set_goal(
        effort=torch.tensor([8.0, 3.0, 8.0]),
        active_mask=torch.tensor([True, True, True]),
        do_control_stop=False,
        env_ids=torch.tensor([0, 1, 2]),
    )
    act_b.set_goal(
        effort=torch.tensor([5.0]),
        active_mask=torch.tensor([False]),
        do_control_stop=True,
        env_ids=torch.tensor([3]),
    )

    env_all = torch.arange(n_envs, dtype=torch.int64)
    cap_defl_env2 = 2.8 * 0.07 / 100.0
    stall_pos_env2 = q_contact - cap_defl_env2 / 0.05
    out = {}
    for _ in range(400):
        out = act_b.step(0.02, env_ids=env_all)
        prev = hw_b.motor_pos.clone()
        hw_b.motor_pos = hw_b.motor_pos + 0.25 * (hw_b.last_cmd - hw_b.motor_pos)
        hw_b.motor_pos[2] = torch.clamp(hw_b.motor_pos[2], min=stall_pos_env2)
        hw_b.motor_vel = (hw_b.motor_pos - prev) / 0.02
        defl = torch.clamp((q_contact - hw_b.motor_pos) * 0.05, min=0.0)
        defl[2] = torch.clamp(defl[2], max=cap_defl_env2)
        defl[3] = 0.0
        hw_b.left_spring = defl.clone()
        hw_b.right_spring = defl.clone()

    assert int(out["state"][0]) == int(ActionState.SUCCEEDED)
    assert bool(out["result_stalled"][0]) is True
    assert abs(float(out["result_effort"][0]) - 8.0) < 0.1

    assert int(out["state"][1]) == int(ActionState.SUCCEEDED)
    assert bool(out["result_stalled"][1]) is True
    assert abs(float(out["result_effort"][1]) - 3.0) < 0.1

    assert int(out["state"][2]) == int(ActionState.ABORTED)
    assert bool(out["result_stalled"][2]) is True
    assert abs(float(out["result_effort"][2]) - 2.8) < 0.15

    assert float(act_b._maintained_position[3]) == pytest.approx(0.77, rel=1e-6)
    assert float(act_b._current_force_lpf[3]) == 0.0
    assert float(act_b._force_ierr[3]) == 0.0

    # Batch cancel and re-goal reset
    act_b.cancel(env_ids=torch.tensor([0]))
    assert int(act_b._state[0]) == int(ActionState.CANCELED)
    act_b.set_goal(
        effort=torch.tensor([4.0]),
        active_mask=torch.tensor([True]),
        env_ids=torch.tensor([0]),
    )
    assert int(act_b._state[0]) == int(ActionState.RUNNING)
    assert float(act_b._force_ierr[0]) == 0.0
    assert float(act_b._current_force_lpf[0]) == 0.0
    assert float(act_b._last_force_sample[0]) == 0.0

    # 2. Single do_control_stop=False keeps regulating after SUCCEEDED; True stops updating
    def _run_to_success(do_control_stop: bool):
        hw = _FakeGripperHW(motor_pos=0.60, spring_pos=0.0)
        act = HSRBGripperApplyForceAction(hw, config=cfg)
        act.set_goal(ApplyForceGoal(effort=3.0, do_control_stop=do_control_stop))
        st = None
        for _ in range(250):
            st = act.step(0.02)
            prev = hw.motor_pos
            hw.motor_pos = hw.motor_pos + 0.25 * (hw.last_cmd - hw.motor_pos)
            hw.motor_vel = (hw.motor_pos - prev) / 0.02
            defl = max(0.0, (q_contact - hw.motor_pos) * 0.05)
            hw.left_spring = hw.right_spring = defl
            if st.state == ActionState.SUCCEEDED:
                break
        assert st is not None and st.state == ActionState.SUCCEEDED
        return hw, act

    hw_keep, act_keep = _run_to_success(do_control_stop=False)
    cmd_before_keep = hw_keep.last_cmd
    hw_keep.left_spring = hw_keep.right_spring = 0.0005  # sudden force drop
    act_keep.step(0.02)
    assert hw_keep.last_cmd < cmd_before_keep  # actively closes further to restore force

    hw_stop, act_stop = _run_to_success(do_control_stop=True)
    n_cmds_stop = len(hw_stop.cmds)
    hw_stop.left_spring = hw_stop.right_spring = 0.0005
    act_stop.step(0.02)
    assert len(hw_stop.cmds) == n_cmds_stop  # stops commanding after completion

    # Single cancel and re-goal reset
    act_keep.cancel()
    assert act_keep._state == ActionState.CANCELED
    act_keep.set_goal(ApplyForceGoal(effort=4.0))
    assert act_keep._state == ActionState.RUNNING
    assert act_keep._force_ierr == 0.0
    assert act_keep._current_force_lpf == 0.0
    assert act_keep._last_force_sample == 0.0


def test_gripper_spring_pd_and_force_control_single_env_genesis() -> None:
    if not getattr(gs, "_initialized", False):
        gs.init(backend=gs.cpu, precision="32", logging_level="warning")
    from hsr_genesis.hsr_rigid_entity import HSRBURDF

    dt = 0.02
    scene = gs.Scene(
        show_viewer=False,
        sim_options=gs.options.SimOptions(dt=dt, substeps=4),
        rigid_options=gs.options.RigidOptions(use_gjk_collision=True),
        show_FPS=False,
    )
    scene.add_entity(gs.morphs.Plane(), name="floor")
    hsr = scene.add_entity(
        HSRBURDF(
            file=str(URDF_PATH),
            fixed=True,
            recompute_inertia=False,
            links_to_keep=["hand_palm_link", "hand_l_finger_tip_frame", "hand_r_finger_tip_frame"],
            robot="hsrb",
            base_mode="planar",
            end_effector_frame="hand_palm_link",
            use_base_controller=False,
        ),
        name="hsr",
    )
    box = scene.add_entity(
        gs.morphs.Box(pos=(2.0, 0.0, 0.5), size=(0.04, 0.035, 0.08), fixed=True),
        name="test_block",
    )
    scene.build()
    hsr._hsr_apply_default_gains()

    motor_dof = int(hsr.get_joint("hand_motor_joint").dofs_idx_local[0])
    spring_dofs = [
        int(hsr.get_joint("hand_l_spring_proximal_joint").dofs_idx_local[0]),
        int(hsr.get_joint("hand_r_spring_proximal_joint").dofs_idx_local[0]),
    ]
    arm_dofs = list(hsr._hsr_arm_dofs_idx_local)
    arm_zeros = torch.zeros((len(arm_dofs),), device=gs.device, dtype=gs.tc_float)
    park_pos = torch.tensor([2.0, 0.0, 0.5], device=gs.device, dtype=gs.tc_float)
    open_cmd = torch.tensor([1.1], device=gs.device, dtype=gs.tc_float)

    def _open_hand_and_hold_arm(steps: int = 15) -> None:
        hsr.set_dofs_position(open_cmd, dofs_idx_local=[motor_dof])
        hsr.control_dofs_position(open_cmd, dofs_idx_local=[motor_dof])
        hsr.control_dofs_position(arm_zeros, dofs_idx_local=arm_dofs)
        for _ in range(steps):
            scene.step()

    # A. Default gains & torque limits (regression against URDF +/-100 Nm)
    m_kp = hsr.get_dofs_kp(dofs_idx_local=[motor_dof]).reshape(-1)
    m_lo, m_hi = hsr.get_dofs_force_range(dofs_idx_local=[motor_dof])
    s_kp = hsr.get_dofs_kp(dofs_idx_local=spring_dofs).reshape(-1)
    s_kv = hsr.get_dofs_kv(dofs_idx_local=spring_dofs).reshape(-1)
    s_lo, s_hi = hsr.get_dofs_force_range(dofs_idx_local=spring_dofs)
    assert torch.allclose(m_kp, torch.tensor([10.0], device=gs.device), atol=1e-4)
    assert torch.allclose(m_lo.reshape(-1), torch.tensor([-2.0], device=gs.device), atol=1e-4)
    assert torch.allclose(m_hi.reshape(-1), torch.tensor([2.0], device=gs.device), atol=1e-4)
    assert torch.allclose(s_kp, torch.tensor([100.0, 100.0], device=gs.device), atol=1e-4)
    assert torch.allclose(s_kv, torch.tensor([10.0, 10.0], device=gs.device), atol=1e-4)
    assert torch.allclose(s_lo.reshape(-1), torch.tensor([-7.0, -7.0], device=gs.device), atol=1e-4)
    assert torch.allclose(s_hi.reshape(-1), torch.tensor([7.0, 7.0], device=gs.device), atol=1e-4)

    hw = HSRBGenesisGripperInterface(hsr)
    ctrl = HSRBGripperController(hw, apply_force_config=HSRBGripperApplyForceConfig(stall_timeout=1.5))

    # B. Free-air closing after scene.reset(): before opposing fingertips touch (m_pos > 0.05),
    # springs remain unloaded with no phantom grasp force.
    scene.reset()
    box.set_pos(park_pos)
    _open_hand_and_hold_arm(15)
    ctrl.set_apply_force_goal(ApplyForceGoal(effort=5.0))
    for _ in range(60):
        ctrl.step_apply_force(dt)
        scene.step()
    m_pos_air = float(hsr.get_dofs_position(dofs_idx_local=[motor_dof]).reshape(-1)[0])
    s_pos_air = hsr.get_dofs_position(dofs_idx_local=spring_dofs).reshape(-1).detach().cpu().tolist()
    meas_air = ctrl.apply_force_action._current_force_lpf
    assert m_pos_air > 0.05, f"Fingers already closed past free-air travel: m_pos={m_pos_air}"
    assert max(abs(x) for x in s_pos_air) < 0.005, f"Springs deflected in free air: {s_pos_air}"
    assert meas_air < 0.5, f"Phantom grasp force in free air: {meas_air}"

    # C. Contact force tracking after scene.reset() (single-env 3.0 N, then batched 5.0 N)
    scene.reset()
    box.set_pos(park_pos)
    _open_hand_and_hold_arm(15)
    l_tip = hsr.get_link("hand_l_finger_tip_frame").get_pos().reshape(-1)
    r_tip = hsr.get_link("hand_r_finger_tip_frame").get_pos().reshape(-1)
    gap = float((l_tip - r_tip).norm().item())
    assert gap > 0.038, f"Opened fingertip gap too small for 0.035 m block: gap={gap}"
    mid = 0.5 * (l_tip + r_tip)

    # Reset wipes ctrl_mode to FORCE; do NOT call _hsr_apply_spring_hold() manually here.
    scene.reset()
    box.set_pos(park_pos)
    _open_hand_and_hold_arm(15)
    box.set_pos(mid)

    ctrl.set_apply_force_goal(ApplyForceGoal(effort=3.0))
    st_3n = None
    meas_tail_3n: list[float] = []
    for s in range(180):
        st_3n = ctrl.step_apply_force(dt)
        scene.step()
        if s >= 155:
            meas_tail_3n.append(float(ctrl.apply_force_action._current_force_lpf))

    m_cf_3n = float(hsr.get_dofs_control_force(dofs_idx_local=[motor_dof]).reshape(-1)[0])
    s_pos_3n = hsr.get_dofs_position(dofs_idx_local=spring_dofs).reshape(-1).detach().cpu().tolist()
    s_cf_3n = hsr.get_dofs_control_force(dofs_idx_local=spring_dofs).reshape(-1).detach().cpu().tolist()
    meas_3n = float(ctrl.apply_force_action._current_force_lpf)
    std_3n = float(np.std(meas_tail_3n))
    assert s_cf_3n[0] < -0.10 and s_cf_3n[1] < -0.10, f"Springs inactive after reset: s_cf={s_cf_3n}"
    assert 0.0005 < 0.5 * (s_pos_3n[0] + s_pos_3n[1]) < 0.05, f"Unexpected spring pos: s_pos={s_pos_3n}"
    assert abs(meas_3n - 3.0) < 0.4, f"3.0 N tracking error: meas={meas_3n}"
    assert std_3n < 0.25, f"3.0 N grasp force oscillating: std={std_3n}"
    assert abs(m_cf_3n - (s_cf_3n[0] + s_cf_3n[1])) < 0.15, (
        f"motor/spring torque mismatch at 3.0 N: m_cf={m_cf_3n}, s_cf={s_cf_3n}"
    )
    assert st_3n is not None and st_3n.state == ActionState.SUCCEEDED

    # Batched controller on n_envs=0 tracking 5.0 N
    gripper_b = hsr.get_gripper_batched()
    gripper_b.set_apply_force_goal(
        effort=torch.tensor([5.0], device=gs.device, dtype=gs.tc_float),
        active_mask=torch.tensor([True], device=gs.device, dtype=torch.bool),
        envs_idx=[0],
    )
    status_5n = {}
    for _ in range(120):
        status_5n = gripper_b.step_apply_force(dt, envs_idx=[0])
        scene.step()
    m_cf_5n = float(hsr.get_dofs_control_force(dofs_idx_local=[motor_dof]).reshape(-1)[0])
    s_cf_5n = hsr.get_dofs_control_force(dofs_idx_local=spring_dofs).reshape(-1).detach().cpu().tolist()
    meas_5n = float(status_5n["measured_force"][0])
    assert abs(meas_5n - 5.0) < 0.4, f"5.0 N tracking error: meas={meas_5n}"
    assert m_cf_5n < -0.55, f"5.0 N motor torque too small: m_cf={m_cf_5n}"
    assert s_cf_5n[0] < -0.20 and s_cf_5n[1] < -0.20, f"5.0 N springs inactive: s_cf={s_cf_5n}"
    assert abs(m_cf_5n - (s_cf_5n[0] + s_cf_5n[1])) < 0.15, (
        f"motor/spring torque mismatch at 5.0 N: m_cf={m_cf_5n}, s_cf={s_cf_5n}"
    )

    # D. Motor torque cap (+/-0.20 Nm)
    ctrl_cap = HSRBGripperController(hw, apply_force_config=HSRBGripperApplyForceConfig(stall_timeout=0.5))
    hsr.set_dofs_force_range(
        torch.tensor([-0.20], device=gs.device, dtype=gs.tc_float),
        torch.tensor([0.20], device=gs.device, dtype=gs.tc_float),
        dofs_idx_local=[motor_dof],
    )
    ctrl_cap.set_apply_force_goal(ApplyForceGoal(effort=8.0))
    st_mcap = None
    for _ in range(100):
        st_mcap = ctrl_cap.step_apply_force(dt)
        scene.step()
    m_cf_mcap = float(hsr.get_dofs_control_force(dofs_idx_local=[motor_dof]).reshape(-1)[0])
    meas_mcap = float(ctrl_cap.apply_force_action._current_force_lpf)
    assert abs(m_cf_mcap - (-0.20)) < 0.02, f"Motor torque not capped at -0.20 Nm: m_cf={m_cf_mcap}"
    assert meas_mcap < 2.2, f"Motor-capped grasp force unexpectedly high: meas={meas_mcap}"
    assert st_mcap is not None and st_mcap.state == ActionState.ABORTED

    # E. Spring torque cap (+/-0.14 Nm, 0.02x of 7.0 Nm)
    hsr.set_dofs_force_range(
        torch.tensor([-2.0], device=gs.device, dtype=gs.tc_float),
        torch.tensor([2.0], device=gs.device, dtype=gs.tc_float),
        dofs_idx_local=[motor_dof],
    )
    hsr.set_dofs_force_range(
        torch.tensor([-0.14, -0.14], device=gs.device, dtype=gs.tc_float),
        torch.tensor([0.14, 0.14], device=gs.device, dtype=gs.tc_float),
        dofs_idx_local=spring_dofs,
    )
    ctrl_cap.set_apply_force_goal(ApplyForceGoal(effort=8.0))
    for _ in range(100):
        ctrl_cap.step_apply_force(dt)
        scene.step()
    s_cf_scap = hsr.get_dofs_control_force(dofs_idx_local=spring_dofs).reshape(-1).detach().cpu().tolist()
    assert -0.145 <= min(s_cf_scap[0], s_cf_scap[1]) <= -0.135, (
        f"Spring torque not capped at -0.14 Nm: s_cf={s_cf_scap}"
    )

    del scene
    gc.collect()


def test_gripper_spring_pd_force_tracking_and_torque_limits() -> None:
    _ensure_gpu_init()
    _require_gpu_backend()
    from hsr_genesis.analytic_ik import JOINT_ORDER
    from hsr_genesis.base_controller import Trajectory
    from hsr_genesis.grasp_planning import GraspSolver
    from hsr_genesis.hsr_rigid_entity import HSRBURDF, JointTrajectory
    from hsr_genesis.sdf_parser import load_sdf_model

    n_envs = 6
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
    # env5: light object (motor=2.0 Nm, spring=7.0 Nm, m=0.05 kg, effort=8.0 N)
    obj.set_mass(torch.tensor([0.8, 0.2, 0.8, 0.8, 0.8, 0.05], device=gs.device), envs_idx=envs_all)
    motor_lim = torch.tensor([[2.0], [2.0], [0.40], [0.04], [2.0], [2.0]], device=gs.device, dtype=gs.tc_float)
    spring_lim = torch.tensor(
        [[7.0, 7.0], [7.0, 7.0], [7.0, 7.0], [7.0, 7.0], [0.14, 0.14], [7.0, 7.0]],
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

    efforts = torch.tensor([8.0, 3.0, 8.0, 8.0, 8.0, 8.0], device=gs.device, dtype=gs.tc_float)
    gripper.set_apply_force_goal(
        effort=efforts,
        active_mask=torch.ones(n_envs, device=gs.device, dtype=torch.bool),
        envs_idx=envs_all,
    )
    grasp_status = {}
    meas_tail: list[list[float]] = []
    for s in range(180):
        grasp_status = gripper.step_apply_force(dt, envs_idx=envs_all)
        hsr.step_whole_body_trajectory_batched(dt, envs_idx=envs_all)
        scene.step()
        if s >= 150:
            meas_tail.append(grasp_status["measured_force"].detach().cpu().tolist())

    meas_std = np.std(np.asarray(meas_tail, dtype=np.float64), axis=0).tolist()
    m_cf = hsr.get_dofs_control_force(dofs_idx_local=[motor_dof], envs_idx=envs_all)[:, 0].detach().cpu().tolist()
    s_pos = hsr.get_dofs_position(dofs_idx_local=spring_dofs, envs_idx=envs_all).detach().cpu().tolist()
    s_cf = hsr.get_dofs_control_force(dofs_idx_local=spring_dofs, envs_idx=envs_all).detach().cpu().tolist()
    meas = grasp_status["measured_force"].detach().cpu().tolist()

    lift = obj_pos.clone()
    lift[:, 2] = 0.30
    _move(lift, 1.5, init_qpos=hsr.get_qpos(envs_idx=envs_all), move_base=False, hold_gripper=True)

    hold_status = {}
    for _ in range(50):
        hold_status = gripper.step_apply_force(dt, envs_idx=envs_all)
        hsr.step_whole_body_trajectory_batched(dt, envs_idx=envs_all)
        scene.step()

    s_cf_hold = hsr.get_dofs_control_force(dofs_idx_local=spring_dofs, envs_idx=envs_all).detach().cpu().tolist()
    meas_hold = hold_status["measured_force"].detach().cpu().tolist()
    dz = (obj.get_pos(envs_idx=envs_all)[:, 2] - obj_z0).detach().cpu().tolist()

    # env0: nominal 0.8 kg, 8.0 N
    assert dz[0] > 0.15, f"env0 nominal failed to lift: dz={dz[0]}"
    assert s_cf[0][0] < -0.2 and s_cf[0][1] < -0.2, f"env0 springs inactive: s_cf={s_cf[0]}"
    assert s_pos[0][0] < 0.05 and s_pos[0][1] < 0.05, f"env0 springs hit limit: s_pos={s_pos[0]}"
    assert abs(meas[0] - 8.0) < 0.5, f"env0 force tracking error: meas={meas[0]}"
    assert meas_std[0] < 0.4, f"env0 steady-state force oscillating: std={meas_std[0]}"
    assert abs(m_cf[0] - (s_cf[0][0] + s_cf[0][1])) < 0.15, (
        f"env0 motor/spring torque mismatch: m_cf={m_cf[0]}, s_cf={s_cf[0]}"
    )
    assert s_cf_hold[0][0] < -0.2 and s_cf_hold[0][1] < -0.2, f"env0 springs inactive in hold: {s_cf_hold[0]}"
    assert abs(meas_hold[0] - 8.0) < 1.0, f"env0 hold force tracking error: meas_hold={meas_hold[0]}"

    # env1: nominal 0.2 kg, 3.0 N
    assert dz[1] > 0.15, f"env1 nominal 3N failed to lift: dz={dz[1]}"
    assert abs(meas[1] - 3.0) < 0.5, f"env1 force tracking error: meas={meas[1]}"
    assert meas_std[1] < 0.4, f"env1 steady-state force oscillating: std={meas_std[1]}"
    assert abs(m_cf[1]) < 0.7, f"env1 motor torque unexpectedly high: m_cf={m_cf[1]}"
    assert abs(meas_hold[1] - 3.0) < 0.8, f"env1 hold force tracking error: meas_hold={meas_hold[1]}"

    # env2: weak motor 0.20x (0.40 Nm)
    assert abs(m_cf[2] - (-0.40)) < 0.02, f"env2 motor torque did not saturate at -0.40 Nm: m_cf={m_cf[2]}"
    assert dz[2] < 0.05, f"env2 weak motor (0.40 Nm) unexpectedly lifted 0.8 kg brick: dz={dz[2]}"

    # env3: very weak motor 0.02x (0.04 Nm)
    assert abs(m_cf[3] - (-0.04)) < 0.01, f"env3 motor torque did not saturate at -0.04 Nm: m_cf={m_cf[3]}"
    assert dz[3] < 0.05, f"env3 very weak motor (0.04 Nm) unexpectedly lifted: dz={dz[3]}"

    # env4: weak spring 0.02x (0.14 Nm)
    assert min(s_cf[4][0], s_cf[4][1]) <= -0.135, f"env4 spring torque did not saturate at -0.14 Nm: s_cf={s_cf[4]}"
    assert dz[4] < 0.05, f"env4 weak spring (0.14 Nm) unexpectedly lifted: dz={dz[4]}"

    # env5: light object 0.05 kg, 8.0 N (regression guard against open-slam oscillation)
    assert dz[5] > 0.15, f"env5 light object failed to lift: dz={dz[5]}"
    assert s_cf[5][0] < -0.2 and s_cf[5][1] < -0.2, f"env5 springs inactive: s_cf={s_cf[5]}"
    assert s_pos[5][0] < 0.05 and s_pos[5][1] < 0.05, f"env5 springs hit limit: s_pos={s_pos[5]}"
    assert abs(meas[5] - 8.0) < 0.5, f"env5 force tracking error: meas={meas[5]}"
    assert meas_std[5] < 0.4, f"env5 steady-state force oscillating: std={meas_std[5]}"
    assert abs(meas_hold[5] - 8.0) < 1.0, f"env5 hold force tracking error: meas_hold={meas_hold[5]}"

    del scene
    gc.collect()


def test_physics_randomizer_captures_default_gripper_motor_torque_cap() -> None:
    _ensure_gpu_init()
    _require_gpu_backend()
    from hsr_genesis.domain_randomization.config import (
        BasePhysicsDRConfig,
        GraspRobotPhysicsDRConfig,
        JointGroupDRConfig,
        PhysicsDRConfig,
        RangeSpec,
    )
    from hsr_genesis.domain_randomization.physics import PhysicsRandomizer
    from hsr_genesis.hsr_rigid_entity import HSRBURDF

    n_envs = 2
    scene = gs.Scene(
        show_viewer=False,
        sim_options=gs.options.SimOptions(dt=0.02, substeps=4),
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
    scene.build(n_envs=n_envs, env_spacing=(4.0, 4.0))

    # Intentionally do NOT call hsr._hsr_apply_default_gains() before PhysicsRandomizer.
    cfg = PhysicsDRConfig(
        objects=(),
        grasp_robot=GraspRobotPhysicsDRConfig(
            enabled=True,
            arm_joints=JointGroupDRConfig(enabled=False),
            gripper_motor=JointGroupDRConfig(
                enabled=True,
                force_limit_scale=RangeSpec.uniform(0.2, 0.2),
            ),
        ),
        mobile_base=BasePhysicsDRConfig(enabled=False),
    )
    pr = PhysicsRandomizer(scene=scene, hsr=hsr, entities={}, config=cfg)

    envs_all = torch.arange(n_envs, device=gs.device, dtype=torch.int64)
    motor_dof = int(hsr.get_joint("hand_motor_joint").dofs_idx_local[0])
    spring_dofs = [
        int(hsr.get_joint("hand_l_spring_proximal_joint").dofs_idx_local[0]),
        int(hsr.get_joint("hand_r_spring_proximal_joint").dofs_idx_local[0]),
    ]

    assert hsr._hsr_default_gains_applied is True
    s_kp = hsr.get_dofs_kp(dofs_idx_local=spring_dofs, envs_idx=envs_all)
    s_lo, s_hi = hsr.get_dofs_force_range(dofs_idx_local=spring_dofs, envs_idx=envs_all)
    assert torch.allclose(s_kp, torch.full_like(s_kp, 100.0), atol=1e-4)
    assert torch.allclose(s_lo, torch.full_like(s_lo, -7.0), atol=1e-4)
    assert torch.allclose(s_hi, torch.full_like(s_hi, 7.0), atol=1e-4)

    pr.randomize(np.random.default_rng(0))
    m_lo_rand, m_hi_rand = hsr.get_dofs_force_range(dofs_idx_local=[motor_dof], envs_idx=envs_all)
    assert torch.allclose(m_lo_rand, torch.full_like(m_lo_rand, -0.40), atol=1e-3)
    assert torch.allclose(m_hi_rand, torch.full_like(m_hi_rand, 0.40), atol=1e-3)

    pr.restore_nominal()
    m_lo_nom, m_hi_nom = hsr.get_dofs_force_range(dofs_idx_local=[motor_dof], envs_idx=envs_all)
    assert torch.allclose(m_lo_nom, torch.full_like(m_lo_nom, -2.0), atol=1e-4)
    assert torch.allclose(m_hi_nom, torch.full_like(m_hi_nom, 2.0), atol=1e-4)

    del scene
    gc.collect()
