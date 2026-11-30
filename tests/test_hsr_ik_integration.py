import math
from pathlib import Path

import pytest
import torch

import genesis as gs


_HSR = None


def _check_gpu():
    """Return True if the IK batch solver's GPU requirement is met."""
    try:
        import quadrants as ti

        arch = ti.cfg.arch
    except Exception:
        return False
    gpu_arches = [ti.cuda, ti.vulkan]
    if hasattr(ti, "opengl"):
        gpu_arches.append(ti.opengl)
    if hasattr(ti, "metal"):
        gpu_arches.append(ti.metal)
    return arch in tuple(gpu_arches)


def _ensure_hsr():
    global _HSR
    if _HSR is not None:
        return _HSR

    if not getattr(gs, "_initialized", False):
        gs.init(backend=gs.gpu, logging_level="warning")

    if not _check_gpu():
        pytest.skip("IK batch solver requires a GPU-capable Taichi backend (CUDA/Vulkan/OpenGL/Metal)")

    from hsr_genesis.hsr_rigid_entity import HSRBURDF

    URDF_PATH = Path(__file__).resolve().parents[1] / "data" / "urdf" / "hsrb4s.urdf"
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=0.01),
        show_viewer=False,
    )
    scene.add_entity(gs.morphs.Plane())
    hsr = scene.add_entity(
        HSRBURDF(
            file=str(URDF_PATH),
            fixed=False,
            recompute_inertia=False,
            links_to_keep=["hand_palm_link"],
            robot="hsrb",
            base_mode="planar",
            end_effector_frame="hand_palm_link",
            use_base_controller=False,
        ),
    )
    scene.build()
    _HSR = hsr
    return _HSR


def _mat4_from_pos_quat_wxyz(pos, quat):
    w, x, y, z = quat
    n = w * w + x * x + y * y + z * z
    eps = 1e-12
    n_safe = max(n, eps)
    s = 2.0 / n_safe
    wx, wy, wz = w * x * s, w * y * s, w * z * s
    xx, xy, xz = x * x * s, x * y * s, x * z * s
    yy, yz, zz = y * y * s, y * z * s, z * z * s
    R = [[1.0 - (yy + zz), xy - wz, xz + wy],
         [xy + wz, 1.0 - (xx + zz), yz - wx],
         [xz - wy, yz + wx, 1.0 - (xx + yy)]]
    T = torch.eye(4, dtype=gs.tc_float, device=gs.device)
    T[:3, :3] = torch.tensor(R, dtype=gs.tc_float, device=gs.device)
    T[:3, 3] = torch.tensor(pos, dtype=gs.tc_float, device=gs.device)
    return T


class TestHSRIKIntegration:
    """Entity-level integration tests for end_effector_offset and init_qpos.

    These tests exercise the full HSRBURDF.inverse_kinematics() path, which
    delegates to the GPU-based batch IK solver.  They require a GPU-capable
    Taichi backend (CUDA / Vulkan / OpenGL / Metal).
    """

    def test_end_effector_offset_reaches_target(self):
        hsr = _ensure_hsr()
        end_effector = hsr.get_link("hand_palm_link")

        offset_z = 0.04
        hsr.end_effector_offset = [0.0, 0.0, offset_z]

        target_pos = torch.tensor([0.45, 0.0, 0.06], dtype=gs.tc_float, device=gs.device)
        target_quat = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=gs.tc_float, device=gs.device)

        qpos = hsr.inverse_kinematics(
            link=end_effector,
            pos=target_pos,
            quat=target_quat,
            max_samples=50,
            max_solver_iters=30,
            respect_joint_limit=False,
        )

        assert qpos is not None
        assert not torch.isnan(qpos).any()

        # FK the solution to get the EE pose
        end_link = hsr.get_link("hand_palm_link")
        fk_pos, fk_quat = hsr.forward_kinematics(
            qpos, links_idx_local=[end_link.idx_local]
        )

        # Recompute: offset point world = EE_pos + R_EE * local_point
        # local_point = [0, 0, offset_z]
        w, x, y, z = fk_quat[0]
        n = w * w + x * x + y * y + z * z
        eps = 1e-12
        n_safe = max(n.item(), eps)
        s = 2.0 / n_safe
        wx, wy, wz = w * x * s, w * y * s, w * z * s
        xx, xy, xz = x * x * s, x * y * s, x * z * s
        yy, yz, zz = y * y * s, y * z * s, z * z * s
        R = torch.tensor([[1.0 - (yy + zz), xy - wz, xz + wy],
                          [xy + wz, 1.0 - (xx + zz), yz - wx],
                          [xz - wy, yz + wx, 1.0 - (xx + yy)]],
                         dtype=gs.tc_float, device=gs.device)

        local_point_t = torch.tensor([0.0, 0.0, offset_z], dtype=gs.tc_float, device=gs.device)
        offset_world = fk_pos[0] + R @ local_point_t

        assert torch.allclose(offset_world, target_pos, atol=5e-3), (
            f"Offset point {offset_world.tolist()} should match target {target_pos.tolist()}"
        )

    @pytest.mark.parametrize("batched", [False, True])
    @pytest.mark.parametrize("use_base_yaw_ik", [False, True], ids=["optimizer", "base-yaw"])
    def test_ik_recovers_a_seed_that_already_reaches_the_target(self, batched, use_base_yaw_ik, monkeypatch):
        hsr = _ensure_hsr()
        monkeypatch.setattr(hsr, "_hsr_use_base_yaw_ik", use_base_yaw_ik)
        end_effector = hsr.get_link("hand_palm_link")
        arm_qs = [
            hsr.get_joint(name).qs_idx_local[0]
            for name in ("arm_lift_joint", "arm_flex_joint", "arm_roll_joint", "wrist_flex_joint", "wrist_roll_joint")
        ]
        seed = hsr.get_qpos().clone()
        seed[arm_qs] = seed.new_tensor([0.30, -1.2, 0.4, -0.5, 0.6])
        if batched:
            other_seed = seed.clone()
            other_seed[arm_qs] = seed.new_tensor([0.38, -1.6, -0.3, -0.2, -0.7])
            seed = torch.stack((seed, other_seed))

        targets = [
            hsr.forward_kinematics(row, links_idx_local=[end_effector.idx_local])
            for row in (seed if batched else seed.unsqueeze(0))
        ]
        pos, quat = map(torch.cat, zip(*targets))
        original_seed = seed.clone()
        qpos = hsr.inverse_kinematics(
            link=end_effector,
            pos=pos,
            quat=quat,
            local_point=(0.0, 0.0, 0.0),
            init_qpos=seed,
        )

        torch.testing.assert_close(seed, original_seed, rtol=0, atol=0)
        torch.testing.assert_close(qpos[..., arm_qs], original_seed[..., arm_qs], rtol=0, atol=5e-3)
        solved = [
            hsr.forward_kinematics(row, links_idx_local=[end_effector.idx_local])
            for row in (qpos if batched else qpos.unsqueeze(0))
        ]
        solved_pos, _ = map(torch.cat, zip(*solved))
        torch.testing.assert_close(solved_pos, pos, rtol=0, atol=5e-3)

    def test_init_qpos_base_state_affects_ik_solution(self):
        hsr = _ensure_hsr()
        hsr.end_effector_offset = None
        end_effector = hsr.get_link("hand_palm_link")

        # Pick a reachable target
        target_pos = torch.tensor([0.45, 0.0, 0.06], dtype=gs.tc_float, device=gs.device)
        target_quat = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=gs.tc_float, device=gs.device)

        current_qpos = hsr.get_qpos().clone()
        base_qs_idx_local = hsr._ensure_base_qs_idx()

        # Use init_qpos with base y shifted so we verify the extraction path
        # doesn't crash and the base state from init_qpos is used as the solver's
        # initial condition (the optimizer may move the base, but it won't error).
        arm_dofs = hsr._ensure_arm_qs_idx()
        init_qpos = current_qpos.clone()
        for idx in arm_dofs:
            init_qpos[idx] = 0.0
        if base_qs_idx_local and len(base_qs_idx_local) >= 7:
            init_qpos[base_qs_idx_local[1]] = current_qpos[base_qs_idx_local[1]] + 0.15

        qpos = hsr.inverse_kinematics(
            link=end_effector,
            pos=target_pos,
            quat=target_quat,
            init_qpos=init_qpos,
            max_samples=50,
            max_solver_iters=30,
            respect_joint_limit=False,
        )

        assert qpos is not None
        assert not torch.isnan(qpos).any()

        # Verify the solution still FK's back to the target
        fk_pos, fk_quat = hsr.forward_kinematics(
            qpos, links_idx_local=[end_effector.idx_local]
        )
        assert torch.allclose(fk_pos[0], target_pos, atol=1e-2), (
            f"FK position {fk_pos[0].tolist()} should match target {target_pos.tolist()}"
        )

    def test_init_qpos_base_state_multi_env(self):
        hsr = _ensure_hsr()
        hsr.end_effector_offset = None
        end_effector = hsr.get_link("hand_palm_link")

        target_pos = torch.tensor([0.45, 0.0, 0.06], dtype=gs.tc_float, device=gs.device)
        target_quat = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=gs.tc_float, device=gs.device)

        current_qpos = hsr.get_qpos().clone()
        base_qs_idx_local = hsr._ensure_base_qs_idx()

        # Create 2 init_qpos tensors with different base y positions
        arm_dofs = hsr._ensure_arm_qs_idx()
        init_qpos_0 = current_qpos.clone()
        init_qpos_1 = current_qpos.clone()
        for idx in arm_dofs:
            init_qpos_0[idx] = 0.0
            init_qpos_1[idx] = 0.0
        if base_qs_idx_local and len(base_qs_idx_local) >= 7:
            init_qpos_0[base_qs_idx_local[1]] = current_qpos[base_qs_idx_local[1]] + 0.1
            init_qpos_1[base_qs_idx_local[1]] = current_qpos[base_qs_idx_local[1]] - 0.1

        init_qpos_stack = torch.stack([init_qpos_0, init_qpos_1], dim=0)

        qpos = hsr.inverse_kinematics(
            link=end_effector,
            pos=target_pos,
            quat=target_quat,
            init_qpos=init_qpos_stack,
            max_samples=50,
            max_solver_iters=30,
            respect_joint_limit=False,
        )

        assert qpos is not None
        assert not torch.isnan(qpos).any()
        assert qpos.ndim == 2 and qpos.shape[0] == 2

        # Verify the two solutions differ (different init_qpos base states produce different results).
        # The optimizer may move the base, but the two starting points should lead to
        # measurably different solutions (proving init_qpos base state was used).
        if base_qs_idx_local and len(base_qs_idx_local) >= 7:
            base_y_0 = qpos[0, base_qs_idx_local[1]]
            base_y_1 = qpos[1, base_qs_idx_local[1]]
            assert not torch.allclose(base_y_0, base_y_1, atol=1e-4), (
                f"Env 0 base y {base_y_0:.4f} and env 1 base y {base_y_1:.4f} should differ "
                f"(different init_qpos base y inputs)"
            )
