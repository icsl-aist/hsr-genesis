"""Batched GPU physics domain randomization for HSR grasping and mobile base.

Supports:
- Graspable/surrounding objects: mass / mass_scale, COM offset (requires
  ``align=False`` on single-link URDFs in Genesis 1.4.5), friction ratio
  (with optional gripper finger coupling to account for Genesis's
  ``max(fric_a, fric_b)`` contact friction blending), and initial pose jitter.
- HSR grasp robot: independent finger friction ratio and arm/gripper/spring
  DOF ``kp_scale``, ``kv_scale``, ``damping``, ``frictionloss``, ``armature``,
  and ``force_limit_scale``.
- HSR mobile base: drive wheel friction ratio, floor plane friction ratio,
  payload mass added to ``base_footprint`` (fallback ``base_link``), base COM
  offset, and drive-wheel / steering-joint DOF parameters.

License: BSD-3-Clause (see ``LICENSE.txt``).
"""

from __future__ import annotations

import fnmatch
import logging
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .config import GraspObjectPhysicsDRConfig, JointGroupDRConfig, PhysicsDRConfig, RangeSpec

logger = logging.getLogger(__name__)

HSR_ARM_JOINTS: tuple[str, ...] = (
    "arm_lift_joint",
    "arm_flex_joint",
    "arm_roll_joint",
    "wrist_flex_joint",
    "wrist_roll_joint",
)
HSR_GRIPPER_MOTOR_JOINTS: tuple[str, ...] = ("hand_motor_joint",)
HSR_GRIPPER_SPRING_JOINTS: tuple[str, ...] = (
    "hand_l_spring_proximal_joint",
    "hand_r_spring_proximal_joint",
)
HSR_DRIVE_WHEEL_JOINTS: tuple[str, ...] = (
    "base_r_drive_wheel_joint",
    "base_l_drive_wheel_joint",
)
HSR_STEER_JOINTS: tuple[str, ...] = ("base_roll_joint",)
HSR_FINGER_LINKS: tuple[str, ...] = (
    "hand_l_finger_tip_frame",
    "hand_r_finger_tip_frame",
    "hand_l_distal_link",
    "hand_r_distal_link",
)
HSR_DRIVE_WHEEL_LINKS: tuple[str, ...] = (
    "base_r_drive_wheel_link",
    "base_l_drive_wheel_link",
)
HSR_BASE_LINK_CANDIDATES: tuple[str, ...] = ("base_footprint", "base_link")

_MIN_MASS = 1e-3
_FRICTION_MIN = 0.01
_FRICTION_MAX = 5.0


def _first_int(val: Any) -> list[int]:
    if isinstance(val, (list, tuple)):
        return [int(v) for v in val]
    return [int(val)]


def _normalize_envs_idx(envs_idx: Any, n_envs: int, device: Any) -> torch.Tensor:
    if envs_idx is None:
        return torch.arange(n_envs, device=device, dtype=torch.int64)
    if isinstance(envs_idx, (int, np.integer)):
        return torch.tensor([int(envs_idx)], device=device, dtype=torch.int64)
    return torch.as_tensor(envs_idx, device=device, dtype=torch.int64).reshape(-1)


def _quat_mul_wxyz(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )


def _yaw_quat_wxyz(yaw: torch.Tensor) -> torch.Tensor:
    half = 0.5 * yaw
    zeros = torch.zeros_like(half)
    return torch.stack([torch.cos(half), zeros, zeros, torch.sin(half)], dim=-1)


@dataclass
class _ObjectNominal:
    name: str
    entity: Any
    link_idx_local: int
    mass: torch.Tensor      # (n_envs,)
    com: torch.Tensor       # (n_envs, 1, 3)
    pos: torch.Tensor       # (n_envs, 3)
    quat: torch.Tensor      # (n_envs, 4)


@dataclass
class _DofGroupNominal:
    label: str
    dofs_idx: list[int]
    kp: torch.Tensor
    kv: torch.Tensor
    damping: torch.Tensor
    frictionloss: torch.Tensor
    armature: torch.Tensor
    force_lower: torch.Tensor
    force_upper: torch.Tensor


class PhysicsRandomizer:
    """Batched GPU/CPU physics domain randomizer for HSR and scene objects."""

    def __init__(
        self,
        *,
        scene: Any,
        hsr: Any | None,
        entities: Mapping[str, Any] | None,
        config: PhysicsDRConfig,
    ) -> None:
        import genesis as gs

        self.scene = scene
        self.hsr = hsr
        self.config = config
        self._gs = gs
        self._device = gs.device
        self._dtype = gs.tc_float
        self.raw_n_envs = int(getattr(scene, "n_envs", 0))
        self.n_envs = max(self.raw_n_envs, 1)

        rigid_opts = scene.sim.rigid_solver._options
        self.batch_links_info = bool(getattr(rigid_opts, "batch_links_info", False))
        self.batch_dofs_info = bool(getattr(rigid_opts, "batch_dofs_info", False))

        self.entities: dict[str, Any] = {}
        if entities:
            for k, v in entities.items():
                if v is not None:
                    self.entities[str(k)] = v
        for idx, ent in enumerate(getattr(scene, "entities", ())):
            ent_name = getattr(ent, "name", None)
            if ent_name and ent_name not in self.entities:
                self.entities[str(ent_name)] = ent

        self.floor = self._find_floor_entity()
        # Ensure HSR's expected caster/floor (0.01) and drive-wheel/finger (1.0) base frictions
        # are applied before snapshotting nominals; both helpers are idempotent.
        if hsr is not None:
            if config.grasp_robot.enabled and callable(getattr(hsr, "_hsr_apply_default_gains", None)):
                hsr._hsr_apply_default_gains()
            if config.mobile_base.enabled and callable(getattr(hsr, "_hsr_apply_passive_wheel_friction", None)):
                hsr._hsr_apply_passive_wheel_friction()
            if (config.mobile_base.enabled or config.grasp_robot.enabled) and callable(
                getattr(hsr, "_hsr_apply_high_friction_links", None)
            ):
                hsr._hsr_apply_high_friction_links()
        self._warned_com_entities: set[str] = set()
        self._warned_unbatched_links = False
        self._warned_unbatched_dofs = False

        # Snapshot HSR links
        self._finger_links = self._resolve_hsr_links(HSR_FINGER_LINKS) if hsr is not None else []
        self._wheel_links = self._resolve_hsr_links(HSR_DRIVE_WHEEL_LINKS) if hsr is not None else []
        self._base_link_idx: int | None = None
        self._nom_base_mass: torch.Tensor | None = None
        self._nom_base_com: torch.Tensor | None = None
        if hsr is not None:
            for cand in HSR_BASE_LINK_CANDIDATES:
                try:
                    self._base_link_idx = int(hsr.get_link(cand).idx_local)
                    break
                except Exception:
                    continue
            if self._base_link_idx is not None:
                self._nom_base_mass = self._read_link_mass(hsr, [self._base_link_idx])
                self._nom_base_com = self._read_link_com(hsr, [self._base_link_idx])

        # Snapshot matched object nominals
        self._object_bindings: list[tuple[GraspObjectPhysicsDRConfig, _ObjectNominal]] = []
        for rule in config.objects:
            if not rule.enabled:
                continue
            for name, ent in self.entities.items():
                if not fnmatch.fnmatchcase(name, rule.target):
                    continue
                if ent is hsr or ent is self.floor:
                    continue
                if not getattr(ent, "links", None):
                    continue
                link_idx_local = int(ent.links[0].idx_local)
                nom = _ObjectNominal(
                    name=name,
                    entity=ent,
                    link_idx_local=link_idx_local,
                    mass=self._read_entity_mass(ent),
                    com=self._read_link_com(ent, [link_idx_local]),
                    pos=self._read_entity_pos(ent),
                    quat=self._read_entity_quat(ent),
                )
                self._object_bindings.append((rule, nom))

        # Snapshot HSR DOF group nominals
        self._dof_nominals: dict[str, _DofGroupNominal] = {}
        if hsr is not None:
            self._snapshot_dof_group("arm_joints", config.grasp_robot.arm_joints, HSR_ARM_JOINTS)
            self._snapshot_dof_group("gripper_motor", config.grasp_robot.gripper_motor, HSR_GRIPPER_MOTOR_JOINTS)
            self._snapshot_dof_group("gripper_springs", config.grasp_robot.gripper_springs, HSR_GRIPPER_SPRING_JOINTS)
            self._snapshot_dof_group("drive_wheels", config.mobile_base.drive_wheels, HSR_DRIVE_WHEEL_JOINTS)
            self._snapshot_dof_group("steer_joint", config.mobile_base.steer_joint, HSR_STEER_JOINTS)

    # ------------------------------------------------------------------
    # Snapshot helpers
    # ------------------------------------------------------------------

    def _find_floor_entity(self) -> Any | None:
        floor = self.entities.get("floor")
        if floor is not None and isinstance(getattr(floor, "_morph", None), self._gs.morphs.Plane):
            return floor
        for ent in getattr(self.scene, "entities", ()):
            if isinstance(getattr(ent, "_morph", None), self._gs.morphs.Plane):
                return ent
        return None

    def _resolve_hsr_links(self, names: Sequence[str]) -> list[int]:
        idxs: list[int] = []
        if self.hsr is None:
            return idxs
        for name in names:
            try:
                idxs.append(int(self.hsr.get_link(name).idx_local))
            except Exception:
                continue
        return idxs

    def _ensure_env_dim_1d(self, t: torch.Tensor) -> torch.Tensor:
        t = torch.as_tensor(t, device=self._device, dtype=self._dtype)
        if t.ndim == 0:
            return t.reshape(1).expand(self.n_envs).clone()
        if t.shape[0] == self.n_envs:
            return t.clone()
        return t.reshape(-1)[:1].expand(self.n_envs).clone()

    def _ensure_env_dim_2d(self, t: torch.Tensor, n_cols: int) -> torch.Tensor:
        t = torch.as_tensor(t, device=self._device, dtype=self._dtype)
        if t.ndim == 1:
            return t.reshape(1, n_cols).expand(self.n_envs, n_cols).clone()
        if t.shape[0] == self.n_envs:
            return t.reshape(self.n_envs, n_cols).clone()
        return t[:1].reshape(1, n_cols).expand(self.n_envs, n_cols).clone()

    def _ensure_env_dim_3d(self, t: torch.Tensor, n_links: int) -> torch.Tensor:
        t = torch.as_tensor(t, device=self._device, dtype=self._dtype)
        if t.ndim == 2:
            return t.reshape(1, n_links, 3).expand(self.n_envs, n_links, 3).clone()
        if t.shape[0] == self.n_envs:
            return t.reshape(self.n_envs, n_links, 3).clone()
        return t[:1].reshape(1, n_links, 3).expand(self.n_envs, n_links, 3).clone()

    def _read_entity_mass(self, ent: Any) -> torch.Tensor:
        val = ent.get_mass(envs_idx=self._all_envs() if self.batch_links_info and self.raw_n_envs > 0 else None)
        return self._ensure_env_dim_1d(val)

    def _read_link_mass(self, ent: Any, links_idx: list[int]) -> torch.Tensor:
        val = ent.get_links_mass(
            links_idx_local=links_idx,
            envs_idx=self._all_envs() if self.batch_links_info and self.raw_n_envs > 0 else None,
        )
        return self._ensure_env_dim_2d(val, len(links_idx))

    def _read_link_com(self, ent: Any, links_idx: list[int]) -> torch.Tensor:
        val = ent.get_links_COM(
            links_idx_local=links_idx,
            envs_idx=self._all_envs() if self.batch_links_info and self.raw_n_envs > 0 else None,
        )
        return self._ensure_env_dim_3d(val, len(links_idx))

    def _read_entity_pos(self, ent: Any) -> torch.Tensor:
        val = ent.get_pos(envs_idx=self._all_envs() if self.raw_n_envs > 0 else None)
        return self._ensure_env_dim_2d(val, 3)

    def _read_entity_quat(self, ent: Any) -> torch.Tensor:
        val = ent.get_quat(envs_idx=self._all_envs() if self.raw_n_envs > 0 else None)
        return self._ensure_env_dim_2d(val, 4)

    def _all_envs(self) -> torch.Tensor:
        return torch.arange(self.n_envs, device=self._device, dtype=torch.int64)

    def _snapshot_dof_group(
        self,
        label: str,
        group_cfg: JointGroupDRConfig,
        default_joints: tuple[str, ...],
    ) -> None:
        if self.hsr is None:
            return
        joint_names = group_cfg.joints if group_cfg.joints else default_joints
        dofs_idx: list[int] = []
        for jname in joint_names:
            try:
                j = self.hsr.get_joint(jname)
            except Exception:
                continue
            dofs_idx.extend(_first_int(j.dofs_idx_local))
        if not dofs_idx:
            return
        n_dofs = len(dofs_idx)
        eidx = self._all_envs() if self.batch_dofs_info and self.raw_n_envs > 0 else None
        kp = self._ensure_env_dim_2d(self.hsr.get_dofs_kp(dofs_idx_local=dofs_idx, envs_idx=eidx), n_dofs)
        kv = self._ensure_env_dim_2d(self.hsr.get_dofs_kv(dofs_idx_local=dofs_idx, envs_idx=eidx), n_dofs)
        damp = self._ensure_env_dim_2d(self.hsr.get_dofs_damping(dofs_idx_local=dofs_idx, envs_idx=eidx), n_dofs)
        floss = self._ensure_env_dim_2d(self.hsr.get_dofs_frictionloss(dofs_idx_local=dofs_idx, envs_idx=eidx), n_dofs)
        armat = self._ensure_env_dim_2d(self.hsr.get_dofs_armature(dofs_idx_local=dofs_idx, envs_idx=eidx), n_dofs)
        fr_lo, fr_hi = self.hsr.get_dofs_force_range(dofs_idx_local=dofs_idx, envs_idx=eidx)
        self._dof_nominals[label] = _DofGroupNominal(
            label=label,
            dofs_idx=dofs_idx,
            kp=kp,
            kv=kv,
            damping=damp,
            frictionloss=floss,
            armature=armat,
            force_lower=self._ensure_env_dim_2d(fr_lo, n_dofs),
            force_upper=self._ensure_env_dim_2d(fr_hi, n_dofs),
        )

    # ------------------------------------------------------------------
    # Low-level write helpers (batched + unbatched graceful fallback)
    # ------------------------------------------------------------------

    def _sample_tensor(self, spec: RangeSpec, rng: np.random.Generator, shape: tuple[int, ...]) -> torch.Tensor:
        arr = np.asarray(spec.sample(rng, shape=shape), dtype=np.float32)
        return torch.as_tensor(arr, device=self._device, dtype=self._dtype)

    def _write_entity_mass(self, ent: Any, vals: torch.Tensor, env_ids: torch.Tensor) -> None:
        if self.raw_n_envs == 0:
            ent.set_mass(float(vals[0].item()))
        elif self.batch_links_info:
            ent.set_mass(vals, envs_idx=env_ids)
        else:
            if not self._warned_unbatched_links:
                logger.warning(
                    "RigidOptions.batch_links_info is False; applying shared mass across all %d envs.",
                    self.n_envs,
                )
                self._warned_unbatched_links = True
            ent.set_mass(float(vals[0].item()))

    def _write_links_mass(
        self, ent: Any, vals: torch.Tensor, links_idx: list[int], env_ids: torch.Tensor
    ) -> None:
        if self.raw_n_envs == 0:
            ent.set_links_mass(vals[0], links_idx_local=links_idx)
        elif self.batch_links_info:
            ent.set_links_mass(vals, links_idx_local=links_idx, envs_idx=env_ids)
        else:
            if not self._warned_unbatched_links:
                logger.warning(
                    "RigidOptions.batch_links_info is False; applying shared link mass across all %d envs.",
                    self.n_envs,
                )
                self._warned_unbatched_links = True
            ent.set_links_mass(vals[0], links_idx_local=links_idx)

    def _write_links_com(
        self,
        ent: Any,
        vals: torch.Tensor,
        links_idx: list[int],
        env_ids: torch.Tensor,
        *,
        entity_label: str,
        strict: bool,
    ) -> bool:
        try:
            if self.raw_n_envs == 0:
                ent.set_links_COM(vals[0], links_idx_local=links_idx)
            elif self.batch_links_info:
                ent.set_links_COM(vals, links_idx_local=links_idx, envs_idx=env_ids)
            else:
                if not self._warned_unbatched_links:
                    logger.warning(
                        "RigidOptions.batch_links_info is False; applying shared COM across all %d envs.",
                        self.n_envs,
                    )
                    self._warned_unbatched_links = True
                ent.set_links_COM(vals[0], links_idx_local=links_idx)
            return True
        except Exception as exc:
            if strict:
                raise
            if entity_label not in self._warned_com_entities:
                logger.warning(
                    "Skipping COM randomization for '%s' (%s). "
                    "Load single-link URDFs with align=False to enable runtime set_links_COM.",
                    entity_label,
                    exc,
                )
                self._warned_com_entities.add(entity_label)
            return False

    def _write_friction_ratio(
        self, ent: Any, ratios: torch.Tensor, links_idx: list[int], env_ids: torch.Tensor
    ) -> None:
        ratios = torch.clamp(ratios, _FRICTION_MIN, _FRICTION_MAX).contiguous()
        if self.raw_n_envs == 0:
            ent.set_friction_ratio(ratios[0], links_idx_local=links_idx)
        else:
            ent.set_friction_ratio(ratios, links_idx_local=links_idx, envs_idx=env_ids)

    def _apply_dof_group(
        self,
        group_cfg: JointGroupDRConfig,
        nom: _DofGroupNominal,
        rng: np.random.Generator,
        env_ids: torch.Tensor,
    ) -> dict[str, Any]:
        assert self.hsr is not None
        n_sel = int(env_ids.numel())
        n_dofs = len(nom.dofs_idx)
        out: dict[str, Any] = {}

        def _write(setter_name: str, val: torch.Tensor, extra_val: torch.Tensor | None = None) -> None:
            setter = getattr(self.hsr, setter_name)
            if self.raw_n_envs == 0:
                if extra_val is None:
                    setter(val[0], dofs_idx_local=nom.dofs_idx)
                else:
                    setter(val[0], extra_val[0], dofs_idx_local=nom.dofs_idx)
            elif self.batch_dofs_info:
                if extra_val is None:
                    setter(val, dofs_idx_local=nom.dofs_idx, envs_idx=env_ids)
                else:
                    setter(val, extra_val, dofs_idx_local=nom.dofs_idx, envs_idx=env_ids)
            else:
                if not self._warned_unbatched_dofs:
                    logger.warning(
                        "RigidOptions.batch_dofs_info is False; applying shared DOF params across all %d envs.",
                        self.n_envs,
                    )
                    self._warned_unbatched_dofs = True
                if extra_val is None:
                    setter(val[0], dofs_idx_local=nom.dofs_idx)
                else:
                    setter(val[0], extra_val[0], dofs_idx_local=nom.dofs_idx)

        if group_cfg.kp_scale is not None:
            scale = self._sample_tensor(group_cfg.kp_scale, rng, (n_sel, 1)).clamp(min=1e-4)
            kp = (nom.kp[env_ids] * scale).contiguous()
            _write("set_dofs_kp", kp)
            out["kp_scale"] = scale[:, 0].detach().cpu().tolist()

        if group_cfg.kv_scale is not None:
            scale = self._sample_tensor(group_cfg.kv_scale, rng, (n_sel, 1)).clamp(min=1e-4)
            kv = (nom.kv[env_ids] * scale).contiguous()
            _write("set_dofs_kv", kv)
            out["kv_scale"] = scale[:, 0].detach().cpu().tolist()

        if group_cfg.damping is not None:
            damp = self._sample_tensor(group_cfg.damping, rng, (n_sel, 1)).clamp(min=0.0).expand(n_sel, n_dofs).contiguous()
            _write("set_dofs_damping", damp)
            out["damping"] = damp[:, 0].detach().cpu().tolist()

        if group_cfg.frictionloss is not None:
            floss = self._sample_tensor(group_cfg.frictionloss, rng, (n_sel, 1)).clamp(min=0.0).expand(n_sel, n_dofs).contiguous()
            _write("set_dofs_frictionloss", floss)
            out["frictionloss"] = floss[:, 0].detach().cpu().tolist()

        if group_cfg.armature is not None:
            armat = self._sample_tensor(group_cfg.armature, rng, (n_sel, 1)).clamp(min=0.0).expand(n_sel, n_dofs).contiguous()
            _write("set_dofs_armature", armat)
            out["armature"] = armat[:, 0].detach().cpu().tolist()

        if group_cfg.force_limit_scale is not None:
            scale = self._sample_tensor(group_cfg.force_limit_scale, rng, (n_sel, 1)).clamp(min=1e-4)
            lo = (nom.force_lower[env_ids] * scale).contiguous()
            hi = (nom.force_upper[env_ids] * scale).contiguous()
            _write("set_dofs_force_range", lo, hi)
            out["force_limit_scale"] = scale[:, 0].detach().cpu().tolist()

        return out

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def randomize(
        self,
        rng: np.random.Generator,
        *,
        envs_idx: Any = None,
    ) -> dict[str, Any]:
        """Apply physics domain randomization to ``envs_idx`` (default: all envs)."""
        env_ids = _normalize_envs_idx(envs_idx, self.n_envs, self._device)
        n_sel = int(env_ids.numel())
        if n_sel == 0:
            return {"envs_idx": [], "objects": {}, "grasp_robot": {}, "mobile_base": {}}

        summary: dict[str, Any] = {
            "envs_idx": [int(i) for i in env_ids.detach().cpu().tolist()],
            "objects": {},
            "grasp_robot": {},
            "mobile_base": {},
        }
        finger_friction_coupled = False

        # 1. Grasp & surrounding objects
        for rule, nom in self._object_bindings:
            obj_out: dict[str, Any] = {}
            if rule.mass is not None:
                m = self._sample_tensor(rule.mass, rng, (n_sel,)).clamp(min=_MIN_MASS)
                self._write_entity_mass(nom.entity, m, env_ids)
                obj_out["mass_kg"] = m.detach().cpu().tolist()
            elif rule.mass_scale is not None:
                scale = self._sample_tensor(rule.mass_scale, rng, (n_sel,)).clamp(min=1e-3)
                m = (nom.mass[env_ids] * scale).clamp(min=_MIN_MASS)
                self._write_entity_mass(nom.entity, m, env_ids)
                obj_out["mass_scale"] = scale.detach().cpu().tolist()
                obj_out["mass_kg"] = m.detach().cpu().tolist()

            if rule.com_offset_xyz is not None:
                dx = self._sample_tensor(rule.com_offset_xyz[0], rng, (n_sel,))
                dy = self._sample_tensor(rule.com_offset_xyz[1], rng, (n_sel,))
                dz = self._sample_tensor(rule.com_offset_xyz[2], rng, (n_sel,))
                offset = torch.stack([dx, dy, dz], dim=-1).unsqueeze(1)
                com = (nom.com[env_ids] + offset).contiguous()
                ok = self._write_links_com(
                    nom.entity,
                    com,
                    [nom.link_idx_local],
                    env_ids,
                    entity_label=nom.name,
                    strict=rule.strict_com,
                )
                obj_out["com_applied"] = ok
                if ok:
                    obj_out["com_offset_xyz"] = offset[:, 0, :].detach().cpu().tolist()

            if rule.friction_ratio is not None:
                fr = self._sample_tensor(rule.friction_ratio, rng, (n_sel, 1)).clamp(_FRICTION_MIN, _FRICTION_MAX)
                self._write_friction_ratio(nom.entity, fr, [nom.link_idx_local], env_ids)
                obj_out["friction_ratio"] = fr[:, 0].detach().cpu().tolist()
                if rule.couple_gripper_friction and self.hsr is not None and self._finger_links:
                    fin_fr = fr.expand(n_sel, len(self._finger_links)).contiguous()
                    self._write_friction_ratio(self.hsr, fin_fr, self._finger_links, env_ids)
                    obj_out["coupled_finger_friction_ratio"] = fr[:, 0].detach().cpu().tolist()
                    finger_friction_coupled = True

            if rule.pos_jitter_xyz is not None:
                px = self._sample_tensor(rule.pos_jitter_xyz[0], rng, (n_sel,))
                py = self._sample_tensor(rule.pos_jitter_xyz[1], rng, (n_sel,))
                pz = self._sample_tensor(rule.pos_jitter_xyz[2], rng, (n_sel,))
                jitter = torch.stack([px, py, pz], dim=-1)
                pos = (nom.pos[env_ids] + jitter).contiguous()
                if self.raw_n_envs == 0:
                    nom.entity.set_pos(pos[0], zero_velocity=True)
                else:
                    nom.entity.set_pos(pos, envs_idx=env_ids, zero_velocity=True)
                obj_out["pos_jitter_xyz"] = jitter.detach().cpu().tolist()

            if rule.yaw_jitter_rad is not None:
                dyaw = self._sample_tensor(rule.yaw_jitter_rad, rng, (n_sel,))
                quat = _quat_mul_wxyz(_yaw_quat_wxyz(dyaw), nom.quat[env_ids])
                quat = quat / quat.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                if self.raw_n_envs == 0:
                    nom.entity.set_quat(quat[0], zero_velocity=True)
                else:
                    nom.entity.set_quat(quat, envs_idx=env_ids, zero_velocity=True)
                obj_out["yaw_jitter_rad"] = dyaw.detach().cpu().tolist()

            summary["objects"][nom.name] = obj_out

        # 2. HSR grasping robot parameters
        grasp_cfg = self.config.grasp_robot
        if grasp_cfg.enabled and self.hsr is not None:
            if (
                grasp_cfg.finger_friction_ratio is not None
                and self._finger_links
                and not finger_friction_coupled
            ):
                fin_fr = self._sample_tensor(grasp_cfg.finger_friction_ratio, rng, (n_sel, 1)).clamp(
                    _FRICTION_MIN, _FRICTION_MAX
                )
                self._write_friction_ratio(
                    self.hsr,
                    fin_fr.expand(n_sel, len(self._finger_links)).contiguous(),
                    self._finger_links,
                    env_ids,
                )
                summary["grasp_robot"]["finger_friction_ratio"] = fin_fr[:, 0].detach().cpu().tolist()

            for key, gcfg in (
                ("arm_joints", grasp_cfg.arm_joints),
                ("gripper_motor", grasp_cfg.gripper_motor),
                ("gripper_springs", grasp_cfg.gripper_springs),
            ):
                if gcfg.enabled and key in self._dof_nominals:
                    summary["grasp_robot"][key] = self._apply_dof_group(gcfg, self._dof_nominals[key], rng, env_ids)

        # 3. HSR mobile base parameters
        base_cfg = self.config.mobile_base
        if base_cfg.enabled and self.hsr is not None:
            if base_cfg.wheel_friction_ratio is not None and self._wheel_links:
                w_fr = self._sample_tensor(base_cfg.wheel_friction_ratio, rng, (n_sel, 1)).clamp(
                    _FRICTION_MIN, _FRICTION_MAX
                )
                self._write_friction_ratio(
                    self.hsr,
                    w_fr.expand(n_sel, len(self._wheel_links)).contiguous(),
                    self._wheel_links,
                    env_ids,
                )
                summary["mobile_base"]["wheel_friction_ratio"] = w_fr[:, 0].detach().cpu().tolist()

            if base_cfg.floor_friction_ratio is not None and self.floor is not None:
                f_fr = self._sample_tensor(base_cfg.floor_friction_ratio, rng, (n_sel, 1)).clamp(
                    _FRICTION_MIN, _FRICTION_MAX
                )
                floor_link = int(self.floor.links[0].idx_local)
                self._write_friction_ratio(self.floor, f_fr, [floor_link], env_ids)
                summary["mobile_base"]["floor_friction_ratio"] = f_fr[:, 0].detach().cpu().tolist()

            if base_cfg.payload_mass_kg is not None and self._base_link_idx is not None and self._nom_base_mass is not None:
                payload = self._sample_tensor(base_cfg.payload_mass_kg, rng, (n_sel, 1)).clamp(min=0.0)
                new_m = (self._nom_base_mass[env_ids] + payload).clamp(min=_MIN_MASS).contiguous()
                self._write_links_mass(self.hsr, new_m, [self._base_link_idx], env_ids)
                summary["mobile_base"]["payload_mass_kg"] = payload[:, 0].detach().cpu().tolist()

            if base_cfg.base_com_offset_xyz is not None and self._base_link_idx is not None and self._nom_base_com is not None:
                dx = self._sample_tensor(base_cfg.base_com_offset_xyz[0], rng, (n_sel,))
                dy = self._sample_tensor(base_cfg.base_com_offset_xyz[1], rng, (n_sel,))
                dz = self._sample_tensor(base_cfg.base_com_offset_xyz[2], rng, (n_sel,))
                offset = torch.stack([dx, dy, dz], dim=-1).unsqueeze(1)
                new_c = (self._nom_base_com[env_ids] + offset).contiguous()
                ok = self._write_links_com(
                    self.hsr,
                    new_c,
                    [self._base_link_idx],
                    env_ids,
                    entity_label="hsr_base",
                    strict=False,
                )
                summary["mobile_base"]["base_com_applied"] = ok
                if ok:
                    summary["mobile_base"]["base_com_offset_xyz"] = offset[:, 0, :].detach().cpu().tolist()

            for key, gcfg in (
                ("drive_wheels", base_cfg.drive_wheels),
                ("steer_joint", base_cfg.steer_joint),
            ):
                if gcfg.enabled and key in self._dof_nominals:
                    summary["mobile_base"][key] = self._apply_dof_group(gcfg, self._dof_nominals[key], rng, env_ids)

        return summary

    def restore_nominal(self, *, envs_idx: Any = None) -> None:
        """Restore randomized physics parameters to their pre-DR nominal values."""
        env_ids = _normalize_envs_idx(envs_idx, self.n_envs, self._device)
        n_sel = int(env_ids.numel())
        if n_sel == 0:
            return
        ones_1 = torch.ones((n_sel, 1), device=self._device, dtype=self._dtype)

        for rule, nom in self._object_bindings:
            self._write_entity_mass(nom.entity, nom.mass[env_ids], env_ids)
            if nom.name not in self._warned_com_entities and rule.com_offset_xyz is not None:
                self._write_links_com(
                    nom.entity,
                    nom.com[env_ids],
                    [nom.link_idx_local],
                    env_ids,
                    entity_label=nom.name,
                    strict=False,
                )
            self._write_friction_ratio(nom.entity, ones_1, [nom.link_idx_local], env_ids)
            if self.raw_n_envs == 0:
                nom.entity.set_pos(nom.pos[0], zero_velocity=True)
                nom.entity.set_quat(nom.quat[0], zero_velocity=True)
            else:
                nom.entity.set_pos(nom.pos[env_ids], envs_idx=env_ids, zero_velocity=True)
                nom.entity.set_quat(nom.quat[env_ids], envs_idx=env_ids, zero_velocity=True)

        if self.hsr is not None:
            if self._finger_links:
                self._write_friction_ratio(
                    self.hsr,
                    torch.ones((n_sel, len(self._finger_links)), device=self._device, dtype=self._dtype),
                    self._finger_links,
                    env_ids,
                )
            if self._wheel_links:
                self._write_friction_ratio(
                    self.hsr,
                    torch.ones((n_sel, len(self._wheel_links)), device=self._device, dtype=self._dtype),
                    self._wheel_links,
                    env_ids,
                )
            if self._base_link_idx is not None and self._nom_base_mass is not None:
                self._write_links_mass(self.hsr, self._nom_base_mass[env_ids], [self._base_link_idx], env_ids)
            if self._base_link_idx is not None and self._nom_base_com is not None and "hsr_base" not in self._warned_com_entities:
                self._write_links_com(
                    self.hsr,
                    self._nom_base_com[env_ids],
                    [self._base_link_idx],
                    env_ids,
                    entity_label="hsr_base",
                    strict=False,
                )
            for nom in self._dof_nominals.values():
                if self.raw_n_envs == 0:
                    self.hsr.set_dofs_kp(nom.kp[0], dofs_idx_local=nom.dofs_idx)
                    self.hsr.set_dofs_kv(nom.kv[0], dofs_idx_local=nom.dofs_idx)
                    self.hsr.set_dofs_damping(nom.damping[0], dofs_idx_local=nom.dofs_idx)
                    self.hsr.set_dofs_frictionloss(nom.frictionloss[0], dofs_idx_local=nom.dofs_idx)
                    self.hsr.set_dofs_armature(nom.armature[0], dofs_idx_local=nom.dofs_idx)
                    self.hsr.set_dofs_force_range(nom.force_lower[0], nom.force_upper[0], dofs_idx_local=nom.dofs_idx)
                elif self.batch_dofs_info:
                    self.hsr.set_dofs_kp(nom.kp[env_ids], dofs_idx_local=nom.dofs_idx, envs_idx=env_ids)
                    self.hsr.set_dofs_kv(nom.kv[env_ids], dofs_idx_local=nom.dofs_idx, envs_idx=env_ids)
                    self.hsr.set_dofs_damping(nom.damping[env_ids], dofs_idx_local=nom.dofs_idx, envs_idx=env_ids)
                    self.hsr.set_dofs_frictionloss(nom.frictionloss[env_ids], dofs_idx_local=nom.dofs_idx, envs_idx=env_ids)
                    self.hsr.set_dofs_armature(nom.armature[env_ids], dofs_idx_local=nom.dofs_idx, envs_idx=env_ids)
                    self.hsr.set_dofs_force_range(
                        nom.force_lower[env_ids], nom.force_upper[env_ids], dofs_idx_local=nom.dofs_idx, envs_idx=env_ids
                    )

        if self.floor is not None:
            floor_link = int(self.floor.links[0].idx_local)
            self._write_friction_ratio(self.floor, ones_1, [floor_link], env_ids)
