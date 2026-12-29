# Changelog

All notable changes to this package will be documented in this file.

## [Unreleased]

### Added
- `hsr_genesis.domain_randomization`: YAML-configurable visual and physics domain randomization subsystem for Sim-to-Real research.
  - `config.py`: `DomainRandomizationConfig`, `RangeSpec` (`uniform`, `log_uniform`, `normal`, `choice`, `constant`), and `TriggerConfig` (`on_reset`, `every_n_steps`, `manual`, probability).
  - `textures.py`: seamless pure-NumPy procedural texture generators (9 BSD-3-Clause patterns) and external CC0 directory loader.
  - `visual_rasterizer.py`: dynamic runtime lighting, background, PBR material, and texture DR with automatic seamless box UV injection for UV-less primitives.
  - `visual_batch_renderer.py`: `MadronaBatchRenderer` (`use_rasterizer=True`) pre-build material/texture pool injection, box UV patching, per-env lighting, and runtime `madrona.init(...)` re-randomization.
  - `physics.py`: batched GPU/CPU physics DR for grasp objects, HSR arm/gripper/spring joints, wheel/floor friction, payload mass/COM, and mobile base drive/steer joints.
  - `manager.py`: unified `DomainRandomizer` facade and lazy top-level exports in `hsr_genesis`.
  - Presets in `configs/domain_randomization/`, verification examples in `examples/domain_randomization/`, unit/integration tests in `tests/test_dr_*.py`, and Japanese OSS documentation in `docs/domain_randomization.md` and `docs/domain_randomization_params.md`.
- `hsr_genesis.sdf_world`: import Gazebo SDF worlds (incl. `.world.xacro`) into Genesis.
  - `parse_sdf_world`: xacro expansion, `model://` URI resolution, world poses/static flags, gravity and physics step size.
  - `spawn_sdf_world`: spawns every `<include>`d model into a `gs.Scene` (before `build()`); SDF `<plane>` models (e.g. `wrc_ground_plane`) become `gs.morphs.Plane`, with the model's SDF `<material>` (wood texture) applied as the plane surface.
  - Object appearance: SDF `<material>` elements become URDF visual materials, so `Gazebo/<Name>` script colors and model-shipped Ogre scripts (colors + textures) are preserved; `sdf_materials` exposes them.
  - Collada (`.dae`) collision meshes are converted to cached STL (MuJoCo cannot decode Collada, which previously forced Genesis' legacy URDF parser), and Collada visual meshes referencing textures outside their mesh directory (`person_standing`) to cached GLB, keeping their textures.
- Example `examples/tutorials/spawn_wrc_world.py`: loads the WRS2020 arena (`wrs2020.world.xacro`) plus the HSR robot at the upstream start pose.
- Tests `tests/test_sdf_world.py`.

### Changed
- Remove the Dockerfile and Docker helper scripts; document native camera setup and verification.
- Upgrade the pinned Genesis dependency to 1.4.5, including Colab setup. Adapt HSR entity construction, depth/lidar and viewer raycast filters, force-torque sensors, collider access, and planar RRT planning to the new APIs.
- `sdf_parser`: extracted `_resolve_sdf_file` from `load_sdf_model` (shared with `sdf_world`); module scope note now points at `sdf_world` for world-level files.
- Base trajectories now hold their final pose until `reset_base_trajectory_batched` or replacement; removed the automatic-stop constructor options `stop_velocity_threshold` and `stop_time_margin`.
- Outer trajectory feedback and damping now use one controller-owned production tuning value instead of per-instance constructor overrides.
- Single-waypoint batched base control now uses shortest-path yaw and routes named or derivative-bearing trajectories through the canonical controller.
- Steering gains now have one controller-owned source and no longer depend on initialization order.

### Fixed
- Activate passive PD hold (target `0 rad`, re-applied across `scene.reset()`) on `hand_l/r_spring_proximal_joint`, sync default force-estimator constants (`hand_spring_coeff=100.0`, `arm_length=0.07 m`) with spring stiffness, fix PID derivative sign and unilateral integral windup clamping with retuned defaults, and align `hand_motor_joint` default torque limit (`±2.0 Nm`) and DR `force_limit_scale` presets (`grasp_physics.yaml`: `[0.2, 1.4]`, `default.yaml`: `[0.3, 1.3]`) (Issue #22).
- Robot-mounted camera feeds refresh at their configured rates during simulation and video recording.
- HSR inverse kinematics now uses the arm joint values supplied in `init_qpos` as its initial pose. The IK tutorial sets those values by joint name without changing the base pose.

## [0.1.0] - 2026-02-24

### Initial Import
- Imported HSR-specific IK, base control, gripper control, and sensor utilities.
- Added GPU-enabled Taichi/Torch paths for IK and base control.
- Added data assets under `data/` (URDF, meshes via submodule, and IK test configs).
- Added tutorial examples:
  - `hello_hsr_parallel.py` (parallel IK demo)
  - `hello_hsr_sensor.py` (sensor setup demo)
- Added BSD 3-Clause license compatible with original ROS packages.
- Added README with quick-start, module descriptions, GPU notes, and example commands.

Author: Yosuke Matsusaka <yosuke.matsusaka@gmail.com>

