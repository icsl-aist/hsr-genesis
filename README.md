# hsr-genesis

HSR-specific integrations for the Genesis ecosystem.

This repository provides HSR tools (IK, base control, gripper control, sensors)
as a standalone Python package that lives alongside the main Genesis codebase.

Repository: `https://github.com/icsl-aist/hsr-genesis.git`

License: BSD 3-Clause (compatible with the original ROS packages).

## About Genesis and GPU Acceleration

Genesis is a physics simulator that can run on the GPU for fast, large-scale
simulation. Internally it uses the Taichi compiler to JIT-compile numerical
kernels and run them efficiently on supported GPUs. This allows higher
throughput for simulation, IK, and control workloads compared to CPU-only runs.
The HSR modules here also support PyTorch tensors for inputs/outputs, so you
can integrate them into Torch-based pipelines.

## Quick Start

Clone the repository (includes required submodules):

```bash
git clone https://github.com/icsl-aist/hsr-genesis.git
cd hsr-genesis
git submodule update --init --recursive
```

## Modules (What’s Inside)

- `hsr_genesis.hsr_rigid_entity`: HSR-specific rigid entity helpers that connect IK, base control, and gripper control.
- `hsr_genesis.analytic_ik`: Analytic IK solver for HSR-B/HSR-C (ported from `hsrb_analytic_ik`).
- `hsr_genesis.base_controller`: Base controller utilities and kinematics kernels (ported from `hsrb_base_controllers`).
- `hsr_genesis.gripper_controller`: Gripper control actions and interfaces (apply-force, grasp), ported from `hsrb_gripper_controller`.
- `hsr_genesis.sensor_manager`: URDF-driven sensor attachment helpers for HSR.
- `hsr_genesis.sdf_parser`: Gazebo SDF model → in-memory URDF converter (YCB objects from the `tmc_wrs_gazebo` submodule).
- `hsr_genesis.sdf_world`: Gazebo SDF/xacro **world** importer — expands `wrs2020.world.xacro`, resolves `model://` URIs, and spawns the whole WRS2020 arena (furniture, bins, trays, ground plane) into a Genesis scene.
- `hsr_genesis.domain_randomization`: YAML-configurable visual and physics domain randomization (`DomainRandomizer`, `Rasterizer` dynamic DR, `BatchRenderer` parallel DR with material/texture pools, seamless procedural + external CC0 textures, and batched GPU grasping/base physics DR).

## HSR Rigid Entity Options

`HSRBURDF` is a thin wrapper around `gs.morphs.URDF` that wires in HSR-specific behavior by setting attributes consumed by `HSRRigidEntity`. You can pass the options below when constructing `HSRBURDF`.

- `file`: URDF path (required by `gs.morphs.URDF`).
- `robot`: Robot variant, `"hsrb"` (default) or `"hsrc"`. Selects IK parameters.
- `end_effector_frame`: Link name used as the IK end-effector frame. Default is `"hand_palm_link"`.
- `base_mode`: Base kinematics model. `"planar"` (default) uses x/y + yaw. `"rotation_z"` enables yaw-only rotation.
- `use_base_yaw_ik`: If `True`, include base yaw in IK solving for end-effector alignment.
- `use_base_controller`: Enable the base controller behavior. Default is `True`.
- `base_control_mode`: `"controller"` (default) uses the base controller, `"qpos"` drives the base by directly setting robot positions. Note: `"qpos"` is fast and precise, but it does not simulate real-robot base control error.
- `optimizer`: IK optimizer selection, `"auto"` (default) or a specific backend recognized by Genesis.

Minimal example:

```python
import genesis as gs
from hsr_genesis.hsr_rigid_entity import HSRBURDF

hsr = HSRBURDF(
    file="data/urdf/hsrb4s.urdf",
    robot="hsrb",
    base_mode="planar",
    base_control_mode="controller",
    use_base_controller=True,
)
```

### GPU-accelerated modules

The following modules include Taichi/Torch kernels and can run on GPU when
Genesis is initialized with a GPU backend:

- `hsr_genesis.analytic_ik`
- `hsr_genesis.base_controller`

## Gazebo SDF World Import

The `tmc_wrs_gazebo` submodule ships the WRS2020 arena as a Gazebo world file
(`data/tmc_wrs_gazebo/tmc_wrs_gazebo_worlds/worlds/wrs2020.world.xacro`).
`hsr_genesis.sdf_world` expands the xacro, resolves every `model://` URI
against the sibling `models/` directory, and spawns all `<include>`d models at
the poses written in the world (`<static>1</static>` models become fixed
bodies; the `wrc_ground_plane` SDF `<plane>` becomes `gs.morphs.Plane`).

```python
import genesis as gs
from hsr_genesis.sdf_world import parse_sdf_world, spawn_sdf_world

world = parse_sdf_world("data/tmc_wrs_gazebo/tmc_wrs_gazebo_worlds/worlds/wrs2020.world.xacro")
scene = gs.Scene(
    sim_options=gs.options.SimOptions(
        dt=world.max_step_size or 0.02, gravity=tuple(world.gravity),
    ),
)
entities = spawn_sdf_world(scene, world.source, world=world)  # before scene.build()
scene.build()
```

`xacro_args` (e.g. `{"trofast_knob": "true", "fast_physics": "false"}`) selects the
world variants the upstream CMake/launch files generate.

### Object colors, materials and meshes

Objects keep the appearance of the Gazebo world instead of rendering in
Genesis' default white:

- SDF `<material>` elements are translated into URDF visual materials:
  `Gazebo/<Name>` script references use the colors of gazebo-classic's
  `gazebo.material` (that file lives inside an installed Gazebo and is not part
  of the submodule), and scripts shipped with a model (e.g.
  `wrc_ground_plane/materials/wood.material`) are parsed from disk, including
  their texture.  `sdf_materials(model_dir)` returns what a model declares.
- A plane model's material becomes the `gs.morphs.Plane` surface, so the arena
  floor shows its wood texture.
- Collada (`.dae`) **collision** meshes are converted to STL: Genesis hands
  collision meshes to MuJoCo, which cannot decode Collada, and a single `.dae`
  collision mesh makes Genesis silently fall back to its legacy URDF parser
  (wrong physics defaults, no textures).
- Collada **visual** meshes that reference textures outside the mesh directory
  (the `person_standing` model does) are converted to GLB with a permissive
  texture resolver, because trimesh refuses to load those textures otherwise.

Converted meshes are cached in `~/.cache/hsr_genesis` (`HSR_GENESIS_CACHE_DIR`
or `XDG_CACHE_HOME` move/relocate that cache); files inside the submodule are
never modified.


## Data (Required Assets)

Required assets live under `hsr_genesis/data`:

- `data/hsrb_analytic_ik/joint_configs`: Reference joint configurations used by IK tests.
- `data/urdf/hsrb4s.urdf`: Main HSR URDF file.
- `data/urdf/hsrb_meshes`: Mesh assets referenced by the URDF.

## Run Hello HSR (venv)

This example opens a viewer window and loads the HSR robot.
From the repo root:

```bash
cd hsr-genesis
python -m venv .venv
source .venv/bin/activate
pip install -e .
PYTHONPATH=src python examples/tutorials/hello_hsr_parallel.py
```

Sensor demo (whole-body PD control + base controller + URDF sensors):

```bash
PYTHONPATH=src python examples/tutorials/hello_hsr_sensor.py
```

WRS2020 arena import (Gazebo world + HSR robot at the upstream start pose):

```bash
PYTHONPATH=src python examples/tutorials/spawn_wrc_world.py
```

YCB objects spawn + pick demo (SDF models from the submodule):

```bash
PYTHONPATH=src python examples/tutorials/spawn_ycb_objects.py
```

If you see a viewer window, the example is running correctly.

## Demos

### GPU parallel simulation (1024 envs)

![promo_video](https://github.com/icsl-aist/hsr-genesis/releases/download/gif-assets/promo_video.gif)

### Sensor demo (debug visualization)

![hello_hsr_sensor](https://github.com/icsl-aist/hsr-genesis/releases/download/gif-assets/hello_hsr_sensor.gif)

### IK grasp

![IK_grasp_hsr](https://github.com/icsl-aist/hsr-genesis/releases/download/gif-assets/IK_grasp_hsr.gif)

### RRT path planning

![rrt_path_planning_hsr](https://github.com/icsl-aist/hsr-genesis/releases/download/gif-assets/rrt_path_planning_hsr.gif)

## Domain Randomization

`hsr_genesis.domain_randomization` provides configurable Sim-to-Real domain
randomization across both camera rendering backends (`rasterizer` and
`batch_renderer` with `use_rasterizer=True`) and batched GPU physics
(`RigidOptions(batch_links_info=True, batch_dofs_info=True, batch_joints_info=True)`):

- **Visual DR**: directional/point light pose, color, and intensity; ambient light and background color (`rasterizer`); PBR roughness/metallic (`rasterizer`); seamless procedural textures (9 BSD-3-Clause patterns) and optional external CC0 texture directories; per-env `geom_mat_ids` pool switching (`batch_renderer`).
- **Physics DR**: grasp object mass/COM (`align=False` for single-link URDFs)/friction (with `couple_gripper_friction` to handle Genesis `max(fric_a, fric_b)` blending)/initial pose jitter; HSR arm/gripper/wheel/steer PD gains, damping, frictionloss, armature, and force limits; wheel/floor friction and base payload mass/COM.
- **Presets**: `configs/domain_randomization/{default,visual_only,grasp_physics,base_physics,wrs2020_visual}.yaml`.

Run the verification examples:

```bash
PYTHONPATH=src .venv/bin/python examples/domain_randomization/generate_visual_dataset.py --backend rasterizer --n-samples 6
PYTHONPATH=src .venv/bin/python examples/domain_randomization/generate_visual_dataset.py --backend batch_renderer --n-envs 4 --n-samples 2
PYTHONPATH=src .venv/bin/python examples/domain_randomization/generate_visual_dataset.py --backend rasterizer --wrs2020 --config configs/domain_randomization/wrs2020_visual.yaml --n-samples 4
PYTHONPATH=src .venv/bin/python examples/domain_randomization/verify_grasp_dr.py --n-envs 8
PYTHONPATH=src .venv/bin/python examples/domain_randomization/verify_base_dr.py --n-envs 8
PYTHONPATH=src .venv/bin/python examples/domain_randomization/integrated_dr_demo.py --no-viewer --episodes 2
```

See [docs/domain_randomization.md](docs/domain_randomization.md) and
[docs/domain_randomization_params.md](docs/domain_randomization_params.md) for
full setup instructions, parameter ranges, backend limitations, and third-party
license notes (in Japanese).

## Camera backends

Both the rasterizer and `batch_renderer` camera backends run in the native
virtual environment. Batch rendering was verified with Genesis 1.4.5 and
`gs-madrona` 0.0.10 on an RTX 5060 Ti with NVIDIA driver 595.99.02, including
with `DISPLAY` and `WAYLAND_DISPLAY` unset.

Install the project using the virtual environment described above. The
`gs-madrona` wheel installs its CUDA 12 NVRTC and nvJitLink dependencies through
pip; these coexist with the CUDA 13 libraries used by the tested Torch
installation. A compatible NVIDIA driver and host graphics/Vulkan libraries
are required. No CUDA-library environment overrides were needed on the tested
machine.

Run the camera checks from the repository root:

```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/test_camera_lighting.py -v -rs
```

The interactive viewer requires a desktop display. Launch an example with:

```bash
PYTHONPATH=src .venv/bin/python examples/tutorials/hello_hsr_parallel.py
```

## Performance Tips

### Disable visualization for maximum throughput

Running the Genesis viewer has a significant overhead. For training, data
collection, or any headless workload, disable the viewer:

```python
gs.init(backend=gs.cuda)

scene = gs.Scene(
    show_viewer=False,   # disables the interactive viewer
)
```

Disabling the viewer typically gives a **large speedup** (often 5–10× or more
depending on the scene) because Genesis no longer needs to synchronize
simulation state with the GUI or render frames.

### Increase parallelism to saturate the GPU

Genesis supports batched simulation: multiple independent environments run
simultaneously on the same GPU. Increasing the number of parallel environments
(`n_envs`) amortizes kernel-launch overhead and keeps the GPU fully utilized.

```python
scene.build(n_envs=1024)   # tune to your GPU VRAM
```

#### Measured throughput

Benchmarked on the YCB grasp pipeline (approach → descend → grasp → lift)
with `dt=0.02` s, 4 substeps, `show_viewer=False`. Realtime factor is
steps/s relative to wall-clock (1.0× = realtime):

| N envs | RTX 5060 Ti (16 GB) | | | A100-SXM4 (80 GB) | | |
|--------|---------------------|------|------|--------------------|------|------|
|        | steps/s | RT factor | envs·steps/s | steps/s | RT factor | envs·steps/s |
| 1      | 32.4    | 0.65×     | 32           | 24.6    | 0.49×     | 25            |
| 8      | 28.8    | 0.58×     | 230          | 21.0    | 0.42×     | 168           |
| 32     | 27.4    | 0.55×     | 878          | 19.9    | 0.40×     | 636           |
| 128    | 25.8    | 0.52×     | 3,308        | 18.9    | 0.38×     | 2,416         |
| 256    | 24.8    | 0.50×     | 6,338        | 17.8    | 0.36×     | 4,546         |
| 512    | 22.9    | 0.46×     | 11,702       | 16.7    | 0.33×     | 8,555         |
| 1024   | 19.8    | 0.40×     | 20,224       | 15.6    | 0.31×     | 15,972        |
| 4096   | 12.1    | 0.24×     | 49,605       | 10.3    | 0.21×     | 42,161        |

The 5060 Ti is competitive with the A100 at low-to-mid N (higher clock
speeds win when the GPU is underutilized), reaching **20,224 envs·steps/s**
at 1024 envs — a **632×** throughput improvement over a single environment.
At 4096 envs it peaks at **49,605 envs·steps/s** (1,550× over N=1) before
hitting the 16 GB VRAM ceiling. The A100 scales further (max N=16,384,
90,050 envs·steps/s) but is engine-limited, not VRAM-limited.

Even at N=1 the 5060 Ti runs at **0.65× realtime** — fast enough for
interactive development. At 1024 envs it still maintains 0.40× realtime
per environment, meaning 1024 independent simulations complete in the
time 410 sequential ones would.

#### IK performance

| Configuration | Time per call | Per-env |
|---------------|---------------|---------|
| Single env    | 5.78 ms       | 5.78 ms |
| 256-env batch | 7.71 ms       | 0.030 ms |

The 256-env batch achieves **0.030 ms/env** — a **192×** reduction in
per-environment IK latency, enabling the IK planner to pre-compute
approach/descend/lift trajectories for all environments at episode reset.

Practical guidance:

- Start with a power-of-two value (e.g. 64, 128, 256, 512) and increase until
  VRAM is nearly full or throughput stops scaling.
- Monitor VRAM usage with `nvidia-smi` and back off if you see OOM errors.
- Very large batch sizes (≥ 1024) can saturate memory bandwidth instead of
  compute; profile with `nvitop` or `nsys` to find the sweet spot.
- Combining `show_viewer=False` with a high `n_envs` is the recommended setup
  for RL training and large-scale data collection.

## Citation

If you use this work in your research, please cite the following paper:

```bibtex
@inproceedings{matsusaka2026hsr_genesis,
  author    = {Yosuke Matsusaka and Keisuke Takeshita and Ryuichi Sakakibara and Takashi Yamamoto},
  title     = {Development and Evaluation of a Massively Parallel Physics Simulator with GPU-Accelerated Inverse Kinematics for Mobile Manipulators},
  booktitle = {Proceedings of the Robotics Society of Japan Annual Conference (RSJ)},
  year      = {2026},
}
```
