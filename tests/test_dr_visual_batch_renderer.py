"""GPU tests for BatchRendererVisualRandomizer (runs in subprocess for Madrona isolation)."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

_BATCH_DR_SCRIPT = """\
import json
import genesis as gs
import numpy as np

from hsr_genesis.domain_randomization.config import (
    EntityAppearanceDRConfig,
    LightingDRConfig,
    PointLightDRConfig,
    TexturePoolConfig,
    VisualDRConfig,
)
from hsr_genesis.domain_randomization.textures import TextureLibrary
from hsr_genesis.domain_randomization.visual_batch_renderer import (
    BatchRendererVisualRandomizer,
    make_batch_vis_lights,
    prepare_batch_renderer,
)

gs.init(backend=gs.cuda, precision="32", logging_level="warning")

cfg = VisualDRConfig(
    backend="batch_renderer",
    lighting=LightingDRConfig(point=PointLightDRConfig(enabled=True)),
    textures=TexturePoolConfig(
        resolution=64,
        variants_per_pattern=2,
        solid_color_pool_size=8,
    ),
    objects=(EntityAppearanceDRConfig(target="target_*", texture_probability=0.0),),
    environment=(
        EntityAppearanceDRConfig(target="floor", texture_probability=1.0),
        EntityAppearanceDRConfig(target="back_wall", texture_probability=1.0),
    ),
)
lib = TextureLibrary(cfg.textures, seed=3)

scene = gs.Scene(
    show_viewer=False,
    sim_options=gs.options.SimOptions(dt=0.02),
    vis_options=gs.options.VisOptions(lights=make_batch_vis_lights(cfg)),
    rigid_options=gs.options.RigidOptions(use_gjk_collision=True),
)
floor = scene.add_entity(gs.morphs.Plane(), name="floor")
wall = scene.add_entity(
    gs.morphs.Box(pos=(1.5, 0.0, 0.6), size=(0.05, 2.5, 1.2), fixed=True),
    surface=gs.surfaces.Default(color=(0.8, 0.8, 0.8, 1.0)),
    name="back_wall",
)
obj = scene.add_entity(
    gs.morphs.Box(pos=(0.6, 0.0, 0.1), size=(0.2, 0.2, 0.2), fixed=False),
    surface=gs.surfaces.Default(color=(0.9, 0.2, 0.2, 1.0)),
    name="target_object",
)
cam_lights = [
    {"type": "directional", "dir": tuple(l.dir), "color": tuple(l.color), "intensity": float(l.intensity)}
    if l.type == "directional"
    else {"type": "point", "pos": tuple(l.pos), "color": tuple(l.color), "intensity": float(l.intensity)}
    for l in scene.options.vis.lights
]
cam = scene.add_sensor(
    gs.sensors.BatchRendererCameraOptions(
        res=(128, 96),
        pos=(-0.3, 0.0, 0.7),
        lookat=(0.7, 0.0, 0.25),
        fov=50,
        lights=cam_lights,
        use_rasterizer=True,
    )
)

with prepare_batch_renderer(cfg, lib):
    scene.build(n_envs=4, env_spacing=(3.0, 3.0))

for _ in range(3):
    scene.step()

vr = BatchRendererVisualRandomizer(
    scene=scene,
    entities={"floor": floor, "back_wall": wall, "target_object": obj},
    cameras=[cam],
    config=cfg,
    texture_library=lib,
)
assert vr.pool is not None
assert len(vr.pool.all_tex_mat_ids) == 18
assert len(vr.pool.patched_uv_vgeoms) >= 2

def read_all():
    return cam.read().rgb.detach().cpu().numpy().astype(np.float32).copy()

def l1(a, b):
    return float(np.mean(np.abs(a - b)))

# Verify textures spanning start, middle, and end of the appended pool all render distinctly
# (guards against gs-madrona 0.0.10 mat_textures SSBO truncation falling back to tex_id=0).
nom_img = read_all()[0]
floor_vg = int(floor.vgeoms[0].idx)
probe_indices = [0, 5, 11, 17]
probed_imgs = []
probe_l1_vs_nom = []
for pidx in probe_indices:
    mid = vr.pool.all_tex_mat_ids[pidx]
    vr._geom_mat_ids[:, floor_vg] = mid
    vr._push_to_madrona()
    im = read_all()[0]
    probed_imgs.append(im)
    probe_l1_vs_nom.append(l1(im, nom_img))
min_probe_pairwise_l1 = min(
    l1(probed_imgs[i], probed_imgs[j])
    for i in range(len(probed_imgs))
    for j in range(i + 1, len(probed_imgs))
)
vr.restore_nominal()

rng = np.random.default_rng(11)
vr.randomize(rng)
ep0 = read_all()
pw = [l1(ep0[i], ep0[j]) for i in range(4) for j in range(i + 1, 4)]

# Partial update excluding env 0 (gs-madrona 0.0.10 shares env 0's directional shadow map across worlds).
vr.randomize(rng, envs_idx=[1, 3])
ep1 = read_all()
changed = [l1(ep0[e], ep1[e]) for e in range(4)]

print("DR_BATCH_RESULT=" + json.dumps({
    "n_tex_mats": len(vr.pool.all_tex_mat_ids),
    "probe_l1_vs_nom": probe_l1_vs_nom,
    "min_probe_pairwise_l1": min_probe_pairwise_l1,
    "pairwise_mean": float(np.mean(pw)),
    "pairwise_min": float(min(pw)),
    "partial_changed_l1": changed,
    "patched_uv_count": len(vr.pool.patched_uv_vgeoms),
}))
gs.destroy()
"""


def test_batch_renderer_visual_dr_per_env_and_partial_reset() -> None:
    import torch

    if not torch.cuda.is_available():
        pytest.skip("BatchRenderer DR test requires a CUDA GPU")
    try:
        import gs_madrona  # noqa: F401
    except ImportError:
        pytest.skip("BatchRenderer DR test requires gs-madrona")

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    proc = subprocess.run(
        [sys.executable, "-c", _BATCH_DR_SCRIPT],
        capture_output=True,
        text=True,
        timeout=180,
        env={**os.environ, "PYTHONPATH": "src"},
        cwd=repo_root,
    )
    if proc.returncode != 0:
        pytest.fail(
            f"BatchRenderer DR subprocess failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )
    payload = None
    for line in proc.stdout.splitlines():
        if line.startswith("DR_BATCH_RESULT="):
            payload = json.loads(line[len("DR_BATCH_RESULT="):])
            break
    assert payload is not None, f"Missing DR_BATCH_RESULT in stdout:\n{proc.stdout[-800:]}"
    assert payload["patched_uv_count"] >= 2
    assert payload["n_tex_mats"] == 18
    assert all(v > 5.0 for v in payload["probe_l1_vs_nom"]), payload["probe_l1_vs_nom"]
    assert payload["min_probe_pairwise_l1"] > 2.0, payload["min_probe_pairwise_l1"]
    assert payload["pairwise_min"] > 5.0
    assert payload["partial_changed_l1"][1] > 2.0
    assert payload["partial_changed_l1"][3] > 2.0
    assert payload["partial_changed_l1"][0] < 1e-3
    assert payload["partial_changed_l1"][2] < 1e-3
