"""Runtime visual domain randomization for Genesis 1.4.5 OpenGL Rasterizer.

Mutates directional/point lights, ambient light, background color, and per-entity
PBR materials/textures directly in the active ``pyrender`` scene(s) without
rebuilding the Genesis scene. Automatically injects seamless box-projected UVs
for primitives lacking ``texcoord_0`` (such as ``gs.morphs.Box``).

License: BSD-3-Clause (see ``LICENSE.txt``).
"""

from __future__ import annotations

import fnmatch
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .config import EntityAppearanceDRConfig, VisualDRConfig
from .textures import TextureEntry, TextureLibrary


def unwrap_camera_sensor(sensor: Any) -> Any:
    """Unwrap ``_RateLimitedSensorProxy`` / ``_RasterizerCameraSensorProxy`` wrappers."""
    cur = sensor
    for _ in range(8):
        inner = getattr(cur, "_sensor", None)
        if inner is None:
            break
        cur = inner
    return cur


def _clear_sensor_caches(cameras: Sequence[Any]) -> None:
    for cam in cameras:
        cur = cam
        for _ in range(8):
            cache = getattr(cur, "_cache", None)
            if isinstance(cache, dict):
                cache.clear()
            inner = getattr(cur, "_sensor", None)
            if inner is None:
                break
            cur = inner
        raw = unwrap_camera_sensor(cam)
        if hasattr(raw, "_stale"):
            raw._stale = True
        meta = getattr(raw, "_shared_metadata", None)
        if meta is not None and hasattr(meta, "last_render_timestep"):
            meta.last_render_timestep = -1


def compute_seamless_box_uvs(
    positions: np.ndarray,
    normals: np.ndarray | None,
    *,
    scale: float = 1.0,
) -> np.ndarray:
    """Compute triplanar/box-projected UVs shifted by bbox min to avoid center seams."""
    pos = np.asarray(positions, dtype=np.float32)
    if pos.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float32)
    shifted = pos - pos.min(axis=0, keepdims=True)
    if normals is not None and len(normals) == len(pos):
        abs_n = np.abs(np.asarray(normals, dtype=np.float32))
    else:
        abs_n = np.zeros_like(pos)
        abs_n[:, 2] = 1.0
    ax = np.argmax(abs_n, axis=1)
    uv = np.zeros((pos.shape[0], 2), dtype=np.float32)
    s = float(scale)
    m0 = ax == 0
    m1 = ax == 1
    m2 = ax == 2
    uv[m0, 0] = shifted[m0, 1] * s
    uv[m0, 1] = shifted[m0, 2] * s
    uv[m1, 0] = shifted[m1, 0] * s
    uv[m1, 1] = shifted[m1, 2] * s
    uv[m2, 0] = shifted[m2, 0] * s
    uv[m2, 1] = shifted[m2, 1] * s
    return uv


def azimuth_elevation_to_dir(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    """Convert light azimuth/elevation angles (deg) to a unit downward direction vector."""
    az = math.radians(float(azimuth_deg))
    el = math.radians(float(elevation_deg))
    d = np.array(
        [
            -math.cos(el) * math.cos(az),
            -math.cos(el) * math.sin(az),
            -math.sin(el),
        ],
        dtype=np.float32,
    )
    norm = float(np.linalg.norm(d))
    return d / max(norm, 1e-8)


def _dir_to_pose(direction: np.ndarray) -> np.ndarray:
    from genesis.utils import geom as gu

    d = np.asarray(direction, dtype=np.float32)
    d = d / max(float(np.linalg.norm(d)), 1e-8)
    pose = np.eye(4, dtype=np.float32)
    gu.z_up_to_R(-d, out=pose[:3, :3])
    return pose


@dataclass
class _MaterialSnapshot:
    base_color_factor: np.ndarray
    metallic_factor: float
    roughness_factor: float
    base_color_texture: Any


@dataclass
class _ContextBinding:
    context: Any
    py_scene: Any
    dir_light_node: Any
    point_light_node: Any
    point_light_created: bool
    nominal_dir_pose: np.ndarray | None
    nominal_dir_color: np.ndarray | None
    nominal_dir_intensity: float | None
    nominal_point_pose: np.ndarray | None
    nominal_point_color: np.ndarray | None
    nominal_point_intensity: float | None
    nominal_ambient: np.ndarray
    nominal_bg: np.ndarray
    rule_materials: list[tuple[str, EntityAppearanceDRConfig, list[tuple[Any, Any, _MaterialSnapshot]]]]
    texture_cache: dict[str, Any]
    patched_uv_count: int = 0


def _sample_rgb(rng: np.random.Generator, rgb_specs) -> tuple[float, float, float]:
    return (
        float(np.clip(float(rgb_specs[0].sample(rng)), 0.0, 1.0)),
        float(np.clip(float(rgb_specs[1].sample(rng)), 0.0, 1.0)),
        float(np.clip(float(rgb_specs[2].sample(rng)), 0.0, 1.0)),
    )


def _resolve_entity_name_map(scene: Any, entities: Mapping[str, Any] | None) -> dict[str, Any]:
    resolved: dict[str, Any] = {}
    if entities:
        for name, ent in entities.items():
            if ent is not None:
                resolved[str(name)] = ent
    if scene is not None:
        for idx, ent in enumerate(getattr(scene, "entities", ())):
            ent_name = getattr(ent, "name", None)
            if ent_name and ent_name not in resolved:
                resolved[str(ent_name)] = ent
            elif ent not in resolved.values():
                morph = getattr(ent, "_morph", None)
                if morph is not None and morph.__class__.__name__ == "Plane" and "floor" not in resolved:
                    resolved["floor"] = ent
                else:
                    resolved.setdefault(f"entity_{idx}", ent)
    return resolved


class RasterizerVisualRandomizer:
    """Dynamic runtime visual DR engine backed by Genesis's OpenGL Rasterizer."""

    def __init__(
        self,
        *,
        scene: Any,
        entities: Mapping[str, Any] | None,
        cameras: Sequence[Any],
        config: VisualDRConfig,
        texture_library: TextureLibrary,
    ) -> None:
        self.scene = scene
        self.entities = _resolve_entity_name_map(scene, entities)
        self.cameras = list(cameras)
        self.config = config
        self.texture_library = texture_library
        self._bindings: list[_ContextBinding] = []
        self._initialized = False
        self._bind_contexts()

    def _collect_contexts(self) -> list[Any]:
        seen: set[int] = set()
        contexts: list[Any] = []

        for cam in self.cameras:
            raw = unwrap_camera_sensor(cam)
            # Only bind Rasterizer camera sensors (skip BatchRenderer/Raytracer).
            if raw.__class__.__name__ != "RasterizerCameraSensor":
                continue
            meta = getattr(raw, "_shared_metadata", None)
            ctx = getattr(meta, "context", None) if meta is not None else None
            if ctx is not None and getattr(ctx, "_scene", None) is not None and id(ctx) not in seen:
                seen.add(id(ctx))
                contexts.append(ctx)

        vis_ctx = getattr(getattr(self.scene, "visualizer", None), "context", None)
        if vis_ctx is not None and getattr(vis_ctx, "_scene", None) is not None and id(vis_ctx) not in seen:
            seen.add(id(vis_ctx))
            contexts.append(vis_ctx)

        return contexts

    def _matched_rules(self) -> list[tuple[str, Any, EntityAppearanceDRConfig]]:
        matched: list[tuple[str, Any, EntityAppearanceDRConfig]] = []
        all_rules = list(self.config.objects) + list(self.config.environment)
        for rule in all_rules:
            if not rule.enabled:
                continue
            for name, ent in self.entities.items():
                if fnmatch.fnmatchcase(name, rule.target):
                    matched.append((name, ent, rule))
        return matched

    def _isolate_and_patch_entity(
        self,
        ctx: Any,
        entity: Any,
        uv_scale: float,
    ) -> tuple[list[tuple[Any, Any, _MaterialSnapshot]], int]:
        from genesis.ext import pyrender

        items: list[tuple[Any, Any, _MaterialSnapshot]] = []
        patched = 0
        for vgeom in getattr(entity, "vgeoms", ()):
            node = ctx.rigid_nodes.get(vgeom.uid)
            if node is None:
                continue
            for prim in node.mesh.primitives:
                old_mat = prim.material
                if isinstance(old_mat, pyrender.MetallicRoughnessMaterial):
                    new_mat = pyrender.MetallicRoughnessMaterial(
                        baseColorFactor=np.array(old_mat.baseColorFactor, dtype=np.float32).copy(),
                        metallicFactor=float(old_mat.metallicFactor),
                        roughnessFactor=float(old_mat.roughnessFactor),
                        emissiveFactor=np.array(old_mat.emissiveFactor, dtype=np.float32).copy(),
                        alphaMode=old_mat.alphaMode,
                        doubleSided=old_mat.doubleSided,
                        wireframe=old_mat.wireframe,
                        baseColorTexture=old_mat.baseColorTexture,
                        normalTexture=old_mat.normalTexture,
                        metallicRoughnessTexture=old_mat.metallicRoughnessTexture,
                    )
                else:
                    new_mat = pyrender.MetallicRoughnessMaterial(
                        baseColorFactor=np.array([0.8, 0.8, 0.8, 1.0], dtype=np.float32),
                        metallicFactor=0.0,
                        roughnessFactor=0.7,
                    )
                prim.material = new_mat
                snap = _MaterialSnapshot(
                    base_color_factor=np.array(new_mat.baseColorFactor, dtype=np.float32).copy(),
                    metallic_factor=float(new_mat.metallicFactor),
                    roughness_factor=float(new_mat.roughnessFactor),
                    base_color_texture=new_mat.baseColorTexture,
                )

                tc = getattr(prim, "texcoord_0", None)
                has_uv = tc is not None and len(tc) > 0
                if not has_uv and prim.positions is not None and len(prim.positions) > 0:
                    prim.texcoord_0 = compute_seamless_box_uvs(
                        prim.positions, prim.normals, scale=uv_scale
                    )
                    # pyrender caches buf_flags lazily and does not invalidate on texcoord_0 assignment.
                    prim._buf_flags = None
                    if hasattr(prim, "_vaid"):
                        prim._vaid = None
                    if hasattr(prim, "_buffers"):
                        prim._buffers.clear()
                    ctx.jit._meshes.discard(node.mesh)
                    patched += 1

                items.append((node, prim, snap))
        return items, patched

    def _bind_contexts(self) -> None:
        from genesis.ext import pyrender
        from genesis.utils import geom as gu

        contexts = self._collect_contexts()
        if not contexts:
            return
        matched = self._matched_rules()
        self._bindings.clear()

        for ctx in contexts:
            py_scene = ctx._scene
            dir_nodes = list(getattr(py_scene, "directional_light_nodes", ()))
            dir_node = dir_nodes[0] if dir_nodes else None
            if dir_node is None and self.config.lighting.directional.enabled:
                dl = pyrender.DirectionalLight(color=(1.0, 1.0, 1.0), intensity=2.0)
                dir_node = ctx.add_node(dl, pose=_dir_to_pose(azimuth_elevation_to_dir(45.0, 60.0)))

            point_nodes = list(getattr(py_scene, "point_light_nodes", ()))
            point_node = point_nodes[0] if point_nodes else None
            point_created = False
            if point_node is None and self.config.lighting.point.enabled:
                pl = pyrender.PointLight(color=(1.0, 1.0, 1.0), intensity=0.0)
                point_node = ctx.add_node(
                    pl, pose=gu.trans_to_T(np.array([0.0, 0.0, 1.5], dtype=np.float32))
                )
                point_created = True

            # Deduplicate material isolation per entity across overlapping rules so
            # a later matching rule mutates the same isolated material rather than re-cloning.
            isolated_cache: dict[int, list[tuple[Any, Any, _MaterialSnapshot]]] = {}
            rule_materials: list[tuple[str, EntityAppearanceDRConfig, list[tuple[Any, Any, _MaterialSnapshot]]]] = []
            patched_total = 0
            for ent_name, ent, rule in matched:
                if id(ent) not in isolated_cache:
                    items, patched = self._isolate_and_patch_entity(ctx, ent, rule.uv_scale)
                    isolated_cache[id(ent)] = items
                    patched_total += patched
                rule_materials.append((ent_name, rule, isolated_cache[id(ent)]))

            binding = _ContextBinding(
                context=ctx,
                py_scene=py_scene,
                dir_light_node=dir_node,
                point_light_node=point_node,
                point_light_created=point_created,
                nominal_dir_pose=(
                    np.array(py_scene.get_pose(dir_node), dtype=np.float32).copy()
                    if dir_node is not None
                    else None
                ),
                nominal_dir_color=(
                    np.array(dir_node.light.color, dtype=np.float32).copy()
                    if dir_node is not None
                    else None
                ),
                nominal_dir_intensity=(
                    float(dir_node.light.intensity) if dir_node is not None else None
                ),
                nominal_point_pose=(
                    np.array(py_scene.get_pose(point_node), dtype=np.float32).copy()
                    if point_node is not None
                    else None
                ),
                nominal_point_color=(
                    np.array(point_node.light.color, dtype=np.float32).copy()
                    if point_node is not None
                    else None
                ),
                nominal_point_intensity=(
                    float(point_node.light.intensity) if point_node is not None else None
                ),
                nominal_ambient=np.array(py_scene.ambient_light, dtype=np.float32).copy(),
                nominal_bg=np.array(py_scene.bg_color, dtype=np.float32).copy(),
                rule_materials=rule_materials,
                texture_cache={},
                patched_uv_count=patched_total,
            )
            self._bindings.append(binding)
        self._initialized = True

    def _get_pyrender_texture(self, binding: _ContextBinding, entry: TextureEntry) -> Any:
        from genesis.ext import pyrender

        tex = binding.texture_cache.get(entry.name)
        if tex is None:
            tex = pyrender.Texture(source=entry.rgba, source_channels="RGBA")
            binding.texture_cache[entry.name] = tex
        return tex

    def _mark_dirty(self, binding: _ContextBinding, *, meshes_updated: bool, lights_dirty: bool) -> None:
        binding.py_scene._revision += 1
        if meshes_updated:
            binding.py_scene._meshes_updated = True
        if lights_dirty:
            binding.context.jit._lights_revision = None
        binding.context.jit._context_revision = None

    def randomize(self, rng: np.random.Generator) -> dict[str, Any]:
        """Randomize lighting, background, materials, and textures on all bound contexts."""
        from genesis.utils import geom as gu

        if not self._initialized or not self._bindings:
            self._bind_contexts()
        if not self._bindings:
            raise RuntimeError("No active RasterizerContext found for RasterizerVisualRandomizer.")

        lighting_cfg = self.config.lighting
        sampled_lighting: dict[str, Any] = {}
        if lighting_cfg.enabled:
            if lighting_cfg.directional.enabled:
                az = float(lighting_cfg.directional.azimuth_deg.sample(rng))
                el = float(lighting_cfg.directional.elevation_deg.sample(rng))
                d_vec = azimuth_elevation_to_dir(az, el)
                d_col = _sample_rgb(rng, lighting_cfg.directional.color_rgb)
                d_int = float(lighting_cfg.directional.intensity.sample(rng))
                sampled_lighting["directional"] = {
                    "azimuth_deg": az,
                    "elevation_deg": el,
                    "dir": [float(v) for v in d_vec],
                    "color_rgb": list(d_col),
                    "intensity": d_int,
                }
            if lighting_cfg.point.enabled:
                p_pos = [
                    float(lighting_cfg.point.pos_x.sample(rng)),
                    float(lighting_cfg.point.pos_y.sample(rng)),
                    float(lighting_cfg.point.pos_z.sample(rng)),
                ]
                p_col = _sample_rgb(rng, lighting_cfg.point.color_rgb)
                p_int = float(lighting_cfg.point.intensity.sample(rng))
                sampled_lighting["point"] = {
                    "pos": p_pos,
                    "color_rgb": list(p_col),
                    "intensity": p_int,
                }
            ambient = _sample_rgb(rng, lighting_cfg.ambient_rgb)
            bg = _sample_rgb(rng, lighting_cfg.background_rgb)
            sampled_lighting["ambient_rgb"] = list(ambient)
            sampled_lighting["background_rgb"] = list(bg)

        # Sample entity appearances once so multiple contexts (e.g. viewer + offscreen sensor) agree.
        sampled_entities: dict[str, dict[str, Any]] = {}
        sampled_tex_entries: dict[str, TextureEntry | None] = {}
        for ent_name, rule, _ in self._bindings[0].rule_materials:
            rgb = _sample_rgb(rng, rule.color_rgb)
            rough = float(np.clip(float(rule.roughness.sample(rng)), 0.04, 1.0))
            metal = float(np.clip(float(rule.metallic.sample(rng)), 0.0, 1.0))
            use_tex = (rule.texture_probability > 0.0) and (float(rng.random()) < rule.texture_probability)
            tex_entry = self.texture_library.sample(rng, rule.texture_patterns or None) if use_tex else None
            # When using a texture, keep baseColorFactor white so colors are not double-darkened.
            color_rgba = (1.0, 1.0, 1.0, 1.0) if tex_entry is not None else (*rgb, 1.0)
            sampled_tex_entries[ent_name] = tex_entry
            sampled_entities[ent_name] = {
                "color_rgba": list(color_rgba),
                "roughness": rough,
                "metallic": metal,
                "texture": tex_entry.name if tex_entry is not None else None,
            }

        for binding in self._bindings:
            lights_dirty = False
            meshes_updated = binding.patched_uv_count > 0
            if lighting_cfg.enabled:
                if "directional" in sampled_lighting and binding.dir_light_node is not None:
                    dl = sampled_lighting["directional"]
                    binding.dir_light_node.light.color = np.array(dl["color_rgb"], dtype=np.float32)
                    binding.dir_light_node.light.intensity = float(dl["intensity"])
                    binding.py_scene.set_pose(
                        binding.dir_light_node, _dir_to_pose(np.array(dl["dir"], dtype=np.float32))
                    )
                    lights_dirty = True
                if "point" in sampled_lighting and binding.point_light_node is not None:
                    pl = sampled_lighting["point"]
                    binding.point_light_node.light.color = np.array(pl["color_rgb"], dtype=np.float32)
                    binding.point_light_node.light.intensity = float(pl["intensity"])
                    binding.py_scene.set_pose(
                        binding.point_light_node,
                        gu.trans_to_T(np.array(pl["pos"], dtype=np.float32)),
                    )
                    lights_dirty = True
                binding.py_scene.ambient_light = np.array(sampled_lighting["ambient_rgb"], dtype=np.float32)
                binding.py_scene.bg_color = np.array([*sampled_lighting["background_rgb"], 1.0], dtype=np.float32)
                lights_dirty = True

            for ent_name, _rule, items in binding.rule_materials:
                spec = sampled_entities[ent_name]
                tex_entry = sampled_tex_entries[ent_name]
                tex_obj = self._get_pyrender_texture(binding, tex_entry) if tex_entry is not None else None
                for _node, prim, _snap in items:
                    mat = prim.material
                    mat.baseColorFactor = np.array(spec["color_rgba"], dtype=np.float32)
                    mat.roughnessFactor = float(spec["roughness"])
                    mat.metallicFactor = float(spec["metallic"])
                    has_uv = getattr(prim, "texcoord_0", None) is not None and len(prim.texcoord_0) > 0
                    if has_uv:
                        mat.baseColorTexture = tex_obj
                    else:
                        mat.baseColorTexture = None
                    meshes_updated = True

            self._mark_dirty(binding, meshes_updated=meshes_updated, lights_dirty=lights_dirty)

        _clear_sensor_caches(self.cameras)
        return {
            "backend": "rasterizer",
            "lighting": sampled_lighting,
            "entities": sampled_entities,
        }

    def restore_nominal(self) -> None:
        """Restore lights, ambient, background, and materials to pre-DR values."""
        for binding in self._bindings:
            if binding.dir_light_node is not None and binding.nominal_dir_color is not None:
                binding.dir_light_node.light.color = binding.nominal_dir_color.copy()
                binding.dir_light_node.light.intensity = float(binding.nominal_dir_intensity or 0.0)
                if binding.nominal_dir_pose is not None:
                    binding.py_scene.set_pose(binding.dir_light_node, binding.nominal_dir_pose.copy())
            if binding.point_light_node is not None and binding.nominal_point_color is not None:
                binding.point_light_node.light.color = binding.nominal_point_color.copy()
                binding.point_light_node.light.intensity = float(binding.nominal_point_intensity or 0.0)
                if binding.nominal_point_pose is not None:
                    binding.py_scene.set_pose(binding.point_light_node, binding.nominal_point_pose.copy())
            binding.py_scene.ambient_light = binding.nominal_ambient.copy()
            binding.py_scene.bg_color = binding.nominal_bg.copy()
            for _ent_name, _rule, items in binding.rule_materials:
                for _node, prim, snap in items:
                    mat = prim.material
                    mat.baseColorFactor = snap.base_color_factor.copy()
                    mat.metallicFactor = snap.metallic_factor
                    mat.roughnessFactor = snap.roughness_factor
                    mat.baseColorTexture = snap.base_color_texture
            self._mark_dirty(binding, meshes_updated=True, lights_dirty=True)
        _clear_sensor_caches(self.cameras)
