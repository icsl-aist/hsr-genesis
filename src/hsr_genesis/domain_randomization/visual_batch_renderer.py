"""Parallel GPU visual domain randomization for Genesis 1.4.5 BatchRenderer.

Empirical notes verified on Genesis 1.4.5 + ``gs-madrona 0.0.10`` (RTX 5060 Ti):
- Requires ``BatchRendererCameraOptions.use_rasterizer=True`` (Genesis default).
  The ray-tracing mode (``use_rasterizer=False``) returns uniform dark frames
  (mean brightness ~0.055) with zero randomization response on this stack.
- ``geom_rgb`` is ignored by ``gs-madrona 0.0.10``; per-environment color and
  texture randomization is performed via ``geom_mat_ids`` indexing into a
  material/texture pool registered before ``scene.build()`` through
  :func:`prepare_batch_renderer`.
- ``bg_color``, ``ambient_light``, and per-env PBR roughness/metallic factors are
  not mutable per environment in ``MadronaBatchRenderer``; sky remains black and
  walls/enclosure should be used for background randomization.
- Runtime re-randomization calls ``madrona.init(...)`` without rebuilding the
  Genesis scene (~0.67 ms mean, zero VRAM leak measured over 10+ iterations).
- Per-env isolation quirks in ``gs-madrona 0.0.10``: ``geom_mat_ids``,
  directional/point light ``intensity`` and ``color`` are strictly per-env,
  whereas changing env 0's directional light direction affects the shared
  shadow map across other envs, and point-light ``pos`` had no visible effect.
- ``_light_rgb`` is stored as ``torch.int64`` internally and cast to
  ``torch.uint32`` only when calling ``madrona.init(...)`` to avoid PyTorch
  CUDA ``index_cuda`` not-implemented errors on ``uint32`` during partial resets.

License: BSD-3-Clause (see ``LICENSE.txt``).
"""

from __future__ import annotations

import colorsys
import fnmatch
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .config import EntityAppearanceDRConfig, VisualDRConfig
from .textures import TextureLibrary
from .visual_rasterizer import (
    _clear_sensor_caches,
    _resolve_entity_name_map,
    azimuth_elevation_to_dir,
    unwrap_camera_sensor,
)


def _generate_solid_palette(n_colors: int) -> np.ndarray:
    """Return ``(n_colors, 4)`` float32 RGBA palette spanning hues and neutrals."""
    if n_colors <= 0:
        return np.zeros((0, 4), dtype=np.float32)
    neutrals = [
        (0.95, 0.95, 0.95, 1.0),
        (0.72, 0.72, 0.74, 1.0),
        (0.45, 0.45, 0.48, 1.0),
        (0.18, 0.19, 0.21, 1.0),
    ]
    colors: list[tuple[float, float, float, float]] = []
    n_neutrals = min(len(neutrals), max(1, n_colors // 4)) if n_colors >= 4 else 0
    n_hues = n_colors - n_neutrals
    for i in range(n_hues):
        hue = float(i) / float(max(n_hues, 1))
        sat = 0.80 if (i % 2 == 0) else 0.55
        val = 0.92 if (i % 3 != 0) else 0.65
        r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
        colors.append((r, g, b, 1.0))
    colors.extend(neutrals[:n_neutrals])
    return np.asarray(colors[:n_colors], dtype=np.float32)


def make_batch_vis_lights(config: VisualDRConfig) -> list[Any]:
    """Return ``gs.options.vis`` light objects sized for ``BatchRenderer`` slots.

    Pass the result as ``vis_options=gs.options.VisOptions(lights=...)`` before
    creating ``URDFSensorManager(..., camera_backend="batch_renderer")`` so
    Madrona allocates slot 0 (directional) and optional slot 1 (point).
    """
    import genesis as gs

    lights: list[Any] = [
        gs.options.vis.DirectionalLight(
            dir=(0.0, 0.0, -1.0),
            color=(1.0, 1.0, 1.0),
            intensity=2.0,
        )
    ]
    if config.lighting.point.enabled:
        lights.append(
            gs.options.vis.PointLight(
                pos=(0.8, 0.0, 1.5),
                color=(1.0, 1.0, 1.0),
                intensity=1.0,
            )
        )
    return lights


@dataclass
class BatchMaterialPool:
    """Metadata describing materials appended for ``MadronaBatchRenderer`` DR."""

    pattern_to_mat_ids: dict[str, list[int]]
    all_tex_mat_ids: list[int]
    tex_mat_id_to_name: dict[int, str]
    solid_color_mat_ids: list[int]
    solid_colors_rgba: np.ndarray
    n_vgeoms: int
    patched_uv_vgeoms: list[int]
    orig_num_mats: int
    orig_num_tex: int


def _patch_missing_batch_uvs(args: dict[str, Any]) -> list[int]:
    """Append seamless box-projected UVs for vgeoms lacking ``mesh_texcoords``."""
    mesh_verts = args["mesh_vertices"]
    vert_offsets = args["mesh_vertex_offsets"]
    face_offsets = args["mesh_face_offsets"]
    faces = args["mesh_faces"]
    tc_offsets = args["mesh_texcoord_offsets"].copy()
    extra_uvs: list[np.ndarray] = []
    total_uv_size = int(args["mesh_texcoords"].shape[0])
    patched: list[int] = []
    n_vg = int(tc_offsets.shape[0])

    for i in range(n_vg):
        if tc_offsets[i] >= 0:
            continue
        v_start = int(vert_offsets[i])
        v_end = int(vert_offsets[i + 1]) if i + 1 < n_vg else int(mesh_verts.shape[0])
        f_start = int(face_offsets[i])
        f_end = int(face_offsets[i + 1]) if i + 1 < n_vg else int(faces.shape[0])
        pos = mesh_verts[v_start:v_end].astype(np.float32)
        if pos.shape[0] == 0:
            continue
        normals = np.zeros_like(pos)
        vg_faces = faces[f_start:f_end]
        if vg_faces.shape[0] > 0:
            p0 = pos[vg_faces[:, 0]]
            p1 = pos[vg_faces[:, 1]]
            p2 = pos[vg_faces[:, 2]]
            fn = np.cross(p1 - p0, p2 - p0)
            for k in range(3):
                np.add.at(normals, vg_faces[:, k], fn)
        ax = np.argmax(np.abs(normals), axis=1)
        shifted = pos - pos.min(axis=0, keepdims=True)
        uv = np.zeros((pos.shape[0], 2), dtype=np.float32)
        m0 = ax == 0
        m1 = ax == 1
        m2 = ax == 2
        uv[m0, 0] = shifted[m0, 1]
        uv[m0, 1] = shifted[m0, 2]
        uv[m1, 0] = shifted[m1, 0]
        uv[m1, 1] = shifted[m1, 2]
        uv[m2, 0] = shifted[m2, 0]
        uv[m2, 1] = shifted[m2, 1]
        tc_offsets[i] = total_uv_size
        extra_uvs.append(uv)
        total_uv_size += uv.shape[0]
        patched.append(i)

    if extra_uvs:
        uv_parts = [args["mesh_texcoords"]] if args["mesh_texcoords"].size else []
        uv_parts.extend(extra_uvs)
        args["mesh_texcoords"] = np.ascontiguousarray(np.concatenate(uv_parts, axis=0), dtype=np.float32)
        args["mesh_texcoord_offsets"] = np.ascontiguousarray(tc_offsets, dtype=np.int32)
    return patched


class BatchRendererPoolHandle:
    """Scoped patch registering DR textures/colors during ``scene.build()``."""

    def __init__(
        self,
        config: VisualDRConfig | None = None,
        texture_library: TextureLibrary | None = None,
        *,
        noop: bool = False,
    ) -> None:
        self._config = config
        self._texture_library = texture_library
        self._noop = noop
        self._installed = False
        self._orig_retrieve = None

    def install(self) -> "BatchRendererPoolHandle":
        if self._noop or self._installed:
            return self
        assert self._config is not None and self._texture_library is not None
        from genesis.vis.batch_renderer import GenesisGeomRetriever

        orig = GenesisGeomRetriever.retrieve_rigid_meshes_static
        tex_entries = self._texture_library.all_entries()
        palette = _generate_solid_palette(self._config.textures.solid_color_pool_size)

        def wrapped_retrieve(retriever_self):
            args = orig(retriever_self)
            orig_num_mats = int(args["mat_rgba"].shape[0])
            orig_num_tex = int(args["tex_widths"].shape[0])
            n_vgeoms = int(args["geom_mat_ids"].shape[0])

            tex_widths = list(args["tex_widths"])
            tex_heights = list(args["tex_heights"])
            tex_nchans = list(args["tex_nchans"])
            tex_offsets = list(args["tex_offsets"])
            tex_data_list = [args["tex_data"]] if args["tex_data"].size else []
            total_tex_size = int(args["tex_data"].size)

            mat_rgbas = list(args["mat_rgba"])
            mat_tex_ids = list(args["mat_tex_ids"])
            mat_tex_offsets = list(args["mat_tex_offsets"])

            # Workaround for gs-madrona 0.0.10 (render_ctx.cpp:1700, mgr.cpp:609,640):
            # loadObjects() allocates the mat_textures SSBO as
            # sum(src_mats[mesh.materialIDX].numTextures) over src_objs meshes rather
            # than summing over all src_mats. Extra DR pool materials unreferenced at
            # build time overflow that buffer, causing Vulkan robustBufferAccess to
            # return 0 (tex_id=0). Repeating mat 0's texture IDs preserves worldIdx
            # modulo selection while growing capacity by (count(mat==0) + DebugCam - 1)
            # per appended entry. Remove once upstream sizes buffer_sizes[6] from src_mats.
            geom_mat_ids_arr = args["geom_mat_ids"]
            if orig_num_mats > 0 and len(tex_entries) > 0 and len(mat_tex_offsets) > 0:
                orig_mat_ntex = [
                    (
                        int(mat_tex_offsets[m + 1])
                        if m + 1 < len(mat_tex_offsets)
                        else len(mat_tex_ids)
                    )
                    - int(mat_tex_offsets[m])
                    for m in range(len(mat_tex_offsets))
                ]
                c0 = int(np.sum(geom_mat_ids_arr == 0))
                # DebugCam adds >= 1 mesh with materialIDX = 0 (3 in gs-madrona 0.0.10).
                c0_min = c0 + 1
                alloc_orig = sum(orig_mat_ntex[int(m)] for m in geom_mat_ids_arr) + orig_mat_ntex[0]
                used_target = len(mat_tex_ids) + len(tex_entries)
                deficit = used_target - alloc_orig
                if deficit > 0:
                    mat0_start = int(mat_tex_offsets[0])
                    mat0_end = int(mat_tex_offsets[1]) if len(mat_tex_offsets) > 1 else len(mat_tex_ids)
                    n0_orig = mat0_end - mat0_start
                    if n0_orig == 0:
                        # Attach a 1x1 white RGBA texture (multiplicative identity in batch_draw_rgb.hlsl:284).
                        white_tex_idx = len(tex_widths)
                        tex_widths.append(1)
                        tex_heights.append(1)
                        tex_nchans.append(4)
                        tex_offsets.append(total_tex_size)
                        tex_data_list.append(np.array([255, 255, 255, 255], dtype=np.uint8))
                        total_tex_size += 4
                        mat0_tids = [white_tex_idx]
                    else:
                        mat0_tids = list(mat_tex_ids[mat0_start:mat0_end])
                    n0 = len(mat0_tids)
                    delta_min = math.ceil(deficit / max(c0_min - 1, 1))
                    reps = max(1, math.ceil((n0_orig + delta_min) / n0))
                    new_mat0_tids = mat0_tids * reps
                    delta = len(new_mat0_tids) - n0_orig
                    mat_tex_ids = list(mat_tex_ids[:mat0_start]) + new_mat0_tids + list(mat_tex_ids[mat0_end:])
                    mat_tex_offsets = [int(mat_tex_offsets[0])] + [int(o) + delta for o in mat_tex_offsets[1:]]

            total_mat_tex = len(mat_tex_ids)

            pattern_to_mat_ids: dict[str, list[int]] = {}
            all_tex_mat_ids: list[int] = []
            tex_mat_id_to_name: dict[int, str] = {}
            for entry in tex_entries:
                rgba = np.ascontiguousarray(entry.rgba, dtype=np.uint8)
                tex_idx = len(tex_widths)
                tex_widths.append(int(rgba.shape[1]))
                tex_heights.append(int(rgba.shape[0]))
                tex_nchans.append(4)
                tex_offsets.append(total_tex_size)
                flat = rgba.reshape(-1)
                tex_data_list.append(flat)
                total_tex_size += int(flat.size)

                mat_idx = len(mat_rgbas)
                mat_rgbas.append(np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32))
                mat_tex_ids.append(tex_idx)
                mat_tex_offsets.append(total_mat_tex)
                total_mat_tex += 1

                all_tex_mat_ids.append(mat_idx)
                pattern_to_mat_ids.setdefault(entry.pattern, []).append(mat_idx)
                tex_mat_id_to_name[mat_idx] = entry.name

            solid_color_mat_ids: list[int] = []
            for rgba in palette:
                mat_idx = len(mat_rgbas)
                mat_rgbas.append(rgba)
                mat_tex_offsets.append(total_mat_tex)
                solid_color_mat_ids.append(mat_idx)

            args["tex_widths"] = np.ascontiguousarray(tex_widths, dtype=np.int32)
            args["tex_heights"] = np.ascontiguousarray(tex_heights, dtype=np.int32)
            args["tex_nchans"] = np.ascontiguousarray(tex_nchans, dtype=np.int32)
            args["tex_offsets"] = np.ascontiguousarray(tex_offsets, dtype=np.int64)
            args["tex_data"] = (
                np.ascontiguousarray(np.concatenate(tex_data_list, axis=0), dtype=np.uint8)
                if tex_data_list
                else np.array([], dtype=np.uint8)
            )
            args["mat_rgba"] = np.ascontiguousarray(mat_rgbas, dtype=np.float32)
            args["mat_tex_ids"] = np.ascontiguousarray(mat_tex_ids, dtype=np.int32)
            args["mat_tex_offsets"] = np.ascontiguousarray(mat_tex_offsets, dtype=np.int32)

            patched_uvs = _patch_missing_batch_uvs(args)
            retriever_self._hsr_dr_pool = BatchMaterialPool(
                pattern_to_mat_ids=pattern_to_mat_ids,
                all_tex_mat_ids=all_tex_mat_ids,
                tex_mat_id_to_name=tex_mat_id_to_name,
                solid_color_mat_ids=solid_color_mat_ids,
                solid_colors_rgba=palette,
                n_vgeoms=n_vgeoms,
                patched_uv_vgeoms=patched_uvs,
                orig_num_mats=orig_num_mats,
                orig_num_tex=orig_num_tex,
            )
            return args

        self._orig_retrieve = orig
        GenesisGeomRetriever.retrieve_rigid_meshes_static = wrapped_retrieve
        self._installed = True
        return self

    def uninstall(self) -> None:
        if not self._installed:
            return
        from genesis.vis.batch_renderer import GenesisGeomRetriever

        if self._orig_retrieve is not None:
            GenesisGeomRetriever.retrieve_rigid_meshes_static = self._orig_retrieve
            self._orig_retrieve = None
        self._installed = False

    def __enter__(self) -> "BatchRendererPoolHandle":
        return self.install()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.uninstall()


def prepare_batch_renderer(
    config: VisualDRConfig,
    texture_library: TextureLibrary,
) -> BatchRendererPoolHandle:
    """Create a context manager that injects the DR texture/color pool during ``scene.build()``."""
    return BatchRendererPoolHandle(config=config, texture_library=texture_library, noop=False)


def _pack_rgb_u32(rgb: tuple[float, float, float]) -> int:
    r = int(np.clip(round(rgb[0] * 255.0), 0, 255))
    g = int(np.clip(round(rgb[1] * 255.0), 0, 255))
    b = int(np.clip(round(rgb[2] * 255.0), 0, 255))
    return (r << 16) | (g << 8) | b


def _normalize_envs_idx(envs_idx: Any, n_envs: int) -> list[int]:
    if envs_idx is None:
        return list(range(n_envs))
    if isinstance(envs_idx, (int, np.integer)):
        return [int(envs_idx)]
    if isinstance(envs_idx, torch.Tensor):
        return [int(i) for i in envs_idx.detach().cpu().reshape(-1).tolist()]
    return [int(i) for i in envs_idx]


class BatchRendererVisualRandomizer:
    """Per-env parallel visual DR engine backed by Genesis ``BatchRenderer`` (Madrona)."""

    def __init__(
        self,
        *,
        scene: Any,
        entities: Mapping[str, Any] | None,
        cameras: Sequence[Any],
        config: VisualDRConfig,
        texture_library: TextureLibrary,
    ) -> None:
        import genesis as gs

        self.scene = scene
        self.entities = _resolve_entity_name_map(scene, entities)
        self.cameras = list(cameras)
        self.config = config
        self.texture_library = texture_library

        raw_batch_cams = [
            unwrap_camera_sensor(c)
            for c in self.cameras
            if unwrap_camera_sensor(c).__class__.__name__ == "BatchRendererCameraSensor"
        ]
        if not raw_batch_cams:
            raise RuntimeError("No BatchRendererCameraSensor found for BatchRendererVisualRandomizer.")
        self._raw_cams = raw_batch_cams
        first_cam = raw_batch_cams[0]
        if not getattr(first_cam._options, "use_rasterizer", True):
            raise RuntimeError(
                "BatchRendererVisualRandomizer requires BatchRendererCameraOptions.use_rasterizer=True. "
                "The Madrona RT mode (use_rasterizer=False) renders uniform dark frames in gs-madrona 0.0.10."
            )

        self._br = first_cam._shared_metadata.renderer
        self._madrona = self._br._renderer.madrona
        self._retriever = self._br._geom_retriever
        self.pool: BatchMaterialPool | None = getattr(self._retriever, "_hsr_dr_pool", None)
        self.n_envs = max(int(scene.n_envs), 1)
        self._n_vgeoms = int(self._retriever.n_vgeoms)
        self._n_lights = len(self._br._lights)
        self._device = gs.device

        # Persistent per-env GPU state buffers so partial envs_idx updates preserve other envs.
        self._geom_mat_ids = torch.full(
            (self.n_envs, self._n_vgeoms), -1, dtype=torch.int32, device=self._device
        )
        self._empty_geom_rgb = torch.empty((0, self._n_vgeoms), dtype=torch.uint32, device=self._device)
        self._geom_sizes = torch.ones((self.n_envs, self._n_vgeoms, 3), dtype=torch.float32, device=self._device)

        self._nom_light_pos = torch.zeros((self.n_envs, self._n_lights, 3), dtype=torch.float32, device=self._device)
        self._nom_light_dir = torch.zeros((self.n_envs, self._n_lights, 3), dtype=torch.float32, device=self._device)
        self._nom_light_rgb = torch.zeros((self.n_envs, self._n_lights), dtype=torch.int64, device=self._device)
        self._nom_light_directional = torch.ones((self.n_envs, self._n_lights), dtype=torch.bool, device=self._device)
        self._nom_light_castshadow = torch.ones((self.n_envs, self._n_lights), dtype=torch.bool, device=self._device)
        self._nom_light_cutoff = torch.full(
            (self.n_envs, self._n_lights), math.radians(45.0), dtype=torch.float32, device=self._device
        )
        self._nom_light_attenuation = torch.full(
            (self.n_envs, self._n_lights), 1.0, dtype=torch.float32, device=self._device
        )
        self._nom_light_intensity = torch.full(
            (self.n_envs, self._n_lights), 2.0, dtype=torch.float32, device=self._device
        )
        for li, light in enumerate(self._br._lights):
            self._nom_light_pos[:, li] = torch.tensor(light.pos, dtype=torch.float32, device=self._device)
            self._nom_light_dir[:, li] = torch.tensor(light.dir, dtype=torch.float32, device=self._device)
            self._nom_light_rgb[:, li] = _pack_rgb_u32(tuple(float(v) for v in light.color))
            self._nom_light_directional[:, li] = bool(light.directional)
            self._nom_light_castshadow[:, li] = bool(light.castshadow)
            self._nom_light_cutoff[:, li] = float(light.cutoffRad)
            atten = light.attenuation
            if isinstance(atten, (tuple, list, np.ndarray)):
                atten_val = float(atten[0]) if len(atten) > 0 else 1.0
            else:
                atten_val = float(atten)
            self._nom_light_attenuation[:, li] = atten_val
            self._nom_light_intensity[:, li] = float(light.intensity)

        self._light_pos = self._nom_light_pos.clone()
        self._light_dir = self._nom_light_dir.clone()
        self._light_rgb = self._nom_light_rgb.clone()
        self._light_directional = self._nom_light_directional.clone()
        self._light_castshadow = self._nom_light_castshadow.clone()
        self._light_cutoff = self._nom_light_cutoff.clone()
        self._light_attenuation = self._nom_light_attenuation.clone()
        self._light_intensity = self._nom_light_intensity.clone()

        self._matched_rules: list[tuple[str, list[int], EntityAppearanceDRConfig]] = []
        for rule in list(self.config.objects) + list(self.config.environment):
            if not rule.enabled:
                continue
            for name, ent in self.entities.items():
                if fnmatch.fnmatchcase(name, rule.target):
                    vidxs = [int(vg.idx) for vg in getattr(ent, "vgeoms", ())]
                    if vidxs:
                        self._matched_rules.append((name, vidxs, rule))

    def _candidate_tex_mat_ids(self, patterns: Sequence[str]) -> list[int]:
        if self.pool is None:
            return []
        if not patterns:
            return self.pool.all_tex_mat_ids
        out: list[int] = []
        for pat in patterns:
            out.extend(self.pool.pattern_to_mat_ids.get(pat, ()))
        return out

    def _closest_solid_mat_id(self, rgb: tuple[float, float, float]) -> int | None:
        if self.pool is None or not self.pool.solid_color_mat_ids:
            return None
        target = np.asarray(rgb, dtype=np.float32)
        dists = np.sum((self.pool.solid_colors_rgba[:, :3] - target[None, :]) ** 2, axis=1)
        return self.pool.solid_color_mat_ids[int(np.argmin(dists))]

    def _push_to_madrona(self) -> None:
        from genesis.vis.batch_renderer import _transform_camera_quat

        for raw_cam in self._raw_cams:
            if raw_cam._link is not None:
                raw_cam.move_to_attach()

        cams = self._br._cameras
        cam_pos = torch.stack([torch.atleast_2d(c.get_pos()) for c in cams], dim=1).contiguous()
        cam_rot = _transform_camera_quat(
            torch.stack([torch.atleast_2d(c.get_quat()) for c in cams], dim=1)
        ).contiguous()
        geom_pos, geom_rot = self._retriever.retrieve_rigid_state_torch()
        light_dir = (
            self._light_dir / self._light_dir.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        ).contiguous()

        self._madrona.init(
            geom_pos.contiguous(),
            geom_rot.contiguous(),
            cam_pos,
            cam_rot,
            self._geom_mat_ids.contiguous(),
            self._empty_geom_rgb,
            self._geom_sizes.contiguous(),
            self._light_pos.contiguous(),
            light_dir,
            self._light_rgb.to(torch.uint32).contiguous(),
            self._light_directional.contiguous(),
            self._light_castshadow.contiguous(),
            self._light_cutoff.contiguous(),
            self._light_attenuation.contiguous(),
            self._light_intensity.contiguous(),
        )
        _clear_sensor_caches(self.cameras)

    def randomize(
        self,
        rng: np.random.Generator,
        *,
        envs_idx: Any = None,
    ) -> dict[str, Any]:
        """Randomize lighting and material pool IDs for ``envs_idx`` (default: all envs)."""
        target_envs = _normalize_envs_idx(envs_idx, self.n_envs)
        if not target_envs:
            return {"backend": "batch_renderer", "envs_idx": []}

        lighting_cfg = self.config.lighting
        applied_lights: dict[str, list[dict[str, Any]]] = {}
        if lighting_cfg.enabled and self._n_lights >= 1:
            if lighting_cfg.directional.enabled:
                applied_lights["directional"] = []
                for e in target_envs:
                    az = float(lighting_cfg.directional.azimuth_deg.sample(rng))
                    el = float(lighting_cfg.directional.elevation_deg.sample(rng))
                    d = azimuth_elevation_to_dir(az, el)
                    rgb = (
                        float(np.clip(float(lighting_cfg.directional.color_rgb[0].sample(rng)), 0.0, 1.0)),
                        float(np.clip(float(lighting_cfg.directional.color_rgb[1].sample(rng)), 0.0, 1.0)),
                        float(np.clip(float(lighting_cfg.directional.color_rgb[2].sample(rng)), 0.0, 1.0)),
                    )
                    inten = float(lighting_cfg.directional.intensity.sample(rng))
                    self._light_dir[e, 0] = torch.tensor(d, dtype=torch.float32, device=self._device)
                    self._light_rgb[e, 0] = _pack_rgb_u32(rgb)
                    self._light_directional[e, 0] = True
                    self._light_intensity[e, 0] = inten
                    applied_lights["directional"].append(
                        {"env": e, "dir": [float(v) for v in d], "color_rgb": list(rgb), "intensity": inten}
                    )
            if lighting_cfg.point.enabled and self._n_lights >= 2:
                applied_lights["point"] = []
                for e in target_envs:
                    pos = [
                        float(lighting_cfg.point.pos_x.sample(rng)),
                        float(lighting_cfg.point.pos_y.sample(rng)),
                        float(lighting_cfg.point.pos_z.sample(rng)),
                    ]
                    rgb = (
                        float(np.clip(float(lighting_cfg.point.color_rgb[0].sample(rng)), 0.0, 1.0)),
                        float(np.clip(float(lighting_cfg.point.color_rgb[1].sample(rng)), 0.0, 1.0)),
                        float(np.clip(float(lighting_cfg.point.color_rgb[2].sample(rng)), 0.0, 1.0)),
                    )
                    inten = float(lighting_cfg.point.intensity.sample(rng))
                    self._light_pos[e, 1] = torch.tensor(pos, dtype=torch.float32, device=self._device)
                    self._light_rgb[e, 1] = _pack_rgb_u32(rgb)
                    self._light_directional[e, 1] = False
                    self._light_intensity[e, 1] = inten
                    applied_lights["point"].append(
                        {"env": e, "pos": pos, "color_rgb": list(rgb), "intensity": inten}
                    )

        applied_entities: dict[str, list[dict[str, Any]]] = {}
        if self.pool is not None:
            for ent_name, vidxs, rule in self._matched_rules:
                tex_candidates = self._candidate_tex_mat_ids(rule.texture_patterns)
                records: list[dict[str, Any]] = []
                for e in target_envs:
                    use_tex = (
                        bool(tex_candidates)
                        and rule.texture_probability > 0.0
                        and float(rng.random()) < rule.texture_probability
                    )
                    if use_tex:
                        mat_id = tex_candidates[int(rng.integers(0, len(tex_candidates)))]
                        kind = "texture"
                        label = self.pool.tex_mat_id_to_name.get(mat_id, f"mat_{mat_id}")
                    else:
                        rgb = (
                            float(np.clip(float(rule.color_rgb[0].sample(rng)), 0.0, 1.0)),
                            float(np.clip(float(rule.color_rgb[1].sample(rng)), 0.0, 1.0)),
                            float(np.clip(float(rule.color_rgb[2].sample(rng)), 0.0, 1.0)),
                        )
                        mat_id = self._closest_solid_mat_id(rgb)
                        if mat_id is None:
                            continue
                        kind = "solid"
                        label = f"mat_{mat_id}"
                    for vg_idx in vidxs:
                        self._geom_mat_ids[e, vg_idx] = mat_id
                    records.append({"env": e, "kind": kind, "mat_id": mat_id, "label": label})
                applied_entities[ent_name] = records

        self._push_to_madrona()
        return {
            "backend": "batch_renderer",
            "envs_idx": target_envs,
            "pool_available": self.pool is not None,
            "lighting": applied_lights,
            "entities": applied_entities,
        }

    def restore_nominal(self, *, envs_idx: Any = None) -> None:
        target_envs = _normalize_envs_idx(envs_idx, self.n_envs)
        if not target_envs:
            return
        idx_t = torch.tensor(target_envs, dtype=torch.long, device=self._device)
        self._geom_mat_ids[idx_t] = -1
        self._light_pos[idx_t] = self._nom_light_pos[idx_t]
        self._light_dir[idx_t] = self._nom_light_dir[idx_t]
        self._light_rgb[idx_t] = self._nom_light_rgb[idx_t]
        self._light_directional[idx_t] = self._nom_light_directional[idx_t]
        self._light_castshadow[idx_t] = self._nom_light_castshadow[idx_t]
        self._light_cutoff[idx_t] = self._nom_light_cutoff[idx_t]
        self._light_attenuation[idx_t] = self._nom_light_attenuation[idx_t]
        self._light_intensity[idx_t] = self._nom_light_intensity[idx_t]
        self._push_to_madrona()
