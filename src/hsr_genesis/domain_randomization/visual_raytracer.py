"""Scene-wide Genesis 1.4.5 LuisaRender DR. See patches/luisarender-shutter.patch."""

from __future__ import annotations

import fnmatch
from collections.abc import Mapping, Sequence
from copy import copy
from typing import Any

import numpy as np

from .config import VisualDRConfig
from .textures import TextureLibrary
from .visual_rasterizer import (
    _clear_sensor_caches,
    _resolve_entity_name_map,
    _sample_rgb,
    azimuth_elevation_to_dir,
    compute_seamless_box_uvs,
)


class _Motion:
    """Keep two distinct time samples per camera/shape, even on forced redraws."""

    def __init__(self, renderer):
        self.renderer = renderer
        self.history = {}
        self.original_update = renderer.update_scene

    def transform(self, key, matrix):
        rt = self.renderer
        step = rt.sim.cur_step_global
        last = self.history.get(key)
        if last is None or step < last[0]:
            previous = (step - 1, matrix.copy())
        elif step == last[0]:
            previous = last[2]
        else:
            previous = last[:2]
        self.history[key] = (step, matrix.copy(), previous)
        pose = rt.get_transform(matrix)
        pose.set_motion(np.ascontiguousarray(previous[1]), step, step - previous[0])
        return pose

    def update_rigid_batch(self, name, matrices):
        rt = self.renderer
        for index, env in enumerate(rt.rendered_envs_idx):
            key = f"{name}_{env}"
            matrix = matrices[index].copy()
            matrix[:3, 3] += rt.scene.envs_offset[env]
            shape = rt._shapes[key]
            shape.update(transform=self.transform(key, matrix))
            rt._scene.update_shape(shape)

    def update_scene(self, force_render=False):
        # A fixed camera does not call set_pose. Record its time too, otherwise
        # the first move after a pause is spread over the entire pause.
        rt = self.renderer
        for camera in rt.cameras:
            key = str(camera.uid)
            if key in rt._cameras and (
                key not in self.history or self.history[key][0] != rt.sim.cur_step_global
            ):
                self.update_camera(camera)
        self.original_update(force_render)

    def update_camera(self, camera):
        rt = self.renderer
        key = str(camera.uid)
        native = rt._cameras[key]
        pose = self.transform(key, camera.transform)
        if camera.model == "pinhole":
            native.update(pose=pose, fov=camera.fov)
        else:
            native.update(
                pose=pose,
                aperture=camera.aperture,
                focal_len=camera.focal_len * 1000,
                focus_dis=camera.focus_dist,
            )
        rt._scene.update_camera(native, camera.denoise)
        rt.camera_updated = True


class RaytracerVisualRandomizer:
    def __init__(
        self,
        *,
        scene: Any,
        entities: Mapping[str, Any],
        cameras: Sequence[Any],
        config: VisualDRConfig,
        texture_library: TextureLibrary,
    ):
        self.scene = scene
        self.rt = getattr(scene.visualizer, "raytracer", None)
        if self.rt is None or self.rt._scene is None:
            raise ValueError("Raytracer DR requires a built gs.renderers.RayTracer scene")
        self.cameras = cameras
        self.config = config
        self.library = texture_library
        self.entities = _resolve_entity_name_map(scene, entities)
        self.lights = self.rt.lights
        self.motion = _Motion(self.rt)
        self.active = False

    def clear_history(self):
        self.motion.history.clear()

    def _lights(self, rng, state):
        cfg = self.config.lighting
        if not cfg.enabled:
            return self.lights
        import genesis as gs
        from genesis.vis.raytracer import SphereLight

        lights = []
        for index, light in enumerate(self.lights):
            rule = (
                cfg.point
                if cfg.point.enabled and (index > 0 or not cfg.directional.enabled)
                else cfg.directional
            )
            if not rule.enabled:
                lights.append(light)
                continue
            rgb = _sample_rgb(rng, rule.color_rgb)
            intensity = max(0.0, float(rule.intensity.sample(rng)))
            new = copy(light)
            emission = tuple(c * intensity for c in rgb)
            new.surface = light.surface.model_copy(
                update={"emissive_texture": gs.textures.ColorTexture(color=emission)}
            )
            pos = light.pos if isinstance(light, SphereLight) else light.transform[:3, 3]
            if rule is cfg.directional:
                direction = azimuth_elevation_to_dir(
                    rule.azimuth_deg.sample(rng), rule.elevation_deg.sample(rng)
                )
                pos = -direction * max(float(np.linalg.norm(pos)), 1.0)
            else:
                pos = np.array([s.sample(rng) for s in (rule.pos_x, rule.pos_y, rule.pos_z)])
            if isinstance(light, SphereLight):
                new.pos = pos
            else:
                new.transform = light.transform.copy()
                new.transform[:3, 3] = pos
            lights.append(new)
            state.append({"pos": pos.tolist(), "color_rgb": rgb, "intensity": intensity})
        return lights

    def _materials(self, rng, state):
        import genesis as gs

        surfaces, scales = {}, {}
        for rule in self.config.objects + self.config.environment:
            for name, entity in self.entities.items():
                if not rule.enabled or not fnmatch.fnmatchcase(name, rule.target):
                    continue
                geoms = getattr(entity, "vgeoms" if entity.surface.vis_mode == "visual" else "geoms", ())
                geoms = [g for g in geoms if hasattr(g.surface, "diffuse_texture")]
                if not geoms:
                    continue
                rgb = _sample_rgb(rng, rule.color_rgb)
                rough = float(np.clip(rule.roughness.sample(rng), 0.04, 1.0))
                metal = float(np.clip(rule.metallic.sample(rng), 0.0, 1.0))
                entry = (
                    self.library.sample(rng, rule.texture_patterns)
                    if rng.random() < rule.texture_probability
                    else None
                )
                diffuse = (
                    gs.textures.ImageTexture(
                        image_array=np.ascontiguousarray(entry.rgba[:, :, :3]), image_color=rgb
                    )
                    if entry
                    else gs.textures.ColorTexture(color=rgb)
                )
                for geom in geoms:
                    uid = str(geom.uid)
                    fields = {
                        "diffuse_texture": diffuse,
                        "roughness_texture": gs.textures.ColorTexture(color=(rough,)),
                    }
                    if hasattr(geom.surface, "metallic_texture"):
                        fields["metallic_texture"] = gs.textures.ColorTexture(color=(metal,))
                    surfaces[uid] = geom.surface.model_copy(update=fields)
                    if entry:
                        scales[uid] = rule.uv_scale
                    else:
                        scales.pop(uid, None)
                state[name] = {
                    "color_rgb": rgb,
                    "roughness": rough,
                    "metallic": metal,
                    "texture": entry.name if entry else None,
                }
        return surfaces, scales

    def _rebuild(self, lights, surfaces, scales, duration):
        # Luisa caches material and light nodes at shape creation. Rebuild only
        # the render scene, leaving the simulator and its camera objects intact.
        import LuisaRenderPy as luisa

        rt = self.rt
        cameras = [c for c in rt.cameras if str(c.uid) in rt._cameras]
        if duration and not (
            hasattr(luisa.Camera, "set_shutter") and hasattr(luisa.MatrixTransform, "set_motion")
        ):
            raise RuntimeError(
                "Native motion blur requires patches/luisarender-shutter.patch and a LuisaRender rebuild"
            )
        if duration and any(c.spp < 2 for c in cameras):
            raise ValueError("Native motion blur requires camera spp >= 2")
        # Refresh same-step pose edits before build() reads the visualizer cache.
        self.scene.visualizer.update_visual_states(force_render=True)
        self.clear_history()
        if hasattr(luisa, "release_scene"):
            rt._cameras.clear()
            rt._shapes.clear()
            luisa.release_scene(rt._scene)
        else:
            rt.destroy()
            type(rt).__init__(rt, self.scene.options.renderer, self.scene.options.vis)
        rt.lights = lights
        original_surface = rt.add_surface
        original_batch = rt.add_rigid_batch

        def add_surface(name, surface):
            original_surface(name, surfaces.get(name, surface))

        def add_batch(name, vertices, triangles, normals, uvs):
            if name in scales:
                if not len(uvs):
                    uvs = compute_seamless_box_uvs(vertices, normals, scale=scales[name])
                else:
                    uvs = uvs * scales[name]
            if not duration:
                return original_batch(name, vertices, triangles, normals, uvs)
            # Genesis normally uploads world-space deformable meshes, which
            # bypass Luisa's shutter-time transform evaluation.
            for env in rt.rendered_envs_idx:
                key = f"{name}_{env}"
                surface, emission, subsurface = rt.shape_surfaces[name]
                rt._shapes[key] = luisa.RigidShape(
                    name=key,
                    vertices=np.ascontiguousarray(vertices),
                    triangles=np.ascontiguousarray(triangles),
                    normals=np.ascontiguousarray(normals),
                    uvs=np.ascontiguousarray(uvs),
                    surface=surface,
                    emission=emission,
                    subsurface=subsurface,
                    clamp_normal=rt.shape_clamp_normals[name],
                )

        rt.add_surface = add_surface
        rt.add_rigid_batch = add_batch
        try:
            rt.build(self.scene)
        finally:
            del rt.add_surface, rt.add_rigid_batch
        if duration:
            rt.update_rigid_batch = self.motion.update_rigid_batch
            rt.update_camera = self.motion.update_camera
            rt.update_scene = self.motion.update_scene
        elif getattr(rt.update_camera, "__self__", None) is self.motion:
            del rt.update_camera, rt.update_rigid_batch, rt.update_scene
        for camera in cameras:
            rt.add_camera(camera)
            if duration:
                rt._cameras[str(camera.uid)].set_shutter(
                    duration, min(self.config.motion_blur.samples, camera.spp)
                )
            rt.update_camera(camera)
            # Match Genesis Camera.build(): first registration still has the identity pose.
            rt.update_camera(camera)
        rt.reset()
        _clear_sensor_caches(self.cameras)

    def randomize(self, rng: np.random.Generator) -> dict[str, Any]:
        blur = self.config.motion_blur
        duration = float(blur.shutter_steps.sample(rng)) if blur.enabled else 0.0
        if not np.isfinite(duration) or duration < 0:
            raise ValueError("motion_blur.shutter_steps must be finite and nonnegative")
        state = {
            "lighting": [],
            "entities": {},
            "motion_blur": {"shutter_steps": duration, "samples": blur.samples},
        }
        lights = self._lights(rng, state["lighting"])
        surfaces, scales = self._materials(rng, state["entities"])
        self._rebuild(lights, surfaces, scales, duration)
        self.active = True
        return state

    def restore_nominal(self):
        if self.active:
            self._rebuild(self.lights, {}, {}, 0.0)
            self.active = False
