"""Render a moving box and camera with native LuisaRender shutter sampling."""

import argparse
from pathlib import Path

import genesis as gs
import numpy as np
from PIL import Image

from hsr_genesis.domain_randomization import DomainRandomizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/hsr_raytracer"))
    parser.add_argument("--config", type=Path, default=Path("configs/domain_randomization/raytracer.yaml"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gs.init(backend=gs.gpu, logging_level="warning")
    scene = gs.Scene(renderer=gs.renderers.RayTracer(tracing_depth=4), show_viewer=False)
    floor = scene.add_entity(
        gs.morphs.Box(pos=(0, 0, -0.05), size=(12, 12, 0.1), fixed=True),
        surface=gs.surfaces.Default(color=(0.35, 0.35, 0.35)),
    )
    box = scene.add_entity(
        gs.morphs.Box(pos=(-0.45, 0, 0.35), size=(0.7, 0.7, 0.7), fixed=True),
        surface=gs.surfaces.Default(color=(0.05, 0.22, 0.6)),
    )
    camera = scene.add_camera(
        res=(480, 320), pos=(0, -3, 1.6), lookat=(0, 0, 0.3), GUI=False, spp=256, denoise=False
    )
    scene.build()
    dr = DomainRandomizer(
        scene=scene, config=args.config, cameras=[camera], entities={"target_object": box, "floor": floor}
    )

    def capture(name):
        Image.fromarray(camera.render()[0]).save(args.output_dir / f"{name}.png")

    capture("nominal")
    print(dr.on_reset())
    capture("start")
    scene.step()
    box.set_pos(np.array([0.45, 0, 0.35]))
    capture("moving")
    scene.step()
    capture("stopped")
    scene.step()
    camera.set_pose(pos=(0.35, -3, 1.6), lookat=(0.35, 0, 0.3))
    capture("camera_motion")
    scene.step()
    capture("camera_stopped")
    print(dr.randomize())
    capture("resampled")
    box.set_pos(np.array([-0.45, 0, 0.35]))
    camera.set_pose(pos=(0, -3, 1.6), lookat=(0, 0, 0.3))
    dr.restore_nominal()
    capture("restored")


if __name__ == "__main__":
    main()
