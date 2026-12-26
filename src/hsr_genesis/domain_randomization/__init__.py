"""Domain randomization subsystem for HSR in Genesis.

License: BSD-3-Clause (see ``LICENSE.txt``).
"""

from .config import (
    BasePhysicsDRConfig,
    DirectionalLightDRConfig,
    DomainRandomizationConfig,
    EntityAppearanceDRConfig,
    GraspObjectPhysicsDRConfig,
    GraspRobotPhysicsDRConfig,
    JointGroupDRConfig,
    LightingDRConfig,
    PhysicsDRConfig,
    PointLightDRConfig,
    RangeSpec,
    TexturePoolConfig,
    TriggerConfig,
    VisualDRConfig,
)
from .manager import DomainRandomizer
from .physics import PhysicsRandomizer
from .textures import PROCEDURAL_GENERATORS, TextureEntry, TextureLibrary
from .visual_batch_renderer import (
    BatchMaterialPool,
    BatchRendererPoolHandle,
    BatchRendererVisualRandomizer,
    make_batch_vis_lights,
    prepare_batch_renderer,
)
from .visual_rasterizer import RasterizerVisualRandomizer

__all__ = [
    "RangeSpec",
    "TriggerConfig",
    "DirectionalLightDRConfig",
    "PointLightDRConfig",
    "LightingDRConfig",
    "TexturePoolConfig",
    "EntityAppearanceDRConfig",
    "VisualDRConfig",
    "GraspObjectPhysicsDRConfig",
    "JointGroupDRConfig",
    "GraspRobotPhysicsDRConfig",
    "BasePhysicsDRConfig",
    "PhysicsDRConfig",
    "DomainRandomizationConfig",
    "PROCEDURAL_GENERATORS",
    "TextureEntry",
    "TextureLibrary",
    "RasterizerVisualRandomizer",
    "BatchMaterialPool",
    "BatchRendererPoolHandle",
    "BatchRendererVisualRandomizer",
    "make_batch_vis_lights",
    "prepare_batch_renderer",
    "PhysicsRandomizer",
    "DomainRandomizer",
]
