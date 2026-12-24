"""wavefield: procedural ocean, river and caustic water surface simulator."""

from wavefield.presets import PRESET_NAMES, PRESETS, WaterPreset, get_preset
from wavefield.render import WaterScene, fresnel_schlick, render_frame, to_uint8

__version__ = "1.0.0"

__all__ = [
    "PRESETS",
    "PRESET_NAMES",
    "WaterPreset",
    "WaterScene",
    "__version__",
    "fresnel_schlick",
    "get_preset",
    "render_frame",
    "to_uint8",
]
