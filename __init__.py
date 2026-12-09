"""ComfyUI-RGBMocap: video to motion capture (FBX/BVH/Houdini/Mixamo) using RGB MoCap.

This pack is a bridge. The AI reconstruction runs inside a separate local
installation of RGB MoCap (https://github.com/toyxyz/toyxyz_RGBMocap), which
keeps its own pinned runtimes, model files and licenses.
"""
from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

WEB_DIRECTORY = None
__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']
