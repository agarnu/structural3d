"""structural3d: structure, not appearance.

Where things are in a world, how they are turned, what a camera sees of them and what hides what;
and the way back, from the joints and the depth of a picture to a scene. The library draws boxes,
wireframes and meshes. It renders no picture, loads no model and opens no network connection.

    from structural3d import scene_record as sr, scene_project as sp, figure_poses as fp

Modules are imported on first use, so the parts that need only the standard library
(scene_record, figure_poses' pose tables, the page kit) work where numpy is absent.
For agents and harnesses there is one door with a fixed contract: structural3d.tool
(`python -m structural3d describe`).
"""
import importlib

__version__ = "0.1.0"

_MODULES = (
    "scene_nd", "scene_record", "scene_project", "figure_poses", "scene_layout",
    "scene_lift", "scene_lines", "scene_fit", "scene_camera", "scene_picture", "scene_people", "scene_surfaces",
    "scene_solid", "scene_mesh", "scene_asset", "scene_rig",
    "page_record", "skeleton", "pointer", "moss_layout",
    "tool",
)

__all__ = list(_MODULES) + ["__version__"]


def __getattr__(name):
    if name in _MODULES:
        return importlib.import_module("." + name, __name__)
    raise AttributeError("module %r has no attribute %r" % (__name__, name))


def __dir__():
    return sorted(__all__)
