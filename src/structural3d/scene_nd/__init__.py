"""scene_nd: structural geometry in any number of dimensions.

Simple things (points, edges, boxes, ellipsoids, capsules, planes, jointed figures), posed, turned
and seen through any camera: a pinhole, a fisheye, a panorama, several cameras in one picture, or
a chain of cameras that brings four or more dimensions down to a page. Structure only: it says
where things are, how big, which way round and what is in front. It draws no appearance.

numpy is required. scipy is used by one function (measure.hull) and nowhere else.

    from structural3d import scene_nd as nd

    cam = nd.Camera.look_at([4, 1.6, 6], [0, 0.8, 0], lens="equidistant", fov=150, size=(832, 1216))
    px = cam.project(points)             # (..., 3) -> (..., 2); NaN where the lens cannot show a point
    cam.vanishing([1, 0, 0])             # where lines along +x converge in this picture
    cam.jacobian(points)                 # d(picture) / d(world), analytic

The parts, each a module with its own docstring:

    transform   poses: homogeneous transforms, rotations of n-space (plane turns, exp / log,
                interpolation, the smallest turn between two directions), look-at in any dimension
    lens        the lens maps. Every kind of perspective is one of them: gnomonic (the pinhole),
                stereographic, equidistant (fisheye; five- and six-point perspective), equisolid, sine,
                ucm, cylindrical, equirectangular, mercator, panini; orthographic for parallel views
    camera      Camera = pose + lens; Chain = cameras one after another (4D -> 3D -> 2D);
                polylines(): a straight edge as the curve a lens makes of it
    vanishing   the artist's construction run backwards: the camera that puts the vanishing points
                where they were drawn (one-, two- and three-point perspective)
    composite   several viewpoints in one picture: thing by thing under a master camera
                (Composite), or area by area (Regions)
    surface     the seam to a texture module: the 2 x 2 Jacobian between picture and texture
                coordinates, per point; rectify() decodes a picture to a surface's flat plane
    shapes      the simple shapes and a jointed figure (OpenPose BODY-18 in 3D)
    measure     the same machinery for data: principal components as a camera, the grand tour,
                convex hulls, Procrustes alignment, distances

Records are elsewhere: scene_record.py (crane-scene/1, no numpy needed) describes a scene;
scene_project.py turns one into its picture, a crane-element/1 record.
"""

import sys as _sys

import numpy as _np

from . import transform, lens, camera, shapes, composite, surface, measure, vanishing
from .transform import *      # noqa: F401,F403
from .lens import *           # noqa: F401,F403
from .camera import *         # noqa: F401,F403
from .composite import *      # noqa: F401,F403
from .surface import *        # noqa: F401,F403
from .measure import (pca, pca_camera, frame_camera, grand_tour, principal_angles, hull, procrustes, distances,   # noqa: F401
                      centroid, covariance, bounding_box, mahalanobis, complete_frame)
# the figure, by name (shapes.box and shapes.plane stay under nd.shapes: their names are too plain to export)
from .shapes import (body18, figure_facing, figure_volumes, figure_visibility, hidden_behind,                    # noqa: F401
                     BODY18_JOINTS, BODY18_BONES, BODY18_POSE_JOINTS, BODY18_PROPORTIONS,
                     body18_rest, body18_height)
from .vanishing import (camera_from_vanishing_points, camera_fitted_to_vanishing_points, vanishing_points,   # noqa: F401
                        horizon, perspective_kind)

VERSION = "1.0"


def versions():
    """{"scene_nd", "python", "numpy", "scipy"}: what is running. scipy is None where it is absent
    (only measure.hull needs it)."""
    try:
        import scipy
        sp = scipy.version.version
    except Exception:        # noqa: BLE001: absent or broken is the same answer here
        sp = None
    return {"scene_nd": VERSION, "python": _sys.version.split()[0], "numpy": _np.version.version, "scipy": sp}
