"""crane-scene/1: the structural scene record.

A scene says WHAT IS WHERE in a world of N dimensions, and which cameras look at it. It holds what a
page never has: a world frame, a tree of posed things, cameras with lenses, and views that combine
cameras. It does not hold pixels or appearance. Its picture is a separate, ordinary crane-element/1
record (priv/doc-extraction/page_record.py), which scene_project.project() makes: each projected
thing is an element with its 2D footprint, carrying `entity` and `pose: {scene, node, view, camera}`,
the link back to the scene. The page record is unchanged by any of this.

Stdlib only. This module builds and CHECKS a scene; it computes no geometry, so it works where
numpy is absent. The geometry is in scene_nd/ (the kernel) and scene_project.py (scene -> picture).

    from structural3d import scene_record as sr
    scene = sr.scene(dim=3, id="yard", nodes=[
        sr.node("crate", shape=sr.box([1.0, 0.8, 1.2], anchor="base"), translate=[0.5, 0, -1.0],
                rotate=sr.euler(yaw=30), caption="A weathered wooden crate."),
    ], cameras=[sr.camera("main", eye=[4, 1.6, 6], target=[0, 0.8, 0], lens="gnomonic", fov=50, w=832, h=1216)])
    problems = sr.validate(scene)          # [] means valid; every problem is listed, not only the first

THE WORLD. `dim` is N >= 2. Axes are numbered 0 .. N-1 and may be named (`axes`, default
x y z w v u t s). The world is right-handed and its `up` direction is axis 1 unless `up` says
otherwise. For the default 3D world that reads: x to the right, y up, z toward the viewer of a
front view. Lengths are in one unit throughout (`unit` names it; nothing depends on it).

    {"schema": "crane-scene/1", "id": str?, "dim": N, "axes": [str]?, "up": [N numbers]?, "unit": str?,
     "nodes": [node, ...], "cameras": [camera, ...], "views": [view, ...]?}

A NODE is a thing or a group, placed relative to its parent.

    id          str, unique among nodes
    parent      id of the node this one is attached to, or null for the world. A child moves with
                its parent: its transform is relative to the parent's frame. This is the kinematic
                tree; a jointed figure is nodes hanging off nodes, or one `skeleton` shape.
    transform   optional {"translate": [N], "rotate": rotation, "scale": number | [N]}. Applied as
                scale, then rotate, then translate. Every part is optional.
    shape       optional (a node without one is a group, or a joint). See SHAPES.
    entity      optional str: who or what this is, ACROSS pictures (default: the id). It is the same
                key a page template uses for one character drawn in several panels.
    kind        optional str: the crane-element/1 kind its projection gets (default: "skeleton" for a
                body-18 figure, "object" otherwise). "mask" keeps a thing in the picture's record,
                where it can be measured, and out of a MOSS layout, whose compiler places no mask:
                the way to keep a floor or a wall as structure without asking for it to be drawn.
    caption     optional str: what it looks like. Carried to the projected element untouched.
    parts       optional {part: caption}, for a `skeleton` shape with body-18 joints: which derived
                part boxes its projection asks for (see priv/doc-extraction/skeleton.py).
    surface     optional {"chart": name?, "texture": anything?}: the seam to the texture module.
                `chart` names the (u, v) coordinates on the shape; `texture` is that module's own
                description and is carried here unread.
    Extra members are allowed and preserved.

A ROTATION is one of:
    {"planes": [[i, j, degrees], ...]}   any dimension. Each entry turns axis i toward axis j; the
                                          first listed is applied first. i and j are indices or names.
    {"euler": {"yaw": d, "pitch": d, "roll": d}}   3D only, y up: yaw turns z toward x (about the up
                                          axis), pitch turns y toward z (a nod), roll turns x toward y.
                                          Roll is applied first, yaw last. Missing angles are 0.
    {"axis_angle": {"axis": [x, y, z], "deg": d}}  3D only, right-handed about the axis.
    {"from_to": {"from": [N], "to": [N]}} the smallest turn taking one direction to another.
    {"matrix": [[N numbers] x N]}         orthonormal, determinant +1.

SHAPES (every one in the node's own frame, any dimension unless marked):
    {"type": "points", "points": [[N], ...], "names": [str]?}
    {"type": "wire", "points": [[N], ...], "edges": [[i, j], ...]}      straight edges between points
    {"type": "box", "size": [N], "anchor": "centre" | "base"?}         a rectangular box (a hypercube in 4D).
                                          base: it stands on the node's origin along the up axis.
    {"type": "ellipsoid", "radii": [N], "anchor": "centre" | "base"?}
    {"type": "capsule", "a": [N], "b": [N], "radius": r}                a segment with thickness
    {"type": "plane", "size": [w, h], "axes": [i, j]?}                  a flat rectangle spanned by two
                                          of the node's axes (default the first two): a wall, a floor,
                                          a page, anything that carries a flat texture.
    {"type": "skeleton", "joints": {name: [N]}, "bones": [[a, b], ...]?}   joint positions given outright
    {"type": "skeleton", "rig": "body18", "stature": h?, "pose": {joint: rotation | [x, y, z]}?, "root": [3]?,
     "proportions": {measure: factor}?}   3D only (proportions: another build, see RIG_PROPORTIONS):
                                          a standing figure of that height (default 1.75) with its
                                          feet on the node's origin, turned at its joints. Joints
                                          that turn: RIG_POSE_JOINTS. `l_`/`r_` are the figure's own
                                          left and right, as in OpenPose. In its own frame the figure
                                          faces +z, its left is +x and up is +y. A pose entry is
                                          EITHER a direction [x, y, z]: where that segment points in
                                          the figure's own frame ("l_shoulder": [1, 0, 0] is the left
                                          upper arm straight out to its side, "l_elbow": [0, 1, 0] the
                                          forearm pointing up, "r_hip": [0, -1, 1] the right thigh
                                          forward and down, "torso": [0, 1, 0.3] leaning forward), OR
                                          a rotation, which turns the segment relative to the one
                                          above it. A direction is usually what is wanted: it says
                                          where the limb is, and bone lengths cannot change.

A CAMERA looks at the world from a point, through a lens.

    id      str, unique among cameras and views
    dim     optional: the dimension of the space it looks at (default: the scene's). A camera of
            dimension N makes a picture of dimension N - 1, so the cameras of a chain step down.
    pose    {"eye": [N], "target": [N], "up": [N]?, "extra": [[N], ...]?}   looking from eye at target;
            `up` defaults to the scene's. In 4D and beyond `extra` fixes the remaining picture axes.
            or {"eye": [N], "matrix": [[N] x N]}: the camera's axes as rows, in the order
            right, down, (extra ...), forward; orthonormal, determinant +1.
    lens    a name or {"type": name, ...parameters}. Names: LENSES. Central lenses in any dimension:
            gnomonic (the pinhole), stereographic, equidistant (the fisheye), equisolid, sine, ucm
            (parameter xi). Panoramic lenses, 3D and up: cylindrical, equirectangular, mercator,
            panini (parameter d). Parallel: orthographic (parameters k, shear). `max_theta_deg`
            cuts any central lens's field of view.
    f       picture units (pixels) per focal length; for orthographic, per world unit.
    fov     instead of f: the full field of view in degrees across the picture's width. Needs image.
    image   {"w": px, "h": px, "name": str?} for a camera that makes a 2D picture. A camera inside
            a chain that makes a 3D (or higher) picture has none.
    center  optional [x, y]: where the optical axis meets the picture (default: the middle).
    A camera takes no other members: a key it does not know is reported, never ignored.

A VIEW combines cameras. A camera is already a view; `views` lists the compound ones.

    {"id": str, "type": "chain", "cameras": [id, ...]}
        Each camera looks at the previous one's picture: a 4D scene through a 4D camera is a 3D
        scene, which a 3D camera draws. The dimensions must step down by one each time.
    {"id": str, "type": "composite", "master": camera id, "groups": [group, ...], "order": "master" | [node id, ...]?}
        Several viewpoints in one picture, thing by thing (Agrawala, Zorin & Munzner 2000). The
        master camera decides what is in front of what; each group of nodes is drawn through its
        own camera. A group:
            nodes    [node id, ...]: each with everything attached to it
            camera   a camera or chain id, or "direct": the master turned to face the group
            anchor   "master" (default): the group stays where the master puts it on the page,
                     and only its own perspective changes. "none": it lands wherever its camera
                     puts it.
            size     "own" (default) | "master": keep the picture size the master would give it.
            at       optional [N]: the point of the group that is anchored (default: the middle
                     of the first node's shape; its origin when it has none).
        Nodes in no group are drawn through the master.
    {"id": str, "type": "regions", "regions": [{"camera": id, "polygon": [[x, y], ...]}, ...]}
        Several viewpoints in one picture, area by area: each camera draws the whole scene inside
        its own convex polygon of the page and nowhere else.

What is not here: appearance (colour, light, material), meshes, pixels, and the texture module's
own record. A breaking change bumps the schema string.
"""

import math

SCHEMA = "crane-scene/1"
AXIS_NAMES = ("x", "y", "z", "w", "v", "u", "t", "s")
# kept equal to scene_nd.lens.LENSES / ALIASES by test/python/scene_record_test.py (this module must
# not import numpy to find out)
LENSES = ("gnomonic", "stereographic", "equidistant", "equisolid", "sine", "ucm",
          "cylindrical", "equirectangular", "mercator", "panini", "orthographic")
LENS_ALIASES = {"pinhole": "gnomonic", "rectilinear": "gnomonic", "perspective": "gnomonic",
                "fisheye": "equidistant", "postel": "equidistant", "lambert": "equisolid",
                "orthographic_fisheye": "sine", "unified": "ucm", "pannini": "panini",
                "parallel": "orthographic", "oblique": "orthographic", "equirect": "equirectangular"}
PANORAMIC_LENSES = ("cylindrical", "equirectangular", "mercator", "panini")
LENS_PARAMS = {"ucm": ("xi",), "panini": ("d",), "orthographic": ("k", "shear")}       # besides max_theta(_deg)
SHAPES = ("points", "wire", "box", "ellipsoid", "capsule", "plane", "skeleton")
ROTATIONS = ("planes", "euler", "axis_angle", "from_to", "matrix")
VIEW_TYPES = ("chain", "composite", "regions")
ANCHORS = ("centre", "base")
# OpenPose BODY-18, the joint names priv/doc-extraction/skeleton.py reads (kept equal by a test)
BODY18 = ("nose", "neck", "r_shoulder", "r_elbow", "r_wrist", "l_shoulder", "l_elbow", "l_wrist",
          "r_hip", "r_knee", "r_ankle", "l_hip", "l_knee", "l_ankle", "r_eye", "l_eye", "r_ear", "l_ear")
RIGS = ("body18",)
# the joints of the body18 rig that a pose may turn, each moving everything below it
RIG_POSE_JOINTS = ("torso", "head", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
                   "l_hip", "r_hip", "l_knee", "r_knee")
DEFAULT_STATURE = 1.75


# ---------- construction (plain dicts; nothing here is required to write a scene by hand) ----------

def planes(*turns):
    """rotation: plane turns, each (i, j, degrees), the first applied first."""
    return {"planes": [list(t) for t in turns]}


def euler(yaw=0.0, pitch=0.0, roll=0.0):
    """rotation: 3D yaw / pitch / roll in degrees (y up). See the module docstring for the senses."""
    return {"euler": {"yaw": yaw, "pitch": pitch, "roll": roll}}


def axis_angle(axis, deg):
    return {"axis_angle": {"axis": list(axis), "deg": deg}}


def from_to(a, b):
    return {"from_to": {"from": list(a), "to": list(b)}}


def points(pts, names=None):
    s = {"type": "points", "points": [list(p) for p in pts]}
    if names is not None:
        s["names"] = list(names)
    return s


def wire(pts, edges):
    return {"type": "wire", "points": [list(p) for p in pts], "edges": [list(e) for e in edges]}


def box(size, anchor="centre"):
    return {"type": "box", "size": list(size), "anchor": anchor}


def ellipsoid(radii, anchor="centre"):
    return {"type": "ellipsoid", "radii": list(radii), "anchor": anchor}


def capsule(a, b, radius):
    return {"type": "capsule", "a": list(a), "b": list(b), "radius": radius}


def plane(size, axes=None):
    s = {"type": "plane", "size": list(size)}
    if axes is not None:
        s["axes"] = list(axes)
    return s


def skeleton(joints, bones=None):
    s = {"type": "skeleton", "joints": {k: list(v) for k, v in joints.items()}}
    if bones is not None:
        s["bones"] = [list(b) for b in bones]
    return s


def figure(stature=DEFAULT_STATURE, pose=None, root=None, proportions=None):
    """shape: the body18 rig, a standing figure `stature` tall, turned at the joints named in pose.
    proportions {measure: factor} gives it another build (RIG_PROPORTIONS; 1.0 = the average figure)."""
    s = {"type": "skeleton", "rig": "body18", "stature": stature}
    if pose:
        s["pose"] = dict(pose)
    if root is not None:
        s["root"] = list(root)
    if proportions:
        s["proportions"] = dict(proportions)
    return s


# node-level names that say a transform but are not one of the three a transform has: kept as extra
# members they would be read by nothing, and the thing would stay unturned at the origin (found once:
# sr.node("a", rotation=sr.euler(yaw=90)) validated clean and turned nothing)
NODE_MISPLACED = {"translate": "translate", "translation": "translate", "position": "translate", "pos": "translate",
                  "location": "translate", "offset": "translate", "rotate": "rotate", "rotation": "rotate",
                  "orientation": "rotate", "rot": "rotate", "scale": "scale", "scaling": "scale"}


def node(id, shape=None, *, parent=None, translate=None, rotate=None, scale=None, **extra):
    """A node. translate=, rotate= and scale= make its transform; shape= its shape; any other keyword
    is kept as a member (caption=, parts=, entity=, kind=, surface=, your own). A keyword that names a
    transform by another word (rotation=, position=, ...) is refused: it would be kept and never read."""
    wrong = sorted(k for k in extra if k in NODE_MISPLACED and k not in ("translate", "rotate", "scale"))
    if wrong:
        raise ValueError("; ".join(f"node {id!r}: {k}= is not a transform keyword, use {NODE_MISPLACED[k]}=" for k in wrong)
                         + " (the three are translate=, rotate=, scale=)")
    n = {"id": id, "parent": parent}
    t = {}
    if translate is not None:
        t["translate"] = list(translate)
    if rotate is not None:
        t["rotate"] = rotate
    if scale is not None:
        t["scale"] = scale if isinstance(scale, (int, float)) else list(scale)
    if t:
        n["transform"] = t
    if shape is not None:
        n["shape"] = shape
    n.update(extra)
    return n


def camera(id, eye, target, *, up=None, extra=None, lens="gnomonic", f=None, fov=None, w=None, h=None,
           name=None, center=None, dim=None):
    pose = {"eye": list(eye), "target": list(target)}
    if up is not None:
        pose["up"] = list(up)
    if extra is not None:
        pose["extra"] = [list(e) for e in extra]
    c = {"id": id, "pose": pose, "lens": lens}
    if dim is not None:
        c["dim"] = dim
    if f is not None:
        c["f"] = f
    if fov is not None:
        c["fov"] = fov
    if w is not None or h is not None:
        c["image"] = {"w": w, "h": h}
        if name is not None:
            c["image"]["name"] = name
    if center is not None:
        c["center"] = list(center)
    return c


def chain(id, cameras):
    return {"id": id, "type": "chain", "cameras": list(cameras)}


def group(nodes, camera, anchor="master", size="own", at=None):
    g = {"nodes": list(nodes), "camera": camera, "anchor": anchor, "size": size}
    if at is not None:
        g["at"] = list(at)
    return g


def composite(id, master, groups, order="master"):
    return {"id": id, "type": "composite", "master": master, "groups": list(groups), "order": order}


def regions(id, parts):
    """parts: [(camera id, polygon), ...]"""
    return {"id": id, "type": "regions", "regions": [{"camera": c, "polygon": [list(p) for p in poly]} for c, poly in parts]}


def scene(dim=3, nodes=(), cameras=(), views=(), *, id=None, axes=None, up=None, unit=None):
    s = {"schema": SCHEMA, "dim": dim, "nodes": list(nodes), "cameras": list(cameras)}
    if views:
        s["views"] = list(views)
    if id is not None:
        s["id"] = id
    if axes is not None:
        s["axes"] = list(axes)
    if up is not None:
        s["up"] = list(up)
    if unit is not None:
        s["unit"] = unit
    return s


# ---------- small readers shared with scene_project ----------

def axis_names(sc):
    """The scene's axis names, given or default."""
    n = sc.get("dim")
    given = sc.get("axes")
    if isinstance(given, list) and len(given) == n and all(isinstance(a, str) for a in given):
        return list(given)
    return [AXIS_NAMES[i] if i < len(AXIS_NAMES) else f"a{i}" for i in range(n)]


def axis_index(sc, a):
    """An axis given as an index or a name -> its index, or None when it is neither."""
    n = sc.get("dim")
    if isinstance(a, bool):
        return None
    if isinstance(a, int):
        return a if 0 <= a < n else None
    if isinstance(a, str):
        names = axis_names(sc)
        return names.index(a) if a in names else None
    return None


def up_axis(sc):
    """The index of the axis the scene's `up` points along most, and its sign: (index, +1 | -1)."""
    n = sc.get("dim")
    up = sc.get("up")
    if not (isinstance(up, list) and len(up) == n):
        return (1 if n >= 2 else 0), 1
    k = max(range(n), key=lambda i: abs(up[i]))
    return k, (1 if up[k] >= 0 else -1)


def lens_name(lens):
    """The canonical lens name of a camera's `lens` member (a name or a dict), or None."""
    name = lens.get("type") if isinstance(lens, dict) else lens
    if not isinstance(name, str):
        return None
    key = LENS_ALIASES.get(name.lower(), name.lower())
    return key if key in LENSES else None


def children(sc, node_id):
    return [n for n in sc["nodes"] if n.get("parent") == node_id]


def subtree(sc, node_id):
    """node_id and every node attached below it, parents first."""
    out, todo = [], [node_id]
    while todo:
        i = todo.pop(0)
        out.append(i)
        todo.extend(c["id"] for c in children(sc, i))
    return out


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


# ---------- checking ----------
#
# problems(sc) names EVERY problem in one call, each as (code, where, message): `code` is stable (the
# test collects every code this module can emit and requires a fixture for each), `where` is a path a
# person can find (nodes['crate'].transform.rotate), and the message says what to do. Nothing is
# silently ignored: an unknown key inside a closed sub-object is a problem, and at the open levels (the
# scene, a node) an extra key that is a near miss of a known one is a "did you mean" problem.

import difflib  # noqa: E402
import json  # noqa: E402

# the derived part boxes priv/doc-extraction/skeleton.py places (kept equal to skeleton.PARTS by a test)
BODY_PARTS = ("head", "torso", "l_hand", "r_hand", "l_foot", "r_foot", "l_eye", "r_eye")
# the joints each part cannot be derived without, besides nose and neck (kept equal to skeleton.PART_NEEDS)
_PART_NEEDS = {"head": ("nose", "neck"), "torso": ("l_shoulder", "r_shoulder", "l_hip", "r_hip"),
               "l_hand": ("l_wrist",), "r_hand": ("r_wrist",), "l_foot": ("l_ankle",), "r_foot": ("r_ankle",),
               "l_eye": ("l_eye",), "r_eye": ("r_eye",)}

SCENE_KEYS = ("schema", "id", "dim", "axes", "up", "unit", "nodes", "cameras", "views")       # open
NODE_KEYS = ("id", "parent", "transform", "shape", "entity", "kind", "caption", "parts", "surface")   # open
TRANSFORM_KEYS = ("translate", "rotate", "scale")
SHAPE_KEYS = {"points": ("type", "points", "names"), "wire": ("type", "points", "edges"),
              "box": ("type", "size", "anchor"), "ellipsoid": ("type", "radii", "anchor"),
              "capsule": ("type", "a", "b", "radius"), "plane": ("type", "size", "axes"),
              "skeleton": ("type", "joints", "bones", "rig", "stature", "pose", "root", "proportions")}
SKELETON_JOINTS_KEYS = ("joints", "bones")
SKELETON_RIG_KEYS = ("rig", "stature", "pose", "root", "proportions")
# the measures of the body18 rig a build may scale (kept equal to scene_nd.BODY18_PROPORTIONS by a test)
RIG_PROPORTIONS = ("torso", "head", "shoulders", "hips", "upper_arm", "forearm", "thigh", "shin")
ROTATION_INNER_KEYS = {"euler": ("yaw", "pitch", "roll"), "axis_angle": ("axis", "deg"), "from_to": ("from", "to")}
SURFACE_KEYS = ("chart", "texture")
CAMERA_KEYS = ("id", "dim", "pose", "lens", "f", "fov", "image", "center")
POSE_KEYS = ("eye", "target", "up", "extra", "matrix")
IMAGE_KEYS = ("w", "h", "name")
VIEW_KEYS = {"chain": ("id", "type", "cameras"), "composite": ("id", "type", "master", "groups", "order"),
             "regions": ("id", "type", "regions")}
GROUP_KEYS = ("nodes", "camera", "anchor", "size", "at")
REGION_KEYS = ("camera", "polygon")
GROUP_ANCHORS = ("master", "none")
GROUP_SIZES = ("own", "master")
DIRECT = "direct"
# the azimuthal ("central") lenses that take max_theta; their own reach from the axis in degrees, and
# whether that bound is inclusive (ucm's depends on xi, see _reach_deg)
CENTRAL_LENSES = ("gnomonic", "stereographic", "equidistant", "equisolid", "sine", "ucm")
_LENS_REACH = {"gnomonic": (90.0, False), "stereographic": (180.0, False), "equidistant": (180.0, False),
               "equisolid": (180.0, False), "sine": (90.0, True)}
TOL_ORTHONORMAL = 1e-6
TOL_PARALLEL = 1e-9


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _in(k, table):
    """k is a key of table (an id lookup that is safe for any JSON value)."""
    return isinstance(k, str) and k in table


def _jtype(v):
    """What a value is, in JSON words, for a message."""
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "a boolean"
    if isinstance(v, (int, float)):
        return f"the number {v!r}"
    if isinstance(v, str):
        return f"the string {v!r}"
    if isinstance(v, list):
        short = json.dumps(v)
        return short if len(short) <= 60 else f"a list of {len(v)}"
    if isinstance(v, dict):
        return "an object"
    return type(v).__name__


def _did_you_mean(key, known):
    m = difflib.get_close_matches(str(key), list(known), n=1, cutoff=0.8)
    return m[0] if m else None


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _det(m):
    """The determinant of a small square matrix (Gaussian elimination, partial pivoting)."""
    a = [list(map(float, r)) for r in m]
    n, d = len(a), 1.0
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(a[r][c]))
        if a[p][c] == 0.0:
            return 0.0
        if p != c:
            a[c], a[p] = a[p], a[c]
            d = -d
        d *= a[c][c]
        for r in range(c + 1, n):
            k = a[r][c] / a[c][c]
            for j in range(c, n):
                a[r][j] -= k * a[c][j]
    return d


def _reach_deg(name, params):
    """(degrees, inclusive): how far from the optical axis a central lens reaches; for a panoramic lens
    how far the pan may turn. None for a parallel lens."""
    if name in _LENS_REACH:
        return _LENS_REACH[name]
    if name == "ucm":
        xi = params.get("xi", 1.0)
        xi = xi if _is_num(xi) and xi >= 0 else 1.0
        return math.degrees(math.acos(-xi) if xi <= 1.0 else math.acos(-1.0 / xi)), False
    if name == "panini":
        d = params.get("d", 1.0)
        d = d if _is_num(d) and d >= 0 else 1.0
        return (math.degrees(math.acos(-d)) if d < 1.0 else 180.0), False
    if name in PANORAMIC_LENSES:
        return 180.0, False
    return None


def _lens_params(lens):
    return {k: v for k, v in lens.items() if k != "type"} if isinstance(lens, dict) else {}


def camera_dim(sc, cam):
    """The dimension a camera looks at: its own `dim`, else the scene's."""
    d = cam.get("dim") if isinstance(cam, dict) else None
    return d if _is_int(d) else sc.get("dim")


def picture_dim(sc, camera):
    """The dimension of the picture a camera (a dict, or its id) makes: its dim - 1, or k for an
    orthographic lens that keeps k axes."""
    cam = camera
    if isinstance(camera, str):
        kind, cam = find_view(sc, camera)
        if kind != "camera":
            raise KeyError(f"{camera!r} is a {kind} view, not a camera")
    lens = cam.get("lens", "gnomonic")
    if lens_name(lens) == "orthographic" and _is_int(_lens_params(lens).get("k")):
        return _lens_params(lens)["k"]
    n = camera_dim(sc, cam)
    return n - 1 if _is_int(n) else None


def view_ids(sc):
    """Every id a picture can be made from: the camera ids, then the compound view ids."""
    return ([c.get("id") for c in sc.get("cameras") or [] if isinstance(c, dict)]
            + [v.get("id") for v in sc.get("views") or [] if isinstance(v, dict)])


def find_view(sc, id):
    """("camera" | "chain" | "composite" | "regions", the dict) for a camera or view id."""
    for c in sc.get("cameras") or []:
        if isinstance(c, dict) and c.get("id") == id:
            return "camera", c
    for v in sc.get("views") or []:
        if isinstance(v, dict) and v.get("id") == id:
            return v.get("type"), v
    raise KeyError(f"no camera or view {id!r} in the scene; the ids are {view_ids(sc)}")


def charts(sc, shape):
    """The surface charts a shape has: plane -> ["plane"]; a box in a 3D scene -> one "face:+x",
    "face:-x", ... per signed axis name; an ellipsoid in a 3D scene -> ["lonlat"]; else []."""
    t = shape.get("type") if isinstance(shape, dict) else None
    if t == "plane":
        return ["plane"]
    if sc.get("dim") == 3 and t == "box":
        return [f"face:{s}{a}" for a in axis_names(sc) for s in "+-"]
    if sc.get("dim") == 3 and t == "ellipsoid":
        return ["lonlat"]
    return []


class _Checker:
    def __init__(self, sc):
        self.sc = sc
        self.out = []
        self.n = None
        self.names = []

    def add(self, code, where, message):
        self.out.append((code, where, message))

    # ----- members -----

    def closed(self, obj, allowed, where, what):
        """Every key of a closed sub-object must be one it has."""
        for k in obj:
            if k not in allowed:
                m = _did_you_mean(k, allowed)
                hint = f"; did you mean {m!r}?" if m else ""
                self.add("unknown_key", f"{where}.{k}",
                         f"{what} has no member {k!r}{hint} (it would be ignored); its members are {', '.join(allowed)}")

    def open(self, obj, known, where, what):
        """Extra keys are kept at an open level, unless one is a near miss of a known key."""
        for k in obj:
            if k in known:
                continue
            m = _did_you_mean(k, known)
            if m:
                self.add("unknown_key", f"{where}.{k}",
                         f"{k!r} is not a {what} member: did you mean {m!r}? Extra members are kept, but this one "
                         f"looks like a typo, and its value would never be read as {m!r}. Rename it.")

    def vec(self, v, n, where, what, code="vector"):
        """A list of n finite numbers (n None: any length >= 1), or None after reporting."""
        ok = isinstance(v, list) and v and all(_is_num(x) for x in v) and (n is None or len(v) == n)
        if ok:
            return [float(x) for x in v]
        want = f"{n} finite numbers" if n is not None else "a list of finite numbers"
        ctx = f", one per axis of the {n}D space it lives in" if n is not None else ""
        self.add(code, where, f"{what} must be {want}{ctx}; got {_jtype(v)}"
                 + ("" if not isinstance(v, list) or all(_is_num(x) for x in v) else " (not all finite numbers)"))
        return None

    def axis(self, a):
        return axis_index(self.sc, a) if self.n is not None else None

    def string(self, obj, key, where, what):
        if key in obj and not (isinstance(obj[key], str) and obj[key].strip()):
            self.add("field_type", f"{where}.{key}", f"{what} must be a non-empty string; got {_jtype(obj[key])}")

    # ----- matrices and rotations -----

    def matrix(self, m, n, where, what, code):
        if not (isinstance(m, list) and len(m) == n and all(isinstance(r, list) and len(r) == n for r in m)):
            self.add(code, where, f"{what} must be {n} rows of {n} numbers ({n} x {n}); got {_jtype(m)}"
                     + (f" with rows of {sorted({len(r) for r in m if isinstance(r, list)})}" if isinstance(m, list) else ""))
            return
        if not all(_is_num(x) for r in m for x in r):
            self.add(code, where, f"{what} has an entry that is not a finite number")
            return
        worst, at = 0.0, None
        for i in range(n):
            for j in range(i, n):
                e = abs(_dot(m[i], m[j]) - (1.0 if i == j else 0.0))
                if e > worst:
                    worst, at = e, (i, j)
        if worst > TOL_ORTHONORMAL:
            i, j = at
            which = f"row {i} has length^2 {_dot(m[i], m[i]):.6g}" if i == j else \
                f"rows {i} and {j} have dot product {_dot(m[i], m[j]):.6g}"
            self.add(code, where, f"{what} is not orthonormal within {TOL_ORTHONORMAL}: {which}; its rows must be unit "
                                  f"length and mutually perpendicular")
            return
        d = _det(m)
        if d < 0:
            self.add(code, where, f"{what} has determinant {d:.6g}, not +1: it is a mirror, not a rotation. Negate one "
                                  f"row" + (" (for a mirrored node use a negative scale instead)"
                                            if code == "rotation_matrix" else ""))

    def rotation(self, r, n, where):
        if not isinstance(r, dict):
            self.add("rotation_form", where, f"a rotation must be an object with one of {', '.join(ROTATIONS)}; "
                                             f"got {_jtype(r)}")
            return
        forms = [k for k in r if k in ROTATIONS]
        others = [k for k in r if k not in ROTATIONS]
        if len(forms) != 1:
            hints = [f"{k!r} (did you mean {_did_you_mean(k, ROTATIONS)!r}?)" if _did_you_mean(k, ROTATIONS) else repr(k)
                     for k in others]
            self.add("rotation_form", where,
                     f"a rotation must have exactly one of {', '.join(ROTATIONS)}; it has "
                     + (", ".join(map(repr, forms)) if forms else "none") + (f" (other keys: {', '.join(hints)})" if hints else ""))
            return
        self.closed(r, (forms[0],), where, f"a {forms[0]} rotation")
        form, v = forms[0], r[forms[0]]
        w = f"{where}.{form}"
        if form in ("euler", "axis_angle"):
            if n != 3:
                self.add("rotation_3d_only", w, f"{form} is defined only in a 3D scene; this one has dim {n}. "
                                                f"Use planes ([[i, j, degrees], ...]) instead")
                return
            su = self.sc.get("up")
            good_up = isinstance(su, list) and len(su) == 3 and all(_is_num(x) for x in su) and any(su)
            ua = up_axis(self.sc) if good_up else (1, 1)          # a broken up is reported as `up`
            if form == "euler" and ua != (1, 1) and self.n == 3:
                self.add("rotation_3d_only", w, f"euler assumes y (axis 1) is up, but this scene's up is axis "
                                                f"{ua[0]} ({'+' if ua[1] > 0 else '-'}{self.names[ua[0]]}): yaw would not "
                                                f"turn about the up axis. Use planes instead")
                return
        if form == "planes":
            if not isinstance(v, list):
                self.add("rotation_form", w, f"planes must be a list of [i, j, degrees]; got {_jtype(v)}")
                return
            for k, t in enumerate(v):
                if not (isinstance(t, list) and len(t) == 3 and _is_num(t[2])):
                    self.add("rotation_form", f"{w}[{k}]", f"a plane turn must be [i, j, degrees] with a numeric angle; "
                                                           f"got {_jtype(t)}")
                    continue
                i, j = self.axis(t[0]), self.axis(t[1])
                if self.n is None:
                    continue
                if i is None or j is None:
                    bad = t[0] if i is None else t[1]
                    self.add("rotation_axis", f"{w}[{k}]", f"{bad!r} is not an axis of this {self.n}D scene; give an index "
                                                           f"0..{self.n - 1} or a name of {self.names}")
                elif i == j:
                    self.add("rotation_axis", f"{w}[{k}]", f"turns axis {t[0]!r} toward itself; a plane needs two "
                                                           f"different axes")
            return
        if form == "matrix":
            self.matrix(v, n, w, "the rotation matrix", code="rotation_matrix")
            return
        if not isinstance(v, dict):
            self.add("rotation_form", w, f"{form} must be an object with {', '.join(ROTATION_INNER_KEYS[form])}; "
                                         f"got {_jtype(v)}")
            return
        keys = ROTATION_INNER_KEYS[form]
        self.closed(v, keys, w, form)
        if form == "euler":
            for k in keys:
                if k in v and not _is_num(v[k]):
                    self.add("rotation_form", f"{w}.{k}", f"{k} must be a number of degrees; got {_jtype(v[k])}")
            return
        missing = [k for k in keys if k not in v]
        if missing:
            self.add("rotation_form", w, f"{form} needs {', '.join(keys)}; missing {', '.join(missing)}")
        if form == "axis_angle":
            if "deg" in v and not _is_num(v["deg"]):
                self.add("rotation_form", f"{w}.deg", f"deg must be a number of degrees; got {_jtype(v['deg'])}")
            if "axis" in v:
                a = self.vec(v["axis"], 3, f"{w}.axis", "the axis")
                if a is not None and not any(a):
                    self.add("rotation_zero", f"{w}.axis", "the axis has zero length, so it names no direction; give a "
                                                           "non-zero axis")
            return
        vs = {}
        for k in ("from", "to"):
            if k in v:
                vs[k] = self.vec(v[k], n, f"{w}.{k}", f"from_to's {k!r}")
                if vs[k] is not None and not any(vs[k]):
                    self.add("rotation_zero", f"{w}.{k}", f"{k!r} has zero length, so it names no direction")
                    vs[k] = None
        a, b = vs.get("from"), vs.get("to")
        if a is not None and b is not None and n >= 3:
            c = _dot(a, b) / math.sqrt(_dot(a, a) * _dot(b, b))
            if c < -1.0 + 1e-9:
                self.add("rotation_opposite", w,
                         "from and to point in opposite directions, so 'the smallest turn' between them is not "
                         "determined (any half turn through a plane containing them will do, and one would be picked "
                         "for you); say which with planes, e.g. [[i, j, 180]]")

    # ----- the scene -----

    def run(self):
        sc = self.sc
        if not isinstance(sc, dict) or sc.get("schema") != SCHEMA:
            got = _jtype(sc.get("schema")) if isinstance(sc, dict) else _jtype(sc)
            self.add("schema", "scene", f"a scene is an object with schema {SCHEMA!r}; got {got}")
            return self.out
        self.open(sc, SCENE_KEYS, "scene", "scene")
        dim = sc.get("dim")
        if _is_int(dim) and dim >= 2:
            self.n = dim
            self.names = axis_names(sc)
        else:
            self.add("dim", "scene.dim", f"dim must be an integer >= 2 (the number of axes of the world); got {_jtype(dim)}")
        n = self.n
        if "axes" in sc and n is not None:
            a = sc["axes"]
            if not (isinstance(a, list) and len(a) == n and all(isinstance(x, str) and x for x in a) and len(set(a)) == n):
                self.add("axes", "scene.axes", f"axes must be {n} distinct non-empty strings (one name per axis); "
                                               f"got {a!r}")
        if "up" in sc:
            u = self.vec(sc["up"], n, "scene.up", "up", code="up")
            if u is not None and not any(u):
                self.add("up", "scene.up", "up is all zeros, so it names no direction; give the world's up, e.g. "
                                           + str([1 if i == 1 else 0 for i in range(n or 3)]))
        for key in ("id", "unit"):
            self.string(sc, key, "scene", f"the scene's {key}")
        lists = {}
        for key in ("nodes", "cameras", "views"):
            v = sc.get(key, [] if key == "views" else None)
            if not isinstance(v, list):
                self.add("list", f"scene.{key}", f"{key} must be a list (it may be empty); got {_jtype(v)}")
                v = []
            good = []
            for i, e in enumerate(v):
                if isinstance(e, dict):
                    good.append((i, e))
                else:
                    self.add("list", f"{key}[{i}]", f"each of {key} must be an object; got {_jtype(e)}")
            lists[key] = good
        nodes = self.nodes(lists["nodes"])
        cams, views = self.ids(lists["cameras"], lists["views"])
        for i, c in lists["cameras"]:
            self.camera(i, c)
        for i, v in lists["views"]:
            self.view(i, v, nodes, cams, views)
        return self.out

    # ----- nodes -----

    def nodes(self, entries):
        sc, n = self.sc, self.n
        byid, wheres = {}, {}
        for i, nd in entries:
            nid = nd.get("id")
            if not (isinstance(nid, str) and nid):
                self.add("node_id", f"nodes[{i}]", f"a node needs an id, a non-empty string; got {_jtype(nid)}")
            elif nid in byid:
                self.add("node_duplicate", f"nodes[{i}]", f"node id {nid!r} is already used by an earlier node; node ids "
                                                          f"must be unique")
            else:
                byid[nid] = nd
                wheres[id(nd)] = f"nodes[{nid!r}]"
        for i, nd in entries:
            where = wheres.get(id(nd), f"nodes[{i}]")
            self.open(nd, NODE_KEYS, where, "node")
            for k in nd:
                if k in NODE_MISPLACED:
                    self.add("unknown_key", f"{where}.{k}",
                             f"{k!r} at the node's own level is not read: a node is moved and turned by its 'transform' "
                             f"member. Write \"transform\": {{\"{NODE_MISPLACED[k]}\": ...}} (its members are "
                             f"{', '.join(TRANSFORM_KEYS)}).")
            p = nd.get("parent")
            if p is not None and not _in(p, byid):
                self.add("node_parent", f"{where}.parent", f"parent {p!r} is not a node of this scene; give a node id "
                                                           f"or null (the world)")
            for key in ("entity", "kind", "caption"):
                self.string(nd, key, where, key)
            if "transform" in nd:
                self.transform(nd["transform"], f"{where}.transform")
            shape = nd.get("shape")
            if "shape" in nd:
                shape = self.shape(shape, f"{where}.shape")
            if "parts" in nd:
                self.parts(nd["parts"], shape, f"{where}.parts", nd.get("kind"))
            if "surface" in nd:
                self.surface(nd["surface"], shape, f"{where}.surface")
        seen_loops = set()
        for nid, nd in byid.items():
            chain, p = [nid], nd.get("parent")
            while _in(p, byid):
                if p in chain:
                    loop = chain[chain.index(p):] + [p]
                    key = frozenset(loop)
                    if key not in seen_loops:
                        seen_loops.add(key)
                        self.add("node_cycle", f"nodes[{loop[0]!r}].parent",
                                 f"the parent chain loops: {' -> '.join(map(repr, loop))}; a node cannot hang below "
                                 f"itself. Attach one of them to another node or to null (the world)")
                    break
                chain.append(p)
                p = byid[p].get("parent")
        return byid

    def transform(self, t, where):
        n = self.n
        if not isinstance(t, dict):
            self.add("list", where, f"transform must be an object with "
                                                                  f"{', '.join(TRANSFORM_KEYS)}; got {_jtype(t)}")
            return
        self.closed(t, TRANSFORM_KEYS, where, "a transform")
        if "translate" in t:
            self.vec(t["translate"], n, f"{where}.translate", "translate")
        if "rotate" in t and n is not None:
            self.rotation(t["rotate"], n, f"{where}.rotate")
        if "scale" in t:
            s = t["scale"]
            ok = (_is_num(s) and s != 0) or (isinstance(s, list) and len(s) == n and all(_is_num(x) and x != 0 for x in s))
            if not ok:
                self.add("scale", f"{where}.scale", f"scale must be a finite non-zero number or {n} of them (one per "
                                                    f"axis; a negative one mirrors); got {_jtype(s)}")

    def shape(self, s, where):
        """Checks a shape; returns it when its type is known (for parts / surface), else None."""
        n = self.n
        if not isinstance(s, dict) or s.get("type") not in SHAPES:
            t = s.get("type") if isinstance(s, dict) else s
            m = _did_you_mean(t, SHAPES) if isinstance(t, str) else None
            self.add("shape_type", f"{where}.type" if isinstance(s, dict) else where,
                     f"unknown shape type {_jtype(t)}" + (f" (did you mean {m!r}?)" if m else "")
                     + f"; the shapes are {', '.join(SHAPES)}")
            return None
        t = s["type"]
        self.closed(s, SHAPE_KEYS[t], where, f"a {t} shape")
        if t in ("points", "wire"):
            pts = s.get("points")
            if not (isinstance(pts, list) and pts):
                self.add("shape_points", f"{where}.points", f"a {t} needs points, a non-empty list of {n}-vectors; "
                                                            f"got {_jtype(pts)}")
                pts = []
            for k, p in enumerate(pts):
                self.vec(p, n, f"{where}.points[{k}]", "a point")
            if t == "points" and "names" in s:
                nm = s["names"]
                if not (isinstance(nm, list) and all(isinstance(x, str) for x in nm) and len(nm) == len(pts)):
                    self.add("shape_points", f"{where}.names", f"names must be {len(pts)} strings, one per point; "
                                                               f"got {_jtype(nm)}")
            if t == "wire":
                ed = s.get("edges")
                if not isinstance(ed, list):
                    self.add("shape_edge", f"{where}.edges", f"a wire needs edges, a list of [i, j] point indices; "
                                                             f"got {_jtype(ed)}")
                    ed = []
                for k, e in enumerate(ed):
                    if not (isinstance(e, list) and len(e) == 2 and all(_is_int(x) and 0 <= x < len(pts) for x in e)
                            and e[0] != e[1]):
                        self.add("shape_edge", f"{where}.edges[{k}]", f"an edge must be two different point indices in "
                                                                      f"0..{len(pts) - 1}; got {e!r}")
        elif t in ("box", "ellipsoid"):
            key = "size" if t == "box" else "radii"
            self.sizes(s.get(key), n, f"{where}.{key}", key)
            if "anchor" in s and s["anchor"] not in ANCHORS:
                self.add("shape_anchor", f"{where}.anchor", f"anchor must be one of {', '.join(ANCHORS)}; "
                                                            f"got {_jtype(s['anchor'])}")
        elif t == "capsule":
            for k in ("a", "b"):
                self.vec(s.get(k), n, f"{where}.{k}", f"the capsule's end {k!r}")
            self.sizes(s.get("radius"), None, f"{where}.radius", "radius")
        elif t == "plane":
            self.sizes(s.get("size"), 2, f"{where}.size", "size ([w, h])")
            if "axes" in s:
                a = s["axes"]
                idx = [self.axis(x) for x in a] if isinstance(a, list) and len(a) == 2 else None
                if n is not None and (idx is None or None in idx or idx[0] == idx[1]):
                    self.add("shape_axes", f"{where}.axes", f"a plane's axes must be two different axes of the scene "
                                                            f"(indices 0..{n - 1} or names {self.names}); got {a!r}")
        else:
            self.skeleton(s, where)
        return s

    def sizes(self, v, count, where, what):
        """count None: one positive number; else a list of `count` positive numbers."""
        if count is None:
            if not (_is_num(v) and v > 0):
                self.add("shape_size", where, f"{what} must be a positive finite number; got {_jtype(v)}")
            return
        if not (isinstance(v, list) and len(v) == count and all(_is_num(x) and x > 0 for x in v)):
            self.add("shape_size", where, f"{what} must be {count} positive finite numbers; got {_jtype(v)}")

    def skeleton(self, s, where):
        n = self.n
        has_j, has_r = "joints" in s, "rig" in s
        if has_j == has_r:
            self.add("skeleton_form", where, "a skeleton gives either joints ({name: point}) or a rig (\"body18\"), "
                                             + ("not both" if has_j else "and this one gives neither"))
            return
        stray = [k for k in (SKELETON_RIG_KEYS if has_j else SKELETON_JOINTS_KEYS) if k in s]
        if stray:
            self.add("skeleton_form", where, f"{', '.join(stray)} belong(s) to a "
                                             f"{'rig' if has_j else 'joints'} skeleton, and this one gives "
                                             f"{'joints' if has_j else 'a rig'}; it would be ignored. Remove it")
        if has_j:
            js = s["joints"]
            if not (isinstance(js, dict) and js):
                self.add("shape_points", f"{where}.joints", f"joints must be a non-empty object {{name: point}}; "
                                                            f"got {_jtype(js)}")
                js = {}
            pts = {k: self.vec(p, n, f"{where}.joints[{k!r}]", f"joint {k!r}") for k, p in js.items()}
            bones = s.get("bones", [])
            if not isinstance(bones, list):
                self.add("shape_edge", f"{where}.bones", f"bones must be a list of [joint, joint]; got {_jtype(bones)}")
                bones = []
            for k, b in enumerate(bones):
                if not (isinstance(b, list) and len(b) == 2 and all(isinstance(x, str) for x in b)):
                    self.add("shape_edge", f"{where}.bones[{k}]", f"a bone is [joint, joint] (two joint names); got {b!r}")
                elif b[0] == b[1]:
                    self.add("shape_edge", f"{where}.bones[{k}]", f"bone {b!r} joins joint {b[0]!r} to itself")
                elif b[0] not in js or b[1] not in js:
                    miss = [x for x in b if x not in js]
                    self.add("shape_edge", f"{where}.bones[{k}]", f"bone {b!r} names joint(s) {miss} that are not given; "
                                                                  f"the joints are {sorted(js)}")
                elif pts[b[0]] is not None and pts[b[1]] is not None and pts[b[0]] == pts[b[1]]:
                    self.add("bone_length", f"{where}.bones[{k}]", f"bone {b!r} has zero length: both joints are at "
                                                                   f"{pts[b[0]]}; move one")
            return
        if s["rig"] not in RIGS:
            self.add("rig", f"{where}.rig", f"unknown rig {_jtype(s['rig'])}; the rigs are {', '.join(RIGS)}")
        if n is not None and n != 3:
            self.add("rig_3d_only", f"{where}.rig", f"the {s['rig']} rig is a 3D figure and this scene has dim {n}; "
                                                    f"give the joints outright instead")
            return
        if "stature" in s:
            self.sizes(s["stature"], None, f"{where}.stature", "stature (the figure's height)")
        if "root" in s:
            self.vec(s["root"], 3, f"{where}.root", "root")
        if "proportions" in s:
            pr = s["proportions"]
            if not isinstance(pr, dict):
                self.add("rig_proportion", f"{where}.proportions", f"proportions must be an object {{measure: factor}}; "
                                                                   f"got {_jtype(pr)}")
            else:
                for k, v in pr.items():
                    if k not in RIG_PROPORTIONS:
                        m = _did_you_mean(k, RIG_PROPORTIONS)
                        self.add("rig_proportion", f"{where}.proportions.{k}",
                                 f"{k!r} is not a measure the rig scales" + (f" (did you mean {m!r}?)" if m else "")
                                 + f"; the measures are {', '.join(RIG_PROPORTIONS)}")
                    elif not (_is_num(v) and v > 0):
                        self.add("rig_proportion", f"{where}.proportions.{k}",
                                 f"the factor for {k!r} must be a positive finite number (1.0 = the average figure); "
                                 f"got {_jtype(v)}")
        if "pose" in s:
            pose = s["pose"]
            if not isinstance(pose, dict):
                self.add("rig_joint", f"{where}.pose", f"pose must be an object {{joint: rotation}}; got {_jtype(pose)}")
                return
            for j, r in pose.items():
                if j not in RIG_POSE_JOINTS:
                    m = _did_you_mean(j, RIG_POSE_JOINTS)
                    self.add("rig_joint", f"{where}.pose.{j}", f"{j!r} is not a joint the rig turns"
                                                               + (f" (did you mean {m!r}?)" if m else "")
                                                               + f"; the joints are {', '.join(RIG_POSE_JOINTS)}")
                elif isinstance(r, list):
                    # a direction: where that segment points, in the figure's own frame
                    d = self.vec(r, 3, f"{where}.pose.{j}", f"the direction {j!r} points in")
                    if d is not None and not any(d):
                        self.add("rotation_zero", f"{where}.pose.{j}", f"the direction for {j!r} has zero length, so it "
                                                                     f"points nowhere; give where the segment points, "
                                                                     f"e.g. [1, 0, 0] for the figure's own left")
                else:
                    self.rotation(r, 3, f"{where}.pose.{j}")

    def parts(self, parts, shape, where, kind=None):
        # a `pointer` node (a points shape named pivot/tip) may caption its two ends
        if kind == "pointer" and isinstance(shape, dict) and shape.get("type") == "points":
            if not (isinstance(parts, dict) and all(k in ("pivot", "tip") and isinstance(v, str) and v.strip()
                                                    for k, v in parts.items())):
                self.add("parts", where, "a pointer node's parts may only give 'pivot' and 'tip' a caption each")
            return
        if not (isinstance(shape, dict) and shape.get("type") == "skeleton"):
            self.add("parts", where, "parts belong on a node whose shape is a skeleton (body-18 joints or the body18 "
                                     "rig); this node's is " + (repr(shape.get("type")) if isinstance(shape, dict) else "none"))
            return
        if not isinstance(parts, dict):
            self.add("parts", where, f"parts must be an object {{part: caption}}; got {_jtype(parts)}")
            return
        js = shape.get("joints") if isinstance(shape.get("joints"), dict) else None
        for p, cap in parts.items():
            if p not in BODY_PARTS:
                m = _did_you_mean(p, BODY_PARTS)
                self.add("parts", f"{where}.{p}", f"unknown part {p!r}" + (f" (did you mean {m!r}?)" if m else "")
                         + f"; the parts are {', '.join(BODY_PARTS)}")
            elif not (isinstance(cap, str) and cap.strip()):
                self.add("parts", f"{where}.{p}", f"part {p!r} needs a caption saying what it looks like (a non-empty "
                                                  f"string); got {_jtype(cap)}")
            elif js is not None:
                miss = [j for j in _PART_NEEDS[p] + ("nose", "neck") if j not in js]
                if miss:
                    self.add("parts", f"{where}.{p}", f"part {p!r} is derived from joint(s) {sorted(set(miss))}, which "
                                                      f"the skeleton does not give (body-18 names: {', '.join(BODY18)})")

    def surface(self, sf, shape, where):
        if not isinstance(sf, dict):
            self.add("surface_chart", where, f"surface must be an object {{chart?, texture?}}; got {_jtype(sf)}")
            return
        self.closed(sf, SURFACE_KEYS, where, "a surface")
        have = charts(self.sc, shape) if shape is not None else []
        t = shape.get("type") if isinstance(shape, dict) else None
        if not have:
            self.add("surface_chart", where, f"this node's shape ({t!r}) has no surface chart, so a surface cannot be "
                                             f"placed on it; charts exist for a plane, and for a box or an ellipsoid in "
                                             f"a 3D scene")
            return
        if "chart" not in sf:
            if len(have) != 1:
                self.add("surface_chart", where, f"a {t} has {len(have)} charts, so surface.chart must say which: "
                                                 f"{', '.join(have)}")
        elif sf["chart"] not in have:
            self.add("surface_chart", f"{where}.chart", f"a {t} has no chart {_jtype(sf['chart'])}; its charts are "
                                                        f"{', '.join(have)}")

    # ----- cameras and views -----

    def ids(self, cams, views):
        byc, byv, used = {}, {}, {}
        for kind, entries, table in (("camera", cams, byc), ("view", views, byv)):
            for i, e in entries:
                eid = e.get("id")
                if not (isinstance(eid, str) and eid):
                    msg = f"a {kind} needs an id, a non-empty string, unique among cameras and views; got {_jtype(eid)}"
                    if kind == "camera":
                        self.add("camera_id", f"cameras[{i}]", msg)
                    else:
                        self.add("view_id", f"views[{i}]", msg)
                elif eid in used or eid == DIRECT:
                    why = (f"is already the id of {used[eid]}" if eid in used
                           else f"is reserved: a group's camera {DIRECT!r} means the master turned to face it")
                    self.add("id_duplicate", f"{kind}s[{i}]", f"id {eid!r} {why}; ids must be unique across cameras and "
                                                              f"views")
                else:
                    used[eid] = f"{kind}s[{i}]"
                    table[eid] = e
        self._where = {id(e): f"{k}s[{e['id']!r}]" for k, t in (("camera", byc), ("view", byv)) for e in t.values()}
        return byc, byv

    def camera(self, i, c):
        where = self._where.get(id(c), f"cameras[{i}]")
        sn = self.n
        self.closed(c, CAMERA_KEYS, where, "a camera")
        n = sn
        if "dim" in c:
            d = c["dim"]
            if not (_is_int(d) and 2 <= d and (sn is None or d <= sn)):
                self.add("camera_dim", f"{where}.dim", f"a camera's dim must be an integer from 2 to the scene's "
                                                       f"{sn}; got {_jtype(d)}")
            else:
                n = d
        # the lens
        lname, params = None, {}
        if "lens" not in c:
            self.add("lens_unknown", f"{where}.lens", f"a camera needs a lens: one of {', '.join(LENSES)} "
                                                      f"(also: {', '.join(sorted(LENS_ALIASES))})")
        else:
            lens = c["lens"]
            lname = lens_name(lens)
            if lname is None:
                got = lens.get("type") if isinstance(lens, dict) else lens
                m = _did_you_mean(got.lower(), LENSES + tuple(LENS_ALIASES)) if isinstance(got, str) else None
                self.add("lens_unknown", f"{where}.lens", f"unknown lens {_jtype(got)}"
                                                          + (f" (did you mean {m!r}?)" if m else "")
                                                          + f"; the lenses are {', '.join(LENSES)} "
                                                          f"(also: {', '.join(sorted(LENS_ALIASES))})")
            else:
                params = _lens_params(lens)
                self.lens(lname, params, n, f"{where}.lens")
        # the pose
        pose = c.get("pose")
        eye = target = None
        if not isinstance(pose, dict):
            self.add("camera_pose", f"{where}.pose", f"a camera needs a pose {{eye, target, up?}} or {{eye, matrix}}; "
                                                     f"got {_jtype(pose)}")
        else:
            pw = f"{where}.pose"
            self.closed(pose, POSE_KEYS, pw, "a camera pose")
            if "eye" not in pose:
                self.add("camera_pose", pw, "the pose has no eye (where the camera is)")
            else:
                eye = self.vec(pose["eye"], n, f"{pw}.eye", "eye")
            if ("target" in pose) == ("matrix" in pose):
                self.add("camera_pose", pw, "the pose needs exactly one of target (a point to look at) and matrix (the "
                                            "camera's axes as rows); it has " + ("both" if "target" in pose else "neither"))
            elif "matrix" in pose:
                if n is not None:
                    self.matrix(pose["matrix"], n, f"{pw}.matrix", "the camera matrix", code="camera_matrix")
                stray = [k for k in ("up", "extra") if k in pose]
                if stray:
                    self.add("camera_pose", pw, f"{', '.join(stray)} only orient a camera given a target; with a matrix "
                                                f"they would be ignored. Remove them")
            else:
                target = self.vec(pose["target"], n, f"{pw}.target", "target")
            up = None
            if "up" in pose:
                up = self.vec(pose["up"], n, f"{pw}.up", "the camera's up")
            elif "matrix" not in pose and n is not None:
                su = self.sc.get("up")
                if n == sn and isinstance(su, list) and len(su) == n and all(_is_num(x) for x in su) and any(su):
                    up = [float(x) for x in su]
                else:
                    up = [1.0 if k == 1 else 0.0 for k in range(n)]
            extra = []
            if "extra" in pose:
                ex = pose["extra"]
                if not isinstance(ex, list):
                    self.add("vector", f"{pw}.extra", f"extra must be a list of {n}-vectors; got {_jtype(ex)}")
                    ex = []
                if n is not None and len(ex) > max(n - 3, 0):
                    self.add("camera_pose", f"{pw}.extra", f"a {n}D camera takes at most {max(n - 3, 0)} extra direction(s) "
                                                           f"(n - 3); {len(ex)} given, the rest would be ignored")
                extra = [self.vec(e, n, f"{pw}.extra[{k}]", "an extra direction") for k, e in enumerate(ex)]
            if eye is not None and target is not None:
                self.degenerate(eye, target, up, "up" in pose, extra, n, pw)
        # the scale and the picture
        pdim = None
        if n is not None:
            k = params.get("k")
            if lname == "orthographic" and "k" in params:
                pdim = k if _is_int(k) and 1 <= k <= n - 1 else None       # reported as lens_param; unknown here
            else:
                pdim = n - 1
        if "f" in c and "fov" in c:
            self.add("camera_scale", where, "give f or fov, not both")
        if "f" in c and not (_is_num(c["f"]) and c["f"] > 0):
            self.add("camera_scale", f"{where}.f", f"f must be a positive finite number (picture units per focal length"
                                                   f"{', per world unit for orthographic' if lname == 'orthographic' else ''}); "
                                                   f"got {_jtype(c['f'])}")
        if "fov" in c:
            fov = c["fov"]
            if lname == "orthographic":
                self.add("camera_scale", f"{where}.fov", "an orthographic lens has no field of view; give its scale f "
                                                         "(picture units per world unit)")
            elif not (_is_num(fov) and 0 < fov < 360):
                self.add("camera_scale", f"{where}.fov", f"fov must be a number of degrees in (0, 360); got {_jtype(fov)}")
            elif lname is not None:
                reach = _reach_deg(lname, params)
                mt = params.get("max_theta_deg", math.degrees(params["max_theta"]) if _is_num(params.get("max_theta")) else None)
                lim, incl = reach
                if _is_num(mt) and mt < lim:
                    lim, incl = mt, True
                if fov / 2 > lim or (fov / 2 == lim and not incl):
                    self.add("camera_scale", f"{where}.fov", f"the {lname} lens reaches {lim:.6g} degrees from its axis, "
                                                             f"so a full fov of {fov} (half {fov / 2:g}) cannot be shown; "
                                                             f"give a fov {'<=' if incl else 'below'} {2 * lim:.6g}")
            if "image" not in c:
                self.add("camera_scale", f"{where}.fov", "fov is spread across the picture's width, so it needs an "
                                                         "image {w, h}; give one, or give f instead")
        if "image" in c:
            img = c["image"]
            if pdim is not None and pdim != 2:
                self.add("image", f"{where}.image", f"this camera's picture is {pdim}D, not 2D, so it has no image "
                                                    f"(a camera inside a chain that makes a 3D picture has none). Remove it")
            elif not isinstance(img, dict):
                self.add("image", f"{where}.image", f"image must be an object {{w, h, name?}}; got {_jtype(img)}")
            else:
                self.closed(img, IMAGE_KEYS, f"{where}.image", "an image")
                for k in ("w", "h"):
                    if not (_is_num(img.get(k)) and img[k] > 0):
                        self.add("image", f"{where}.image.{k}", f"{k} must be a positive number of pixels; "
                                                                f"got {_jtype(img.get(k))}")
                if "name" in img and not isinstance(img["name"], str):
                    self.add("image", f"{where}.image.name", f"name must be a string; got {_jtype(img['name'])}")
            if "f" not in c and "fov" not in c:
                self.add("camera_scale", where, "a camera with an image needs its scale: f (pixels per focal length) or "
                                                "fov (degrees across the width); without one f would be 1 pixel")
        if "center" in c and pdim is not None:
            ce = c["center"]
            if not (isinstance(ce, list) and len(ce) == pdim and all(_is_num(x) for x in ce)):
                self.add("center", f"{where}.center", f"center must be {pdim} number(s), one per axis of this camera's "
                                                      f"{pdim}D picture; got {_jtype(ce)}")

    def lens(self, name, params, n, where):
        if name in PANORAMIC_LENSES and n is not None and n < 3:
            self.add("lens_dim", where, f"the {name} lens is panoramic and needs a camera of dim 3 or more; this camera's "
                                        f"is {n}. Use a central lens (gnomonic, ...)")
        allowed = LENS_PARAMS.get(name, ()) + (("max_theta", "max_theta_deg") if name in CENTRAL_LENSES else ())
        for k, v in params.items():
            if k not in allowed:
                m = _did_you_mean(k, allowed)
                self.add("lens_param", f"{where}.{k}", f"the {name} lens takes no parameter {k!r}"
                                                       + (f" (did you mean {m!r}?)" if m else "")
                                                       + f"; it takes {', '.join(allowed) if allowed else 'none'}")
            elif k == "shear":
                kk = params.get("k") if _is_int(params.get("k")) else (n - 1 if n is not None else None)
                if not (isinstance(v, list) and all(_is_num(x) for x in v) and (kk is None or len(v) == kk)):
                    self.add("lens_param", f"{where}.shear", f"shear must be {kk} numbers, one per picture axis; "
                                                             f"got {_jtype(v)}")
            elif not _is_num(v):
                self.add("lens_param", f"{where}.{k}", f"{k} must be a number; got {_jtype(v)}")
            elif k == "k":
                if not (_is_int(v) and n is not None and 1 <= v <= n - 1):
                    self.add("lens_param", f"{where}.k", f"k (the picture's dimension) must be an integer from 1 to "
                                                         f"{(n or 2) - 1} for a camera of dim {n}; got {_jtype(v)}")
            elif k in ("xi", "d") and v < 0:
                self.add("lens_param", f"{where}.{k}", f"{k} must be >= 0; got {v!r}")
        if "max_theta" in params and "max_theta_deg" in params:
            self.add("lens_param", where, "give max_theta (radians) or max_theta_deg, not both")
        for k, scale in (("max_theta_deg", 1.0), ("max_theta", 180.0 / math.pi)):
            v = params.get(k)
            if k in allowed and _is_num(v):
                lim, incl = _reach_deg(name, params)
                deg = v * scale
                if not 0 < deg <= lim:
                    self.add("lens_param", f"{where}.{k}", f"{k} is how far from the axis the {name} lens may reach; it "
                                                           f"must lie in (0, {lim:.6g}] degrees, got {deg:.6g} degrees")

    def degenerate(self, eye, target, up, up_given, extra, n, where):
        f = [t - e for t, e in zip(target, eye)]
        if not any(f):
            self.add("camera_degenerate", where, f"eye and target are the same point {eye}: the camera has no view "
                                                 f"direction. Move the target")
            return
        if n is None or n < 3:
            return
        norm = math.sqrt(_dot(f, f))
        basis = [[x / norm for x in f]]
        for name, h in [("up", up)] + [(f"extra[{k}]", e) for k, e in enumerate(extra)]:
            if h is None or len(basis) >= n - 1:
                continue
            v = list(h)
            for b in basis:
                d = _dot(v, b)
                v = [x - d * y for x, y in zip(v, b)]
            size = math.sqrt(_dot(v, v))
            if size <= TOL_PARALLEL * max(1.0, math.sqrt(_dot(h, h))):
                whose = ("up" if up_given else "up (inherited: the scene's, or axis 1)") if name == "up" else name
                self.add("camera_degenerate", f"{where}.{name}" if name != "up" or up_given else where,
                         f"{whose} {h} has no length or is parallel to the view direction target - eye = {f}"
                         + (" (or to a direction already fixed)" if basis[1:] else "")
                         + ": a camera looking straight along its up has no roll. Give the pose another "
                         + ("'up'" if name == "up" else repr(name)))
                continue
            basis.append([x / size for x in v])

    def view(self, i, v, nodes, cams, views):
        where = self._where.get(id(v), f"views[{i}]")
        sn = self.n
        t = v.get("type")
        if t not in VIEW_TYPES:
            m = _did_you_mean(t, VIEW_TYPES) if isinstance(t, str) else None
            self.add("view_type", f"{where}.type", f"unknown view type {_jtype(t)}"
                     + (f" (did you mean {m!r}?)" if m else "") + f"; the types are {', '.join(VIEW_TYPES)} "
                                                                  f"(a single camera is already a view)")
            return
        self.closed(v, VIEW_KEYS[t], where, f"a {t} view")

        def source(cid, w, what, chains=True):
            """A camera (or, if `chains`, a chain) id that looks at the scene itself."""
            if _in(cid, cams):
                d = camera_dim(self.sc, cams[cid])
                if sn is not None and _is_int(d) and d != sn:
                    self.add("chain_dim", w, f"{what} {cid!r} has dim {d}, but it looks at the scene, whose dim is {sn}; "
                                             f"use a camera of dim {sn}, or a chain that starts with one")
                return
            if chains and _in(cid, views) and views[cid].get("type") == "chain":
                return
            kinds = "a camera or chain id" if chains else "a camera id"
            ok = sorted(cams) + (sorted(k for k, x in views.items() if x.get("type") == "chain") if chains else [])
            extra = f" ({DIRECT!r} is allowed only as a group's camera)" if cid == DIRECT else ""
            self.add("view_camera", w, f"{what} must be {kinds} of this scene{extra}; got {_jtype(cid)}. "
                                       f"Known: {ok}")

        if t == "chain":
            cl = v.get("cameras")
            if not (isinstance(cl, list) and cl):
                self.add("view_camera", f"{where}.cameras", f"a chain needs cameras, a non-empty list of camera ids; "
                                                            f"got {_jtype(cl)}")
                return
            prev = None
            for k, cid in enumerate(cl):
                w = f"{where}.cameras[{k}]"
                if not _in(cid, cams):
                    extra = f" ({DIRECT!r} is allowed only as a group's camera)" if cid == DIRECT else ""
                    self.add("view_camera", w, f"{_jtype(cid)} is not a camera of this scene{extra}; a chain lists "
                                               f"camera ids: {sorted(cams)}")
                    prev = None
                    continue
                d = camera_dim(self.sc, cams[cid])
                if k == 0 and sn is not None and d != sn:
                    self.add("chain_dim", w, f"the first camera of a chain looks at the scene, so its dim must be the "
                                             f"scene's {sn}; {cid!r} has dim {d}")
                elif prev is not None:
                    pd = picture_dim(self.sc, cams[prev])
                    if pd is not None and d != pd:
                        self.add("chain_dim", w, f"{cid!r} looks at the picture of {prev!r}, which is {pd}D, but its dim "
                                                 f"is {d}; each camera's dim must be the previous one's picture dim")
                prev = cid
        elif t == "composite":
            source(v.get("master"), f"{where}.master", "master", chains=False)
            gs = v.get("groups")
            if not isinstance(gs, list):
                self.add("list", f"{where}.groups", f"groups must be a list of groups; got {_jtype(gs)}")
                gs = []
            owner = {}
            for k, g in enumerate(gs):
                gw = f"{where}.groups[{k}]"
                if not isinstance(g, dict):
                    self.add("list", gw, f"a group must be an object {{nodes, camera, anchor?, size?, at?}}; "
                                         f"got {_jtype(g)}")
                    continue
                self.closed(g, GROUP_KEYS, gw, "a group")
                gn = g.get("nodes")
                if not (isinstance(gn, list) and gn):
                    self.add("view_node", f"{gw}.nodes", f"a group needs nodes, a non-empty list of node ids; "
                                                         f"got {_jtype(gn)}")
                    gn = []
                for nid in gn:
                    if not _in(nid, nodes):
                        self.add("view_node", f"{gw}.nodes", f"{_jtype(nid)} is not a node of this scene; give a node id")
                        continue
                    for sub in self.below(nid, nodes):
                        if sub in owner and owner[sub][0] != k:
                            k0, via = owner[sub]
                            how = (f"node {sub!r} is already in groups[{k0}]" if sub == nid == via else
                                   f"node {sub!r} is in groups[{k0}] (through {via!r}) and in this group (through "
                                   f"{nid!r})")
                            self.add("view_node_twice", f"{gw}.nodes",
                                     f"{how}; a node is drawn through one camera, so it may be in one group only (a group "
                                     f"takes everything attached to its nodes)")
                            break
                        owner.setdefault(sub, (k, nid))
                if "camera" not in g:
                    self.add("view_camera", f"{gw}.camera", f"a group needs a camera: a camera or chain id, or {DIRECT!r}")
                elif g["camera"] != DIRECT:
                    source(g["camera"], f"{gw}.camera", "the group's camera")
                if "anchor" in g and g["anchor"] not in GROUP_ANCHORS:
                    self.add("group_option", f"{gw}.anchor", f"anchor must be one of {', '.join(GROUP_ANCHORS)}; "
                                                             f"got {_jtype(g['anchor'])}")
                if "size" in g and g["size"] not in GROUP_SIZES:
                    self.add("group_option", f"{gw}.size", f"size must be one of {', '.join(GROUP_SIZES)}; "
                                                           f"got {_jtype(g['size'])}")
                if "at" in g:
                    self.vec(g["at"], sn, f"{gw}.at", "at (the anchored point)")
            if "order" in v:
                o = v["order"]
                if isinstance(o, list):
                    for k, nid in enumerate(o):
                        if not _in(nid, nodes):
                            self.add("view_node", f"{where}.order[{k}]", f"{_jtype(nid)} is not a node of this scene; give a node id")
                        elif nid in o[:k]:
                            self.add("view_node", f"{where}.order[{k}]", f"node {nid!r} is listed twice in order")
                elif o != "master":
                    self.add("group_option", f"{where}.order", f"order must be \"master\" (the master camera's depth) or "
                                                               f"a list of node ids, back to front; got {_jtype(o)}")
        else:
            rs = v.get("regions")
            if not (isinstance(rs, list) and rs):
                self.add("list", f"{where}.regions", f"regions must be a non-empty list of {{camera, polygon}}; "
                                                     f"got {_jtype(rs)}")
                rs = []
            for k, r in enumerate(rs):
                rw = f"{where}.regions[{k}]"
                if not isinstance(r, dict):
                    self.add("list", rw, f"a region must be an object {{camera, polygon}}; got {_jtype(r)}")
                    continue
                self.closed(r, REGION_KEYS, rw, "a region")
                source(r.get("camera"), f"{rw}.camera", "the region's camera")
                self.polygon(r.get("polygon"), f"{rw}.polygon")

    def below(self, nid, nodes):
        """nid and every node attached below it (safe on a parent loop, which is reported elsewhere)."""
        out, todo = [], [nid]
        while todo:
            i = todo.pop(0)
            if i in out:
                continue
            out.append(i)
            todo.extend(k for k, nd in nodes.items() if nd.get("parent") == i)
        return out

    def polygon(self, poly, where):
        if not (isinstance(poly, list) and len(poly) >= 3
                and all(isinstance(p, list) and len(p) == 2 and all(_is_num(x) for x in p) for p in poly)):
            self.add("region_polygon", where, f"a polygon must be 3 or more [x, y] number pairs (page pixels); "
                                              f"got {_jtype(poly)}")
            return
        m = len(poly)
        area = sum(poly[k][0] * poly[(k + 1) % m][1] - poly[(k + 1) % m][0] * poly[k][1] for k in range(m)) / 2.0
        if abs(area) < 1e-9:
            self.add("region_polygon", where, "the polygon has zero area (its points are on one line); it covers "
                                              "nothing of the page")
            return
        signs, turn = set(), 0.0
        for k in range(m):
            a, b, c = poly[k], poly[(k + 1) % m], poly[(k + 2) % m]
            u, w = (b[0] - a[0], b[1] - a[1]), (c[0] - b[0], c[1] - b[1])
            cr = u[0] * w[1] - u[1] * w[0]
            if cr:
                signs.add(cr > 0)
            turn += math.atan2(cr, u[0] * w[0] + u[1] * w[1])
        if len(signs) > 1 or abs(abs(turn) - 2 * math.pi) > 1e-6:
            self.add("region_polygon", where, "the polygon is not convex (it turns both ways, or winds round more than "
                                              "once); a region must be a convex polygon. Split it into convex regions")


def problems(sc):
    """Every problem of a scene as (code, where, message); [] means valid."""
    return _Checker(sc).run()


def validate(sc):
    """Problems as strings "[code] where: message"; [] means valid. Every problem is listed, not only the first."""
    return [f"[{c}] {w}: {m}" for c, w, m in problems(sc)]


def check(sc):
    """The scene, or ValueError naming how many problems it has and the first 10."""
    probs = validate(sc)
    if probs:
        raise ValueError(f"{len(probs)} problem(s): " + "; ".join(probs[:10]))
    return sc


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        sys.exit("usage: scene_record.py SCENE.json   (prints validate() problems; exit 1 if any)")
    with open(sys.argv[1]) as fh:
        found = validate(json.load(fh))
    for p in found:
        print(p)
    sys.exit(1 if found else 0)
