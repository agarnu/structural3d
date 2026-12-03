"""scene_project: a crane-scene/1 record -> its picture, as an ordinary crane-element/1 record.

The bridge between the scene record (scene_record.py: what is where, stdlib only) and the geometry
kernel (scene_nd/: poses, cameras, lenses, composites, numpy). Usage:

    from structural3d import scene_record as sr, scene_project as sp
    record, info = sp.project(scene, "main")       # crane-element/1, px, y down; elements far to near
    print(sp.table(record))                        # one line per element: where it landed
    svg = sp.to_svg(scene, "main")                 # the same picture as a wireframe drawing (any SVG renderer draws it)

What comes back for each node that has a shape and can be seen:

    id, kind, bbox, polygon?, frame, content {}, order null, parent null, evidence {grade: derived}
        the usual crane-element/1 members. bbox is the footprint inside the picture. polygon is the
        outline of a solid shape, given only where it is exact: under a pinhole or a parallel camera,
        where a convex thing has a convex picture. Through a curved lens there is the bbox alone.
        Record order is paint order: farthest first.
    entity      the node's `entity` (default its id): the same thing in another picture of the scene
    pose        {"scene", "node", "view", "camera"}: where this footprint came from. With these four
                a consumer can ask the scene again: another camera, the surface map, the 3D point.
                `camera` is the camera that drew THIS thing: its group's own in a composite, the
                region's in a regions view (which also sets "region"), the chain's id under a chain.
    depth, z    depth: how far the thing's own centre is from the eye (the master's eye, in a
                composite). z: its paint rank, 0 = painted first. Things are painted in order of
                their FARTHEST point (depth_far), the painter's rule, so that a floor or a wall is
                painted before what stands on it or against it, although its centre may be nearer.
    shape       the node's shape type
    caption     the node's caption, untouched
    clipped     true when the picture's edge or the lens cut the footprint
    keypoints   for a `skeleton` whose joints are OpenPose BODY-18 names: {joint: [x, y]}, with kind
                "skeleton", `parts` carried from the node and `head_size` computed from the real head
                (a foreshortened figure's 2D nose-to-neck distance would give the wrong one). This is
                the element priv/doc-extraction/skeleton.py reads. Joints outside the picture are
                left out and listed in info["dropped_joints"]; an eye or an ear on the far side of
                the head is left out too, as a pose detector would leave it (figure.hidden names it).
    points      for `points` shapes and other skeletons: {name: [x, y]}
    figure      for a body-18 figure: {"facing": "toward the viewer" | "away from the viewer" |
                "side-on", "left_is": "picture left" | "picture right"}: which way it faces and on
                which side of the picture its OWN left is, computed, so that no caption has to guess.
                Also, where the camera has one line of sight (not a chain):
                "head_shows": "face" | "left profile" | "right profile" | "back" (a profile is named
                for the figure's OWN cheek that shows) with "head_turn_deg" (0 = the viewer straight
                in front of the face, positive = round toward the figure's own left);
                "hidden": the joints its own head or trunk covers (the eyes of a figure seen from
                behind, a hand behind its back); "foreshortened": the segments that point toward or
                away from the viewer (torso, l_/r_ upper_arm, forearm, thigh, shin), each drawn at
                less than three quarters of its length. left_is is left out for a figure seen
                from the side, where its shoulders are one behind the other.
    parts       a skeleton's `parts` as the node gave them, WITHOUT the parts this view cannot show
                (an eye on the far side of the head, a hand or foot behind the trunk): a picture of
                a body has no box for what the body hides. They are listed with the reason in
                info["hidden_parts"][id], never dropped silently.
    pose_text   false is set on a skeleton with a foreshortened segment, unless the node says
                otherwise: skeleton.py reads its pose sentence from the flat joints, and an arm held
                out toward the viewer reads there as "raised above the head" (measured).
                scene_layout.pose_words() gives the sentence the 3D figure really supports.
    surface     for a node with a `surface`: {"chart", "uv", "px", "J", "det", "sv", "camera",
                "visible": true} at the chart's centre: the 2 x 2 Jacobian d(px)/d(uv) a texture module
                starts from. {"chart", "visible": false} when that centre is not in the lens's view.
                The whole field is surface_map(scene, node, view). A regions view gives none: there
                each area has its own camera, so ask surface_map with that camera's id.

Nothing is dropped silently: info lists what was not drawn and why (unseen, outside), what was cut
(clipped), which edges the lens made too sharp to follow (capped), which body parts a figure's own
body hides (hidden_parts), and the paint order.
"""

import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    pass

from . import scene_record as sr      # noqa: E402
from . import scene_nd as nd          # noqa: E402
from .scene_nd import shapes as sh, transform as tf      # noqa: E402

ELEMENT_SCHEMA = "crane-element/1"
SOLID = ("box", "ellipsoid", "capsule", "plane")
#: registered as TR-SCENE-FOOTPRINT-MIN-01: a footprint thinner than this many pixels is widened to it,
#: so that a point or an edge-on plane still has a box (crane-element/1 boxes need an area)
MIN_BOX = 1.0


def _skeleton_module():
    """The page kit's skeleton module (part of this package)."""
    from . import skeleton
    return skeleton


# ---------- record -> matrices ----------

def rotation(spec, sc):
    """A record rotation (see scene_record) as an N x N matrix."""
    n = sc["dim"]
    if spec is None:
        return np.eye(n)
    if not isinstance(spec, dict) or len(spec) != 1:
        raise ValueError(f"a rotation is an object with one of {sr.ROTATIONS}, got {spec!r}")
    (kind, v), = spec.items()
    if kind == "planes":
        R = np.eye(n)
        for i, j, deg in v:
            a, b = sr.axis_index(sc, i), sr.axis_index(sc, j)
            if a is None or b is None:
                raise ValueError(f"rotation plane ({i!r}, {j!r}): not axes of this {n}-dimensional scene")
            R = tf.rot_plane(n, a, b, np.deg2rad(float(deg))) @ R
        return R
    if kind == "euler":
        if n != 3:
            raise ValueError("an euler rotation is 3D only; use planes in other dimensions")
        return tf.rot_euler(float(v.get("yaw", 0.0)), float(v.get("pitch", 0.0)), float(v.get("roll", 0.0)))
    if kind == "axis_angle":
        if n != 3:
            raise ValueError("an axis_angle rotation is 3D only; use planes in other dimensions")
        return tf.rot_axis_angle(v["axis"], np.deg2rad(float(v["deg"])))
    if kind == "from_to":
        return tf.rot_between(v["from"], v["to"])
    if kind == "matrix":
        R = np.asarray(v, dtype=float)
        if R.shape != (n, n) or not tf.is_rotation(R, tol=1e-6):
            raise ValueError(f"a rotation matrix must be {n} x {n}, orthonormal, det +1")
        return R
    raise ValueError(f"unknown rotation form {kind!r}; forms: {sr.ROTATIONS}")


def local_transform(node, sc):
    """The node's own transform (scale, then rotate, then translate) as an (N+1) x (N+1) matrix."""
    n = sc["dim"]
    t = node.get("transform") or {}
    return tf.similarity(rotate=rotation(t.get("rotate"), sc) if t.get("rotate") is not None else None,
                         translate=t.get("translate"), scale=t.get("scale"), n=n)


def _up_vector(sc):
    n = sc["dim"]
    up = sc.get("up")
    if isinstance(up, list) and len(up) == n:
        return np.asarray(up, dtype=float)
    e = np.zeros(n)
    e[1 if n >= 2 else 0] = 1.0
    return e


class Evaluated:
    """A scene with every pose worked out: T[id] is each node's world transform, geom[id] its
    structural geometry in world coordinates, anchor[id] the point its depth is measured at."""

    def __init__(self, sc):
        self.scene = sc
        self.n = sc["dim"]
        self.nodes = {nd_["id"]: nd_ for nd_ in sc["nodes"]}
        self.T, self.geom, self.anchor = {}, {}, {}
        for node in sc["nodes"]:
            self._world(node["id"], ())
        for node in sc["nodes"]:
            if node.get("shape"):
                g = _geometry(node, sc, self.T[node["id"]])
                self.geom[node["id"]] = g
                self.anchor[node["id"]] = g["anchor"]
            else:
                self.anchor[node["id"]] = self.T[node["id"]][:-1, -1].copy()

    def _world(self, nid, seen):
        if nid in self.T:
            return self.T[nid]
        if nid in seen:
            raise ValueError(f"node {nid!r} is its own ancestor (a parent loop): {' -> '.join(seen + (nid,))}")
        if nid not in self.nodes:
            raise ValueError(f"no node {nid!r} in the scene")
        node = self.nodes[nid]
        L = local_transform(node, self.scene)
        p = node.get("parent")
        self.T[nid] = L if p is None else self._world(p, seen + (nid,)) @ L
        return self.T[nid]


def evaluate(sc):
    """The scene with every node placed in WORLD coordinates. Returns an object with
        .geom[node_id]   {"type", "names": [point names] | None, "points": (k, N) world points,
                          "edges", "anchor", ...}: for a figure, names are the 18 body-18 joints and
                          points are where they are in the world (after the node's own transform,
                          pose, stature and proportions): `dict(zip(g["names"], g["points"]))` is
                          what scene_solid.figure_solids takes;
        .T[node_id]      the node's (N+1) x (N+1) world transform;  .anchor[node_id];  .nodes;  .scene."""
    return Evaluated(sc)


def _pose_arg(spec, sc):
    """A rig pose entry: a direction (3 numbers) stays a direction; a rotation record becomes a matrix."""
    if isinstance(spec, (list, tuple)):
        return np.asarray(spec, dtype=float)
    return rotation(spec, sc)


def _geometry(node, sc, T):
    """A node's shape in WORLD coordinates: {"type", "points", "edges", "loops", "names", "anchor", ...}."""
    n = sc["dim"]
    s = node["shape"]
    kind = s.get("type")
    A, t = T[:-1, :-1], T[:-1, -1]
    up_i, up_s = sr.up_axis(sc)
    to_world = lambda P: np.asarray(P, dtype=float) @ A.T + t          # noqa: E731
    g = {"type": kind, "points": np.zeros((0, n)), "edges": np.zeros((0, 2), dtype=int), "loops": [], "names": None}
    if kind == "points":
        g["points"] = to_world(s["points"])
        g["names"] = list(s["names"]) if s.get("names") else [str(i) for i in range(len(s["points"]))]
        g["anchor"] = g["points"].mean(axis=0)
    elif kind == "wire":
        g["points"] = to_world(s["points"])
        g["edges"] = np.asarray(s["edges"], dtype=int).reshape(-1, 2)
        g["anchor"] = g["points"].mean(axis=0)
    elif kind == "box":
        b = sh.box(s["size"], s.get("anchor", "centre"), up_i, up_s)
        g["points"], g["edges"] = to_world(b["points"]), b["edges"]
        g["anchor"] = to_world(b["centre"])
    elif kind == "plane":
        p = sh.plane(s["size"], [sr.axis_index(sc, a) for a in s.get("axes", (0, 1))], n)
        g["points"], g["edges"] = to_world(p["points"]), p["edges"]
        g["anchor"] = to_world(p["origin"])
    elif kind == "ellipsoid":
        radii = np.asarray(s["radii"], dtype=float)
        shift = sh._anchor_shift(radii, s.get("anchor", "centre"), up_i, up_s)
        g["loops"] = [to_world(L) for L in sh.ellipsoid_wire(radii, 48, s.get("anchor", "centre"), up_i, up_s)]
        g["balls"] = [(A @ np.diag(radii), to_world(shift))]
        g["anchor"] = to_world(shift)
    elif kind == "capsule":
        a, b, r = np.asarray(s["a"], dtype=float), np.asarray(s["b"], dtype=float), float(s["radius"])
        g["points"] = to_world(np.array([a, b]))
        g["edges"] = np.array([[0, 1]])
        g["balls"] = [(A * r, to_world(a)), (A * r, to_world(b))]
        g["loops"] = [to_world(L + c) for c in (a, b) for L in sh.ellipsoid_wire(np.full(n, r), 32)]
        g["anchor"] = to_world((a + b) / 2.0)
    elif kind == "skeleton":
        if "rig" in s:
            if n != 3:
                raise ValueError("the body18 rig is 3D only")
            pose = {k: _pose_arg(v, sc) for k, v in (s.get("pose") or {}).items()}
            fig = sh.body18(s.get("stature", sr.DEFAULT_STATURE), pose, s.get("root"), s.get("proportions"))
            names = list(fig["joints"])
            local = np.array([fig["joints"][k] for k in names])
            pelvis = fig["pelvis"]
            # the rig is built y-up; in a scene with another up it stands along that
            up = tf.unit(_up_vector(sc))
            if not np.allclose(up, [0.0, 1.0, 0.0]):
                Ru = tf.rot_between([0.0, 1.0, 0.0], up)
                local, pelvis = local @ Ru.T, Ru @ pelvis
            g["bones"] = list(fig["bones"])
            g["stature"] = float(s.get("stature", sr.DEFAULT_STATURE))
            g["head_scale"] = float((s.get("proportions") or {}).get("head", 1.0))
            g["anchor"] = to_world(pelvis)
        else:
            names = list(s["joints"])
            local = np.array([s["joints"][k] for k in names], dtype=float)
            g["bones"] = [tuple(b) for b in (s.get("bones") or [])]
            if not g["bones"] and all(k in sh.BODY18_JOINTS for k in names):
                g["bones"] = [b for b in sh.BODY18_BONES if b[0] in names and b[1] in names]
            g["anchor"] = to_world(local.mean(axis=0))
        g["points"], g["names"] = to_world(local), names
        idx = {k: i for i, k in enumerate(names)}
        g["edges"] = np.array([[idx[a], idx[b]] for a, b in g["bones"]], dtype=int).reshape(-1, 2)
    else:
        raise ValueError(f"node {node['id']!r}: unknown shape type {kind!r}; shapes: {sr.SHAPES}")
    return g


# ---------- record -> cameras and views ----------

def build_camera(cam, sc):
    """A record camera (a crane-scene/1 camera dict) as an nd.Camera: the object that projects
    (`cam.project(X)` -> pixels, y down), gives depths (`cam.depth(X)`) and lines of sight
    (`cam.unproject(q)`), and that scene_solid.pointmap and scene_mesh.bake take. `sc` is the scene
    the camera belongs to (only its "dim" is read: {"dim": 3} will do for a camera on its own)."""
    n = cam.get("dim", sc["dim"])
    pose = cam["pose"]
    lens = nd.make_lens(cam.get("lens", "gnomonic"))
    k = lens.dim_out(n)
    img = cam.get("image")
    size = (img["w"], img["h"]) if img and k == 2 else None
    kw = {"lens": lens, "size": size, "id": cam["id"]}
    if cam.get("fov") is not None:
        kw["fov"] = cam["fov"]
    elif cam.get("f") is not None:
        kw["f"] = cam["f"]
    if cam.get("center") is not None:
        kw["center"] = cam["center"]
    if "matrix" in pose:
        return nd.Camera(R=np.asarray(pose["matrix"], dtype=float), c=np.asarray(pose["eye"], dtype=float), **kw)
    up = pose.get("up")
    if up is None and n == sc["dim"]:
        up = _up_vector(sc)
    return nd.Camera.look_at(pose["eye"], pose["target"], up=up, extra=pose.get("extra"), **kw)


class View:
    """A view of a scene, ready to project: `kind` is camera | chain | composite | regions, `obj`
    the kernel object, `group_of` (composite) maps a node id to its group's name."""

    def __init__(self, id, kind, obj, group_of=None, order=None, cameras=None):
        self.id, self.kind, self.obj = id, kind, obj
        self.group_of = group_of or {}
        self.order = order
        self.cameras = cameras or {}


def build_view(sc, view_id, ev=None):
    ev = ev or evaluate(sc)
    cams = {c["id"]: c for c in sc.get("cameras", [])}
    views = {v["id"]: v for v in sc.get("views", [])}
    built = {}

    def cam_like(cid):
        if cid in built:
            return built[cid]
        if cid in cams:
            built[cid] = build_camera(cams[cid], sc)
        elif cid in views and views[cid]["type"] == "chain":
            built[cid] = nd.Chain([cam_like(c) for c in views[cid]["cameras"]], id=cid)
        else:
            raise KeyError(f"no camera or chain {cid!r} in the scene; cameras: {sorted(cams)}, "
                           f"chains: {sorted(k for k, v in views.items() if v['type'] == 'chain')}")
        return built[cid]

    if view_id in cams:
        return View(view_id, "camera", cam_like(view_id), cameras=built)
    if view_id not in views:
        raise KeyError(f"no view {view_id!r} in the scene; views: {sorted(cams) + sorted(views)}")
    v = views[view_id]
    if v["type"] == "chain":
        return View(view_id, "chain", cam_like(view_id), cameras=built)
    if v["type"] == "regions":
        obj = nd.Regions([(cam_like(r["camera"]), r["polygon"]) for r in v["regions"]], id=view_id)
        return View(view_id, "regions", obj, cameras=built)
    if v["type"] == "composite":
        master = cam_like(v["master"])
        comp = nd.Composite(master, id=view_id)
        group_of, explicit = {}, {}
        for k, g in enumerate(v.get("groups", [])):
            name = f"g{k}"
            first = g["nodes"][0]
            at = np.asarray(g["at"], dtype=float) if g.get("at") is not None else ev.anchor[first]
            cam = g.get("camera")
            comp.add(name, camera="direct" if cam == "direct" else (None if cam is None else cam_like(cam)),
                     at=at, anchor=g.get("anchor", "master"), size=g.get("size", "own"))
            for nid in g["nodes"]:
                explicit[nid] = name
        # a group holds each of its nodes with everything attached below it: a node belongs to the
        # group of the NEAREST node at or above it that a group names
        parent = {n["id"]: n.get("parent") for n in sc["nodes"]}
        for n in sc["nodes"]:
            cur, hops = n["id"], 0
            while cur is not None and cur not in explicit and hops <= len(parent):
                cur, hops = parent.get(cur), hops + 1
            if cur in explicit:
                group_of[n["id"]] = explicit[cur]
        order = v.get("order", "master")
        return View(view_id, "composite", comp, group_of=group_of, order=None if order == "master" else list(order),
                    cameras=built)
    raise ValueError(f"view {view_id!r}: unknown type {v['type']!r}")


# ---------- projecting one node ----------

def _path_pieces(view_fn, P, jump):
    """A dense path of world points (already fine enough to draw) as picture pieces: cut where the
    lens cannot show a point and where consecutive pictures jump by more than `jump`."""
    v = view_fn(np.asarray(P, dtype=float))
    px, ok = v["px"], v["valid"]
    pieces, cur = [], []
    for i in range(len(px)):
        if not ok[i]:
            if len(cur) > 1:
                pieces.append(np.array(cur))
            cur = []
            continue
        if cur and np.linalg.norm(px[i] - cur[-1]) > jump:
            if len(cur) > 1:
                pieces.append(np.array(cur))
            cur = []
        cur.append(px[i])
    if len(cur) > 1:
        pieces.append(np.array(cur))
    return pieces


def _node_drawing(g, view_fn, poly_fn, eye, direction, size, tol):
    """What a node's geometry looks like through one camera: strokes (lists of (m, 2) arrays), the
    picture of its named points, and whether the lens cut anything."""
    W, H = size
    jump = 0.5 * max(W, H)
    strokes, capped, cut = [], False, False
    pts_px, pts_ok = np.zeros((0, 2)), np.zeros(0, dtype=bool)
    if len(g["points"]):
        v = view_fn(g["points"])
        pts_px, pts_ok = v["px"], v["valid"]
        cut = cut or not bool(np.all(pts_ok))
    if len(g["edges"]):
        pieces, info = poly_fn(g["points"][g["edges"][:, 0]], g["points"][g["edges"][:, 1]], tol)
        for seg in pieces:
            strokes.extend(seg)
        capped = bool(info["capped"])
    outline = []
    for A, t in g.get("balls", []):
        O = None
        if A.shape == (3, 3) and (eye is not None or direction is not None):
            O = sh.ellipsoid_outline(A, t, eye=eye, direction=None if eye is not None else direction)
        if O is not None:
            closed = np.vstack([O, O[:1]])
            ps = _path_pieces(view_fn, closed, jump)
            outline.extend(ps)
            cut = cut or sum(len(p) for p in ps) < len(closed)
    for L in g["loops"]:
        ps = _path_pieces(view_fn, L, jump)
        strokes.extend(ps)
        cut = cut or sum(len(p) for p in ps) < len(L)
    return {"strokes": strokes, "outline": outline, "points": pts_px, "points_ok": pts_ok, "capped": capped, "cut": cut}


def _footprint(drawing, shape_type, size):
    """(bbox, polygon | None, state): the node's box inside the picture. state: "visible", "outside"
    (it projects, but not into the picture) or "unseen" (the lens shows none of it)."""
    W, H = size
    chunks = [p for p in drawing["strokes"] + drawing["outline"] if len(p)]
    if len(drawing["points"]):
        ok = drawing["points_ok"]
        if ok.any():
            chunks.append(drawing["points"][ok])
    if not chunks:
        return None, None, "unseen"
    P = np.vstack(chunks)
    P = P[np.all(np.isfinite(P), axis=1)]
    if not len(P):
        return None, None, "unseen"
    hull = sh.hull2d(P)
    if len(hull) >= 3 and sh.polygon_area(hull) > 0:
        clip = sh.clip_convex_to_rect(hull, 0.0, 0.0, W, H)
        if len(clip) < 3 or sh.polygon_area(clip) <= 0:
            return None, None, "outside"
        clip = np.round(clip, 3)
        x0, y0, x1, y1 = clip[:, 0].min(), clip[:, 1].min(), clip[:, 0].max(), clip[:, 1].max()
        poly = clip.tolist() if shape_type in SOLID else None
    else:                                           # a point, or everything on one line
        inside = P[(P[:, 0] >= 0) & (P[:, 0] <= W) & (P[:, 1] >= 0) & (P[:, 1] <= H)]
        if not len(inside):
            return None, None, "outside"
        x0, y0, x1, y1 = inside[:, 0].min(), inside[:, 1].min(), inside[:, 0].max(), inside[:, 1].max()
        poly = None
    # a box needs an area: widen a degenerate footprint to MIN_BOX, kept inside the picture
    if x1 - x0 < MIN_BOX:
        c = min(max((x0 + x1) / 2.0, MIN_BOX / 2.0), float(W) - MIN_BOX / 2.0)     # at an edge, slid inside whole
        x0, x1 = c - MIN_BOX / 2.0, c + MIN_BOX / 2.0
        poly = None
    if y1 - y0 < MIN_BOX:
        c = min(max((y0 + y1) / 2.0, MIN_BOX / 2.0), float(H) - MIN_BOX / 2.0)
        y0, y1 = c - MIN_BOX / 2.0, c + MIN_BOX / 2.0
        poly = None
    bbox = [round(float(x0), 3), round(float(y0), 3), round(float(x1), 3), round(float(y1), 3)]
    return bbox, poly, "visible"


#: a skeleton part and the joint whose being hidden hides it
PART_JOINT = {"l_eye": "l_eye", "r_eye": "r_eye", "l_hand": "l_wrist", "r_hand": "r_wrist",
              "l_foot": "l_ankle", "r_foot": "r_ankle"}
#: the figure's segments, by the name a reader would use, as (joint, joint)
SEGMENTS = {"torso": ("neck", "hips"), "l_upper_arm": ("l_shoulder", "l_elbow"), "l_forearm": ("l_elbow", "l_wrist"),
            "r_upper_arm": ("r_shoulder", "r_elbow"), "r_forearm": ("r_elbow", "r_wrist"),
            "l_thigh": ("l_hip", "l_knee"), "l_shin": ("l_knee", "l_ankle"),
            "r_thigh": ("r_hip", "r_knee"), "r_shin": ("r_knee", "r_ankle")}
#: a segment drawn at less than this share of its true length points toward or away from the viewer
#: (within about 49 degrees of the line of sight). 0.5 at first; raised after an arm pointing
#: at the viewer seen 35 degrees from the side is drawn at 0.57 of its length, and the flat pose
#: sentence still called it "stretched out to the side".
FORESHORTENED = 0.75
#: left_is is told while the shoulders are drawn at least this share of their real distance apart
#: across the picture (they are 0.25 apart about 15 degrees from a pure side view)
SIDE_TOLD = 0.25


def _joint_table(g):
    J = {k: g["points"][i] for i, k in enumerate(g["names"])}
    hips = [J[k] for k in ("l_hip", "r_hip") if k in J]
    if hips:
        J["hips"] = np.mean(hips, axis=0)
    return J


def _figure_view(g, eye, px_by_name, direction=None, mag_fn=None, project_fn=None):
    """{"facing", "left_is", "head_shows", "head_turn_deg", "hidden", "foreshortened"} for a body-18
    figure, from its 3D joints and where they landed. `eye` (a central camera) or `direction` (a
    parallel one) is the line of sight; without either only left_is is known."""
    joints = _joint_table(g)
    out = {}
    three_d = g["points"].shape[1] == 3
    f = sh.figure_facing(joints) if three_d else None
    to_eye = None
    if eye is not None:
        to_eye = tf.unit(np.asarray(eye, dtype=float) - g["anchor"])
    elif direction is not None:
        to_eye = -tf.unit(np.asarray(direction, dtype=float))
    if f is not None and to_eye is not None:
        c = float(f @ to_eye)
        out["facing"] = "toward the viewer" if c > 0.5 else ("away from the viewer" if c < -0.5 else "side-on")
    if "l_shoulder" in px_by_name and "r_shoulder" in px_by_name:
        dx = px_by_name["l_shoulder"][0] - px_by_name["r_shoulder"][0]
        # a figure seen from the side has no left side of the picture: its shoulders are one behind
        # the other, and which lands a pixel further right is noise. left_is is given only while the
        # shoulders are drawn at least SIDE_TOLD of their real distance apart across the picture.
        told = abs(dx) > 1e-6
        if told and mag_fn is not None and "l_shoulder" in joints and "r_shoulder" in joints:
            mag = mag_fn((joints["l_shoulder"] + joints["r_shoulder"]) / 2.0)
            true = float(np.linalg.norm(joints["l_shoulder"] - joints["r_shoulder"]))
            told = (not mag) or abs(dx) >= SIDE_TOLD * true * mag
        if told:
            out["left_is"] = "picture right" if dx > 0 else "picture left"
    if three_d and to_eye is not None:
        vis = sh.figure_visibility(joints, eye=eye, direction=None if eye is not None else direction)
        if vis is not None:
            if vis["head_shows"] is not None:
                out["head_shows"], out["head_turn_deg"] = vis["head_shows"], vis["head_turn_deg"]
            if vis["hidden"]:
                out["hidden"] = list(vis["hidden"])
                out["_why"] = dict(vis["why"])
    if mag_fn is not None and project_fn is not None:
        short = []
        for name, (a, b) in SEGMENTS.items():
            if a in joints and b in joints:
                true = float(np.linalg.norm(joints[a] - joints[b]))
                mag = mag_fn((joints[a] + joints[b]) / 2.0)
                if true > 0 and mag:
                    q = project_fn(np.array([joints[a], joints[b]]))
                    if np.all(np.isfinite(q)) and float(np.linalg.norm(q[0] - q[1])) < FORESHORTENED * true * mag:
                        short.append(name)
        if short:
            out["foreshortened"] = short
    return out


def _keeps_lines_straight(cam_like):
    """True for the cameras under which a convex thing has a convex picture: a pinhole, a parallel
    view, and chains of them. Only there is the convex hull of a solid's picture its true outline;
    through a curved lens a box near the rim is a banana, and its hull would cover what it does not."""
    if isinstance(cam_like, nd.Chain):
        return all(_keeps_lines_straight(c) for c in cam_like.cameras)
    return isinstance(cam_like, nd.Camera) and isinstance(cam_like.lens, (nd.lens.Gnomonic, nd.lens.Parallel))


def _single_eye(cam_like):
    """(eye, direction) of a single Camera, for round shapes' outlines and a figure's facing; (None,
    None) for a chain, which has no one line of sight in the scene's own space."""
    if isinstance(cam_like, nd.Camera):
        if cam_like.central:
            return cam_like.c, None
        if cam_like.dim_out == cam_like.dim - 1 and cam_like.lens.shear is None:
            return None, cam_like.forward
    return None, None


def _frame(sc, view_id, view, image, size):
    cam = view.obj if view.kind != "regions" else view.obj.parts[0][0]
    if view.kind == "composite":
        cam = view.obj.master
    if cam.dim != sc["dim"]:
        raise ValueError(f"view {view_id!r} looks at {cam.dim}-space, and the scene has {sc['dim']} dimensions: it is a "
                         f"camera for the inside of a chain. Project the chain that uses it.")
    if cam.dim_out != 2:
        raise ValueError(f"view {view_id!r} ends in a {cam.dim_out}-dimensional picture; crane-element/1 is a 2D "
                         f"record. Chain it through another camera, or use nd directly.")
    sz = size or (view.obj.size if view.kind != "composite" else view.obj.master.size)
    if sz is None:
        raise ValueError(f"view {view_id!r} has no picture size: give the camera an image {{w, h}}, or pass size=(w, h)")
    name = image
    if name is None:
        for c in sc.get("cameras", []):
            if c["id"] == getattr(cam, "id", None) and isinstance(c.get("image"), dict) and c["image"].get("name"):
                name = c["image"]["name"]
    if name is None:
        name = f"scene:{sc.get('id') or 'scene'}:{view_id}"
    W, H = float(sz[0]), float(sz[1])
    return {"image": name, "w": int(W) if W.is_integer() else W, "h": int(H) if H.is_integer() else H, "space": "px"}, (W, H)


def _surface_summary(sc, ev, node, view, group):
    try:
        sm = surface_map(sc, node["id"], view.id, ev=ev, view=view, at="centre")
    except (ValueError, KeyError):
        return None
    if not bool(sm["valid"]):
        return {"chart": sm["chart"], "visible": False}
    r = lambda a: np.round(np.asarray(a, dtype=float), 6).tolist()      # noqa: E731
    return {"chart": sm["chart"], "uv": r(sm["uv"]), "px": r(sm["px"]), "J": r(sm["J"]), "det": round(float(sm["det"]), 6),
            "sv": r(sm["sv"]), "camera": sm["camera"], "visible": True}


def project(sc, view_id, image=None, size=None, tol=0.25, check=True):
    """(record, info): the scene's picture through one of its views, as a crane-element/1 record.

    image  the frame's image name (default: the camera's image.name, else "scene:<id>:<view>")
    size   (w, h) when the view's camera has no image of its own
    tol    how closely, in pixels, a curved edge is followed
    check  validate the scene first (scene_record.check); pass False for a scene already checked

    info: {"view", "kind", "frame", "order": ids far to near, "unseen": nodes the lens shows nothing
    of, "outside": nodes that project but miss the picture, "clipped", "capped", "dropped_joints",
    "hidden_parts": {id: {part: why}} (a figure's parts its own body covers in this view),
    "cameras": {id: description}, "groups" (composite), "warnings"}."""
    if check:
        sr.check(sc)
    ev = evaluate(sc)
    view = build_view(sc, view_id, ev)
    frame, sz = _frame(sc, view_id, view, image, size)
    scene_id = sc.get("id")
    sk = _skeleton_module()
    info = {"view": view_id, "kind": view.kind, "frame": dict(frame), "order": [], "unseen": [], "outside": [],
            "clipped": [], "capped": [], "dropped_joints": {}, "hidden_parts": {}, "warnings": [],
            "cameras": {k: c.describe() for k, c in view.cameras.items()}}
    if view.kind == "composite":
        info["groups"] = view.obj.describe()["groups"]
    made = []                                       # (depth, tie, element)
    passes = [(None, None)] if view.kind != "regions" else [(k, cam) for k, (cam, _) in enumerate(view.obj.parts)]
    for tie, node in enumerate(sc["nodes"]):
        if not node.get("shape"):
            continue
        nid = node["id"]
        g = ev.geom[nid]
        seen_any = False
        states = []
        for region, rcam in passes:
            if view.kind == "composite":
                grp = view.group_of.get(nid)
                view_fn = lambda X, _g=grp: view.obj.view(X, _g)                                  # noqa: E731
                poly_fn = lambda A, B, t_, _g=grp: view.obj.polylines(A, B, group=_g, tol=t_)     # noqa: E731
                local = view.obj.camera_of(grp)
                depth_fn = view.obj.master.depth
                depth = float(view.obj.depth(g["anchor"], grp))
                cam_id = view.obj.label(grp)
            elif view.kind == "regions":
                grp = None
                poly = view.obj.parts[region][1]
                def view_fn(X, _c=rcam, _p=poly):
                    v = _c.view(X)
                    return dict(v, valid=v["valid"] & nd.in_convex(_p, v["px"]))
                poly_fn = lambda A, B, t_, _k=region: view.obj.polylines(_k, A, B, tol=t_)        # noqa: E731
                local, depth, cam_id, depth_fn = rcam, float(rcam.depth(g["anchor"])), rcam.id, rcam.depth
            else:
                grp = None
                view_fn = view.obj.view
                poly_fn = lambda A, B, t_: view.obj.polylines(A, B, tol=t_)                       # noqa: E731
                local, depth, cam_id = view.obj, float(view.obj.depth(g["anchor"])), getattr(view.obj, "id", view_id)
                depth_fn = view.obj.depth
            eye, direction = _single_eye(local)
            d = _node_drawing(g, view_fn, poly_fn, eye, direction, sz, tol)
            bbox, poly, state = _footprint(d, g["type"], sz)
            states.append(state)
            far = _far_depth(g, depth_fn, depth)
            if state != "visible":
                continue
            seen_any = True
            eid = nid if region is None else f"{nid}@{cam_id}"
            el = {"id": eid, "kind": node.get("kind") or "object", "bbox": bbox, "frame": dict(frame), "content": {},
                  "order": None, "parent": None,
                  "evidence": {"grade": "derived", "source": f"scene_project {sr.SCHEMA} view {view_id}"},
                  "entity": node.get("entity") or nid,
                  "pose": {"scene": scene_id, "node": nid, "view": view_id, "camera": cam_id},
                  "depth": round(depth, 6), "depth_far": round(far, 6), "shape": g["type"]}
            if region is not None:
                el["pose"]["region"] = region
            if poly is not None and _keeps_lines_straight(local):
                el["polygon"] = poly
            if isinstance(node.get("caption"), str):
                el["caption"] = node["caption"]
            W, H = sz
            inside_frame = lambda q: bool(0 <= q[0] <= W and 0 <= q[1] <= H)       # noqa: E731
            clipped = d["cut"]
            if g["names"] is not None:
                named = {k: d["points"][i] for i, k in enumerate(g["names"]) if d["points_ok"][i]}
                kept = {k: [round(float(q[0]), 3), round(float(q[1]), 3)] for k, q in named.items() if inside_frame(q)}
                dropped = [k for k in g["names"] if k not in kept]
                if dropped:
                    info["dropped_joints"][eid] = dropped
                    clipped = True
                if g["type"] == "skeleton" and all(k in sh.BODY18_JOINTS for k in g["names"]):
                    if "nose" in kept and "neck" in kept:
                        el["kind"] = node.get("kind") or "skeleton"
                        el["keypoints"] = kept
                        if isinstance(node.get("parts"), dict):
                            el["parts"] = dict(node["parts"])
                        if "stature" in g:
                            # the real head, at the picture scale where the head is: crown to chin is
                            # 0.13 of the stature. The 2D kit's own estimate (1.4 x nose-to-neck)
                            # shrinks with foreshortening; this one does not.
                            i_nose = g["names"].index("nose")
                            mag = _magnification(view, grp, region, g["points"][i_nose])
                            if mag is not None:
                                el["head_size"] = round(0.13 * g["stature"] * g.get("head_scale", 1.0) * mag, 3)
                        if sk is not None:
                            try:
                                el["bbox"] = sk.figure_box(el)
                            except Exception:        # noqa: BLE001: keep the joint hull's box
                                pass
                    else:
                        el["kind"] = node.get("kind") or "character"
                        el["points"] = kept
                        info["warnings"].append(f"figure {eid!r}: its nose or neck is not in the picture, so it is "
                                                f"emitted as a plain {el['kind']} box with `points`, not as a skeleton")
                    fv = _figure_view(g, eye, named, direction=direction,
                                      mag_fn=lambda X, _g=grp, _r=region: _magnification(view, _g, _r, X),
                                      project_fn=lambda X: view_fn(X)["px"])
                    why = fv.pop("_why", {})
                    if fv:
                        el["figure"] = fv
                    if el.get("kind") == "skeleton":
                        # an eye or an ear on the far side of the head is not in the picture: as in
                        # an OpenPose reading it is left out of the keypoints (it stays in
                        # figure.hidden). The nose stays even from behind: the head's box is cut
                        # from nose and neck. Limb joints behind the trunk stay: the pose needs them.
                        for j_ in ("l_eye", "r_eye", "l_ear", "r_ear"):
                            if why.get(j_) and j_ in el["keypoints"]:
                                del el["keypoints"][j_]
                        if sk is not None:
                            try:
                                el["bbox"] = sk.figure_box(el)
                            except Exception:        # noqa: BLE001: keep the box already set
                                pass
                    if el.get("kind") == "skeleton" and isinstance(el.get("parts"), dict) and why:
                        gone = {p_: why[PART_JOINT[p_]] for p_ in el["parts"] if PART_JOINT.get(p_) in why}
                        if gone:
                            el["parts"] = {p_: c_ for p_, c_ in el["parts"].items() if p_ not in gone}
                            if not el["parts"]:
                                del el["parts"]
                            info["hidden_parts"][eid] = gone
                    if el.get("kind") == "skeleton" and fv.get("foreshortened"):
                        if "pose_text" in node:
                            el["pose_text"] = node["pose_text"]
                        else:
                            el["pose_text"] = False
                            info["warnings"].append(
                                f"figure {eid!r}: {', '.join(fv['foreshortened'])} point(s) toward or away from the viewer, "
                                f"so pose_text is false: a pose sentence read from the flat joints would misdescribe it "
                                f"(scene_layout.pose_words gives the 3D one)")
                    elif el.get("kind") == "skeleton" and "pose_text" in node:
                        el["pose_text"] = node["pose_text"]
                else:
                    el["points"] = kept
                    # a `pointer` node (points named pivot/tip) keeps its end
                    # captions; the compiler (pointer.py) turns the two points into its end boxes
                    if el["kind"] == "pointer" and isinstance(node.get("parts"), dict):
                        el["parts"] = dict(node["parts"])
            bb = el["bbox"]
            if bb[0] <= 0 or bb[1] <= 0 or bb[2] >= W or bb[3] >= H:
                clipped = clipped or _exceeds(d, sz)
                if not clipped and el.get("kind") == "skeleton" and sk is not None:
                    # every joint is inside, but the figure's box (its head, hand and foot boxes and
                    # their padding) is cut by the picture's edge: figure_box() clamped it
                    try:
                        free = sk.figure_box({k_: v_ for k_, v_ in el.items() if k_ != "frame"})
                        clipped = free[0] < 0 or free[1] < 0 or free[2] > W or free[3] > H
                    except Exception:        # noqa: BLE001: the box already set stands
                        pass
            if clipped:
                el["clipped"] = True
                info["clipped"].append(eid)
            if d["capped"]:
                info["capped"].append(eid)
            if isinstance(node.get("surface"), dict) and region is None:
                s = _surface_summary(sc, ev, node, view, grp)
                if s is not None:
                    el["surface"] = s
            made.append((far, tie, el))
        if not seen_any:
            (info["unseen"] if all(s == "unseen" for s in states) else info["outside"]).append(nid)
    # paint order: farthest first
    made.sort(key=lambda m: (-m[0], m[1]))
    if view.kind == "composite" and view.order:
        rank = {nid: i for i, nid in enumerate(view.order)}
        named = sorted((m for m in made if m[2]["pose"]["node"] in rank), key=lambda m: rank[m[2]["pose"]["node"]])
        made = [m for m in made if m[2]["pose"]["node"] not in rank] + named
    elements = []
    for z, (_, _, el) in enumerate(made):
        el["z"] = z
        elements.append(el)
    info["order"] = [e["id"] for e in elements]
    info["count"] = len(elements)
    return {"schema": ELEMENT_SCHEMA, "elements": elements}, info


def _far_depth(g, depth_fn, fallback):
    """The depth of the farthest point of a node's geometry: what the painter's rule sorts by."""
    P = [g["points"]] if len(g["points"]) else []
    P += [L for L in g["loops"]]
    if not P:
        return fallback
    with np.errstate(invalid="ignore"):
        d = np.asarray(depth_fn(np.vstack(P)), dtype=float)
    d = d[np.isfinite(d)]
    return float(d.max()) if len(d) else fallback


def _exceeds(d, size):
    W, H = size
    for p in d["strokes"] + d["outline"]:
        if len(p) and (p[:, 0].min() < 0 or p[:, 1].min() < 0 or p[:, 0].max() > W or p[:, 1].max() > H):
            return True
    if len(d["points"]) and d["points_ok"].any():
        q = d["points"][d["points_ok"]]
        return bool(q[:, 0].min() < 0 or q[:, 1].min() < 0 or q[:, 0].max() > W or q[:, 1].max() > H)
    return False


def _magnification(view, grp, region, X):
    try:
        if view.kind == "composite":
            g = view.obj.group(grp)
            return g["scale"] * nd.magnification(g["camera"], X)
        if view.kind == "regions":
            return nd.magnification(view.obj.parts[region][0], X)
        return nd.magnification(view.obj, X)
    except Exception:        # noqa: BLE001: a point the camera cannot differentiate at
        return None


# ---------- reading a picture ----------

def table(record):
    """The record as text, one line per element in paint order: id, kind, box, depth and what it is."""
    lines = []
    for e in record["elements"]:
        b = e["bbox"]
        bits = [f"{e['id']:<18s}", f"{e['kind']:<10s}",
                f"x {b[0]:7.1f}-{b[2]:7.1f}  y {b[1]:7.1f}-{b[3]:7.1f}", f"depth {e.get('depth', float('nan')):8.3f}"]
        if e.get("clipped"):
            bits.append("clipped")
        fig = e.get("figure") or {}
        if fig:
            bits.append("; ".join(f"{k}: {', '.join(v) if isinstance(v, list) else v}" for k, v in fig.items()
                                  if k != "head_turn_deg"))
        lines.append("  ".join(bits))
    return "\n".join(lines)


def vanishing_points(sc, view_id, directions=None):
    """Where the scene's axis directions converge in a view's picture: {"+x": [x, y] | None, "-x": ...}
    (None: that end is not in this lens's view, or the camera is parallel). `directions` adds
    {name: vector}. In a composite the master's are given, and each group's under "groups"."""
    view = build_view(sc, view_id)
    names = sr.axis_names(sc)
    dirs = {}
    for i, a in enumerate(names):
        e = np.zeros(sc["dim"])
        e[i] = 1.0
        dirs["+" + a], dirs["-" + a] = e, -e
    for k, v in (directions or {}).items():
        dirs[k] = np.asarray(v, dtype=float)

    def of(fn):
        out = {}
        for k, d in dirs.items():
            q = np.asarray(fn(d), dtype=float)
            out[k] = np.round(q, 3).tolist() if np.all(np.isfinite(q)) else None
        return out

    if view.kind == "regions":
        return {c.id: of(c.vanishing) for c, _ in view.obj.parts}
    if view.kind == "composite":
        out = of(view.obj.master.vanishing)
        out["groups"] = {g: of(lambda d, _g=g: view.obj.vanishing(d, _g)) for g in view.obj.groups}
        return out
    return of(view.obj.vanishing)


def perspective_kind(sc, view_id):
    """scene_nd.perspective_kind() for one of a scene's cameras: "one-point" | "two-point" |
    "three-point" | "parallel": how many of the scene's three axes converge in its picture. For a
    pinhole or a parallel 3D camera only (a curved lens bends every line: ValueError). A compound
    view has no single kind: ask for one of its cameras."""
    view = build_view(sc, view_id)
    if view.kind != "camera":
        raise ValueError(f"view {view_id!r} is a {view.kind} view: ask for one of its cameras")
    return nd.perspective_kind(view.obj)


def chart_of(sc, node, ev=None, chart=None):
    """(chart, name): the (u, v) chart of a node's surface in the node's own frame."""
    s = node.get("shape") or {}
    kind = s.get("type")
    want = chart if chart is not None else (node.get("surface") or {}).get("chart")
    up_i, up_s = sr.up_axis(sc)
    if kind == "plane":
        p = sh.plane(s["size"], [sr.axis_index(sc, a) for a in s.get("axes", (0, 1))], sc["dim"])
        return nd.plane_chart(p["origin"], p["eu"], p["ev"], id="plane"), "plane"
    if kind == "box" and sc["dim"] == 3:
        names = sr.axis_names(sc)
        if want is None:
            raise ValueError(f"node {node['id']!r}: a box has six faces; name one, e.g. chart='face:+{names[2]}'")
        if not (isinstance(want, str) and want.startswith("face:") and len(want) > 6 and want[5] in "+-"
                and want[6:] in names):
            raise ValueError(f"node {node['id']!r}: unknown chart {want!r}; a box's charts are "
                             + ", ".join(f"face:{sg}{a}" for a in names for sg in "+-"))
        origin, eu, ev_ = sh.box_face(s["size"], names.index(want[6:]), 1 if want[5] == "+" else -1,
                                      s.get("anchor", "centre"), up_i, up_s)
        return nd.plane_chart(origin, eu, ev_, id=want), want
    if kind == "ellipsoid" and sc["dim"] == 3:
        radii = np.asarray(s["radii"], dtype=float)
        shift = sh._anchor_shift(radii, s.get("anchor", "centre"), up_i, up_s)
        return nd.ellipsoid_chart(radii, shift, id="lonlat"), "lonlat"
    raise ValueError(f"node {node['id']!r}: a {kind!r} shape in {sc['dim']}D has no (u, v) chart "
                     f"(charts: plane; a 3D box's faces; a 3D ellipsoid's lonlat)")


def surface_map(sc, node_id, view_id, uv=None, chart=None, grid=9, at=None, tol=0.5, ev=None, view=None):
    """The texture seam for one node through one view: scene_nd.surface.surface_map() with the node's
    chart and pose filled in, plus "chart", "node" and "view". uv: (..., 2) points in the chart's
    own units; default a grid x grid lattice over the surface (at="centre": its middle point only).
    In a composite the node's own group's camera is used; a regions view has no single map (ask
    each of its cameras)."""
    ev = ev or evaluate(sc)
    view = view or build_view(sc, view_id, ev)
    if node_id not in ev.nodes:
        raise KeyError(f"no node {node_id!r} in the scene")
    node = ev.nodes[node_id]
    ch, name = chart_of(sc, node, ev, chart)
    if view.kind == "regions":
        raise ValueError("a regions view has one camera per area: call surface_map() with each camera's id")
    if uv is None:
        s = node["shape"]
        if name == "lonlat":
            lo, hi = np.array([-np.pi, -np.pi / 2]) * 0.98, np.array([np.pi, np.pi / 2]) * 0.98
        elif name == "plane":
            hi = np.asarray(s["size"], dtype=float) / 2.0
            lo = -hi
        else:
            a = sr.axis_names(sc).index(name[6:])
            size = np.asarray(s["size"], dtype=float)
            b, c = (a + 1) % 3, (a + 2) % 3
            ext = np.array([size[b], size[c]]) if name[5] == "+" else np.array([size[c], size[b]])
            hi = ext / 2.0
            lo = -hi
        if at == "centre":
            uv = (lo + hi) / 2.0
        else:
            us, vs = np.meshgrid(np.linspace(lo[0], hi[0], grid), np.linspace(lo[1], hi[1], grid), indexing="xy")
            uv = np.stack([us, vs], axis=-1)
    grp = view.group_of.get(node_id) if view.kind == "composite" else None
    sm = nd.surface_map(view.obj, ch, uv, T=ev.T[node_id], group=grp, tol=tol)
    sm.update(chart=name, node=node_id, view=view_id)
    return sm


def diagnose(sc, min_px=8.0):
    """Things that are valid but probably not meant, as strings ([] = nothing found): a camera
    standing inside a shape, a 2D view that shows nothing, a thing no 2D view shows, a footprint
    smaller than `min_px` pixels (too small to find again in a render)."""
    out = []
    ev = evaluate(sc)
    for cam in sc.get("cameras", []):
        if cam.get("dim", sc["dim"]) != sc["dim"]:
            continue
        eye = np.asarray(cam["pose"]["eye"], dtype=float)
        for nid, g in ev.geom.items():
            for A, t in g.get("balls", []):
                try:
                    if np.linalg.norm(np.linalg.solve(A, eye - t)) < 1.0:
                        out.append(f"camera {cam['id']!r} stands inside {nid!r} (a {g['type']}): it will see nothing of it")
                except np.linalg.LinAlgError:
                    pass
            if g["type"] == "box":
                T = ev.T[nid]
                local = np.linalg.solve(T[:-1, :-1], eye - T[:-1, -1])
                up_i, up_s = sr.up_axis(sc)
                b = sh.box(ev.nodes[nid]["shape"]["size"], ev.nodes[nid]["shape"].get("anchor", "centre"), up_i, up_s)
                if np.all(local > b["points"].min(axis=0)) and np.all(local < b["points"].max(axis=0)):
                    out.append(f"camera {cam['id']!r} stands inside {nid!r} (a box): it sees it from within")
    shown = set()
    two_d = 0
    for vid in sr.view_ids(sc) if hasattr(sr, "view_ids") else [c["id"] for c in sc.get("cameras", [])]:
        try:
            rec, info = project(sc, vid, check=False)
        except (ValueError, KeyError):
            continue
        two_d += 1
        if not rec["elements"]:
            out.append(f"view {vid!r} shows nothing: every thing is behind it, outside its lens or off the picture")
        for e in rec["elements"]:
            shown.add(e["pose"]["node"])
            b = e["bbox"]
            if max(b[2] - b[0], b[3] - b[1]) < min_px:
                out.append(f"view {vid!r}: {e['id']!r} is {b[2] - b[0]:.1f} x {b[3] - b[1]:.1f} px, too small to find in a render")
    if two_d:
        for nid in ev.geom:
            if nid not in shown:
                out.append(f"{nid!r} is in no view's picture")
    return out


# ---------- drawing ----------

_PALETTE = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22")
# a figure's own left and right, in colours no thing's outline uses
_LEFT, _RIGHT, _MID = "#b3005e", "#006d77", "#333333"


def draw(sc, view_id, tol=0.25, size=None, check=True):
    """The scene's picture as a display list, far to near: [{"id", "entity", "depth", "color",
    "strokes": [(m, 2) arrays], "outline": [...], "hull": (h, 2) | None, "dots": [(x, y, name)],
    "bones": [((x, y), (x, y), side)]}]. to_svg() and to_png() draw it; so can anything else."""
    if check:
        sr.check(sc)
    ev = evaluate(sc)
    view = build_view(sc, view_id, ev)
    _, sz = _frame(sc, view_id, view, None, size)
    items = []
    passes = [(None, None)] if view.kind != "regions" else [(k, cam) for k, (cam, _) in enumerate(view.obj.parts)]
    entities = []
    for node in sc["nodes"]:
        if not node.get("shape"):
            continue
        nid = node["id"]
        ent = node.get("entity") or nid
        if ent not in entities:
            entities.append(ent)
        g = ev.geom[nid]
        for region, rcam in passes:
            if view.kind == "composite":
                grp = view.group_of.get(nid)
                view_fn = lambda X, _g=grp: view.obj.view(X, _g)                                  # noqa: E731
                poly_fn = lambda A, B, t_, _g=grp: view.obj.polylines(A, B, group=_g, tol=t_)     # noqa: E731
                local, depth = view.obj.camera_of(grp), float(view.obj.depth(g["anchor"], grp))
                depth_fn = view.obj.master.depth
            elif view.kind == "regions":
                poly = view.obj.parts[region][1]
                def view_fn(X, _c=rcam, _p=poly):
                    v = _c.view(X)
                    return dict(v, valid=v["valid"] & nd.in_convex(_p, v["px"]))
                poly_fn = lambda A, B, t_, _k=region: view.obj.polylines(_k, A, B, tol=t_)        # noqa: E731
                local, depth, depth_fn = rcam, float(rcam.depth(g["anchor"])), rcam.depth
            else:
                view_fn = view.obj.view
                poly_fn = lambda A, B, t_: view.obj.polylines(A, B, tol=t_)                       # noqa: E731
                local, depth, depth_fn = view.obj, float(view.obj.depth(g["anchor"])), view.obj.depth
            eye, direction = _single_eye(local)
            d = _node_drawing(g, view_fn, poly_fn, eye, direction, sz, tol)
            chunks = [p for p in d["strokes"] + d["outline"] if len(p)]
            hull = None
            # a plane is what things stand on: never painted over them; and a hull is a true outline
            # only under a straight-line camera
            if g["type"] in SOLID and g["type"] != "plane" and chunks and _keeps_lines_straight(local):
                h = sh.hull2d(np.vstack(chunks))
                hull = h if len(h) >= 3 else None
            item = {"id": nid if region is None else f"{nid}@{rcam.id}", "entity": ent, "depth": _far_depth(g, depth_fn, depth),
                    "color": _PALETTE[entities.index(ent) % len(_PALETTE)], "strokes": d["strokes"],
                    "outline": d["outline"], "hull": hull, "dots": [], "bones": [], "type": g["type"]}
            if g["names"] is not None:
                ok = d["points_ok"]
                for i, k in enumerate(g["names"]):
                    if ok[i]:
                        item["dots"].append((float(d["points"][i, 0]), float(d["points"][i, 1]), k))
                if g["type"] == "skeleton":
                    item["strokes"] = []
                    for a, b in g["edges"]:
                        if ok[a] and ok[b]:
                            na, nb = g["names"][a], g["names"][b]
                            side = "l" if (na.startswith("l_") or nb.startswith("l_")) else ("r" if (na.startswith("r_") or nb.startswith("r_")) else "m")
                            item["bones"].append((tuple(d["points"][a]), tuple(d["points"][b]), side))
            items.append(item)
    items.sort(key=lambda it: -it["depth"])
    if view.kind == "composite" and view.order:
        rank = {nid: i for i, nid in enumerate(view.order)}
        items = [it for it in items if it["id"] not in rank] + sorted((it for it in items if it["id"] in rank), key=lambda it: rank[it["id"]])
    return items, sz, view


def _fmt(p):
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in p)


def to_svg(sc, view_id, tol=0.25, size=None, fill=True, labels=False, vanishing=False, stroke=None, check=True):
    """The scene's picture as an SVG string in the frame's own pixels (viewBox 0 0 w h), far to
    near. With fill, each solid shape is first painted over what lies behind it (white, slightly
    see-through), which reads as depth without any shading. labels: each thing's id at its box;
    vanishing: mark the scene axes' vanishing points that fall in the picture. Draw it with the
    SVG renderer, or with to_png() where PIL is at hand."""
    items, (W, H), view = draw(sc, view_id, tol, size, check)
    sw = stroke or max(1.0, round(min(W, H) / 400.0, 1))
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W:g} {H:g}" width="{W:g}" height="{H:g}" '
           f'data-schema="{sr.SCHEMA}" data-view="{_esc(view_id)}">',
           f'<rect x="0" y="0" width="{W:g}" height="{H:g}" fill="#fff"/>']
    for it in items:
        out.append(f'<g id="{_esc(it["id"])}" data-entity="{_esc(it["entity"])}" data-depth="{it["depth"]:.4f}">')
        if fill and it["hull"] is not None:
            out.append(f'<polygon points="{_fmt(it["hull"])}" fill="#fff" fill-opacity="0.88" stroke="none"/>')
        for p in it["strokes"]:
            out.append(f'<polyline points="{_fmt(p)}" fill="none" stroke="{it["color"]}" stroke-width="{sw}" stroke-linejoin="round"/>')
        for p in it["outline"]:
            out.append(f'<polyline points="{_fmt(p)}" fill="none" stroke="{it["color"]}" stroke-width="{1.6 * sw:.2f}" stroke-linejoin="round"/>')
        for a, b, side in it["bones"]:
            col = {"l": _LEFT, "r": _RIGHT, "m": _MID}[side]
            out.append(f'<line x1="{a[0]:.2f}" y1="{a[1]:.2f}" x2="{b[0]:.2f}" y2="{b[1]:.2f}" stroke="{col}" stroke-width="{2.2 * sw:.2f}" stroke-linecap="round"/>')
        r = 2.2 * sw if it["type"] == "skeleton" else 1.6 * sw
        for x, y, name in it["dots"]:
            out.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{it["color"] if it["type"] != "skeleton" else _MID}" data-name="{_esc(name)}"/>')
        if labels:
            pts = [p for p in it["strokes"] + it["outline"] if len(p)] + ([np.array([(x, y) for x, y, _ in it["dots"]])] if it["dots"] else [])
            if pts:
                allp = np.vstack(pts)
                out.append(f'<text x="{allp[:, 0].min():.1f}" y="{max(12.0, allp[:, 1].min() - 4):.1f}" font-family="DejaVu Sans" '
                           f'font-size="{max(10.0, min(W, H) / 60.0):.1f}" fill="{it["color"]}">{_esc(it["id"])}</text>')
        out.append("</g>")
    if vanishing and view.kind in ("camera", "chain", "composite"):
        vps = vanishing_points(sc, view_id)
        for k, q in vps.items():
            if k == "groups" or q is None or not (0 <= q[0] <= W and 0 <= q[1] <= H):
                continue
            out.append(f'<g data-vanishing="{_esc(k)}"><circle cx="{q[0]:.1f}" cy="{q[1]:.1f}" r="{3 * sw:.1f}" fill="none" stroke="#000" stroke-width="{sw}"/>'
                       f'<text x="{q[0] + 5 * sw:.1f}" y="{q[1] - 5 * sw:.1f}" font-family="DejaVu Sans" font-size="{max(10.0, min(W, H) / 60.0):.1f}">{_esc(k)}</text></g>')
    out.append("</svg>")
    return "\n".join(out)


def _esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def to_png(sc, view_id, path=None, tol=0.25, size=None, fill=True, labels=False, scale=1.0, vanishing=False, check=True):
    """The same drawing rasterised with PIL: a PIL Image, saved to `path`
    when given. A plain wireframe for looking at and for laying over a render; not a renderer."""
    from PIL import Image, ImageDraw
    items, (W, H), _view = draw(sc, view_id, tol, size, check)
    k = float(scale)
    im = Image.new("RGB", (int(round(W * k)), int(round(H * k))), "#ffffff")
    dr = ImageDraw.Draw(im, "RGBA")
    sw = max(1, int(round(max(1.0, min(W, H) / 400.0) * k)))
    lim = 4.0 * max(W, H) * k

    def pts(p):
        return [(float(np.clip(x * k, -lim, lim)), float(np.clip(y * k, -lim, lim))) for x, y in p]

    for it in items:
        if fill and it["hull"] is not None:
            dr.polygon(pts(it["hull"]), fill=(255, 255, 255, 225))
        for p in it["strokes"]:
            dr.line(pts(p), fill=it["color"], width=sw)
        for p in it["outline"]:
            dr.line(pts(p), fill=it["color"], width=sw + 1)
        for a, b, side in it["bones"]:
            dr.line(pts([a, b]), fill={"l": _LEFT, "r": _RIGHT, "m": _MID}[side], width=2 * sw + 1)
        r = (2.2 if it["type"] == "skeleton" else 1.6) * sw
        for x, y, _name in it["dots"]:
            dr.ellipse([x * k - r, y * k - r, x * k + r, y * k + r], fill=_MID if it["type"] == "skeleton" else it["color"])
        if labels:
            allp = [p for p in it["strokes"] + it["outline"] if len(p)]
            if it["dots"]:                                  # a skeleton has no strokes of its own, only joints
                allp.append(np.array([(x, y) for x, y, _n in it["dots"]]))
            if allp:
                q = np.vstack(allp)
                lx = float(np.clip(q[:, 0].min() * k, 0.0, max(0.0, W * k - 40.0)))       # kept inside the picture
                ly = float(np.clip(q[:, 1].min() * k - 12, 0.0, max(0.0, H * k - 12.0)))
                dr.text((lx, ly), it["id"], fill=it["color"])
    if vanishing and _view.kind in ("camera", "chain", "composite"):
        for name, q in vanishing_points(sc, view_id).items():
            if name == "groups" or q is None or not (0 <= q[0] <= W and 0 <= q[1] <= H):
                continue
            x, y, r = q[0] * k, q[1] * k, 4.0 * sw
            dr.ellipse([x - r, y - r, x + r, y + r], outline="#000000", width=sw)
            dr.text((x + r + 2, y - r - 10), name, fill="#000000")
    if path:
        im.save(path)
    return im


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit("usage: scene_project.py SCENE.json VIEW [OUT.json]   (prints the element table; writes the record)")
    with open(sys.argv[1]) as fh:
        scene_ = json.load(fh)
    rec_, info_ = project(scene_, sys.argv[2])
    print(table(rec_))
    for key in ("unseen", "outside", "clipped", "capped", "warnings"):
        if info_[key]:
            print(f"{key}: {info_[key]}")
    if len(sys.argv) > 3:
        with open(sys.argv[3], "w") as fh:
            json.dump(rec_, fh)
