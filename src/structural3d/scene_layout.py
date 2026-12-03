"""scene_layout: a posed scene, a chosen camera -> a layout fragment a MOSS page can take.

scene_project.project() already turns a scene into a crane-element/1 record, and a body-18 figure into
a `skeleton` element. This module is what a page author needs AROUND that call: choose a camera by
walking round a thing, make the thing land in a given slot of a page, put the result on a page that
already has other elements, check it against what MOSS-Image has been measured to follow, and look
at it. It computes no geometry of its own: the kernel (scene_nd) and scene_project do.

    from structural3d import scene_record as sr, scene_project as sp, scene_layout as sl

    scene = sr.scene(dim=3, id="platform", nodes=[
        sr.node("guard", shape=sr.figure(pose={"r_shoulder": [-0.4, 0.9, 0.3], "r_elbow": [0, 1, 0]}),
                caption="A station guard in a long navy coat.",
                parts={"head": "His head, in a scarlet peaked cap.", "r_hand": "His hand in a lime green glove."}),
    ])
    # the guard seen from 40 degrees round to his own left, a little from above, standing in the
    # slot x 420-760, y 300-1100 of an 832 x 1216 page
    got = sl.figure_into_slot(scene, "guard", slot=[420, 300, 760, 1100], frame=(832, 1216), yaw=40, pitch=10)
    got["elements"]        # the fragment: crane-element/1 elements in the PAGE's own pixels, far to near
    got["camera"]          # the record camera that drew it (keep it: the same view can be asked again)
    got["scene"]           # the scene with that camera added
    print(sp.table({"elements": got["elements"]}))
    print(sl.pose_words(got["scene"], "guard", got["camera"]["id"]))

    page = sl.place(None, got["elements"])                       # None: a new page; or a page record that has other elements
    report = sl.readiness(page, "A night platform ...", 832, 1216)   # compiled exactly as comfyui_submit will
    print(report["ok"], report["notes"])
    sl.overlay(page, "plan.png")     # the boxes and joints, drawn; over a render with base=

THE ANGLES. `yaw` and `pitch` say where the VIEWER stands, in degrees. yaw 0 is straight in front,
positive yaw walks round toward the thing's own LEFT (yaw 90 looks at its left side, 180 at its back,
270 or -90 at its right side). pitch 0 is level with the target, positive looks down from above. For
a figure "in front" is the way it faces, whichever way its node is turned (relative=True, the
default); with relative=False, and for things that are not figures, yaw 0 is the scene's +z side.

WHAT A SLOT IS. [x0, y0, x1, y1] in the page's pixels (origin top-left, y down). fit_camera() keeps the
viewpoint (so the perspective, the foreshortening and what hides what do not change) and chooses
only the picture's scale and where its optical axis meets the page, which moves and sizes a picture
without redrawing it. The thing's whole footprint lands inside the slot: for a figure that is the
skeleton element's own box, part boxes and padding included.

Functions (a `*` marks where keyword-only arguments begin: yaw=..., pitch=... must be named):

    orbit_eye(target, distance, yaw, pitch)                 -> [x, y, z]
    orbit_camera(id, target, distance, yaw, pitch, *, ...)  -> a record camera
    extent(scene, nodes)                                    -> {"centre", "radius", "lo", "hi"} in world units
    facing_yaw(scene, node)                                 -> the world yaw a figure faces, or None
    camera_around(id, scene, nodes, yaw, pitch, *, ...)     -> a record camera that frames them in its picture
    fit_camera(scene, camera, slot, nodes, *, ...)          -> (record camera, report): the same view, landing in the slot
    with_camera(scene, camera)                              -> the scene with that camera added (or replaced)
    figure_into_slot(scene, node, slot, frame, *, yaw, ...) -> {"elements", "info", "camera", "scene", "fit"}
    fragment(scene, view, nodes, *, prefix, image, within)  -> (elements, info): a projection narrowed to some nodes or one area
    place(page, elements, after)                            -> the page record with the fragment's elements added
    pose_words(scene, node, view)                           -> one sentence for the pose as THIS view shows it
    readiness(record, caption, width, height)               -> {"ok", "refusal", "notes", "figures", "prompt", ...}
    adherence(plan_element, found_keypoints)                -> a render's detected joints scored against the planned ones
    overlay(record, path, base, *, ...)                     -> a PIL image of the boxes and joints (over a render)
    sweep(scene, node, yaws, *, ...)                        -> [{"yaw", "camera", "elements", "info", "scene"}]: one thing, many views
    sheet(tiles, path, cols, labels)                        -> a contact sheet of PIL images

Nothing here talks to ComfyUI or to any tool: the record is passed as `layout` to comfyui_submit like
any other page record. Measured facts this module repeats (the constants below) carry their date.
"""

import copy
import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    pass

from . import scene_record as sr      # noqa: E402
from . import scene_project as sp     # noqa: E402
from . import scene_nd as nd          # noqa: E402
from .scene_nd import shapes as sh, transform as tf      # noqa: E402

#: MOSS-Image, measured on a fine-tuned checkpoint: a body-part box 49 px
#: across was followed; one 25 px across was not (the poster's raised fist). Between the two
#: nothing is measured. readiness() names every part box under PART_FOLLOWED_PX.
PART_FOLLOWED_PX = 49
PART_IGNORED_PX = 25
#: the render tool this was written for refuses a compiled layout prompt longer than this (measured)
PROMPT_CHARS_MAX = 8000
#: the provisional canvas fit_camera() projects on before it knows the scale: large enough that
#: nothing is cut at its edge
_FIT_CANVAS = 4.0e6
#: a fragment's element smaller than this on both sides gets a warning (scene_project.diagnose's own bar)
TINY_PX = 8.0
#: fit_camera() keeps a footprint this many pixels clear of its slot's edges (ten times the record's
#: rounding), so that "inside the slot" survives rounding
_SLOT_CLEAR = 0.01

_ALIGN = {"centre": (0.5, 0.5), "center": (0.5, 0.5), "bottom": (0.5, 1.0), "top": (0.5, 0.0),
          "left": (0.0, 0.5), "right": (1.0, 0.5)}


def _doc_extraction():
    """Kept for callers of the flat layout; the page kit is part of this package."""
    return os.path.dirname(os.path.abspath(__file__))


def _skeleton():
    from . import skeleton
    return skeleton


def _moss_layout():
    from . import moss_layout
    return moss_layout


# ---------- where the viewer stands ----------

def _default_front(up):
    """The side a front view is taken from, for a given up: +z when y is up (the scene record's
    default world), -y when z is up (the convention of z-up tools; it is also where the body-18
    figure faces once scene_project has stood it up along z), else whichever of +z, -y is level."""
    for cand in ((0.0, 0.0, 1.0), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0)):
        c = np.asarray(cand)
        if abs(float(c @ up)) < 0.5:
            return c
    return np.asarray((1.0, 0.0, 0.0))


def _frame_axes(up=None, front=None):
    up = tf.unit(np.asarray(up if up is not None else (0.0, 1.0, 0.0), dtype=float))
    given = front is not None
    f = np.asarray(front, dtype=float) if given else _default_front(up)
    f = f - (f @ up) * up
    if np.linalg.norm(f) < 1e-9:
        raise ValueError(f"front {[float(v) for v in np.asarray(front, dtype=float)]} points along up {up.tolist()}: "
                         f"give a front direction that is level")
    f = f / np.linalg.norm(f)
    left = np.cross(up, f)                  # for up = y, front = z this is +x: a figure's own left
    return up, f, left


def orbit_eye(target, distance, yaw=0.0, pitch=0.0, up=None, front=None):
    """Where a viewer stands: `distance` from `target`, `yaw` degrees round from the front toward
    the left side (see THE ANGLES), `pitch` degrees above level. 3D. Returns [x, y, z]."""
    if not (distance > 0):
        raise ValueError(f"distance must be positive, got {distance!r}")
    if not (-89.9 <= pitch <= 89.9):
        raise ValueError(f"pitch must be between -89.9 and 89.9 degrees (straight down has no up), got {pitch!r}")
    up_, f, left = _frame_axes(up, front)
    y, p = math.radians(yaw), math.radians(pitch)
    d = math.cos(p) * (math.cos(y) * f + math.sin(y) * left) + math.sin(p) * up_
    return [round(float(v), 9) for v in (np.asarray(target, dtype=float) + distance * d)]


def orbit_camera(id, target, distance, yaw=0.0, pitch=0.0, *, lens="gnomonic", fov=40.0, w=832, h=1216,
                 up=None, front=None, name=None):
    """A record camera looking at `target` from orbit_eye(...). fov is across the picture's width."""
    eye = orbit_eye(target, distance, yaw, pitch, up, front)
    return sr.camera(id, eye, [float(v) for v in target], up=list(up) if up is not None else None,
                     lens=lens, fov=fov, w=w, h=h, name=name)


def _node_ids(scene, nodes):
    ids = [n["id"] for n in scene["nodes"]]
    if nodes is None:
        return [n["id"] for n in scene["nodes"] if n.get("shape")]
    if isinstance(nodes, str):
        nodes = [nodes]
    missing = [n for n in nodes if n not in ids]
    if missing:
        raise KeyError(f"no node {missing} in the scene; nodes: {ids}")
    out = []
    for n in nodes:                                  # each named node with everything attached below it
        for sub in sr.subtree(scene, n):
            sid = sub["id"] if isinstance(sub, dict) else sub
            if sid not in out:
                out.append(sid)
    return out


def _world_points(ev, ids):
    chunks = []
    for nid in ids:
        g = ev.geom.get(nid)
        if g is None:
            continue
        if len(g["points"]):
            chunks.append(g["points"])
        chunks += [L for L in g["loops"]]
    if not chunks:
        raise ValueError(f"none of {ids} has a shape, so there is nothing to look at")
    return np.vstack(chunks)


def extent(scene, nodes=None):
    """How much room some nodes take in the world (default: every node with a shape): {"centre",
    "radius" (of the ball round the centre that holds them), "lo", "hi" (the box's corners)}."""
    ev = sp.evaluate(scene)
    P = _world_points(ev, _node_ids(scene, nodes))
    lo, hi = P.min(axis=0), P.max(axis=0)
    c = (lo + hi) / 2.0
    r = float(np.linalg.norm(P - c, axis=1).max())
    return {"centre": [float(v) for v in c], "radius": r, "lo": [float(v) for v in lo], "hi": [float(v) for v in hi]}


def facing_yaw(scene, node, up=None, front=None):
    """The yaw (degrees, as orbit_eye counts it) of the side a body-18 figure faces: an orbit camera at
    this yaw looks it straight in the chest. None for a node that is not such a figure."""
    ev = sp.evaluate(scene)
    g = ev.geom.get(node)
    if g is None or g["type"] != "skeleton" or g["names"] is None or g["points"].shape[1] != 3:
        return None
    f = sh.figure_facing({k: g["points"][i] for i, k in enumerate(g["names"])})
    if f is None:
        return None
    up_, fr, left = _frame_axes(up if up is not None else scene.get("up"), front)
    flat = np.array([f @ left, f @ fr])
    if np.linalg.norm(flat) < 1e-9:
        return None
    return float(np.degrees(np.arctan2(flat[0], flat[1])))


def camera_around(id, scene, nodes=None, yaw=0.0, pitch=0.0, *, fov=40.0, w=832, h=1216, fill=0.85,
                 lens="gnomonic", relative=True, distance=None, front=None, name=None):
    """A record camera that looks at the middle of `nodes` from (yaw, pitch) and FRAMES them: their
    footprint (for a figure: its skeleton element's box, part boxes and padding included) is centred
    in the picture and takes `fill` of it on its tighter side, so nothing is cut at the edge. With
    relative=True and a single figure, yaw 0 is in front of the figure.

    Two steps. The viewer is put at the distance where a camera of field of view `fov` would see the
    footprint about that large: this sets the PERSPECTIVE. Then fit_camera() centres and sizes the
    picture exactly, so the camera that comes back carries `f` and `center` in place of `fov`.
    `distance` skips both steps: the plain orbit camera at that distance, with its `fov`, as it
    falls (use it to choose the perspective yourself, then fit_camera or figure_into_slot)."""
    ids = _node_ids(scene, nodes)
    ext = extent(scene, ids)
    up = scene.get("up")
    base = facing_yaw(scene, ids[0], up, front) if (relative and len(ids) >= 1) else None
    turn = (base or 0.0) + yaw
    if distance is not None:
        return orbit_camera(id, ext["centre"], float(distance), turn, pitch, lens=lens, fov=fov, w=w, h=h,
                            up=up, front=front, name=name)
    f_px = nd.focal_for_fov(nd.make_lens(lens), fov, float(w))
    half = math.atan2(fill * min(w, h) / 2.0, f_px)          # the half-angle that reaches `fill` of the smaller side
    d = max(ext["radius"] / max(math.sin(half), 1e-6), 1.05 * ext["radius"])
    cam = orbit_camera(id, ext["centre"], d, turn, pitch, lens=lens, fov=fov, w=w, h=h, up=up, front=front, name=name)
    for _ in range(3):                       # the ball round the joints is a first guess; the footprint decides
        box = _footprint_on(scene, cam, ids, (w, h))
        if box is None:
            return cam
        need = max((box[2] - box[0]) / (fill * w), (box[3] - box[1]) / (fill * h))
        if abs(need - 1.0) < 0.02:
            break
        d = max(d * need, 1.05 * ext["radius"])
        cam = orbit_camera(id, ext["centre"], d, turn, pitch, lens=lens, fov=fov, w=w, h=h, up=up, front=front, name=name)
    rect = [w * (1.0 - fill) / 2.0, h * (1.0 - fill) / 2.0, w * (1.0 + fill) / 2.0, h * (1.0 + fill) / 2.0]
    fitted, _report = fit_camera(scene, cam, rect, ids, frame=(w, h), align="centre", fill=1.0, id=id)
    return fitted


def _footprint_on(scene, cam, ids, frame):
    """[x0, y0, x1, y1] of some nodes' footprint through a record camera, on a canvas so large that
    nothing is cut (in that camera's own picture scale; the origin is arbitrary), or None when the
    camera shows none of them."""
    W, H = float(frame[0]), float(frame[1])
    f0 = float(sp.build_camera(dict(cam, image={"w": W, "h": H}), scene).f)
    S = _FIT_CANVAS
    trial = {k: v for k, v in cam.items() if k != "fov"}
    trial.update(id="__fit__", f=f0, center=[S / 2.0, S / 2.0], image={"w": S, "h": S})
    rec, _info = sp.project(with_camera(scene, trial), "__fit__")
    boxes = [e["bbox"] for e in rec["elements"] if ids is None or e["pose"]["node"] in set(ids)]
    if not boxes:
        return None
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def with_camera(scene, camera):
    """The scene with `camera` added, or put in place of the camera that has its id. A new dict; the
    scene given is not changed."""
    out = dict(scene)
    out["cameras"] = [c for c in scene.get("cameras", []) if c["id"] != camera["id"]] + [camera]
    return out


def _camera_record(scene, camera):
    if isinstance(camera, dict):
        return camera
    for c in scene.get("cameras", []):
        if c["id"] == camera:
            return c
    raise KeyError(f"no camera {camera!r} in the scene; cameras: {[c['id'] for c in scene.get('cameras', [])]} "
                   f"(fit_camera fits a camera, not a compound view)")


def _slot(slot, frame):
    if not (isinstance(slot, (list, tuple)) and len(slot) == 4 and all(isinstance(v, (int, float)) for v in slot)):
        raise ValueError(f"a slot is [x0, y0, x1, y1] in the page's pixels, got {slot!r}")
    x0, y0, x1, y1 = (float(v) for v in slot)
    W, H = frame
    if not (x1 > x0 and y1 > y0):
        raise ValueError(f"slot {list(slot)} has no area (x1 must exceed x0 and y1 exceed y0)")
    if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
        raise ValueError(f"slot {list(slot)} leaves the {W:g} x {H:g} page")
    return x0, y0, x1, y1


def _align(align):
    if isinstance(align, str):
        if align not in _ALIGN:
            raise ValueError(f"align is one of {sorted(_ALIGN)} or a pair (ax, ay) of numbers 0..1, got {align!r}")
        return _ALIGN[align]
    ax, ay = (float(v) for v in align)
    if not (0.0 <= ax <= 1.0 and 0.0 <= ay <= 1.0):
        raise ValueError(f"align (ax, ay) must each be between 0 and 1, got {align!r}")
    return ax, ay


def fit_camera(scene, camera, slot, nodes=None, *, frame=None, align="centre", fill=1.0, id=None):
    """(camera, report): the SAME view as `camera` (a camera id of the scene, or a record camera),
    scaled and shifted so that the footprint of `nodes` (default: everything it shows) lands in `slot`
    of a `frame` = (W, H) page (default: the camera's own image size).

    align  where in the slot the footprint sits when the slot is wider or taller than it: "centre",
           "bottom" (standing on the slot's lower edge), "top", "left", "right", or (ax, ay) 0..1.
    fill   the share of the slot the footprint may take (1.0: it reaches the slot's edge on its tighter
           side, to within 0.01 px, and never crosses it)
    id     the new camera's id (default: the old id + "@slot")

    report: {"scale": the factor on the picture, "f", "center", "footprint": where it lands, "slot",
    "origin_px": where the first node's OWN ORIGIN lands (for a standing figure: the point on the
    floor between its feet; None when the lens cannot show it)}. With align="bottom" it is the
    figure's BOX that stands on the slot's lower edge, boots and padding included: the floor point
    is about half a head higher, and origin_px says exactly where.
    The eye, the target and the lens are untouched: only `f` (which replaces `fov`), `center` and
    `image` change, so the picture is the old one moved and resized, exactly."""
    cam = _camera_record(scene, camera)
    if cam.get("dim", scene["dim"]) != scene["dim"]:
        raise ValueError(f"camera {cam['id']!r} is a camera for the inside of a chain; fit the last camera of the chain")
    img = cam.get("image") or {}
    if frame is None:
        if not (img.get("w") and img.get("h")):
            raise ValueError(f"camera {cam['id']!r} has no image size: pass frame=(W, H)")
        frame = (img["w"], img["h"])
    W, H = float(frame[0]), float(frame[1])
    sx0, sy0, sx1, sy1 = _slot(slot, (W, H))
    ax, ay = _align(align)
    if not (0.0 < fill <= 1.0):
        raise ValueError(f"fill must be above 0 and at most 1, got {fill!r}")
    f0 = float(sp.build_camera(dict(cam, image={"w": W, "h": H}), scene).f)
    S = _FIT_CANVAS
    trial = {k: v for k, v in cam.items() if k != "fov"}
    trial.update(id="__fit__", f=f0, center=[S / 2.0, S / 2.0], image={"w": S, "h": S})
    rec, info = sp.project(with_camera(scene, trial), "__fit__")
    ids = set(_node_ids(scene, nodes)) if nodes is not None else None
    boxes = [e["bbox"] for e in rec["elements"] if ids is None or e["pose"]["node"] in ids]
    if not boxes:
        seen = sorted({e["pose"]["node"] for e in rec["elements"]})
        raise ValueError(f"camera {cam['id']!r} shows none of {sorted(ids) if ids else 'the scene'} "
                         f"(it shows {seen}; unseen: {info['unseen']}): nothing to fit")
    bx0, by0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    bx1, by1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    bw, bh = bx1 - bx0, by1 - by0
    # the footprint is fitted to the slot drawn _SLOT_CLEAR px in from its edges: joints are rounded to
    # 0.001 px and the part boxes cut from them inherit that, so an exact fit could leave the slot
    cx0, cy0, cx1, cy1 = sx0 + _SLOT_CLEAR, sy0 + _SLOT_CLEAR, sx1 - _SLOT_CLEAR, sy1 - _SLOT_CLEAR
    if not (cx1 > cx0 and cy1 > cy0):
        raise ValueError(f"slot {list(slot)} is too small to place anything in")
    s = fill * min((cx1 - cx0) / bw, (cy1 - cy0) / bh)
    anchor_box = np.array([bx0 + ax * bw, by0 + ay * bh])
    anchor_slot = np.array([cx0 + ax * (cx1 - cx0), cy0 + ay * (cy1 - cy0)])
    centre = anchor_slot - s * (anchor_box - S / 2.0)
    out = {k: v for k, v in cam.items() if k != "fov"}
    out.update(id=id or f"{cam['id']}@slot", f=round(s * f0, 6), center=[round(float(centre[0]), 4), round(float(centre[1]), 4)],
               image=dict(img, w=int(W) if W.is_integer() else W, h=int(H) if H.is_integer() else H))
    lo = anchor_slot - s * (anchor_box - np.array([bx0, by0]))
    report = {"scale": float(s), "f": out["f"], "center": out["center"], "slot": [sx0, sy0, sx1, sy1],
              "footprint": [round(float(lo[0]), 2), round(float(lo[1]), 2), round(float(lo[0] + s * bw), 2), round(float(lo[1] + s * bh), 2)],
              "origin_px": None}
    first = (list(_node_ids(scene, nodes)) if nodes is not None else [e["pose"]["node"] for e in rec["elements"]])[:1]
    if first:
        ev = sp.evaluate(scene)
        q = sp.build_camera(out, scene).project(ev.T[first[0]][:-1, -1])
        if np.all(np.isfinite(q)):
            report["origin_px"] = [round(float(q[0]), 2), round(float(q[1]), 2)]
    return out, report


# ---------- fragments and pages ----------

def fragment(scene, view, nodes=None, *, prefix="", image=None, within=None):
    """(elements, info): scene_project.project(scene, view) narrowed to `nodes` (each with what hangs
    below it; default all), in paint order. `prefix` is put before every element id (two figures from
    two scenes on one page, or one scene in three panels, must not share ids); `image` names the page
    the elements belong to (frame.image). `within` = [x0, y0, x1, y1] keeps the fragment inside one
    area of the page (a panel): an element wholly outside it is left out, a plain box crossing its
    edge is cut to it and marked `clipped`, and a figure crossing it is kept whole and named in
    info["warnings"] (cutting a skeleton would change its pose: move the camera or the slot instead).
    info is project()'s, plus "left_out": the ids of the projected elements this fragment omits, and
    "left_out_why": {id: "not one of the nodes asked for" | "outside the area"}."""
    rec, info = sp.project(scene, view, image=image)
    ids = set(_node_ids(scene, nodes)) if nodes is not None else None
    area = None
    if within is not None:
        f0 = rec["elements"][0]["frame"] if rec["elements"] else info["frame"]
        area = _slot(within, (f0["w"], f0["h"]))
    els, left_out, why, warnings = [], [], {}, list(info["warnings"])
    for e in rec["elements"]:
        if ids is not None and e["pose"]["node"] not in ids:
            left_out.append(e["id"])
            why[e["id"]] = "not one of the nodes asked for"
            continue
        if area is not None:
            b = e["bbox"]
            if b[2] <= area[0] or b[0] >= area[2] or b[3] <= area[1] or b[1] >= area[3]:
                left_out.append(e["id"])
                why[e["id"]] = "outside the area"
                continue
            if b[0] < area[0] or b[1] < area[1] or b[2] > area[2] or b[3] > area[3]:
                if isinstance(e.get("keypoints"), dict):
                    warnings.append(f"figure {prefix}{e['id']!r} reaches outside the area {list(within)} "
                                    f"(its box is {b}): it is kept whole")
                else:
                    e = dict(e, bbox=[max(b[0], area[0]), max(b[1], area[1]), min(b[2], area[2]), min(b[3], area[3])], clipped=True)
                    e.pop("polygon", None)
        b = e["bbox"]
        if max(b[2] - b[0], b[3] - b[1]) < TINY_PX:
            warnings.append(f"{prefix}{e['id']!r} is {b[2] - b[0]:.1f} x {b[3] - b[1]:.1f} px in this view: too small to find in "
                            f"a render (a camera fitted to something near it makes everything else small)")
        if prefix:
            e = dict(e, id=f"{prefix}{e['id']}")
        els.append(e)
    info = dict(info, left_out=left_out, left_out_why=why, warnings=warnings)
    if prefix:
        info["hidden_parts"] = {f"{prefix}{k}": v for k, v in info["hidden_parts"].items()}
        info["dropped_joints"] = {f"{prefix}{k}": v for k, v in info["dropped_joints"].items()}
    return els, info


def place(page, elements, after=None):
    """The page record with a fragment's `elements` added: after the element whose id is `after`,
    or at the end (painted last, in front). `page` is a crane-element/1 record, or None for a new
    one. Refuses, naming them, ids the page already has, and a fragment whose frame size is not
    the page's. A new record; neither input is changed."""
    base = [copy.deepcopy(e) for e in (page or {}).get("elements", [])]
    have = {e.get("id") for e in base}
    clash = [e["id"] for e in elements if e["id"] in have]
    if clash:
        raise ValueError(f"the page already has element id(s) {clash}: give the fragment a prefix (fragment(..., prefix=...))")
    sizes = {(e["frame"]["w"], e["frame"]["h"]) for e in base if isinstance(e.get("frame"), dict) and "w" in e["frame"]}
    mine = {(e["frame"]["w"], e["frame"]["h"]) for e in elements}
    if sizes and mine and not mine <= sizes:
        raise ValueError(f"the fragment is drawn for a {sorted(mine)} page and the page is {sorted(sizes)}: "
                         f"fit the camera to this page (fit_camera(..., frame=(W, H)))")
    if after is None:
        merged = base + [copy.deepcopy(e) for e in elements]
    else:
        idx = [i for i, e in enumerate(base) if e.get("id") == after]
        if not idx:
            raise KeyError(f"the page has no element {after!r}; its ids: {[e.get('id') for e in base]}")
        merged = base[:idx[0] + 1] + [copy.deepcopy(e) for e in elements] + base[idx[0] + 1:]
    return {"schema": (page or {}).get("schema", sp.ELEMENT_SCHEMA), "elements": merged}


def figure_into_slot(scene, node, slot, frame, *, yaw=0.0, pitch=0.0, distance=None, fov=40.0, lens="gnomonic",
                     align="bottom", fill=1.0, relative=True, camera_id=None, prefix="", image=None, with_scene=False,
                     within=None):
    """One node of a scene (a figure, or anything else, with what hangs below it) seen from (yaw,
    pitch) and landing in `slot` of a `frame` = (W, H) page. Returns

        {"elements": the fragment (page pixels, paint order), "info": project()'s info,
         "camera": the record camera used, "scene": the scene with it added, "fit": fit_camera's report}

    yaw, pitch   where the viewer stands (see THE ANGLES); relative=True counts yaw from the way a
                 figure faces
    distance     how near the viewer stands: this sets the PERSPECTIVE (near = strong foreshortening).
                 Default: far enough that the node fills most of a `frame`-shaped picture at `fov`.
    align, fill  as fit_camera: "bottom" stands the figure on the slot's lower edge
    with_scene   False: the fragment holds this node only. True: everything else the scene has is
                 projected by the same camera too and comes along (a floor, a prop), wherever it lands.
    within       with with_scene: the area of the page (a panel) the fragment must stay inside, as
                 fragment() cuts it. Default: the whole page.
    """
    W, H = int(frame[0]), int(frame[1])
    cid = camera_id or f"{node}@y{int(round(yaw))}p{int(round(pitch))}"
    cam = camera_around("__view__", scene, [node], yaw, pitch, fov=fov, w=W, h=H, lens=lens, relative=relative,
                       distance=distance)
    fitted, report = fit_camera(scene, cam, slot, [node], frame=(W, H), align=align, fill=fill, id=cid)
    sc = with_camera(scene, fitted)
    els, info = fragment(sc, cid, None if with_scene else [node], prefix=prefix, image=image, within=within)
    return {"elements": els, "info": info, "camera": fitted, "scene": sc, "fit": report}


def sweep(scene, node, yaws, *, pitch=10.0, distance=None, fov=40.0, lens="gnomonic", size=(832, 1216), slot=None,
          align="bottom", fill=0.9, relative=True, with_scene=False):
    """One node seen from several yaws, each landing in the same slot (default: the whole picture
    inset by 5 %): [{"yaw", "camera", "elements", "info", "scene"}]. The elements of every view carry
    the same `entity`, so a reader can follow one thing round."""
    W, H = int(size[0]), int(size[1])
    if slot is None:
        slot = [0.05 * W, 0.05 * H, 0.95 * W, 0.95 * H]
    out = []
    for y in yaws:
        got = figure_into_slot(scene, node, slot, (W, H), yaw=float(y), pitch=pitch, distance=distance, fov=fov, lens=lens,
                               align=align, fill=fill, relative=relative, with_scene=with_scene)
        out.append({"yaw": float(y), "camera": got["camera"], "elements": got["elements"], "info": got["info"],
                    "scene": got["scene"]})
    return out


# ---------- the pose in words, as this view shows it ----------

def _dir_words(d, right, down, forward):
    """A direction in the viewer's terms: up / down / toward the picture's left or right / toward
    or away from the viewer, the main one first and a second when it is at least half as strong."""
    comps = [(float(d @ right), "toward the picture's right", "toward the picture's left"),
             (float(-(d @ down)), "up", "down"),
             (float(-(d @ forward)), "toward the viewer", "away from the viewer")]
    comps.sort(key=lambda c: -abs(c[0]))
    words = [comps[0][1] if comps[0][0] > 0 else comps[0][2]]
    if abs(comps[1][0]) >= 0.5 * abs(comps[0][0]):
        words.append(comps[1][1] if comps[1][0] > 0 else comps[1][2])
    return " and ".join(words)


def _angle(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.degrees(np.arccos(np.clip((a @ b) / (na * nb), -1.0, 1.0))))


#: below this share of a pair's own separation lying ACROSS the picture, the two limbs sit one behind
#: the other and "left" / "right" cannot tell them apart: they are named nearer and farther instead
_SIDE_MIN_SHARE = 0.25


def _which_limb(limb, side, root, J, P, right, forward, eye):
    """"the arm on the picture's right": one limb of a pair, named so that the OTHER one of the pair
    never gets the same name. The pair's two roots (shoulders, hips) are compared with each other,
    not each with the neck: in a three-quarter view of a leaning figure both hips can lie on one side
    of the neck, and both legs were then called "the leg on the picture's right". Where the two roots
    line up along the line of sight (a side view), the limbs are "the nearer leg" and "the farther leg"."""
    this, other = f"{side}_{root}", f"{'r' if side == 'l' else 'l'}_{root}"
    if other not in J:
        ref = P.get("neck", P[this])
        return f"the {limb} on the {'picture' + chr(39) + 's right' if P[this][0] > ref[0] else 'picture' + chr(39) + 's left'}"
    sep = J[this] - J[other]
    length = float(np.linalg.norm(sep))
    if length > 0 and abs(float(sep @ right)) / length >= _SIDE_MIN_SHARE and P[this][0] != P[other][0]:
        return f"the {limb} on the {'picture' + chr(39) + 's right' if P[this][0] > P[other][0] else 'picture' + chr(39) + 's left'}"
    if eye is not None:
        nearer = float(np.linalg.norm(J[this] - eye)) < float(np.linalg.norm(J[other] - eye))
    else:
        nearer = float(sep @ forward) < 0
    return f"the {'nearer' if nearer else 'farther'} {limb}"


def pose_words(scene, node, view):
    """One or two plain sentences for a body-18 figure's pose AS THIS VIEW SHOWS IT, in the viewer's
    own terms (up, down, the picture's left and right, toward or away from the viewer), computed
    from the 3D joints and the camera. Limbs that simply hang or stand are not mentioned. Use it in a
    caption where the flat pose sentence of skeleton.py would be wrong (a foreshortened limb); '' for
    a node that is not such a figure or a view with no single line of sight (a chain, regions).

    The sides are told by geometry in the layout itself, so a side word here is only the PICTURE's
    ("its arm on the picture's right"), never the figure's own left or right. The two limbs of a pair
    never share a name: seen from the side, where neither is to the left of the other, they are "the
    nearer leg" and "the farther leg"."""
    ev = sp.evaluate(scene)
    g = ev.geom.get(node)
    if g is None or g["type"] != "skeleton" or g["names"] is None or g["points"].shape[1] != 3:
        return ""
    v = sp.build_view(scene, view, ev)
    if v.kind == "composite":
        cam = v.obj.camera_of(v.group_of.get(node))
    elif v.kind == "camera":
        cam = v.obj
    else:
        return ""
    if not isinstance(cam, nd.Camera) or cam.dim != 3 or cam.dim_out != 2:
        return ""
    J = {k: g["points"][i] for i, k in enumerate(g["names"])}
    right, down, forward = cam.R[0], cam.R[1], cam.R[-1]
    eye = cam.c if cam.central else None
    vis = sh.figure_visibility(J, eye=eye, direction=None if eye is not None else forward) or {}
    px = cam.project(g["points"])
    P = {k: px[i] for i, k in enumerate(g["names"])}
    bits = []
    shows = vis.get("head_shows")
    f = sh.figure_facing(J)
    if f is not None:
        c = float(f @ (tf.unit(eye - g["anchor"]) if eye is not None else -forward))
        body = "from the front" if c > 0.82 else "from behind" if c < -0.82 else \
            ("in three-quarter view from the front" if c > 0.3 else "in three-quarter view from behind" if c < -0.3 else "from the side")
        head = {"face": "the face toward the viewer", "back": "the back of the head toward the viewer",
                "left profile": "the head in profile", "right profile": "the head in profile"}.get(shows)
        bits.append(f"Seen {body}" + (f", {head}" if head else "") + ".")
    hips = [J[k] for k in ("l_hip", "r_hip") if k in J]
    scene_up = tf.unit(np.asarray(scene.get("up") or (0.0, 1.0, 0.0), dtype=float))
    limbs = []
    if hips and "neck" in J:
        spine = J["neck"] - np.mean(hips, axis=0)
        lean = _angle(spine, scene_up)
        if lean > 65:
            limbs.append(f"the body lies stretched out, the head {_dir_words(tf.unit(spine), right, down, forward)}")
        elif lean > 20:
            limbs.append(f"the body leans {_dir_words(tf.unit(spine - (spine @ scene_up) * scene_up), right, down, forward)}")
        body_down = -tf.unit(spine)
    else:
        body_down = -scene_up
    for side in ("l", "r"):
        sh_, el_, wr = (J.get(f"{side}_shoulder"), J.get(f"{side}_elbow"), J.get(f"{side}_wrist"))
        if sh_ is None or el_ is None:
            continue
        upper = el_ - sh_
        fore = (wr - el_) if wr is not None else upper
        if _angle(upper, body_down) <= 30 and _angle(fore, body_down) <= 35:
            continue                                      # it hangs
        s = f"{_which_limb('arm', side, 'shoulder', J, P, right, forward, eye)} points {_dir_words(tf.unit(upper), right, down, forward)}"
        if wr is not None and _angle(upper, fore) > 35:
            s += f", its forearm {_dir_words(tf.unit(fore), right, down, forward)}"
        limbs.append(s)
    for side in ("l", "r"):
        hp, kn, an = (J.get(f"{side}_hip"), J.get(f"{side}_knee"), J.get(f"{side}_ankle"))
        if hp is None or kn is None:
            continue
        thigh = kn - hp
        shin = (an - kn) if an is not None else thigh
        if _angle(thigh, body_down) <= 20 and _angle(shin, body_down) <= 25:
            continue                                      # it stands
        s = f"{_which_limb('leg', side, 'hip', J, P, right, forward, eye)} has its thigh {_dir_words(tf.unit(thigh), right, down, forward)}"
        if an is not None and _angle(thigh, shin) > 25:
            s += f" and its shin {_dir_words(tf.unit(shin), right, down, forward)}"
        limbs.append(s)
    if limbs:
        text = "; ".join(limbs)
        bits.append(text[0].upper() + text[1:] + ".")
    return " ".join(bits)


# ---------- before the render: is this page something MOSS has been seen to follow? ----------

def readiness(record, caption, width, height):
    """A page record checked the way comfyui_submit will compile it (moss_layout.to_moss_layout, the
    Python twin of the tool's own compiler), plus what real renders measured:

        {"ok": bool, "refusal": the compiler's own words when it refuses, else None,
         "items": how many boxes MOSS is given, "labels": {...}, "prompt_chars": n, "prompt": the string,
         "figures": [{"id", "height_px", "head_px", "parts": {part: [w, h]}, "small_parts": [part, ...],
                      "pose_sentence": the flat sentence (in the caption only when pose_text is not false)}],
         "notes": [plain strings: each one something to act on BEFORE submitting; [] = nothing found]}

    notes cover: a part box under 49 px (the smallest a render has been seen to follow; at 25 px it was
    not), a compiled prompt over 8,000 characters (the tool refuses it), drawn elements without a
    caption, nested elements that will not be placed, text that does not fit its box, and the
    skeleton kit's own proportion warnings. This is a check against measurements, not a promise:
    the render is still what counts, and the planned boxes are what to measure it against."""
    ml = _moss_layout()
    out = {"ok": False, "refusal": None, "items": 0, "labels": {}, "prompt_chars": 0, "prompt": None, "figures": [], "notes": []}
    try:
        prompt, info = ml.to_moss_layout(record, caption, width, height)
    except ValueError as exc:
        out["refusal"] = str(exc)
        out["notes"].append("the compiler refuses this page: " + str(exc))
        return out
    out.update(ok=True, items=info["items"], labels=info["labels"], prompt_chars=len(prompt), prompt=prompt)
    notes = out["notes"]
    if len(prompt) > PROMPT_CHARS_MAX:
        out["ok"] = False
        notes.append(f"the compiled prompt is {len(prompt)} characters; comfyui_submit refuses one over {PROMPT_CHARS_MAX} "
                     f"(shorten captions or drop elements)")
    by_id = {e.get("id"): e for e in (record["elements"] if isinstance(record, dict) else record) if isinstance(e, dict)}
    for row in info["skeletons"]:
        el = by_id.get(row["id"]) or {}
        fw = (el.get("frame") or {}).get("w") or width
        fh = (el.get("frame") or {}).get("h") or height
        kx, ky = width / fw, height / fh
        bb = el.get("bbox") or [0, 0, 0, 0]
        exact = {p: ((b[2] - b[0]) * kx, (b[3] - b[1]) * ky) for p, b in row["parts"].items()}
        parts = {p: [round(w_, 1), round(h_, 1)] for p, (w_, h_) in exact.items()}
        small = [p for p, (w_, h_) in exact.items() if p != "torso" and min(w_, h_) < PART_FOLLOWED_PX]
        out["figures"].append({"id": row["id"], "height_px": round((bb[3] - bb[1]) * ky, 1), "head_px": round(row["head_size"] * ky, 1),
                               "parts": parts, "small_parts": small, "pose_sentence": row["pose"],
                               "clamped": row["clamped"]})
        for p in small:
            w_, h_ = parts[p]
            verdict = "at 25 px a part box was NOT followed" if min(exact[p]) <= PART_IGNORED_PX else \
                "between 25 px (not followed) and 49 px (followed) nothing is measured"
            notes.append(f"figure {row['id']!r}: its {p} box is {w_:g} x {h_:g} px; {verdict}. Enlarge the figure's slot, "
                         f"render larger, or leave that part out and say it in the caption.")
        if row["clamped"]:
            notes.append(f"figure {row['id']!r}: part box(es) {row['clamped']} were cut at the page's edge")
    notes += info["skeleton_warnings"] + info["warnings"] + info["caption_warnings"] + info["nested_warnings"]
    if info["clamped"]:
        notes.append(f"element(s) {info['clamped']} reach past the canvas and were clamped to it")
    return out


# ---------- after the render: did the figure land on its joints? ----------

#: a joint found within this many head heights of its plan counts as placed (the bar the pose reader set)
PLACED_WITHIN = 0.5
_FACE = ("nose", "l_eye", "r_eye", "l_ear", "r_ear")


def _swap_side(j):
    return ("r_" + j[2:]) if j.startswith("l_") else ("l_" + j[2:]) if j.startswith("r_") else j


def adherence(plan, found):
    """A planned skeleton element against the joints a pose detector found in the render: the keypoint
    twin of moss_layout.text_adherence. `plan`: the skeleton element that was laid out (its
    `keypoints`, in the render's pixels). `found`: {joint: [x, y]} read from the render, e.g.
    scene_lift.read_openpose(...)[0]["keypoints"]. Distances are in HEAD HEIGHTS of the plan
    (skeleton.head_size), so the score does not depend on how large the figure is.

        {"head_px": the plan's head height,
         "joints": {joint: {"planned", "found", "off_heads"}}  every planned joint the detector found,
         "missing": [planned joints the detector did not find],
         "compared": n, "placed": how many lie within 0.5 of a head of their plan, "mean_off_heads",
         "limbs": {"compared", "placed", "mean_off_heads"}   the same without the face joints,
         "mirrored_mean_off_heads": the mean with the detector's left and right swapped,
         "mirrored_better": True when the swapped reading fits clearly better (by more than 0.15 head),
         "face_found": [nose / eye joints the detector found]}

    How to read it (measured on eleven renders): a figure MOSS followed scores 13 of 13 to
    15 of 15 limb joints placed at a mean of 0.15 to 0.3 head; the same pose asked in prose alone, 1
    or 2 of 13. mirrored_better says the figure was drawn facing the other way, EXCEPT in a pure
    side view, where the detector itself cannot tell a left limb from a right one: there read the
    smaller of the two means, and look. face_found is the cheap front/back check: a figure planned
    from behind should have none."""
    sk = _skeleton()
    s = sk.head_size(plan)
    kp = plan["keypoints"]

    def rows_for(reading):
        rows = {}
        for j, p in kp.items():
            f = reading.get(j)
            if f is not None:
                rows[j] = {"planned": [round(p[0], 1), round(p[1], 1)], "found": [round(f[0], 1), round(f[1], 1)],
                           "off_heads": round(math.hypot(p[0] - f[0], p[1] - f[1]) / s, 2)}
        return rows

    rows = rows_for(found)
    mirrored = rows_for({_swap_side(j): q for j, q in found.items()})
    offs = [r["off_heads"] for r in rows.values()]
    moffs = [r["off_heads"] for r in mirrored.values()]
    limb = [r["off_heads"] for j, r in rows.items() if j not in _FACE]
    mean = round(sum(offs) / len(offs), 2) if offs else None
    mmean = round(sum(moffs) / len(moffs), 2) if moffs else None
    return {"head_px": round(s, 1), "joints": rows, "missing": [j for j in kp if j not in rows], "compared": len(offs),
            "placed": sum(1 for o in offs if o <= PLACED_WITHIN), "mean_off_heads": mean,
            "limbs": {"compared": len(limb), "placed": sum(1 for o in limb if o <= PLACED_WITHIN),
                      "mean_off_heads": round(sum(limb) / len(limb), 2) if limb else None},
            "mirrored_mean_off_heads": mmean,
            "mirrored_better": bool(offs and mmean is not None and mmean < mean - 0.15),
            "face_found": [j for j in ("nose", "l_eye", "r_eye") if j in found]}


# ---------- looking at a record ----------

_KIND_COLOUR = {"skeleton": "#333333", "character": "#333333", "object": "#1f77b4", "text": "#2ca02c", "panel": "#7f7f7f",
                "mask": "#bbbbbb"}
_LEFT, _RIGHT, _MID, _PART = "#b3005e", "#006d77", "#333333", "#ff7f0e"


def overlay(record, path=None, base=None, *, scale=1.0, expand=True, labels=True, dim=0.45):
    """A drawing of a page record: every element's box, a skeleton's bones and joints (its own left
    side magenta, its right teal), and with expand=True the part boxes the compiler will derive
    (orange). `base`: a render (a path or a PIL image) to draw over, faded by `dim` so the plan
    reads on top of it: the quick way to SEE whether a render followed its layout. Returns the PIL
    image and saves it to `path` when given. The record's first frame gives the size."""
    from PIL import Image, ImageDraw
    els = [e for e in (record["elements"] if isinstance(record, dict) else record) if isinstance(e, dict)]
    frames = [e["frame"] for e in els if isinstance(e.get("frame"), dict) and e["frame"].get("w")]
    if not frames:
        raise ValueError("no element of this record has a frame with w and h, so there is no page to draw on")
    W, H = float(frames[0]["w"]), float(frames[0]["h"])
    k = float(scale)
    size = (int(round(W * k)), int(round(H * k)))
    if base is not None:
        im = (Image.open(base) if isinstance(base, str) else base).convert("RGB").resize(size)
        im = Image.blend(im, Image.new("RGB", size, "#ffffff"), float(dim))
    else:
        im = Image.new("RGB", size, "#ffffff")
    dr = ImageDraw.Draw(im, "RGBA")
    lw = max(1, int(round(max(1.0, min(W, H) / 400.0) * k)))
    drawn = els
    if expand:
        drawn, _ = _skeleton().expand(els)
    for e in drawn:
        b = e.get("bbox")
        if not (isinstance(b, list) and len(b) == 4):
            continue
        part = e.get("part_of") is not None
        col = _PART if part else _KIND_COLOUR.get(e.get("kind"), "#1f77b4")
        dr.rectangle([b[0] * k, b[1] * k, b[2] * k, b[3] * k], outline=col, width=lw + (1 if part else 0))
        if labels:
            dr.text((b[0] * k + 3, b[1] * k + 2), str(e.get("id")), fill=col)
    for e in els:
        kp = e.get("keypoints")
        if not isinstance(kp, dict):
            continue
        hidden = set((e.get("figure") or {}).get("hidden") or [])
        for a, b_ in sh.BODY18_BONES:
            if a in kp and b_ in kp:
                side = "l" if (a.startswith("l_") or b_.startswith("l_")) else ("r" if (a.startswith("r_") or b_.startswith("r_")) else "m")
                dr.line([kp[a][0] * k, kp[a][1] * k, kp[b_][0] * k, kp[b_][1] * k],
                        fill={"l": _LEFT, "r": _RIGHT, "m": _MID}[side], width=2 * lw + 1)
        r = 2.5 * lw
        for name, (x, y) in kp.items():
            box = [x * k - r, y * k - r, x * k + r, y * k + r]
            if name in hidden:
                dr.ellipse(box, outline=_MID, width=lw, fill="#ffffff")      # a joint the body covers: hollow
            else:
                dr.ellipse(box, fill=_MID)
    if path:
        im.save(path)
    return im


def sheet(tiles, path=None, cols=4, labels=None, pad=8, background="#ffffff"):
    """A contact sheet: PIL images (or paths) in rows of `cols`, each under its label, all scaled to
    the first tile's size. Returns the PIL image and saves it to `path` when given."""
    from PIL import Image, ImageDraw
    ims = [(Image.open(t) if isinstance(t, str) else t).convert("RGB") for t in tiles]
    if not ims:
        raise ValueError("sheet() needs at least one tile")
    tw, th = ims[0].size
    ims = [im if im.size == (tw, th) else im.resize((tw, th)) for im in ims]
    rows = -(-len(ims) // cols)
    lab = 18 if labels else 0
    out = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * (th + lab) + (rows + 1) * pad), background)
    dr = ImageDraw.Draw(out)
    for i, im in enumerate(ims):
        r_, c_ = divmod(i, cols)
        x, y = pad + c_ * (tw + pad), pad + r_ * (th + lab + pad)
        out.paste(im, (x, y + lab))
        if labels and i < len(labels):
            dr.text((x + 2, y + 2), str(labels[i]), fill="#000000")
    if path:
        out.save(path)
    return out
