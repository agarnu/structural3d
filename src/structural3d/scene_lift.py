"""scene_lift: a figure read from a PICTURE (2D OpenPose BODY-18 keypoints) -> a POSED 3D FIGURE in a
crane-scene/1 record, so that the same figure can be drawn again from another camera.

No learned model. The figure is the scene's own body18 rig (scene_nd/shapes.py: fixed bone lengths
as fractions of the stature), posed by segment DIRECTIONS and fitted to the 2D joints by least
squares on the reprojection error. The picture fixes where each joint is ACROSS the line of sight,
not along it: every limb segment can tilt toward the camera or away from it and draw the same two
dots. That two-fold ambiguity is reported per segment, never hidden (fit["segments"], flip(),
alternatives()).

    from structural3d import scene_lift as sl, scene_project as sp

    people = sl.read_openpose(pose_json, 832, 1216)           # ComfyUI OpenposePreprocessor output
    fit = sl.figure_from_keypoints(people[0]["keypoints"], (832, 1216),
                                   confidence=people[0]["confidence"])
    fit["residual"]["mean_off_heads"]       # e.g. 0.008: the fitted joints land within 1 % of a head
    fit["facing"], fit["assumed"]           # "toward the viewer", ["camera: assumed ...", ...]
    record, info = sp.project(fit["scene"], fit["camera"]["id"])   # redraws the given picture
    scene = fit["scene"]                    # add cameras / nodes to it and project from elsewhere
    for alt in sl.alternatives(fit):        # the other depth readings, most plausible first
        print(alt["flipped"], alt["residual"]["mean_off_heads"], alt["plausibility"])
    fit2 = sl.flip(fit, ["l_elbow"])        # the left forearm tilted the other way in depth

read_openpose(openpose_json, width, height, min_conf=0.1)
    openpose_json: what ComfyUI's OpenposePreprocessor returns, as a JSON string, the parsed object,
    or a path to a file holding it: {"people": [{"pose_keypoints_2d": [x0, y0, c0, ...]}],
    "canvas_width": W0, "canvas_height": H0}, possibly wrapped in a one-element list (or a list of
    one JSON string). The 18 triples are in BODY-18 order (scene_nd.shapes.BODY18_JOINTS).
    Coordinates are pixels on the node's canvas, or fractions 0..1 of it (a person whose every kept
    x and y is <= 1.0 is read as fractions). Both are scaled to (width, height).
    Returns [{"keypoints": {joint: [x, y]}, "confidence": {joint: c}, "source": {...}}, ...],
    LARGEST person first (area of the box around its kept joints). A joint with confidence 0, or
    below min_conf, is left out of keypoints and listed in source["dropped"] with its confidence.
    source: {"index": position in the file's people list, "units": "px" | "fraction",
    "canvas": [W0, H0] | None, "scale": [sx, sy], "dropped": {joint: c}, "note"?: str}.
    A person whose every joint is dropped stays in the list with empty keypoints (last).
    ValueError on anything that is not this shape, naming what was found.

figure_from_keypoints(keypoints, size, camera=None, stature=1.75, fov=50.0, node_id="figure",
                      confidence=None) -> fit
    keypoints   {joint: [x, y]}: BODY-18 names, picture pixels, y down (what sp.project's
                element["keypoints"] and read_openpose give). Required: neck, at least one
                shoulder and at least one hip; everything else is optional.
    size        (w, h) of the picture in pixels.
    camera      None: an ASSUMED camera (below). Or a crane-scene/1 camera record (sr.camera(...)),
                used as is; its image w/h must equal size.
    stature     the figure's height in scene units. With an assumed camera, size and distance trade
                off exactly: a taller figure is the same picture farther away.
    fov         horizontal field of view in degrees of the ASSUMED camera (ignored when camera is given).
    confidence  {joint: c} optional weights (read_openpose's); a joint's residual is weighted by c.

    The ASSUMED camera is a level pinhole (no pitch, no roll), horizontal field of view `fov`,
    principal point at the picture centre, id "assumed". The world is then placed so that the
    figure stands at x = z = 0 (its pelvis straight above the origin) and its lower ankle is 0.039 x
    stature above y = 0 (the sole on the ground) when an ankle is among the keypoints; otherwise
    the pelvis is 0.53 x stature above y = 0. A picture taken from above is therefore read as a
    figure leaning toward the camera: the camera's pitch is not recoverable from one figure.

    fit = {
      "scene":    a valid crane-scene/1 scene (sr.validate(fit["scene"]) == []) with ONE node (the
                  figure) and ONE camera; sp.project(fit["scene"], fit["camera"]["id"]) redraws the
                  keypoints as closely as the rig allows.
      "node":     that node: {"id", "parent": None, "transform": {"translate": [x, y, z],
                  "rotate": {"euler": {"yaw", "pitch": 0, "roll"}}}, "shape": {"type": "skeleton",
                  "rig": "body18", "stature", "pose": {pose_joint: [x, y, z]}, "root": [x, y, z]}}.
                  translate is the point on the ground (see above; with a given camera, the ground
                  is under the lower ankle, or 0.53 x stature below the pelvis) beneath the pelvis.
                  Pose directions are in the FIGURE's frame (y up, faces +z, its own left +x).
                  A segment that could not be fitted is NOT in pose: it keeps the rig's default
                  (a top segment hangs at rest, a forearm or shin continues its parent: a straight
                  joint), and fit["assumed"] says so.
      "camera":   the record camera used.
      "residual": {"mean_off_heads", "max_off_heads", "joints": {joint: off_heads}, "head_px"}:
                  each given keypoint's distance from the fitted figure's projection, in head
                  heights; head_px = 0.13 x stature x the picture scale at the fitted nose
                  (scene_nd.magnification), the same head size sp.project reports.
      "segments": {pose_joint: {"direction": [x, y, z], "toward": bool, "other": [x, y, z] | None,
                  "ambiguous": bool, "other_off_heads": float | None, "fitted": bool,
                  "plausibility": float}} for all ten pose joints
                  (torso, head, l_/r_shoulder (upper arm), l_/r_elbow (forearm), l_/r_hip (thigh),
                  l_/r_knee (shin)). direction: the segment's direction in the figure frame (for an
                  unfitted one, the default it was left at). toward: its far end is nearer the camera
                  than the other reading would put it (it tilts toward the viewer). other: the other
                  depth reading, i.e. its far end moved along its own line of sight to the other point
                  at the bone's length from the near end (same picture), or None when there is none
                  (an unfitted segment, the head: the face points fix it, and a segment lying in the
                  picture plane gives the same answer twice). other_off_heads: how far the other
                  reading moves any given joint in the picture, in head heights, once the segments
                  below it are re-solved from the moved joint (unrefined): 0 when the picture keeps
                  it exactly; more when a child's line of sight is then out of its bone's reach, or,
                  for the torso, because the shoulders turn with it. ambiguous: `other` exists,
                  differs by more than AMBIG_DEG (10) degrees, is anatomically plausible as well
                  (own penalty <= AMBIG_PENALTY, 0.25) and keeps the picture (other_off_heads <=
                  AMBIG_OFF, 0.05). plausibility: this segment's own penalty, 0 = unremarkable.
                  "toward" is NOT a confident answer: on synthetic figures the first choice had every
                  limb right in only ~15 % of cases (see HOW GOOD below); read `ambiguous` and look
                  at alternatives() before trusting a depth.
      "facing":   "toward the viewer" | "away from the viewer" | "side-on" (as sp.project reports it).
      "assumed":  plain strings naming every assumption: the camera, the ground, the stature, the rig's
                  proportions and its lack of a torso twist, each missing joint and what stood in.
      "used", "missing": the BODY-18 joints fitted, and those not given.
      "plausibility": the whole figure's anatomical penalty (sum over segments + tie-breaks).
      "flipped":  [] (alternatives() and flip() fill it).
      "keypoints", "size", "confidence", "camera_source": "assumed" | "given": the inputs, kept so
                  that flip() and alternatives() can re-solve from the fit alone.
    }
    Everything in fit is plain JSON (lists, dicts, numbers, strings, bools, None).
    ValueError when neck, a shoulder or a hip is missing (saying which), on an unknown joint name
    (listing the valid ones), on a non-finite coordinate, or when camera's image is not `size`.

flip(fit, segments) -> a new fit with the depth reading of each named segment swapped. The far end
    moves along its own line of sight (the picture keeps it); the segments hanging below a flipped
    one are re-solved from the moved joint, each keeping its own toward/away. All parameters are
    refined again only when that moved the picture (mean offset up by more than 0.002 head): a
    torso flip always does (the rig's shoulders turn with the torso), an upper-limb flip does when
    the child's ray is out of reach. If refinement slides a flipped segment back to its old reading,
    the unrefined re-solve is returned instead. new["flipped"] lists what was flipped (accumulated
    over repeated flips: flip(flip(f, ["l_hip"]), ["l_hip"]) is f again, with flipped ["l_hip",
    "l_hip"]). Any segment with `other` can be flipped, ambiguous or not. ValueError for an unknown
    segment or one without `other` (unfitted, the head, in the picture plane), naming the flippable ones.

alternatives(fit, limit=8) -> [fit, ...]: the given fit first (flipped == []), then up to limit - 1
    other depth readings, most plausible first. The candidates are EVERY combination of the limbs'
    readings (each limb: upper x lower segment, toward / away; up to 4 per limb, so up to 256), on
    the fit's own torso reading and on its flipped torso (refined once): a superset of "flip the
    ambiguous segments one at a time, then in pairs", because on synthetic figures the true reading
    differed from the first choice in 3-4 segments in about 1 case in 10. Plausibility is a sum over
    limbs, so the combinations are scored without refinement: plausibility + 20 x the mean picture
    offset (head heights) of readings whose ray is out of reach + 20 x the torso flip's residual
    excess; ties go to fewer flips. The best limit - 1 are re-solved (refined only when the picture
    moved), near-duplicates (every direction within 3 degrees) dropped, and re-sorted by plausibility
    + 20 x (mean_off_heads - the given fit's). Each has "flipped": the segments read differently
    from the given fit. About 1 s for limit=16 on an 18-joint figure.

Method (what is actually built):
  1. Rays: every keypoint is a line of sight (Camera.unproject), for any central or parallel lens.
  2. Distance: each long segment (torso = neck to mid-hip, thighs, shins, upper arms) subtends an
     angle theta between its two rays; at distance d = L / (2 sin(theta / 2)) it would lie across the
     line of sight. The 20th percentile of those d (the 80th of the scales), not the minimum, so one
     noisy joint does not decide it, starts the pelvis on the mid-hip ray.
  3. Core: the hips, neck and shoulders are one near-rigid piece (hips fixed to the pelvis; the
     shoulders turn with the torso direction). Its rotation (yaw, roll), pelvis and torso direction
     are fitted from 8 starts (4 yaws x torso toward / away); the labels decide which way it faces.
  4. Limbs: along each chain the child joint lies on its ray at the bone's length from its parent:
     two roots (toward / away), or, when noise leaves the ray out of reach, the nearest point.
     The (up to) four combinations per limb are scored (plausibility + the picture an unreachable
     reading breaks) and the best is kept.
  5. Everything (yaw, roll, pelvis, each fitted direction as a 3-vector held to unit length by a
     soft term) is refined together by scipy.optimize.least_squares on the pixel reprojection error
     of every given joint, weighted by confidence. Bone lengths are exact by construction.
  6. The face joints (nose, eyes, ears) fix the head's direction; without them it follows the torso.

Plausibility (penalties, figure frame, left-side convention mirrored for the right): the torso
leaning back more than ~24 degrees or pointing down; a thigh more than ~25 degrees behind the body,
or crossing far over; a knee bending forward (hyperextension beyond ~6 degrees) or far sideways; an
upper arm far behind the body, or across AND behind; an elbow bent backward. Tie-breaks (small): a
hand behind the body, a thigh, upper arm or torso tilted backward rather than forward.

HOW GOOD (scene_lift_test.py with SCENE_LIFT_FULL=1; 64 synthetic figures
each, random plausible poses x random cameras: yaw 0..360, pitch -10..35 degrees, distance 3..8, fov
30..70; hidden eyes/ears left out as scene_project does):
  camera known, exact keypoints: mean_off_heads median 0.0000; the true reading (every limb within
    15 degrees) among alternatives(limit=16) in 48/64 (75 %; 89 % before hidden face joints were
    left out), and there its median joint-angle error is 0.001 degrees; the FIRST choice was the
    truth in 9/64 (14 %).
  camera known, noise 1.5 px at a 500 px figure: mean_off_heads median 0.007 (p90 0.049); truth
    among 16 in 50/64 (78 %), median angle error 1.9 degrees; first choice right in 4/64 (6 %).
  camera ASSUMED (fov 50 against a true 35 or 65): mean_off_heads median 0.002-0.003, but redrawn
    from a camera turned 90 degrees about the figure, the joints differ from the truth's by a median
    of 0.67-0.76 head heights (after matching position and size), against ~0.31 with the true camera
    and the first-choice depth readings.
  Real OpenPose readings of a drawn man: the picture's proportions are not the rig's (shins 0.92 of
    the torso against the rig's 0.85, upper arms 0.55 against 0.65), so the fit moves the figure
    nearer for the legs and the arms then tilt ~30 degrees in depth that is not there.

Limits: the rig has no torso twist (the shoulders' line is set by the torso direction) and no head
turn independent of its direction, so a figure twisted at the waist or looking over its shoulder
is fitted with a residual; proportions are the rig's, not the person's; a joint hidden behind the
body is not modelled (OpenPose still reports where it guessed it); one picture never fixes the
camera's pitch or the stature.
"""

import json
import math
import os
import sys

import numpy as np
from scipy.optimize import least_squares

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    pass

from . import scene_record as sr      # noqa: E402
from . import scene_project as sp     # noqa: E402
from . import scene_nd as nd          # noqa: E402
from .scene_nd import shapes as sh, transform as tf      # noqa: E402

__all__ = ["read_openpose", "figure_from_keypoints", "flip", "alternatives", "POSE_JOINTS", "JOINTS"]

JOINTS = tuple(sh.BODY18_JOINTS)
POSE_JOINTS = ("torso", "head", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_hip", "r_hip", "l_knee", "r_knee")
FACE = ("nose", "l_eye", "r_eye", "l_ear", "r_ear")
_PARENT = {"head": "torso", "l_shoulder": "torso", "r_shoulder": "torso", "l_elbow": "l_shoulder",
           "r_elbow": "r_shoulder", "l_knee": "l_hip", "r_knee": "r_hip"}
_CHILDREN = {"torso": ("l_shoulder", "r_shoulder"), "l_shoulder": ("l_elbow",), "r_shoulder": ("r_elbow",),
             "l_hip": ("l_knee",), "r_hip": ("r_knee",)}
# each segment: (near joint, far joint); "pelvis" is the rig's own point between the hips
_SEG_JOINTS = {"torso": ("pelvis", "neck"), "head": ("neck", "nose"),
               "l_shoulder": ("l_shoulder", "l_elbow"), "r_shoulder": ("r_shoulder", "r_elbow"),
               "l_elbow": ("l_elbow", "l_wrist"), "r_elbow": ("r_elbow", "r_wrist"),
               "l_hip": ("l_hip", "l_knee"), "r_hip": ("r_hip", "r_knee"),
               "l_knee": ("l_knee", "l_ankle"), "r_knee": ("r_knee", "r_ankle")}
_REST = {k: np.asarray(v, dtype=float) for k, v in sh.BODY18_REST.items()}
_LEN = {k: float(np.linalg.norm(_REST[b] - _REST[a])) for k, (a, b) in _SEG_JOINTS.items()}   # fractions of stature
_ALL = JOINTS + ("pelvis",)
_IDX = {k: i for i, k in enumerate(_ALL)}
_Y = np.array([0.0, 1.0, 0.0])
_DOWN = np.array([0.0, -1.0, 0.0])
_Z = np.array([0.0, 0.0, 1.0])
_X = np.array([1.0, 0.0, 0.0])
#: head height as a fraction of stature (shapes.py / skeleton.py), the unit of every residual here
HEAD = 0.13
#: the rest height of the ankle above the sole, as a fraction of stature
ANKLE = float(_REST["l_ankle"][1])
PELVIS = float(_REST["pelvis"][1])
#: a segment's other reading is "ambiguous" when its own penalty is at most this and it differs by more than AMBIG_DEG
AMBIG_PENALTY = 0.25
AMBIG_DEG = 10.0
#: ... and when, with the chain below re-solved, it moves no given joint by more than this (head heights)
AMBIG_OFF = 0.05
_NORM_W = 10.0          # px per unit of |v| - 1: holds each direction vector to unit length
_TIE_HAND = 0.05
_TIE_BACK = 0.01


# ---------------------------------------------------------------------------------------------------
# reading OpenPose JSON
# ---------------------------------------------------------------------------------------------------

def _load_openpose(obj):
    if isinstance(obj, (bytes, bytearray)):
        obj = obj.decode("utf-8")
    if isinstance(obj, str):
        s = obj.strip()
        if s[:1] in ("{", "["):
            try:
                obj = json.loads(s)
            except json.JSONDecodeError as e:
                raise ValueError(f"read_openpose: the string looks like JSON but does not parse: {e}") from None
        elif os.path.isfile(s):
            with open(s, encoding="utf-8") as fh:
                return _load_openpose(fh.read())
        else:
            raise ValueError(f"read_openpose: a string must be JSON or a path to a file holding it; "
                             f"{s[:60]!r} is neither")
    if isinstance(obj, list):
        if len(obj) != 1:
            raise ValueError(f"read_openpose: a list must hold exactly one frame ({{'people': [...], "
                             f"'canvas_width', 'canvas_height'}}); got {len(obj)} items. Pass one frame, "
                             f"e.g. data[0]")
        return _load_openpose(obj[0])
    if not isinstance(obj, dict):
        raise ValueError(f"read_openpose: expected a dict with 'people', got {type(obj).__name__}")
    if "people" not in obj or not isinstance(obj["people"], list):
        raise ValueError(f"read_openpose: no 'people' list; keys found: {sorted(obj)}")
    return obj


def read_openpose(openpose_json, width, height, min_conf=0.1):
    """People in an OpenPose / ComfyUI OpenposePreprocessor JSON, in the caller's (width, height)
    pixels, largest first. See the module docstring for exactly what comes back."""
    data = _load_openpose(openpose_json)
    W, H = float(width), float(height)
    if not (W > 0 and H > 0):
        raise ValueError(f"read_openpose: width and height must be positive, got {width!r}, {height!r}")
    cw, ch = data.get("canvas_width"), data.get("canvas_height")
    canvas = None
    if cw is not None and ch is not None:
        canvas = [float(cw), float(ch)]
        if not (canvas[0] > 0 and canvas[1] > 0):
            raise ValueError(f"read_openpose: canvas_width/canvas_height must be positive, got {cw!r}, {ch!r}")
    out = []
    for i, person in enumerate(data["people"]):
        if not isinstance(person, dict):
            raise ValueError(f"read_openpose: people[{i}] is a {type(person).__name__}, not a dict")
        flat = person.get("pose_keypoints_2d")
        if flat is None:
            raise ValueError(f"read_openpose: people[{i}] has no pose_keypoints_2d; keys: {sorted(person)}")
        flat = [float(v) for v in flat]
        if len(flat) != 3 * len(JOINTS):
            raise ValueError(f"read_openpose: people[{i}].pose_keypoints_2d has {len(flat)} numbers; BODY-18 needs "
                             f"{3 * len(JOINTS)} (18 x [x, y, c]). {len(flat) // 3} joints looks like another model "
                             f"(BODY-25 has 75 numbers)")
        trip = [(JOINTS[k], flat[3 * k], flat[3 * k + 1], flat[3 * k + 2]) for k in range(len(JOINTS))]
        seen = [(n, x, y, c) for n, x, y, c in trip if c > 0]
        fraction = bool(seen) and all(abs(x) <= 1.0 and abs(y) <= 1.0 for _, x, y, _ in seen)
        note = None
        if fraction:
            sx, sy = W, H
        elif canvas is not None:
            sx, sy = W / canvas[0], H / canvas[1]
        else:
            sx, sy = 1.0, 1.0
            note = "no canvas_width/canvas_height in the JSON: pixel coordinates taken as already in the caller's pixels"
        kp, conf, dropped = {}, {}, {}
        for n, x, y, c in trip:
            if c <= 0 or c < min_conf:
                dropped[n] = c
                continue
            kp[n] = [x * sx, y * sy]
            conf[n] = c
        src = {"index": i, "units": "fraction" if fraction else "px", "canvas": canvas, "scale": [sx, sy],
               "dropped": dropped}
        if note:
            src["note"] = note
        out.append({"keypoints": kp, "confidence": conf, "source": src})

    def area(p):
        if not p["keypoints"]:
            return (-1.0, 0)
        a = np.array(list(p["keypoints"].values()))
        return (float(np.ptp(a[:, 0]) * np.ptp(a[:, 1])), len(a))
    out.sort(key=area, reverse=True)
    return out


# ---------------------------------------------------------------------------------------------------
# the rig, re-implemented for speed (verified against shapes.body18 by the tests)
# ---------------------------------------------------------------------------------------------------

def _rotb(a, b):
    """shapes.body18's turn: the smallest rotation taking unit a to direction b."""
    b0, b1, b2 = float(b[0]), float(b[1]), float(b[2])
    n = math.sqrt(b0 * b0 + b1 * b1 + b2 * b2)
    b0, b1, b2 = b0 / n, b1 / n, b2 / n
    a0, a1, a2 = float(a[0]), float(a[1]), float(a[2])
    c = a0 * b0 + a1 * b1 + a2 * b2
    if c < -0.99:
        return tf.rot_between(a, np.array([b0, b1, b2]))
    v0, v1, v2 = a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0
    K = np.array([[0.0, -v2, v1], [v2, 0.0, -v0], [-v1, v0, 0.0]])
    return np.eye(3) + K + (K @ K) / (1.0 + c)


_I3 = np.eye(3)


def _effective(dirs):
    """({"torso", "head"} rotations, every pose joint's direction) in the figure frame, as body18
    builds them, for a pose that gives directions for some segments (dirs) and leaves the rest out.
    (A limb's rotation never matters but through its direction: its joints lie on its axis.)"""
    D = {}
    Rt = _rotb(_Y, dirs["torso"]) if "torso" in dirs else _I3
    Rh = _rotb(_Y, dirs["head"]) if "head" in dirs else Rt
    R = {"torso": Rt, "head": Rh}
    for j in POSE_JOINTS:
        if j in dirs:
            d = np.asarray(dirs[j], dtype=float)
            D[j] = d / math.sqrt(float(d @ d))
        elif j in ("torso", "head"):
            D[j] = R[j] @ _Y
        elif j.endswith("_shoulder"):
            D[j] = Rt @ _DOWN
        elif j.endswith("_hip"):
            D[j] = _DOWN.copy()
        else:
            D[j] = D[_PARENT[j]]
    return R, D


def _local(dirs, s):
    """(19, 3): the joints (JOINTS order, then the pelvis) relative to the pelvis, figure frame."""
    R, D = _effective(dirs)
    P = np.zeros((len(_ALL), 3))
    pel = _REST["pelvis"]
    for k in ("l_hip", "r_hip"):
        P[_IDX[k]] = _REST[k] - pel
    neck = R["torso"] @ (_REST["neck"] - pel)
    P[_IDX["neck"]] = neck
    for k in ("l_shoulder", "r_shoulder"):
        P[_IDX[k]] = neck + R["torso"] @ (_REST[k] - _REST["neck"])
    for k in FACE:
        P[_IDX[k]] = neck + R["head"] @ (_REST[k] - _REST["neck"])
    for side in "lr":
        e = P[_IDX[side + "_shoulder"]] + _LEN[side + "_shoulder"] * D[side + "_shoulder"]
        P[_IDX[side + "_elbow"]] = e
        P[_IDX[side + "_wrist"]] = e + _LEN[side + "_elbow"] * D[side + "_elbow"]
        k_ = P[_IDX[side + "_hip"]] + _LEN[side + "_hip"] * D[side + "_hip"]
        P[_IDX[side + "_knee"]] = k_
        P[_IDX[side + "_ankle"]] = k_ + _LEN[side + "_knee"] * D[side + "_knee"]
    return P * s


def _R0(yaw, roll):
    return tf.rot_euler(yaw, 0.0, roll, degrees=False)


def _world(st, dirs=None, yaw=None, roll=None, P=None):
    yaw = st["yaw"] if yaw is None else yaw
    roll = st["roll"] if roll is None else roll
    P = st["P"] if P is None else P
    return _local(st["dirs"] if dirs is None else dirs, st["s"]) @ _R0(yaw, roll).T + P


# ---------------------------------------------------------------------------------------------------
# plausibility
# ---------------------------------------------------------------------------------------------------

def _relu(v):
    return v if v > 0 else 0.0


def _seg_penalty(j, D):
    """The anatomical penalty of segment j given every segment's effective direction D (figure frame)."""
    m = np.array([-1.0, 1.0, 1.0]) if j.startswith("r_") else np.ones(3)
    d = D[j] * m
    if j == "torso":
        return 3 * _relu(-d[2] - 0.40) + 2 * _relu(-d[1])
    if j == "head":
        t = D["torso"]
        return 2 * _relu(0.2 - float(d @ t))             # the head folded more than ~80 degrees off the torso
    if j.endswith("_hip"):
        return 3 * _relu(-d[2] - 0.42) + 2 * _relu(-d[0] - 0.5) + 2 * _relu(d[1] - 0.6)
    if j.endswith("_shoulder"):
        return 3 * _relu(-d[2] - 0.70) + 6 * _relu(-d[0] - 0.2) * _relu(-d[2] - 0.1)
    parent = D[_PARENT[j]] * m
    Rp = _rotb(_DOWN, parent)
    a, lat = Rp @ _Z, Rp @ _X
    if j.endswith("_knee"):
        return 4 * _relu(float(d @ a) - 0.10) + _relu(abs(float(d @ lat)) - 0.5)
    if j.endswith("_elbow"):
        return 3 * _relu(-float(d @ a) - 0.20)
    return 0.0


def _plausibility(dirs, s=1.0):
    """(total, {segment: own penalty}) for a pose (dirs: the fitted directions; the rest default)."""
    R, D = _effective(dirs)
    own = {j: float(_seg_penalty(j, D)) for j in POSE_JOINTS}
    tie = 0.0
    L = _local(dirs, 1.0)
    fwd = R["torso"] @ _Z
    for side in "lr":
        w = L[_IDX[side + "_wrist"]] - L[_IDX[side + "_shoulder"]]
        tie += _TIE_HAND * _relu(-float(w @ fwd) / 0.3)
    for j in ("torso", "l_hip", "r_hip", "l_shoulder", "r_shoulder"):
        tie += _TIE_BACK * _relu(-float(D[j][2]))
    return float(sum(own.values()) + tie), own


# ---------------------------------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------------------------------

def _ray(cam, q):
    o, u = cam.unproject(np.asarray(q, dtype=float).reshape(1, 2))
    return o[0], u[0] / np.linalg.norm(u[0])


def _sphere_ray(o, u, A, L, central):
    """Points on the ray o + t u at distance L from A: (list of (t, point), reachable)."""
    b = float(u @ (o - A))
    cc = float((o - A) @ (o - A)) - L * L
    disc = b * b - cc
    if disc < 0:
        t = -b
        X = o + t * u
        d = X - A
        n = np.linalg.norm(d)
        return [(t, A + L * (d / n if n > 0 else u))], False
    r = math.sqrt(disc)
    sols = [(-b - r, o + (-b - r) * u), (-b + r, o + (-b + r) * u)]
    if central:
        sols = [p for p in sols if p[0] > 0] or [sols[-1]]
    return sols, True


def _other(cam, A, E):
    """The other depth reading of the segment A -> E: E moved along its own ray to the other point at
    |E - A| from A. (E', toward) with toward = E is the nearer of the two; E' None when there is none."""
    o, u = _ray(cam, cam.project(E))
    t = float(u @ (E - o))
    b = float(u @ (o - A))
    t2 = -2.0 * b - t
    toward = bool(float((E - A) @ u) < 0)
    if cam.central and t2 <= 0:
        return None, toward
    return o + t2 * u, toward


def _angle(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    c = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


# ---------------------------------------------------------------------------------------------------
# the fit
# ---------------------------------------------------------------------------------------------------

def _free_segments(given):
    """{segment: far joint used to solve it} for the segments the keypoints can fit."""
    free = {"torso": "neck"}
    face = [k for k in FACE if k in given]
    if face:
        free["head"] = face[0]
    for side in "lr":
        for top, mid, end in ((side + "_shoulder", side + "_elbow", side + "_wrist"),
                              (side + "_hip", side + "_knee", side + "_ankle")):
            low = _PARENT_INV[top]
            if mid in given:
                free[top] = mid
                if end in given:
                    free[low] = end
            elif end in given:
                free[top] = end               # a straight limb: the far joint fixes the upper segment
    return free


_PARENT_INV = {"l_shoulder": "l_elbow", "r_shoulder": "r_elbow", "l_hip": "l_knee", "r_hip": "r_knee"}


def _reach(seg, far):
    """Length (fraction of stature) from the segment's near joint to `far` along a straight limb."""
    if far == _SEG_JOINTS[seg][1]:
        return _LEN[seg]
    return _LEN[seg] + _LEN[_PARENT_INV[seg]]


def _check_keypoints(keypoints):
    if not isinstance(keypoints, dict):
        raise ValueError(f"keypoints must be a dict {{joint: [x, y]}}, got {type(keypoints).__name__}")
    unknown = sorted(k for k in keypoints if k not in JOINTS)
    if unknown:
        raise ValueError(f"unknown keypoint name(s) {unknown}; BODY-18 names are {', '.join(JOINTS)}")
    out = {}
    for k, v in keypoints.items():
        if v is None:
            continue
        try:
            x, y = float(v[0]), float(v[1])
        except (TypeError, ValueError, IndexError):
            raise ValueError(f"keypoints[{k!r}] must be [x, y] numbers, got {v!r}") from None
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"keypoints[{k!r}] is not finite: {v!r}")
        out[k] = np.array([x, y])
    need = []
    if "neck" not in out:
        need.append("neck")
    if "l_shoulder" not in out and "r_shoulder" not in out:
        need.append("a shoulder (l_shoulder or r_shoulder)")
    if "l_hip" not in out and "r_hip" not in out:
        need.append("a hip (l_hip or r_hip)")
    if need:
        raise ValueError(f"figure_from_keypoints needs the neck, at least one shoulder and at least one hip; "
                         f"missing: {', '.join(need)} (given: {', '.join(sorted(out)) or 'nothing'})")
    return out


def _context(cam, obs, conf, s):
    names = [k for k in JOINTS if k in obs]
    w = np.array([float(min(1.0, max(0.05, conf.get(k, 1.0)))) if conf else 1.0 for k in names])
    return {"cam": cam, "names": names, "idx": np.array([_IDX[k] for k in names]),
            "q": np.array([obs[k] for k in names]), "w": w, "s": s}


def _pack(st, free):
    return np.concatenate([[st["yaw"], st["roll"]], st["P"]] + [st["dirs"][j] for j in free])


def _unpack(x, free):
    dirs = {j: x[5 + 3 * i: 8 + 3 * i] for i, j in enumerate(free)}
    return x[0], x[1], x[2:5], dirs


def _reproj(ctx, X):
    q = ctx["cam"].project(X[ctx["idx"]])
    r = (q - ctx["q"]) * ctx["w"][:, None]
    r[~np.isfinite(r)] = 1e4
    return r.ravel()


def _refine(st, ctx, free, max_nfev=300, core=False):
    def fun(x):
        yaw, roll, P, dirs = _unpack(x, free)
        if not np.all(np.isfinite(x)) or any(float(v @ v) < 1e-18 for v in dirs.values()):
            return np.full(len(ctx["idx"]) * 2 + len(free), 1e4)
        full = dict(st["dirs"])
        full.update(dirs)
        X = _local(full, ctx["s"]) @ _R0(yaw, roll).T + P
        r = _reproj(ctx, X)
        nr = [_NORM_W * (math.sqrt(float(v @ v)) - 1.0) for v in dirs.values()]
        return np.concatenate([r, nr])
    x0 = _pack(st, free)
    try:
        res = least_squares(fun, x0, method="trf", x_scale="jac", max_nfev=max_nfev, xtol=1e-10, ftol=1e-10)
        x = res.x
    except (ValueError, np.linalg.LinAlgError):
        x = x0
    yaw, roll, P, dirs = _unpack(x, free)
    new = dict(st, yaw=float(yaw), roll=float(roll), P=np.array(P, dtype=float), dirs=dict(st["dirs"]))
    for j, v in dirs.items():
        new["dirs"][j] = np.array(v) / np.linalg.norm(v)
    return new


def _cost(st, ctx):
    return float(np.sum(_reproj(ctx, _world(st)) ** 2))


def _initial_distance(ctx, rays, s):
    pairs = []
    rays = dict(rays)
    if "l_hip" in rays and "r_hip" in rays:
        q = (ctx["q"][ctx["names"].index("l_hip")] + ctx["q"][ctx["names"].index("r_hip")]) / 2.0
        rays["midhip"] = _ray(ctx["cam"], q)
        pairs.append(("neck", "midhip", _LEN["torso"]))
    for side in "lr":
        pairs += [(side + "_hip", side + "_knee", _LEN[side + "_hip"]),
                  (side + "_knee", side + "_ankle", _LEN[side + "_knee"]),
                  (side + "_shoulder", side + "_elbow", _LEN[side + "_shoulder"])]
    ds = []
    for a, b, L in pairs:
        if a in rays and b in rays:
            c = float(np.clip(rays[a][1] @ rays[b][1], -1, 1))
            th = math.acos(c)
            if th > 1e-9:
                ds.append(L * s / (2 * math.sin(th / 2)))
    if not ds:              # only the shoulders: their half-width from the neck
        for k in ("l_shoulder", "r_shoulder"):
            if k in rays:
                th = math.acos(float(np.clip(rays[k][1] @ rays["neck"][1], -1, 1)))
                if th > 1e-9:
                    ds.append(float(np.linalg.norm(_REST[k] - _REST["neck"])) * s / (2 * math.sin(th / 2)))
    if not ds:
        return None
    return float(np.percentile(ds, 20)) if len(ds) >= 3 else float(min(ds))


_TOPS = ("l_shoulder", "r_shoulder", "l_hip", "r_hip")


def _limb_options(st, ctx, rays, free, top, keep=None):
    """The readings of one limb (its upper and lower segment), each placed from the limb's (already
    placed) root joint: the far joint on its ray at the bone's length, toward or away. Returns
    [{"pen": the whole figure's plausibility with this limb so, "toward": {seg: bool}, "dirs": {seg: d}}].
    keep: {segment: toward} restricts a segment that has two readings to one of them."""
    cam, s = ctx["cam"], ctx["s"]
    R0 = _R0(st["yaw"], st["roll"])
    low = _PARENT_INV[top]
    Xs = _world(st)
    A = Xs[_IDX[_SEG_JOINTS[top][0]]]
    hp = _head_px(cam, Xs, s)
    n = max(1, len(ctx["names"]))
    far = free[top]
    o, u = rays[far]
    out = []
    sols, ok1 = _sphere_ray(o, u, A, _reach(top, far) * s, cam.central)
    for _, E in sols:
        tw1 = bool(float((E - A) @ u) < 0)
        if keep and top in keep and len(sols) == 2 and tw1 != keep[top]:
            continue
        d1 = R0.T @ (E - A)
        d1 = d1 / np.linalg.norm(d1)
        off1 = 0.0 if ok1 else _px_off(cam, E, ctx, far) / hp
        lows = [(None, None, 0.0)]
        if low in free:
            o2, u2 = rays[free[low]]
            sols2, ok2 = _sphere_ray(o2, u2, E, _LEN[low] * s, cam.central)
            lows = []
            for _, E2 in sols2:
                tw2 = bool(float((E2 - E) @ u2) < 0)
                if keep and low in keep and len(sols2) == 2 and tw2 != keep[low]:
                    continue
                d2 = R0.T @ (E2 - E)
                lows.append((d2 / np.linalg.norm(d2), tw2, 0.0 if ok2 else _px_off(cam, E2, ctx, free[low]) / hp))
        for d2, tw2, off2 in lows:
            trial = dict(st["dirs"])
            trial[top] = d1
            tw = {top: tw1}
            dd = {top: d1}
            if d2 is not None:
                trial[low] = d2
                tw[low] = tw2
                dd[low] = d2
            # a reading that cannot reach its ray pays for the picture it breaks, on the scale of
            # the alternatives' ranking (20 x the mean offset in head heights)
            out.append({"pen": _plausibility(trial)[0], "off": 20.0 * (off1 + off2) / n, "toward": tw, "dirs": dd})
    return out


def _px_off(cam, X, ctx, joint):
    return float(np.linalg.norm(cam.project(X) - ctx["q"][ctx["names"].index(joint)]))


def _solve_limbs(st, ctx, rays, free, keep=None):
    """Each fitted limb at its most plausible reading (or the one `keep` asks for)."""
    for top in _TOPS:
        if top not in free:
            continue
        opts = _limb_options(st, ctx, rays, free, top, keep)
        if opts:
            best = min(opts, key=lambda o: o["pen"] + o["off"])
            st = dict(st, dirs={**st["dirs"], **best["dirs"]})
    return st


def _fit_core(ctx, rays, s, lam0):
    cam = ctx["cam"]
    hips = [k for k in ("l_hip", "r_hip") if k in rays]
    if len(hips) == 2:
        q = (np.asarray(ctx["q"][ctx["names"].index("l_hip")]) + ctx["q"][ctx["names"].index("r_hip")]) / 2
        o, u = _ray(cam, q)
    else:
        o, u = rays[hips[0]]
    P0 = o + lam0 * u
    fwd = cam.forward if hasattr(cam, "forward") else _Z
    face_yaw = math.atan2(-fwd[0], -fwd[2])
    core_names = [k for k in ("neck", "l_shoulder", "r_shoulder", "l_hip", "r_hip") if k in rays]
    cctx = dict(ctx)
    sel = [ctx["names"].index(k) for k in core_names]
    cctx.update(names=core_names, idx=np.array([_IDX[k] for k in core_names]), q=ctx["q"][sel], w=ctx["w"][sel])
    on, un = rays["neck"]
    cands = []
    for dy in (0.0, 90.0, 180.0, 270.0):
        yaw = face_yaw + math.radians(dy)
        R0 = _R0(yaw, 0.0)
        sols, _ = _sphere_ray(on, un, P0, _LEN["torso"] * s, cam.central)
        for _, N in sols:
            d = R0.T @ (N - P0)
            st = {"yaw": yaw, "roll": 0.0, "P": P0.copy(), "dirs": {"torso": d / np.linalg.norm(d)}, "s": s}
            st = _refine(st, cctx, ["torso"], max_nfev=200, core=True)
            c = _cost(st, cctx)
            cands.append((c, _plausibility(st["dirs"])[0], st))
    cmin = min(c for c, _, _ in cands)
    ok = [c for c in cands if c[0] <= cmin * 1.05 + 1e-6 * len(core_names)]
    ok.sort(key=lambda c: (c[1], c[0]))
    return ok[0][2]


def _new_state(cam, obs, conf, s):
    ctx = _context(cam, obs, conf, s)
    rays = {k: _ray(cam, obs[k]) for k in obs}
    free = _free_segments(obs)
    return ctx, rays, free


def _solve(cam, obs, conf, s):
    ctx, rays, free = _new_state(cam, obs, conf, s)
    lam0 = _initial_distance(ctx, rays, s)
    if lam0 is None:
        raise ValueError("figure_from_keypoints: the given joints coincide in the picture; there is no figure to fit")
    st = _fit_core(ctx, rays, s, lam0)
    st = _solve_limbs(st, ctx, rays, free)
    _, D = _effective(st["dirs"])
    st = dict(st, dirs={**{j: D[j] for j in free}, **st["dirs"]})      # e.g. the head: start from the torso's
    st = _refine(st, ctx, [j for j in POSE_JOINTS if j in free])
    return st, ctx, rays, free


# ---------------------------------------------------------------------------------------------------
# fit <-> record
# ---------------------------------------------------------------------------------------------------

def _r6(v):
    return [round(float(a), 6) for a in v]


def _head_px(cam, X, s):
    try:
        return HEAD * s * float(nd.magnification(cam, X[_IDX["nose"]]))
    except Exception:        # noqa: BLE001: a nose the lens cannot differentiate at
        return float("nan")


def _facing(X, eye):
    joints = {k: X[_IDX[k]] for k in JOINTS}
    f = sh.figure_facing(joints)
    if f is None or eye is None:
        return None
    c = float(f @ tf.unit(np.asarray(eye, dtype=float) - X[_IDX["pelvis"]]))
    return "toward the viewer" if c > 0.5 else ("away from the viewer" if c < -0.5 else "side-on")


def _ground_y(X, obs, s):
    ankles = [X[_IDX[k]][1] for k in ("l_ankle", "r_ankle")]
    if any(k in obs for k in ("l_ankle", "r_ankle")):
        return float(min(ankles)) - ANKLE * s, True
    return float(X[_IDX["pelvis"]][1]) - PELVIS * s, False


def _assumed_text(camera_source, cam_rec, fov, s, obs, free, ground_by_ankle):
    a = []
    if camera_source == "assumed":
        a.append(f"camera: assumed, a level pinhole (no pitch, no roll) with a horizontal field of view of "
                 f"{fov:g} degrees and its principal point at the picture centre; the real camera's pitch and "
                 f"field of view are not recoverable from one figure, and they show up as lean and depth")
        if ground_by_ankle:
            a.append("ground: y = 0 is 0.039 x stature below the lower fitted ankle (that foot's sole on the ground)")
        else:
            a.append("ground: no ankle in the picture; the pelvis is placed 0.53 x stature above y = 0")
    else:
        a.append(f"camera: given ({cam_rec['id']!r}), used as is")
    a.append(f"stature: {s:g} scene units; size and distance trade off, so a different stature is the same "
             f"picture nearer or farther")
    a.append("proportions: the body18 rig's (fractions of stature after Drillis & Contini); a real person's "
             "differ, which shows as residual or as false foreshortening")
    a.append("torso: no twist between hips and shoulders (a direction-posed rig cannot express one)")
    if "head" not in free:
        a.append("segment head: no face joints (nose, eyes, ears) given; the head keeps the torso's direction")
    else:
        a.append("segment head: its turn about its own axis follows the torso (a direction-posed rig has no separate head turn)")
    for side, word in (("l", "left"), ("r", "right")):
        for top, mid, end, limb, upper, lower in ((side + "_shoulder", side + "_elbow", side + "_wrist", "arm",
                                                   "upper arm", "forearm"),
                                                  (side + "_hip", side + "_knee", side + "_ankle", "leg",
                                                   "thigh", "shin")):
            low = _PARENT_INV[top]
            if top not in free:
                rest = "along the torso, as at rest" if limb == "arm" else "straight down in the figure's frame, as at rest"
                a.append(f"segment {top}: no {mid} or {end} in the picture; the {word} {upper} is not fitted and "
                         f"hangs {rest}")
                a.append(f"segment {low}: no {mid} or {end} in the picture; the {word} {lower} is not fitted and "
                         f"continues the {upper}")
            elif free[top] == end:
                a.append(f"segment {low}: no {mid} in the picture; the {word} {limb} is taken as straight, and "
                         f"{end} fixes the {upper}")
            elif low not in free:
                a.append(f"segment {low}: no {end} in the picture; the {word} {lower} is not fitted and continues "
                         f"the {upper} (a straight {'elbow' if limb == 'arm' else 'knee'})")
    for k in ("l_shoulder", "r_shoulder", "l_hip", "r_hip"):
        if k not in obs:
            a.append(f"joint {k}: not in the picture; placed by the rig from the {'torso' if 'shoulder' in k else 'pelvis'}")
    a.append("depth: each fitted segment's tilt toward or away from the camera is chosen by anatomical "
             "plausibility; see segments[...]['ambiguous'], flip() and alternatives()")
    a.append("occlusion: not modelled; a hidden joint the detector guessed is fitted like a seen one")
    return a


def _make_fit(st, ctx, free, obs_in, size, conf_in, cam_rec, camera_source, fov, node_id, flipped=()):
    cam, s = ctx["cam"], ctx["s"]
    X = _world(st)
    R0 = _R0(st["yaw"], st["roll"])
    gy, by_ankle = _ground_y(X, obs_in, s)
    P = X[_IDX["pelvis"]]
    shift = np.zeros(3)
    if camera_source == "assumed":
        shift = -np.array([P[0], gy, P[2]])
        eye = cam.c + shift
        cam_rec = sr.camera("assumed", eye=_r6(eye), target=_r6(eye + cam.forward), fov=fov,
                            w=cam_rec["image"]["w"], h=cam_rec["image"]["h"])
        cam = sp.build_camera(cam_rec, {"dim": 3})
        st = dict(st, P=st["P"] + shift)
        ctx = dict(ctx, cam=cam)
        X = X + shift
        gy = 0.0
        P = X[_IDX["pelvis"]]
    G = np.array([P[0], gy, P[2]])
    root = R0.T @ (P - G)
    pose = {j: _r6(st["dirs"][j]) for j in POSE_JOINTS if j in free}
    shape = sr.figure(stature=s, pose=pose, root=_r6(root))
    node = sr.node(node_id, shape=shape, translate=_r6(G),
                   rotate=sr.euler(yaw=round(math.degrees(st["yaw"]), 6), pitch=0, roll=round(math.degrees(st["roll"]), 6)))
    scene = sr.scene(dim=3, id=f"lift:{node_id}", nodes=[node], cameras=[cam_rec])
    # the figure as the RECORD draws it (rounded numbers), so that residual matches sp.project
    rec_st = _state_from_node(node, s)
    Xr = _world(rec_st)
    q = cam.project(Xr[ctx["idx"]])
    hp = _head_px(cam, Xr, s)
    offs = np.linalg.norm(q - ctx["q"], axis=1) / hp
    joints_off = {k: round(float(v), 6) for k, v in zip(ctx["names"], offs)}
    total, own = _plausibility(st["dirs"])
    _, D = _effective(st["dirs"])
    segs, toward_of, other_of = {}, {}, {}
    for j in POSE_JOINTS:
        a, e = _SEG_JOINTS[j]
        far = free.get(j, e)
        A = Xr[_IDX[a]]
        Ep, toward = _other(cam, A, Xr[_IDX[far]])
        toward_of[j] = toward
        if j in free and j != "head" and Ep is not None:
            od = R0.T @ (Ep - A)
            od = od / np.linalg.norm(od)
            if _angle(od, D[j]) > 1e-3:
                other_of[j] = od
    rays = {k: _ray(cam, ctx["q"][i]) for i, k in enumerate(ctx["names"])}
    for j in POSE_JOINTS:
        other, amb, off = None, False, None
        if j in other_of:
            od = other_of[j]
            other = _r6(od)
            # the other reading with what hangs below re-solved from the moved joint (unrefined):
            # how far does it move any given joint in the picture?
            trial = _flip_state(rec_st, ctx, rays, free, [j], toward_of)
            q2 = cam.project(_world(trial)[ctx["idx"]])
            off = float(np.max(np.linalg.norm(q2 - ctx["q"], axis=1) / hp - offs))
            _, D2 = _effective(dict(st["dirs"], **{j: od}))
            amb = bool(_angle(od, D[j]) > AMBIG_DEG and _seg_penalty(j, D2) <= AMBIG_PENALTY and off <= AMBIG_OFF)
        segs[j] = {"direction": _r6(D[j]), "toward": bool(toward_of[j]), "other": other, "ambiguous": amb,
                   "other_off_heads": None if off is None else round(max(0.0, off), 6),
                   "fitted": j in free, "plausibility": round(own[j], 6)}
    assumed = _assumed_text(camera_source, cam_rec, fov, s, obs_in, free, by_ankle)
    return {
        "scene": scene, "node": node, "camera": cam_rec,
        "residual": {"mean_off_heads": round(float(np.mean(offs)), 6), "max_off_heads": round(float(np.max(offs)), 6),
                     "joints": joints_off, "head_px": round(float(hp), 6)},
        "segments": segs, "facing": _facing(Xr, cam.c if cam.central else None),
        "assumed": assumed, "used": list(ctx["names"]), "missing": [k for k in JOINTS if k not in obs_in],
        "plausibility": round(total, 6), "flipped": list(flipped),
        "keypoints": {k: [float(v[0]), float(v[1])] for k, v in obs_in.items()},
        "size": [size[0], size[1]], "confidence": None if conf_in is None else dict(conf_in),
        "camera_source": camera_source, "fov": fov,
    }


def _state_from_node(node, s):
    t = node["transform"]
    e = t["rotate"]["euler"]
    yaw, roll = math.radians(e.get("yaw", 0.0)), math.radians(e.get("roll", 0.0))
    R0 = _R0(yaw, roll)
    shape = node["shape"]
    P = np.asarray(t["translate"], dtype=float) + R0 @ np.asarray(shape["root"], dtype=float)
    dirs = {j: np.asarray(v, dtype=float) / np.linalg.norm(v) for j, v in (shape.get("pose") or {}).items()}
    return {"yaw": yaw, "roll": roll, "P": P, "dirs": dirs, "s": float(shape["stature"])}


def _from_fit(fit):
    s = float(fit["node"]["shape"]["stature"])
    cam = sp.build_camera(fit["camera"], {"dim": 3})
    obs = {k: np.asarray(v, dtype=float) for k, v in fit["keypoints"].items()}
    ctx, rays, free = _new_state(cam, obs, fit.get("confidence"), s)
    st = _state_from_node(fit["node"], s)
    return st, ctx, rays, free, obs


def _rebuild(fit, st, ctx, free, obs, flipped):
    return _make_fit(st, ctx, free, obs, fit["size"], fit.get("confidence"), fit["camera"], fit["camera_source"],
                     fit.get("fov", 50.0), fit["node"]["id"], flipped)


# ---------------------------------------------------------------------------------------------------
# public
# ---------------------------------------------------------------------------------------------------

def figure_from_keypoints(keypoints, size, camera=None, stature=1.75, fov=50.0, node_id="figure", confidence=None):
    """2D BODY-18 keypoints -> a posed body18 figure in a crane-scene/1 scene. See the module docstring."""
    obs = _check_keypoints(keypoints)
    try:
        W, H = float(size[0]), float(size[1])
    except (TypeError, ValueError, IndexError):
        raise ValueError(f"size must be (w, h) in pixels, got {size!r}") from None
    if not (W > 0 and H > 0):
        raise ValueError(f"size must be positive, got {size!r}")
    s = float(stature)
    if not (s > 0):
        raise ValueError(f"stature must be positive, got {stature!r}")
    w_i = int(W) if W.is_integer() else W
    h_i = int(H) if H.is_integer() else H
    if camera is None:
        if not (0 < float(fov) < 180):
            raise ValueError(f"fov must be between 0 and 180 degrees (a pinhole), got {fov!r}")
        cam_rec = sr.camera("assumed", eye=[0.0, 0.0, 0.0], target=[0.0, 0.0, -1.0], fov=float(fov), w=w_i, h=h_i)
        source = "assumed"
    else:
        if not isinstance(camera, dict):
            raise ValueError("camera must be a crane-scene/1 camera record (sr.camera(...)) or None")
        img = camera.get("image") or {}
        if img.get("w") is None or float(img["w"]) != W or float(img.get("h", -1)) != H:
            raise ValueError(f"camera {camera.get('id')!r} has image {img or None}; it must be w={w_i}, h={h_i} "
                             f"(the picture the keypoints are in)")
        probs = sr.validate(sr.scene(dim=3, nodes=[], cameras=[camera]))
        if probs:
            raise ValueError(f"camera record is not valid: {probs}")
        cam_rec = camera
        source = "given"
    cam = sp.build_camera(cam_rec, {"dim": 3})
    if cam.dim_out != 2:
        raise ValueError("the camera must make a 2D picture")
    conf = None if confidence is None else {k: float(v) for k, v in confidence.items()}
    st, ctx, rays, free = _solve(cam, obs, conf, s)
    return _make_fit(st, ctx, free, obs, (w_i, h_i), conf, cam_rec, source, float(fov), node_id)


def _flippable(fit):
    return [j for j in POSE_JOINTS if fit["segments"][j]["other"] is not None]


def _mean_off(st, ctx):
    X = _world(st)
    q = ctx["cam"].project(X[ctx["idx"]])
    return float(np.mean(np.linalg.norm(q - ctx["q"], axis=1))) / _head_px(ctx["cam"], X, ctx["s"])


def _settle(st, ctx, free, ref_off, tol=0.002):
    """Refine a re-solved state only when its picture moved: noise-free flips keep it exactly."""
    if _mean_off(st, ctx) <= ref_off + tol:
        return st
    return _refine(st, ctx, [k for k in POSE_JOINTS if k in free], max_nfev=150)


def _towards(fit):
    return {j: fit["segments"][j]["toward"] for j in POSE_JOINTS}


def _flip_state(st, ctx, rays, free, segments, toward):
    """The state with each named segment's far end moved along its own ray to the other reading, and
    the limbs below re-solved from the moved joints, each keeping its reading in `toward`."""
    keep = {j: toward[j] for j in POSE_JOINTS if j in free}
    R0 = _R0(st["yaw"], st["roll"])
    for j in [k for k in POSE_JOINTS if k in segments]:
        X = _world(st)
        a = _SEG_JOINTS[j][0]
        A, E = X[_IDX[a]], X[_IDX[free[j]]]
        Ep, tw = _other(ctx["cam"], A, E)
        if Ep is None:
            continue
        d = R0.T @ (Ep - A)
        st = dict(st, dirs={**st["dirs"], j: d / np.linalg.norm(d)})
        keep[j] = not tw
    # what hangs below is re-solved from the moved joints, each segment keeping its own reading
    return _solve_limbs(st, ctx, rays, free, keep=keep)


def flip(fit, segments):
    """A new fit with the named segments read the other way in depth. See the module docstring."""
    if isinstance(segments, str):
        segments = [segments]
    segments = list(segments)
    can = _flippable(fit)
    bad = [j for j in segments if j not in can]
    if bad or not segments:
        raise ValueError(f"cannot flip {bad or segments}: the flippable segments of this fit are "
                         f"{', '.join(can) or 'none'} (pose joints: {', '.join(POSE_JOINTS)}; a segment is flippable "
                         f"when it was fitted, is not the head, and does not lie in the picture plane)")
    st, ctx, rays, free, obs = _from_fit(fit)
    ref = _mean_off(st, ctx)
    before = _flip_state(st, ctx, rays, free, segments, _towards(fit))
    after = _settle(before, ctx, free, ref)
    flipped = list(fit.get("flipped", [])) + segments
    out = _rebuild(fit, after, ctx, free, obs, flipped)
    # refinement can slide a flipped segment back through the picture plane; then keep the
    # re-solved reading unrefined (the closest the flipped reading comes to the picture without it)
    if after is not before and any(out["segments"][j]["toward"] == fit["segments"][j]["toward"] for j in segments):
        out2 = _rebuild(fit, before, ctx, free, obs, flipped)
        if all(out2["segments"][j]["toward"] != fit["segments"][j]["toward"] for j in segments):
            out = out2
    return out


def _same(f1, f2, deg=3.0):
    for j in POSE_JOINTS:
        if _angle(f1["segments"][j]["direction"], f2["segments"][j]["direction"]) > deg:
            return False
    e1, e2 = f1["node"]["transform"]["rotate"]["euler"], f2["node"]["transform"]["rotate"]["euler"]
    return abs((e1["yaw"] - e2["yaw"] + 180) % 360 - 180) < deg and abs(e1["roll"] - e2["roll"]) < deg


def _candidates(fit):
    """Every reading of the fit's limbs (each limb: upper x lower, toward / away), on the fit's own
    torso and on its flipped torso, scored for plausibility without refinement: the plausibility is
    a sum over limbs, so each limb is enumerated once and the combinations are added up.
    [(score, flipped, state)], best first; flipped lists the segments read differently from fit."""
    import itertools
    st, ctx, rays, free, obs = _from_fit(fit)
    # every fitted segment's reading (also one lying in the picture plane, whose two readings nearly
    # coincide): two candidates that differ anywhere must not share a key
    tw0 = {j: fit["segments"][j]["toward"] for j in POSE_JOINTS if fit["segments"][j]["fitted"] and j != "head"}
    ref = _mean_off(st, ctx)
    bases = [(st, [], 0.0)]
    if fit["segments"]["torso"]["other"] is not None:
        tb = _settle(_flip_state(st, ctx, rays, free, ["torso"], _towards(fit)), ctx, free, ref)
        X = _world(tb)
        _, tw = _other(ctx["cam"], X[_IDX["pelvis"]], X[_IDX["neck"]])
        if tw != tw0["torso"]:
            bases.append((tb, ["torso"], max(0.0, _mean_off(tb, ctx) - ref)))
    out = []
    for base, bflip, extra in bases:
        pen_ref = _plausibility(base["dirs"])[0]
        tops = [t for t in _TOPS if t in free]
        opts = [_limb_options(base, ctx, rays, free, t) or [None] for t in tops]
        for combo in itertools.product(*opts):
            pen = pen_ref + sum(o["pen"] - pen_ref + o["off"] for o in combo if o is not None)
            dirs = dict(base["dirs"])
            flipped = list(bflip)
            for o in combo:
                if o is None:
                    continue
                dirs.update(o["dirs"])
                flipped += [j for j, t in o["toward"].items() if j in tw0 and t != tw0[j]]
            out.append((pen + 20.0 * extra, [j for j in POSE_JOINTS if j in flipped], dict(base, dirs=dirs)))
    out.sort(key=lambda c: (round(c[0], 3), len(c[1])))
    return out, ctx, free, obs, ref


def alternatives(fit, limit=8):
    """[fit, ...]: the given fit, then the other depth readings, most plausible first. See the
    module docstring."""
    limit = max(1, int(limit))
    base = dict(fit, flipped=list(fit.get("flipped", [])))
    cands, ctx, free, obs, ref = _candidates(fit)
    out, seen = [], set()
    for score, flipped, st in cands:
        if len(out) >= limit - 1:
            break
        key = tuple(flipped)
        if not flipped or key in seen:
            continue
        seen.add(key)
        st = _settle(st, ctx, free, ref)
        f = _rebuild(fit, st, ctx, free, obs, list(fit.get("flipped", [])) + flipped)
        if _same(f, fit) or any(_same(f, g) for g in out):
            continue
        out.append(f)
    r0 = fit["residual"]["mean_off_heads"]
    out.sort(key=lambda f: (round(f["plausibility"] + 20.0 * max(0.0, f["residual"]["mean_off_heads"] - r0), 3),
                            len(f["flipped"])))
    return [base] + out
