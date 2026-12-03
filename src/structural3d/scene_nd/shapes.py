"""scene_nd.shapes: the simple shapes as points and edges in their own frame, and a jointed figure.

Structure only: enough geometry to say where a thing is, how big it is and which way it faces.
Nothing here draws, and nothing here knows about cameras except ellipsoid_outline(), which needs
the eye to say which points of a round thing are on its edge as seen from there.

Every shape function returns plain arrays in the shape's own frame; the caller applies the pose.
"""

import numpy as np

from . import transform as tf

__all__ = ["box", "box_face", "plane", "ellipsoid_wire", "ellipsoid_outline", "capsule_ends",
           "hull2d", "clip_convex_to_rect", "polygon_area", "body18", "BODY18_JOINTS", "BODY18_BONES",
           "BODY18_REST", "BODY18_POSE_JOINTS", "figure_facing", "figure_volumes", "figure_visibility",
           "hidden_behind"]


# ---------- boxes, planes, ellipsoids ----------

def _anchor_shift(extent, anchor, up_axis, up_sign):
    """The offset that puts a shape of half-extent `extent` on the origin: nothing for centre, half
    its height along up for base."""
    shift = np.zeros(len(extent))
    if anchor == "base":
        shift[up_axis] = up_sign * extent[up_axis]
    elif anchor not in ("centre", "center", None):
        raise ValueError(f"anchor must be 'centre' or 'base', got {anchor!r}")
    return shift


def box(size, anchor="centre", up_axis=1, up_sign=1):
    """A rectangular box of n-space: {"points": (2**n, n) corners, "edges": (n * 2**(n-1), 2) index
    pairs, "centre": (n,)}. Corner k has bit i of k set when it is on the high side of axis i.
    For n = 4 this is the tesseract (16 corners, 32 edges)."""
    size = np.asarray(size, dtype=float)
    if size.ndim != 1 or len(size) < 1 or np.any(~(size > 0)):
        raise ValueError(f"a box needs one positive size per axis, got {size.tolist()}")
    n = len(size)
    half = size / 2.0
    shift = _anchor_shift(half, anchor, up_axis, up_sign)
    k = np.arange(2 ** n)
    bits = (k[:, None] >> np.arange(n)[None, :]) & 1
    pts = (2.0 * bits - 1.0) * half + shift
    edges = [(a, a | (1 << i)) for a in range(2 ** n) for i in range(n) if not a & (1 << i)]
    return {"points": pts, "edges": np.array(edges, dtype=int), "centre": shift}


def box_face(size, axis, sign, anchor="centre", up_axis=1, up_sign=1):
    """One face of a 3D box as a flat chart: (origin, eu, ev) with the face = origin + u * eu + v * ev,
    u and v in length units from the face's centre, eu x ev pointing OUT of the box."""
    size = np.asarray(size, dtype=float)
    if len(size) != 3:
        raise ValueError("a box has flat 2D faces only in 3D")
    half = size / 2.0
    shift = _anchor_shift(half, anchor, up_axis, up_sign)
    a = int(axis)
    b, c = (a + 1) % 3, (a + 2) % 3            # (a, b, c) is a cyclic, right-handed order
    origin = shift.copy()
    origin[a] += sign * half[a]
    eu, ev = np.zeros(3), np.zeros(3)
    eu[b] = 1.0
    ev[c] = 1.0
    if sign < 0:                               # keep eu x ev pointing outward
        eu, ev = ev, eu
    return origin, eu, ev


def plane(size, axes=(0, 1), n=3):
    """A flat w x h rectangle in the plane of two axes, centred on the origin: {"points": (4, n)
    corners in order round the edge, "edges": (4, 2), "origin", "eu", "ev"} with the rectangle =
    origin + u * eu + v * ev for u in [-w/2, w/2], v in [-h/2, h/2]."""
    w, h = (float(v) for v in size)
    i, j = (int(a) for a in axes)
    if not (w > 0 and h > 0):
        raise ValueError(f"a plane needs a positive width and height, got {size!r}")
    if i == j or not (0 <= i < n and 0 <= j < n):
        raise ValueError(f"a plane lies in two different axes of {n}-space, got {axes!r}")
    eu, ev = np.zeros(n), np.zeros(n)
    eu[i], ev[j] = 1.0, 1.0
    pts = np.array([-w / 2 * eu - h / 2 * ev, w / 2 * eu - h / 2 * ev, w / 2 * eu + h / 2 * ev, -w / 2 * eu + h / 2 * ev])
    return {"points": pts, "edges": np.array([[0, 1], [1, 2], [2, 3], [3, 0]]), "origin": np.zeros(n), "eu": eu, "ev": ev}


def ellipsoid_wire(radii, m=48, anchor="centre", up_axis=1, up_sign=1):
    """The ellipsoid's sections by its coordinate planes: a list of closed loops, each (m + 1, n),
    one per pair of axes. Three ellipses in 3D; they show how a round thing is turned."""
    radii = np.asarray(radii, dtype=float)
    if radii.ndim != 1 or np.any(~(radii > 0)):
        raise ValueError(f"an ellipsoid needs one positive radius per axis, got {radii.tolist()}")
    n = len(radii)
    shift = _anchor_shift(radii, anchor, up_axis, up_sign)
    t = np.linspace(0.0, 2.0 * np.pi, m + 1)
    loops = []
    for i in range(n):
        for j in range(i + 1, n):
            P = np.zeros((m + 1, n))
            P[:, i] = radii[i] * np.cos(t)
            P[:, j] = radii[j] * np.sin(t)
            loops.append(P + shift)
    return loops


def ellipsoid_outline(A, t, eye=None, direction=None, m=96):
    """The points of an ellipsoid that lie on its edge as seen from `eye` (a central camera) or along
    `direction` (a parallel one), in 3D: an (m, 3) closed loop in world coordinates, or None when
    the eye is inside it. The ellipsoid is the unit sphere moved by X = A s + t (A = pose's linear
    part times diag(radii)). An affine map keeps tangency, so the rim is found on the sphere, where
    it is a circle, and mapped."""
    A = np.asarray(A, dtype=float)
    t = np.asarray(t, dtype=float)
    if A.shape != (3, 3):
        raise ValueError("ellipsoid_outline() is the 3D form")
    Ai = np.linalg.inv(A)
    phi = np.linspace(0.0, 2.0 * np.pi, m, endpoint=False)
    if eye is not None:
        e = Ai @ (np.asarray(eye, dtype=float) - t)
        d2 = float(e @ e)
        if d2 <= 1.0 + 1e-12:
            return None
        axis = e / np.sqrt(d2)
        centre = e / d2
        rho = np.sqrt(1.0 - 1.0 / d2)
    else:
        d = Ai @ np.asarray(direction, dtype=float)
        axis = d / np.linalg.norm(d)
        centre = np.zeros(3)
        rho = 1.0
    k = int(np.argmin(np.abs(axis)))
    b1 = np.eye(3)[k] - axis[k] * axis
    b1 = b1 / np.linalg.norm(b1)
    b2 = np.cross(axis, b1)
    s = centre + rho * (np.cos(phi)[:, None] * b1 + np.sin(phi)[:, None] * b2)
    return s @ A.T + t


def capsule_ends(a, b, radius):
    """The two end balls of a capsule as (centre, radius) pairs; its picture is the hull of theirs."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if not (radius > 0):
        raise ValueError(f"a capsule needs a positive radius, got {radius!r}")
    return [(a, float(radius)), (b, float(radius))]


# ---------- flat helpers for footprints ----------

def hull2d(P):
    """The convex hull of 2D points, as an (h, 2) array of its corners in order round the edge
    (Andrew's monotone chain). Fewer than three distinct points come back as they are."""
    P = np.asarray(P, dtype=float).reshape(-1, 2)
    P = P[np.all(np.isfinite(P), axis=1)]
    if len(P) == 0:
        return P
    P = np.unique(P, axis=0)
    if len(P) < 3:
        return P
    pts = P[np.lexsort((P[:, 1], P[:, 0]))]

    def half(points):
        out = []
        for p in points:
            while len(out) >= 2 and ((out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                                     - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(p)
        return out

    lower = half(pts)
    upper = half(pts[::-1])
    return np.array(lower[:-1] + upper[:-1])


def polygon_area(poly):
    """The (unsigned) area of a simple polygon given as (m, 2) corners."""
    poly = np.asarray(poly, dtype=float).reshape(-1, 2)
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return float(abs(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1))) / 2.0)


def clip_convex_to_rect(poly, x0, y0, x1, y1):
    """A convex polygon cut to the rectangle [x0, x1] x [y0, y1] (Sutherland-Hodgman): an (m, 2)
    array, empty when nothing is left."""
    out = [tuple(p) for p in np.asarray(poly, dtype=float).reshape(-1, 2)]

    def cut(pts, inside, cross):
        res = []
        for k in range(len(pts)):
            a, b = pts[k - 1], pts[k]
            ia, ib = inside(a), inside(b)
            if ia and ib:
                res.append(b)
            elif ia and not ib:
                res.append(cross(a, b))
            elif not ia and ib:
                res.append(cross(a, b))
                res.append(b)
        return res

    def xcross(v):
        return lambda a, b: (v, a[1] + (b[1] - a[1]) * (v - a[0]) / (b[0] - a[0]))

    def ycross(v):
        return lambda a, b: (a[0] + (b[0] - a[0]) * (v - a[1]) / (b[1] - a[1]), v)

    for inside, cross in ((lambda p: p[0] >= x0, xcross(x0)), (lambda p: p[0] <= x1, xcross(x1)),
                          (lambda p: p[1] >= y0, ycross(y0)), (lambda p: p[1] <= y1, ycross(y1))):
        if not out:
            break
        out = cut(out, inside, cross)
    return np.array(out, dtype=float).reshape(-1, 2)


# ---------- a jointed figure: OpenPose BODY-18 in 3D ----------

BODY18_JOINTS = ("nose", "neck", "r_shoulder", "r_elbow", "r_wrist", "l_shoulder", "l_elbow", "l_wrist",
                 "r_hip", "r_knee", "r_ankle", "l_hip", "l_knee", "l_ankle", "r_eye", "l_eye", "r_ear", "l_ear")
BODY18_BONES = (("neck", "nose"), ("neck", "r_shoulder"), ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"),
                ("neck", "l_shoulder"), ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"),
                ("neck", "r_hip"), ("r_hip", "r_knee"), ("r_knee", "r_ankle"),
                ("neck", "l_hip"), ("l_hip", "l_knee"), ("l_knee", "l_ankle"),
                ("nose", "r_eye"), ("r_eye", "r_ear"), ("nose", "l_eye"), ("l_eye", "l_ear"))
# The figure at rest, as fractions of its stature: standing, arms hanging, in a right-handed frame
# with y up, facing +z; its own LEFT is +x. Heights and segment lengths are the usual anthropometric
# fractions (after Drillis & Contini 1966, as tabulated in Winter, "Biomechanics and Motor Control of
# Human Movement"; checked against reproductions of that table, ten of ten values to 0.002 of stature;
# the original report was not consulted): ankle 0.039, knee
# 0.285, hip 0.530, shoulder 0.818 of stature high; upper arm 0.186, forearm 0.146.
#
# WIDTHS ARE JOINT CENTRES, AND THAT WAS MEASURED. The first version
# had the shoulders 0.259 and the hips 0.180 of stature apart: those are the table's outer-body
# breadths, not the distances between joints. OpenPose reads the shoulders of a rendered man 0.69 of
# his torso length apart and his hips 0.49 (five frontal renders); this figure had 0.90 and 0.63. The
# consequence was not cosmetic: laid out for MOSS-Image, the wide figure's head box was too small for
# its shoulders, and from the front the model drew the head two head-heights above its box on both
# seeds tried (2 of 18 joints within half a head of the plan), while the same pose with the widths
# below landed 17 of 18 on both seeds. So: shoulder joints 0.200 of stature apart, hip joints 0.140
# (OpenPose's hip points sit wider than the anatomical joint centres, about 0.10; this figure
# follows the keypoint convention it is named for).
# The face points follow priv/doc-extraction/skeleton.py's 2D proportions so that the projection of
# this figure passes that module's own warnings: head 0.13 of stature, nose 0.70 of a head below the
# crown, pupils 0.27 of a head apart.
SHOULDER_HALF, HIP_HALF = 0.100, 0.070
BODY18_REST = {
    "pelvis": (0.0, 0.530, 0.0),
    "neck": (0.0, 0.818, 0.0),
    "nose": (0.0, 0.909, 0.060),
    "l_eye": (0.0176, 0.936, 0.045), "r_eye": (-0.0176, 0.936, 0.045),
    "l_ear": (0.043, 0.930, -0.005), "r_ear": (-0.043, 0.930, -0.005),
    "l_shoulder": (SHOULDER_HALF, 0.818, 0.0), "r_shoulder": (-SHOULDER_HALF, 0.818, 0.0),
    "l_elbow": (SHOULDER_HALF, 0.632, 0.0), "r_elbow": (-SHOULDER_HALF, 0.632, 0.0),
    "l_wrist": (SHOULDER_HALF, 0.486, 0.0), "r_wrist": (-SHOULDER_HALF, 0.486, 0.0),
    "l_hip": (HIP_HALF, 0.530, 0.0), "r_hip": (-HIP_HALF, 0.530, 0.0),
    "l_knee": (HIP_HALF, 0.285, 0.0), "r_knee": (-HIP_HALF, 0.285, 0.0),
    "l_ankle": (HIP_HALF, 0.039, 0.0), "r_ankle": (-HIP_HALF, 0.039, 0.0),
}
# what each pose joint turns: (pivot, the joints that move with it, the pose joints below it, the
# rest direction of its segment: the one a plain direction vector in a pose replaces)
_RIG = {
    "torso": ("pelvis", ("neck", "nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder",
                         "l_elbow", "r_elbow", "l_wrist", "r_wrist"),
              ("head", "l_shoulder", "r_shoulder"), (0.0, 1.0, 0.0)),
    "head": ("neck", ("nose", "l_eye", "r_eye", "l_ear", "r_ear"), (), (0.0, 1.0, 0.0)),
    "l_shoulder": ("l_shoulder", ("l_elbow", "l_wrist"), ("l_elbow",), (0.0, -1.0, 0.0)),
    "r_shoulder": ("r_shoulder", ("r_elbow", "r_wrist"), ("r_elbow",), (0.0, -1.0, 0.0)),
    "l_elbow": ("l_elbow", ("l_wrist",), (), (0.0, -1.0, 0.0)),
    "r_elbow": ("r_elbow", ("r_wrist",), (), (0.0, -1.0, 0.0)),
    "l_hip": ("l_hip", ("l_knee", "l_ankle"), ("l_knee",), (0.0, -1.0, 0.0)),
    "r_hip": ("r_hip", ("r_knee", "r_ankle"), ("r_knee",), (0.0, -1.0, 0.0)),
    "l_knee": ("l_knee", ("l_ankle",), (), (0.0, -1.0, 0.0)),
    "r_knee": ("r_knee", ("r_ankle",), (), (0.0, -1.0, 0.0)),
}
BODY18_POSE_JOINTS = tuple(_RIG)

# ---------- one figure, another build: proportions ----------
#
# BODY18_REST is ONE body (the table's average adult). A drawn or photographed person is another:
# OpenPose reads of MOSS's men have upper arms 0.55 of the torso where this figure has 0.65
# (measured), and a fit that cannot change a bone's length can only explain a short arm
# as an arm pointing at the viewer. `proportions` scales the rest figure measure by measure:
#     torso      pelvis to neck                      head       the head's size (neck to face points)
#     shoulders  shoulder joint to shoulder joint    hips       hip joint to hip joint
#     upper_arm, forearm, thigh, shin                the bone's length, both sides alike
# Each is a factor on that measure of the average figure (1.0 = unchanged; a missing key is 1.0).
# The feet stay on the origin: the pelvis stands 0.039 + shin + thigh above it. `stature` keeps its
# meaning as the SCALE (the height of the average-built figure at this scale): a figure with longer
# legs is taller than its `stature`; body18_height() says how tall.
BODY18_PROPORTIONS = ("torso", "head", "shoulders", "hips", "upper_arm", "forearm", "thigh", "shin")


def _proportions(proportions):
    """{measure: factor} checked and completed (every key of BODY18_PROPORTIONS present)."""
    if proportions is None:
        return None
    if not isinstance(proportions, dict):
        raise ValueError(f"proportions must be an object {{measure: factor}}; the measures are "
                         f"{', '.join(BODY18_PROPORTIONS)}")
    unknown = sorted(k for k in proportions if k not in BODY18_PROPORTIONS)
    if unknown:
        raise ValueError(f"unknown proportion(s) {unknown}; the measures are {', '.join(BODY18_PROPORTIONS)}")
    out = {}
    for k in BODY18_PROPORTIONS:
        v = proportions.get(k, 1.0)
        try:
            v = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"proportions[{k!r}] must be a positive number, got {proportions.get(k)!r}") from None
        if not (np.isfinite(v) and v > 0):
            raise ValueError(f"proportions[{k!r}] must be a positive finite number, got {v!r}")
        out[k] = v
    if all(v == 1.0 for v in out.values()):
        return None
    return out


def body18_rest(proportions=None):
    """The rest figure as fractions of its stature, {joint or "pelvis": (3,) array}, for a build
    (see BODY18_PROPORTIONS; None = BODY18_REST itself). Bone directions at rest never change:
    limbs hang straight down, the torso stands straight up."""
    pr = _proportions(proportions)
    R = {k: np.array(v, dtype=float) for k, v in BODY18_REST.items()}
    if pr is None:
        return R
    out = {}
    pelvis = np.array([0.0, R["l_ankle"][1] + pr["shin"] * (R["l_knee"][1] - R["l_ankle"][1])
                       + pr["thigh"] * (R["l_hip"][1] - R["l_knee"][1]), 0.0])
    out["pelvis"] = pelvis
    neck = pelvis + pr["torso"] * (R["neck"] - R["pelvis"])
    out["neck"] = neck
    for k in ("nose", "l_eye", "r_eye", "l_ear", "r_ear"):
        out[k] = neck + pr["head"] * (R[k] - R["neck"])
    for side in "lr":
        sh_ = neck + pr["shoulders"] * (R[side + "_shoulder"] - R["neck"])
        el = sh_ + pr["upper_arm"] * (R[side + "_elbow"] - R[side + "_shoulder"])
        out[side + "_shoulder"], out[side + "_elbow"] = sh_, el
        out[side + "_wrist"] = el + pr["forearm"] * (R[side + "_wrist"] - R[side + "_elbow"])
        hp = pelvis + pr["hips"] * (R[side + "_hip"] - R["pelvis"])
        kn = hp + pr["thigh"] * (R[side + "_knee"] - R[side + "_hip"])
        out[side + "_hip"], out[side + "_knee"] = hp, kn
        out[side + "_ankle"] = kn + pr["shin"] * (R[side + "_ankle"] - R[side + "_knee"])
    return out


def body18_height(stature=1.75, proportions=None):
    """How tall the figure of this build stands (sole to crown), in the units of `stature`. The
    average build gives `stature` itself; the crown is 0.30 of a head above the nose's height at rest
    (the head is 0.13 of the stature, the nose 0.70 of a head below the crown)."""
    rest = body18_rest(proportions)
    pr = _proportions(proportions) or {}
    crown = rest["nose"][1] + pr.get("head", 1.0) * (1.0 - BODY18_REST["nose"][1])
    return float(stature) * float(crown)
_RIG_ORDER = ("torso", "head", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_hip", "r_hip", "l_knee", "r_knee")
_RIG_PARENT = {"head": "torso", "l_shoulder": "torso", "r_shoulder": "torso", "l_elbow": "l_shoulder",
               "r_elbow": "r_shoulder", "l_knee": "l_hip", "r_knee": "r_hip"}


def body18(stature=1.75, pose=None, root=None, proportions=None):
    """A figure `stature` tall, standing with its feet on the origin (y up, facing +z, its own left
    toward +x), turned at its joints: {"joints": {name: (3,)}, "bones": [(a, b), ...], "pelvis": (3,)}.

    pose maps a joint to how its segment is turned:
      * a 3 x 3 rotation matrix: a turn RELATIVE to the segment above it (the torso relative to the
        figure), about the joint. A bent elbow is a turn of "l_elbow"; it travels with the arm.
      * a direction (3 numbers): where that segment POINTS in the figure's own frame, whatever the
        segments above it do. "l_shoulder": [1, 0, 0] is the left upper arm held straight out to the
        figure's left; "l_elbow": [0, 1, 0] is its forearm pointing up. The turn is the smallest
        one from the segment's rest direction (limbs hang down, the torso and head stand up).
    Pose joints: torso, head, l_shoulder, r_shoulder, l_elbow, r_elbow, l_hip, r_hip, l_knee, r_knee.
    Bone lengths never change, whatever the pose. `root` moves the pelvis (default: 0.53 of the
    stature above the origin), for a figure that sits, kneels or lies.
    proportions {measure: factor} gives the figure another build (BODY18_PROPORTIONS: torso, head,
    shoulders, hips, upper_arm, forearm, thigh, shin; 1.0 = the average figure). `stature` is then
    the scale, not the height: body18_height() gives the height."""
    stature = float(stature)
    if not (stature > 0):
        raise ValueError(f"stature must be positive, got {stature!r}")
    pose = dict(pose or {})
    unknown = sorted(k for k in pose if k not in _RIG)
    if unknown:
        raise ValueError(f"unknown pose joint(s) {unknown}; the joints that turn are {', '.join(_RIG_ORDER)}")
    rest = {k: v * stature for k, v in body18_rest(proportions).items()}
    pos = {k: v.copy() for k, v in rest.items()}
    world = {}                                      # each pose joint's accumulated turn
    for j in _RIG_ORDER:
        parent = _RIG_PARENT.get(j)
        Rp = world[parent] if parent else np.eye(3)
        spec = pose.get(j)
        pivot, moved, _, rest_dir = _RIG[j]
        if spec is None:
            Rj = Rp
        else:
            a = np.asarray(spec, dtype=float)
            if a.shape == (3, 3):
                if not tf.is_rotation(a, tol=1e-6):
                    raise ValueError(f"pose[{j!r}] is a 3 x 3 matrix but not a rotation")
                Rj = Rp @ a
            elif a.shape == (3,):
                if np.linalg.norm(a) == 0:
                    raise ValueError(f"pose[{j!r}] is a direction of zero length")
                Rj = tf.rot_between(np.array(rest_dir), a)
            else:
                raise ValueError(f"pose[{j!r}] must be a 3 x 3 rotation or a direction [x, y, z]")
        world[j] = Rj
        # everything this joint carries is placed from the joint's own (already placed) position
        for name in moved:
            pos[name] = pos[pivot] + Rj @ (rest[name] - rest[pivot])
    if root is not None:
        shift = np.asarray(root, dtype=float) - pos["pelvis"]
        pos = {k: v + shift for k, v in pos.items()}
    joints = {k: pos[k] for k in BODY18_JOINTS}
    return {"joints": joints, "bones": list(BODY18_BONES), "pelvis": pos["pelvis"]}


def figure_facing(joints):
    """The direction a body-18 figure faces, from its shoulders and hips: the unit normal of its
    torso, pointing out of its chest. None when the joints needed are missing or degenerate.
    (Its own left is at l_shoulder and up runs from the hips to the neck; the chest is on the side
    of the torso the nose is on, which also holds for a mirrored figure.)"""
    need = ("l_shoulder", "r_shoulder", "neck")
    if any(k not in joints for k in need):
        return None
    hips = [np.asarray(joints[k], dtype=float) for k in ("l_hip", "r_hip") if k in joints]
    if not hips:
        return None
    left = np.asarray(joints["l_shoulder"], dtype=float) - np.asarray(joints["r_shoulder"], dtype=float)
    up = np.asarray(joints["neck"], dtype=float) - np.mean(hips, axis=0)
    f = np.cross(left, up)
    norm = np.linalg.norm(f)
    if norm < 1e-12:
        return None
    f = f / norm
    # left x up assumes a right-handed body. A mirrored figure (a negative scale) is left-handed:
    # its chest is on the other side of that product. The nose says which side the chest is on.
    if "nose" in joints:
        side = float(f @ (np.asarray(joints["nose"], dtype=float) - np.asarray(joints["neck"], dtype=float)))
        if side < 0:
            f = -f
    return f


# ---------- what of a figure a viewer can see ----------
#
# A stick figure has no surface, so every joint projects, also the eyes of a figure seen from behind
# and a hand held behind its back. A picture of a body does not show those. Two solid stand-ins, cut
# from the joints themselves so that they follow any pose, scale or mirroring, say what is hidden:
# the HEAD (an ellipsoid between the ears) and the TRUNK (an ellipsoid from the neck to the hips).
# Proportions are the same anthropometric fractions as BODY18_REST, expressed against the figure's
# own measures (ear to ear, shoulder to shoulder), never against a stature given from outside.

HEAD_HEIGHT_PER_EARS = 0.13 / 0.086      # crown to chin, in ear-to-ear distances
HEAD_DEPTH_PER_EARS = 0.11 / 0.086       # brow to the back of the head
TRUNK_DEPTH_PER_WIDTH = 0.58             # chest depth against the distance between the shoulder JOINTS (0.116 of stature deep)
TRUNK_WIDTH_FILL = 0.9                   # the trunk's half-width against the half shoulder width: arms hang OUTSIDE it
#: how far (in units of the occluder's own depth radius) a sight line must run inside a volume before
#: the point behind it counts as hidden: a joint ON the body's surface is seen, one behind it is not
HIDDEN_DEPTH = 0.5
#: a face point is seen while the sight line is within this cosine of its outward direction
_FACE_OUT = {"nose": (0.0, 1.0, -0.10), "l_eye": (0.36, 1.0, 0.17), "r_eye": (-0.36, 1.0, 0.17),
             "l_ear": (1.0, 0.0, -0.30), "r_ear": (-1.0, 0.0, -0.30)}       # (toward own left, forward, least cosine)


def _need(joints, names):
    return all(k in joints for k in names)


def figure_volumes(joints):
    """The head and the trunk of a body-18 figure as ellipsoids, from its joints (world coordinates):
    {"head": {"centre", "axes": (3, 3) rows = own-left, up, forward (unit), "radii": (3,)}, "trunk": {...}}.
    A volume whose joints are missing is left out (the head needs both ears, the nose and the neck;
    the trunk both shoulders, the neck and a hip). Forward is the side the nose is on, so a mirrored
    figure's volumes face the way its picture does."""
    J = {k: np.asarray(v, dtype=float) for k, v in joints.items()}
    out = {}
    if _need(J, ("l_ear", "r_ear", "nose", "neck")):
        mid = (J["l_ear"] + J["r_ear"]) / 2.0
        ears = np.linalg.norm(J["l_ear"] - J["r_ear"])
        if ears > 1e-12:
            ex = (J["l_ear"] - J["r_ear"]) / ears
            up = mid - J["neck"]
            up = up - (up @ ex) * ex
            fw = J["nose"] - mid
            fw = fw - (fw @ ex) * ex
            if np.linalg.norm(up) > 1e-12 and np.linalg.norm(fw) > 1e-12:
                ey = up / np.linalg.norm(up)
                fw = fw - (fw @ ey) * ey
                if np.linalg.norm(fw) > 1e-12:
                    ez = fw / np.linalg.norm(fw)
                    radii = np.array([ears / 2.0, HEAD_HEIGHT_PER_EARS * ears / 2.0, HEAD_DEPTH_PER_EARS * ears / 2.0])
                    # the ears sit a little behind the middle of the head
                    out["head"] = {"centre": mid + 0.15 * radii[2] * ez, "axes": np.array([ex, ey, ez]), "radii": radii}
    hips = [J[k] for k in ("l_hip", "r_hip") if k in J]
    if _need(J, ("l_shoulder", "r_shoulder", "neck")) and hips:
        base = np.mean(hips, axis=0)
        width = np.linalg.norm(J["l_shoulder"] - J["r_shoulder"])
        spine = J["neck"] - base
        length = np.linalg.norm(spine)
        if width > 1e-12 and length > 1e-12:
            ey = spine / length
            ex = J["l_shoulder"] - J["r_shoulder"]
            ex = ex - (ex @ ey) * ey
            if np.linalg.norm(ex) > 1e-12:
                ex = ex / np.linalg.norm(ex)
                ez = np.cross(ex, ey)
                f = figure_facing(J)
                if f is not None and f @ ez < 0:
                    ez = -ez
                radii = np.array([TRUNK_WIDTH_FILL * width / 2.0, 0.62 * length, TRUNK_DEPTH_PER_WIDTH * width / 2.0])
                # from the neck down to a little below the hip line (the pelvis)
                out["trunk"] = {"centre": base + 0.45 * spine, "axes": np.array([ex, ey, ez]), "radii": radii}
    return out


def hidden_behind(volume, point, eye=None, direction=None):
    """True when `point` lies behind an ellipsoid `volume` (from figure_volumes) as seen from `eye`
    (a central camera) or along `direction` (a parallel one): the sight line to the point runs
    inside the volume for more than HIDDEN_DEPTH of its depth radius before it arrives. A point on
    the volume's own near surface, or beside it, is seen."""
    c, A, r = volume["centre"], volume["axes"], volume["radii"]
    p = np.asarray(point, dtype=float)
    if eye is not None:
        o = np.asarray(eye, dtype=float)
    elif direction is not None:
        d = np.asarray(direction, dtype=float)
        length = float(np.linalg.norm(d))
        if not (length > 0.0 and np.isfinite(length)):
            raise ValueError(f"hidden_behind: direction must be a non-zero vector, got {direction!r}")
        o = p - d / length * 1e3 * float(np.max(r))
    else:
        raise ValueError("hidden_behind needs an eye (a central camera) or a direction (a parallel one)")
    q0, q1 = (A @ (o - c)) / r, (A @ (p - c)) / r           # in the frame where the volume is the unit ball
    dq = q1 - q0
    a = float(dq @ dq)
    if a < 1e-24:
        return False
    b = 2.0 * float(q0 @ dq)
    cc = float(q0 @ q0) - 1.0
    disc = b * b - 4.0 * a * cc
    if disc <= 0.0:
        return False
    s = np.sqrt(disc)
    t1, t2 = (-b - s) / (2.0 * a), (-b + s) / (2.0 * a)
    lo, hi = max(t1, 0.0), min(t2, 1.0)
    if hi <= lo:
        return False
    inside = (hi - lo) * float(np.linalg.norm(p - o))       # world length of the sight line inside, before the point
    return bool(inside > HIDDEN_DEPTH * float(r[2]))


def figure_visibility(joints, eye=None, direction=None):
    """What a viewer sees of a body-18 figure: None when neither `eye` (a central camera's) nor
    `direction` (a parallel camera's line of sight) is given or the joints say too little, else

        {"head_shows": "face" | "left profile" | "right profile" | "back" | None,
         "head_turn_deg": the viewer's bearing round the head, 0 = straight in front of the face,
                          positive = toward the figure's own left (its left cheek shows),
         "hidden": [joint, ...] in BODY-18 order: joints the body itself covers,
         "why": {joint: "far side of the head" | "behind the head" | "behind the trunk"}}

    head_shows is "face" within 60 degrees of straight on, a profile from 60 to 120 (named for the
    FIGURE'S OWN cheek that shows), "back" beyond. Face joints (nose, eyes, ears) are judged by which
    way their patch of the head points; every other joint by whether the sight line to it passes
    through the head or the trunk (figure_volumes, hidden_behind). Limbs do not hide each other
    here: a leg behind a leg, or an arm across the chest, is seen."""
    if eye is None and direction is None:
        return None
    J = {k: np.asarray(v, dtype=float) for k, v in joints.items() if k in BODY18_JOINTS}
    vol = figure_volumes(J)
    if not vol:
        return None
    out = {"head_shows": None, "head_turn_deg": None, "hidden": [], "why": {}}

    def to_viewer(at):
        if eye is not None:
            v = np.asarray(eye, dtype=float) - at
        else:
            v = -np.asarray(direction, dtype=float)
        n = np.linalg.norm(v)
        return v / n if n > 0 else v

    head = vol.get("head")
    if head is not None:
        ex, ey, ez = head["axes"]
        v = to_viewer(head["centre"])
        flat = np.array([v @ ex, v @ ez])
        if np.linalg.norm(flat) > 1e-9:
            turn = float(np.degrees(np.arctan2(flat[0], flat[1])))
            out["head_turn_deg"] = round(turn, 1)
            out["head_shows"] = ("face" if abs(turn) <= 60.0 else "back" if abs(turn) > 120.0
                                 else "left profile" if turn > 0 else "right profile")
        for name, (sx, sz, least) in _FACE_OUT.items():
            if name in J:
                n = sx * ex + sz * ez
                n = n / np.linalg.norm(n)
                if float(n @ to_viewer(J[name])) < least:
                    out["why"][name] = "far side of the head"
    for name in BODY18_JOINTS:
        if name not in J or name in _FACE_OUT or name in ("neck",):
            continue
        for label in ("trunk", "head"):
            v_ = vol.get(label)
            # a joint the volume is built from sits on its surface: only what lies BEHIND counts
            if v_ is not None and hidden_behind(v_, J[name], eye=eye, direction=direction):
                out["why"][name] = f"behind the {label}"
                break
    out["hidden"] = [k for k in BODY18_JOINTS if k in out["why"]]
    return out
