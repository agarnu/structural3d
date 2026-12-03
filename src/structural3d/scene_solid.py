"""scene_solid: a posed body-18 figure as SOLID volumes, and what a camera sees of solids.

A stick figure has no surface. This module gives the scene_nd body18 figure a body made of simple
solids (capsules along the bones, ellipsoids for the head and the trunk), and casts rays at solids
analytically: a nearest hit, its distance, which solid, the outward normal. pointmap() turns that
into the picture a camera would take of the solids, per pixel: the 3D point in the camera frame,
its depth, which solid, the normal. Consumers: a synthetic point map of a known scene (to test an
image -> 3D fitter against known truth), depth / normal maps as conditioning images, a mesh exporter.

numpy only (scene_nd for the figure's head and trunk and for cameras). Runs on numpy 1.24 and 2.x.

    from structural3d import scene_nd as nd, figure_poses as fp, scene_solid as ss

    shape = fp.figure("wave")                                     # a crane-scene/1 skeleton shape
    joints = fp.joints(shape["pose"], shape["stature"], root=shape["root"])
    solids = ss.figure_solids(joints)                             # [{"part": "head", ...}, ...]
    floor = {"type": "plane", "point": [0, 0, 0], "normal": [0, 1, 0]}
    cam = nd.Camera.look_at([2.5, 1.6, 4.0], [0, 0.9, 0], fov=45, size=(832, 1216))
    pm = ss.pointmap(solids, cam, step=2, extras=[floor])
    pm["depth"].shape                                             # (608, 416); NaN where nothing is hit
    pm["index"][300, 200]                                         # which solid: solids + extras, -1 = none
    hit = ss.raycast(solids, cam.c, [[0, -0.2, -1]])              # one ray, world coordinates
    s = ss.sample(pm, [[416.0, 600.0]], window=2)                 # read the map at picture positions
    world = ss.to_world(pm["points"], cam)                        # (608, 416, 3) world points, NaN kept

PARTS
    ("head", "neck", "trunk", "l_upper_arm", "r_upper_arm", "l_forearm", "r_forearm", "l_hand",
     "r_hand", "l_thigh", "r_thigh", "l_shin", "r_shin", "l_foot", "r_foot"): every part
    figure_solids() can make, in the order it returns them. l_ / r_ are the figure's OWN sides.

figure_solids(joints, build=1.0) -> [solid, ...]
    joints  {name: [x, y, z]} body-18 joints in world coordinates: what
            scene_nd.shapes.body18(...)["joints"] or figure_poses.joints(...) return, or a
            scene_project geometry's joints. Any subset. Names that are not body-18 joints (e.g.
            "pelvis") are ignored; a joint whose value is None or holds a NaN counts as missing.
    build   a positive number, 1.0 = an average adult build. It multiplies every capsule radius
            (limbs, neck, hands, feet) and the trunk's width and depth radii (not its height, not
            the head, not any length). 1.2 is a heavier build, 0.85 a slighter one.
    Returns the parts that can be built, in PARTS order, each a plain JSON-ready dict:
        {"part": name, "type": "capsule", "a": [x, y, z], "b": [x, y, z], "radius": r}
        {"part": name, "type": "ellipsoid", "centre": [x, y, z],
         "axes": [[3], [3], [3]] (rows, orthonormal), "radii": [r0, r1, r2]}
    A capsule is every point within `radius` of the segment a-b. An ellipsoid is
    sum_k ((axes[k] . (p - centre)) / radii[k])^2 <= 1.
    What each part is and the joints it needs (a part whose joints are missing, or whose bone has
    zero length, is left out; never an exception):
        head        ellipsoid, scene_nd.shapes.figure_volumes (needs l_ear, r_ear, nose, neck);
                    axes rows = the head's own left, up, forward. The SAME volume the kernel's
                    figure_visibility tests against.
        trunk       ellipsoid, figure_volumes (needs l_shoulder, r_shoulder, neck and a hip), its
                    width (axes[0]) and depth (axes[2]) radii times `build`.
        neck        capsule from the neck joint to a point NECK_INTO_HEAD (0.5) of the head's
                    height radius below the head's centre (inside the head); radius NECK_PER_EARS
                    of the ear-to-ear distance. Needs the head's joints.
        l_/r_upper_arm   capsule shoulder -> elbow.      l_/r_forearm   capsule elbow -> wrist.
        l_/r_thigh       capsule hip -> knee.            l_/r_shin      capsule knee -> ankle.
        l_/r_hand   capsule from the wrist, continuing the forearm's line for HAND_REACH_PER_FOREARM
                    of the forearm's length (0.6 of a hand length); needs elbow and wrist.
        l_/r_foot   capsule below the ankle, held at a right angle to the shin: the heel ball
                    FOOT_HEEL_PER_SHIN behind the ankle, the toe ball forward, both at the depth
                    that puts the sole FOOT_ANKLE_HEIGHT_PER_SHIN of the shin (the rest figure's
                    0.039 of stature) below the ankle; overall length FOOT_LENGTH_PER_SHIN of the
                    shin. Needs knee and ankle. Forward is the figure's facing
                    (scene_nd.shapes.figure_facing) made perpendicular to the shin; when that is
                    missing or within 30 degrees of the shin's line (a kneeling figure), the
                    thigh's direction made perpendicular to the shin (needs the hip: a kneeler's
                    toes then point at the floor); when that fails too (a straight leg and no
                    facing), a pointed foot that simply continues the shin.
    Every size is a fraction of the figure's OWN measures (a bone's length, the ear-to-ear
    distance, the shoulder joints' distance), never an outside stature, so the solids follow any
    pose, scale or mirroring of the joints: joints x 2 gives every centre, end and radius x 2;
    joints mirrored (x -> -x) give mirrored solids.
    ValueError when joints is not a dict, a joint value is not 3 numbers (and not None), or build
    is not a positive number.

raycast(solids, origins, directions, extras=None)
        -> {"t": (n,), "index": (n,) int, "normal": (n, 3), "point": (n, 3)}   (numpy arrays)
    solids, extras   lists of solid dicts; the ray is cast at list(solids) + list(extras or []),
            and "index" indexes that combined list. Four types are understood, in either list:
                capsule    {"type": "capsule", "a", "b", "radius"}   (a == b: a ball)
                ellipsoid  {"type": "ellipsoid", "centre", "axes", "radii"}
                box        {"type": "box", "centre", "axes" (3 x 3 rows, orthonormal), "half": [3]}
                           (an oriented box: |axes[k] . (p - centre)| <= half[k] for every k)
                plane      {"type": "plane", "point", "normal"}   (infinite, hit from either side)
            "part" and any other keys are ignored.
    origins     (n, 3) or (3,) (one origin for every ray).
    directions  (n, 3) or (3,); need not be unit length (each is normalised; t is the distance along
                the UNIT direction, i.e. a world distance).
    Returns the NEAREST hit with t > 1e-9 over every solid. t: (n,) float, inf for no hit. index:
    (n,) int, -1 for no hit; on an exact tie the earlier solid wins. point: origin + t * unit
    direction, NaN for no hit. normal: (n, 3) unit, OUTWARD from the solid (NaN for no hit); for a
    plane, the side facing the ray's origin. A ray that STARTS INSIDE a solid returns where it
    leaves it (the exit), whose outward normal points along the ray. A ray starting exactly on a
    plane does not hit that plane.
    Analytic: a capsule is an infinite cylinder clipped to the segment plus its two end balls (the
    union's entry is the earliest entry, its exit the latest exit), an ellipsoid is the unit ball
    after an affine map, a box is three slabs, a plane is one division. Every finite solid is first
    culled by its bounding ball. Rays are processed in chunks of CHUNK (131072), so memory stays
    bounded: 1,000,000 rays x 20 solids took 0.6 s on the development machine, a full
    1216 x 832 pointmap of a figure and a floor 0.9 s.
    ValueError on wrong shapes, non-finite numbers, a zero-length direction, an unknown solid type
    (naming the four), a missing or bad field (non-positive radius / radii / half, axes that are not
    orthonormal rows, a zero plane normal).

pointmap(solids, camera, size=None, step=1, extras=None)
        -> {"points", "depth", "mask", "index", "normal", "rays", "origins", "size", "step"}
    camera  a 3D scene_nd Camera (nd.Camera(...) or nd.Camera.look_at(...)): any lens its unproject()
            serves. The central pinhole ("gnomonic") is the case tested hardest; the other central
            lenses (fisheye kinds, panoramas) and the orthographic lens work too, because the rays are
            camera.unproject's. Refused (ValueError): a Chain or a composite view (no single
            line of sight per picture point), a camera that is not 3D, an orthographic lens that drops
            more than one axis.
    size    (w, h) picture extent to cover, in the camera's picture units (pixels); default
            camera.size. It does not rescale the camera: a smaller size covers the top-left part.
    step    a positive integer: one ray per step x step block. Pixel (i, j) (column i, row j) of the
            output is the ray through picture point (i * step + step / 2, j * step + step / 2).
    Returns, with H = ceil(h / step), W = ceil(w / step):
        points   (H, W, 3) float, the hit in the CAMERA frame: x right, y down, z forward (OpenCV's;
                 equal to camera.to_camera(world point)); NaN where nothing is hit.
        depth    (H, W) float = points[..., 2] (the camera-frame z, NOT the distance from the eye:
                 that is np.linalg.norm(points, axis=-1) for a central lens). NaN where no hit. A
                 lens that sees behind the eye (a fisheye wider than 180 degrees) can give z <= 0.
        mask     (H, W) bool, True where something is hit.
        index    (H, W) int, the solid hit (into list(solids) + list(extras)), -1 where none.
        normal   (H, W, 3) unit outward normal in the camera frame, NaN where no hit.
        rays     (H, W, 3) each pixel's unit ray direction in the camera frame (NaN where the lens
                 has no ray: outside its image circle). (Beyond the contract; sample() needs it.)
        origins  (H, W, 3) each ray's origin in the camera frame (all zero for a central lens).
        size     [w, h] as floats.   step   the step.
    A picture point whose unproject -> project round trip misses it by more than 1e-6 of a pixel
    (outside a fisheye's image circle, say) gets no ray: NaN rays, mask False, index -1.
    ValueError on a bad camera, size or step.

to_camera(points_world, camera) -> (..., 3)    (X - camera.c) @ camera.R.T
to_world(points_cam, camera) -> (..., 3)       Y @ camera.R + camera.c
    Any (..., 3) array; NaN rows stay NaN. ValueError when the last axis is not 3 or the camera is
    not a 3D scene_nd Camera.

sample(pm, xy, window=0) -> {"point": (n, 3), "depth": (n,), "index": (n,) int, "hit": (n,) bool}
    pm      a pointmap() result.   xy   (n, 2) or (2,) picture positions in FULL-resolution pixels
    (the camera's picture units; step is handled: position x falls in output column floor(x / step)).
    window  a non-negative integer k. 0: the pixel's own point, depth and index. k > 0: the median of
            the VALID depths in the (2k + 1) x (2k + 1) block of output pixels round it (clipped to the
            picture); the point is the centre pixel's ray carried to that depth (origin + ray *
            (depth - origin_z) / ray_z), the index that of the valid pixel whose depth is nearest the
            median. A robust read at a silhouette edge or of a noisy map.
    hit False, point / depth NaN, index -1: outside the picture (x < 0, y < 0, x >= w, y >= h),
    no valid pixel in the window, or (window > 0) a centre ray with no forward z.
    ValueError on a pm without the keys above, on xy that is not (n, 2), on a bad window.

Limits a caller must know:
  * Proportions are a typical adult's, from general anthropometric girth proportions written from
    memory (see the constants), not a person's; the body has no shoulders' or hips' flesh beyond the
    trunk ellipsoid and the limb capsules, no fingers, no face. Solids overlap at the joints (that is
    intended: the union is the body). Self-intersection of a pose (a hand through the trunk) is not
    detected.
  * The hand has no palm orientation (a capsule, round); the foot is held at a right angle to the
    shin, so a walking figure's back foot tilts with its shin rather than lying flat.
  * The ear-to-ear distance sets the head (as in the kernel); a figure without ears has no head and
    no neck.
  * raycast normals at a box's edge or corner pick one of the faces meeting there.
  * An orthographic camera's rays start in the plane through its eye: anything behind that plane
    is not seen (put the eye in front of the scene).
  * pointmap returns numpy arrays (not lists); figure_solids returns plain lists.
  * Accuracy: hit points lie on the analytic surface to about 1e-12 relative to the scene's size;
    rays grazing a surface within ~1e-8 of tangency may hit or miss.
"""

import math

import numpy as np

from .scene_nd import shapes as sh

__all__ = ["PARTS", "figure_solids", "raycast", "pointmap", "sample", "to_world", "to_camera"]

PARTS = ("head", "neck", "trunk", "l_upper_arm", "r_upper_arm", "l_forearm", "r_forearm", "l_hand",
         "r_hand", "l_thigh", "r_thigh", "l_shin", "r_shin", "l_foot", "r_foot")
SOLID_TYPES = ("capsule", "ellipsoid", "box", "plane")

# ---------- proportions ----------
# Limb radii as fractions of the segment's OWN length. They are from general anthropometric girth
# proportions of a typical adult (mid-segment circumference / 2 pi, roughly), WRITTEN FROM MEMORY,
# not read at a source. Chosen so that the rest body18 figure at stature 1.75 (upper arm 0.186,
# forearm 0.146, thigh 0.245, shin 0.246 of stature long) gets: upper arm 0.045 m, forearm 0.035 m,
# thigh 0.075 m, shin 0.048 m, neck 0.050 m, hand 0.028 m, foot 0.028 m.
UPPER_ARM_RADIUS_PER_LENGTH = 0.138
FOREARM_RADIUS_PER_LENGTH = 0.137
THIGH_RADIUS_PER_LENGTH = 0.175
SHIN_RADIUS_PER_LENGTH = 0.1115
#: the neck's radius against the ear-to-ear distance (0.086 of stature in the rest figure)
NECK_PER_EARS = 0.332
#: where the neck capsule ends: this fraction of the head's height radius below the head's centre
NECK_INTO_HEAD = 0.5
#: a hand is 0.108 of stature, 0.74 of the forearm (0.146); the capsule reaches 0.6 of it past the wrist
HAND_LENGTH_PER_FOREARM = 0.108 / 0.146
HAND_REACH_PER_FOREARM = 0.6 * HAND_LENGTH_PER_FOREARM
HAND_RADIUS_PER_FOREARM = 0.11
#: a foot is 0.152 of stature, 0.62 of the shin (0.246); the ankle is 0.039 of stature above the sole
FOOT_LENGTH_PER_SHIN = 0.152 / 0.246
FOOT_ANKLE_HEIGHT_PER_SHIN = 0.039 / 0.246
FOOT_RADIUS_PER_SHIN = 0.065
#: how far the heel ball's centre sits behind the ankle, against the shin
FOOT_HEEL_PER_SHIN = 0.05
#: forward must make at least this sine with the shin's line to be used for the foot (30 degrees)
_FOOT_MIN_SINE = 0.5

# ---------- ray casting ----------
EPS_T = 1e-9            # nearest hit with t > EPS_T
CHUNK = 1 << 17         # rays per chunk
_PAR = 1e-14            # a direction component below this is parallel
_ORTHO_TOL = 1e-6       # axes must be orthonormal rows to this


# =============================================================== figure_solids

def _joint_dict(joints):
    if not isinstance(joints, dict):
        raise ValueError(f"joints must be a dict {{body-18 joint name: [x, y, z]}}, got {type(joints).__name__}")
    J = {}
    for k, v in joints.items():
        if k not in sh.BODY18_JOINTS or v is None:
            continue
        try:
            a = np.asarray(v, dtype=float)
        except (TypeError, ValueError):
            raise ValueError(f"joint {k!r} must be 3 numbers [x, y, z], got {v!r}") from None
        if a.shape != (3,):
            raise ValueError(f"joint {k!r} must be 3 numbers [x, y, z], got shape {a.shape}")
        if not np.all(np.isfinite(a)):
            continue                                   # NaN: not seen, treated as missing
        J[k] = a
    return J


def _unit(v):
    n = float(np.linalg.norm(v))
    return (v / n, n) if n > 1e-12 else (None, n)


def _capsule(part, a, b, r):
    return {"part": part, "type": "capsule", "a": [float(x) for x in a], "b": [float(x) for x in b],
            "radius": float(r)}


def _ellipsoid(part, vol, radii=None):
    r = vol["radii"] if radii is None else radii
    return {"part": part, "type": "ellipsoid", "centre": [float(x) for x in vol["centre"]],
            "axes": [[float(x) for x in row] for row in np.asarray(vol["axes"])],
            "radii": [float(x) for x in r]}


def _foot_forward(J, side, shin_dir):
    """The foot's forward direction (unit, perpendicular to the shin) or None (a pointed foot)."""
    def perp(v):
        if v is None:
            return None
        v = np.asarray(v, dtype=float)
        n0 = float(np.linalg.norm(v))
        if n0 < 1e-12:
            return None
        p = v - (v @ shin_dir) * shin_dir
        if float(np.linalg.norm(p)) < _FOOT_MIN_SINE * n0:
            return None
        return p / float(np.linalg.norm(p))

    f = perp(sh.figure_facing(J))
    if f is None and side + "hip" in J:
        f = perp(J[side + "knee"] - J[side + "hip"])
    return f


def figure_solids(joints, build=1.0):
    """The body-18 figure as capsules and ellipsoids (see the module docstring)."""
    if isinstance(build, bool) or not isinstance(build, (int, float, np.floating, np.integer)) \
            or not math.isfinite(float(build)) or not float(build) > 0:
        raise ValueError(f"build must be a positive number (1.0 = an average build), got {build!r}")
    build = float(build)
    J = _joint_dict(joints)
    vol = sh.figure_volumes(J)
    made = {}
    head = vol.get("head")
    if head is not None:
        made["head"] = _ellipsoid("head", head)
        if "neck" in J:
            ears = float(np.linalg.norm(J["l_ear"] - J["r_ear"]))
            end = np.asarray(head["centre"]) - NECK_INTO_HEAD * head["radii"][1] * np.asarray(head["axes"])[1]
            if np.linalg.norm(end - J["neck"]) > 1e-12:
                made["neck"] = _capsule("neck", J["neck"], end, NECK_PER_EARS * ears * build)
    trunk = vol.get("trunk")
    if trunk is not None:
        r = np.asarray(trunk["radii"], dtype=float) * np.array([build, 1.0, build])
        made["trunk"] = _ellipsoid("trunk", trunk, r)
    for side in ("l_", "r_"):
        for part, j0, j1, k in (("upper_arm", "shoulder", "elbow", UPPER_ARM_RADIUS_PER_LENGTH),
                                ("forearm", "elbow", "wrist", FOREARM_RADIUS_PER_LENGTH),
                                ("thigh", "hip", "knee", THIGH_RADIUS_PER_LENGTH),
                                ("shin", "knee", "ankle", SHIN_RADIUS_PER_LENGTH)):
            a, b = J.get(side + j0), J.get(side + j1)
            if a is None or b is None:
                continue
            _, L = _unit(b - a)
            if L > 1e-12:
                made[side + part] = _capsule(side + part, a, b, k * L * build)
        if side + "elbow" in J and side + "wrist" in J:
            u, L = _unit(J[side + "wrist"] - J[side + "elbow"])
            if u is not None:
                w = J[side + "wrist"]
                made[side + "hand"] = _capsule(side + "hand", w, w + HAND_REACH_PER_FOREARM * L * u,
                                               HAND_RADIUS_PER_FOREARM * L * build)
        if side + "knee" in J and side + "ankle" in J:
            down, L = _unit(J[side + "ankle"] - J[side + "knee"])
            if down is not None:
                ank = J[side + "ankle"]
                r = FOOT_RADIUS_PER_SHIN * L * build
                length = FOOT_LENGTH_PER_SHIN * L
                f = _foot_forward(J, side, down)
                if f is not None:
                    sole = ank + (FOOT_ANKLE_HEIGHT_PER_SHIN * L - r) * down   # ball centres' depth
                    heel = FOOT_HEEL_PER_SHIN * L
                    toe = max(length - heel - 2.0 * r, 0.0)
                    made[side + "foot"] = _capsule(side + "foot", sole - heel * f, sole + toe * f, r)
                else:
                    made[side + "foot"] = _capsule(side + "foot", ank, ank + max(length - r, 0.0) * down, r)
    return [made[p] for p in PARTS if p in made]


# =============================================================== solids: validation

def _vec(s, key, where, shape=(3,)):
    if key not in s:
        raise ValueError(f"{where}: a {s.get('type')} needs {key!r}")
    try:
        a = np.asarray(s[key], dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{where}: {key!r} must be numbers of shape {shape}") from None
    if a.shape != shape:
        raise ValueError(f"{where}: {key!r} must have shape {shape}, got {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{where}: {key!r} must be finite")
    return a


def _axes(s, where):
    A = _vec(s, "axes", where, (3, 3))
    if not np.allclose(A @ A.T, np.eye(3), atol=_ORTHO_TOL):
        raise ValueError(f"{where}: 'axes' must be three orthonormal rows (unit length, at right angles)")
    return A


def _prepare(s, i):
    """A solid dict -> (kind, params, bound centre or None, bound radius)."""
    where = f"solid {i}"
    if not isinstance(s, dict):
        raise ValueError(f"{where}: a solid is a dict with a 'type' ({', '.join(SOLID_TYPES)}), got {type(s).__name__}")
    kind = s.get("type")
    if kind not in SOLID_TYPES:
        raise ValueError(f"{where}: unknown solid type {kind!r}; the types are {', '.join(SOLID_TYPES)}")
    if kind == "capsule":
        a, b = _vec(s, "a", where), _vec(s, "b", where)
        r = s.get("radius")
        if isinstance(r, bool) or not isinstance(r, (int, float, np.floating, np.integer)) \
                or not math.isfinite(float(r)) or not float(r) > 0:
            raise ValueError(f"{where}: a capsule needs a positive 'radius', got {r!r}")
        r = float(r)
        L = float(np.linalg.norm(b - a))
        return kind, (a, b, r, L), (a + b) / 2.0, L / 2.0 + r
    if kind == "ellipsoid":
        c, A, radii = _vec(s, "centre", where), _axes(s, where), _vec(s, "radii", where)
        if not np.all(radii > 0):
            raise ValueError(f"{where}: an ellipsoid's 'radii' must all be positive, got {radii.tolist()}")
        return kind, (c, A, radii), c, float(np.max(radii))
    if kind == "box":
        c, A, h = _vec(s, "centre", where), _axes(s, where), _vec(s, "half", where)
        if not np.all(h > 0):
            raise ValueError(f"{where}: a box's 'half' sizes must all be positive, got {h.tolist()}")
        return kind, (c, A, h), c, float(np.linalg.norm(h))
    p, n = _vec(s, "point", where), _vec(s, "normal", where)
    nn = float(np.linalg.norm(n))
    if nn == 0:
        raise ValueError(f"{where}: a plane's 'normal' must not be zero")
    return kind, (p, n / nn), None, math.inf


# =============================================================== intersections (o, d: (m, 3), d unit)

def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _ball_iv(o, d, c, r):
    """(t_in, t_out) of the ball |p - c| <= r, NaN for no hit."""
    oc = o - c
    b = _dot(oc, d)
    perp = oc - b[:, None] * d
    disc = r * r - _dot(perp, perp)
    s = np.sqrt(np.where(disc >= 0, disc, np.nan))
    return -b - s, -b + s


def _capsule_iv(o, d, a, bb, r, L):
    t1, t2 = _ball_iv(o, d, a, r)
    if L <= 1e-12:
        return t1, t2
    u1, u2 = _ball_iv(o, d, bb, r)
    lo, hi = np.fmin(t1, u1), np.fmax(t2, u2)
    u = (bb - a) / L
    w = o - a
    du, wu = d @ u, w @ u
    dp = d - du[:, None] * u
    wp = w - wu[:, None] * u
    A = _dot(dp, dp)
    with np.errstate(divide="ignore", invalid="ignore"):
        par = A < _PAR
        Ai = np.where(par, 1.0, A)
        t0 = -_dot(wp, dp) / Ai
        m = wp + t0[:, None] * dp
        disc = (r * r - _dot(m, m)) / Ai
        s = np.sqrt(np.where(disc >= 0, disc, np.nan))
        c1, c2 = t0 - s, t0 + s
        inside_par = _dot(wp, wp) < r * r
        c1 = np.where(par, np.where(inside_par, -np.inf, np.nan), c1)
        c2 = np.where(par, np.where(inside_par, np.inf, np.nan), c2)
        flat = np.abs(du) < _PAR
        dui = np.where(flat, 1.0, du)
        s1, s2 = -wu / dui, (L - wu) / dui
        s_lo, s_hi = np.minimum(s1, s2), np.maximum(s1, s2)
        in_slab = (wu >= 0) & (wu <= L)
        s_lo = np.where(flat, np.where(in_slab, -np.inf, np.nan), s_lo)
        s_hi = np.where(flat, np.where(in_slab, np.inf, np.nan), s_hi)
        k1, k2 = np.maximum(c1, s_lo), np.minimum(c2, s_hi)      # NaN propagates: no hit
        ok = k1 < k2
        k1, k2 = np.where(ok, k1, np.nan), np.where(ok, k2, np.nan)
    return np.fmin(lo, k1), np.fmax(hi, k2)


def _ellipsoid_iv(o, d, c, A, radii):
    q0 = ((o - c) @ A.T) / radii
    dq = (d @ A.T) / radii
    a = _dot(dq, dq)
    t0 = -_dot(q0, dq) / a
    m = q0 + t0[:, None] * dq
    disc = (1.0 - _dot(m, m)) / a
    s = np.sqrt(np.where(disc >= 0, disc, np.nan))
    return t0 - s, t0 + s


def _box_iv(o, d, c, A, h):
    q = (o - c) @ A.T
    v = d @ A.T
    with np.errstate(divide="ignore", invalid="ignore"):
        flat = np.abs(v) < _PAR
        vi = np.where(flat, 1.0, v)
        t1, t2 = (-h - q) / vi, (h - q) / vi
        lo, hi = np.minimum(t1, t2), np.maximum(t1, t2)
        inside = np.abs(q) <= h
        lo = np.where(flat, np.where(inside, -np.inf, np.inf), lo)
        hi = np.where(flat, np.where(inside, np.inf, -np.inf), hi)
    tlo, thi = lo.max(axis=1), hi.min(axis=1)
    ok = tlo < thi
    return np.where(ok, tlo, np.nan), np.where(ok, thi, np.nan)


def _plane_t(o, d, p, n):
    den = d @ n
    with np.errstate(divide="ignore", invalid="ignore"):
        t = ((p - o) @ n) / np.where(np.abs(den) < _PAR, np.nan, den)
    return t, np.full_like(t, np.nan)


def _first(t1, t2):
    """The nearest t > EPS_T of an interval (entry, else exit), inf when none."""
    with np.errstate(invalid="ignore"):
        t = np.where(t1 > EPS_T, t1, np.where(t2 > EPS_T, t2, np.inf))
    return np.where(np.isnan(t), np.inf, t)


def _interval(kind, prm, o, d):
    if kind == "capsule":
        return _capsule_iv(o, d, *prm)
    if kind == "ellipsoid":
        return _ellipsoid_iv(o, d, *prm)
    if kind == "box":
        return _box_iv(o, d, *prm)
    return _plane_t(o, d, *prm)


def _normal(kind, prm, p, o):
    if kind == "capsule":
        a, b, r, L = prm
        if L > 1e-12:
            u = (b - a) / L
            s = np.clip((p - a) @ u, 0.0, L)
            n = p - (a + s[:, None] * u)
        else:
            n = p - a
    elif kind == "ellipsoid":
        c, A, radii = prm
        n = (((p - c) @ A.T) / (radii * radii)) @ A
    elif kind == "box":
        c, A, h = prm
        q = ((p - c) @ A.T) / h
        k = np.argmax(np.abs(q), axis=1)
        nl = np.zeros_like(q)
        rows = np.arange(len(q))
        nl[rows, k] = np.sign(q[rows, k])
        n = nl @ A
    else:
        pt, nv = prm
        side = np.where((o - pt) @ nv < 0, -1.0, 1.0)
        n = side[:, None] * nv
    nn = np.linalg.norm(n, axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return n / nn


def _rays(origins, directions):
    try:
        O = np.asarray(origins, dtype=float)
        D = np.asarray(directions, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("origins and directions must be numbers of shape (n, 3) or (3,)") from None
    for name, X in (("origins", O), ("directions", D)):
        if not (X.shape == (3,) or (X.ndim == 2 and X.shape[1] == 3)):
            raise ValueError(f"{name} must have shape (n, 3) or (3,), got {X.shape}")
        if not np.all(np.isfinite(X)):
            raise ValueError(f"{name} must be finite")
    O, D = np.atleast_2d(O), np.atleast_2d(D)
    if len(O) != len(D) and len(O) != 1 and len(D) != 1:
        raise ValueError(f"origins ({len(O)}) and directions ({len(D)}) must have the same number of rows, "
                         "or one of them a single row")
    n = max(len(O), len(D))
    norm = np.linalg.norm(D, axis=1)
    bad = np.nonzero(norm == 0)[0]
    if len(bad):
        raise ValueError(f"directions[{int(bad[0])}] has zero length; every ray needs a direction")
    D = D / norm[:, None]
    return np.broadcast_to(O, (n, 3)), np.broadcast_to(D, (n, 3)), n


def raycast(solids, origins, directions, extras=None):
    """Nearest analytic hit of each ray on a list of solids (see the module docstring)."""
    if solids is None:
        solids = []
    if isinstance(solids, dict) or (extras is not None and isinstance(extras, dict)):
        raise ValueError("solids and extras must be LISTS of solid dicts")
    allsol = list(solids) + list(extras or [])
    prep = [_prepare(s, i) for i, s in enumerate(allsol)]
    O, D, n = _rays(origins, directions)
    t_out = np.full(n, np.inf)
    i_out = np.full(n, -1, dtype=int)
    nrm = np.full((n, 3), np.nan)
    pts = np.full((n, 3), np.nan)
    for s0 in range(0, n, CHUNK):
        o = np.ascontiguousarray(O[s0:s0 + CHUNK])
        d = np.ascontiguousarray(D[s0:s0 + CHUNK])
        m = len(o)
        best = np.full(m, np.inf)
        who = np.full(m, -1, dtype=int)
        for k, (kind, prm, bc, br) in enumerate(prep):
            if bc is not None:                          # cull by the bounding ball
                c1, c2 = _ball_iv(o, d, bc, br * (1 + 1e-9) + 1e-12)
                with np.errstate(invalid="ignore"):
                    idx = np.nonzero(c2 > EPS_T)[0]
                if len(idx) == 0:
                    continue
                if len(idx) == m:
                    idx = None
            else:
                idx = None
            oo, dd = (o, d) if idx is None else (o[idx], d[idx])
            t = _first(*_interval(kind, prm, oo, dd))
            cur = best if idx is None else best[idx]
            win = t < cur
            if idx is None:
                best = np.where(win, t, best)
                who = np.where(win, k, who)
            else:
                best[idx[win]] = t[win]
                who[idx[win]] = k
        hit = who >= 0
        p = o + np.where(hit, best, np.nan)[:, None] * d
        nc = np.full((m, 3), np.nan)
        for k in np.unique(who[hit]):
            sel = np.nonzero(who == k)[0]
            kind, prm, _, _ = prep[k]
            nc[sel] = _normal(kind, prm, p[sel], o[sel])
        t_out[s0:s0 + m] = best
        i_out[s0:s0 + m] = who
        nrm[s0:s0 + m] = nc
        pts[s0:s0 + m] = p
    return {"t": t_out, "index": i_out, "normal": nrm, "point": pts}


# =============================================================== cameras

def _check_camera(camera):
    R = getattr(camera, "R", None)
    c = getattr(camera, "c", None)
    if R is None or c is None or not callable(getattr(camera, "unproject", None)) \
            or not callable(getattr(camera, "project", None)):
        raise ValueError("camera must be a 3D scene_nd Camera (an object with R, c, project and unproject; "
                         f"a Chain or a composite view has no single line of sight per pixel), got {type(camera).__name__}")
    R, c = np.asarray(R, dtype=float), np.asarray(c, dtype=float)
    if R.shape != (3, 3) or c.shape != (3,):
        raise ValueError(f"camera must be a 3D camera (R 3 x 3, c of 3); got R {R.shape}, c {c.shape}")
    return R, c


def _pts3(X, what):
    X = np.asarray(X, dtype=float)
    if X.ndim == 0 or X.shape[-1] != 3:
        raise ValueError(f"{what} must have shape (..., 3), got {X.shape}")
    return X


def to_camera(points_world, camera):
    """World points (..., 3) -> the camera frame (x right, y down, z forward). NaN stays NaN."""
    R, c = _check_camera(camera)
    return (_pts3(points_world, "points_world") - c) @ R.T


def to_world(points_cam, camera):
    """Camera-frame points (..., 3) -> world coordinates. NaN stays NaN."""
    R, c = _check_camera(camera)
    return _pts3(points_cam, "points_cam") @ R + c


def pointmap(solids, camera, size=None, step=1, extras=None):
    """What `camera` sees of the solids, per pixel (see the module docstring)."""
    R, c = _check_camera(camera)
    if size is None:
        size = getattr(camera, "size", None)
        if size is None:
            raise ValueError("pointmap needs a size (w, h): the camera has none")
    try:
        w, h = (float(v) for v in size)
    except (TypeError, ValueError):
        raise ValueError(f"size must be (w, h), two positive numbers, got {size!r}") from None
    if not (w > 0 and h > 0 and math.isfinite(w) and math.isfinite(h)):
        raise ValueError(f"size must be (w, h), two positive numbers, got {size!r}")
    if isinstance(step, bool) or not isinstance(step, (int, np.integer)) or step < 1:
        raise ValueError(f"step must be a positive integer, got {step!r}")
    step = int(step)
    W, H = int(math.ceil(w / step)), int(math.ceil(h / step))
    xs = np.arange(W) * step + step / 2.0
    ys = np.arange(H) * step + step / 2.0
    q = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
    with np.errstate(all="ignore"):
        O, D = camera.unproject(q)
        O, D = np.asarray(O, dtype=float).reshape(-1, 3), np.asarray(D, dtype=float).reshape(-1, 3)
        ok = np.all(np.isfinite(O), axis=1) & np.all(np.isfinite(D), axis=1) & (np.linalg.norm(D, axis=1) > 0)
        back = np.asarray(camera.project(O + D), dtype=float)
        ok &= np.all(np.isfinite(back), axis=1)
        ok &= np.where(ok, np.max(np.abs(back - q), axis=1), np.inf) <= 1e-6
    N = len(q)
    t = np.full(N, np.inf)
    idx = np.full(N, -1, dtype=int)
    nw = np.full((N, 3), np.nan)
    pw = np.full((N, 3), np.nan)
    sel = np.nonzero(ok)[0]
    if len(sel):
        r = raycast(solids, O[sel], D[sel], extras)
        t[sel], idx[sel], nw[sel], pw[sel] = r["t"], r["index"], r["normal"], r["point"]
    else:
        raycast(solids, np.zeros(3), [0.0, 0.0, 1.0], extras)          # still validate the solids
    pc = (pw - c) @ R.T
    nc = nw @ R.T
    rays = np.where(ok[:, None], D, np.nan)
    rays = rays / np.linalg.norm(np.where(ok[:, None], rays, 1.0), axis=1, keepdims=True)
    org = np.where(ok[:, None], (O - c) @ R.T, np.nan)
    mask = idx >= 0
    return {"points": pc.reshape(H, W, 3), "depth": pc[:, 2].reshape(H, W), "mask": mask.reshape(H, W),
            "index": idx.reshape(H, W), "normal": nc.reshape(H, W, 3), "rays": (rays @ R.T).reshape(H, W, 3),
            "origins": org.reshape(H, W, 3), "size": [w, h], "step": step}


_PM_KEYS = ("points", "depth", "index", "rays", "origins", "size", "step")


def sample(pm, xy, window=0):
    """Read a pointmap at picture positions (see the module docstring)."""
    if not isinstance(pm, dict) or any(k not in pm for k in _PM_KEYS):
        raise ValueError(f"pm must be a pointmap() result with the keys {', '.join(_PM_KEYS)}")
    if isinstance(window, bool) or not isinstance(window, (int, np.integer)) or window < 0:
        raise ValueError(f"window must be a non-negative integer, got {window!r}")
    try:
        xy = np.asarray(xy, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("xy must be picture positions of shape (n, 2) or (2,)") from None
    if xy.shape == (2,):
        xy = xy[None]
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError(f"xy must have shape (n, 2) or (2,), got {xy.shape}")
    depth = np.asarray(pm["depth"], dtype=float)
    H, W = depth.shape
    step = int(pm["step"])
    w, h = (float(v) for v in pm["size"])
    n = len(xy)
    out = {"point": np.full((n, 3), np.nan), "depth": np.full(n, np.nan),
           "index": np.full(n, -1, dtype=int), "hit": np.zeros(n, dtype=bool)}
    with np.errstate(invalid="ignore"):
        inside = np.all(np.isfinite(xy), axis=1) & (xy[:, 0] >= 0) & (xy[:, 1] >= 0) \
            & (xy[:, 0] < w) & (xy[:, 1] < h)
    rows = np.nonzero(inside)[0]
    if len(rows) == 0:
        return out
    i = np.minimum((xy[rows, 0] // step).astype(int), W - 1)
    j = np.minimum((xy[rows, 1] // step).astype(int), H - 1)
    index = np.asarray(pm["index"])
    pts = np.asarray(pm["points"], dtype=float)
    if window == 0:
        dd = depth[j, i]
        ok = np.isfinite(dd)
        out["depth"][rows] = np.where(ok, dd, np.nan)
        out["point"][rows] = np.where(ok[:, None], pts[j, i], np.nan)
        out["index"][rows] = np.where(ok, index[j, i], -1)
        out["hit"][rows] = ok
        return out
    k = int(window)
    offs = np.arange(-k, k + 1)
    di, dj = np.meshgrid(offs, offs)
    ii = i[:, None] + di.ravel()[None]
    jj = j[:, None] + dj.ravel()[None]
    inb = (ii >= 0) & (ii < W) & (jj >= 0) & (jj < H)
    iic, jjc = np.clip(ii, 0, W - 1), np.clip(jj, 0, H - 1)
    win = np.where(inb, depth[jjc, iic], np.nan)
    any_ok = np.any(np.isfinite(win), axis=1)
    med = np.full(len(rows), np.nan)
    if np.any(any_ok):
        med[any_ok] = _nanmedian_rows(win[any_ok])
    gap = np.where(np.isfinite(win), np.abs(win - med[:, None]), np.inf)
    pick = np.argmin(gap, axis=1)
    pidx = index[jjc[np.arange(len(rows)), pick], iic[np.arange(len(rows)), pick]]
    ray = np.asarray(pm["rays"], dtype=float)[j, i]
    org = np.asarray(pm["origins"], dtype=float)[j, i]
    with np.errstate(invalid="ignore", divide="ignore"):
        fwd = ray[:, 2] > 1e-12
        s = (med - org[:, 2]) / np.where(fwd, ray[:, 2], np.nan)
        p = org + s[:, None] * ray
    ok = any_ok & fwd & np.all(np.isfinite(p), axis=1)
    out["depth"][rows] = np.where(ok, med, np.nan)
    out["point"][rows] = np.where(ok[:, None], p, np.nan)
    out["index"][rows] = np.where(ok, pidx, -1)
    out["hit"][rows] = ok
    return out


def _nanmedian_rows(X):
    """Row medians ignoring NaN; every row has at least one finite value."""
    Xs = np.sort(X, axis=1)                    # NaN sort to the end
    cnt = np.sum(np.isfinite(X), axis=1)
    r = np.arange(len(X))
    lo = Xs[r, (cnt - 1) // 2]
    hi = Xs[r, cnt // 2]
    return (lo + hi) / 2.0
