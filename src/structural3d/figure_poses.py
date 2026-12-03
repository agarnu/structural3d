"""figure_poses: named poses for the body18 figure, and the few things a pose needs.

A POSE is a plain dict {pose joint: [x, y, z]}: where each listed segment POINTS, in the figure's
own frame. That frame is the one scene_nd.shapes.body18 and a crane-scene/1 `skeleton` shape with
"rig": "body18" use: y is up, the figure faces +z, and its own LEFT is +x (so its right is -x; `l_`
and `r_` are always the figure's own sides, as in OpenPose, never the viewer's). At rest the limbs
hang straight down ([0, -1, 0]) and the torso and head stand straight up ([0, 1, 0]). A joint left
out of a pose keeps its rest place relative to the segment above it. Directions need not be unit
length; only where they point matters. Bone lengths never change, whatever the pose.

The ten pose joints and the segment each one points:

    torso       pelvis -> neck. Turns everything from the neck up (head, shoulders, arms) about the
                pelvis. It does NOT move the hips: they stay with the pelvis, which never turns.
    head        neck -> crown (the face points along +z at rest)
    l_shoulder  r_shoulder   the upper arm (shoulder -> elbow)
    l_elbow     r_elbow      the forearm (elbow -> wrist)
    l_hip       r_hip        the thigh (hip -> knee)
    l_knee      r_knee       the shin (knee -> ankle)

A direction is absolute (in the figure's frame), whatever the segments above it do: "r_elbow":
[0, 1, 0] is a forearm pointing straight up even if the upper arm points sideways. A pose entry may
also be a 3 x 3 rotation (relative to the segment above, as body18 takes it); every function here
accepts one except blend(), but every library pose uses directions only.

Stdlib only at import: the pose table is plain data, and pose(), mirror(), only(), without(),
combine(), blend(), warnings() and describe() need no numpy. joints(), root_for() and figure() place
the 18 body joints through scene_nd.shapes.body18 and import numpy when called.

    from structural3d import figure_poses as fp
    from structural3d import scene_record as sr

    fp.names()                    # ['a_pose', 'arms_up', 'attention', 'bow', 'crouch', ...] (sorted)
    fp.POSES["wave"]["says"]      # 'right arm raised in a wave: upper arm out to the side, forearm up'
    fp.POSES["sit"]["contact"]    # 'seat'

    p = fp.pose("walk")                               # a NEW dict; changing it never changes POSES
    p = fp.pose("walk", head=[0.3, 1, 0])             # the walk, head turned toward its own left shoulder
    p = fp.combine(fp.pose("walk"), fp.only(fp.pose("wave"), "arms"))   # walking while waving
    p = fp.mirror(fp.pose("wave"))                    # the LEFT arm waves instead
    p = fp.blend(fp.pose("stand"), fp.pose("arms_up"), 0.5)   # halfway: arms out to the sides, nearly level
        # (arms_up tilts 8.5 degrees outward, so the great circle from hanging passes the SIDES;
        #  only an exactly opposite pair falls back to the forward rule documented under blend)

    shape = fp.figure("sit", stature=1.6)             # a crane-scene/1 shape, resting on the floor
    scene = sr.scene(dim=3, nodes=[sr.node("ann", shape=shape, translate=[1.0, 0, -2.0])],
                     cameras=[sr.camera("main", eye=[0, 1.6, 5], target=[0, 0.9, 0], fov=40, w=832, h=1216)])
    fp.figure("sit", height=0.45)                     # the pelvis 0.055 x stature above a 0.45 seat
    fp.warnings({"l_hip": [0, -1, 0.4], "l_knee": [0, -0.3, 1]})
        # ['l_knee: the left knee bends FORWARD by 51 degrees (...)...']  ([] when nothing looks wrong)

THE LIBRARY. POSES maps a name to {"pose": {...}, "contact": kind, "says": "<what it is>"}:

    stand  attention  a_pose  t_pose  arms_up  wave  point  hands_on_hips  walk  run  sit
    sit_floor  kneel  crouch  lie  reach_up  bow

A pose that uses one arm uses the figure's RIGHT arm (r_); mirror() gives the left-handed version.
`contact` says what the figure rests on (root_for() places it accordingly):
    "feet"    the soles: the lower ankle 0.039 x stature above the surface
    "seat"    sitting: the pelvis 0.055 x stature above the seat
    "knees"   kneeling: the lower knee 0.03 x stature above the surface
    "back"    lying face up; "front" lying face down: the lowest of the 18 joints 0.06 x stature
              above the surface (a body has thickness). No library pose uses "front": see below.

FUNCTIONS (p is a pose name or a pose dict wherever a pose is read; nothing is changed in place):

    names() -> list          every pose name, sorted
    pose(name, **overrides) -> dict
                             a deep copy of the named pose; each override replaces or adds a joint
                             (an override of None removes that joint, back to its rest place).
                             ValueError for an unknown name (naming every pose and the closest
                             match) or an override that is not a pose joint (naming the ten).
    mirror(p) -> dict        left and right swapped: l_ <-> r_ keys, and every direction's x negated
                             (a rotation M becomes S M S, S = diag(-1, 1, 1)). mirror(mirror(p)) == p.
    only(p, group) -> dict   the joints of one group; without(p, group) -> dict: all but those.
                             GROUPS: arms, legs, l_arm, r_arm, l_leg, r_leg, torso, head,
                             upper (torso, head, arms), lower (legs). ValueError naming them.
    combine(*ps) -> dict     one pose; for a joint in several, the LATER pose wins
    blend(a, b, t) -> dict   a fraction t (0 <= t <= 1) of the way from a to b: per joint, the
                             spherical interpolation (constant turn rate along the great circle)
                             between the two unit directions. A joint in only one pose uses its
                             REST direction on the other side; a joint in neither is left out. Every
                             direction in the result is unit length; t=0 gives a (normalised), t=1
                             gives b (normalised). Two exactly opposite directions have no unique
                             great circle: the turn then goes through the first of forward [0, 0, 1],
                             up [0, 1, 0], left [1, 0, 0] that is not (nearly) along them, so a
                             hanging arm blended to a raised one passes straight out in FRONT at
                             t=0.5. Rotation entries are refused (ValueError).
    joints(p, stature=1.75, root=None) -> dict
                             {joint: [x, y, z]} for the 18 OpenPose BODY-18 joints (nose, neck,
                             r_shoulder, r_elbow, r_wrist, l_shoulder, l_elbow, l_wrist, r_hip, r_knee,
                             r_ankle, l_hip, l_knee, l_ankle, r_eye, l_eye, r_ear, l_ear), plain
                             floats. root = where the pelvis goes (default [0, 0.53 x stature, 0]).
    root_for(p, stature=1.75, contact=None, height=None) -> [x, y, z]
                             the pelvis position that makes the figure REST on a surface at y =
                             height, with the pelvis at x = z = 0. contact defaults to the named
                             pose's own, else "feet"; height defaults to 0.0 (the floor), except
                             for "seat", where it defaults to the seat height that puts the lower
                             ankle on the floor (0.039 x stature up), but never below the floor:
                             a chair of the right height, or the floor itself for sit_floor.
    figure(p="stand", stature=1.75, contact=None, height=None, **overrides) -> dict
                             {"type": "skeleton", "rig": "body18", "stature": s, "pose": {...},
                             "root": [x, y, z]}: a crane-scene/1 shape, posed and resting on its
                             surface (root from root_for). Overrides as in pose(). Place it in a
                             scene with the node's translate / rotate (which move the floor contact
                             with it: translate y=0 keeps it on the floor).
    warnings(p) -> list of str
                             ADVISORY, never raises; [] when nothing looks wrong. Flags: an elbow
                             or knee folded past 150 degrees; a knee bending FORWARD (more than 20
                             degrees, with the shin swung toward the front of the thigh); a thigh
                             more than 40 degrees behind straight down; a head more than 60 degrees
                             off the torso's direction; a zero-length direction; anything that is
                             not a pose joint or not a direction/rotation. Each string names the
                             joint, the measured angle and what would be plausible. Every library
                             pose gives [].
    describe(p) -> str       one plain sentence from the geometry, e.g. "right arm raised overhead,
                             left arm at the side; legs straight; torso upright" (arms are read
                             relative to the torso, legs relative to the pelvis).

All angles in warnings() and describe() are between EFFECTIVE segment directions: a joint left out
of a pose is carried by the segment above it, exactly as body18 places it.

WHAT body18 CANNOT SAY (so this library does not try): the pelvis never turns, so the hips stay
level and facing +z whatever the torso does; a figure lying FACE DOWN needs its thighs pointing
straight back from that fixed pelvis, which is anatomically a 90-degree hip extension (warning 3).
Lie it on its back ("lie") and turn the node instead, or accept the warning. There are no hands, feet
or spine joints: a wrist is the end of the arm, an ankle the end of the leg, the torso one rigid
segment.
"""
import difflib
import math

POSE_JOINTS = ("torso", "head", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
               "l_hip", "r_hip", "l_knee", "r_knee")
CONTACTS = ("feet", "seat", "knees", "back", "front")
GROUPS = {
    "arms": ("l_shoulder", "l_elbow", "r_shoulder", "r_elbow"),
    "legs": ("l_hip", "l_knee", "r_hip", "r_knee"),
    "l_arm": ("l_shoulder", "l_elbow"),
    "r_arm": ("r_shoulder", "r_elbow"),
    "l_leg": ("l_hip", "l_knee"),
    "r_leg": ("r_hip", "r_knee"),
    "torso": ("torso",),
    "head": ("head",),
    "upper": ("torso", "head", "l_shoulder", "l_elbow", "r_shoulder", "r_elbow"),
    "lower": ("l_hip", "l_knee", "r_hip", "r_knee"),
}
# where each segment points at rest, and the segment above it (as in scene_nd.shapes._RIG)
REST_DIRECTION = {"torso": (0.0, 1.0, 0.0), "head": (0.0, 1.0, 0.0),
                  "l_shoulder": (0.0, -1.0, 0.0), "r_shoulder": (0.0, -1.0, 0.0),
                  "l_elbow": (0.0, -1.0, 0.0), "r_elbow": (0.0, -1.0, 0.0),
                  "l_hip": (0.0, -1.0, 0.0), "r_hip": (0.0, -1.0, 0.0),
                  "l_knee": (0.0, -1.0, 0.0), "r_knee": (0.0, -1.0, 0.0)}
_PARENT = {"head": "torso", "l_shoulder": "torso", "r_shoulder": "torso", "l_elbow": "l_shoulder",
           "r_elbow": "r_shoulder", "l_knee": "l_hip", "r_knee": "r_hip"}
# contact offsets, as fractions of stature
ANKLE_ABOVE_SOLE = 0.039
PELVIS_ABOVE_SEAT = 0.055
KNEE_ABOVE_FLOOR = 0.03
BODY_ABOVE_FLOOR = 0.06
REST_PELVIS = 0.530

# warning thresholds, degrees
FOLD_MAX = 150.0
KNEE_FORWARD_MIN_BEND = 20.0
THIGH_BACK_MAX = 40.0
HEAD_OFF_TORSO_MAX = 60.0

POSES = {
    "stand": {"pose": {}, "contact": "feet",
              "says": "standing at rest, arms hanging at the sides, legs straight"},
    "attention": {"pose": {"l_shoulder": [-0.02, -1, 0], "r_shoulder": [0.02, -1, 0],
                           "l_elbow": [-0.02, -1, 0], "r_elbow": [0.02, -1, 0],
                           "l_hip": [-0.1, -1, 0], "r_hip": [0.1, -1, 0],
                           "l_knee": [-0.1, -1, 0], "r_knee": [0.1, -1, 0]},
                  "contact": "feet",
                  "says": "standing to attention: heels together, arms straight down against the sides"},
    "a_pose": {"pose": {"l_shoulder": [1, -1, 0], "r_shoulder": [-1, -1, 0],
                        "l_elbow": [1, -1, 0], "r_elbow": [-1, -1, 0]},
               "contact": "feet",
               "says": "standing with both arms straight, held out 45 degrees from the sides"},
    "t_pose": {"pose": {"l_shoulder": [1, 0, 0], "r_shoulder": [-1, 0, 0],
                        "l_elbow": [1, 0, 0], "r_elbow": [-1, 0, 0]},
               "contact": "feet",
               "says": "standing with both arms straight out to the sides at shoulder height"},
    "arms_up": {"pose": {"l_shoulder": [0.15, 1, 0], "r_shoulder": [-0.15, 1, 0],
                         "l_elbow": [0.15, 1, 0], "r_elbow": [-0.15, 1, 0]},
                "contact": "feet",
                "says": "standing with both arms raised straight overhead"},
    "wave": {"pose": {"r_shoulder": [-1, 0.25, 0.2], "r_elbow": [-0.15, 1, 0.1]},
             "contact": "feet",
             "says": "right arm raised in a wave: upper arm out to the side, forearm up"},
    "point": {"pose": {"r_shoulder": [0.05, 0.05, 1], "r_elbow": [0.05, 0.05, 1]},
              "contact": "feet",
              "says": "right arm pointing straight ahead at shoulder height"},
    "hands_on_hips": {"pose": {"l_shoulder": [0.6, -0.75, -0.25], "r_shoulder": [-0.6, -0.75, -0.25],
                               "l_elbow": [-0.7, -0.7, 0.25], "r_elbow": [0.7, -0.7, 0.25]},
                      "contact": "feet",
                      "says": "standing with both hands on the hips, elbows out to the sides"},
    "walk": {"pose": {"torso": [0, 1, 0.05],
                      "r_hip": [0, -1, 0.35], "r_knee": [0, -1, 0.12],
                      "l_hip": [0, -1, -0.3], "l_knee": [0, -1, -0.55],
                      "l_shoulder": [0, -1, 0.35], "l_elbow": [0, -1, 0.65],
                      "r_shoulder": [0, -1, -0.35], "r_elbow": [0, -1, -0.15]},
             "contact": "feet",
             "says": "walking mid-stride: right leg forward, left arm forward, right arm back"},
    "run": {"pose": {"torso": [0, 1, 0.3], "head": [0, 1, 0.1],
                     "r_hip": [0, -0.6, 1], "r_knee": [0, -1, 0.15],
                     "l_hip": [0, -1, -0.55], "l_knee": [0, -0.35, -1],
                     "l_shoulder": [0, -1, 0.6], "l_elbow": [0, 0.35, 1],
                     "r_shoulder": [0, -1, -0.75], "r_elbow": [0, -1, 0.7]},
            "contact": "feet",
            "says": "running in a deep stride: right knee up, torso leaning forward, elbows bent"},
    "sit": {"pose": {"l_hip": [0, 0, 1], "r_hip": [0, 0, 1], "l_knee": [0, -1, 0], "r_knee": [0, -1, 0],
                     "l_shoulder": [0, -1, 0.35], "r_shoulder": [0, -1, 0.35],
                     "l_elbow": [0, -0.35, 1], "r_elbow": [0, -0.35, 1]},
            "contact": "seat",
            "says": "sitting on a chair: thighs forward, shins hanging down, hands on the thighs"},
    "sit_floor": {"pose": {"torso": [0, 1, -0.25],
                           "l_hip": [0, -0.035, 1], "r_hip": [0, -0.035, 1],
                           "l_knee": [0, -0.035, 1], "r_knee": [0, -0.035, 1],
                           "l_shoulder": [0.15, -1, -0.35], "r_shoulder": [-0.15, -1, -0.35],
                           "l_elbow": [0.15, -1, -0.35], "r_elbow": [-0.15, -1, -0.35]},
                  "contact": "seat",
                  "says": "sitting on the floor, legs straight out in front, leaning back on the hands"},
    "kneel": {"pose": {"l_hip": [0, -1, 0], "r_hip": [0, -1, 0], "l_knee": [0, 0, -1], "r_knee": [0, 0, -1]},
              "contact": "knees",
              "says": "kneeling on both knees, thighs and torso upright, arms hanging"},
    "crouch": {"pose": {"torso": [0, 1, 0.6],
                        "l_hip": [0.3, -0.1, 1], "r_hip": [-0.3, -0.1, 1],
                        "l_knee": [0.05, -0.8, -1], "r_knee": [-0.05, -0.8, -1],
                        "l_shoulder": [0.1, -1, 0.75], "r_shoulder": [-0.1, -1, 0.75],
                        "l_elbow": [0, -0.45, 1], "r_elbow": [0, -0.45, 1]},
               "contact": "feet",
               "says": "crouching in a deep squat, knees apart, torso leaning forward, hands out in front of the knees"},
    "lie": {"pose": {"torso": [0, 0, -1], "head": [0, 0, -1],
                     "l_hip": [0, 0, 1], "r_hip": [0, 0, 1], "l_knee": [0, 0, 1], "r_knee": [0, 0, 1],
                     "l_shoulder": [0.1, 0, 1], "r_shoulder": [-0.1, 0, 1],
                     "l_elbow": [0, 0, 1], "r_elbow": [0, 0, 1]},
            "contact": "back",
            "says": "lying flat on the back, face up, arms along the sides"},
    "reach_up": {"pose": {"r_shoulder": [-0.1, 1, 0], "r_elbow": [-0.1, 1, 0], "head": [0, 1, -0.25]},
                 "contact": "feet",
                 "says": "right arm reaching straight up, head tilted back to look at it"},
    "bow": {"pose": {"torso": [0, 1, 1], "head": [0, 1, 1.2],
                     "l_shoulder": [0, -1, 0], "r_shoulder": [0, -1, 0]},
            "contact": "feet",
            "says": "bowing from the hips about 45 degrees, arms hanging"},
}


# ---------------------------------------------------------------- tiny 3D algebra (stdlib only)

def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _norm(a):
    return math.sqrt(_dot(a, a))


def _unit(a):
    n = _norm(a)
    return [a[0] / n, a[1] / n, a[2] / n]


def _matvec(M, v):
    return [M[0][0] * v[0] + M[0][1] * v[1] + M[0][2] * v[2],
            M[1][0] * v[0] + M[1][1] * v[1] + M[1][2] * v[2],
            M[2][0] * v[0] + M[2][1] * v[1] + M[2][2] * v[2]]


def _matmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _eye():
    return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _outer_sum(pairs):
    """sum of w * outer(a, b) over (w, a, b)."""
    M = [[0.0] * 3 for _ in range(3)]
    for w, a, b in pairs:
        for i in range(3):
            for j in range(3):
                M[i][j] += w * a[i] * b[j]
    return M


def _rot_between(a, b):
    """The smallest rotation taking direction a to direction b: the same construction as
    scene_nd.transform.rot_between (including its choice for exactly opposite directions), so
    angles measured here match where body18 puts the segments."""
    u, v = _unit(a), _unit(b)
    c = _dot(u, v)
    d = [v[i] - u[i] for i in range(3)] if c >= 0 else [v[i] + u[i] for i in range(3)]
    du = _dot(d, u)
    p = [d[i] - du * u[i] for i in range(3)]
    s = _norm(p)
    I = _eye()
    if s < 1e-300:
        if c >= 0:
            return I
        k = min(range(3), key=lambda i: abs(u[i]))
        h = [0.0, 0.0, 0.0]
        h[k] = 1.0
        hu = _dot(h, u)
        h = _unit([h[i] - hu * u[i] for i in range(3)])
        O = _outer_sum([(-2.0, u, u), (-2.0, h, h)])
        return [[I[i][j] + O[i][j] for j in range(3)] for i in range(3)]
    e1 = u
    e2 = [p[i] / s for i in range(3)]
    e12 = _dot(e2, e1)
    e2 = _unit([e2[i] - e12 * e1[i] for i in range(3)])
    r = math.hypot(c, s)
    c, s = c / r, s / r
    O = _outer_sum([(c - 1.0, e1, e1), (c - 1.0, e2, e2), (s, e2, e1), (-s, e1, e2)])
    return [[I[i][j] + O[i][j] for j in range(3)] for i in range(3)]


def _angle(a, b):
    """degrees between two non-zero vectors."""
    c = _dot(a, b) / (_norm(a) * _norm(b))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


# ---------------------------------------------------------------- reading a pose

def _is_vec(v):
    return (isinstance(v, (list, tuple)) and len(v) == 3
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in v))


def _is_mat(v):
    return isinstance(v, (list, tuple)) and len(v) == 3 and all(_is_vec(r) for r in v)


def _copy_entry(v):
    if _is_mat(v):
        return [[float(x) for x in r] for r in v]
    if isinstance(v, (list, tuple)):
        return [x for x in v]
    if hasattr(v, "tolist"):                     # a numpy array
        return v.tolist()
    return v


def _check_joints(keys, what="pose"):
    bad = sorted(str(k) for k in keys if k not in POSE_JOINTS)
    if bad:
        raise ValueError(f"{what}: {bad} not a pose joint; the pose joints are {', '.join(POSE_JOINTS)}")


def _unknown_name(name):
    close = difflib.get_close_matches(str(name), list(POSES), n=1, cutoff=0.0)
    hint = f" (closest: {close[0]!r})" if close else ""
    return ValueError(f"unknown pose {name!r}{hint}; the poses are {', '.join(names())}")


def _as_pose(p):
    """a pose name or a pose dict -> a fresh pose dict (validated keys)."""
    if isinstance(p, str):
        if p not in POSES:
            raise _unknown_name(p)
        return {k: _copy_entry(v) for k, v in POSES[p]["pose"].items()}
    if isinstance(p, dict):
        _check_joints(p)
        return {k: _copy_entry(v) for k, v in p.items()}
    raise ValueError(f"a pose is a pose name ({', '.join(names())}) or a dict {{pose joint: [x, y, z]}}, "
                     f"got {type(p).__name__}")


def _group(group):
    if group not in GROUPS:
        raise ValueError(f"unknown group {group!r}; the groups are {', '.join(GROUPS)}")
    return GROUPS[group]


# ---------------------------------------------------------------- the API

def names():
    """Every pose name in POSES, sorted."""
    return sorted(POSES)


def pose(name, **overrides):
    """A deep copy of POSES[name]["pose"], with each override replacing or adding a joint
    (None removes it). pose("walk", head=[0.3, 1, 0])."""
    if not isinstance(name, str) or name not in POSES:
        raise _unknown_name(name)
    _check_joints(overrides, "pose() override")
    p = _as_pose(name)
    for k, v in overrides.items():
        if v is None:
            p.pop(k, None)
        else:
            p[k] = _copy_entry(v)
    return p


def _swap(k):
    if k.startswith("l_"):
        return "r_" + k[2:]
    if k.startswith("r_"):
        return "l_" + k[2:]
    return k


def mirror(p):
    """The pose with left and right swapped: l_ <-> r_ and every direction's x negated."""
    p = _as_pose(p)
    out = {}
    for k, v in p.items():
        if _is_mat(v):
            S = [-1.0, 1.0, 1.0]
            v = [[S[i] * v[i][j] * S[j] for j in range(3)] for i in range(3)]
        elif isinstance(v, list) and len(v) == 3:
            v = [-v[0], v[1], v[2]]
        out[_swap(k)] = v
    return out


def only(p, group):
    """The joints of `group` only (see GROUPS)."""
    keep = _group(group)
    return {k: v for k, v in _as_pose(p).items() if k in keep}


def without(p, group):
    """Every joint except those of `group` (see GROUPS)."""
    drop = _group(group)
    return {k: v for k, v in _as_pose(p).items() if k not in drop}


def combine(*ps):
    """One pose from several; for a joint in more than one, the later pose wins."""
    out = {}
    for p in ps:
        out.update(_as_pose(p))
    return out


def _slerp(a, b, t):
    u, v = _unit(a), _unit(b)
    c = max(-1.0, min(1.0, _dot(u, v)))
    if c > 1.0 - 1e-15:
        return _unit([u[i] + t * (v[i] - u[i]) for i in range(3)])
    if c < -1.0 + 1e-12:                             # opposite: choose the great circle (see docstring)
        for w in ([0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]):
            if abs(_dot(w, u)) < 0.9:
                break
        wu = _dot(w, u)
        q = _unit([w[i] - wu * u[i] for i in range(3)])
        th = math.pi * t
        return _unit([math.cos(th) * u[i] + math.sin(th) * q[i] for i in range(3)])
    om = math.acos(c)
    so = math.sin(om)
    wa, wb = math.sin((1.0 - t) * om) / so, math.sin(t * om) / so
    return _unit([wa * u[i] + wb * v[i] for i in range(3)])


def blend(a, b, t):
    """The pose a fraction t (0..1) of the way from a to b, per joint along the great circle."""
    a, b = _as_pose(a), _as_pose(b)
    if not (isinstance(t, (int, float)) and not isinstance(t, bool) and 0.0 <= t <= 1.0):
        raise ValueError(f"blend(): t must be a number from 0 to 1, got {t!r}")
    out = {}
    for k in POSE_JOINTS:
        if k not in a and k not in b:
            continue
        va, vb = a.get(k, list(REST_DIRECTION[k])), b.get(k, list(REST_DIRECTION[k]))
        for side, v in (("a", va), ("b", vb)):
            if not _is_vec(v) or _norm(v) == 0:
                raise ValueError(f"blend(): {side}[{k!r}] must be a non-zero direction [x, y, z] "
                                 f"(blend does not take rotations), got {v!r}")
        if t == 0:
            out[k] = _unit(va)
        elif t == 1:
            out[k] = _unit(vb)
        else:
            out[k] = _slerp(va, vb, t)
    return out


def _stature(stature):
    if isinstance(stature, bool) or not isinstance(stature, (int, float)) or not stature > 0 \
            or not math.isfinite(stature):
        raise ValueError(f"stature must be a positive number (metres, say), got {stature!r}")
    return float(stature)


def joints(p, stature=1.75, root=None, proportions=None):
    """{joint: [x, y, z]} for the 18 BODY-18 joints of the posed figure (via scene_nd.shapes.body18).
    proportions {measure: factor}: another build (scene_nd.BODY18_PROPORTIONS; 1.0 = the average)."""
    from .scene_nd import shapes as sh             # numpy is needed from here on only
    pz = _as_pose(p)
    fig = sh.body18(_stature(stature), pz, root, proportions)
    return {k: [float(x) for x in v] for k, v in fig["joints"].items()}


def _contact_of(p, contact):
    if contact is None:
        contact = POSES[p]["contact"] if isinstance(p, str) and p in POSES else "feet"
    if contact not in CONTACTS:
        raise ValueError(f"unknown contact {contact!r}; the contacts are {', '.join(CONTACTS)}")
    return contact


def root_for(p, stature=1.75, contact=None, height=None, proportions=None):
    """[x, y, z]: the pelvis position that rests the figure on a surface at y = height (x = z = 0).
    proportions: the figure's build, when it is not the average one (longer legs stand higher)."""
    s = _stature(stature)
    contact = _contact_of(p, contact)
    if height is not None and (isinstance(height, bool) or not isinstance(height, (int, float))
                               or not math.isfinite(height)):
        raise ValueError(f"height must be a number (the surface's y), got {height!r}")
    j = joints(p, s, None, proportions)                # pelvis at its rest height
    y0 = REST_PELVIS * s
    if proportions:
        from .scene_nd import shapes as sh
        y0 = float(sh.body18_rest(proportions)["pelvis"][1]) * s
    if contact == "feet" or (contact == "seat" and height is None):
        low = min(j["l_ankle"][1], j["r_ankle"][1])
        y_feet = y0 + (ANKLE_ABOVE_SOLE * s + (0.0 if height is None else float(height)) - low)
        if contact == "feet":
            return [0.0, y_feet, 0.0]
        return [0.0, max(PELVIS_ABOVE_SEAT * s, y_feet), 0.0]
    h = 0.0 if height is None else float(height)
    if contact == "seat":
        return [0.0, h + PELVIS_ABOVE_SEAT * s, 0.0]
    if contact == "knees":
        low = min(j["l_knee"][1], j["r_knee"][1])
        return [0.0, y0 + (KNEE_ABOVE_FLOOR * s + h - low), 0.0]
    low = min(v[1] for v in j.values())
    return [0.0, y0 + (BODY_ABOVE_FLOOR * s + h - low), 0.0]


def figure(p="stand", stature=1.75, contact=None, height=None, proportions=None, **overrides):
    """A crane-scene/1 body18 skeleton shape in pose p, resting on its surface (see root_for).
    proportions {measure: factor} gives it another build and keeps it resting on that surface."""
    s = _stature(stature)
    contact = _contact_of(p, contact)
    pz = _as_pose(p)
    _check_joints(overrides, "figure() override")
    for k, v in overrides.items():
        if v is None:
            pz.pop(k, None)
        else:
            pz[k] = _copy_entry(v)
    shape = {"type": "skeleton", "rig": "body18", "stature": s, "pose": pz,
             "root": root_for(pz, s, contact, height, proportions)}
    if proportions:
        shape["proportions"] = {k: float(v) for k, v in proportions.items()}
    return shape


# ---------------------------------------------------------------- effective directions, warnings

def _effective(p):
    """({joint: unit direction the segment really points}, [problems]) for a pose dict, carrying
    a missing joint with the segment above it, as body18 does. Never raises."""
    world, dirs, problems = {}, {}, []
    for k in sorted(set(p) - set(POSE_JOINTS), key=str):
        problems.append(f"{k}: not a pose joint (the pose joints are {', '.join(POSE_JOINTS)}); ignored")
    for j in POSE_JOINTS:
        Rp = world[_PARENT[j]] if j in _PARENT else _eye()
        spec = p.get(j)
        R = Rp
        if spec is not None:
            if hasattr(spec, "tolist"):
                spec = spec.tolist()
            if _is_vec(spec):
                if _norm(spec) == 0:
                    problems.append(f"{j}: a direction of zero length points nowhere; give any non-zero "
                                    f"[x, y, z] (rest is {list(REST_DIRECTION[j])})")
                else:
                    R = _rot_between(REST_DIRECTION[j], spec)
            elif _is_mat(spec):
                R = _matmul(Rp, [[float(x) for x in r] for r in spec])
            else:
                problems.append(f"{j}: {spec!r} is neither a direction [x, y, z] nor a 3 x 3 rotation; "
                                f"treated as rest")
        world[j] = R
        dirs[j] = _unit(_matvec(R, REST_DIRECTION[j]))
    return dirs, problems


def warnings(p):
    """Advisory list of plain strings; [] when nothing looks wrong. Never raises."""
    try:
        if isinstance(p, str):
            if p not in POSES:
                return [str(_unknown_name(p))]
            p = POSES[p]["pose"]
        if not isinstance(p, dict):
            return [f"not a pose: expected a pose name or a dict {{pose joint: [x, y, z]}}, got {type(p).__name__}"]
        d, out = _effective(p)
        # (1) folded past FOLD_MAX
        for upper, lower, what in (("l_shoulder", "l_elbow", "left elbow"), ("r_shoulder", "r_elbow", "right elbow"),
                                   ("l_hip", "l_knee", "left knee"), ("r_hip", "r_knee", "right knee")):
            a = _angle(d[upper], d[lower])
            if a > FOLD_MAX:
                out.append(f"{lower}: the {what} is folded {a:.0f} degrees (upper and lower segment "
                           f"directions); a real joint stops near {FOLD_MAX:.0f}")
        # (2) a knee bending forward
        for hip, knee, what in (("l_hip", "l_knee", "left knee"), ("r_hip", "r_knee", "right knee")):
            th, sh = d[hip], d[knee]
            bend = _angle(th, sh)
            if bend <= KNEE_FORWARD_MIN_BEND:
                continue
            back = _matvec(_rot_between(REST_DIRECTION[hip], th), [0.0, 0.0, -1.0])
            st = _dot(sh, th)
            perp = [sh[i] - st * th[i] for i in range(3)]
            if _norm(perp) < 1e-12:
                continue
            c = _dot(perp, back) / _norm(perp)
            if c < -0.5:
                ang = math.degrees(math.acos(max(-1.0, min(1.0, c))))
                out.append(f"{knee}: the {what} bends FORWARD by {bend:.0f} degrees (the shin swings "
                           f"{ang:.0f} degrees away from the back of the thigh); a knee only bends the "
                           f"shin backward, behind the thigh")
        # (3) a thigh too far behind straight down
        for hip, what in (("l_hip", "left thigh"), ("r_hip", "right thigh")):
            v = d[hip]
            if v[2] < 0:
                behind = math.degrees(math.atan2(-v[2], -v[1]))
                if behind > THIGH_BACK_MAX:
                    out.append(f"{hip}: the {what} points {behind:.0f} degrees behind straight down; "
                               f"a hip extends to about {THIGH_BACK_MAX:.0f}")
        # (4) head off the torso
        a = _angle(d["head"], d["torso"])
        if a > HEAD_OFF_TORSO_MAX:
            out.append(f"head: {a:.0f} degrees away from the torso's direction; a neck turns the head "
                       f"up to about {HEAD_OFF_TORSO_MAX:.0f}")
        return out
    except Exception as e:                              # advisory: never raise
        return [f"could not check this pose: {e}"]


# ---------------------------------------------------------------- describe

def _arm_words(up, fore):
    """words for an arm whose upper arm and forearm directions are given in the TORSO's frame."""
    x, y, z = abs(up[0]), up[1], up[2]
    down = _angle(up, [0.0, -1.0, 0.0])
    if y > 0.7:
        where = "raised overhead"
    elif down < 12:
        where = "at the side"
    elif down < 50 and z >= x:
        where = "swung forward" if z > 0 else "swung back"
    elif down < 50 and -z >= x:
        where = "swung back"
    elif z > 0.6 and z >= x:
        where = "held forward"
    elif z < -0.5 and -z >= x:
        where = "held back"
    elif x > 0.5 and y < -0.4:
        where = "held out and down"
    elif x > 0.5:
        where = "held out to the side"
    else:
        where = "held down" if y < 0 else "raised"
    bend = _angle(up, fore)
    if bend > 30:
        where += (" with the forearm up" if fore[1] > 0.7 and up[1] < 0.7 else f" with the elbow bent {bend:.0f} degrees")
    return where


def _leg_words(th, sh, lying):
    bend = _angle(th, sh)
    if lying and th[2] > 0.9:
        w = "along the floor"
    elif th[1] < -0.985:
        w = "straight down"
    elif th[2] > 0 and _angle(th, [0.0, -1.0, 0.0]) > 60:
        w = "thigh forward"
    elif th[2] > 0:
        w = "stepping forward"
    else:
        w = "stepping back"
    if bend > 20:
        w += f", knee bent {bend:.0f} degrees"
    return w


def describe(p):
    """One plain sentence about the pose, read from its geometry: arms (relative to the torso),
    legs (relative to the pelvis), then the torso. "right arm raised overhead, left arm at the
    side; legs straight down; torso upright"."""
    p = _as_pose(p)
    d, _ = _effective(p)
    Rt = _rot_between(REST_DIRECTION["torso"], d["torso"])    # arms are read in the torso's frame
    Rti = [[Rt[j][i] for j in range(3)] for i in range(3)]
    t = d["torso"]
    lying = t[1] < 0.35
    arms = {}
    for side, s in (("right", "r_"), ("left", "l_")):
        arms[side] = _arm_words(_matvec(Rti, d[s + "shoulder"]), _matvec(Rti, d[s + "elbow"]))
    if arms["right"] == arms["left"]:
        arm_s = "both arms " + arms["right"].replace("at the side", "at the sides").replace(
            "the elbow", "the elbows").replace("the forearm", "the forearms")
    else:
        arm_s = f"right arm {arms['right']}, left arm {arms['left']}"
    legs = {side: _leg_words(d[s + "hip"], d[s + "knee"], lying) for side, s in (("right", "r_"), ("left", "l_"))}
    if legs["right"] == legs["left"]:
        w = legs["right"]
        leg_s = {"straight down": "legs straight"}.get(w, ("legs " + w).replace("legs thigh ", "thighs ").replace(
            "knee bent", "knees bent").replace("stepping", "both stepping"))
    else:
        leg_s = f"right leg {legs['right']}, left leg {legs['left']}"
    if lying:
        tor = "lying on the back" if t[2] < 0 else "lying face down"
    elif t[1] > 0.985:
        tor = "torso upright"
    else:
        lean = math.degrees(math.acos(max(-1.0, min(1.0, t[1]))))
        tor = f"torso leaning {'forward' if t[2] > abs(t[0]) else 'back' if -t[2] > abs(t[0]) else 'sideways'} {lean:.0f} degrees"
    return f"{arm_s}; {leg_s}; {tor}"
