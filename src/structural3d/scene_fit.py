"""scene_fit: a figure read from a PICTURE -> a posed 3D figure whose DEPTH is measured, not guessed.

scene_lift (the first lifter) fits the body18 rig to 2D joints alone. The picture then fixes every
joint ACROSS the line of sight and nothing along it: each limb segment has two readings (toward the
viewer, away from it) that draw the same two dots, and scene_lift's first choice was right for every
limb in about one figure in seven. This module adds the three things that were missing:

  * DEPTH EVIDENCE. A depth reading at each joint (from a point map such as MoGe's, metric; or from
    a relative-depth map such as Depth Anything's, known only up to a gain and an offset) decides
    which way a segment tilts, and by how much. Where there is none, or it is hidden or unreliable,
    the segment is still reported as ambiguous with both readings kept.
  * THE FIGURE'S OWN BUILD. Bone lengths are fitted (scene_nd BODY18_PROPORTIONS) under a prior
    toward the average figure, so a short upper arm is a short upper arm and not an arm pointing at
    the camera.
  * A TORSO TWIST and a HEAD TURN, so shoulders that are not square over the hips, and a face that
    looks aside, are fitted and not left as a residual.
It also takes the GROUND (a level plane in the camera's world, from scene_camera) as a soft
constraint: the lower foot stands on it and nothing goes through it.

    from structural3d import scene_fit as sf, scene_lift as lift, scene_project as sp

    people = lift.read_openpose(pose_json, 832, 1216)
    kp, conf = people[0]["keypoints"], people[0]["confidence"]
    depth = sf.joint_depths(points, kp, (832, 1216))             # points: (H, W, 3) camera-frame map, or (H, W) z
    fit = sf.figure_from_picture(kp, (832, 1216), camera=cam_record, depth=depth, ground=0.0, confidence=conf)
    fit["residual"]["mean_off_heads"], fit["depth"]["used"], fit["proportions"], fit["stature"]
    fit["segments"]["l_elbow"]             # {"direction", "other", "toward", "ambiguous", "evidence", "margin", ...}
    fit["pair"]                            # [the fit itself, the same figure with every AMBIGUOUS segment read the other way]
    record, info = sp.project(fit["scene"], fit["camera"]["id"])     # redraws the picture
    other = sf.flip(fit, ["l_elbow"])      # one segment read the other way
    J = sf.joints(fit)                     # {joint: [x, y, z]} in the scene's world: what scene_solid.figure_solids takes
    for alt in sf.alternatives(fit, limit=8): print(alt["flipped"], alt["score"])

joint_depths(depth_map, keypoints, size, kind="metric", radius=None, quantile=None) -> depth
    depth_map   (H, W, 3) camera-frame points (x right, y down, z forward; nan/inf = nothing), or
                (H, W) of z (kind "metric"), or (H, W) of relative NEARNESS (kind "disparity": larger
                = nearer, any gain and offset, what DepthAnythingV2Preprocessor draws). The map may
                be smaller than the picture; it is taken to cover the whole of it.
    keypoints   {joint: [x, y]} in PICTURE pixels;  size = (w, h) of the picture.
    radius      half-width of the window read at each joint, picture pixels. Default: 0.10 of the
                head height estimated from the keypoints (at least one map pixel).
    quantile    None (default): the surface UNDER the point: the median of the window's pixels that
                lie at the centre pixel's own depth (within 3 %), so a neighbouring limb in the window
                does not leak in. A number 0..1 instead takes that quantile of the whole window's
                depths (0.25 = its nearer side: a first version did this and read a far shin as the
                near leg beside it, 68 cm off).
    Returns {"kind": kind, "values": {joint: number}, "along": {segment: [[t, number], ...]} (the
             map read at 0.3, 0.5 and 0.7 of the way along each limb segment's line in the picture),
             "missing": [joints with no valid pixel], "radius": r, "quantile": q}: z for "metric",
             nearness for "disparity".

figure_from_picture(keypoints, size, camera=None, depth=None, ground=None, confidence=None,
                    stature=None, proportions="fit", fov=None, node_id="figure", sigma=None) -> fit
    keypoints   {joint: [x, y]}: BODY-18 names, picture pixels, y down. Required: neck, at least one
                shoulder and at least one hip (as scene_lift).
    camera      a crane-scene/1 camera record (e.g. scene_camera.camera_from_points(...)["camera"])
                or None: an ASSUMED camera, a level pinhole with `fov` degrees across the picture's
                WIDTH. fov=None (default): ASSUMED_FOV (50) degrees across the picture's LONGER side,
                the same rule scene_picture uses (50 across the width of a portrait picture is a
                very wide lens: 79 degrees top to bottom at 832 x 1216).
    depth       None, or what joint_depths returns (only "kind" and "values" are read).
    ground      None, or the height (world y) of a level ground plane in the CAMERA's world: the
                lower ankle is held 0.039 x stature above it (softly: a jump costs, it is not
                forbidden) and no joint may be below it. scene_camera's world has the ground at 0.
                Ignored with an assumed camera, whose ground is put under the lower ankle afterwards.
    stature     None: 1.75, except with METRIC depth, where it is fitted (the map's scale says how
                far the figure is, the picture then says how tall), under a weak prior at 1.70.
                A number: held.
    proportions "fit" (default) | None (the average figure, as scene_lift) | {measure: factor} (held).
    sigma       optional {"px": s, "depth": s, "proportion": s}: the noise each kind of evidence is
                weighed by: keypoints in head heights (default 0.04), depth as a fraction of the
                figure's distance (default 0.02 metric, 0.03 disparity), log-proportions (default 0.10).

    fit = {
      "scene", "node", "camera": as scene_lift (a valid crane-scene/1 scene with the figure and the
                  camera). The node's shape carries "proportions" when they differ from the average,
                  and its torso / head are written as rotation matrices when a twist or a head turn
                  was fitted (directions otherwise).
      "residual": {"mean_off_heads", "max_off_heads", "joints": {joint: off}, "head_px"} as scene_lift.
      "stature", "stature_source": "given" | "default" | "depth";  "height": how tall this build stands.
      "proportions": {measure: factor} (all eight), "proportions_source": "fit" | "average" | "given".
      "twist_deg": the shoulders' turn about the spine against the hips;  "head_turn_deg".
      "depth":    None, or {"kind", "used": [joints whose reading was believed], "outliers": {joint:
                  misfit in sigmas} (read but more than 3 sigma off: hidden behind something that is
                  not the figure, or the reading fell beside the limb), "hidden": [joints where the
                  fitted body's own nearest surface on that line of sight is another part (a forearm
                  over a hip, a hand over its own wrist), so the reading was not used for that
                  joint], "rms_sigma": misfit of the used ones, "sigma": depth
                  units, "gain", "offset": the map's fitted calibration (inverse depth = gain x value
                  + offset; gain 1 offset 0 for a metric map with a fitted stature), and for a
                  relative map "gain_spread": [lo, hi] (the gains that fit about as well) and
                  "inverted_suspected": True when the SAME map read as "larger = farther" explains
                  the figure far better: it is then probably a depth map, not a nearness map
                  (negate it, or pass 1 / depth). A weak check: it caught about one reversed map in
                  five and no right-way one (30 scenes each): believe a True, do not lean on a False.
                  "inverted_costs": [misfit as given, misfit reversed], before refinement.}.
      "segments": {pose_joint: {"direction", "other", "toward", "fitted" as scene_lift;
                  "evidence": "depth" | "anatomy" | "none": what told the two readings apart;
                  "margin": how much worse the other reading scores (in squared sigmas; 0 = a coin;
                  None when the segment has no other reading: the head, an unfitted segment);
                  "ambiguous": the other reading exists, differs by more than 10 degrees and is
                  less than AMBIG_MARGIN worse: KEEP BOTH (fit["pair"]).}}
      "pair":     [fit, mirror]: mirror = the fit with every ambiguous segment flipped (the fit
                  itself again when nothing is ambiguous). mirror["flipped"] lists the segments that
                  did turn (an ambiguous segment whose other reading cannot be reached with the
                  rest turned stays, and is not listed). Neither has a "pair" of its own.
      "ambiguous": [segments], "flipped": [], "facing", "assumed", "used", "missing", "score": the
                  figure's total misfit (squared sigmas: keypoints + depth + priors + anatomy).
      "converged": False when the last refinement stopped at its step limit instead of settling
                  (the figure is then the best found so far: look at its residual before using it).
      "keypoints", "size", "confidence", "camera_source", "fov", "inputs": kept for flip() / alternatives().
    }

joints(fit) -> {joint: [x, y, z]}: the fitted figure's 18 joints in the scene's WORLD, as the record
    draws them (node transform, pose, stature and build applied).

flip(fit, segments) -> a new fit with those segments read the other way (their far ends moved along
    their own lines of sight; what hangs below re-solved keeping its own reading where it can), then
    everything else refined on the keypoints with the turned segments HELD and the depth readings of
    the moved joints left out. new["flipped"] lists what turned. ValueError for a segment with no
    other reading (naming the ones that have one), and for one whose other reading cannot be reached
    on this figure: a flip never comes back unturned.

alternatives(fit, limit=8) -> [fit, ...]: the fit first, then other readings, each with "flipped"
    and its OWN "score" (its total misfit after refinement, on the same scale as the fit's), best
    first. Candidates are all combinations of the limbs' readings (as scene_lift), ranked before
    refinement by depth misfit + anatomy; the best limit - 1 are refined and then ordered by their
    own scores. An alternative can score BETTER than the fit: the fit's choice was made limb by limb.

Method. (1) Rays through the keypoints. (2) The core (pelvis, hips, torso, shoulders) from eight
starts (four headings x torso toward/away), each refined on keypoints + depth; best score wins.
(3) For a relative-depth map the gain is not known: a short search over gains, each scored by how
well the limbs' best readings then agree with the map; the offset follows from the pelvis. (4) Each
limb: its (up to) four closed-form readings scored by depth misfit + anatomy (scene_lift's table);
the best is taken. (5) Everything refined together (scipy least_squares): keypoints, depth (a
redescending loss: a reading far off stops pulling, sooner when it is NEARER than the model expects),
the build's prior, the ground, anatomy, weak priors on the twist and the head turn. (6) The fitted
figure is given its solids (scene_solid) and every reading's line of sight is cast at them: the
reading's skin offset is taken from that, a reading whose first surface is another part is set
aside, and each limb's readings are scored again by how well the WHOLE BODY then explains the map
(a shin hidden behind the other leg is explained by the leg in front, not excused). Steps 5 and 6
repeat up to three times. (7) Every segment's other reading is scored the same way on the final figure.

Not exactly scale-free: with a metric map the stature has a weak prior at 1.70, so the same picture
with its map scaled by 1.2 gives a figure 1.2 times as tall (to 1 %) whose SETTLED limbs keep their
directions, while an ambiguous limb, which is a coin, can land the other way (measured).

Limits, plainly. A depth map sees SURFACES: a joint's reading is its skin, nearer than the joint
centre by about the limb's radius (allowed for), and a hidden joint reads whatever hides it (set
aside when the body itself hides it; otherwise caught only as an outlier). The solids are a
mannequin's: loose clothes, long hair or a held object read as body. A relative map's
gain is fitted from the figure itself and is weakly held: with few tilted limbs it is a guess and
"depth" says so (gain_spread). The rig still has fixed shoulder and hip joints (no shrug, no pelvis
tilt beyond the node's roll), no spine bend, and hands and feet are not modelled. One figure per call.
"""

import itertools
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
from . import scene_lift as lift      # noqa: E402
from . import scene_solid as so       # noqa: E402
from .scene_nd import shapes as sh, transform as tf      # noqa: E402

__all__ = ["joint_depths", "figure_from_picture", "joints", "flip", "alternatives", "assumed_fov", "POSE_JOINTS", "JOINTS",
           "SURFACE", "ASSUMED_FOV"]

JOINTS = lift.JOINTS
POSE_JOINTS = lift.POSE_JOINTS
FACE = lift.FACE
_ALL = JOINTS + ("pelvis",)
_IDX = {k: i for i, k in enumerate(_ALL)}
_Y = np.array([0.0, 1.0, 0.0])
_DOWN = np.array([0.0, -1.0, 0.0])
_TOPS = ("l_shoulder", "r_shoulder", "l_hip", "r_hip")
_LOW = {"l_shoulder": "l_elbow", "r_shoulder": "r_elbow", "l_hip": "l_knee", "r_hip": "r_knee"}
_SEG_JOINTS = lift._SEG_JOINTS
_PROP_OF = {"l_shoulder": "upper_arm", "r_shoulder": "upper_arm", "l_elbow": "forearm", "r_elbow": "forearm",
            "l_hip": "thigh", "r_hip": "thigh", "l_knee": "shin", "r_knee": "shin"}
PROPS = tuple(sh.BODY18_PROPORTIONS)
HEAD = lift.HEAD
ANKLE = lift.ANKLE

#: how far in FRONT of each joint centre its skin is, as a fraction of stature (a depth map reads the
#: skin). From the same general limb girths as scene_solid; written from memory, not read at a source.
SURFACE = {"nose": 0.0, "l_eye": 0.003, "r_eye": 0.003, "l_ear": 0.0, "r_ear": 0.0, "neck": 0.034,
           "l_shoulder": 0.029, "r_shoulder": 0.029, "l_elbow": 0.023, "r_elbow": 0.023,
           "l_wrist": 0.016, "r_wrist": 0.016, "l_hip": 0.050, "r_hip": 0.050,
           "l_knee": 0.031, "r_knee": 0.031, "l_ankle": 0.022, "r_ankle": 0.022}
#: joint_depths: window pixels within this share of the centre pixel's depth (metric), or of the map's
#: 5..95 % range (disparity), are the same surface as the centre and are averaged with it
SAME_SURFACE = 0.03
#: the same for points ALONG a limb (its radius), and where along each limb the map is read as well
_MID_RHO = {"l_shoulder": 0.026, "r_shoulder": 0.026, "l_elbow": 0.020, "r_elbow": 0.020,
            "l_hip": 0.043, "r_hip": 0.043, "l_knee": 0.027, "r_knee": 0.027}
MID_T = (0.3, 0.5, 0.7)
#: priors that keep the two extra turns honest: a twist is rarely more than ~20 degrees, a head turn ~35
SIGMA_TWIST = math.radians(20.0)
SIGMA_TURN = math.radians(35.0)
#: the assumed camera's field of view, degrees across the picture's LONGER side
ASSUMED_FOV = 50.0
#: a relative map read the other way round must beat the given reading by this much (squared sigmas) to be suspected
_INVERTED_MARGIN = 9.0
#: ... and score under this share of it. Measured on 30 scenes: with these two bars a right-way map
#: was never flagged (0 of 30; with the margin alone 9 of 100 were) and a reversed one was flagged in about
#: one case in five. So: a flag is to be believed, silence proves nothing.
_INVERTED_RATIO = 0.6
#: default noise scales (see figure_from_picture's sigma)
SIGMA_PX_HEADS = 0.04
SIGMA_DEPTH = {"metric": 0.02, "disparity": 0.03}
SIGMA_PROPORTION = 0.10
SIGMA_GROUND = 0.03             # x stature
STATURE_PRIOR = (1.70, 0.20)    # metres, log-sigma: only with metric depth
#: a depth misfit beyond this many sigmas stops pulling (and is listed as an outlier past OUTLIER)
_ROBUST_C = 3.0
_ROBUST_NEAR, _ROBUST_FAR = 2.0, 4.0
#: a reading whose own-body surface (ray-cast on the fitted figure) is this much x stature in front of
#: the joint is a reading of ANOTHER part (a forearm over a hip, a hand over its own wrist): not used
OCCLUDED = 0.12
OUTLIER = 3.0
#: the other reading is "ambiguous" when it scores less than this much worse (squared sigmas) ...
AMBIG_MARGIN = 4.0
#: ... and differs by more than this many degrees
AMBIG_DEG = 10.0
_FLIP_TURNED = 6.0              # degrees (in the world) a segment must have moved to count as flipped
_FLIP_SLIDE = 12.0              # degrees a turned segment may move in flip's last, free refinement
_W_ANAT = 6.0                   # sigmas per unit of scene_lift's anatomical penalty
_W_PLANE = 0.35                 # sigmas for a segment pointing straight along the line of sight, without depth
_NORM_W = 30.0
_GAINS = 13                     # gains searched for a relative map
_MISS = 1.0                     # sigmas for a reading the fitted body is not under at all
_MID_W = 0.7                    # a reading along a limb weighs this much of a reading at a joint (they overlap)


# ---------------------------------------------------------------------------------------------------
# reading a depth map at the joints
# ---------------------------------------------------------------------------------------------------

def _head_px_2d(kp):
    """A head height in pixels from the keypoints alone (for window sizes only)."""
    c = []
    if "nose" in kp and "neck" in kp:
        c.append(1.4 * math.dist(kp["nose"], kp["neck"]))
    hips = [kp[k] for k in ("l_hip", "r_hip") if k in kp]
    if hips and "neck" in kp:
        mid = np.mean(np.asarray(hips, dtype=float), axis=0)
        c.append(float(np.linalg.norm(mid - np.asarray(kp["neck"], dtype=float))) * HEAD / 0.288)
    if "l_shoulder" in kp and "r_shoulder" in kp:
        c.append(math.dist(kp["l_shoulder"], kp["r_shoulder"]) * HEAD / 0.200 * 0.8)
    return max(c) if c else 40.0


def joint_depths(depth_map, keypoints, size, kind="metric", radius=None, quantile=None):
    """The depth map read at each joint: see the module docstring."""
    if kind not in ("metric", "disparity"):
        raise ValueError(f"joint_depths: kind must be 'metric' or 'disparity', got {kind!r}")
    M = np.asarray(depth_map, dtype=float)
    if M.ndim == 3 and M.shape[2] == 3:
        if kind != "metric":
            raise ValueError("joint_depths: a point map (H, W, 3) is metric; pass kind='metric'")
        M = M[..., 2]
    if M.ndim != 2:
        raise ValueError(f"joint_depths: the map must be (H, W) or (H, W, 3); got shape {M.shape}")
    w, h = float(size[0]), float(size[1])
    if not (w > 0 and h > 0):
        raise ValueError(f"joint_depths: size must be (w, h) of the picture, got {size!r}")
    if not isinstance(keypoints, dict):
        raise ValueError(f"joint_depths: keypoints must be {{joint: [x, y]}}, got {type(keypoints).__name__}")
    for k, v in keypoints.items():
        try:
            good = len(v) == 2 and all(math.isfinite(float(c)) for c in v)
        except (TypeError, ValueError):
            good = False
        if not good:
            raise ValueError(f"joint_depths: keypoints[{k!r}] must be [x, y] (two finite numbers), got {v!r}")
    if quantile is not None and not (0.0 <= float(quantile) <= 1.0):
        raise ValueError(f"joint_depths: quantile must be None or in 0..1, got {quantile!r}")
    H, W = M.shape
    sx, sy = W / w, H / h
    r = float(radius) if radius is not None else 0.10 * _head_px_2d(keypoints)
    rx, ry = max(1, int(round(r * sx))), max(1, int(round(r * sy)))
    valid = np.isfinite(M) & ((M > 0) if kind == "metric" else True)
    values, missing = {}, []
    q = None if quantile is None else (float(quantile) if kind == "metric" else 1.0 - float(quantile))
    if valid.any():
        lo, hi = np.quantile(M[valid], [0.05, 0.95])
        band_abs = SAME_SURFACE * float(hi - lo)
    else:
        band_abs = 0.0

    def at(p):
        i, j = int(math.floor(float(p[0]) * sx)), int(math.floor(float(p[1]) * sy))
        if not (0 <= i < W and 0 <= j < H):
            return None
        win = M[max(0, j - ry): j + ry + 1, max(0, i - rx): i + rx + 1]
        ok = valid[max(0, j - ry): j + ry + 1, max(0, i - rx): i + rx + 1]
        if not ok.any():
            return None
        if q is not None:
            return float(np.quantile(win[ok], q))
        # the surface under the point itself: the window's pixels at the centre pixel's own depth
        if valid[j, i]:
            c = M[j, i]
        else:
            jj, ii = np.nonzero(ok)
            n = int(np.argmin((jj - min(j, ry)) ** 2 + (ii - min(i, rx)) ** 2))
            c = win[jj[n], ii[n]]
        band = SAME_SURFACE * abs(c) if kind == "metric" else band_abs
        same = ok & (np.abs(win - c) <= band)
        return float(np.median(win[same])) if same.any() else float(c)
    for k, p in keypoints.items():
        v = at(p)
        if v is None:
            missing.append(k)
            continue
        values[k] = v
    along = {}
    for seg, (ja, jb) in _SEG_JOINTS.items():
        if seg not in _MID_RHO or ja not in keypoints or jb not in keypoints:
            continue
        pa, pb = np.asarray(keypoints[ja], dtype=float), np.asarray(keypoints[jb], dtype=float)
        got = []
        for t in MID_T:
            v = at(pa + t * (pb - pa))
            if v is not None:
                got.append([t, v])
        if got:
            along[seg] = got
    return {"kind": kind, "values": values, "along": along, "missing": sorted(missing), "radius": round(r, 3),
            "quantile": None if quantile is None else float(quantile)}


# ---------------------------------------------------------------------------------------------------
# the rig with a build, a twist and a head turn (verified against shapes.body18 by the tests)
# ---------------------------------------------------------------------------------------------------

def _roty(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rest_offsets(props):
    """Everything FK needs from the rest figure of a build, as fractions of stature."""
    R = sh.body18_rest(props)
    pel = R["pelvis"]
    off = {"neck": R["neck"] - pel, "l_hip": R["l_hip"] - pel, "r_hip": R["r_hip"] - pel,
           "l_shoulder": R["l_shoulder"] - R["neck"], "r_shoulder": R["r_shoulder"] - R["neck"]}
    for k in FACE:
        off[k] = R[k] - R["neck"]
    L = {j: float(np.linalg.norm(R[b] - (pel if a == "pelvis" else R[a]))) for j, (a, b) in _SEG_JOINTS.items()}
    return off, L


def _rot_torso(st):
    R = lift._rotb(_Y, st["dirs"]["torso"])
    return R @ _roty(st["twist"]) if st["twist"] else R


def _rot_head(st, Rt):
    if "head" not in st["dirs"]:
        return Rt
    R = lift._rotb(_Y, st["dirs"]["head"])
    return R @ _roty(st["turn"]) if st["turn"] else R


def _effective(st):
    """Every pose joint's direction in the figure frame, as body18 builds them (missing ones default)."""
    Rt = _rot_torso(st)
    Rh = _rot_head(st, Rt)
    D = {}
    d = st["dirs"]
    for j in POSE_JOINTS:
        if j == "torso":
            D[j] = Rt @ _Y
        elif j == "head":
            D[j] = Rh @ _Y
        elif j in d:
            v = np.asarray(d[j], dtype=float)
            D[j] = v / math.sqrt(float(v @ v))
        elif j.endswith("_shoulder"):
            D[j] = Rt @ _DOWN
        elif j.endswith("_hip"):
            D[j] = _DOWN.copy()
        else:
            D[j] = D[lift._PARENT[j]]
    return Rt, Rh, D


def _local(st):
    """(19, 3): joints (JOINTS order, then the pelvis) relative to the pelvis, figure frame, scene units."""
    off, L = st["rest"]
    Rt, Rh, D = _effective(st)
    P = np.zeros((len(_ALL), 3))
    P[_IDX["l_hip"]], P[_IDX["r_hip"]] = off["l_hip"], off["r_hip"]
    neck = Rt @ off["neck"]
    P[_IDX["neck"]] = neck
    for k in ("l_shoulder", "r_shoulder"):
        P[_IDX[k]] = neck + Rt @ off[k]
    for k in FACE:
        P[_IDX[k]] = neck + Rh @ off[k]
    for side in "lr":
        e = P[_IDX[side + "_shoulder"]] + L[side + "_shoulder"] * D[side + "_shoulder"]
        P[_IDX[side + "_elbow"]] = e
        P[_IDX[side + "_wrist"]] = e + L[side + "_elbow"] * D[side + "_elbow"]
        k_ = P[_IDX[side + "_hip"]] + L[side + "_hip"] * D[side + "_hip"]
        P[_IDX[side + "_knee"]] = k_
        P[_IDX[side + "_ankle"]] = k_ + L[side + "_knee"] * D[side + "_knee"]
    return P * st["s"]


def _R0(st):
    return tf.rot_euler(st["yaw"], 0.0, st["roll"], degrees=False)


def _world(st):
    return _local(st) @ _R0(st).T + st["P"]


def _with_props(st, props):
    return dict(st, props=dict(props), rest=_rest_offsets(props))


# ---------------------------------------------------------------------------------------------------
# the problem: what is observed, what is free
# ---------------------------------------------------------------------------------------------------

def _problem(cam, obs, conf, depth, ground, sig, fit_props, fit_s, s0, free, fit_scale):
    names = [k for k in JOINTS if k in obs]
    w = np.array([float(min(1.0, max(0.05, conf.get(k, 1.0)))) if conf else 1.0 for k in names])
    pr = {"cam": cam, "names": names, "idx": np.array([_IDX[k] for k in names]), "q": np.array([obs[k] for k in names]),
          "w": w, "free": free, "fit_props": bool(fit_props), "fit_s": bool(fit_s), "s0": float(s0),
          "ground": None if ground is None else float(ground), "sig": sig, "kind": None, "fit_scale": bool(fit_scale),
          "fit_gain": False, "plane_w": _W_PLANE, "face": [k for k in FACE if k in obs],
          "mt": np.zeros(0), "mseg": [], "mw": np.zeros(0)}
    if depth is not None and depth.get("values"):
        dn = [k for k in names if k in depth["values"] and np.isfinite(depth["values"][k])]
        if dn:
            pr["kind"] = depth["kind"]
            pr["dnames"] = dn
            pr["didx"] = np.array([_IDX[k] for k in dn])
            pr["dval"] = np.array([float(depth["values"][k]) for k in dn])
            pr["dw"] = np.ones(len(dn))
            pr["rho"] = np.array([SURFACE[k] for k in dn])
            pr["rho0"], pr["mrho0"] = pr["rho"].copy(), np.zeros(0)
            pr["fit_gain"] = depth["kind"] == "disparity"
            ma, mb, mt, mv, mr, ms = [], [], [], [], [], []
            for seg, rows in (depth.get("along") or {}).items():
                ja, jb = _SEG_JOINTS[seg]
                if seg not in _MID_RHO or ja not in obs or jb not in obs:
                    continue
                for t, v in rows:
                    if np.isfinite(v):
                        ma.append(_IDX[ja]); mb.append(_IDX[jb]); mt.append(float(t)); mv.append(float(v))
                        mr.append(_MID_RHO[seg]); ms.append(seg)
            pr["ma"], pr["mb"] = np.array(ma, dtype=int), np.array(mb, dtype=int)
            pr["mt"], pr["mval"], pr["mrho"], pr["mseg"] = np.array(mt), np.array(mv), np.array(mr), ms
            pr["mw"] = np.ones(len(ms))
            inv = {v: k for k, v in _IDX.items()}
            pr["mq"] = np.array([np.asarray(obs[inv[a_]], dtype=float) + t * (np.asarray(obs[inv[b_]], dtype=float)
                                 - np.asarray(obs[inv[a_]], dtype=float)) for a_, b_, t in zip(ma, mb, mt)]).reshape(-1, 2)
            pr["rho0"], pr["mrho0"] = pr["rho"].copy(), pr["mrho"].copy()
    return pr


def _depth_of(cam, X):
    """How deep X is, in the SAME measure a depth map holds: the camera-frame z (the coordinate along the
    camera's forward axis), which is what a point map's [..., 2] (MoGe, scene_solid.pointmap) and joint_depths'
    "metric" values are, and what a relative (disparity) map is affine in. NOT the distance from the eye
    (nd.Camera.depth for a central camera): the two differ by z * (1 / cos(angle off the axis) - 1), which at the
    top of a portrait frame (~23 degrees off-axis) is ~15 cm at 1.7 m, always toward the camera. Comparing the
    distance with the map's z put every head 1 to 27 cm (median ~10) in front of the real face on ten real
    pictures (found and fixed there). A parallel camera keeps nd's
    measure (its depth is already a coordinate along the view axis)."""
    if getattr(cam, "central", False):
        return (np.asarray(X, dtype=float) - np.asarray(cam.c, dtype=float)) @ np.asarray(cam.forward, dtype=float)
    return np.asarray(cam.depth(X), dtype=float)


def _depth_resid(pr, st, X, raw=False):
    """Depth misfit per read joint, in sigmas (redescending unless raw)."""
    z = _depth_of(pr["cam"], X[pr["didx"]]) - pr["rho"] * st["s"]
    z = np.where(z > 1e-6, z, 1e-6)
    inv = 1.0 / z
    if pr["kind"] == "metric":
        target = 1.0 / (pr["dval"] * st["kappa"])
    else:
        target = st["gain"] * pr["dval"] + st["offset"]
    r = (inv - target) * pr["zref"] ** 2 / pr["sz"]
    r = np.where(np.isfinite(r), r, 1e3)
    if raw:
        return r
    r = pr["dw"] * _robust(r)
    if len(pr["mt"]):
        Xm = X[pr["ma"]] + pr["mt"][:, None] * (X[pr["mb"]] - X[pr["ma"]])
        rm = _MID_W * pr["mw"] * _inv_resid(pr, st, Xm, pr["mrho"], pr["mval"])
        r = np.concatenate([r, rm])
    return r


def _inv_resid(pr, st, Xp, rho, val):
    """Redescending depth misfit (sigmas) of points Xp read as `val` with skin offsets rho."""
    z = _depth_of(pr["cam"], Xp) - rho * st["s"]
    z = np.where(z > 1e-6, z, 1e-6)
    if pr["kind"] == "metric":
        target = 1.0 / (np.asarray(val) * st["kappa"])
    else:
        target = st["gain"] * np.asarray(val) + st["offset"]
    r = (1.0 / z - target) * pr["zref"] ** 2 / pr["sz"]
    r = np.where(np.isfinite(r), r, 1e3)
    return _robust(r)


def _robust(r):
    """A misfit that stops pulling: sooner when the map reads NEARER than the model expects (r < 0:
    something stands in front of the joint) than when it reads farther (the body cannot be nearer
    than its own skin, so that is real evidence for longer)."""
    c = np.where(r < 0, _ROBUST_NEAR, _ROBUST_FAR)
    return r / np.sqrt(1.0 + (r / c) ** 2)


_LAYOUT_CORE = ("P", "yaw", "roll", "torso", "twist")


def _param_names(pr, core_only=False):
    names = list(_LAYOUT_CORE)
    if not core_only:
        if "head" in pr["free"]:
            names += ["head"]
            if len(pr["face"]) >= 3:
                names += ["turn"]
        names += [j for j in POSE_JOINTS if j in pr["free"] and j not in ("torso", "head")]
    if pr["fit_s"]:
        names.append("s")
    if pr["fit_props"]:
        names.append("props")
    if pr["kind"] == "metric" and pr["fit_scale"]:
        names.append("kappa")
    if pr["kind"] == "disparity":
        names += ["gain", "offset"] if pr["fit_gain"] else ["offset"]
    return names


def _prop_keys(pr, core_only=False):
    keys = ["torso", "shoulders", "hips"]
    if core_only:
        return keys
    if pr["face"]:
        keys.append("head")
    for j, k in _PROP_OF.items():
        if j in pr["free"] and k not in keys:
            keys.append(k)
    return keys


def _pack(st, pr, names, pkeys):
    x = []
    for n in names:
        if n == "P":
            x += list(st["P"])
        elif n in ("yaw", "roll", "twist", "turn", "kappa", "gain", "offset"):
            x.append(st[n] if n not in ("kappa", "gain") else math.log(st[n]))
        elif n == "s":
            x.append(math.log(st["s"]))
        elif n == "props":
            x += [math.log(st["props"].get(k, 1.0)) for k in pkeys]
        else:
            x += list(st["dirs"][n])
    return np.array(x, dtype=float)


def _unpack(x, st, pr, names, pkeys):
    new = dict(st, dirs=dict(st["dirs"]))
    i = 0
    for n in names:
        if n == "P":
            new["P"] = np.array(x[i:i + 3])
            i += 3
        elif n in ("yaw", "roll", "twist", "turn", "offset"):
            new[n] = float(x[i])
            i += 1
        elif n in ("kappa", "gain"):
            new[n] = float(math.exp(min(30.0, max(-30.0, x[i]))))
            i += 1
        elif n == "s":
            new["s"] = float(math.exp(min(10.0, max(-10.0, x[i]))))
            i += 1
        elif n == "props":
            props = dict(st["props"])
            for k in pkeys:
                props[k] = float(math.exp(min(1.5, max(-1.5, x[i]))))
                i += 1
            new = _with_props(new, props)
        else:
            new["dirs"][n] = np.array(x[i:i + 3])
            i += 3
    return new


def _anatomy(st):
    _, _, D = _effective(st)
    return {j: float(lift._seg_penalty(j, D)) for j in POSE_JOINTS}, D


def _residuals(st, pr, names, pkeys, with_depth=True, joints=None):
    X = _world(st)
    cam = pr["cam"]
    sel = slice(None) if joints is None else joints
    q = cam.project(X[pr["idx"][sel]])
    r = (q - pr["q"][sel]) * (pr["w"][sel] / pr["spx"])[:, None]
    r[~np.isfinite(r)] = 1e3
    out = [r.ravel()]
    if with_depth and pr["kind"] is not None:
        out.append(_depth_resid(pr, st, X))
    for n in names:
        if n in POSE_JOINTS:
            v = st["dirs"][n]
            out.append([_NORM_W * (math.sqrt(float(v @ v)) - 1.0)])
    if "props" in names:
        out.append([math.log(st["props"].get(k, 1.0)) / pr["sig"]["proportion"] for k in pkeys])
    if "s" in names and pr["kind"] == "metric":
        out.append([math.log(st["s"] / STATURE_PRIOR[0]) / STATURE_PRIOR[1]])
    if "kappa" in names:
        out.append([math.log(st["kappa"]) / 0.25])
    if "twist" in names:
        out.append([st["twist"] / SIGMA_TWIST])
    if "turn" in names:
        out.append([st["turn"] / SIGMA_TURN])
    pen, D = _anatomy(st)
    out.append([_W_ANAT * pen[j] for j in POSE_JOINTS])
    if pr["ground"] is not None:
        sg = SIGMA_GROUND * st["s"]
        ys = X[:len(JOINTS), 1]
        ank = [X[_IDX[k], 1] for k in ("l_ankle", "r_ankle") if k in pr["names"]]
        g = []
        if ank:
            g.append((min(ank) - (pr["ground"] + ANKLE * st["s"])) / sg)
        below = pr["ground"] + 0.5 * ANKLE * st["s"] - ys[pr["idx"]]
        g += list(np.where(below > 0, below, 0.0) / sg)
        out.append(g)
    if pr["plane_w"] and joints is None:
        R0 = _R0(st)
        fwd = cam.forward
        pl = []
        for j in names:
            if j in _PROP_OF:
                a, b = _SEG_JOINTS[j]
                if pr["kind"] is not None and a in pr.get("dset", ()) and b in pr.get("dset", ()):
                    continue
                pl.append(pr["plane_w"] * float((R0 @ D[j]) @ fwd))
        if pl:
            out.append(pl)
    return np.concatenate([np.asarray(o, dtype=float).ravel() for o in out])


def _refine(st, pr, core_only=False, with_depth=True, max_nfev=200, only=None):
    names = _param_names(pr, core_only)
    if only is not None:
        names = [n for n in names if n in only]
    pkeys = _prop_keys(pr, core_only) if "props" in names else []
    joints = None
    if core_only:
        core = ("neck", "l_shoulder", "r_shoulder", "l_hip", "r_hip")
        joints = np.array([i for i, k in enumerate(pr["names"]) if k in core])
    x0 = _pack(st, pr, names, pkeys)

    def fun(x):
        if not np.all(np.isfinite(x)):
            return np.full(n_res, 1e3)
        return _residuals(_unpack(x, st, pr, names, pkeys), pr, names, pkeys, with_depth, joints)
    n_res = len(_residuals(st, pr, names, pkeys, with_depth, joints))
    if core_only and pr["kind"] is not None and with_depth:
        # the core is fitted on the core joints' depth readings only
        keep = np.array([k in ("neck", "l_shoulder", "r_shoulder", "l_hip", "r_hip") for k in pr["dnames"]], dtype=float)
        saved = pr["dw"]
        pr["dw"] = saved * keep
    else:
        saved = None
    converged = False
    try:
        res = least_squares(fun, x0, method="trf", x_scale="jac", max_nfev=max_nfev, xtol=1e-10, ftol=1e-10)
        x = res.x
        converged = res.status > 0          # 0: stopped at max_nfev
    except (ValueError, np.linalg.LinAlgError):
        x = x0
    finally:
        if saved is not None:
            pr["dw"] = saved
    new = _unpack(x, st, pr, names, pkeys)
    for j, v in list(new["dirs"].items()):
        n_ = np.linalg.norm(v)
        new["dirs"][j] = np.asarray(v, dtype=float) / (n_ if n_ > 0 else 1.0)
    for k in ("twist", "turn"):
        new[k] = (new[k] + math.pi) % (2 * math.pi) - math.pi
    new["converged"] = bool(converged)
    return new


def _score(st, pr, with_depth=True):
    names = _param_names(pr)
    pkeys = _prop_keys(pr) if "props" in names else []
    r = _residuals(st, pr, names, pkeys, with_depth)
    return float(r @ r)


# ---------------------------------------------------------------------------------------------------
# closed-form readings
# ---------------------------------------------------------------------------------------------------

def _rays(cam, obs):
    return {k: lift._ray(cam, obs[k]) for k in obs}


def _initial_distance(pr, rays, st):
    _, L = st["rest"]
    cam = pr["cam"]
    rays = dict(rays)
    pairs = []
    if "l_hip" in rays and "r_hip" in rays:
        q = (pr["q"][pr["names"].index("l_hip")] + pr["q"][pr["names"].index("r_hip")]) / 2.0
        rays["midhip"] = lift._ray(cam, q)
        pairs.append(("neck", "midhip", L["torso"]))
    for side in "lr":
        pairs += [(side + "_hip", side + "_knee", L[side + "_hip"]), (side + "_knee", side + "_ankle", L[side + "_knee"]),
                  (side + "_shoulder", side + "_elbow", L[side + "_shoulder"])]
    ds = []
    for a, b, Ln in pairs:
        if a in rays and b in rays:
            th = math.acos(float(np.clip(rays[a][1] @ rays[b][1], -1, 1)))
            if th > 1e-9:
                ds.append(Ln * st["s"] / (2 * math.sin(th / 2)))
    if not ds:
        for k in ("l_shoulder", "r_shoulder"):
            if k in rays:
                th = math.acos(float(np.clip(rays[k][1] @ rays["neck"][1], -1, 1)))
                if th > 1e-9:
                    ds.append(sh.SHOULDER_HALF * st["s"] / (2 * math.sin(th / 2)))
    if not ds:
        return None
    return float(np.percentile(ds, 20)) if len(ds) >= 3 else float(min(ds))


def _limb_readings(st, pr, rays, top):
    """The closed-form readings of one limb from its (placed) root joint:
    [{"dirs": {seg: d}, "toward": {seg: bool}, "X": {joint: point}, "reach": bool}]."""
    cam = pr["cam"]
    _, L = st["rest"]
    s = st["s"]
    R0 = _R0(st)
    low = _LOW[top]
    free = pr["free"]
    if top not in free:
        return []
    X = _world(st)
    A = X[_IDX[_SEG_JOINTS[top][0]]]
    far = free[top]
    o, u = rays[far]
    reach_len = L[top] + (L[low] if far != _SEG_JOINTS[top][1] else 0.0)
    out = []
    sols, ok1 = lift._sphere_ray(o, u, A, reach_len * s, cam.central)
    for _, E in sols:
        d1 = R0.T @ (E - A)
        d1 = d1 / np.linalg.norm(d1)
        E1 = A + (R0 @ d1) * L[top] * s
        tw1 = bool(float((E - A) @ u) < 0)
        base = {"dirs": {top: d1}, "toward": {top: tw1}, "X": {_SEG_JOINTS[top][1]: E1}, "reach": ok1, "A": A}
        if low in free and far == _SEG_JOINTS[top][1]:
            o2, u2 = rays[free[low]]
            sols2, ok2 = lift._sphere_ray(o2, u2, E1, L[low] * s, cam.central)
            for _, E2 in sols2:
                d2 = R0.T @ (E2 - E1)
                d2 = d2 / np.linalg.norm(d2)
                out.append({"dirs": {top: d1, low: d2}, "toward": {top: tw1, low: bool(float((E2 - E1) @ u2) < 0)},
                            "X": {_SEG_JOINTS[top][1]: E1, _SEG_JOINTS[low][1]: E1 + (R0 @ d2) * L[low] * s},
                            "reach": ok1 and ok2, "A": A})
        else:
            if far != _SEG_JOINTS[top][1]:
                base["X"][_SEG_JOINTS[low][1]] = A + (R0 @ d1) * reach_len * s
            out.append(base)
    return out


def _reading_cost(st, pr, reading, depth_on=True):
    """(total, depth part, anatomy part) of one limb reading on the current core: squared sigmas."""
    trial = dict(st, dirs={**st["dirs"], **reading["dirs"]})
    pen, D = _anatomy(trial)
    segs = list(reading["dirs"])
    anat = sum((_W_ANAT * pen[j]) ** 2 for j in segs)
    # scene_lift's tie-breaks, kept small: a hand behind the body, an upper segment tilted back
    Rt = _rot_torso(trial)
    tie = 0.0
    for j in segs:
        if j in _TOPS:
            tie += 0.02 * max(0.0, -float(D[j][2]))
    dep = 0.0
    if depth_on and pr["kind"] is not None:
        for jn, Xj in reading["X"].items():
            if jn in pr["dpos"]:
                k = pr["dpos"][jn]
                if pr["dw"][k] <= 0:
                    continue
                r = float(_inv_resid(pr, st, Xj[None, :], pr["rho"][k:k + 1], pr["dval"][k:k + 1])[0])
                dep += r * r
        if len(pr["mt"]):
            pos = dict(reading["X"])
            top = segs[0]
            pos[_SEG_JOINTS[top][0]] = reading["A"]
            for i, seg in enumerate(pr["mseg"]):
                if seg in reading["dirs"] and pr["mw"][i] > 0:
                    ja, jb = _SEG_JOINTS[seg]
                    if ja in pos and jb in pos:
                        Xm = pos[ja] + pr["mt"][i] * (pos[jb] - pos[ja])
                        r = _MID_W * float(_inv_resid(pr, st, Xm[None, :], pr["mrho"][i:i + 1], pr["mval"][i:i + 1])[0])
                        dep += r * r
    off = 0.0 if reading["reach"] else 1.0
    del Rt
    return anat + tie + dep + off, dep, anat


def _all_rays(pr, rays):
    """Every depth reading's line of sight (joints, then the points along the limbs), cached."""
    if "_O" not in pr:
        O = [rays[k][0] for k in pr["dnames"]]
        U = [rays[k][1] for k in pr["dnames"]]
        for q in pr.get("mq", ()):
            o, u = lift._ray(pr["cam"], q)
            O.append(o)
            U.append(u)
        pr["_O"], pr["_U"] = np.array(O), np.array(U)
        pr["_val"] = np.concatenate([pr["dval"], pr["mval"]]) if len(pr["mt"]) else pr["dval"]
        pr["_wt"] = np.concatenate([np.ones(len(pr["dnames"])), np.full(len(pr["mt"]), _MID_W)])
    return pr["_O"], pr["_U"]


def _synth(st, pr, rays):
    """How well the figure AS A BODY explains the map: every reading against the nearest surface
    of the figure's solids on its line of sight, whichever part that is (squared sigmas). A limb
    hidden behind another is then explained by the one in front, not excused."""
    if pr["kind"] is None:
        return 0.0
    X = _world(st)
    try:
        solids = so.figure_solids({k: X[_IDX[k]] for k in JOINTS})
    except ValueError:          # pragma: no cover
        return 0.0
    if not solids:
        return 0.0
    O, U = _all_rays(pr, rays)
    hit = so.raycast(solids, O, U)
    ok = np.isfinite(hit["t"])
    zs = _depth_of(pr["cam"], np.where(ok[:, None], hit["point"], 1.0))
    zs = np.where(zs > 1e-6, zs, 1e-6)
    if pr["kind"] == "metric":
        target = 1.0 / (pr["_val"] * st["kappa"])
    else:
        target = st["gain"] * pr["_val"] + st["offset"]
    r = (1.0 / zs - target) * pr["zref"] ** 2 / pr["sz"]
    r = np.where(ok & np.isfinite(r), _robust(np.where(np.isfinite(r), r, 0.0)), _MISS)
    return float(np.sum((pr["_wt"] * r) ** 2))


def _limb_cost(st, pr, rays, reading):
    """(total, depth part, anatomy part) of the WHOLE figure with one limb read this way."""
    trial = dict(st, dirs={**st["dirs"], **reading["dirs"]})
    pen, D = _anatomy(trial)
    anat = sum((_W_ANAT * pen[j]) ** 2 for j in POSE_JOINTS)
    tie = sum(0.02 * max(0.0, -float(D[j][2])) for j in reading["dirs"] if j in _TOPS)
    dep = _synth(trial, pr, rays)
    return anat + tie + dep + (0.0 if reading["reach"] else 1.0), dep, anat


def _closest_reading(st, readings, top):
    _, _, D = _effective(st)
    low = _LOW[top]

    def dist(rd):
        return sum(lift._angle(rd["dirs"][j], D[j]) for j in (top, low) if j in rd["dirs"])
    return min(range(len(readings)), key=lambda i: dist(readings[i])) if readings else None


def _solve_limbs(st, pr, rays, depth_on=True):
    total = 0.0
    for top in _TOPS:
        rds = _limb_readings(st, pr, rays, top)
        if not rds:
            continue
        costs = [_reading_cost(st, pr, rd, depth_on)[0] for rd in rds]
        k = int(np.argmin(costs))
        total += costs[k]
        st = dict(st, dirs={**st["dirs"], **rds[k]["dirs"]})
    return st, total


def _fit_core(pr, rays, st0, lam0):
    cam = pr["cam"]
    hips = [k for k in ("l_hip", "r_hip") if k in rays]
    if len(hips) == 2:
        q = (pr["q"][pr["names"].index("l_hip")] + pr["q"][pr["names"].index("r_hip")]) / 2
        o, u = lift._ray(cam, q)
    else:
        o, u = rays[hips[0]]
    # with a metric map the pelvis's distance is read, not inferred from the figure's size
    if pr["kind"] == "metric":
        zs = [pr["dval"][pr["dpos"][k]] + SURFACE[k] * st0["s"] for k in hips if k in pr["dpos"]]
        if zs:
            fz = float(u @ cam.forward)
            if fz > 1e-6:
                lam0 = float(np.mean(zs)) / fz
    P0 = o + lam0 * u
    fwd = cam.forward
    face_yaw = math.atan2(-fwd[0], -fwd[2])
    on, un = rays["neck"]
    _, L = st0["rest"]
    cands = []
    for dy in (0.0, 90.0, 180.0, 270.0):
        yaw = face_yaw + math.radians(dy)
        R0 = tf.rot_euler(yaw, 0.0, 0.0, degrees=False)
        sols, _ = lift._sphere_ray(on, un, P0, L["torso"] * st0["s"], cam.central)
        for _, N in sols:
            d = R0.T @ (N - P0)
            st = dict(st0, yaw=yaw, roll=0.0, P=P0.copy(), dirs={"torso": d / np.linalg.norm(d)}, twist=0.0, turn=0.0)
            if pr["kind"] == "disparity":
                st = _calibrate_offset(st, pr)
            st = _refine(st, pr, core_only=True, max_nfev=120)
            names = _param_names(pr, True)
            pkeys = _prop_keys(pr, True) if "props" in names else []
            core = ("neck", "l_shoulder", "r_shoulder", "l_hip", "r_hip")
            joints = np.array([i for i, k in enumerate(pr["names"]) if k in core])
            saved = pr.get("dw")
            if saved is not None:
                pr["dw"] = saved * np.array([k in core for k in pr["dnames"]], dtype=float)
            r = _residuals(st, pr, names, pkeys, True, joints)
            if saved is not None:
                pr["dw"] = saved
            cands.append((float(r @ r), st))
    cands.sort(key=lambda c: c[0])
    return cands


def _calibrate_offset(st, pr):
    """For a relative map: the offset that puts the map's reading at the hips at the pelvis's depth."""
    X = _world(st)
    ks = [pr["dpos"][k] for k in ("l_hip", "r_hip", "neck") if k in pr["dpos"]]
    if not ks:
        ks = list(range(len(pr["dnames"])))
    z = _depth_of(pr["cam"], X[pr["didx"][ks]]) - pr["rho"][ks] * st["s"]
    off = float(np.mean(1.0 / np.maximum(z, 1e-6) - st["gain"] * pr["dval"][ks]))
    return dict(st, offset=off)


def _gain_search(st, pr, rays):
    """A relative map's gain: the one under which the limbs' best readings agree with the map best."""
    if pr["kind"] != "disparity":
        return st, None
    z0 = pr["zref"]
    spread = float(np.ptp(pr["dval"])) or 1.0
    # a gain g turns the map's whole range at the joints into a depth range of about g * spread * z0^2
    lo, hi = 0.02 * st["s"] / (spread * z0 * z0), 3.0 * st["s"] / (spread * z0 * z0)
    best = None
    table = []
    for g in np.geomspace(lo, hi, _GAINS):
        t = _calibrate_offset(dict(st, gain=float(g)), pr)
        _, cost = _solve_limbs(t, pr, rays)
        # the core's own readings count too
        X = _world(t)
        r = _depth_resid(pr, t, X)[:len(pr["dnames"])]
        core = np.array([k in ("neck", "l_shoulder", "r_shoulder", "l_hip", "r_hip") for k in pr["dnames"]])
        cost += float(np.sum(r[core] ** 2))
        table.append((float(g), cost))
        if best is None or cost < best[0]:
            best = (cost, t)
    costs = np.array([c for _, c in table])
    near = [g for g, c in table if c <= costs.min() + 1.0]
    # the same map read the other way round (larger = farther): if that explains the figure clearly
    # better, the caller has most likely passed a depth map where nearness was asked for
    flipped = dict(pr, dval=-pr["dval"], mval=-pr["mval"] if len(pr["mt"]) else pr["mval"])
    inv_best = None
    for g in np.geomspace(lo, hi, _GAINS)[::2]:
        t = _calibrate_offset(dict(st, gain=float(g)), flipped)
        _, cost = _solve_limbs(t, flipped, rays)
        r = _depth_resid(flipped, t, _world(t))[:len(pr["dnames"])]
        cost += float(np.sum(r[core] ** 2))
        inv_best = cost if inv_best is None else min(inv_best, cost)
    pr["inverted_costs"] = [float(costs.min()), float(inv_best) if inv_best is not None else None]
    pr["inverted"] = bool(inv_best is not None and inv_best < _INVERTED_RATIO * costs.min() - _INVERTED_MARGIN)
    return best[1], (min(near), max(near))


# ---------------------------------------------------------------------------------------------------
# fit <-> record
# ---------------------------------------------------------------------------------------------------

def _r6(v):
    return [round(float(a), 6) for a in v]


def _rmat(R):
    """A rotation as record rows, written to ten places (six would fail the record's own 1e-6 check)."""
    return [[round(float(a), 10) for a in row] for row in tf.orthonormalize(np.asarray(R, dtype=float))]


def _check(keypoints):
    try:
        return lift._check_keypoints(keypoints)
    except ValueError as e:
        raise ValueError(str(e).replace("figure_from_keypoints", "figure_from_picture")) from None


def _node_of(st, pr, node_id, G):
    R0 = _R0(st)
    X = _world(st)
    P = X[_IDX["pelvis"]]
    root = R0.T @ (P - G)
    Rt = _rot_torso(st)
    Rh = _rot_head(st, Rt)
    pose = {}
    for j in POSE_JOINTS:
        if j not in pr["free"]:
            continue
        if j == "torso":
            pose[j] = _r6(st["dirs"]["torso"]) if not st["twist"] else {"matrix": _rmat(Rt)}
        elif j == "head":
            if not st["turn"] and not st["twist"]:
                pose[j] = _r6(st["dirs"]["head"])
            else:
                pose[j] = {"matrix": _rmat(Rt.T @ Rh)}
        else:
            pose[j] = _r6(st["dirs"][j])
    props = {k: round(float(v), 5) for k, v in st["props"].items() if abs(v - 1.0) > 1e-9}
    shape = sr.figure(stature=round(float(st["s"]), 6), pose=pose, root=_r6(root), proportions=props or None)
    return sr.node(node_id, shape=shape, translate=_r6(G),
                   rotate=sr.euler(yaw=round(math.degrees(st["yaw"]), 6), pitch=0, roll=round(math.degrees(st["roll"]), 6)))


def assumed_fov(size):
    """Horizontal field of view (degrees) of the assumed camera for a picture (w, h): ASSUMED_FOV
    across its longer side."""
    w, h = float(size[0]), float(size[1])
    if w >= h:
        return ASSUMED_FOV
    return 2.0 * math.degrees(math.atan(w / h * math.tan(math.radians(ASSUMED_FOV / 2.0))))


def joints(fit):
    """{joint: [x, y, z]}: the fitted figure's joints in the scene's world. See the module docstring."""
    return {k: [float(a) for a in v] for k, v in _record_joints(fit["scene"], fit["node"]["id"]).items()}


def _record_joints(scene, node_id):
    g = sp.evaluate(scene).geom[node_id]
    return {k: np.asarray(p, dtype=float) for k, p in zip(g["names"], g["points"])}


def _head_px(cam, X, s, head_scale=1.0):
    return lift._head_px(cam, X, s) * head_scale


def _segments_report(st, pr, rays):
    """Every segment's reading, its other reading, and what tells them apart."""
    _, _, D = _effective(st)
    R0 = _R0(st)
    cam = pr["cam"]
    X = _world(st)
    segs = {}
    pen, _ = _anatomy(st)
    for j in POSE_JOINTS:
        a, e = _SEG_JOINTS[j]
        segs[j] = {"direction": _r6(D[j]), "other": None, "toward": None, "fitted": j in pr["free"],
                   "evidence": "none", "margin": None, "ambiguous": False, "plausibility": round(pen[j], 6)}
        far = pr["free"].get(j, e) if j in pr["free"] else e
        Ep, toward = lift._other(cam, X[_IDX[a]], X[_IDX[far]])
        segs[j]["toward"] = bool(toward)
    for top in _TOPS:
        rds = _limb_readings(st, pr, rays, top)
        if not rds:
            continue
        low = _LOW[top]
        cur = _closest_reading(st, rds, top)
        costs = [_limb_cost(st, pr, rays, rd) for rd in rds]
        for j in (top, low):
            if j not in rds[cur]["dirs"]:
                continue
            others = [i for i, rd in enumerate(rds) if j in rd["toward"] and rd["toward"][j] != rds[cur]["toward"][j]]
            if not others:
                continue
            # the best configuration of the limb that has THIS segment the other way
            k = min(others, key=lambda i: costs[i][0])
            same_rest = [i for i in others if all(rds[i]["toward"].get(x) == rds[cur]["toward"].get(x) for x in rds[cur]["toward"] if x != j)]
            od = rds[(same_rest or [k])[0]]["dirs"][j]
            ang = lift._angle(od, D[j])
            margin = costs[k][0] - costs[cur][0]
            dep_gap = abs(costs[k][1] - costs[cur][1])
            an_gap = abs(costs[k][2] - costs[cur][2])
            ev = "depth" if dep_gap >= max(1.0, an_gap) else ("anatomy" if an_gap >= 1.0 else "none")
            segs[j].update(other=_r6(od), margin=round(float(margin), 4), evidence=ev,
                           ambiguous=bool(ang > AMBIG_DEG and margin < AMBIG_MARGIN), other_deg=round(float(ang), 3))
    # the torso: its mirror through the picture plane at the pelvis, scored after a core refit
    Ep, toward = lift._other(cam, X[_IDX["pelvis"]], X[_IDX["neck"]])
    if Ep is not None:
        od = R0.T @ (Ep - X[_IDX["pelvis"]])
        od = od / np.linalg.norm(od)
        ang = lift._angle(od, D["torso"])
        if ang > 1e-3:
            trial = dict(st, dirs={**st["dirs"], "torso": od})
            trial = _refine(trial, pr, core_only=True, max_nfev=60)
            m = _score(trial, pr) - _score(st, pr)
            segs["torso"].update(other=_r6(od), margin=round(float(m), 4), other_deg=round(float(ang), 3),
                                 evidence="depth" if pr["kind"] is not None else "anatomy",
                                 ambiguous=bool(ang > AMBIG_DEG and m < AMBIG_MARGIN))
    return segs


def _assumed_text(pr, st, camera_source, cam_rec, fov, stature_source, props_source, ground_note):
    out = []
    if camera_source == "assumed":
        out.append(f"camera: assumed, a level pinhole with a {fov:g} degree horizontal field of view, principal "
                   f"point at the picture's centre; its pitch and field of view are not recovered from the figure")
    else:
        out.append(f"camera: given ({cam_rec.get('id')!r}), used as is")
    out.append(ground_note)
    if stature_source == "depth":
        out.append(f"stature: {st['s']:.3f}, fitted: the depth map's scale says how far the figure is, the picture then "
                   f"says how tall (weak prior at {STATURE_PRIOR[0]:g}); a map whose scale is off moves it by the same factor")
    else:
        out.append(f"stature: {st['s']:g} ({stature_source}); with no metric depth, size and distance trade off exactly")
    if props_source == "fit":
        out.append(f"build: bone lengths fitted under a prior toward the average figure (sigma {pr['sig']['proportion']:g} in "
                   f"log length); without depth a short bone and a tilted bone are told apart by that prior only")
    elif props_source == "average":
        out.append("build: the average figure's bone lengths (not fitted)")
    else:
        out.append("build: the proportions given")
    if pr["kind"] is None:
        out.append("depth: no depth evidence; which way each segment tilts rests on anatomy alone (see segments[...].ambiguous)")
    elif pr["kind"] == "disparity":
        out.append("depth: a RELATIVE map; its gain and offset were fitted from the figure itself (see depth.gain_spread)")
        if pr.get("inverted"):
            out.append("depth: THIS MAP LOOKS INVERTED: read as 'larger = farther' it explains the figure clearly better. "
                       "joint_depths(kind='disparity') wants NEARNESS (larger = nearer): negate the map, or pass 1 / depth")
    else:
        out.append("depth: a metric map read at the skin over each joint; the joint centre is taken a limb radius behind it")
    out.append("the rig has fixed shoulder and hip joints, no spine bend, and no hands or feet")
    for j in POSE_JOINTS:
        if j not in pr["free"]:
            out.append(f"{j}: not fitted (its joints were not given); left at the rig's default")
    return out


def _make_fit(st, pr, rays, inp, flipped=(), with_pair=True):
    cam = pr["cam"]
    cam_rec, camera_source, fov, node_id = inp["cam_rec"], inp["camera_source"], inp["fov"], inp["node_id"]
    X = _world(st)
    P = X[_IDX["pelvis"]]
    ank = [X[_IDX[k], 1] for k in ("l_ankle", "r_ankle") if k in pr["names"]]
    if camera_source == "assumed":
        gy = (min(ank) - ANKLE * st["s"]) if ank else P[1] - lift.PELVIS * st["s"]
        shift = -np.array([P[0], gy, P[2]])
        eye = cam.c + shift
        cam_rec = sr.camera("assumed", eye=_r6(eye), target=_r6(eye + cam.forward), fov=fov,
                            w=cam_rec["image"]["w"], h=cam_rec["image"]["h"])
        cam = sp.build_camera(cam_rec, {"dim": 3})
        st = dict(st, P=st["P"] + shift)
        pr = dict(pr, cam=cam)
        rays = _rays(cam, inp["obs"])
        X = X + shift
        P = X[_IDX["pelvis"]]
        gy = 0.0
        ground_note = "ground: put under the lower ankle afterwards (an assumed camera has no ground of its own)"
    elif pr["ground"] is not None:
        gy = pr["ground"]
        ground_note = (f"ground: the level plane y = {gy:g} of the camera's world; the lower ankle is held "
                       f"{ANKLE:g} x stature above it")
    else:
        gy = (min(ank) - ANKLE * st["s"]) if ank else P[1] - lift.PELVIS * st["s"]
        ground_note = "ground: none given; the node stands on the level under its lower ankle"
    G = np.array([P[0], gy, P[2]])
    node = _node_of(st, pr, node_id, G)
    scene = sr.scene(dim=3, id=f"fit:{node_id}", nodes=[node], cameras=[cam_rec])
    # the residual of the figure as the RECORD draws it
    Jr = _record_joints(scene, node_id)
    Xr = np.array([Jr[k] for k in pr["names"]])
    nose = Jr["nose"]
    q = cam.project(Xr)
    hp = HEAD * st["s"] * st["props"].get("head", 1.0) * float(nd.magnification(cam, np.asarray(nose, dtype=float)))
    offs = np.linalg.norm(q - pr["q"], axis=1) / hp
    segs = _segments_report(st, pr, rays)
    amb = [j for j in POSE_JOINTS if segs[j]["ambiguous"]]
    depth_out = None
    if pr["kind"] is not None:
        raw = _depth_resid(pr, st, X, raw=True)
        used = [k for k, r, w in zip(pr["dnames"], raw, pr["dw"]) if w > 0 and abs(r) <= OUTLIER]
        outl = {k: round(float(r), 2) for k, r, w in zip(pr["dnames"], raw, pr["dw"]) if w > 0 and abs(r) > OUTLIER}
        hidden = [k for k, w in zip(pr["dnames"], pr["dw"]) if w <= 0]
        ur = [r for k, r, w in zip(pr["dnames"], raw, pr["dw"]) if w > 0 and abs(r) <= OUTLIER]
        depth_out = {"kind": pr["kind"], "used": used, "outliers": outl, "hidden": hidden,
                     "rms_sigma": round(float(np.sqrt(np.mean(np.square(ur)))), 4) if ur else None,
                     "sigma": round(float(pr["sz"]), 6),
                     "gain": round(float(st["gain"]), 9) if pr["kind"] == "disparity" else round(1.0 / st["kappa"], 6),
                     "offset": round(float(st["offset"]), 9) if pr["kind"] == "disparity" else 0.0}
        if pr["kind"] == "disparity" and inp.get("gain_spread"):
            lo, hi = inp["gain_spread"]
            depth_out["gain_spread"] = [round(float(lo), 9), round(float(hi), 9)]
        if pr["kind"] == "disparity":
            depth_out["inverted_suspected"] = bool(pr.get("inverted", False))
            depth_out["inverted_costs"] = pr.get("inverted_costs")
    Rt = _rot_torso(st)
    Rh = _rot_head(st, Rt)
    fit = {
        "scene": scene, "node": node, "camera": cam_rec,
        "residual": {"mean_off_heads": round(float(np.mean(offs)), 6), "max_off_heads": round(float(np.max(offs)), 6),
                     "joints": {k: round(float(v), 6) for k, v in zip(pr["names"], offs)}, "head_px": round(float(hp), 6)},
        "stature": round(float(st["s"]), 6), "stature_source": inp["stature_source"],
        "height": round(sh.body18_height(st["s"], st["props"]), 6),
        "proportions": {k: round(float(st["props"].get(k, 1.0)), 5) for k in PROPS},
        "proportions_source": inp["props_source"],
        "twist_deg": round(math.degrees(st["twist"]), 4), "head_turn_deg": round(math.degrees(st["turn"]), 4),
        "depth": depth_out, "segments": segs, "ambiguous": amb, "flipped": list(flipped),
        "facing": lift._facing(X, cam.c if cam.central else None),
        "assumed": _assumed_text(pr, st, camera_source, cam_rec, fov, inp["stature_source"], inp["props_source"], ground_note),
        "used": list(pr["names"]), "missing": [k for k in JOINTS if k not in inp["obs"]],
        "score": round(_score(st, pr), 4), "converged": bool(st.get("converged", True)),
        "keypoints": {k: [float(v[0]), float(v[1])] for k, v in inp["obs"].items()},
        "size": [inp["size"][0], inp["size"][1]], "confidence": None if inp["conf"] is None else dict(inp["conf"]),
        "camera_source": camera_source, "fov": fov,
        "inputs": {"depth": inp["depth"], "ground": inp["ground"], "stature": inp["stature_arg"],
                   "proportions": inp["props_arg"], "sigma": inp["sigma_arg"]},
    }
    del Rh
    fit["_state"] = {"st": st, "pr": pr, "rays": rays, "inp": dict(inp, cam_rec=cam_rec, camera_source="given" if camera_source == "assumed" else camera_source, was_assumed=camera_source == "assumed")}
    if with_pair:
        mirror = _flip(fit, amb, with_pair=False, strict=False) if amb else None
        fit["pair"] = [_public(fit), _public(mirror) if mirror is not None else _public(fit)]
    return fit


def _public(fit):
    return {k: v for k, v in fit.items() if k not in ("_state", "pair")}


# ---------------------------------------------------------------------------------------------------
# the fit
# ---------------------------------------------------------------------------------------------------

def _sigma(sigma, kind):
    s = {"px": SIGMA_PX_HEADS, "depth": SIGMA_DEPTH.get(kind or "metric", 0.02), "proportion": SIGMA_PROPORTION}
    if sigma:
        unknown = sorted(k for k in sigma if k not in s)
        if unknown:
            raise ValueError(f"figure_from_picture: unknown sigma key(s) {unknown}; the keys are px, depth, proportion")
        for k, v in sigma.items():
            if not (isinstance(v, (int, float)) and v > 0):
                raise ValueError(f"figure_from_picture: sigma[{k!r}] must be a positive number, got {v!r}")
            s[k] = float(v)
    return s


def _recalibrate(st, pr, rays):
    """Set each depth reading's skin offset, and whether it is a reading of its own joint at all,
    from the fitted figure's solids as the camera sees them (pr is updated in place)."""
    X = _world(st)
    cam = pr["cam"]
    try:
        solids = so.figure_solids({k: X[_IDX[k]] for k in JOINTS})
    except ValueError:          # pragma: no cover - a degenerate figure: keep the table's offsets
        return
    if not solids:
        return
    O = np.array([rays[k][0] for k in pr["dnames"]])
    U = np.array([rays[k][1] for k in pr["dnames"]])
    Xj = X[pr["didx"]]
    if len(pr["mt"]):
        mr = [lift._ray(cam, q) for q in pr["mq"]]
        O = np.vstack([O, np.array([r[0] for r in mr])])
        U = np.vstack([U, np.array([r[1] for r in mr])])
        Xj = np.vstack([Xj, X[pr["ma"]] + pr["mt"][:, None] * (X[pr["mb"]] - X[pr["ma"]])])
    hit = so.raycast(solids, O, U)
    zs = np.where(np.isfinite(hit["t"]), _depth_of(cam, np.where(np.isfinite(hit["point"]), hit["point"], 0.0)), np.nan)
    gap = (_depth_of(cam, Xj) - zs) / st["s"]
    n = len(pr["dnames"])
    base = np.concatenate([pr["rho0"], pr["mrho0"]]) if len(pr["mt"]) else pr["rho0"]
    rho = np.where(np.isfinite(gap), np.clip(gap, 0.0, OCCLUDED), base)
    w = np.where(np.isfinite(gap) & (gap > OCCLUDED), 0.0, 1.0)
    pr["rho"], pr["dw"] = rho[:n], w[:n]
    pr["dset"] = {k for k, wk in zip(pr["dnames"], w[:n]) if wk > 0}
    if len(pr["mt"]):
        pr["mrho"], pr["mw"] = rho[n:], w[n:]


def figure_from_picture(keypoints, size, camera=None, depth=None, ground=None, confidence=None, stature=None,
                        proportions="fit", fov=None, node_id="figure", sigma=None):
    """Fit the body18 rig, with its build, to a picture's joints and (when given) a depth reading at
    each. See the module docstring for the arguments and for exactly what comes back."""
    obs = _check(keypoints)
    w, h = float(size[0]), float(size[1])
    fov = assumed_fov(size) if fov is None else float(fov)
    if camera is None:
        cam_rec = sr.camera("assumed", eye=[0.0, 0.0, 0.0], target=[0.0, 0.0, -1.0], fov=float(fov), w=size[0], h=size[1])
        camera_source = "assumed"
        ground_use = None
    else:
        cam_rec = camera
        camera_source = "given"
        img = cam_rec.get("image") or {}
        if float(img.get("w", -1)) != w or float(img.get("h", -1)) != h:
            raise ValueError(f"figure_from_picture: the camera's image is {img.get('w')} x {img.get('h')} and size is "
                             f"{size[0]} x {size[1]}; they must be the same picture")
        ground_use = ground
    cam = sp.build_camera(cam_rec, {"dim": 3})
    kind = None
    if depth is not None:
        if not isinstance(depth, dict) or depth.get("kind") not in ("metric", "disparity") or not isinstance(depth.get("values"), dict):
            raise ValueError("figure_from_picture: depth must be what joint_depths returns: {'kind': 'metric' | 'disparity', "
                             "'values': {joint: number}}")
        if any(k in obs for k in depth["values"]):
            kind = depth["kind"]
    sig = _sigma(sigma, kind)
    if proportions == "fit":
        props0, fit_props, props_source = {}, True, "fit"
    elif proportions is None or proportions == "average":
        props0, fit_props, props_source = {}, False, "average"
    elif isinstance(proportions, dict):
        props0, fit_props, props_source = dict(sh._proportions(proportions) or {}), False, "given"
    else:
        raise ValueError("figure_from_picture: proportions must be 'fit', None (the average figure) or {measure: factor}")
    if stature is None:
        fit_s = kind == "metric"
        s0 = STATURE_PRIOR[0] if fit_s else 1.75
        stature_source = "depth" if fit_s else "default"
    else:
        if not (isinstance(stature, (int, float)) and stature > 0):
            raise ValueError(f"figure_from_picture: stature must be a positive number or None, got {stature!r}")
        fit_s, s0, stature_source = False, float(stature), "given"
    free = lift._free_segments(obs)
    pr = _problem(cam, obs, confidence, depth if kind else None, ground_use, sig, fit_props, fit_s, s0, free,
                  fit_scale=(kind == "metric" and not fit_s))
    rays = _rays(cam, obs)
    st = {"s": s0, "props": dict(props0), "rest": _rest_offsets(props0), "kappa": 1.0, "gain": 1.0, "offset": 0.0,
          "twist": 0.0, "turn": 0.0, "yaw": 0.0, "roll": 0.0, "P": np.zeros(3), "dirs": {}}
    lam0 = _initial_distance(pr, rays, st)
    if lam0 is None:
        raise ValueError("figure_from_picture: the given joints coincide in the picture; there is no figure to fit")
    # scales: a head in pixels at the starting distance; the figure's distance for the depth sigma
    hips = [k for k in ("l_hip", "r_hip") if k in rays]
    o, u = rays[hips[0]]
    zref = float(lam0 * (u @ cam.forward)) if cam.central else lam0
    if kind == "metric":
        zs = [float(depth["values"][k]) for k in hips if k in depth["values"] and np.isfinite(depth["values"][k])]
        if zs:
            zref = float(np.mean(zs))
            if fit_s:
                # the figure's size from its distance: scale the start so that it spans what it spans
                st["s"] = float(np.clip(s0 * zref / max(1e-9, lam0 * (u @ cam.forward)), 0.3, 4.0))
                lam0 = _initial_distance(pr, rays, st) or lam0
    mag = float(nd.magnification(cam, o + lam0 * u))
    pr["spx"] = max(1e-6, sig["px"] * HEAD * st["s"] * mag)
    pr["zref"] = max(1e-6, zref)
    pr["sz"] = sig["depth"] * pr["zref"]
    if pr["kind"] is not None:
        pr["dpos"] = {k: i for i, k in enumerate(pr["dnames"])}
        pr["dset"] = set(pr["dnames"])
    else:
        pr["dpos"], pr["dset"] = {}, set()
    cands = _fit_core(pr, rays, st, lam0)
    best, gain_spread = None, None
    for c, core in cands[:3] if kind is not None else cands[:2]:
        t = core
        gs = None
        if kind == "disparity":
            t, gs = _gain_search(t, pr, rays)
        t, _ = _solve_limbs(t, pr, rays)
        _, _, D = _effective(t)
        t = dict(t, dirs={**{j: D[j] for j in free}, **t["dirs"]})
        t = _refine(t, pr)
        sc = _score(t, pr)
        if best is None or sc < best[0]:
            best, gain_spread = (sc, t), gs
    st = best[1]
    # what the map reads at a joint is the fitted body's own nearest surface on that line of sight:
    # ray-cast the figure's solids, take each reading's skin offset from that, drop the readings that
    # land on another part, and fit again (twice: the offsets move a little with the figure)
    if pr["kind"] is not None:
        for _ in range(3):
            _recalibrate(st, pr, rays)
            st, changed = _relimb(st, pr, rays)
            st = _refine(st, pr)
            if not changed:
                break
        _recalibrate(st, pr, rays)
    else:
        # a limb whose other reading now scores better is taken (the refinement can leave a local minimum)
        for _ in range(2):
            st2, changed = _relimb(st, pr, rays)
            if not changed:
                break
            st2 = _refine(st2, pr)
            if _score(st2, pr) < _score(st, pr) - 1e-6:
                st = st2
            else:
                break
    inp = {"cam_rec": cam_rec, "camera_source": camera_source, "fov": float(fov), "node_id": node_id, "obs": obs,
           "size": size, "conf": confidence, "depth": depth, "ground": ground, "stature_arg": stature,
           "props_arg": proportions, "sigma_arg": sigma, "stature_source": stature_source, "props_source": props_source,
           "gain_spread": gain_spread}
    return _strip(_make_fit(st, pr, rays, inp))


def _relimb(st, pr, rays):
    """Each limb moved to its best-scoring closed-form reading when that differs from where it is."""
    changed = False
    for top in _TOPS:
        rds = _limb_readings(st, pr, rays, top)
        if len(rds) < 2:
            continue
        cur = _closest_reading(st, rds, top)
        costs = [_limb_cost(st, pr, rays, rd)[0] for rd in rds]
        k = int(np.argmin(costs))
        if k != cur and costs[k] < costs[cur] - 0.5:
            st = dict(st, dirs={**st["dirs"], **rds[k]["dirs"]})
            changed = True
    return st, changed


_KEEP = {}
# a fit's "_handle" names its solver state in THIS process only (a random token + a counter): a fit read
# back from JSON, or from another process, finds nothing under it and is simply solved again
_PROCESS = os.urandom(6).hex()
_COUNTER = itertools.count(1)


def _strip(fit):
    """The private solver state is kept beside the fit (not in it: a fit is plain JSON)."""
    state = fit.pop("_state")
    key = f"{_PROCESS}-{next(_COUNTER)}"
    fit["_handle"] = key
    _KEEP[key] = state
    if len(_KEEP) > 64:
        for k in list(_KEEP)[:-64]:
            _KEEP.pop(k, None)
    return fit


def _state(fit):
    st = _KEEP.get(fit.get("_handle"))
    if st is not None:
        return st
    # a fit that came back from JSON: solve again from its own inputs (deterministic)
    again = figure_from_picture(fit["keypoints"], tuple(fit["size"]),
                                camera=None if fit["assumed"][0].startswith("camera: assumed") else fit["camera"],
                                depth=fit["inputs"]["depth"], ground=fit["inputs"]["ground"], confidence=fit["confidence"],
                                stature=fit["inputs"]["stature"], proportions=fit["inputs"]["proportions"], fov=fit["fov"],
                                node_id=fit["node"]["id"], sigma=fit["inputs"]["sigma"])
    return _KEEP[again["_handle"]]


def _flippable(fit):
    return [j for j in POSE_JOINTS if fit["segments"][j]["other"] is not None]


def _flip(fit, segments, with_pair=True, strict=True):
    """The fit with `segments` read the other way. strict: a segment that cannot be turned raises;
    otherwise it is left and the result's "flipped" lists only what did turn."""
    state = fit.get("_state") or _state(fit)
    st, pr, rays, inp = state["st"], state["pr"], state["rays"], state["inp"]
    ok = _flippable(fit)
    bad = [j for j in segments if j not in ok]
    if bad:
        raise ValueError(f"flip: {bad} cannot be flipped (no other reading); the segments that can: {ok}")
    _, _, D0 = _effective(st)
    W0 = {j: _R0(st) @ D0[j] for j in POSE_JOINTS}          # directions in the WORLD: what a caller sees move
    new = dict(st, dirs=dict(st["dirs"]))
    moved = set()
    if "torso" in segments:
        d = np.asarray(fit["segments"]["torso"]["other"], dtype=float)
        new["dirs"]["torso"] = d / np.linalg.norm(d)
        # the pelvis, the heading and the twist settle round the turned torso; the torso itself is held
        new = _refine(new, pr, core_only=True, with_depth=False, max_nfev=80, only=["P", "yaw", "roll", "twist"])
        moved |= {"neck", "l_shoulder", "r_shoulder"} | set(FACE)
    for top in _TOPS:
        low = _LOW[top]
        want = [j for j in (top, low) if j in segments]
        if not want and "torso" not in segments:
            continue
        rds = _limb_readings(new, pr, rays, top)
        if not rds:
            continue
        cur = _closest_reading(st, rds, top)
        target = dict(rds[cur]["toward"])
        for j in want:
            if j in target:
                target[j] = not target[j]
        match = [rd for rd in rds if all(rd["toward"].get(j) == v for j, v in target.items())]
        if not match and want:
            # an upper segment's other reading may exist only with the lower one turned as well: take the
            # reading that has the WANTED segments the other way and is otherwise nearest to the figure
            # (or, when no reading has every wanted segment turned, as many of them as one reading can)
            def turned(rd):
                return sum(1 for j in want if j in rd["toward"] and rd["toward"][j] == target[j])
            most = max(turned(rd) for rd in rds)
            cands = [rd for rd in rds if turned(rd) == most] if most > 0 else []
            cands.sort(key=lambda rd: sum(lift._angle(rd["dirs"][j], D0[j]) for j in rd["dirs"] if j not in want))
            match = cands[:1]
        if match:
            new["dirs"].update(match[0]["dirs"])
            if want:
                moved |= {_SEG_JOINTS[j][1] for j in match[0]["dirs"]}
    pr2 = dict(pr)
    if pr["kind"] is not None:
        pr2["dw"] = np.array([0.0 if k in moved else w for k, w in zip(pr["dnames"], pr["dw"])])
        pr2["dset"] = {k for k in pr["dnames"] if k not in moved and pr2["dw"][pr["dpos"][k]] > 0}
        pr2["mw"] = np.array([0.0 if (_SEG_JOINTS[g][0] in moved or _SEG_JOINTS[g][1] in moved) else w
                              for g, w in zip(pr["mseg"], pr["mw"])])
    # everything settles again EXCEPT the turned segments, which are held: a refinement that is free to
    # slide a turned segment back does, and the result then claimed a flip that had not happened
    # (found by independent tests)
    free_dirs = [j for j in POSE_JOINTS if j in pr["free"] and j not in segments]
    ref = _refine(new, pr2, with_depth=pr["kind"] is not None, max_nfev=120,
                  only=["P", "yaw", "roll", "twist", "turn"] + free_dirs)
    pose_params = ["P", "yaw", "roll", "torso", "twist", "head", "turn"] + [j for j in POSE_JOINTS if j in pr["free"]]

    def world(state_):
        _, _, D = _effective(state_)
        R = _R0(state_)
        return {j: R @ D[j] for j in POSE_JOINTS}
    W1 = world(ref)
    # then once more with the whole POSE free (the build and the stature stay the first reading's), kept
    # only if no turned segment slid back: the picture is then fitted as closely as the first reading's was
    free = _refine(ref, pr2, with_depth=pr["kind"] is not None, max_nfev=120, only=pose_params)
    W2 = world(free)
    if all(lift._angle(W2[j], W1[j]) <= _FLIP_SLIDE and lift._angle(W2[j], W0[j]) > _FLIP_TURNED + 2.0 for j in segments):
        ref, W1 = free, W2
    done = [j for j in segments if lift._angle(W1[j], W0[j]) > _FLIP_TURNED]
    missed = [j for j in segments if j not in done]
    if missed and strict:
        raise ValueError(f"flip: {missed} could not be turned: on this figure the other reading of "
                         f"{'it' if len(missed) == 1 else 'them'} is not reachable from where the segments above now are. "
                         f"The segments that can be flipped: {ok}")
    out = _make_fit(ref, pr2, rays, dict(inp, camera_source="given"), flipped=list(fit.get("flipped", [])) + done,
                    with_pair=False)
    out["camera"] = fit["camera"]
    if with_pair:
        return _strip(out)
    return out


def flip(fit, segments):
    """The fit with the named segments read the other way in depth. See the module docstring."""
    if isinstance(segments, str):
        segments = [segments]
    unknown = [j for j in segments if j not in POSE_JOINTS]
    if unknown:
        raise ValueError(f"flip: unknown segment(s) {unknown}; the segments are {', '.join(POSE_JOINTS)}")
    out = _flip(fit, list(segments), with_pair=True)
    out["pair"] = [_public(out), _public(out)]
    return out


def alternatives(fit, limit=8):
    """Other depth readings of the fit, best score first (the fit itself leads). See the module docstring."""
    if not (isinstance(limit, int) and limit >= 1):
        raise ValueError(f"alternatives: limit must be a positive integer, got {limit!r}")
    state = _state(fit)
    st, pr, rays = state["st"], state["pr"], state["rays"]
    per_limb = []
    for top in _TOPS:
        rds = _limb_readings(st, pr, rays, top)
        if not rds:
            continue
        cur = _closest_reading(st, rds, top)
        rows = []
        for i, rd in enumerate(rds):
            fl = [j for j in rd["toward"] if rd["toward"][j] != rds[cur]["toward"][j]]
            rows.append((_limb_cost(st, pr, rays, rd)[0] - _limb_cost(st, pr, rays, rds[cur])[0], fl))
        per_limb.append(rows)
    combos = [(0.0, [])]
    for rows in per_limb:
        combos = [(c + dc, f + fl) for c, f in combos for dc, fl in rows]
    torso = fit["segments"]["torso"]
    if torso["other"] is not None and torso["margin"] is not None:
        combos += [(c + torso["margin"], f + ["torso"]) for c, f in combos]
    combos = sorted((c for c in combos if c[1]), key=lambda c: (c[0], len(c[1])))
    out = [dict(fit, flipped=[], score=fit["score"])]
    for c, fl in combos:
        if len(out) >= limit:
            break
        try:
            alt = flip(fit, fl)
        except ValueError:
            continue
        alt["flipped"] = list(fl)
        out.append(alt)
    return out[:1] + sorted(out[1:], key=lambda a_: a_["score"])
