"""scene_rig: the step from "a closed surface bound rigidly in the fitted pose" toward a game-engine character.
Smooth skin weights on ANY closed surface around the body18 solids, and that surface re-posed into a standard
A-pose rest (feet on the origin, facing +Z, glTF's own convention), so a GLB can be bound in a rest pose an engine
can retarget, with the fitted pose as just one pose of it.

    from structural3d import scene_rig as srig, scene_mesh as sm, scene_asset as sa
    w = srig.weights(V, F, solids)                         # (n, 16) over scene_mesh.SKIN_JOINTS, rows sum to 1
    rest = srig.rest_joints(J, stature, proportions)       # A-pose joints, same bone lengths, feet at y = 0
    VA, T = srig.repose(V, w, J, rest)                     # the surface in the A-pose; T: one 4x4 per skin joint
    back = srig.pose_back(VA, w, T)                        # the A-pose surface posed back into the fitted pose
    srig.quality(V, VA, back, F)                           # what an engine would see: pose-back error, stretch
    sm.to_glb(mesh_A, path, textures=tex, skeleton={"joints": rest, "weights": srig.top4(w)})

WHY: the GLBs scene_mesh wrote before this carried a RIGID skin bound in the fitted pose (every vertex 100 % one
part): an engine can load it but bending any joint tears the surface at the part border, and there is no rest
pose to retarget an animation onto. Weights: each vertex's distance to each part's solid (scene_solid, the
clavicle bridges skinned to the trunk), a falloff of FALLOFF x stature beyond the nearest, restricted to the
nearest part and its tree neighbours (a hand resting on a hip must not follow the pelvis), smoothed over SMOOTH
mesh rings, at most 4 per vertex. Repose: linear blend skinning; each part turns from its fitted direction to its
A-pose direction by the smallest rotation RELATIVE TO ITS PARENT (twist follows the parent), pelvis and trunk by
full frames (hips / shoulders x spine).
Limits, plainly: LBS collapses volume at strongly bent joints (candy-wrapper at a twisted forearm, a pinched knee);
the hands and feet move rigidly with forearm and shin (body18 has no finger or toe joints); the weights come from
the mannequin's solids, so clothing that hangs off the body (a cloak, a skirt) follows the nearest limb. No
facial rig, no LODs. quality() measures how much of this shows on a given asset.
"""

import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    pass

from . import scene_mesh as sm      # noqa: E402
from . import scene_asset as sa     # noqa: E402

__all__ = ["weights", "rest_joints", "repose", "pose_back", "quality", "top4", "SKIN_JOINTS"]

SKIN_JOINTS = sm.SKIN_JOINTS
SKIN_PARENT = sm.SKIN_PARENT
#: falloff of a part's influence beyond the nearest part's distance, x stature
FALLOFF = 0.012
#: mesh rings the weights are averaged over
SMOOTH = 3
#: which solid part drives which skin joint
_PART_GROUP = {"head": "head", "neck": "neck", "trunk": "trunk", "l_clavicle": "trunk", "r_clavicle": "trunk",
               "l_upper_arm": "l_upper_arm", "r_upper_arm": "r_upper_arm", "l_forearm": "l_forearm",
               "r_forearm": "r_forearm", "l_hand": "l_hand", "r_hand": "r_hand", "l_thigh": "l_thigh",
               "r_thigh": "r_thigh", "l_shin": "l_shin", "r_shin": "r_shin", "l_foot": "l_foot", "r_foot": "r_foot"}
# the body-18 joints that give each skin joint its pivot and its direction (proximal, distal)
_BONE = {"neck": ("neck", "_ears"), "head": ("neck", "_ears"),
         "l_upper_arm": ("l_shoulder", "l_elbow"), "l_forearm": ("l_elbow", "l_wrist"), "l_hand": ("l_elbow", "l_wrist"),
         "r_upper_arm": ("r_shoulder", "r_elbow"), "r_forearm": ("r_elbow", "r_wrist"), "r_hand": ("r_elbow", "r_wrist"),
         "l_thigh": ("l_hip", "l_knee"), "l_shin": ("l_knee", "l_ankle"), "l_foot": ("l_knee", "l_ankle"),
         "r_thigh": ("r_hip", "r_knee"), "r_shin": ("r_knee", "r_ankle"), "r_foot": ("r_knee", "r_ankle")}
_PIVOT = {"l_hand": "l_wrist", "r_hand": "r_wrist", "l_foot": "l_ankle", "r_foot": "r_ankle"}


def _J(J):
    out = {k: np.asarray(v, dtype=float) for k, v in J.items() if v is not None}
    if "l_ear" in out and "r_ear" in out:
        out["_ears"] = (out["l_ear"] + out["r_ear"]) / 2
    elif "nose" in out:
        out["_ears"] = out["nose"]
    hips = [out[k] for k in ("l_hip", "r_hip") if k in out]
    out["_midhip"] = np.mean(hips, axis=0)
    return out


def _neighbours(F, n):
    import scipy.sparse as sps
    F = np.asarray(F, dtype=np.int64)
    r = np.concatenate([F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]])
    c = np.concatenate([F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]])
    A = sps.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    A.data[:] = 1.0
    A = A + sps.identity(n, format="csr")
    deg = np.asarray(A.sum(axis=1)).ravel()
    return A, deg


def weights(V, F, solids, stature=None, falloff=FALLOFF, smooth=SMOOTH):
    """(n, len(SKIN_JOINTS)) smooth skin weights; see the module docstring."""
    V0 = np.asarray(V, dtype=float)
    # weld by position first: an unwrapped mesh splits vertices along its UV seams, and two copies of one point
    # smoothed over different neighbourhoods get different weights, which tears the seam open when re-posed
    # (71 to 81 pieces from one closed surface before this)
    key = np.round(V0 / 1e-6).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    V = V0[first]
    F = inv[np.asarray(F, dtype=np.int64)]
    n = len(V)
    G = len(SKIN_JOINTS)
    gi = {g: i for i, g in enumerate(SKIN_JOINTS)}
    D = np.full((n, G), np.inf)
    for s in solids:
        g = _PART_GROUP.get(str(s.get("part")))
        if g is None:
            continue
        D[:, gi[g]] = np.minimum(D[:, gi[g]], sa._solid_distance(s, V))
    if stature is None:
        stature = float(np.ptp(V[:, 1])) or 1.7
    sig = falloff * stature
    near = np.argmin(D, axis=1)
    allow = np.zeros((G, G), dtype=bool)
    for g, i in gi.items():
        allow[i, i] = True
        p = SKIN_PARENT[g]
        if p:
            allow[i, gi[p]] = allow[gi[p], i] = True
    dmin = D[np.arange(n), near]
    with np.errstate(invalid="ignore", over="ignore"):
        Wt = np.exp(-np.maximum(D - dmin[:, None], 0.0) / sig)
    Wt[~allow[near]] = 0.0
    Wt[~np.isfinite(Wt)] = 0.0
    # pelvis has no solid: the hips' region of the trunk and the thighs' tops share it through the trunk/thigh blend;
    # give the pelvis what the trunk would have below the hip line is not modelled here (trunk carries it)
    Wt /= Wt.sum(axis=1, keepdims=True)
    if smooth:
        A, deg = _neighbours(F, n)
        for _ in range(int(smooth)):
            Wt = (A @ Wt) / deg[:, None]
    return top4_dense(Wt)[inv]


def top4_dense(Wt):
    """Keep each row's four largest weights, renormalised (a glTF JOINTS_0 / WEIGHTS_0 holds four)."""
    Wt = np.asarray(Wt, dtype=float).copy()
    if Wt.shape[1] > 4:
        cut = np.partition(Wt, -4, axis=1)[:, -4][:, None]
        Wt[Wt < cut] = 0.0
    s = Wt.sum(axis=1, keepdims=True)
    s[s == 0] = 1.0
    return Wt / s


def top4(Wt):
    """(joint indices (n, 4) uint8, weights (n, 4) float32) for scene_mesh.to_glb's skeleton['weights']."""
    Wt = np.asarray(Wt, dtype=float)
    idx = np.argsort(-Wt, axis=1)[:, :4]
    w = np.take_along_axis(Wt, idx, axis=1)
    s = w.sum(axis=1, keepdims=True)
    s[s == 0] = 1.0
    return idx.astype(np.uint8), (w / s).astype(np.float32)


def rest_joints(J, stature, proportions=None, pose="a_pose"):
    """The same figure (stature, build) in a rest pose, standing on y = 0 at the origin, facing +Z."""
    from . import figure_poses as fp
    shp = fp.figure(pose, stature=float(stature), proportions=proportions or None)
    R = fp.joints(shp["pose"], shp["stature"], root=shp["root"], proportions=proportions or None)
    return {k: np.asarray(v, dtype=float) for k, v in R.items()}


def _unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _frame(x, y):
    """Rotation whose columns are an orthonormal frame with y exact and x orthogonalised."""
    y = _unit(y)
    x = _unit(x - (x @ y) * y)
    z = np.cross(x, y)
    return np.column_stack([x, y, z])


def _rot_between(a, b):
    """The smallest rotation taking unit a onto unit b."""
    a, b = _unit(a), _unit(b)
    v = np.cross(a, b)
    c = float(a @ b)
    if c < -1 + 1e-9:
        p = np.cross(a, [1.0, 0, 0])
        if np.linalg.norm(p) < 1e-6:
            p = np.cross(a, [0, 1.0, 0])
        p = _unit(p)
        return 2 * np.outer(p, p) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def transforms(J_from, J_to):
    """{skin joint: 4x4} rigid transforms carrying each part from pose J_from to pose J_to (see the docstring)."""
    A, B = _J(J_from), _J(J_to)
    R = {}
    T = {}
    for g in SKIN_JOINTS:
        if g in ("pelvis", "trunk"):
            if g == "pelvis":
                xa, xb = A["l_hip"] - A["r_hip"], B["l_hip"] - B["r_hip"]
            else:
                xa, xb = A["l_shoulder"] - A["r_shoulder"], B["l_shoulder"] - B["r_shoulder"]
            ya, yb = A["neck"] - A["_midhip"], B["neck"] - B["_midhip"]
            R[g] = _frame(xb, yb) @ _frame(xa, ya).T
            pa, pb = A["_midhip"], B["_midhip"]
        else:
            p0, p1 = _BONE[g]
            par = SKIN_PARENT[g]
            da = R[par] @ (A[p1] - A[p0])          # the fitted direction carried by the parent's turn
            R[g] = _rot_between(da, B[p1] - B[p0]) @ R[par]
            piv = _PIVOT.get(g, p0)
            pa, pb = A[piv], B[piv]
        M = np.eye(4)
        M[:3, :3] = R[g]
        M[:3, 3] = pb - R[g] @ pa
        T[g] = M
    return T


def _lbs(V, Wt, Ms):
    V = np.asarray(V, dtype=float)
    out = np.zeros_like(V)
    for i, g in enumerate(SKIN_JOINTS):
        w = Wt[:, i]
        if not np.any(w):
            continue
        M = Ms[g]
        out += w[:, None] * (V @ M[:3, :3].T + M[:3, 3])
    return out


def repose(V, Wt, J_from, J_to):
    """(V in pose J_to, {skin joint: 4x4 from -> to}) by linear blend skinning."""
    T = transforms(J_from, J_to)
    return _lbs(V, Wt, T), T


def pose_back(VA, Wt, T):
    """The re-posed surface skinned back by the inverse transforms: what an engine shows when the A-pose asset
    is posed into the fitted pose."""
    inv = {g: np.linalg.inv(M) for g, M in T.items()}
    return _lbs(VA, Wt, inv)


def _areas(V, F):
    return 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)


def quality(V, VA, back, F):
    """What re-posing did to the surface: pose-back error (mm), face-area stretch in the A-pose, flipped faces."""
    F = np.asarray(F, dtype=np.int64)
    err = np.linalg.norm(np.asarray(back) - np.asarray(V), axis=1) * 1000
    a0, a1 = _areas(V, F), _areas(VA, F)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = a1 / a0
    n0 = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n1 = np.cross(VA[F[:, 1]] - VA[F[:, 0]], VA[F[:, 2]] - VA[F[:, 0]])
    ok = a0 > 1e-12
    return {"pose_back_mm": {"median": round(float(np.median(err)), 2), "p95": round(float(np.percentile(err, 95)), 2),
                             "max": round(float(err.max()), 2)},
            "area_ratio": {"p5": round(float(np.percentile(r[ok], 5)), 3), "p95": round(float(np.percentile(r[ok], 95)), 3),
                           "share_below_half": round(float(np.mean(r[ok] < 0.5)), 4),
                           "share_above_double": round(float(np.mean(r[ok] > 2.0)), 4)},
            "flipped_faces": int(np.sum((n0 * n1).sum(axis=1) < 0)), "faces": int(len(F))}
