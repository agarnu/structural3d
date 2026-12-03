"""scene_lines: the camera of a picture from the straight lines seen in it. No learned model.

Line segments (found by something else: a line detector, a hand tracing, or segments_of() below)
-> the points where families of them converge (vanishing points) -> the pinhole camera (focal
length, pitch, roll, heading) that puts those points there. The last step is scene_nd's own
geometry (Caprile & Torre: two perpendicular directions vanishing at v1, v2 satisfy
(v1 - c) . (v2 - c) = -f**2, c the principal point); this module finds the points and fits the
camera to the segments.

    from structural3d import scene_lines as sl
    segs = [[x0, y0, x1, y1], ...]                 # picture pixels, y grows DOWN
    vp = sl.vanishing_points(segs, (832, 1216))    # the convergence points, strongest first
    cam = sl.camera_from_segments(segs, (832, 1216))
    cam["f"], cam["fov"], cam["pitch_deg"], cam["roll_deg"], cam["kind"], cam["assumed"]
    cam["camera"]                                  # a crane-scene/1 record camera: put it in a scene's
                                                   # "cameras" list and scene_project draws with it

Everything comes back as plain dicts, lists, floats and ints (JSON-ready). Nothing is dropped
silently: a segment no point claims is listed in "unassigned"; every assumption the camera rests
on is a plain sentence in "assumed". Bad input raises ValueError saying what is valid.

vanishing_points(segments, size, max_points=3, tol_deg=2.0, min_support=4, seed=0)
    segments   [[x0, y0, x1, y1], ...] in picture pixels (y down); a numpy (n, 4) array works too.
               A segment of zero length, or with a non-finite coordinate, is refused (with its index).
    size       (w, h) of the picture, pixels. Its middle is the picture's centre; its diagonal sets
               the "very far" scale.
    max_points stop after this many points.  tol_deg: a segment SUPPORTS a point when the angle
               between it and the line from its midpoint to the point is under tol_deg.
    min_support a point needs at least this many supporting segments; the search stops at the
               first one that does not have them.  seed: the random sampling is deterministic for
               a given seed (numpy default_rng); the input is never modified.
    Returns {"points": [point, ...], "unassigned": [segment indices no point claims], "segments": n}
    Each point, strongest (largest total supporting length) first:
        {"at": [x, y] or None,   where its lines meet, pixels; None when it is not finite
         "direction": [dx, dy],  unit. For a point at infinity (or farther than 50 x the picture's
                                 diagonal) the direction its lines run, sign chosen so dx > 0 (or
                                 dy > 0 when dx == 0). For a finite point: the direction from the
                                 picture's centre toward it ([1, 0] when it IS the centre).
         "finite": bool,         False when the point is farther than 50 x the diagonal from the
                                 picture's centre (or exactly at infinity): its lines are nearly
                                 parallel on the page and "at" is None.
         "support": int,         how many segments support it (each segment supports at most one point)
         "length": float,        their total length, pixels
         "members": [int],       their indices into `segments`, ascending
         "misfit_deg": float}    mean angle between each member and the line from its midpoint to the
                                 point (0 for perfect lines)
    Method: RANSAC over pairs of segments (drawn in proportion to length): each pair's lines meet at
    a candidate point, scored by the total LENGTH of segments within tol_deg of it. The best is
    refined by least squares (Gauss-Newton on the distance of each member's endpoints from the line
    through its midpoint and the point, so longer segments weigh more) and its members removed; then
    the next. Finally every segment is given to the point it fits best (if within tol_deg) and each
    point is refined once more.

camera_from_segments(segments, size, up="y", fov_hint=None, seed=0)
    up       "x" | "y" | "z": which world axis is vertical. The vertical family is the one whose
             lines run most nearly up-down on the page (judged at the picture's centre).
    fov_hint degrees across the picture's width, used ONLY when the focal length cannot be measured
             (one-point perspective); default 50 then, and "assumed" says which was used.
    Returns
        {"camera": {"id": "recovered", "pose": {"eye": [0, 1.6, 0], "matrix": [[3] x 3]},
                    "lens": "gnomonic", "f": float, "image": {"w": w, "h": h}}
                   a crane-scene/1 record camera. matrix rows = the camera's right, down, forward
                   axes in world coordinates (scene_nd's R). The eye is at height 1.6 on the up axis
                   because directions cannot tell where the camera is; move it as needed (the
                   rotation and f stay valid). The principal point is the picture's middle, so
                   no "center" member is written.
         "f": float          focal length, pixels
         "fov": float        degrees across the width
         "pitch_deg": float  positive = looking down (the angle of the forward axis below horizontal)
         "roll_deg": float   positive = the world's up leans to the RIGHT on the page (the camera is
                             turned counter-clockwise about its forward axis)
         "heading_deg": float the forward axis's compass angle from the world's -z toward +x
                             (y up; for up="z": from +y toward +x; up="x": from -z toward +y), in [0, 360).
                             Only meaningful up to the axis ambiguity below: it is exact modulo 90.
         "kind": "one-point" | "two-point" | "three-point": how many of the three axis families
                             vanish at a finite point (within 50 x the diagonal) for the returned camera
         "axes": {"x": point index or None, "y": ..., "z": ...}: which entry of points["points"] is
                             that world axis's family (None: no found point matched; that axis was
                             completed as the cross product of the other two)
         "vanishing": {"+x" | "-x": [x, y] | None, ... "y", "z"}: scene_nd.vanishing_points() of the
                             returned camera (the key's sign is the end in front of the camera), with
                             the same "very far" rule as "finite": a point farther than 50 x the
                             diagonal from the centre is None here (scene_nd itself returns such an
                             axis as a huge but finite number, e.g. 1e18, when it is parallel to the
                             picture only to rounding)
         "residual_deg": float mean angle between each supporting segment and the line from its
                             midpoint to the returned camera's vanishing point for its axis
         "supporting": int    how many segments that mean is over (within tol_deg of an axis point)
         "f_pairs": [{"axes": ["x", "z"], "f": float}, ...]: the focal length each pair of found
                             FINITE perpendicular points gives on its own, (v1 - c) . (v2 - c) = -f**2
                             (c the picture's centre). Three-point perspective gives three of them.
         "f_spread": float | None: (max - min) / median of f_pairs when there are 2 or more
         "f_measured": bool   False when f came from fov_hint or the 50-degree default
         "reliable": bool, "cautions": [str]   whether the answer can be leaned on, and why not: the
                             focal length assumed, or resting on a vanishing point more than 8
                             diagonals away, or fewer than half the segments agreeing with the
                             camera, or the vanishing-point pairs disagreeing about f. READ THESE:
                             a small residual_deg does not mean a measured camera. On real
                             photographs of a figure in front of one strong line family (measured)
                             f came out between 517 and 3151 px for similar pictures.
         "assumed": [str]     every assumption, in words: the principal point is the picture's
                             centre; square pixels, no lens distortion; which found family is which
                             axis and why (x vs z and each axis's sign cannot be told from lines);
                             the focal length when it could not be measured; the eye position.
         "points": the vanishing_points() result the camera was fitted from (called with
                             max_points=4: a spurious fourth family from clutter is then simply
                             not chosen, and it shows up here)}
    Method: every pair of found points is a hypothesis for two perpendicular axes (f from the pair
    when both are finite and on opposite sides of the centre, else from fov_hint / 50 degrees);
    the third axis is their cross product. Each hypothesis is refined by Gauss-Newton on the
    rotation (and f, when it is measurable) against ALL segments, each assigned to whichever of the
    three axis vanishing points it fits best within 2 degrees; the hypothesis whose camera explains
    the most segment length wins. f is held fixed when fewer than two axis points are finite.
    Raises ValueError (plain message) for fewer than 2 * 4 segments, or when no vanishing point has
    4 supporting segments.
    The kernel agrees: scene_nd.camera_from_vanishing_points(result["vanishing"], size=size) rebuilds
    the returned rotation and f exactly (to 1e-14) for "three-point". For "two-point" it does NOT quite:
    the kernel makes the third axis exactly parallel to the picture and puts the principal point on
    the line between the two points (the picture's centre projected onto it), which turns the camera
    by up to about 1 degree; this module keeps the centre and the measured (nearly parallel) axis.

segments_of(scene, view, min_px=8.0)
    [[x0, y0, x1, y1], ...]: the straight strokes of the scene's picture (scene_project.draw), every
    polyline cut into its chords, each chord clipped to the picture rectangle, chords shorter than
    min_px dropped. scene_project.draw does no hidden-line removal, so hidden edges are included.
    For making test input and for checking a recovered camera against a known scene.

Known limits (say them when they matter): one principal point (the centre) is assumed and not
estimated, so a cropped or shifted-lens picture biases f and pitch; lens distortion is not modelled
(curved lines in a wide picture fit poorly); the eye position and the scale of the scene are not
recoverable from lines; which horizontal axis is "x" and each axis's sign are a convention, not a
measurement; a picture whose lines come mostly from one plane gives two families, and its third
axis is only the cross product.
"""

import math

import numpy as np

from . import scene_nd as nd

__all__ = ["vanishing_points", "camera_from_segments", "segments_of"]

#: a point farther than this many picture diagonals from the centre is reported as not finite
FAR_DIAGONALS = 50.0
#: a vanishing point farther than this many diagonals is too far to fix a focal length by (cautions)
WEAK_DIAGONALS = 8.0
#: under this share of the segments agreeing with the camera, the picture is mostly something else (cautions)
MIN_SUPPORT_SHARE = 0.5
#: RANSAC pair samples per point searched
_RANSAC_ITERS = 400
#: Gauss-Newton steps per refinement
_GN_STEPS = 8
#: a hypothesis pair whose two directions are further than this from perpendicular is skipped
_PAIR_MAX_SKEW_DEG = 20.0
#: the default field of view when f cannot be measured and no hint is given
DEFAULT_FOV = 50.0
#: points searched by camera_from_segments
_CAMERA_MAX_POINTS = 4
_AXES = ("x", "y", "z")


# ---------- input ----------

def _size(size):
    try:
        w, h = (float(v) for v in size)
    except (TypeError, ValueError):
        raise ValueError(f"size must be the picture's (w, h) in pixels, got {size!r}") from None
    if not (w > 0 and h > 0 and math.isfinite(w) and math.isfinite(h)):
        raise ValueError(f"size must be two positive numbers (w, h), got {size!r}")
    return w, h


def _segments(segments):
    try:
        S = np.array(segments, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("segments must be a list of [x0, y0, x1, y1] (picture pixels)") from None
    if S.size == 0:
        S = S.reshape(0, 4)
    if S.ndim != 2 or S.shape[1] != 4:
        raise ValueError(f"segments must be a list of [x0, y0, x1, y1] (picture pixels); got an array of "
                         f"shape {S.shape}")
    bad = np.where(~np.all(np.isfinite(S), axis=1))[0]
    if len(bad):
        raise ValueError(f"segment {int(bad[0])} has a non-finite coordinate ({S[bad[0]].tolist()}); "
                         f"{len(bad)} such segment(s) in all: give finite pixel coordinates")
    L = np.hypot(S[:, 2] - S[:, 0], S[:, 3] - S[:, 1])
    zero = np.where(L == 0)[0]
    if len(zero):
        raise ValueError(f"segment {int(zero[0])} has zero length ({S[zero[0]].tolist()}); {len(zero)} such "
                         f"segment(s) in all: a segment needs two distinct endpoints")
    return S, L


class _Frame:
    """Normalised picture coordinates u = (p - c) / s, c the centre, s half the diagonal."""

    def __init__(self, S, size):
        self.w, self.h = size
        self.c = np.array([self.w / 2.0, self.h / 2.0])
        self.diag = float(math.hypot(self.w, self.h))
        self.s = self.diag / 2.0
        P0 = (S[:, :2] - self.c) / self.s
        P1 = (S[:, 2:] - self.c) / self.s
        one = np.ones((len(S), 1))
        self.p0 = np.hstack([P0, one])
        self.p1 = np.hstack([P1, one])
        self.m = np.hstack([(P0 + P1) / 2.0, one])
        lines = np.cross(self.p0, self.p1)
        self.lines = lines / np.linalg.norm(lines[:, :2], axis=1, keepdims=True)
        t = P1 - P0
        self.t = t / np.linalg.norm(t, axis=1, keepdims=True)
        self.half_len = np.linalg.norm(P1 - P0, axis=1) / 2.0     # normalised units


def _dist(F, v, idx=None):
    """Signed distance (normalised units) of each segment's first endpoint from the line through its
    midpoint and the homogeneous point v (3,). Continuous in v, also through infinity."""
    m = F.m if idx is None else F.m[idx]
    p0 = F.p0 if idx is None else F.p0[idx]
    lv = np.cross(m, v)
    n = np.linalg.norm(lv[:, :2], axis=1)
    n = np.where(n > 0, n, np.inf)              # v exactly at the midpoint: no line, no fit
    return np.einsum("ij,ij->i", lv, p0) / n


def _misfit(F, v, idx=None):
    """Angle (radians) between each segment and the line from its midpoint to v."""
    d = _dist(F, v, idx)
    h = F.half_len if idx is None else F.half_len[idx]
    s = np.clip(np.abs(d) / h, 0.0, 1.0)
    out = np.arcsin(s)
    m = F.m if idx is None else F.m[idx]
    lv = np.cross(m, v)
    out[np.linalg.norm(lv[:, :2], axis=1) == 0] = np.pi / 2
    return out


def _tangent(v):
    a = np.array([1.0, 0, 0]) if abs(v[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(v, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(v, e1)
    return e1, e2


def _refine_point(F, v, idx):
    """Gauss-Newton on the unit sphere: minimise the squared endpoint distances of segments idx."""
    v = v / np.linalg.norm(v)
    if len(idx) < 2:
        return v
    h = 1e-7
    for _ in range(_GN_STEPS):
        r = _dist(F, v, idx)
        e1, e2 = _tangent(v)
        J = np.empty((len(idx), 2))
        for k, e in enumerate((e1, e2)):
            vp = v + h * e
            J[:, k] = (_dist(F, vp / np.linalg.norm(vp), idx) - r) / h
        try:
            step = np.linalg.lstsq(J, -r, rcond=None)[0]
        except np.linalg.LinAlgError:
            break
        vn = v + step[0] * e1 + step[1] * e2
        vn /= np.linalg.norm(vn)
        if np.sum(_dist(F, vn, idx) ** 2) > np.sum(r ** 2):
            break
        v = vn
        if np.linalg.norm(step) < 1e-12:
            break
    return v


def _describe_point(F, v, members, L):
    """The public dict for homogeneous normalised point v."""
    v = v / np.linalg.norm(v)
    far = FAR_DIAGONALS * F.diag / F.s           # in normalised units
    xy, wv = v[:2], v[2]
    finite = bool(abs(wv) > 0 and np.linalg.norm(xy) < far * abs(wv))
    if finite:
        at = xy / wv
        # at the centre itself the direction is undefined: [1, 0]
        dvec = at / np.linalg.norm(at) if np.linalg.norm(at) > 1e-9 else np.array([1.0, 0.0])
        at_px = (at * F.s + F.c).tolist()
    else:
        dvec = xy / np.linalg.norm(xy)
        if dvec[0] < 0 or (dvec[0] == 0 and dvec[1] < 0):
            dvec = -dvec
        at_px = None
    members = sorted(int(i) for i in members)
    mis = _misfit(F, v, np.array(members, dtype=int)) if members else np.zeros(0)
    return {"at": at_px, "direction": [float(dvec[0]), float(dvec[1])], "finite": finite,
            "support": len(members), "length": float(L[members].sum()) if members else 0.0,
            "members": members, "misfit_deg": float(np.degrees(mis.mean())) if members else 0.0}


def _find_points(S, L, size, max_points, tol_deg, min_support, seed):
    F = _Frame(S, size)
    n = len(S)
    tol = math.radians(tol_deg)
    rng = np.random.default_rng(seed)
    free = np.ones(n, dtype=bool)
    found = []
    while len(found) < max_points:
        idx = np.where(free)[0]
        if len(idx) < max(2, min_support):
            break
        w = L[idx] / L[idx].sum()
        best, best_score = None, -1.0
        A = rng.choice(idx, size=_RANSAC_ITERS, p=w)
        B = rng.choice(idx, size=_RANSAC_ITERS, p=w)
        for a, b in zip(A, B):
            if a == b:
                continue
            v = np.cross(F.lines[a], F.lines[b])
            nv = np.linalg.norm(v)
            if nv < 1e-12:
                continue
            v = v / nv
            score = L[idx][_misfit(F, v, idx) < tol].sum()
            if score > best_score:
                best, best_score = v, score
        if best is None:
            break
        v = best
        for _ in range(3):
            inl = idx[_misfit(F, v, idx) < tol]
            if len(inl) < 2:
                break
            v = _refine_point(F, v, inl)
        inl = idx[_misfit(F, v, idx) < tol]
        if len(inl) < min_support:
            break
        found.append(v)
        free[inl] = False
    # final pass: each segment to the point it fits best, then refine each once more
    members = [[] for _ in found]
    if found:
        M = np.stack([_misfit(F, v) for v in found])        # (k, n)
        best = np.argmin(M, axis=0)
        ok = M[best, np.arange(n)] < tol
        for i in range(len(found)):
            mem = np.where(ok & (best == i))[0]
            if len(mem) >= 2:
                found[i] = _refine_point(F, found[i], mem)
        M = np.stack([_misfit(F, v) for v in found])
        best = np.argmin(M, axis=0)
        ok = M[best, np.arange(n)] < tol
        members = [np.where(ok & (best == i))[0] for i in range(len(found))]
    pts = [(_describe_point(F, v, mem, L), v) for v, mem in zip(found, members)]
    pts = [p for p in pts if p[0]["support"] >= min_support]
    pts.sort(key=lambda p: -p[0]["length"])
    claimed = set()
    for p, _ in pts:
        claimed.update(p["members"])
    unassigned = [i for i in range(n) if i not in claimed]
    return {"points": [p for p, _ in pts], "unassigned": unassigned, "segments": n}, [v for _, v in pts], F


def vanishing_points(segments, size, max_points=3, tol_deg=2.0, min_support=4, seed=0):
    """Where families of the segments converge. See the module docstring for the full contract."""
    size = _size(size)
    S, L = _segments(segments)
    if not (isinstance(max_points, (int, np.integer)) and max_points >= 1):
        raise ValueError(f"max_points must be a positive integer, got {max_points!r}")
    if not (float(tol_deg) > 0 and float(tol_deg) < 90):
        raise ValueError(f"tol_deg must be an angle in degrees between 0 and 90, got {tol_deg!r}")
    if not (isinstance(min_support, (int, np.integer)) and min_support >= 2):
        raise ValueError(f"min_support must be an integer >= 2 (two lines make any point), got {min_support!r}")
    out, _, _ = _find_points(S, L, size, int(max_points), float(tol_deg), int(min_support), seed)
    return out


# ---------- the camera ----------

def _rodrigues(w):
    th = float(np.linalg.norm(w))
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if th < 1e-15:
        return np.eye(3) + K
    return np.eye(3) + math.sin(th) / th * K + (1 - math.cos(th)) / th ** 2 * (K @ K)


def _axis_vp(R, f, F, a):
    """Homogeneous normalised vanishing point of world axis a: (f/s d_x, f/s d_y, d_z), d = R e_a."""
    d = R[:, a]
    return np.array([f / F.s * d[0], f / F.s * d[1], d[2]])


def _assign(F, R, f, tol):
    M = np.stack([_misfit(F, _axis_vp(R, f, F, a)) for a in range(3)])
    best = np.argmin(M, axis=0)
    mis = M[best, np.arange(M.shape[1])]
    return best, mis, mis < tol


def _residuals(F, R, f, best, inl):
    r = []
    for a in range(3):
        idx = np.where(inl & (best == a))[0]
        if len(idx):
            r.append(_dist(F, _axis_vp(R, f, F, a), idx))
    return np.concatenate(r) if r else np.zeros(0)


def _refine_camera(F, R, f, free_f, tol, rounds=3):
    """Gauss-Newton on rotation (3) and log f (1, if free_f) against the segments each assigned to
    the axis vanishing point it fits best within tol."""
    h = 1e-7
    for _ in range(rounds):
        best, _, inl = _assign(F, R, f, tol)
        if inl.sum() < 3:
            break
        for _ in range(_GN_STEPS):
            r = _residuals(F, R, f, best, inl)
            npar = 4 if free_f else 3
            J = np.empty((len(r), npar))
            for k in range(3):
                e = np.zeros(3)
                e[k] = h
                J[:, k] = (_residuals(F, _rodrigues(e) @ R, f, best, inl) - r) / h
            if free_f:
                J[:, 3] = (_residuals(F, R, f * math.exp(h), best, inl) - r) / h
            step = np.linalg.lstsq(J, -r, rcond=None)[0]
            Rn = _rodrigues(step[:3]) @ R
            U, _, Vt = np.linalg.svd(Rn)
            Rn = U @ Vt
            fn = f * math.exp(step[3]) if free_f else f
            if np.sum(_residuals(F, Rn, fn, best, inl) ** 2) > np.sum(r ** 2):
                break
            R, f = Rn, fn
            if np.linalg.norm(step) < 1e-12:
                break
    return R, f


def _finite_axes(F, R, f):
    far = FAR_DIAGONALS * F.diag
    out = []
    for a in range(3):
        d = R[:, a]
        out.append(bool(abs(d[2]) > 0 and f * np.linalg.norm(d[:2]) < far * abs(d[2])))
    return out


def _cam_dir(v, f, F):
    """Camera-frame unit direction of homogeneous normalised point v under focal f (pixels)."""
    d = np.array([v[0] * F.s, v[1] * F.s, v[2] * f])
    return d / np.linalg.norm(d)


def camera_from_segments(segments, size, up="y", fov_hint=None, seed=0):
    """The pinhole camera that makes the segments converge where they do. See the module docstring."""
    size = _size(size)
    S, L = _segments(segments)
    if up not in _AXES:
        raise ValueError(f"up must be 'x', 'y' or 'z' (the world axis that is vertical), got {up!r}")
    if fov_hint is not None:
        fh = float(fov_hint)
        if not (0 < fh < 180):
            raise ValueError(f"fov_hint is the field of view across the width in degrees, 0 < fov < 180; "
                             f"got {fov_hint!r}")
    min_support, tol_deg = 4, 2.0
    if len(S) < 2 * min_support:
        raise ValueError(f"{len(S)} segment(s) is too few to recover a camera: at least {2 * min_support} are "
                         f"needed (two families of {min_support} converging lines); give more straight edges")
    pts, vs, F = _find_points(S, L, size, _CAMERA_MAX_POINTS, tol_deg, min_support, seed)
    if not vs:
        raise ValueError(f"no vanishing point has {min_support} supporting segments (within {tol_deg} degrees): "
                         f"the segments do not converge in families, so no perspective camera can be read off "
                         f"them; {len(S)} segments were given")
    tol = math.radians(tol_deg)
    w, h = size
    f_hint = (w / 2.0) / math.tan(math.radians((fov_hint if fov_hint is not None else DEFAULT_FOV) / 2.0))
    P = pts["points"]

    # hypotheses: (columns of R as camera directions, f, f measured?)
    hyps = []
    for i in range(len(vs)):
        for j in range(i + 1, len(vs)):
            measured = False
            fi = f_hint
            if P[i]["finite"] and P[j]["finite"]:
                a = np.array(P[i]["at"]) - F.c
                b = np.array(P[j]["at"]) - F.c
                if a @ b < 0:
                    fi, measured = math.sqrt(-(a @ b)), True
            di, dj = _cam_dir(vs[i], fi, F), _cam_dir(vs[j], fi, F)
            if abs(di @ dj) > math.sin(math.radians(_PAIR_MAX_SKEW_DEG)):
                continue
            U, _, Vt = np.linalg.svd(np.column_stack([di, dj]), full_matrices=False)
            Q = U @ Vt                                  # nearest orthonormal pair
            dk = np.cross(Q[:, 0], Q[:, 1])
            hyps.append((np.column_stack([Q[:, 0], Q[:, 1], dk]), fi, measured))
    if len(vs) == 1 or not hyps:
        # one family: its direction is the depth axis; the others along the page axes (fixed by refinement)
        d = _cam_dir(vs[0], f_hint, F)
        a = np.array([1.0, 0, 0]) - d[0] * d
        a /= np.linalg.norm(a)
        hyps.append((np.column_stack([d, a, np.cross(d, a)]), f_hint, False))

    best = None
    for M0, f0, measured in hyps:
        R = M0.copy()
        if np.linalg.det(R) < 0:
            R[:, 2] = -R[:, 2]
        R, f = _refine_camera(F, R, f0, measured, tol)
        nfin = sum(_finite_axes(F, R, f))
        if measured and nfin < 2:
            R, f = _refine_camera(F, R, f_hint, False, tol)
            measured = False
        elif not measured and nfin >= 2:
            Rm, fm = _refine_camera(F, R, f, True, tol)
            if sum(_finite_axes(F, Rm, fm)) >= 2 and 0.05 * f_hint < fm < 50 * f_hint:
                R, f, measured = Rm, fm, True
        _, mis, inl = _assign(F, R, f, tol)
        score = (float(L[inl].sum()), -float(mis[inl].mean()) if inl.any() else 0.0)
        if best is None or score > best[0]:
            best = (score, R, f, measured)
    _, R, f, measured = best

    # label the columns: vertical = the family running most nearly up-down at the picture's centre
    u = _AXES.index(up)
    cols = [R[:, a] for a in range(3)]
    vert = int(np.argmax([abs(c[1]) / max(np.linalg.norm(c[:2]), 1e-300) if np.linalg.norm(c[:2]) > 1e-12 else 0.0
                          for c in cols]))
    hor = [a for a in range(3) if a != vert]
    # world axis order after up: (u+1, u+2) with e_{u+1} = e_{u+2} x e_u (right-handed)
    # the horizontal family more along the camera's right is axis u+2 (x when y is up)
    right = max(hor, key=lambda a: abs(cols[a][0]))
    other = hor[0] if hor[1] == right else hor[1]
    c_up = cols[vert] * (1.0 if cols[vert][1] <= 0 else -1.0)      # world up points up the page
    c_r = cols[right] * (1.0 if cols[right][0] >= 0 else -1.0)      # its + end to the right
    c_o = np.cross(c_r, c_up)
    Rcols = [None, None, None]
    Rcols[u] = c_up
    Rcols[(u + 2) % 3] = c_r
    Rcols[(u + 1) % 3] = c_o
    Rc = np.column_stack(Rcols)          # column a = world axis a in camera coordinates: Rc = R (world -> camera)
    old_of_new = {u: vert, (u + 2) % 3: right, (u + 1) % 3: other}

    # which found point is which axis: the one whose point fits that axis's vanishing point best
    best_idx, mis_all, inl = _assign(F, Rc, f, tol)
    axes_map = {}
    for a in range(3):
        mem = set(np.where(inl & (best_idx == a))[0].tolist())
        cand = None
        for k, p in enumerate(P):
            ov = len(mem & set(p["members"]))
            if ov >= max(min_support, p["support"] // 2) and (cand is None or ov > cand[1]):
                cand = (k, ov)
        axes_map[_AXES[a]] = None if cand is None else cand[0]

    finite = _finite_axes(F, Rc, f)
    kind = {1: "one-point", 2: "two-point", 3: "three-point"}.get(sum(finite), "one-point")

    # f from each pair of finite found points that were matched to axes
    f_pairs = []
    matched = [(a, axes_map[a]) for a in _AXES if axes_map[a] is not None and P[axes_map[a]]["finite"]]
    for x in range(len(matched)):
        for y in range(x + 1, len(matched)):
            va = np.array(P[matched[x][1]]["at"]) - F.c
            vb = np.array(P[matched[y][1]]["at"]) - F.c
            if va @ vb < 0:
                f_pairs.append({"axes": [matched[x][0], matched[y][0]], "f": float(math.sqrt(-(va @ vb)))})
    fp = [q["f"] for q in f_pairs]
    f_spread = float((max(fp) - min(fp)) / np.median(fp)) if len(fp) >= 2 else None

    Rworld = Rc                           # scene_nd's R: rows = camera axes in world, R @ e_a = column a
    eye = [0.0, 0.0, 0.0]
    eye[u] = 1.6
    cam = nd.Camera(R=Rworld, c=np.array(eye), lens="gnomonic", f=f, size=size, id="recovered")
    far_px = FAR_DIAGONALS * F.diag
    vanish = {k: (None if v is None or np.linalg.norm(np.asarray(v) - F.c) >= far_px else [float(v[0]), float(v[1])])
              for k, v in nd.vanishing_points(cam).items()}

    _, mis_fin, inl_fin = _assign(F, Rc, f, tol)
    residual = float(np.degrees(mis_fin[inl_fin].mean())) if inl_fin.any() else None

    upv = np.zeros(3)
    upv[u] = 1.0
    fwd, rgt, dwn = Rworld[2], Rworld[0], Rworld[1]
    pitch = math.degrees(math.asin(float(np.clip(-fwd @ upv, -1, 1))))
    roll = math.degrees(math.atan2(float(rgt @ upv), float(-dwn @ upv)))
    a0, a1 = (u + 1) % 3, (u + 2) % 3        # y up: a0 = z, a1 = x; heading from -a0 toward +a1
    heading = math.degrees(math.atan2(float(fwd[a1]), float(-fwd[a0]))) % 360.0

    fov = math.degrees(2 * math.atan((w / 2.0) / f))
    names = {u: up, (u + 2) % 3: _AXES[(u + 2) % 3], (u + 1) % 3: _AXES[(u + 1) % 3]}
    assumed = [
        f"the principal point is the picture's centre ({F.c[0]:g}, {F.c[1]:g}); it is not estimated",
        "square pixels and no lens distortion (a pinhole: straight lines stay straight)",
        f"the vertical world axis '{up}' is the family whose lines run most nearly up-down on the page; "
        f"its + end points up the page",
        f"of the two horizontal families, the one more nearly along the picture's width is "
        f"'{names[(u + 2) % 3]}' (+ end toward the right of the page) and the other is "
        f"'{names[(u + 1) % 3]}' (sign set by right-handedness): which horizontal axis is which, and the "
        f"signs, cannot be told from lines",
        f"the eye is at {eye}: directions fix the rotation and focal length, never the position or scale",
    ]
    if not measured:
        src = (f"fov_hint = {float(fov_hint):g} degrees" if fov_hint is not None
               else f"the default of {DEFAULT_FOV:g} degrees")
        assumed.append(f"the focal length could not be measured (fewer than two finite perpendicular vanishing "
                       f"points): f = {f:.6g} px from {src} across the width")
    missing = [a for a in _AXES if axes_map[a] is None]
    if missing:
        assumed.append(f"no found family matched axis {', '.join(repr(a) for a in missing)}: its direction is the "
                       f"cross product of the other two")

    # how far the answer can be trusted, said in words (measured: on real photographs of a
    # figure on a railway platform the focal length came out anywhere from 517 to 3151 px, with a small
    # residual every time: one strong vanishing point, the second 20 diagonals away, and the figure's
    # own limbs counted as lines of the scene. A small residual does not mean a measured camera.)
    cautions = []
    near = [float(np.linalg.norm(np.asarray(v) - F.c) / F.diag) for v in nd.vanishing_points(cam).values()
            if v is not None and np.all(np.isfinite(v)) and np.linalg.norm(np.asarray(v) - F.c) < far_px]
    n_near = sum(1 for d_ in near if d_ <= WEAK_DIAGONALS)
    if not measured:
        cautions.append("the focal length is assumed, not measured: fov, and the pitch read off it, are only as good as that assumption")
    elif n_near < 2:
        cautions.append(f"only {n_near} vanishing point(s) lie within {WEAK_DIAGONALS:g} picture diagonals of the centre: the focal "
                        f"length rests on one that is far away, where a one-degree error in its lines changes it severalfold. "
                        f"Treat f, fov and pitch as rough; give fov_hint if you know the lens")
    n_segments = len(S)
    share = float(inl_fin.sum()) / max(1, n_segments)
    if share < MIN_SUPPORT_SHARE:
        cautions.append(f"only {int(inl_fin.sum())} of {n_segments} segments agree with this camera: the rest are lines of something "
                        f"else (a figure's limbs, foliage, lettering). Leave those regions out of the segments and try again")
    if f_spread is not None and f_spread > 0.15:
        cautions.append(f"the pairs of vanishing points disagree about the focal length by {100 * f_spread:.0f} %")

    record = {"id": "recovered", "pose": {"eye": eye, "matrix": Rworld.tolist()}, "lens": "gnomonic",
              "f": float(f), "image": {"w": w, "h": h}}
    return {"camera": record, "f": float(f), "fov": float(fov), "pitch_deg": pitch, "roll_deg": roll,
            "heading_deg": heading, "kind": kind, "axes": axes_map, "vanishing": vanish,
            "residual_deg": residual, "supporting": int(inl_fin.sum()), "f_pairs": f_pairs,
            "f_spread": f_spread, "f_measured": bool(measured), "reliable": not cautions, "cautions": cautions,
            "assumed": assumed, "points": pts}


# ---------- test input from a scene ----------

def _clip(a, b, w, h):
    """Liang-Barsky: the part of segment a-b inside [0, w] x [0, h], or None."""
    t0, t1 = 0.0, 1.0
    d = b - a
    for p, q in ((-d[0], a[0]), (d[0], w - a[0]), (-d[1], a[1]), (d[1], h - a[1])):
        if p == 0:
            if q < 0:
                return None
            continue
        r = q / p
        if p < 0:
            t0 = max(t0, r)
        else:
            t1 = min(t1, r)
        if t0 > t1:
            return None
    return a + t0 * d, a + t1 * d


def segments_of(scene, view, min_px=8.0):
    """The straight strokes of a scene's picture as [[x0, y0, x1, y1], ...]. See the module docstring."""
    from . import scene_project as sp
    items, sz, _ = sp.draw(scene, view)
    if sz is None:
        raise ValueError(f"view {view!r} has no picture size: give its camera an image {{'w', 'h'}}")
    w, h = float(sz[0]), float(sz[1])
    out = []
    for it in items:
        for poly in list(it["strokes"]) + list(it["outline"]):
            P = np.asarray(poly, dtype=float)
            for k in range(len(P) - 1):
                a, b = P[k], P[k + 1]
                if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
                    continue
                c = _clip(a, b, w, h)
                if c is None:
                    continue
                a2, b2 = c
                if float(np.hypot(*(b2 - a2))) >= min_px:
                    out.append([float(a2[0]), float(a2[1]), float(b2[0]), float(b2[1])])
    return out
