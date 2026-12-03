"""scene_camera: the camera of a picture, and the ground it stands over, from a point map.

A monocular geometry model (MoGe-2, or anything like it) gives one 3D point per pixel in the CAMERA's
own frame (x right, y down, z forward: OpenCV's convention and scene_nd's). From that map this module
reads (1) the focal length the model unprojected its depth with, (2) the ground plane, the large flat
surface with nothing beneath it, and (3) the camera standing over it: pitch, roll, eye height. It is
scene_lines's sibling: the SAME camera, with the same sign conventions and the same record, read off a
different kind of evidence. scene_lines cannot tell height or scale; a point map can, in its own units.

    from structural3d import scene_camera as scam
    # points: (H, W, 3) camera-frame points, nan/inf where invalid; size = (w, h) of the FULL picture
    foc = scam.focal_from_points(points, (832, 1216))     # foc["f"], foc["fov"]
    g = scam.ground_from_points(points, size=(832, 1216), exclude=[[300, 200, 560, 1100]])
    cam = scam.camera_from_points(points, (832, 1216), exclude=[[300, 200, 560, 1100]])
    cam["pitch_deg"], cam["roll_deg"], cam["height"], cam["fov"], cam["reliable"], cam["cautions"]
    cam["camera"]                         # a crane-scene/1 record camera (scene_project draws with it)
    X = scam.to_world(points, cam)        # the map in the world the camera stands in: ground is y = 0
    scam.compare(cam, scene_lines.camera_from_segments(segs, (832, 1216)))   # cross-check two cameras

Everything comes back as plain dicts, lists, floats, ints, bools and None (JSON-ready), except
to_world / to_camera, which return numpy arrays. Every assumption is a plain sentence in "assumed";
everything that weakens an answer is a plain sentence in "cautions". Malformed input raises ValueError
saying what is valid. A picture with no ground in it is NOT malformed: it gives found = False.

THE POINT MAP (the input of every function)
    points  (H, W, 3) floats, camera frame, x right / y down / z forward. One point per map pixel;
            nan or inf (in any coordinate) marks an invalid pixel, and so does z <= 0 (behind the
            camera). The map may be a reduced resolution of the picture (H / h = W / w): map pixel
            (column i, row j) is the picture point ((i + 0.5) * w / W, (j + 0.5) * h / H).
    mask    optional (H, W) bool: True = valid (MoGe's own mask). Pixels where it is False are ignored.
    exclude optional pixels to leave out (the figure, a reflection): an (H, W) bool ARRAY (True = leave
            out; it must have numpy dtype bool), or a list of boxes [[x0, y0, x1, y1], ...] in FULL
            picture pixels (x0 <= x1, y0 <= y1; a map pixel is left out when its centre is inside a
            box, edges included). One box [x0, y0, x1, y1] on its own is accepted too.

focal_from_points(points, size, mask=None)
    size   (w, h) of the full picture, pixels.
    Returns {"f": float | None       focal length in FULL-picture pixels (None: no usable point)
             "fov": float | None     degrees across the picture's width
             "center": [cx, cy]      the principal point used, (w / 2, h / 2): assumed, not estimated
             "residual_px": float | None  rms picture distance between each point's pixel and where
                                     f puts it (over the points kept by the robust weighting)
             "n": int                points used (valid, z > 0)
             "cautions": [str]}      no usable point; fewer than MIN_FOCAL_POINTS points; a residual
                                     over max(FOCAL_RESIDUAL_PX, 0.002 w): the map was not made by a
                                     centred pinhole (an off-centre principal point, lens distortion,
                                     a crop) and f is a compromise
    Method: u - cx = f x / z and v - cy = f y / z for every valid point: least squares for the one
    unknown f, then FOCAL_ROUNDS rounds of Huber re-weighting (scale = 1.4826 x the median residual,
    threshold 1.345 scale), which ignores a minority of points that do not fit. Never raises for an
    empty map (f is None, with a caution); raises for malformed input.

ground_from_points(points, mask=None, exclude=None, up_hint=(0, -1, 0), tol=None, seed=0,
                   max_tilt_deg=75.0, size=None)
    up_hint      camera-frame direction the ground's normal should be near: "up the page" is -y.
    tol          inlier distance from the plane, in the map's units. Default DEFAULT_TOL_REL (1.5 %) of
                 the median depth z of the considered points: a depth error of 1-3 % displaces a ground
                 point off its plane by only that share of the camera's HEIGHT (the error runs along the
                 ray), so 1.5 % of the median depth is a wide band on the ground and a tight one on a
                 wall facing the camera.
    seed         the random sampling is deterministic for a given seed (numpy default_rng).
    max_tilt_deg a candidate's normal (pointing toward the camera) must be within this of up_hint.
                 0 < max_tilt_deg <= 180.
    size         (w, h) of the full picture: needed only to read `exclude` boxes in picture pixels on
                 a reduced-resolution map. None: boxes are read in MAP pixels (picture = map).
    Considered points: valid (finite, z > 0), in mask, not excluded.
    Returns {"found": bool,
             "normal": [3] | None   unit, camera frame, pointing UP (toward the camera's side)
             "height": float | None the camera's distance above the plane (> 0), map units
             "point": [3] | None    the foot of the perpendicular from the camera: -height * normal
             "inliers": int         considered points within tol of the plane
             "share": float         inliers / considered points
             "below_share": float   share of considered points more than 3 tol BELOW the plane
             "rms": float | None    rms distance of the inliers from the plane
             "tol": float | None    the tolerance used (None only when nothing was considered)
             "extent": {"near": z, "far": z} | None  depth range of the inliers
             "grazing_deg": float | None  the angle at which the BEST-SEEN part of the plane is seen (the
                                    95th percentile of the sight lines' angles to it): small = even
                                    its nearest part is seen nearly edge-on
             "considered": int      how many points were considered
             "alternative": dict | None  the runner-up plane when it is ambiguous (see below), with
                                    keys normal, height, point, inliers, share, below_share, rms,
                                    score, angle_deg (between its normal and the ground's)
             "score": float | None  (inliers - BELOW_WEIGHT * below) / considered
             "cautions": [str], "reliable": bool}   reliable = found and no cautions
    Method: RANSAC over triples of points (half drawn within a small window of the map, which finds a
    plane covering 3 % of the picture far more often than three draws from the whole map; half drawn
    from anywhere), each triple's plane oriented toward the camera and kept only if its normal is within
    max_tilt_deg of up_hint. Candidates are scored on a subsample of SUBSAMPLE points by
    inliers - BELOW_WEIGHT * (points more than 3 tol below the plane): a table top or a step has the
    floor visible beneath it, the ground has nothing beneath it. The best TOP_CANDIDATES distinct ones
    are refitted on ALL considered points (least squares by SVD on the inliers, twice; then, until the
    plane stops moving (at most TIGHT_REFITS times), on the inliers within TIGHT_SIGMAS robust sigmas
    of their median distance, so that the foot of a wall or of a figure, within tol of the floor, does
    not tilt it: without this step a clean floor came out up to 1e-4 degrees and 4e-5 in height off)
    and rescored; the best one with enough support (MIN_INLIERS points and MIN_SHARE of the considered ones) is the
    ground. Then RANSAC runs again on the points that are not the ground's inliers: the best plane
    there, if it scores at least AMBIGUOUS_RATIO of the ground's score and differs from it (normal more
    than ALT_MIN_ANGLE_DEG apart, or more than 3 tol higher or lower) is the "alternative".
    found = False (never an exception) when no candidate has that support, with a caution saying why.
    Cautions: few inliers (under LOW_SHARE of the considered points or under LOW_INLIERS points); the
    plane seen nearly edge-on (grazing_deg under EDGE_ON_DEG: the camera is nearly in the plane and
    the height is unstable); more than BELOW_CAUTION_SHARE of the points beneath it (it may be a table
    or a step, not the ground); an ambiguous alternative (floor vs. a large table, ramp or wall).
    Walls are kept out by max_tilt_deg, not by the "beneath" rule: the far side of a wall is hidden, so
    nothing is ever seen beneath a wall. A camera pitched or rolled more than about 90 - max_tilt_deg
    degrees can let a wall's normal in; narrow max_tilt_deg or give up_hint if you know better. The
    other way round: a camera looking down more than max_tilt_deg (75) has its ground's normal outside
    the default cone around -y, so no ground is found; give up_hint (e.g. (0, 0, -1) looking straight
    down) and pass the result to camera_from_points as `ground`.

camera_from_points(points, size, mask=None, exclude=None, f=None, fov=None, ground=None, seed=0,
                   id="recovered")
    f / fov  the focal length in full-picture pixels, or degrees across the width: given -> used (not
             both). Neither -> focal_from_points; when the map has no usable point, DEFAULT_FOV (50,
             scene_lines's default) is used, with a caution.
    ground   a ground_from_points result to use; None -> ground_from_points(points, mask, exclude,
             seed=seed, size=size) with the other defaults (so up_hint -y and max_tilt_deg 75: pass
             your own ground for a camera looking down steeper than 75 degrees, or to change tol).
    THE WORLD it sets up: y up, the ground is the plane y = 0, the eye is at [0, height, 0], and the
    camera's forward axis projected onto the ground points along -z, so heading_deg (scene_lines's: the
    forward axis's compass angle from -z toward +x) is 0 by construction: a point map holds no compass.
    Looking straight up or down (forward within STRAIGHT_DEG of the normal) the forward axis has no
    ground direction: the camera's page-up direction (-y) projected onto the ground is used as -z
    instead, and a caution says roll and heading are not meaningful.
    No ground found: the camera is LEVEL by assumption (pitch 0, roll 0, its own -y is up) at eye height
    DEFAULT_EYE_HEIGHT (1.6), reliable False, with the caution.
    Returns
        {"camera": {"id": id, "pose": {"eye": [0, height, 0], "matrix": [[3] x 3]}, "lens": "gnomonic",
                    "f": float, "image": {"w": w, "h": h}}
                   a crane-scene/1 record camera, exactly scene_lines's shape: matrix rows = the
                   camera's right, down, forward axes in world coordinates (scene_nd's R). The principal
                   point is the picture's middle, so no "center" member is written.
         "f": float, "fov": float          pixels; degrees across the width
         "f_measured": bool                True when f came from the points
         "f_source": "points" | "given" | "default" ("default": the map had
                                           no usable point and f could not be measured)
         "focal": dict | None              the focal_from_points result (also run when f was given, to
                                           check it; None when f was given and the map is empty)
         "pitch_deg": float  positive = looking down (the angle of the forward axis below horizontal)
         "roll_deg": float   positive = the world's up leans to the RIGHT on the page
         "heading_deg": float  0 by construction (see THE WORLD); in [0, 360)
         "height": float     the eye's height above the ground, map units (1.6 when assumed)
         "ground": dict      the ground_from_points result used
         "world_from_camera": {"R": [[3] x 3], "eye": [3]}   R = the record's matrix; a camera-frame
                             point x goes to the world as X = eye + R.T @ x (what to_world does)
         "reliable": bool, "cautions": [str], "assumed": [str]}
    pitch_deg and roll_deg are computed from the matrix with scene_lines's own formulas
    (pitch = asin(-forward . up), roll = atan2(right . up, -down . up)), so the two modules agree.

to_world(points_cam, cam) / to_camera(points_world, cam)
    (..., 3) -> (..., 3): X = eye + R.T @ x and back, x = R @ (X - eye). nan stays nan. `cam` is a
    camera_from_points result, or a record camera {"pose": {"eye", "matrix"}}.

compare(cam_a, cam_b)
    Two cameras (camera_from_points or scene_lines.camera_from_segments results, or any dict with
    pitch_deg, roll_deg and fov) -> {"pitch_deg": a - b, "roll_deg": a - b, "fov_ratio": a / b,
    "agree": bool, "notes": [str]}. agree = |pitch| <= AGREE_PITCH_DEG (3) and |roll| <= AGREE_ROLL_DEG
    (3) and the fov ratio within AGREE_FOV_RATIO (15 %). Heading is not compared (each module fixes its
    own world's compass). notes say which bar failed and which camera is marked unreliable.

Known limits (say them when they matter): the principal point is assumed to be the picture's middle
(a cropped picture biases f, and then pitch); the map's scale is the model's (MoGe-2: roughly metric,
easily +-20 %), so height is in the map's units and off by the same factor; a smooth error in the
model's depth tilts the ground it gives (measured below: a few tenths of a degree typically, up to 2-3
degrees when the ground is seen over a short stretch or nearly edge-on); "ground" means the
lowest large flat surface within max_tilt_deg of up_hint that is in view, so a camera looking only at a
table top gets the table (with nothing beneath it, nothing can tell); a camera looking down steeper
than max_tilt_deg finds no ground unless given up_hint; the heading is a convention, not a measurement;
lens distortion is not modelled.

Measured (scene_camera_test.py, 30 random cameras, pitch -5..60 down, roll
+-10, height 0.5..3, fov 30..80, 160 x 120 maps of 640 x 480 pictures, a floor plus a box standing on
it): clean maps give pitch, roll, height and f to 1e-13 (worst 6e-14 degrees, 2e-14 relative).
With 1.5 % white depth noise, a 2 % smooth depth warp and a x0.8..1.2 scale error: |pitch error|
median 0.09, p90 0.63, worst 2.3 degrees; |roll error| median 0.33, p90 2.1, worst 3.3 degrees;
height / (true height x scale error) within 0.6 % median, 4.3 % worst.
"""

import math

import numpy as np

from . import scene_nd as nd

__all__ = ["focal_from_points", "ground_from_points", "camera_from_points", "to_world", "to_camera",
           "compare"]

# ---------- named constants ----------

#: focal: Huber re-weighting rounds after the first least-squares f
FOCAL_ROUNDS = 6
#: focal: fewer usable points than this gives a caution
MIN_FOCAL_POINTS = 100
#: focal: an rms residual over max(this, 0.002 x width) pixels gives a caution
FOCAL_RESIDUAL_PX = 1.0
#: default ground tolerance, as a share of the median depth z of the considered points
DEFAULT_TOL_REL = 0.015
#: a point more than this many tol below a plane counts against it
BELOW_TOLS = 3.0
#: weight of each point beneath a candidate plane, against each inlier
BELOW_WEIGHT = 2.0
#: a ground needs at least this many inliers ...
MIN_INLIERS = 200
#: ... and at least this share of the considered points
MIN_SHARE = 0.03
#: under this share of inliers, or ...
LOW_SHARE = 0.08
#: ... this many inliers, the ground gets a caution
LOW_INLIERS = 500
#: grazing angle (degrees) under which the plane is "seen nearly edge-on"
EDGE_ON_DEG = 8.0
#: more than this share of points beneath the ground gives a caution
BELOW_CAUTION_SHARE = 0.02
#: a runner-up scoring at least this share of the ground's score is ambiguous ...
AMBIGUOUS_RATIO = 0.5
#: ... when its normal is at least this far from the ground's (degrees), or it is 3 tol higher / lower
ALT_MIN_ANGLE_DEG = 10.0
#: RANSAC candidate triples drawn per search
RANSAC_TRIPLES = 800
#: candidates scored on at most this many points
SUBSAMPLE = 20000
#: the best this many distinct candidates are refitted on all points
TOP_CANDIDATES = 6
#: least-squares refits of a candidate on its inliers
REFITS = 2
#: then up to this many least-squares refits (until the plane stops moving) on the inliers within
#: TIGHT_SIGMAS robust sigmas of it (and within tol)
TIGHT_REFITS = 12
TIGHT_SIGMAS = 3.0
#: half-width of the local sampling window, as a share of the map's larger side
LOCAL_WINDOW = 0.08
#: forward within this many degrees of the ground normal: heading from page-up instead
STRAIGHT_DEG = 2.0
#: the field of view (degrees across the width) used when f can be neither given nor measured
DEFAULT_FOV = 50.0
#: the eye height assumed when no ground is found (scene_lines's)
DEFAULT_EYE_HEIGHT = 1.6
#: a given f further than this (relative) from the map's own gives a caution
F_DISAGREE = 0.05
#: compare(): the bars for "agree"
AGREE_PITCH_DEG = 3.0
AGREE_ROLL_DEG = 3.0
AGREE_FOV_RATIO = 0.15


# ---------- input ----------

def _size(size):
    try:
        w, h = (float(v) for v in size)
    except (TypeError, ValueError):
        raise ValueError(f"size must be the picture's (w, h) in pixels, got {size!r}") from None
    if not (w > 0 and h > 0 and math.isfinite(w) and math.isfinite(h)):
        raise ValueError(f"size must be two positive numbers (w, h), got {size!r}")
    return w, h


def _points(points):
    try:
        P = np.asarray(points, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("points must be an (H, W, 3) array of numbers: one camera-frame point per map "
                         "pixel (nan where invalid)") from None
    if P.ndim != 3 or P.shape[2] != 3 or P.shape[0] < 1 or P.shape[1] < 1:
        raise ValueError(f"points must be an (H, W, 3) array (one camera-frame x, y, z per map pixel); got an "
                         f"array of shape {P.shape}")
    return P


def _valid(P, mask):
    with np.errstate(invalid="ignore"):
        ok = np.all(np.isfinite(P), axis=2) & (P[..., 2] > 0)
    if mask is not None:
        M = np.asarray(mask)
        if M.shape != P.shape[:2]:
            raise ValueError(f"mask must be an (H, W) array matching the points' map {P.shape[:2]}; got shape {M.shape}")
        try:
            M = M.astype(bool)
        except (TypeError, ValueError):
            raise ValueError("mask must be an (H, W) array of booleans (True = valid)") from None
        ok &= M
    return ok


def _exclusion(exclude, shape, size):
    """(H, W) bool, True = leave out."""
    H, W = shape
    if exclude is None:
        return np.zeros(shape, dtype=bool)
    E = np.asarray(exclude) if not isinstance(exclude, np.ndarray) else exclude
    if E.dtype == bool and E.ndim == 2:
        if E.shape != shape:
            raise ValueError(f"exclude as a mask must be (H, W) = {shape} like the points' map; got shape {E.shape}")
        return E.copy()
    try:
        B = np.asarray(exclude, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("exclude must be an (H, W) bool array or a list of boxes [x0, y0, x1, y1] "
                         "(picture pixels)") from None
    if B.size == 0:
        return np.zeros(shape, dtype=bool)
    if B.ndim == 1 and B.shape[0] == 4:
        B = B[None, :]
    if B.ndim != 2 or B.shape[1] != 4:
        raise ValueError(f"exclude must be an (H, W) bool array (numpy dtype bool) or a list of boxes "
                         f"[x0, y0, x1, y1] (picture pixels); got an array of shape {B.shape}")
    if not np.all(np.isfinite(B)):
        raise ValueError("an exclude box has a non-finite coordinate: give finite picture pixels")
    bad = np.where((B[:, 2] < B[:, 0]) | (B[:, 3] < B[:, 1]))[0]
    if len(bad):
        raise ValueError(f"exclude box {int(bad[0])} {B[bad[0]].tolist()} is not [x0, y0, x1, y1] with x0 <= x1 "
                         f"and y0 <= y1")
    w, h = (float(W), float(H)) if size is None else size
    u = (np.arange(W) + 0.5) * w / W
    v = (np.arange(H) + 0.5) * h / H
    out = np.zeros(shape, dtype=bool)
    for x0, y0, x1, y1 in B:
        cols = (u >= x0) & (u <= x1)
        rows = (v >= y0) & (v <= y1)
        out |= rows[:, None] & cols[None, :]
    return out


def _unit(v, name):
    try:
        a = np.asarray(v, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a 3-vector of numbers, got {v!r}") from None
    if a.shape != (3,) or not np.all(np.isfinite(a)) or np.linalg.norm(a) == 0:
        raise ValueError(f"{name} must be a non-zero finite 3-vector, got {v!r}")
    return a / np.linalg.norm(a)


# ---------- the focal length ----------

def _pixel_grid(shape, size):
    H, W = shape
    w, h = size
    u = (np.arange(W) + 0.5) * w / W
    v = (np.arange(H) + 0.5) * h / H
    return np.broadcast_to(u[None, :], shape), np.broadcast_to(v[:, None], shape)


def _focal(P, ok, size):
    w, h = size
    cx, cy = w / 2.0, h / 2.0
    out = {"f": None, "fov": None, "center": [cx, cy], "residual_px": None, "n": int(ok.sum()), "cautions": []}
    if not ok.any():
        out["cautions"].append("no valid point in the map (all non-finite, behind the camera or masked): the focal "
                               "length cannot be measured")
        return out
    U, V = _pixel_grid(P.shape[:2], size)
    X = P[ok]
    a = np.stack([X[:, 0] / X[:, 2], X[:, 1] / X[:, 2]], axis=1)
    b = np.stack([U[ok] - cx, V[ok] - cy], axis=1)
    wts = np.ones(len(X))
    aa = np.einsum("ij,ij->i", a, a)
    ab = np.einsum("ij,ij->i", a, b)
    if aa.sum() == 0:
        out["cautions"].append("every valid point lies on the optical axis: the focal length cannot be measured")
        return out
    f = float(ab.sum() / aa.sum())
    if f <= 0:
        raise ValueError(f"the point map is not in the camera frame this library reads: x must grow to the RIGHT of the "
                         f"picture, y DOWN, z forward (away from the camera). This map fits a focal length of {f:.4g} px, "
                         f"which means an axis is flipped (a y-up map, as glTF and OpenGL have it, is the usual cause: "
                         f"negate y, and z if it points toward the camera)")
    keep = np.ones(len(X), dtype=bool)
    for _ in range(FOCAL_ROUNDS):
        r = np.linalg.norm(b - f * a, axis=1)
        s = 1.4826 * float(np.median(r))
        if s <= 1e-12 * max(w, h):
            keep = r <= 1e-9 * max(w, h) + 1e-12
            break
        k = 1.345 * s
        wts = np.where(r <= k, 1.0, k / np.maximum(r, 1e-300))
        keep = r <= k
        den = float((wts * aa).sum())
        if den <= 0:
            break
        fn = float((wts * ab).sum() / den)
        if abs(fn - f) <= 1e-12 * abs(f):
            f = fn
            break
        f = fn
    r = np.linalg.norm(b - f * a, axis=1)
    if not keep.any():
        keep = np.ones(len(X), dtype=bool)
    resid = float(np.sqrt(np.mean(r[keep] ** 2)))
    out["n"] = int(len(X))
    if not (f > 0 and math.isfinite(f)):
        out["cautions"].append(f"the points give a focal length of {f:.6g} px, which is not a camera (x / z and y / z "
                               f"do not grow with the pixel's distance from the centre): f is not measured")
        out["residual_px"] = resid
        return out
    out["f"] = f
    out["fov"] = float(math.degrees(2 * math.atan((w / 2.0) / f)))
    out["residual_px"] = resid
    if len(X) < MIN_FOCAL_POINTS:
        out["cautions"].append(f"only {len(X)} valid point(s) in the map: the focal length rests on very little")
    lim = max(FOCAL_RESIDUAL_PX, 0.002 * w)
    if resid > lim:
        out["cautions"].append(f"the points sit {resid:.3g} px (rms) from where a centred pinhole with f = {f:.6g} px "
                               f"puts them: the map was not made by a centred pinhole (an off-centre principal "
                               f"point, a crop, lens distortion), so f is a compromise")
    return out


def focal_from_points(points, size, mask=None):
    """The focal length a point map was unprojected with. See the module docstring."""
    size = _size(size)
    P = _points(points)
    ok = _valid(P, mask)
    return _focal(P, ok, size)


# ---------- the ground plane ----------

def _triples(rng, rows, cols, grid_index, n):
    """Index triples into the considered list: half local (within a window), half global."""
    H, W = grid_index.shape
    m = len(rows)
    r = max(2, int(round(LOCAL_WINDOW * max(H, W))))
    n_loc = n // 2
    base = rng.integers(0, m, size=n_loc)
    out = []
    for _ in range(2):
        dr = rng.integers(-r, r + 1, size=n_loc)
        dc = rng.integers(-r, r + 1, size=n_loc)
        rr, cc = rows[base] + dr, cols[base] + dc
        inside = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
        idx = np.full(n_loc, -1)
        idx[inside] = grid_index[rr[inside], cc[inside]]
        out.append(idx)
    loc = np.stack([base, out[0], out[1]], axis=1)
    loc = loc[np.all(loc >= 0, axis=1)]
    glob = rng.integers(0, m, size=(n - n_loc, 3))
    return np.vstack([loc, glob])


def _candidates(X, T, hint, cos_tilt):
    """Planes (normal (k, 3), height (k,)) through the triples T, oriented toward the camera, tilt-checked."""
    p0, p1, p2 = X[T[:, 0]], X[T[:, 1]], X[T[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    N = np.cross(e1, e2)
    nn = np.linalg.norm(N, axis=1)
    den = np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1)
    good = (den > 0) & (nn > 0.05 * np.where(den > 0, den, 1.0))      # not (nearly) collinear
    N, p0 = N[good], p0[good]
    N = N / np.linalg.norm(N, axis=1, keepdims=True)
    hgt = -np.einsum("ij,ij->i", N, p0)
    flip = hgt < 0
    N[flip] *= -1
    hgt[flip] *= -1
    keep = (hgt > 0) & (N @ hint >= cos_tilt)
    return N[keep], hgt[keep]


def _score(X, n, h, tol):
    d = X @ n + h
    inl = int(np.count_nonzero(np.abs(d) <= tol))
    below = int(np.count_nonzero(d < -BELOW_TOLS * tol))
    return inl, below, inl - BELOW_WEIGHT * below


def _refit(X, n, h, tol):
    """Least squares (SVD) on the inliers within tol, REFITS times; then TIGHT_REFITS more on those
    within min(tol, TIGHT_SIGMAS robust sigmas) of the plane, until it stops moving, so that the edge of
    what stands on it (a wall's foot, a figure's sides within tol of the floor) does not tilt it."""
    for k in range(REFITS + TIGHT_REFITS):
        d = X @ n + h
        inl = np.abs(d) <= tol
        if k >= REFITS and np.count_nonzero(inl) >= 3:
            di = d[inl]
            med = float(np.median(di))
            sigma = 1.4826 * float(np.median(np.abs(di - med)))
            inl &= np.abs(d - med) <= max(TIGHT_SIGMAS * sigma, 1e-6 * tol)
        if np.count_nonzero(inl) < 3:
            break
        Y = X[inl]
        c = Y.mean(axis=0)
        _, _, Vt = np.linalg.svd(Y - c, full_matrices=False)
        m = Vt[2]
        hm = -float(m @ c)
        if hm < 0:
            m, hm = -m, -hm
        if hm <= 0:
            break
        moved = float(np.linalg.norm(m - n)) + abs(hm - h) / max(h, 1e-300)
        n, h = m, hm
        if k >= REFITS and moved < 1e-13:
            break
    return n, h


def _search(X, Xs, rows, cols, grid_index, rng, hint, cos_tilt, tol, need):
    """Best eligible plane (refitted, scored on all of X) as (n, h, inl, below, score), or None; and the
    best support any candidate reached (for the caution)."""
    m = len(rows)
    if m < 3:
        return None, 0
    T = _triples(rng, rows, cols, grid_index, RANSAC_TRIPLES)
    N, Hh = _candidates(X, T, hint, cos_tilt)
    if len(N) == 0:
        return None, 0
    scores = np.empty(len(N))
    for k0 in range(0, len(N), 100):
        D = Xs @ N[k0:k0 + 100].T + Hh[k0:k0 + 100]
        inl = np.count_nonzero(np.abs(D) <= tol, axis=0)
        below = np.count_nonzero(D < -BELOW_TOLS * tol, axis=0)
        scores[k0:k0 + 100] = inl - BELOW_WEIGHT * below
    order = np.argsort(-scores, kind="stable")
    chosen = []
    for k in order:
        if len(chosen) >= TOP_CANDIDATES:
            break
        if any(N[k] @ N[j] > math.cos(math.radians(5.0)) and abs(Hh[k] - Hh[j]) < tol for j in chosen):
            continue
        chosen.append(k)
    best, best_support = None, 0
    for k in chosen:
        n, h = _refit(X, N[k], Hh[k], tol)
        if n @ hint < cos_tilt - 1e-12:
            n, h = N[k], Hh[k]
        d = X @ n + h
        inl = int(np.count_nonzero(np.abs(d) <= tol))
        below = int(np.count_nonzero(d < -BELOW_TOLS * tol))
        sc = inl - BELOW_WEIGHT * below
        best_support = max(best_support, inl)
        if inl < need:
            continue
        if best is None or sc > best[4]:
            best = (n, h, inl, below, sc)
    return best, best_support


def _describe_plane(X, n, h, tol, inl_mask=None):
    d = X @ n + h
    inl = np.abs(d) <= tol if inl_mask is None else inl_mask
    m = len(X)
    k = int(np.count_nonzero(inl))
    below = int(np.count_nonzero(d < -BELOW_TOLS * tol))
    Y = X[inl]
    rms = float(np.sqrt(np.mean(d[inl] ** 2))) if k else None
    graze = None
    if k:
        # how steeply the BEST-SEEN part of the ground is seen: the 95th percentile of the angles at which
        # the sight lines meet it. (The first version took the ray to the mean of all the points; on a
        # floor seen to the horizon that mean is a handful of pixels a kilometre away, and a perfectly
        # good floor read as "edge-on". A floor is only badly
        # seen when even its nearest part is seen at a shallow angle.)
        g_all = np.degrees(np.arcsin(np.clip(np.abs(Y @ n) / np.maximum(np.linalg.norm(Y, axis=1), 1e-300), 0, 1)))
        graze = float(np.percentile(g_all, 95))
    return {"normal": [float(v) for v in n], "height": float(h), "point": [float(v) for v in (-h * n)],
            "inliers": k, "share": k / m if m else 0.0, "below_share": below / m if m else 0.0, "rms": rms,
            "score": (k - BELOW_WEIGHT * below) / m if m else 0.0,
            "extent": {"near": float(Y[:, 2].min()), "far": float(Y[:, 2].max())} if k else None,
            "grazing_deg": graze}


def _ground(P, ok, up_hint, tol, seed, max_tilt_deg):
    hint = _unit(up_hint, "up_hint")
    try:
        mt = float(max_tilt_deg)
    except (TypeError, ValueError):
        raise ValueError(f"max_tilt_deg must be an angle in degrees, 0 < max_tilt_deg <= 180; got {max_tilt_deg!r}") from None
    if not (0 < mt <= 180):
        raise ValueError(f"max_tilt_deg must be an angle in degrees, 0 < max_tilt_deg <= 180; got {max_tilt_deg!r}")
    if tol is not None:
        try:
            tol = float(tol)
        except (TypeError, ValueError):
            raise ValueError(f"tol must be a positive distance in the map's units, got {tol!r}") from None
        if not (tol > 0 and math.isfinite(tol)):
            raise ValueError(f"tol must be a positive distance in the map's units, got {tol!r}")
    cos_tilt = math.cos(math.radians(mt))
    rows, cols = np.nonzero(ok)
    m = len(rows)
    out = {"found": False, "normal": None, "height": None, "point": None, "inliers": 0, "share": 0.0,
           "below_share": 0.0, "rms": None, "tol": tol, "extent": None, "grazing_deg": None, "considered": m,
           "alternative": None, "score": None, "cautions": [], "reliable": False}
    if m == 0:
        out["cautions"].append("no ground: the map has no valid point to look at (all non-finite, behind the camera, "
                               "masked or excluded)")
        return out
    X = P[rows, cols]
    if tol is None:
        tol = DEFAULT_TOL_REL * float(np.median(X[:, 2]))
        out["tol"] = tol
    grid_index = np.full(ok.shape, -1)
    grid_index[rows, cols] = np.arange(m)
    rng = np.random.default_rng(seed)
    sub = rng.choice(m, size=SUBSAMPLE, replace=False) if m > SUBSAMPLE else np.arange(m)
    need = max(MIN_INLIERS, int(math.ceil(MIN_SHARE * m)))
    best, support = _search(X, X[sub], rows, cols, grid_index, rng, hint, cos_tilt, tol, need)
    if best is None:
        if support == 0:
            why = (f"no flat surface in view has a normal within {mt:g} degrees of up_hint {np.round(hint, 3).tolist()} "
                   f"with the camera above it (a wall facing the camera, sky, or clutter only)")
        else:
            why = (f"the best flat surface within {mt:g} degrees of up_hint has {support} points within tol = {tol:.3g}, "
                   f"under the {need} needed ({MIN_INLIERS} points and {100 * MIN_SHARE:g} % of the {m} considered)")
        out["cautions"].append(f"no ground found: {why}. The camera cannot be stood on a ground")
        return out
    n, h, _, _, sc = best
    desc = _describe_plane(X, n, h, tol)
    out.update(desc)
    out["found"] = True
    cautions = out["cautions"]
    if desc["share"] < LOW_SHARE or desc["inliers"] < LOW_INLIERS:
        cautions.append(f"the ground rests on few points: {desc['inliers']} ({100 * desc['share']:.1f} % of those "
                        f"considered); its tilt, and the camera's pitch and roll, are only as good as that patch")
    if desc["grazing_deg"] is not None and desc["grazing_deg"] < EDGE_ON_DEG:
        cautions.append(f"the ground is seen nearly edge-on (even its best-seen part at {desc['grazing_deg']:.1f} degrees): "
                        f"the camera is nearly in its plane, so the height ({h:.3g}) and the tilt are unstable")
    if desc["below_share"] > BELOW_CAUTION_SHARE:
        cautions.append(f"{100 * desc['below_share']:.1f} % of the points lie more than {BELOW_TOLS:g} tol beneath this "
                        f"plane: it may be a table top, a step or a platform rather than the ground")
    # the runner-up among the points that are not the ground's
    rest = np.abs(X @ n + h) > tol
    if np.count_nonzero(rest) >= 3:
        r_rows, r_cols = rows[rest], cols[rest]
        # search the rest only; the runner-up is then described against all considered points
        r_list = np.nonzero(rest)[0]
        r_grid = np.full(ok.shape, -1)
        r_grid[r_rows, r_cols] = np.arange(len(r_list))
        Xr = X[r_list]
        r_sub = rng.choice(len(r_list), size=SUBSAMPLE, replace=False) if len(r_list) > SUBSAMPLE else np.arange(len(r_list))
        alt, _ = _search(Xr, Xr[r_sub], r_rows, r_cols, r_grid, rng, hint, cos_tilt, tol, need)
        if alt is not None:
            an, ah = alt[0], alt[1]
            a_desc = _describe_plane(X, an, ah, tol, inl_mask=(np.abs(X @ an + ah) <= tol) & rest)
            ang = float(np.degrees(np.arccos(np.clip(an @ n, -1, 1))))
            differs = ang >= ALT_MIN_ANGLE_DEG or abs(ah - h) > BELOW_TOLS * tol
            if differs and desc["score"] > 0 and a_desc["score"] >= AMBIGUOUS_RATIO * desc["score"]:
                a_desc["angle_deg"] = ang
                a_desc.pop("extent", None)
                a_desc.pop("grazing_deg", None)
                out["alternative"] = a_desc
                cautions.append(f"ambiguous: a second plane scores {a_desc['score'] / desc['score']:.2f} of the ground's "
                                f"({a_desc['inliers']} points, normal {ang:.0f} degrees apart, camera {ah:.3g} above it "
                                f"against {h:.3g}): floor against a large table, ramp or wall. See 'alternative'; "
                                f"exclude the wrong one, or pass the ground you mean")
    out["reliable"] = not cautions
    return out


def ground_from_points(points, mask=None, exclude=None, up_hint=(0.0, -1.0, 0.0), tol=None, seed=0,
                       max_tilt_deg=75.0, size=None):
    """The ground plane under the camera, in the camera's frame. See the module docstring."""
    P = _points(points)
    sz = None if size is None else _size(size)
    ok = _valid(P, mask) & ~_exclusion(exclude, P.shape[:2], sz)
    return _ground(P, ok, up_hint, tol, seed, max_tilt_deg)


# ---------- the camera ----------

def _world_R(n, straight):
    """scene_nd's R (world -> camera; columns = world axes in camera coordinates) for ground normal n
    (camera frame, up). World y = n; world -z = forward (or page-up when straight) along the ground."""
    n = np.asarray(n, dtype=float)
    n = n / np.linalg.norm(n)
    fwd = np.array([0.0, 0.0, 1.0])
    if straight:
        fwd = np.array([0.0, -1.0, 0.0])
    g = fwd - (fwd @ n) * n
    g = g / np.linalg.norm(g)
    zw = -g
    xw = np.cross(n, zw)
    xw = xw / np.linalg.norm(xw)
    zw = np.cross(xw, n)
    return np.column_stack([xw, n, zw])


def _angles(R):
    """scene_lines's pitch, roll, heading (y up) from scene_nd's R."""
    upv = np.array([0.0, 1.0, 0.0])
    fwd, rgt, dwn = R[2], R[0], R[1]
    pitch = math.degrees(math.asin(float(np.clip(-fwd @ upv, -1, 1))))
    roll = math.degrees(math.atan2(float(rgt @ upv), float(-dwn @ upv)))
    heading = math.degrees(math.atan2(float(fwd[0]), float(-fwd[2]))) % 360.0
    if heading > 360.0 - 1e-9:
        heading = 0.0
    return pitch, roll, heading


def camera_from_points(points, size, mask=None, exclude=None, f=None, fov=None, ground=None, seed=0,
                       id="recovered"):
    """The camera of a picture, stood on the ground seen in its point map. See the module docstring."""
    size = _size(size)
    w, h = size
    P = _points(points)
    if f is not None and fov is not None:
        raise ValueError("give the focal length once: f (pixels) or fov (degrees across the width), not both")
    if f is not None:
        try:
            f = float(f)
        except (TypeError, ValueError):
            raise ValueError(f"f must be a positive focal length in full-picture pixels, got {f!r}") from None
        if not (f > 0 and math.isfinite(f)):
            raise ValueError(f"f must be a positive focal length in full-picture pixels, got {f!r}")
    if fov is not None:
        try:
            fv = float(fov)
        except (TypeError, ValueError):
            raise ValueError(f"fov is the field of view across the width in degrees, 0 < fov < 180; got {fov!r}") from None
        if not (0 < fv < 180):
            raise ValueError(f"fov is the field of view across the width in degrees, 0 < fov < 180; got {fov!r}")
        f = (w / 2.0) / math.tan(math.radians(fv) / 2.0)
    if ground is not None and not (isinstance(ground, dict) and "found" in ground):
        raise ValueError("ground must be a ground_from_points() result (a dict with 'found', 'normal', 'height'), "
                         f"got {type(ground).__name__}")
    if ground is not None and ground["found"]:
        try:
            gn = _unit(ground["normal"], "ground['normal']")
            gh = float(ground["height"])
        except (KeyError, TypeError):
            raise ValueError("ground must be a ground_from_points() result with 'normal' and 'height'") from None
        if not (gh > 0 and math.isfinite(gh)):
            raise ValueError(f"ground['height'] must be a positive distance, got {ground['height']!r}")
    if not isinstance(id, str):
        raise ValueError(f"id must be a string, got {id!r}")
    ok_all = _valid(P, mask)
    excl = _exclusion(exclude, P.shape[:2], size)

    cautions, assumed = [], []
    focal = None
    if f is None:
        focal = _focal(P, ok_all, size)
        cautions.extend(focal["cautions"])
        if focal["f"] is not None:
            f, f_source = focal["f"], "points"
        else:
            f, f_source = (w / 2.0) / math.tan(math.radians(DEFAULT_FOV) / 2.0), "default"
            cautions.append(f"the focal length is assumed (the default of {DEFAULT_FOV:g} degrees across the width), "
                            f"not measured")
            assumed.append(f"the focal length could not be measured from the points: f = {f:.6g} px from the default "
                           f"of {DEFAULT_FOV:g} degrees across the width")
    else:
        f_source = "given"
        if ok_all.any():
            focal = _focal(P, ok_all, size)
            if focal["f"] is not None and abs(focal["f"] - f) > F_DISAGREE * f:
                cautions.append(f"the given f = {f:.6g} px differs from the map's own ({focal['f']:.6g} px, the one its "
                                f"depth was unprojected with) by {100 * abs(focal['f'] - f) / f:.0f} %: the record camera "
                                f"will not put the points back on their own pixels")
        assumed.append(f"the focal length was given: f = {f:.6g} px")

    if ground is None:
        ground = _ground(P, ok_all & ~excl, (0.0, -1.0, 0.0), None, seed, 75.0)
    for c in ground.get("cautions", []):
        if c not in cautions:
            cautions.append(c)

    straight = False
    if ground["found"]:
        n = _unit(ground["normal"], "ground['normal']")
        height = float(ground["height"])
        straight = abs(n[2]) > math.cos(math.radians(STRAIGHT_DEG))
        R = _world_R(n, straight)
        if straight:
            cautions.append(f"the camera looks straight {'down' if n[2] < 0 else 'up'} (within {STRAIGHT_DEG:g} degrees "
                            f"of the ground's normal): its forward axis has no direction along the ground, so the "
                            f"world's -z is the camera's page-up direction instead, and roll and heading are not "
                            f"meaningful")
            assumed.append("the world's -z is the camera's page-up direction projected on the ground (the camera "
                           "looks straight along the ground's normal)")
        assumed.append("the world: y up, the ground is the plane y = 0, the eye is straight above the origin, and the "
                       "forward axis projected on the ground points along -z, so heading 0 is a convention (a point "
                       "map holds no compass)")
        assumed.append(f"the scale is the point map's own: height {height:.4g} is in its units (a monocular model's "
                       f"scale is roughly metric at best)")
    else:
        height = DEFAULT_EYE_HEIGHT
        R = _world_R(np.array([0.0, -1.0, 0.0]), False)
        if not any(c.startswith("no ground") for c in cautions):
            cautions.append("no ground found: the camera is level by assumption")
        assumed.append(f"no ground was found, so the camera is LEVEL by assumption (pitch 0, roll 0: its own -y is "
                       f"up) at eye height {DEFAULT_EYE_HEIGHT:g}")
    assumed.insert(0, f"the principal point is the picture's centre ({w / 2:g}, {h / 2:g}); it is not estimated")
    assumed.insert(1, "square pixels and no lens distortion (a pinhole); the map's points are in the camera frame "
                      "x right, y down, z forward")

    pitch, roll, heading = _angles(R)
    eye = [0.0, float(height), 0.0]
    record = {"id": id, "pose": {"eye": eye, "matrix": R.tolist()}, "lens": "gnomonic", "f": float(f),
              "image": {"w": w, "h": h}}
    fov_out = float(math.degrees(2 * math.atan((w / 2.0) / f)))
    return {"camera": record, "f": float(f), "fov": fov_out, "f_measured": f_source == "points",
            "f_source": f_source, "focal": focal, "pitch_deg": pitch, "roll_deg": roll, "heading_deg": heading,
            "height": float(height), "ground": ground,
            "world_from_camera": {"R": R.tolist(), "eye": list(eye)},
            "reliable": bool(ground["found"]) and not cautions, "cautions": cautions, "assumed": assumed}


# ---------- moving points ----------

def _pose(cam):
    if not isinstance(cam, dict):
        raise ValueError("cam must be a camera_from_points() result or a record camera {'pose': {'eye', 'matrix'}}")
    if "world_from_camera" in cam:
        R, eye = cam["world_from_camera"]["R"], cam["world_from_camera"]["eye"]
    else:
        rec = cam.get("camera", cam)
        pose = rec.get("pose") if isinstance(rec, dict) else None
        if not (isinstance(pose, dict) and "matrix" in pose and "eye" in pose):
            raise ValueError("cam must be a camera_from_points() result or a record camera {'pose': {'eye', "
                             "'matrix'}} (a camera given by a target has no matrix here)")
        R, eye = pose["matrix"], pose["eye"]
    R = np.asarray(R, dtype=float)
    eye = np.asarray(eye, dtype=float)
    if R.shape != (3, 3) or eye.shape != (3,):
        raise ValueError("cam's pose must be a 3 x 3 matrix and a 3-vector eye")
    return R, eye


def _xyz(X, name):
    try:
        A = np.asarray(X, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be an array of 3D points (..., 3)") from None
    if A.ndim < 1 or A.shape[-1] != 3:
        raise ValueError(f"{name} must be an array of 3D points (..., 3); got shape {A.shape}")
    return A


def to_world(points_cam, cam):
    """Camera-frame points (..., 3) -> world (..., 3): X = eye + R.T @ x. nan stays nan."""
    R, eye = _pose(cam)
    return _xyz(points_cam, "points_cam") @ R + eye


def to_camera(points_world, cam):
    """World points (..., 3) -> camera frame (..., 3): x = R @ (X - eye). nan stays nan."""
    R, eye = _pose(cam)
    return (_xyz(points_world, "points_world") - eye) @ R.T


# ---------- cross-checking ----------

def compare(cam_a, cam_b):
    """pitch, roll and fov of two cameras against each other. See the module docstring."""
    vals = []
    for name, c in (("cam_a", cam_a), ("cam_b", cam_b)):
        try:
            p, r, fv = float(c["pitch_deg"]), float(c["roll_deg"]), float(c["fov"])
        except (TypeError, KeyError, ValueError):
            raise ValueError(f"{name} must be a camera result with numbers pitch_deg, roll_deg and fov "
                             f"(camera_from_points or scene_lines.camera_from_segments)") from None
        if not (math.isfinite(p) and math.isfinite(r) and fv > 0 and math.isfinite(fv)):
            raise ValueError(f"{name} has a non-finite pitch_deg / roll_deg or a non-positive fov")
        vals.append((p, r, fv))
    (pa, ra, fa), (pb, rb, fb) = vals
    dp = pa - pb
    dr = (ra - rb + 180.0) % 360.0 - 180.0
    ratio = fa / fb
    notes = []
    if abs(dp) > AGREE_PITCH_DEG:
        notes.append(f"pitch differs by {dp:+.2f} degrees (bar {AGREE_PITCH_DEG:g})")
    if abs(dr) > AGREE_ROLL_DEG:
        notes.append(f"roll differs by {dr:+.2f} degrees (bar {AGREE_ROLL_DEG:g})")
    if abs(ratio - 1.0) > AGREE_FOV_RATIO:
        notes.append(f"fov ratio a / b is {ratio:.3f} (bar {AGREE_FOV_RATIO:.0%} either way)")
    agree = not notes
    for name, c in (("a", cam_a), ("b", cam_b)):
        if c.get("reliable") is False:
            notes.append(f"camera {name} is marked unreliable: read its cautions before trusting this comparison")
    notes.append("heading is not compared: each module fixes its own world's compass")
    return {"pitch_deg": dp, "roll_deg": dr, "fov_ratio": ratio, "agree": agree, "notes": notes}
