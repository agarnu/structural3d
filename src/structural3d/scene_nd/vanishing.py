"""scene_nd.vanishing: the artist's construction run backwards. Vanishing points on the page -> a pinhole.

An artist setting up one-, two- or three-point perspective first decides WHERE the vanishing points
go. This module turns that decision into the 3D gnomonic (pinhole) Camera that produces it, and reads
the same facts back off any camera.

Conventions (those of camera.py and transform.py):
  * A camera is Y = R (X - c), p = lens(Y), q = f * p + center. R's ROWS are the camera axes
    (right, down, forward) in world coordinates, so R's COLUMN i is world axis i seen in camera
    axes: R @ a_i. Picture y grows DOWN.
  * The default world: axis 0 = x (right), axis 1 = y (UP), axis 2 = z (toward the viewer of a
    front view), right-handed.
  * A vanishing point is keyed by a SIGNED axis: "+x" (or bare "x"), "-x", "+y", ... "+x": v means
    "lines running toward the +x end of the x axis converge at v". For a pinhole only the end in
    front of the camera (positive forward component) is ever shown, so the sign says which end that
    is. None means that axis's lines stay parallel on the page (vanishing point at infinity): the
    axis is parallel to the picture plane.

The mathematics (Caprile & Torre 1990, "Using vanishing points for camera calibration", IJCV 4;
Hartley & Zisserman, "Multiple View Geometry", 2nd ed., ch. 8, the image of the absolute conic;
both cited from memory, not re-opened for this module):
  A world direction a seen by a pinhole with square pixels, focal length f and principal point p
  vanishes at v = p + f * (d[0], d[1]) / d[2], d = R a. Conversely the direction is
        d = unit((v - p) / f, 1).
  Two perpendicular directions therefore satisfy
        (v_i - p) . (v_j - p) + f**2 == 0.
  * Three finite points (three-point perspective): applying that to all three pairs says p is the
    ORTHOCENTRE of the triangle v1 v2 v3, and f**2 = -(v1 - p) . (v2 - p). That needs p strictly
    inside the triangle, i.e. an ACUTE triangle; a right or obtuse one is no pinhole's picture.
  * Two finite points (two-point perspective): the third axis has d[2] == 0, so p, v1 and v2 are
    collinear and the pair condition puts p strictly BETWEEN v1 and v2 with f**2 = t (L - t), t the
    distance from v1 and L = |v2 - v1|. One more fact (p, or f) fixes the camera. The third axis
    is parallel to the picture, perpendicular to the line v1 v2 (the horizon when it is vertical).
  * One finite point (one-point perspective): both other axes are parallel to the picture, so the
    depth axis IS the optical axis and p == v exactly. f is free and must be given; so is the roll
    (the turn of the other two axes about the optical axis), which this module fixes by putting
    them along the page's axes.
  * No finite point: a parallel projection, not a pinhole.

  A shifted lens (the view camera's rise and shift) moves the PICTURE FRAME, not the principal
  point: in this package it is a `size` whose middle is not `center`. So a one-point perspective
  "off centre" is given as the vanishing point plus a `size` whose middle lies elsewhere; an
  explicit `center` that differs from the single vanishing point is refused, because with the two
  other axes parallel to the picture it cannot be the principal point (a camera whose optical axis
  is NOT the depth axis shows the other axes converging too: that is two- or three-point).

The vanishing points fix the orientation, f and p, never where the eye is: that is `eye`, or a
`target` and `distance`, or the origin by default.
"""

import numpy as np

from . import transform as tf
from .camera import Camera

__all__ = ["camera_from_vanishing_points", "camera_fitted_to_vanishing_points", "vanishing_points", "horizon",
           "perspective_kind"]

_AXIS_NAMES = ("x", "y", "z")
#: a given center / f must agree with the computed one to this, relative (to f)
_AGREE = 1e-6
#: largest |M^T M - I| accepted for the columns built from the points before they are polished to
#: an exact rotation; above it the input is numerically degenerate
_ORTHO_TOL = 1e-8


# ---------- reading the dict ----------

def _parse_key(key):
    if not isinstance(key, str):
        raise ValueError(f"vanishing point keys are signed axis names like '+x' or '-z', got {key!r}")
    k = key.strip().lower()
    if len(k) == 1:
        k = "+" + k
    if len(k) != 2 or k[0] not in "+-" or k[1] not in _AXIS_NAMES:
        raise ValueError(f"unknown vanishing point key {key!r}: use '+x', '-x', '+y', '-y', '+z' or '-z' "
                         f"(a bare 'x' means '+x')")
    return _AXIS_NAMES.index(k[1]), (1.0 if k[0] == "+" else -1.0), k


def _parse(vps):
    """{axis index: (sign, point or None, normalised key)} for all three axes."""
    if not isinstance(vps, dict):
        raise ValueError("vps must be a dict mapping '+x' / '-x' / '+y' / ... to a picture point or None")
    out = {}
    for key, val in vps.items():
        i, s, k = _parse_key(key)
        if i in out:
            raise ValueError(f"axis {_AXIS_NAMES[i]!r} is given twice ({out[i][2]!r} and {k!r}): give each axis once, "
                             f"with the sign of the end whose lines converge")
        if val is None:
            pt = None
        else:
            pt = np.asarray(val, dtype=float)
            if pt.shape != (2,):
                raise ValueError(f"the vanishing point for {k!r} must be 2 picture coordinates, got shape {pt.shape}")
            if not np.all(np.isfinite(pt)):
                raise ValueError(f"the vanishing point for {k!r} is not finite ({pt.tolist()}); give None for an "
                                 f"axis whose lines stay parallel on the page")
        out[i] = (s, pt, k)
    for i, name in enumerate(_AXIS_NAMES):
        if i not in out:
            raise ValueError(f"missing axis {name!r}: give '+{name}' or '-{name}' with its vanishing point, or None "
                             f"if its lines stay parallel on the page (all three axes are needed)")
    return out


def _flip(k):
    return ("-" if k[0] == "+" else "+") + k[1]


def _dir(v, p, f):
    """The unit camera direction whose image is v: unit((v - p) / f, 1); its forward part is > 0."""
    d = np.append((v - p) / f, 1.0)
    return d / np.linalg.norm(d)


def _orthocentre(a, b, c):
    # (p - a) . (b - c) = 0 and (p - b) . (a - c) = 0
    M = np.array([b - c, a - c])
    rhs = np.array([a @ (b - c), b @ (a - c)])
    return np.linalg.solve(M, rhs)


def _angle_deg(at, u, w):
    e1, e2 = u - at, w - at
    cosv = (e1 @ e2) / (np.linalg.norm(e1) * np.linalg.norm(e2))
    return float(np.degrees(np.arccos(np.clip(cosv, -1.0, 1.0))))


# ---------- the construction ----------

def camera_from_vanishing_points(vps, size=None, center=None, f=None, eye=None, distance=None, target=None,
                                 id=None):
    """The 3D pinhole Camera whose world axes vanish where `vps` says. See the module docstring.

    vps       {"+x" | "-x" | "x": point or None, ... for y and z}: all three axes, each once.
    size      the picture's (w, h); its middle is the default principal point for two-point perspective.
    center    the principal point, when known (it must agree with what the points imply).
    f         the focal length in picture units (needed for one-point; one of center / size / f for two).
    eye       where the eye is; or `target` and `distance`, placing the eye `distance` in front of
              `target` so that `target` lands on the principal point; default the origin.
    """
    ax = _parse(vps)
    finite = [i for i in range(3) if ax[i][1] is not None]
    size_t = None if size is None else tuple(float(v) for v in size)
    if size_t is not None and len(size_t) != 2:
        raise ValueError(f"size must be (w, h), got {size!r}")
    c_given = None if center is None else np.asarray(center, dtype=float)
    if c_given is not None and c_given.shape != (2,):
        raise ValueError(f"center must be 2 picture coordinates, got {center!r}")
    f_given = None if f is None else float(f)
    if f_given is not None and not (f_given > 0 and np.isfinite(f_given)):
        raise ValueError(f"f must be a positive focal length in picture units, got {f!r}")
    for a in range(len(finite)):
        for b in range(a + 1, len(finite)):
            if np.linalg.norm(ax[finite[a]][1] - ax[finite[b]][1]) == 0:
                raise ValueError(f"{ax[finite[a]][2]!r} and {ax[finite[b]][2]!r} have the same vanishing point; "
                                 f"perpendicular directions never vanish at one point")

    cols = [None, None, None]
    if len(finite) == 0:
        raise ValueError("no finite vanishing point: every axis stays parallel on the page, which is a parallel "
                         "(orthographic / oblique) projection, not a pinhole; use Camera(lens='orthographic') "
                         "or give at least one vanishing point")

    elif len(finite) == 3:
        v = [ax[i][1] for i in range(3)]
        for i in range(3):
            ang = _angle_deg(v[i], v[(i + 1) % 3], v[(i + 2) % 3])
            if ang >= 90.0 - 1e-9:
                raise ValueError(
                    f"the three vanishing points of mutually perpendicular directions always form an ACUTE "
                    f"triangle (the principal point is its orthocentre, inside it), but the angle at "
                    f"{ax[i][2]!r} {v[i].tolist()} is {ang:.6g} degrees; move that point (or one of the "
                    f"others) so every angle is under 90 degrees")
        p = _orthocentre(*v)
        f2 = [-(v[i] - p) @ (v[j] - p) for i, j in ((0, 1), (1, 2), (0, 2))]
        if min(f2) <= 0:
            raise ValueError("the vanishing points give no real focal length (degenerate triangle?)")
        fc = float(np.sqrt(np.mean(f2)))
        if c_given is not None and np.linalg.norm(c_given - p) > _AGREE * fc:
            raise ValueError(f"center {c_given.tolist()} disagrees with the principal point the three vanishing "
                             f"points fix (their orthocentre, {p.tolist()}); drop center or move the points")
        if f_given is not None and abs(f_given - fc) > _AGREE * fc:
            raise ValueError(f"f = {f_given!r} disagrees with the focal length the three vanishing points fix "
                             f"({fc!r}); drop f or move the points")
        for i in range(3):
            cols[i] = ax[i][0] * _dir(v[i], p, fc)
        M = np.column_stack(cols)
        if np.linalg.det(M) < 0:
            keys = [ax[i][2] for i in range(3)]
            raise ValueError(f"the signs {keys} describe a LEFT-handed set of axes, which no rotation of the "
                             f"right-handed world gives: flip exactly one key, e.g. {keys[2]!r} -> "
                             f"{_flip(keys[2])!r} (or {keys[0]!r} -> {_flip(keys[0])!r}, or {keys[1]!r} -> "
                             f"{_flip(keys[1])!r}); a flipped key means the OTHER end of that axis converges there")

    elif len(finite) == 2:
        i, j = finite
        k = 3 - i - j
        v1, v2 = ax[i][1], ax[j][1]
        L = float(np.linalg.norm(v2 - v1))
        u = (v2 - v1) / L
        def _on_line(c0):
            return float((c0 - v1) @ u)
        if c_given is not None:
            t = _on_line(c_given)
            off = float(np.linalg.norm(c_given - (v1 + t * u)))
            scale = max(L, 1.0)
            if off > _AGREE * scale:
                raise ValueError(f"center {c_given.tolist()} lies {off:.6g} picture units off the line through "
                                 f"{ax[i][2]!r} and {ax[j][2]!r}; in two-point perspective the principal point is ON "
                                 f"that line. For a shifted lens (rise / fall) give `size` with its middle "
                                 f"where you want it and leave center out")
            source = f"center {c_given.tolist()}"
        elif f_given is not None:
            disc = L * L / 4.0 - f_given * f_given
            if disc < 0:
                raise ValueError(f"f = {f_given!r} is too long for vanishing points {L:.6g} apart: two-point "
                                 f"perspective needs f <= half their distance ({L / 2.0:.6g}); move them apart "
                                 f"or shorten f")
            r = float(np.sqrt(disc))
            roots = (L / 2.0 - r, L / 2.0 + r)
            if r == 0:
                t = roots[0]
            elif size_t is not None:
                mid = _on_line(np.asarray(size_t) / 2.0)
                t = min(roots, key=lambda x: abs(x - mid))
            else:
                raise ValueError(f"f = {f_given!r} puts the principal point at either of two places between the "
                                 f"vanishing points ({(v1 + roots[0] * u).tolist()} or {(v1 + roots[1] * u).tolist()}); "
                                 f"give `center` (one of them) or `size` (the nearer one to its middle is taken)")
            source = f"f = {f_given!r}"
        elif size_t is not None:
            t = _on_line(np.asarray(size_t) / 2.0)
            source = f"the middle of size {list(size_t)}"
        else:
            raise ValueError("two-point perspective needs one more fact to fix the principal point on the line "
                             "between the vanishing points: give center, size (its middle is projected onto the "
                             "line) or f")
        if not (0.0 < t < L):
            raise ValueError(f"the centre does not fall between the two vanishing points: {source} lands at "
                             f"{(v1 + t * u).tolist()} on the line through {ax[i][2]!r} {v1.tolist()} and "
                             f"{ax[j][2]!r} {v2.tolist()}, but the principal point of a two-point perspective lies "
                             f"strictly between them; move the centre or the points")
        p = v1 + t * u
        fc = float(np.sqrt(t * (L - t)))
        if f_given is not None and abs(f_given - fc) > _AGREE * fc:
            raise ValueError(f"f = {f_given!r} disagrees with the focal length that {source} and the two vanishing "
                             f"points fix ({fc!r}); give one of them")
        cols[i] = ax[i][0] * _dir(v1, p, fc)
        cols[j] = ax[j][0] * _dir(v2, p, fc)
        cols[k] = np.cross(cols[(k + 1) % 3], cols[(k + 2) % 3])     # det +1: c_k = c_k+1 x c_k+2

    else:                                                            # one finite point
        k = finite[0]
        v = ax[k][1]
        if f_given is None:
            raise ValueError("one-point perspective does not fix the focal length: give f (picture units per "
                             "focal length), or fov via camera.focal_for_fov('gnomonic', fov, width)")
        if c_given is not None and np.linalg.norm(c_given - v) > _AGREE * f_given:
            raise ValueError(f"center {c_given.tolist()} is not the vanishing point {v.tolist()} of {ax[k][2]!r}: in "
                             f"one-point perspective the other two axes are parallel to the picture, so the depth "
                             f"axis IS the optical axis and the principal point is the vanishing point. For a "
                             f"shifted lens give `size` with its middle where you want the frame and leave center "
                             f"out; if the depth axis is not square to the picture, the other axes converge too: "
                             f"give their vanishing points (two- or three-point)")
        p = v.copy()
        fc = f_given
        rest = [a for a in range(3) if a != k]
        if 1 in rest:
            vert = 1
            horiz = rest[0] if rest[0] != 1 else rest[1]
        else:
            horiz, vert = 0, 2
        cols[k] = ax[k][0] * np.array([0.0, 0.0, 1.0])
        cols[horiz] = ax[horiz][0] * np.array([1.0, 0.0, 0.0])      # its signed end to the right of the page
        cols[vert] = ax[vert][0] * np.array([0.0, -1.0, 0.0])       # its signed end up the page (y grows down)
        if np.linalg.det(np.column_stack(cols)) < 0:
            kk, kh, kv = ax[k][2], ax[horiz][2], ax[vert][2]
            raise ValueError(f"the signs give a LEFT-handed set of axes: {kh!r} to the right of the page, {kv!r} up "
                             f"it and {kk!r} going away cannot all hold in a right-handed world. Flip one key: "
                             f"{kk!r} -> {_flip(kk)!r} (look the other way), or {kh!r} -> {_flip(kh)!r} "
                             f"(that end to the right), or {kv!r} -> {_flip(kv)!r} (that end up)")

    M = np.column_stack(cols)                       # M @ a_i == column i == R @ a_i
    err = float(np.abs(M.T @ M - np.eye(3)).max())
    if err > _ORTHO_TOL:
        raise ValueError(f"the vanishing points give axes that are not perpendicular to {err:.3g} (numerically "
                         f"degenerate: a point very far away or nearly on a line through the others); move them")
    R = tf.orthonormalize(M)
    assert tf.is_rotation(R, tol=1e-12), "internal: the polished rotation is not orthonormal"
    assert np.abs(R - M).max() <= 10 * _ORTHO_TOL, "internal: polishing moved the rotation"

    if eye is not None:
        if target is not None or distance is not None:
            raise ValueError("give eye, or target and distance, not both")
        c = np.asarray(eye, dtype=float)
    elif target is not None or distance is not None:
        if target is None or distance is None:
            raise ValueError("placing the eye from a target needs both target and distance")
        dist = float(distance)
        if not (dist > 0 and np.isfinite(dist)):
            raise ValueError(f"distance must be positive, got {distance!r}")
        c = np.asarray(target, dtype=float) - dist * R[2]          # target straight ahead: lands on p
    else:
        c = np.zeros(3)
    if c.shape != (3,):
        raise ValueError("eye / target must have 3 coordinates")
    return Camera(R=R, c=c, lens="gnomonic", f=fc, size=size_t, center=p, id=id)


# ---------- the same, for points that were measured ----------

def camera_fitted_to_vanishing_points(vps, size=None, center=None, f=None, eye=None, distance=None, target=None,
                                      id=None):
    """The pinhole NEAREST to vanishing points that were measured or sketched, and how far it is from them.

    camera_from_vanishing_points() is a construction: its facts must agree exactly (to 1e-6 of f), and
    it refuses a principal point that is not the one the points imply. Points read off a picture never
    agree like that. Here the principal point is taken as KNOWN (`center`, else the middle of `size`),
    the points are evidence, and the answer is the camera whose axes are closest to the directions the
    points give, with what that cost:

        {"camera": Camera, "f", "center", "kind": "three-point" | "two-point" | "one-point",
         "center_source": "center" | "size" | "the points",
         "fitted": {key: point or None}   where this camera puts each given axis end,
         "moved": {key: picture distance from the given point to the fitted one},
         "residual_deg": {key: angle between the direction a point gives and the fitted axis},
         "max_residual_deg", "f_pairs": [{"axes": [key, key], "f": float or None}], "f_spread",
         "center_moved": how far a given centre was moved to honour an axis said to be parallel,
         "exact": True when the points already agreed (the construction's own answer),
         "assumed": [...], "cautions": [...]}

    Three finite points and a known principal point p: each pair of perpendicular directions gives
    f**2 = -(v_i - p) . (v_j - p); f is the root of the mean of the three (or `f`, when given). The
    three directions unit((v_i - p) / f, 1) are then nearly perpendicular, and the rotation nearest to
    them in the least-squares sense is the orthogonal factor of their matrix (the SVD's U V^T).
    Two finite points: the third axis was SAID to be parallel to the picture, which puts the principal
    point on the line through the two points; a centre off that line is moved onto it (center_moved)
    and the construction is used. One finite point, or three with no principal point given: nothing
    is over-determined, and the construction's answer is returned with "exact": True.
    With neither `center` nor `size`, three points fix their own principal point (the orthocentre):
    that is the construction, and it is sensitive to error in the points; give `size` when you have it.
    """
    ax = _parse(vps)
    finite = [i for i in range(3) if ax[i][1] is not None]
    keys = [ax[i][2] for i in range(3)]
    size_t = None if size is None else tuple(float(v) for v in size)
    if size_t is not None and len(size_t) != 2:
        raise ValueError(f"size must be (w, h), got {size!r}")
    c_given = None if center is None else np.asarray(center, dtype=float)
    if c_given is not None and c_given.shape != (2,):
        raise ValueError(f"center must be 2 picture coordinates, got {center!r}")
    f_given = None if f is None else float(f)
    if f_given is not None and not (f_given > 0 and np.isfinite(f_given)):
        raise ValueError(f"f must be a positive focal length in picture units, got {f!r}")
    place = {"eye": eye, "distance": distance, "target": target, "id": id}
    assumed, cautions = [], []
    if c_given is not None:
        p0, source = c_given, "center"
    elif size_t is not None:
        p0, source = np.asarray(size_t) / 2.0, "size"
        assumed.append("the principal point is the middle of the picture (give center when it is known to be elsewhere)")
    else:
        p0, source = None, "the points"

    def report(cam, kind, exact, f_pairs=(), center_moved=0.0, directions=None):
        fitted, moved, resid = {}, {}, {}
        for i in range(3):
            col = ax[i][0] * cam.R[:, i]                         # the signed end the key names, in camera axes
            fitted[keys[i]] = (cam.center + cam.f * col[:2] / col[2]) if col[2] > 1e-12 else None
            given = ax[i][1]
            if given is None:
                moved[keys[i]] = 0.0 if fitted[keys[i]] is None else float("inf")
            elif fitted[keys[i]] is None:
                moved[keys[i]] = float("inf")
            else:
                moved[keys[i]] = float(np.linalg.norm(fitted[keys[i]] - given))
            if directions is not None and directions[i] is not None:       # both are world axis i in camera axes
                resid[keys[i]] = float(np.degrees(np.arccos(np.clip(directions[i] @ cam.R[:, i], -1.0, 1.0))))
            else:
                resid[keys[i]] = 0.0
        fs = [q["f"] for q in f_pairs if q["f"] is not None]
        spread = float((max(fs) - min(fs)) / cam.f) if len(fs) > 1 else 0.0
        worst = max(resid.values())
        if worst > 5.0:
            cautions.append(f"the points are {worst:.1f} degrees from any set of perpendicular axes with this principal "
                            f"point: one of them, or the principal point, is probably wrong")
        return {"camera": cam, "f": float(cam.f), "center": np.asarray(cam.center, dtype=float).copy(), "kind": kind,
                "center_source": source, "fitted": fitted, "moved": moved, "residual_deg": resid,
                "max_residual_deg": worst, "f_pairs": list(f_pairs), "f_spread": spread,
                "center_moved": float(center_moved), "exact": bool(exact), "assumed": assumed, "cautions": cautions}

    if len(finite) <= 1 or (len(finite) == 3 and p0 is None):
        try:
            cam = camera_from_vanishing_points(vps, size=size, center=center, f=f, **place)
        except ValueError as e:
            if len(finite) == 3:
                raise ValueError(f"{e}. With no principal point given the three points must fix one themselves; give "
                                 f"`size` (or `center`) and the nearest camera with that principal point is fitted") from None
            raise
        return report(cam, "three-point" if len(finite) == 3 else "one-point" if finite else "parallel", True)

    if len(finite) == 2:
        i, j = finite
        v1, v2 = ax[i][1], ax[j][1]
        L = float(np.linalg.norm(v2 - v1))
        if L == 0:
            raise ValueError(f"{keys[i]!r} and {keys[j]!r} have the same vanishing point; perpendicular directions "
                             f"never vanish at one point")
        if p0 is None:
            return report(camera_from_vanishing_points(vps, f=f, **place), "two-point", True)
        u = (v2 - v1) / L
        t = float((p0 - v1) @ u)
        on_line = v1 + t * u
        moved_c = float(np.linalg.norm(p0 - on_line))
        if moved_c > 1e-9 * max(L, 1.0):
            (assumed if source == "size" else cautions).append(
                f"the principal point was moved {moved_c:.4g} picture units onto the line through the two vanishing "
                f"points: an axis parallel to the picture puts it there")
        cam = camera_from_vanishing_points(vps, size=size, center=on_line, **place)
        if f_given is not None and abs(f_given - cam.f) > 0.01 * cam.f:
            cautions.append(f"f = {f_given:.6g} was given; the two points and the principal point give {cam.f:.6g}, which was kept")
        return report(cam, "two-point", moved_c <= _AGREE * max(L, 1.0),
                      [{"axes": [keys[i], keys[j]], "f": float(cam.f)}], center_moved=moved_c)

    # three finite points and a known principal point: over-determined, so fitted
    v = [ax[i][1] for i in range(3)]
    f_pairs, f2 = [], []
    for a, b in ((0, 1), (1, 2), (0, 2)):
        val = float(-(v[a] - p0) @ (v[b] - p0))
        f2.append(val)
        f_pairs.append({"axes": [keys[a], keys[b]], "f": float(np.sqrt(val)) if val > 0 else None})
    if f_given is not None:
        fc = f_given
    else:
        mean = float(np.mean(f2))
        if mean <= 0:
            raise ValueError(f"with the principal point at {p0.tolist()} these vanishing points give no real focal "
                             f"length (perpendicular directions vanish on OPPOSITE sides of the principal point, pair "
                             f"by pair); the principal point or a point is wrong")
        fc = float(np.sqrt(mean))
    if any(q["f"] is None for q in f_pairs):
        bad = [q["axes"] for q in f_pairs if q["f"] is None]
        cautions.append(f"the pair(s) {bad} lie on the same side of the principal point and give no focal length by themselves")
    cols = [ax[i][0] * _dir(v[i], p0, fc) for i in range(3)]
    M = np.column_stack(cols)
    if np.linalg.det(M) < 0:
        raise ValueError(f"the signs {keys} describe a LEFT-handed set of axes, which no rotation of the right-handed "
                         f"world gives: flip exactly one key, e.g. {keys[2]!r} -> {_flip(keys[2])!r}")
    U, _s, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    R = tf.orthonormalize(R)
    if eye is not None:
        if target is not None or distance is not None:
            raise ValueError("give eye, or target and distance, not both")
        c = np.asarray(eye, dtype=float)
    elif target is not None or distance is not None:
        if target is None or distance is None:
            raise ValueError("placing the eye from a target needs both target and distance")
        dist = float(distance)
        if not (dist > 0 and np.isfinite(dist)):
            raise ValueError(f"distance must be positive, got {distance!r}")
        c = np.asarray(target, dtype=float) - dist * R[2]
    else:
        c = np.zeros(3)
    if c.shape != (3,):
        raise ValueError("eye / target must have 3 coordinates")
    cam = Camera(R=R, c=c, lens="gnomonic", f=fc, size=size_t, center=p0, id=id)
    worst_dev = float(np.abs(M.T @ M - np.eye(3)).max())
    return report(cam, "three-point", worst_dev <= _ORTHO_TOL, f_pairs, directions=cols)


# ---------- reading them back ----------

def vanishing_points(cam, axes=None):
    """{key: picture point or None}: where each direction's lines converge, keyed by the END the camera
    shows. axes=None: the three world axes, keys "+x"/"-x", "+y"/"-y", "+z"/"-z" ("+a" with value None
    when neither end is finite). An (m, 3) array of directions: keys "d0", "d1", ..., the value the
    point of whichever end is shown (+d if it is, else -d).

    A lens that shows BOTH ends (a fisheye) is keyed by the end in front of the camera (positive
    forward component; '+' when exactly sideways). Any central camera works; it calls cam.vanishing."""
    if axes is None:
        D = np.eye(3)
        names = list(_AXIS_NAMES)
    else:
        D = np.atleast_2d(np.asarray(axes, dtype=float))
        if D.ndim != 2 or D.shape[1] != cam.dim:
            raise ValueError(f"axes must be an (m, {cam.dim}) array of directions")
        names = None
    if axes is None and cam.dim != 3:
        raise ValueError(f"the default axes are the 3 world axes; this camera sees {cam.dim}-space: give axes")
    out = {}
    for n_, d in enumerate(D):
        vp, vm = cam.vanishing(d), cam.vanishing(-d)
        okp, okm = bool(np.all(np.isfinite(vp))), bool(np.all(np.isfinite(vm)))
        if okp and okm:
            R = getattr(cam, "R", None)
            if R is None:
                raise ValueError("this camera shows both ends of a direction and has no single forward axis to "
                                 "choose between them; use cam.vanishing_pair(d)")
            use_plus = float((R @ d)[-1]) >= 0
        else:
            use_plus = okp or not okm
        pt = vp if use_plus else vm
        val = np.asarray(pt, dtype=float).copy() if (okp or okm) else None
        if names is None:
            out[f"d{n_}"] = val
        else:
            out[("+" if use_plus else "-") + names[n_]] = val
    return out


def _check_gnomonic(cam, what):
    if getattr(cam, "dim", None) != 3 or not hasattr(cam, "lens"):
        raise ValueError(f"{what} needs a single 3D Camera")
    if cam.lens.name != "gnomonic":
        raise ValueError(f"{what} needs a gnomonic (pinhole) camera; the {cam.lens.name} lens bends straight lines, "
                         f"so its vanishing lines are curves")


def horizon(cam, up=(0, 1, 0)):
    """The horizon of the planes perpendicular to `up` (the vanishing line of the ground), for a 3D
    gnomonic camera: (point, unit direction) in the picture, the point the one nearest the principal
    point and the direction pointing right (or down, if the line is vertical on the page). None when
    the camera looks straight along `up`, which puts the horizon at infinity."""
    _check_gnomonic(cam, "horizon()")
    up = tf.unit(np.asarray(up, dtype=float), "up")
    if up.shape != (3,):
        raise ValueError("up must have 3 coordinates")
    n = cam.R @ up                                  # camera coords; the horizon: n . Y == 0
    n2 = n[:2]
    if np.linalg.norm(n2) <= 1e-12:
        return None
    p0 = -n[2] * n2 / (n2 @ n2)                     # in the lens plane (focal units)
    t = np.array([-n2[1], n2[0]])
    q0 = cam.A @ p0 + cam.center
    dq = cam.A @ t
    dq = dq / np.linalg.norm(dq)
    if dq[0] < 0 or (dq[0] == 0 and dq[1] < 0):
        dq = -dq
    q0 = q0 + ((cam.center - q0) @ dq) * dq        # the point nearest the principal point
    return q0, dq


def perspective_kind(cam, tol_deg=0.5):
    """"one-point" | "two-point" | "three-point" | "parallel": how many of the three world axes have a
    finite vanishing point. A world axis within tol_deg of parallel to the picture plane counts as
    parallel. Defined for a 3D gnomonic or parallel camera only."""
    if getattr(cam, "dim", None) != 3 or not hasattr(cam, "lens"):
        raise ValueError("perspective_kind() needs a single 3D Camera")
    if not cam.central:
        return "parallel"
    _check_gnomonic(cam, "perspective_kind()")
    s = np.sin(np.deg2rad(float(tol_deg)))
    n = int(np.sum(np.abs(cam.R[2]) > s))           # |forward . a_i| = sin(angle of a_i to the picture)
    return {1: "one-point", 2: "two-point", 3: "three-point"}[n]
