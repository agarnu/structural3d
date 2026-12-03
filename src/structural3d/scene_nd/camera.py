"""scene_nd.camera: cameras in any dimension, chains of them, and curves through them.

A camera is a pose and a lens (see lens.py), followed by a plain scale to picture units:

    Y = R (X - c)            the point in the camera's own axes; the LAST axis is forward
    p = lens(Y)              a point of R^(n-1), in focal lengths
    q = A p + centre         picture coordinates (pixels); A = f * I unless given

R's rows are the camera's axes in world coordinates: (right, down, extra ..., forward). So picture x
grows to the right and picture y grows DOWN, the usual image (raster) convention; for n = 3
this is also OpenCV's camera frame.

An n-dimensional camera makes an (n-1)-dimensional picture. A picture of 4-space is a 3D scene, which
a 3D camera then turns into a 2D picture: Chain([cam4, cam3]) is the same machinery applied twice
(Hollasch 1991), and nothing in this file is specific to a dimension.

Every camera-like object (Camera, Chain, and the composite views in composite.py) answers the same
calls: project, view, jacobian, depth, vanishing, and has dim, dim_out, size, id.

A point the lens cannot show (behind a pinhole, outside the field of view) projects to NaN and is
False in view()["valid"]. It is never a plausible-looking wrong number.
"""

import numpy as np

from . import transform as tf
from .lens import Lens, Parallel, make_lens

__all__ = ["Camera", "Chain", "polylines", "polyline", "focal_for_fov", "fov_for_focal"]


def focal_for_fov(lens, fov_deg, extent):
    """The focal length (in picture units) at which `lens` spreads a full field of view of
    `fov_deg` degrees across `extent` picture units (measured through the picture's centre)."""
    lens = make_lens(lens)
    if not lens.central:
        raise ValueError("a parallel projection has no field of view; give its scale f directly")
    half = np.deg2rad(float(fov_deg)) / 2.0
    n = max(lens.min_dim, 3)
    Y = np.zeros(n)
    Y[0], Y[-1] = np.sin(half), np.cos(half)
    r = abs(float(lens.project(Y)[0]))
    if not np.isfinite(r) or r == 0:
        raise ValueError(f"the {lens.name} lens cannot show a field of view of {fov_deg} degrees")
    return (float(extent) / 2.0) / r


def fov_for_focal(lens, f, extent):
    """The full field of view, in degrees, that `extent` picture units span at focal length f."""
    lens = make_lens(lens)
    n = max(lens.min_dim, 3)
    p = np.zeros(n - 1)
    p[0] = (float(extent) / 2.0) / float(f)
    Y = lens.unproject(p)
    return float(np.rad2deg(2.0 * np.arctan2(abs(Y[0]), Y[-1])))


class Camera:
    """A pose (R, c), a lens, and the scale to picture units.

        Camera.look_at(eye, target, up=None, lens="gnomonic", f=800, size=(832, 1216))

    f       picture units per focal length (pixels). For a parallel lens: picture units per world unit.
    fov     instead of f: the full field of view in degrees across the picture's FIRST axis (its
            width); needs `size`.
    size    the picture's extent per axis, e.g. (w, h). Optional; with it the centre defaults to the
            middle and view() also reports which points land inside the picture.
    center  where the optical axis meets the picture (the principal point). Off-centre is a shifted
            lens: the view camera's rise and shift.
    A       instead of f: the full (n-1) x (n-1) matrix from lens plane to picture (unequal scales,
            a skew, a flip).
    """

    def __init__(self, R=None, c=None, lens="gnomonic", f=None, fov=None, size=None, center=None,
                 A=None, id=None, n=None):
        if R is None and c is None and n is None:
            raise ValueError("Camera() needs a pose (R, c), or the dimension n for a camera at the origin")
        if R is not None:
            R = np.asarray(R, dtype=float)
            n = R.shape[0]
        elif c is not None:
            n = len(np.asarray(c))
        self.R = np.eye(n) if R is None else R
        self.c = np.zeros(n) if c is None else np.asarray(c, dtype=float)
        if self.R.shape != (n, n) or self.c.shape != (n,):
            raise ValueError(f"camera pose: R must be {n} x {n} and c must have {n} coordinates")
        if not tf.is_rotation(self.R, tol=1e-8):
            raise ValueError("camera pose: R is not a rotation (orthonormal rows, det +1)")
        self.lens = make_lens(lens)
        if n < self.lens.min_dim:
            raise ValueError(f"the {self.lens.name} lens needs a world of {self.lens.min_dim} or more dimensions")
        k = self.lens.dim_out(n)
        if not (1 <= k <= n - 1):
            raise ValueError(f"a camera in {n}-space cannot make a {k}-dimensional picture")
        self.size = None if size is None else tuple(float(v) for v in size)
        if self.size is not None and len(self.size) != k:
            raise ValueError(f"size must give {k} extents (one per picture axis), got {len(self.size)}")
        if A is not None:
            if f is not None or fov is not None:
                raise ValueError("give the picture scale once: A, or f, or fov")
            self.A = np.asarray(A, dtype=float)
            if self.A.shape != (k, k):
                raise ValueError(f"A must be {k} x {k}")
        else:
            if fov is not None:
                if f is not None:
                    raise ValueError("give f or fov, not both")
                if self.size is None:
                    raise ValueError("fov needs the picture size")
                f = focal_for_fov(self.lens, fov, self.size[0])
            self.A = np.eye(k) * (1.0 if f is None else float(f))
        if abs(np.linalg.det(self.A)) == 0:
            raise ValueError("the picture scale is singular (f = 0?)")
        if center is not None:
            self.center = np.asarray(center, dtype=float)
        elif self.size is not None:
            self.center = np.asarray(self.size) / 2.0
        else:
            self.center = np.zeros(k)
        if self.center.shape != (k,):
            raise ValueError(f"center must have {k} coordinates")
        self.id = id

    # ----- construction -----

    @classmethod
    def look_at(cls, eye, target, up=None, extra=None, **kw):
        """The camera that stands at `eye` and looks at `target`: the usual way to make one.

            cam = Camera.look_at([4, 1.6, 6], [0, 0.8, 0], lens="gnomonic", fov=50, size=(832, 1216))

        up     which way is up in the picture (default: axis 1, the y axis). It must not point along
               the line of sight: to look straight down give another up, e.g. up=[0, 0, -1].
        extra  in 4D and beyond: the directions of the remaining picture axes (transform.look_at).
        Every other keyword is the constructor's: lens (a name or a Lens), f or fov, size, center, id."""
        R, c = tf.look_at(eye, target, up=up, extra=extra)
        return cls(R=R, c=c, **kw)

    def with_(self, **changes):
        """A copy with some constructor arguments replaced (R, c, lens, f, size, center, A, id)."""
        args = {"R": self.R, "c": self.c, "lens": self.lens, "size": self.size, "center": self.center,
                "A": self.A, "id": self.id}
        if "f" in changes or "fov" in changes:
            args.pop("A")
        if "size" in changes and "center" not in changes:
            args.pop("center")
        args.update(changes)
        return Camera(**args)

    # ----- facts -----

    @property
    def dim(self):
        return self.R.shape[0]

    @property
    def dim_out(self):
        return self.lens.dim_out(self.dim)

    @property
    def central(self):
        return self.lens.central

    @property
    def f(self):
        """The focal scale, when the picture scale is a plain multiple of the identity; else None."""
        k = self.A.shape[0]
        return float(self.A[0, 0]) if np.allclose(self.A, self.A[0, 0] * np.eye(k)) else None

    @property
    def forward(self):
        return self.R[-1].copy()

    def describe(self):
        return {"id": self.id, "dim": self.dim, "dim_out": self.dim_out, "lens": self.lens.spec(),
                "eye": self.c.tolist(), "forward": self.forward.tolist(), "f": self.f,
                "size": None if self.size is None else list(self.size), "center": self.center.tolist()}

    def __repr__(self):
        return f"Camera(id={self.id!r}, dim={self.dim}, lens={self.lens!r}, f={self.f}, size={self.size})"

    # ----- the map -----

    def to_camera(self, X):
        X = np.asarray(X, dtype=float)
        if X.shape[-1] != self.dim:
            raise ValueError(f"camera {self.id!r} sees {self.dim}-space; the points have {X.shape[-1]} coordinates")
        return (X - self.c) @ self.R.T

    def project(self, X):
        """Picture coordinates of the world points X: shape (..., dim) -> (..., dim_out). NaN where
        the lens cannot show the point."""
        return self.lens.project(self.to_camera(X)) @ self.A.T + self.center

    def depth(self, X):
        """How far each point is, for deciding what is in front. A central camera: the distance from
        the eye (right for every lens, where a z coordinate is not). A parallel one: the coordinate
        along the first dropped axis."""
        Y = self.to_camera(X)
        if self.central:
            return np.linalg.norm(Y, axis=-1)
        return Y[..., self.lens.depth_axis(self.dim)]

    def view(self, X):
        """{"px", "depth", "valid", "inside"}: project() with what it needs to be read safely.
        valid: the lens can show the point. inside: valid and within the picture (when the camera
        has a size; otherwise the same as valid)."""
        Y = self.to_camera(X)
        valid = self.lens.valid(Y)
        px = self.lens.project(Y) @ self.A.T + self.center
        if self.central:
            depth = np.linalg.norm(Y, axis=-1)
        else:
            depth = Y[..., self.lens.depth_axis(self.dim)]
        inside = valid
        if self.size is not None:
            with np.errstate(invalid="ignore"):
                inside = valid & np.all((px >= 0) & (px <= np.asarray(self.size)), axis=-1)
        return {"px": px, "depth": depth, "valid": valid, "inside": inside}

    def jacobian(self, X):
        """d(picture) / d(world) at each point: shape (..., dim_out, dim). The chain rule through the
        pose, the lens and the picture scale, all analytic."""
        Y = self.to_camera(X)
        return self.A @ self.lens.jacobian(Y) @ self.R

    def vanishing(self, d):
        """Where lines of world direction d converge in the picture: the image of the direction
        itself, lens(R d). NaN when that direction is outside the lens's view (behind a pinhole), and
        for every direction under a parallel camera, where parallel lines stay parallel."""
        d = np.asarray(d, dtype=float)
        if d.shape[-1] != self.dim:
            raise ValueError(f"camera {self.id!r} sees {self.dim}-space; the direction has {d.shape[-1]} coordinates")
        if not self.central:
            return np.full(d.shape[:-1] + (self.dim_out,), np.nan)
        return self.lens.project(d @ self.R.T) @ self.A.T + self.center

    def vanishing_pair(self, d):
        """Both ends of a direction: {"+": vanishing(d), "-": vanishing(-d)}. A pinhole shows at most
        one of the two; a lens that reaches past a hemisphere can show both."""
        d = np.asarray(d, dtype=float)
        return {"+": self.vanishing(d), "-": self.vanishing(-d)}

    def unproject(self, q):
        """(origins, directions): the world line of sight of each picture point q, as a point on it
        and a unit direction. Central: every origin is the eye. Parallel (k = dim - 1): the direction
        is the same for all and the origins lie in the plane through the eye."""
        q = np.asarray(q, dtype=float)
        p = (q - self.center) @ np.linalg.inv(self.A).T
        if self.central:
            Y = self.lens.unproject(p)
            return np.broadcast_to(self.c, Y.shape).copy(), Y @ self.R
        if self.dim_out != self.dim - 1:
            raise ValueError("a view that drops more than one axis has no single line of sight per picture point")
        shear = np.zeros(self.dim_out) if self.lens.shear is None else self.lens.shear
        o = np.zeros(p.shape[:-1] + (self.dim,))
        o[..., :-1] = p
        d = np.append(-shear, 1.0)
        d = d / np.linalg.norm(d)
        return o @ self.R + self.c, np.broadcast_to(d @ self.R, o.shape).copy()

    def polylines(self, A, B, tol=0.25, **kw):
        return polylines(self, A, B, tol=tol, **kw)

    def polyline(self, a, b, tol=0.25, **kw):
        return polyline(self, a, b, tol=tol, **kw)


class Chain:
    """Cameras applied one after another: n-space -> (n-1) -> ... -> the picture. Each camera's
    picture is the next one's world. Chain([cam4, cam3]) draws a 4D scene on a 2D page."""

    def __init__(self, cameras, id=None):
        cameras = list(cameras)
        if not cameras:
            raise ValueError("a chain needs at least one camera")
        for a, b in zip(cameras, cameras[1:]):
            if a.dim_out != b.dim:
                raise ValueError(f"chain: camera {a.id!r} makes a {a.dim_out}-dimensional picture but the next "
                                 f"camera {b.id!r} sees {b.dim}-space")
        self.cameras = cameras
        self.id = id

    @property
    def dim(self):
        return self.cameras[0].dim

    @property
    def dim_out(self):
        return self.cameras[-1].dim_out

    @property
    def size(self):
        return self.cameras[-1].size

    @property
    def central(self):
        return all(c.central for c in self.cameras)

    def describe(self):
        return {"id": self.id, "dim": self.dim, "dim_out": self.dim_out, "cameras": [c.describe() for c in self.cameras]}

    def __repr__(self):
        return f"Chain(id={self.id!r}, {' -> '.join(str(c.dim) for c in self.cameras)} -> {self.dim_out})"

    def project(self, X):
        for cam in self.cameras:
            X = cam.project(X)
        return X

    def depth(self, X):
        """The LAST camera's depth: what is in front in the final picture. view()["depths"] has all."""
        for cam in self.cameras[:-1]:
            X = cam.project(X)
        return self.cameras[-1].depth(X)

    def view(self, X):
        X = np.asarray(X, dtype=float)
        valid = np.ones(X.shape[:-1], dtype=bool)
        depths = []
        v = None
        for cam in self.cameras:
            v = cam.view(X)
            valid = valid & v["valid"]
            depths.append(v["depth"])
            X = v["px"]
        return {"px": X, "depth": depths[-1], "depths": depths, "valid": valid, "inside": valid & v["inside"]}

    def jacobian(self, X):
        J = None
        for cam in self.cameras:
            Jc = cam.jacobian(X)
            J = Jc if J is None else Jc @ J
            X = cam.project(X)
        return J

    def vanishing(self, d):
        """The picture of world direction d. The first central camera turns the direction into a
        POINT of its picture (its vanishing point), which the rest of the chain then projects as an
        ordinary point; a parallel camera passes the direction on as a direction."""
        d = np.asarray(d, dtype=float)
        for i, cam in enumerate(self.cameras):
            if cam.central:
                X = cam.vanishing(d)
                for rest in self.cameras[i + 1:]:
                    X = rest.project(X)
                return X
            d = cam.lens.project(d @ cam.R.T) @ cam.A.T        # linear: a direction stays a direction
        return np.full(d.shape[:-1] + (self.dim_out,), np.nan)

    def vanishing_pair(self, d):
        d = np.asarray(d, dtype=float)
        return {"+": self.vanishing(d), "-": self.vanishing(-d)}

    def polylines(self, A, B, tol=0.25, **kw):
        return polylines(self, A, B, tol=tol, **kw)

    def polyline(self, a, b, tol=0.25, **kw):
        return polyline(self, a, b, tol=tol, **kw)


# ---------- straight edges through a lens: adaptive subdivision ----------

#: registered as TR-SCENE-SUBDIV-01: a part of an edge is quartered at most MAX_LEVEL times, so no
#: edge is followed finer than 4**-MAX_LEVEL / start of its length (1 / 131072 at the defaults)
MAX_LEVEL = 7
# the share of `tol` spent on following the curve; the rest is spent thinning the points afterwards
_FOLLOW, _THIN = 0.7, 0.25
# two halves of a part whose pictures differ in length by more than this are not yet "one smooth part"
_UNEVEN = 4.0


def _off_chord(q, a, b):
    """The distance of the points q from the segment a -> b (all (..., k))."""
    d = b - a
    L2 = (d * d).sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.clip(((q - a) * d).sum(axis=-1) / np.where(L2 > 0, L2, 1.0), 0.0, 1.0)
    return np.linalg.norm(q - (a + t[..., None] * d), axis=-1)


def polylines(cam, A, B, tol=0.25, start=8, max_level=MAX_LEVEL, simplify=True):
    """The pictures of the straight world segments A[i] -> B[i], each as a list of pieces; each piece
    is an (m, dim_out) array of picture points that, joined by straight strokes, stays within `tol`
    picture units of the true curve.

    Only a pinhole (and a parallel camera) draws a straight edge as a straight stroke. Through any
    other lens the edge is a curve, and it can leave the lens's view or cross the cut of a
    panorama part-way along. So an edge comes back as zero, one or several pieces:
      * the part outside the lens's view is left out, cut where the view ends (found by subdivision);
      * where the picture of the edge JUMPS (the cut behind a panoramic camera), it is split there.
    The edge is cut into `start` equal parts. A part is accepted when the picture of its three
    quarter points lies within 0.7 * tol of its chord (distance from the chord itself, so a straight
    picture is never split however unevenly it is travelled) and its two halves are not wildly
    unequal; otherwise it is quartered, at most `max_level` times. With simplify, the points are
    then thinned (Ramer-Douglas-Peucker at 0.25 * tol): a straight piece comes back as its two ends.

    Returns (pieces, info): pieces[i] is the list for segment i; info["capped"] lists the segments
    where max_level stopped the quartering before the curve was followed (a singular point of the
    lens on the edge), so that a caller can tell a faithful curve from a truncated one."""
    A = np.atleast_2d(np.asarray(A, dtype=float))
    B = np.atleast_2d(np.asarray(B, dtype=float))
    if A.shape != B.shape or A.shape[-1] != cam.dim:
        raise ValueError(f"polylines(): A and B must both be (m, {cam.dim}) arrays of segment ends")
    m = A.shape[0]
    start = max(1, int(start))
    D = B - A
    follow = _FOLLOW * tol if simplify else tol

    def at(seg, t):
        v = cam.view(A[seg] + t[:, None] * D[seg])
        return v["px"], v["valid"]

    S = np.repeat(np.arange(m), start + 1)
    T = np.tile(np.linspace(0.0, 1.0, start + 1), m)
    Q, OK = at(S, T)
    lo_i = np.arange(m * (start + 1)).reshape(m, start + 1)[:, :-1].ravel()
    iseg, ta, tb = S[lo_i], T[lo_i], T[lo_i + 1]
    qa, qb, oka, okb = Q[lo_i], Q[lo_i + 1], OK[lo_i], OK[lo_i + 1]
    level = np.zeros(len(iseg), dtype=int)
    capped = set()
    cuts = []                                       # (segment, t): the curve is cut between samples here
    while len(iseg):
        k = len(iseg)
        h = (tb - ta) / 4.0
        t3 = np.concatenate([ta + h, ta + 2 * h, ta + 3 * h])
        q3, ok3 = at(np.tile(iseg, 3), t3)
        S, T, Q, OK = np.concatenate([S, np.tile(iseg, 3)]), np.concatenate([T, t3]), np.concatenate([Q, q3]), np.concatenate([OK, ok3])
        q1, qm, q2 = q3[:k], q3[k:2 * k], q3[2 * k:]
        o1, om, o2 = ok3[:k], ok3[k:2 * k], ok3[2 * k:]
        all_ok = oka & okb & o1 & om & o2
        none_ok = ~(oka | okb | o1 | om | o2)
        mixed = ~all_ok & ~none_ok
        with np.errstate(invalid="ignore", divide="ignore"):
            off = np.maximum(np.maximum(_off_chord(q1, qa, qb), _off_chord(qm, qa, qb)), _off_chord(q2, qa, qb))
            chord = np.linalg.norm(qb - qa, axis=-1)
            ha, hb = np.linalg.norm(qm - qa, axis=-1), np.linalg.norm(qb - qm, axis=-1)
            uneven = (chord > tol) & (np.maximum(ha, hb) > _UNEVEN * np.maximum(np.minimum(ha, hb), 1e-300))
        bent = all_ok & (off > follow)
        need = bent | (all_ok & uneven) | mixed
        last = level >= max_level
        stop = need & last
        if stop.any():
            idx = np.nonzero(stop)[0]
            ts = np.stack([ta[idx], ta[idx] + h[idx], ta[idx] + 2 * h[idx], ta[idx] + 3 * h[idx], tb[idx]], axis=1)
            qs = np.stack([qa[idx], q1[idx], qm[idx], q2[idx], qb[idx]], axis=1)
            with np.errstate(invalid="ignore"):
                gaps = np.linalg.norm(qs[:, 1:] - qs[:, :-1], axis=-1)
            gaps = np.where(np.isfinite(gaps), gaps, -1.0)
            j = np.argmax(gaps, axis=1)
            for r, i in enumerate(idx):
                if mixed[i]:
                    continue                        # the view ends here: the invalid samples already cut it
                cuts.append((int(iseg[i]), float((ts[r, j[r]] + ts[r, j[r] + 1]) / 2.0)))
                if bent[i] and not uneven[i]:
                    capped.add(int(iseg[i]))
        go = need & ~last
        if not go.any():
            break
        g = np.nonzero(go)[0]
        iseg2 = np.tile(iseg[g], 4)
        ta2 = np.concatenate([ta[g], ta[g] + h[g], ta[g] + 2 * h[g], ta[g] + 3 * h[g]])
        tb2 = np.concatenate([ta[g] + h[g], ta[g] + 2 * h[g], ta[g] + 3 * h[g], tb[g]])
        qa2 = np.concatenate([qa[g], q1[g], qm[g], q2[g]])
        qb2 = np.concatenate([q1[g], qm[g], q2[g], qb[g]])
        oka2 = np.concatenate([oka[g], o1[g], om[g], o2[g]])
        okb2 = np.concatenate([o1[g], om[g], o2[g], okb[g]])
        level = np.tile(level[g], 4) + 1
        iseg, ta, tb, qa, qb, oka, okb = iseg2, ta2, tb2, qa2, qb2, oka2, okb2
    # assemble
    order = np.lexsort((T, S))
    S, T, Q, OK = S[order], T[order], Q[order], OK[order]
    bounds = np.searchsorted(S, np.arange(m + 1))
    cut = {}
    for s_, t_ in cuts:
        cut.setdefault(s_, []).append(t_)
    pieces = []
    for i in range(m):
        t, q, ok = T[bounds[i]:bounds[i + 1]], Q[bounds[i]:bounds[i + 1]], OK[bounds[i]:bounds[i + 1]]
        here = sorted(cut.get(i, []))
        out, cur, ci = [], [], 0
        for j in range(len(t)):
            while ci < len(here) and here[ci] < t[j]:
                if len(cur) > 1:
                    out.append(np.array(cur))
                cur, ci = [], ci + 1
            if ok[j]:
                cur.append(q[j])
            else:
                if len(cur) > 1:
                    out.append(np.array(cur))
                cur = []
        if len(cur) > 1:
            out.append(np.array(cur))
        if simplify:
            out = [_thin(p_, _THIN * tol) for p_ in out]
        pieces.append(out)
    return pieces, {"capped": sorted(capped), "samples": int(len(T))}


def _thin(p, eps):
    """Ramer-Douglas-Peucker: the fewest of the points p whose strokes stay within eps of all of them."""
    n = len(p)
    if n <= 2:
        return p
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        d = _off_chord(p[i + 1:j], p[i], p[j])
        k = int(np.argmax(d))
        if d[k] > eps:
            k += i + 1
            keep[k] = True
            stack.append((i, k))
            stack.append((k, j))
    return p[keep]


def polyline(cam, a, b, tol=0.25, **kw):
    """One segment: the list of its pieces (see polylines)."""
    pieces, _ = polylines(cam, [a], [b], tol=tol, **kw)
    return pieces[0]
