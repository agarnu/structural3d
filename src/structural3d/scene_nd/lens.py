"""scene_nd.lens: lens maps. A lens turns a DIRECTION into a point of the picture.

A central camera is two steps (Geyer & Daniilidis 2000; Mei & Rives 2007 for the unified model):

    1. direction   Y = R (X - c): the point seen from the eye, in the camera's own axes.
                   Only the direction of Y matters; its length is the point's distance.
    2. lens        p = lens(Y): a map from the sphere of directions S^(n-1) to R^(n-1).

Every kind of perspective is a different step 2 and nothing else. A pinhole is the gnomonic lens.
A fisheye, five-point and six-point "curvilinear" perspective, a panorama and a world map are other
lenses on the same directions. Vanishing points need no machinery of their own: the vanishing
point of a line direction d is lens(R d), and of its other end lens(-R d).

Conventions:
  * Y has shape (..., n), n >= 2. Its LAST axis is forward (the optical axis); it need not be unit.
  * project(Y) has shape (..., n-1), in units of the focal length: the camera multiplies by f.
    A direction outside the lens's domain comes back as NaN, never as a wrong number, and valid(Y)
    says which.
  * jacobian(Y) has shape (..., n-1, n): d project / d Y. Every CENTRAL lens is homogeneous of
    degree 0 in Y, so jacobian(Y) @ Y == 0: moving a point along its own line of sight does not
    move its image. (A parallel lens is linear instead: it has no eye for a line of sight to pass.)
  * unproject(p) returns unit directions, shape (..., n), with project(unproject(p)) == p.

Azimuthal lenses (symmetric about the optical axis) work in any dimension: with theta the angle
from the axis, p = r(theta) * (the unit vector of Y's off-axis part).

    name            r(theta)                 keeps                         reaches
    gnomonic        tan(theta)               straight lines straight       theta < 90 degrees
    stereographic   2 tan(theta / 2)         angles; circles stay circles  theta < 180
    equidistant     theta                    angle from the axis           theta < 180
    equisolid       2 sin(theta / 2)         area                          theta < 180
    sine            sin(theta)               (the orthographic fisheye)    theta <= 90
    ucm(xi)         (1 + xi) sin / (cos+xi)  xi = 0 gnomonic, 1 stereographic; in between and beyond

Panoramic lenses turn ONE angle (the pan, between camera axis 0 and forward) into a length and
treat the other axes as heights; they need n >= 3:

    cylindrical     pan angle, height / distance          verticals stay straight
    equirectangular pan angle, elevation angle            the plain longitude / latitude map
    mercator        pan angle, asinh(height / distance)   angles
    panini(d)       a stereographic pan, d = 0 gnomonic, d = 1 the classic Pannini

Parallel "lenses" have no eye: every line of sight has the same direction. orthographic keeps the
first k camera axes (k = n - 1 unless said); oblique adds a shear of the forward axis.
"""

import numpy as np

__all__ = ["Lens", "Azimuthal", "Gnomonic", "Stereographic", "Equidistant", "Equisolid", "Sine", "UCM",
           "Panoramic", "Cylindrical", "Equirectangular", "Mercator", "Panini", "Parallel",
           "LENSES", "make_lens", "lens_names"]

_TINY = 1e-300


def _as_dirs(Y):
    Y = np.asarray(Y, dtype=float)
    if Y.shape[-1] < 2:
        raise ValueError(f"a camera-frame vector needs at least 2 coordinates, got shape {Y.shape}")
    return Y


class Lens:
    """Base class. `central` is False for parallel projections. `min_dim` is the smallest world
    dimension the lens is defined in."""
    name = "lens"
    central = True
    min_dim = 2

    def params(self):
        return {}

    def dim_out(self, n):
        return n - 1

    def spec(self):
        """The lens as the plain dict make_lens() reads back."""
        return dict({"type": self.name}, **self.params())

    def project(self, Y):
        raise NotImplementedError

    def jacobian(self, Y):
        raise NotImplementedError

    def unproject(self, p):
        raise NotImplementedError

    def valid(self, Y):
        raise NotImplementedError

    def __repr__(self):
        inner = ", ".join(f"{k}={v!r}" for k, v in self.params().items())
        return f"{type(self).__name__}({inner})"


# ---------- azimuthal lenses: any dimension ----------

class Azimuthal(Lens):
    """p = r(theta) * e, theta the angle of Y from the forward axis, e the unit vector of Y's
    off-axis part. A subclass gives r, its derivative, its inverse and how far it reaches.
    `max_theta` (radians) cuts the field of view short of the lens's own limit."""
    theta_limit = np.pi          # the lens's own reach (exclusive unless limit_inclusive)
    limit_inclusive = False

    def __init__(self, max_theta=None):
        if max_theta is not None:
            max_theta = float(max_theta)
            if not (0 < max_theta <= self.theta_limit):
                raise ValueError(f"{self.name}: max_theta must lie in (0, {self.theta_limit:.6g}] radians, "
                                 f"got {max_theta!r}")
        self.max_theta = max_theta

    def params(self):
        return {} if self.max_theta is None else {"max_theta": self.max_theta}

    # the profile; theta in [0, theta_limit)
    def _r(self, theta):
        raise NotImplementedError

    def _dr(self, theta):
        raise NotImplementedError

    def _theta(self, r):
        raise NotImplementedError

    def _split(self, Y):
        Y = _as_dirs(Y)
        perp, c = Y[..., :-1], Y[..., -1]
        s = np.linalg.norm(perp, axis=-1)
        return Y, perp, c, s, np.arctan2(s, c)

    def _in_domain(self, theta, s, c):
        ok = (s > 0) | (c > 0)                       # the zero vector has no direction
        if self.max_theta is not None:
            return ok & (theta <= self.max_theta)
        if self.limit_inclusive:
            return ok & (theta <= self.theta_limit)
        return ok & (theta < self.theta_limit)

    def valid(self, Y):
        _, _, c, s, theta = self._split(Y)
        return self._in_domain(theta, s, c)

    def project(self, Y):
        _, perp, c, s, theta = self._split(Y)
        ok = self._in_domain(theta, s, c)
        with np.errstate(divide="ignore", invalid="ignore"):
            th = np.where(ok, theta, 0.0)
            on_axis = s <= _TINY
            h = np.where(on_axis, self._dr(0.0) / np.where(c != 0, c, 1.0),
                         self._r(th) / np.where(on_axis, 1.0, s))
        return np.where(ok[..., None], perp * h[..., None], np.nan)

    def jacobian(self, Y):
        Y, perp, c, s, theta = self._split(Y)
        n = Y.shape[-1]
        ok = self._in_domain(theta, s, c)
        with np.errstate(divide="ignore", invalid="ignore"):
            th = np.where(ok, theta, 0.0)
            rho2 = s * s + c * c
            on_axis = s <= _TINY
            e = np.where(on_axis[..., None], 0.0, perp / np.where(on_axis, 1.0, s)[..., None])
            dr = self._dr(th) * np.ones_like(th)
            h = np.where(on_axis, self._dr(0.0) / np.where(c != 0, c, 1.0), self._r(th) / np.where(on_axis, 1.0, s))
            k = dr * c / np.where(rho2 > 0, rho2, 1.0)        # along e; h is across it
            J = np.zeros(Y.shape[:-1] + (n - 1, n))
            eye = np.eye(n - 1)
            J[..., :, :-1] = h[..., None, None] * eye + (k - h)[..., None, None] * (e[..., :, None] * e[..., None, :])
            J[..., :, -1] = -e * (dr * s / np.where(rho2 > 0, rho2, 1.0))[..., None]
        return np.where(ok[..., None, None], J, np.nan)

    def reach(self):
        """(r_max, inclusive): the largest distance from the centre a picture point of this lens can
        have, and whether a point at exactly that distance is still in the picture. r_max is inf for a
        lens whose picture has no edge (the pinhole, the stereographic). With `max_theta` the edge is
        the cut, and the cut itself is inside."""
        if self.max_theta is not None:
            lim, inclusive = self.max_theta, True
        else:
            lim, inclusive = self.theta_limit, self.limit_inclusive
        with np.errstate(all="ignore"):
            r_max = float(self._r(lim))
        if not np.isfinite(r_max) or r_max <= 0 or r_max > 1e12:       # the profile runs off to infinity at its limit
            return np.inf, True
        return r_max, inclusive

    def unproject(self, p):
        p = np.asarray(p, dtype=float)
        r = np.linalg.norm(p, axis=-1)
        r_max, inclusive = self.reach()
        if np.isfinite(r_max):
            ok = (r <= r_max * (1.0 + 1e-12)) if inclusive else (r < r_max)
        else:
            ok = np.isfinite(r)
        with np.errstate(divide="ignore", invalid="ignore"):
            theta = self._theta(np.where(ok, r, 0.0))
            out = np.empty(p.shape[:-1] + (p.shape[-1] + 1,))
            out[..., :-1] = np.where((r > 0)[..., None], p / np.where(r > 0, r, 1.0)[..., None] * np.sin(theta)[..., None], 0.0)
        out[..., -1] = np.cos(theta)
        # a point beyond the lens's own image has no line of sight: nan, as project() gives for a
        # direction outside the domain (it used to come back as a wrapped or clamped direction)
        return np.where(ok[..., None], out, np.nan)


class Gnomonic(Azimuthal):
    """The pinhole: straight lines stay straight. Reaches strictly less than a hemisphere."""
    name = "gnomonic"
    theta_limit = np.pi / 2

    def _r(self, theta):
        return np.tan(theta)

    def _dr(self, theta):
        return 1.0 / np.cos(theta) ** 2

    def _theta(self, r):
        return np.arctan(r)

    def project(self, Y):                # the direct form: no trigonometry, exact for lines
        Y = _as_dirs(Y)
        c = Y[..., -1]
        ok = self.valid(Y)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(ok[..., None], Y[..., :-1] / np.where(ok, c, 1.0)[..., None], np.nan)

    def valid(self, Y):
        Y = _as_dirs(Y)
        c = Y[..., -1]
        ok = c > 0
        if self.max_theta is not None:
            ok = ok & (np.arctan2(np.linalg.norm(Y[..., :-1], axis=-1), c) <= self.max_theta)
        return ok

    def jacobian(self, Y):
        Y = _as_dirs(Y)
        n = Y.shape[-1]
        c = Y[..., -1]
        ok = self.valid(Y)
        cs = np.where(ok, c, 1.0)
        J = np.zeros(Y.shape[:-1] + (n - 1, n))
        J[..., :, :-1] = np.eye(n - 1) / cs[..., None, None]
        J[..., :, -1] = -Y[..., :-1] / (cs * cs)[..., None]
        return np.where(ok[..., None, None], J, np.nan)


class Stereographic(Azimuthal):
    """Conformal: angles are kept, and every circle on the sphere of directions (so the image of
    every straight line) is a circle or a line. Reaches everything but the point straight behind."""
    name = "stereographic"

    def _r(self, theta):
        return 2.0 * np.tan(theta / 2.0)

    def _dr(self, theta):
        return 1.0 / np.cos(theta / 2.0) ** 2

    def _theta(self, r):
        return 2.0 * np.arctan(r / 2.0)


class Equidistant(Azimuthal):
    """The plain fisheye, and the azimuthal equidistant (Postel) map: distance from the centre of the
    picture is the angle from the axis. Used over a hemisphere it is five-point perspective (the
    Flocon-Barre construction); over the whole sphere, six-point."""
    name = "equidistant"

    def _r(self, theta):
        return theta

    def _dr(self, theta):
        return np.ones_like(np.asarray(theta, dtype=float))

    def _theta(self, r):
        return r


class Equisolid(Azimuthal):
    """Equal-area fisheye (Lambert azimuthal): equal solid angles get equal picture area."""
    name = "equisolid"

    def _r(self, theta):
        return 2.0 * np.sin(theta / 2.0)

    def _dr(self, theta):
        return np.cos(theta / 2.0)

    def _theta(self, r):
        return 2.0 * np.arcsin(np.clip(r / 2.0, -1.0, 1.0))


class Sine(Azimuthal):
    """The orthographic fisheye: the hemisphere seen from far away along the axis."""
    name = "sine"
    theta_limit = np.pi / 2
    limit_inclusive = True

    def _r(self, theta):
        return np.sin(theta)

    def _dr(self, theta):
        return np.cos(theta)

    def _theta(self, r):
        return np.arcsin(np.clip(r, -1.0, 1.0))


class UCM(Azimuthal):
    """The unified camera model: project onto the unit sphere, then centrally from a point xi behind
    its centre. xi = 0 is the pinhole, xi = 1 the stereographic lens; values between bend smoothly
    from one to the other, and larger ones model catadioptric cameras. Scaled so that near the axis
    every xi has the same magnification (r ~ theta)."""
    name = "ucm"

    def __init__(self, xi=1.0, max_theta=None):
        xi = float(xi)
        if not (xi >= 0):
            raise ValueError(f"ucm: xi must be >= 0, got {xi!r}")
        self.xi = xi
        # reach: the projection's denominator cos + xi must stay positive (xi <= 1), and past the
        # tangent cone cos = -1 / xi the map folds back (xi > 1)
        self.theta_limit = float(np.arccos(-xi)) if xi <= 1.0 else float(np.arccos(-1.0 / xi))
        super().__init__(max_theta)

    def params(self):
        return dict({"xi": self.xi}, **super().params())

    def _r(self, theta):
        return (1.0 + self.xi) * np.sin(theta) / (np.cos(theta) + self.xi)

    def _dr(self, theta):
        c = np.cos(theta)
        return (1.0 + self.xi) * (1.0 + self.xi * c) / (c + self.xi) ** 2

    def _theta(self, r):
        m = np.asarray(r, dtype=float) / (1.0 + self.xi)
        xi = self.xi
        eta = (xi + np.sqrt(np.maximum(1.0 + (1.0 - xi * xi) * m * m, 0.0))) / (m * m + 1.0)
        return np.arctan2(eta * m, eta - xi)


# ---------- panoramic lenses: one pan angle, the other axes as heights (n >= 3) ----------

class Panoramic(Lens):
    """p[0] = F(pan), p[k] = S(pan) * G(Y[k] / dist) for the height axes k = 1 .. n-2, where
    pan = atan2(Y[0], Y[-1]) and dist = hypot(Y[0], Y[-1]) is the distance from the pan axis.
    The picture is cut along the half-plane straight behind the camera (pan = +-180 degrees)."""
    min_dim = 3
    pan_limit = np.pi                      # |pan| must stay below this

    def _F(self, lam):
        return lam

    def _dF(self, lam):
        return np.ones_like(lam)

    def _Finv(self, x):
        return x

    def _S(self, lam):
        return np.ones_like(lam)

    def _dS(self, lam):
        return np.zeros_like(lam)

    def _G(self, t):
        return t

    def _dG(self, t):
        return np.ones_like(t)

    def _Ginv(self, y):
        return y

    def _split(self, Y):
        Y = _as_dirs(Y)
        if Y.shape[-1] < 3:
            raise ValueError(f"the {self.name} lens needs a world of 3 or more dimensions")
        x, c = Y[..., 0], Y[..., -1]
        dist = np.hypot(x, c)
        return Y, x, c, dist, np.arctan2(x, c)

    def valid(self, Y):
        _, x, c, dist, lam = self._split(Y)
        return (dist > 0) & (np.abs(lam) < self.pan_limit)

    def project(self, Y):
        Y, x, c, dist, lam = self._split(Y)
        ok = (dist > 0) & (np.abs(lam) < self.pan_limit)
        d = np.where(ok, dist, 1.0)
        lam_s = np.where(ok, lam, 0.0)
        out = np.empty(Y.shape[:-1] + (Y.shape[-1] - 1,))
        out[..., 0] = self._F(lam_s)
        out[..., 1:] = self._S(lam_s)[..., None] * self._G(Y[..., 1:-1] / d[..., None])
        return np.where(ok[..., None], out, np.nan)

    def jacobian(self, Y):
        Y, x, c, dist, lam = self._split(Y)
        n = Y.shape[-1]
        ok = (dist > 0) & (np.abs(lam) < self.pan_limit)
        d = np.where(ok, dist, 1.0)
        lam_s = np.where(ok, lam, 0.0)
        dlam_dx, dlam_dc = c / d ** 2, -x / d ** 2
        t = Y[..., 1:-1] / d[..., None]
        F1, S0, S1 = self._dF(lam_s), self._S(lam_s), self._dS(lam_s)
        G0, G1 = self._G(t), self._dG(t)
        J = np.zeros(Y.shape[:-1] + (n - 1, n))
        J[..., 0, 0] = F1 * dlam_dx
        J[..., 0, -1] = F1 * dlam_dc
        # height rows: d/dx and d/dc through both the pan angle and the distance; d/dY[k] directly
        dt_dx = -t * (x / d ** 2)[..., None]
        dt_dc = -t * (c / d ** 2)[..., None]
        J[..., 1:, 0] = S1[..., None] * G0 * dlam_dx[..., None] + S0[..., None] * G1 * dt_dx
        J[..., 1:, -1] = S1[..., None] * G0 * dlam_dc[..., None] + S0[..., None] * G1 * dt_dc
        idx = np.arange(n - 2)
        J[..., 1 + idx, 1 + idx] = S0[..., None] * G1 / d[..., None]
        return np.where(ok[..., None, None], J, np.nan)

    def unproject(self, p):
        p = np.asarray(p, dtype=float)
        lam = self._Finv(p[..., 0])
        t = self._Ginv(p[..., 1:] / self._S(lam)[..., None])
        out = np.empty(p.shape[:-1] + (p.shape[-1] + 1,))
        out[..., 0] = np.sin(lam)
        out[..., 1:-1] = t
        out[..., -1] = np.cos(lam)
        with np.errstate(all="ignore"):
            out = out / np.linalg.norm(out, axis=-1, keepdims=True)
            # a point beyond the picture (a pan past the lens's limit, an elevation past the pole) has
            # no line of sight. The inverse maps are periodic, so such a point used to come back as the
            # direction of ANOTHER picture point; a line of sight is one that projects back to its point.
            back = self.project(out)
            ok = np.all(np.isfinite(back), axis=-1) & (np.max(np.abs(back - p), axis=-1) <= 1e-9 * (1.0 + np.max(np.abs(p), axis=-1)))
        return np.where(ok[..., None], out, np.nan)


class Cylindrical(Panoramic):
    """The central cylindrical panorama: the pan angle across, height over distance up. Lines
    parallel to the cylinder's axis (verticals) stay straight; every other line bends."""
    name = "cylindrical"


class Equirectangular(Panoramic):
    """Pan angle across, elevation angle up: the plain longitude / latitude picture of the sphere."""
    name = "equirectangular"

    def _G(self, t):
        return np.arctan(t)

    def _dG(self, t):
        return 1.0 / (1.0 + t * t)

    def _Ginv(self, y):
        return np.tan(y)


class Mercator(Panoramic):
    """The conformal cylindrical map: angles are kept; the poles run off to infinity."""
    name = "mercator"

    def _G(self, t):
        return np.arcsinh(t)

    def _dG(self, t):
        return 1.0 / np.sqrt(1.0 + t * t)

    def _Ginv(self, y):
        return np.sinh(y)


class Panini(Panoramic):
    """The Pannini projection: a stereographic view of the cylinder. d = 0 is the pinhole, d = 1 the
    classic Pannini of the vedutisti (verticals straight, lines through the centre straight, wide
    views without the pinhole's stretched edges); large d approaches a parallel view of the cylinder."""
    name = "panini"

    def __init__(self, d=1.0):
        d = float(d)
        if not (d >= 0):
            raise ValueError(f"panini: d must be >= 0, got {d!r}")
        self.d = d
        # how far the pan reaches: for d < 1 the projection's denominator d + cos(pan) reaches zero
        # at cos(pan) = -d; for d > 1 the pan map turns back at cos(pan) = -1 / d, and past that
        # fold two directions would share one picture point (found by the kernel tests)
        self.pan_limit = float(np.arccos(-d)) if d < 1.0 else (np.pi if d == 1.0 else float(np.arccos(-1.0 / d)))

    def params(self):
        return {"d": self.d}

    def _S(self, lam):
        return (self.d + 1.0) / (self.d + np.cos(lam))

    def _dS(self, lam):
        return (self.d + 1.0) * np.sin(lam) / (self.d + np.cos(lam)) ** 2

    def _F(self, lam):
        return self._S(lam) * np.sin(lam)

    def _dF(self, lam):
        return self._dS(lam) * np.sin(lam) + self._S(lam) * np.cos(lam)

    def _Finv(self, x):
        k = np.asarray(x, dtype=float) / (self.d + 1.0)
        return np.arctan(k) + np.arcsin(np.clip(k * self.d / np.sqrt(1.0 + k * k), -1.0, 1.0))


# ---------- parallel projections ----------

class Parallel(Lens):
    """No eye: p = Y[:k] + shear * Y[-1]. With k = n - 1 and no shear this is the orthographic view
    along the forward axis; a shear gives the oblique (cavalier, cabinet) views. With k < n - 1 it
    keeps the first k camera axes and drops the rest at once: the camera of a data projection (the
    principal components, a tour frame). `depth_axis` then orders points along the first dropped axis."""
    name = "orthographic"
    central = False

    def __init__(self, k=None, shear=None):
        self.k = None if k is None else int(k)
        self.shear = None if shear is None else np.asarray(shear, dtype=float)
        if self.k is not None and self.k < 1:
            raise ValueError("orthographic: k (the picture's dimension) must be at least 1")

    def params(self):
        out = {}
        if self.k is not None:
            out["k"] = self.k
        if self.shear is not None:
            out["shear"] = self.shear.tolist()
        return out

    def dim_out(self, n):
        return n - 1 if self.k is None else self.k

    def _k(self, n):
        k = self.dim_out(n)
        if not (1 <= k <= n - 1):
            raise ValueError(f"an orthographic view of {n}-space can keep 1 to {n - 1} axes, not {k}")
        if self.shear is not None and self.shear.shape != (k,):
            raise ValueError(f"shear must have {k} components (one per picture axis), got {self.shear.shape}")
        return k

    def depth_axis(self, n):
        return self._k(n)

    def valid(self, Y):
        Y = _as_dirs(Y)
        return np.all(np.isfinite(Y), axis=-1)

    def project(self, Y):
        Y = _as_dirs(Y)
        k = self._k(Y.shape[-1])
        p = Y[..., :k]
        if self.shear is not None:
            p = p + self.shear * Y[..., -1:]
        return np.array(p, dtype=float)

    def jacobian(self, Y):
        Y = _as_dirs(Y)
        n = Y.shape[-1]
        k = self._k(n)
        J = np.zeros((k, n))
        J[np.arange(k), np.arange(k)] = 1.0
        if self.shear is not None:
            J[:, -1] += self.shear
        return np.broadcast_to(J, Y.shape[:-1] + (k, n)).copy()

    def unproject(self, p):
        raise ValueError("a parallel projection has no eye: use Camera.unproject(), which returns a ray per picture point")


# ---------- registry ----------

LENSES = {
    "gnomonic": Gnomonic, "stereographic": Stereographic, "equidistant": Equidistant,
    "equisolid": Equisolid, "sine": Sine, "ucm": UCM,
    "cylindrical": Cylindrical, "equirectangular": Equirectangular, "mercator": Mercator, "panini": Panini,
    "orthographic": Parallel,
}
# other names in common use for the same lenses
ALIASES = {"pinhole": "gnomonic", "rectilinear": "gnomonic", "perspective": "gnomonic",
           "fisheye": "equidistant", "postel": "equidistant", "lambert": "equisolid",
           "orthographic_fisheye": "sine", "unified": "ucm", "pannini": "panini",
           "parallel": "orthographic", "oblique": "orthographic", "equirect": "equirectangular"}


def lens_names():
    """Every lens type by its own name, with the other names it answers to."""
    out = {k: [] for k in LENSES}
    for alias, name in ALIASES.items():
        out[name].append(alias)
    return out


def make_lens(spec="gnomonic", **params):
    """A lens from a name ('gnomonic', 'fisheye', ...), a dict {"type": name, ...params}, or a Lens
    (returned as it is). An angle parameter named max_theta_deg is read in degrees."""
    if isinstance(spec, Lens):
        if params:
            raise ValueError("make_lens(): parameters given together with a ready Lens")
        return spec
    if isinstance(spec, dict):
        merged = dict(spec)
        merged.update(params)
        name = merged.pop("type", None)
        params = merged
    else:
        name = spec
    if not isinstance(name, str):
        raise ValueError(f"a lens is named by a string; got {name!r}. Lenses: {', '.join(sorted(LENSES))}")
    key = ALIASES.get(name.lower(), name.lower())
    if key not in LENSES:
        raise ValueError(f"unknown lens {name!r}. Lenses: {', '.join(sorted(LENSES))} "
                         f"(also: {', '.join(sorted(ALIASES))})")
    params = dict(params)
    if "max_theta_deg" in params:
        params["max_theta"] = np.deg2rad(float(params.pop("max_theta_deg")))
    try:
        return LENSES[key](**params)
    except TypeError as exc:
        raise ValueError(f"lens {key!r}: {exc}") from None
