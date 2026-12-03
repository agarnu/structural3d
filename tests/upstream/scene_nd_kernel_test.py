"""Property tests for priv/geometry/scene_nd (the N-dimensional structural-geometry kernel: transform.py,
lens.py, camera.py), run as `python3 -I test/python/scene_nd_kernel_test.py` from the repository root.

The module docstrings of the three kernel files are the contract; every test below states which part of
it it holds the code to. scipy is a REQUIRED oracle here (Rotation, expm, logm, cKDTree): a missing
scipy is an import error, never a skip.

Every tolerance is a named constant whose comment gives the worst value measured
(Python 3.12 / numpy 2.5 / scipy 1.18). Set SCENE_ND_MEASURE=1 to print the measured worst values again.
"""
import functools
import itertools
import os
import sys
import time
import unittest
from unittest import mock

import numpy as np
import scipy.linalg
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from structural3d import scene_nd as nd  # noqa: E402

tf = nd.transform
ln = nd.lens
cm = nd.camera

DIMS = range(2, 8)

# ---------- tolerances (measured worst in the comment) ----------

TOL_ROT = 1e-12          # rotation-ness |R.T R - I|, |det R - 1|: measured 5.3e-13 (from rot_between on a nearly opposite random pair: see KernelFindings)
TOL_EXPLOG = 1e-12       # |rot_exp(rot_log(R)) - R|: measured 3.9e-15
TOL_LOGEXP = 1e-12       # |rot_log(rot_exp(S)) - S|, plane angles in [0, pi): measured 8.6e-15
TOL_SCIPY_ROT = 1e-12    # rot_axis_angle / rot_euler vs scipy Rotation: measured 8.9e-16
TOL_EXPM = 1e-12         # rot_exp vs scipy.linalg.expm: measured 3.8e-14
TOL_LOGM = 1e-9          # rot_log vs scipy.linalg.logm, angles < 3 rad: measured 9.4e-15
TOL_AFFINE = 1e-12       # compose / inverse / apply identities (relative): measured 8.2e-14
TOL_CROSS = 1e-12        # cross_nd identities (relative to the volume): measured 1.6e-15
TOL_LOOKAT = 1e-12       # look_at axis identities: measured 7.6e-15
TOL_BETWEEN = 1e-12      # rot_between / rot_interp endpoints: measured 7.4e-13 (nearly opposite random pair, n = 2: see KernelFindings)
TOL_ANGLES = 1e-9        # rot_angles and the half-way angles of rot_interp: measured 3.6e-15
TOL_FD = 1e-6            # analytic Jacobian vs central differences (relative to |J|): measured 1.2e-8
TOL_JY = 1e-10           # |J(Y) @ Y| relative to |J|: measured 1.0e-14
TOL_HOMOG = 1e-12        # project(s Y) == project(Y), relative to 1 + |p|: measured 4.5e-15
TOL_ROUNDTRIP = 1e-9     # project(unproject(p)) == p: measured 3.9e-14
TOL_UNIT = 1e-12         # |unproject(p)| == 1: measured 3.3e-16
TOL_KNOWN = 1e-12        # known lens values, relative to 1 + |p|: measured 2.0e-15
TOL_CONFORMAL = 1e-9     # sigma_max / sigma_min - 1 for a conformal lens: measured 1.1e-15
TOL_AREA = 1e-9          # |det(restricted Jacobian)| - 1 for equisolid: measured 1.3e-13
TOL_TEXTBOOK_PX = 1e-9   # gnomonic Camera vs K [R | -R c] X, in pixels: measured 2.0e-11
TOL_VANISH = 1e-5        # vanishing(d) vs project(X + 1e8 d), relative: measured 3.3e-6
TOL_PX_EXACT = 1e-9      # five-point vanishing points, in pixels: measured 0 (exact)
TOL_LINE_PX = 1e-9       # gnomonic: off-line distance of a projected segment, px: measured 2.1e-12
TOL_CIRCLE_PX = 1e-6     # stereographic: off-circle distance of a projected segment, px: measured 7.3e-12
TOL_RAY = 1e-9           # distance of X from the ray unproject(project(X)): measured 1.2e-14
TOL_DEPTH = 1e-12        # depth vs its definition (relative): measured 2.0e-15
TOL_FOV_DEG = 1e-9       # fov_for_focal(focal_for_fov(fov)) - fov, degrees: measured 2.3e-13
POLY_TOL = 0.25          # the polylines() tolerance under test (the contract, not tunable); measured 0.2496
SPEED_P95_S = 5e-3       # 10,000 points through a gnomonic Camera.project, p95: measured 0.28 ms

# what the seeded bugs must exceed (the real code is many orders below each)
BUG_LARGE = 1e-3


_MEASURED = {}


def _note(key, value):
    """Remember the worst value seen for a tolerance, so SCENE_ND_MEASURE=1 can print the margins."""
    value = float(value)
    _MEASURED[key] = max(_MEASURED.get(key, 0.0), value)
    return value


def tearDownModule():
    if os.environ.get("SCENE_ND_MEASURE"):
        for k in sorted(_MEASURED):
            print("  measured %-28s %.3g" % (k, _MEASURED[k]))


# ---------- helpers ----------

def _sphere(rng, count, n):
    Y = rng.normal(size=(count, n))
    return Y / np.linalg.norm(Y, axis=1, keepdims=True)


def _skew(rng, n, scale=1.0):
    M = rng.normal(size=(n, n)) * scale
    return (M - M.T) / 2.0


def _block_generator(n, angles):
    """The skew generator turning plane (2k, 2k+1) by angles[k]."""
    A = np.zeros((n, n))
    for k, a in enumerate(angles):
        A[2 * k + 1, 2 * k] = a
        A[2 * k, 2 * k + 1] = -a
    return A


def _rot_err(R):
    n = R.shape[0]
    return max(np.abs(R.T @ R - np.eye(n)).max(), abs(np.linalg.det(R) - 1.0))


def _fd(fun, Y, h):
    """Central differences of fun (..., n) -> (..., m) at each row of Y: shape (..., m, n)."""
    cols = []
    for k in range(Y.shape[-1]):
        e = np.zeros(Y.shape[-1])
        e[k] = h
        cols.append((fun(Y + e) - fun(Y - e)) / (2.0 * h))
    return np.stack(cols, axis=-1)


# every lens case the lens tests run over: (label, spec)
LENS_CASES = [
    ("gnomonic", "gnomonic"), ("stereographic", "stereographic"), ("equidistant", "equidistant"),
    ("equisolid", "equisolid"), ("sine", "sine"),
    ("ucm(0)", {"type": "ucm", "xi": 0.0}), ("ucm(0.5)", {"type": "ucm", "xi": 0.5}),
    ("ucm(1)", {"type": "ucm", "xi": 1.0}), ("ucm(1.6)", {"type": "ucm", "xi": 1.6}),
    ("cylindrical", "cylindrical"), ("equirectangular", "equirectangular"), ("mercator", "mercator"),
    ("panini(0.4)", {"type": "panini", "d": 0.4}), ("panini(1)", {"type": "panini", "d": 1.0}),
    ("panini(2.5)", {"type": "panini", "d": 2.5}),
    ("orthographic", "orthographic"),
]
AZIMUTHAL = [c for c in LENS_CASES if isinstance(nd.make_lens(c[1]), ln.Azimuthal)]
CENTRAL = [c for c in LENS_CASES if nd.make_lens(c[1]).central]

EDGE_MARGIN = 0.05       # radians kept away from the edge of a lens's domain in the derivative tests
P_MAX = 20.0             # |p| (focal lengths) kept below in the derivative tests


def _lens_dims(lens):
    return range(max(lens.min_dim, 2), 7)


def _interior(lens, Y):
    """Directions well inside the lens's domain: valid, EDGE_MARGIN from its edge, |p| < P_MAX, and (for
    a panorama) away from its poles, where the pan angle is undefined."""
    ok = lens.valid(Y)
    with np.errstate(invalid="ignore", divide="ignore"):
        if isinstance(lens, ln.Azimuthal):
            theta = np.arctan2(np.linalg.norm(Y[:, :-1], axis=1), Y[:, -1])
            limit = lens.theta_limit if lens.max_theta is None else lens.max_theta
            ok &= theta < limit - EDGE_MARGIN
        elif isinstance(lens, ln.Panoramic):
            lam = np.arctan2(Y[:, 0], Y[:, -1])
            ok &= (np.abs(lam) < lens.pan_limit - EDGE_MARGIN) & (np.hypot(Y[:, 0], Y[:, -1]) > 0.05)
            if isinstance(lens, ln.Panini) and lens.d > 1.0:
                # KERNEL FINDING (see KernelFindings.test_panini_fold): for d > 1 the pan map folds at
                # arccos(-1/d) but pan_limit is pi, so pans past the fold are "valid" and not injective.
                ok &= np.abs(lam) < np.arccos(-1.0 / lens.d) - EDGE_MARGIN
        p = lens.project(Y)
    return ok & np.all(np.isfinite(p), axis=1) & (np.linalg.norm(np.nan_to_num(p, nan=1e9), axis=1) < P_MAX)


def _random_pose(rng, n):
    return nd.random_rotation(n, rng), rng.normal(size=n)


def _min_count(test, mask, need, what):
    test.assertGreaterEqual(int(np.sum(mask)), need, "too few samples survived the filter for %s" % what)


# ======================================================================================
# transform.py
# ======================================================================================

class Rotations(unittest.TestCase):

    def test_every_constructor_returns_a_rotation(self):
        """Property 1: random_rotation, rot_exp of a random generator, rot_planes, rot_between, look_at's R
        and rot_interp all return R with R.T R == I and det R == +1, for n = 2..7."""
        rng = np.random.default_rng(101)
        worst = 0.0
        for n in DIMS:
            for _ in range(30):
                mats = [nd.random_rotation(n, rng), nd.rot_exp(_skew(rng, n, 2.0))]
                planes = [(i, j, rng.uniform(-360, 360)) for i, j in
                          (tuple(rng.choice(n, 2, replace=False)) for _ in range(5))]
                mats.append(nd.rot_planes(n, planes))
                mats.append(nd.rot_between(rng.normal(size=n), rng.normal(size=n)))
                mats.append(nd.look_at(rng.normal(size=n), rng.normal(size=n) + 3.0)[0])
                mats.append(nd.rot_interp(nd.random_rotation(n, rng), nd.random_rotation(n, rng), rng.uniform()))
                for R in mats:
                    worst = max(worst, _rot_err(R))
        self.assertLessEqual(_note("TOL_ROT", worst), TOL_ROT)

    def test_exp_log_round_trip_random(self):
        """Property 2: rot_exp(rot_log(R)) == R for 200 Haar-random rotations per n, and rot_log's result
        is EXACTLY skew (S + S.T == 0 bit for bit)."""
        rng = np.random.default_rng(102)
        worst = 0.0
        for n in DIMS:
            for _ in range(200):
                R = nd.random_rotation(n, rng)
                S = nd.rot_log(R)
                self.assertTrue(np.array_equal(S, -S.T), "rot_log result is not exactly skew")
                worst = max(worst, np.abs(nd.rot_exp(S) - R).max())
        self.assertLessEqual(_note("TOL_EXPLOG", worst), TOL_EXPLOG)

    def test_exp_log_round_trip_near_half_turns(self):
        """Property 2: rot_exp(rot_log(R)) == R for R = Q rot_planes(...) Q.T with plane angles at and next
        to 0, 120 (rot_log's cosh/sinh switch) and 180 degrees: one plane, every ordered pair of two planes
        (n >= 4), and a fixed sample of 150 triples (n >= 6)."""
        rng = np.random.default_rng(103)
        ang = [0.0, 1e-5, 60.0, 90.0, 119.99999999, 120.0, 120.00000001, 150.0, 179.9999999,
               179.99999999999, 180.0]
        planes = [(0, 1), (2, 3), (4, 5)]
        triples = list(itertools.product(ang, ang, ang))
        tri_idx = rng.choice(len(triples), 150, replace=False)
        worst, where = 0.0, None
        for n in DIMS:
            combos = [(a,) for a in ang]
            if n >= 4:
                combos += list(itertools.product(ang, ang))
            if n >= 6:
                combos += [triples[i] for i in tri_idx]
            for combo in combos:
                Q = nd.random_rotation(n, rng)
                R = Q @ nd.rot_planes(n, [(planes[k][0], planes[k][1], a) for k, a in enumerate(combo)]) @ Q.T
                S = nd.rot_log(R)
                self.assertTrue(np.array_equal(S, -S.T))
                e = np.abs(nd.rot_exp(S) - R).max()
                if e > worst:
                    worst, where = e, (n, combo)
        self.assertLessEqual(_note("TOL_EXPLOG", worst), TOL_EXPLOG, "worst at %r" % (where,))

    def test_log_exp_round_trip_below_pi(self):
        """Property 2: rot_log(rot_exp(S)) == S when every plane angle of S lies in [0, pi) (there the
        principal logarithm is unique)."""
        rng = np.random.default_rng(104)
        worst = 0.0
        for n in DIMS:
            for _ in range(200):
                Q = nd.random_rotation(n, rng)
                S = Q @ _block_generator(n, rng.uniform(0.0, np.pi, n // 2)) @ Q.T
                S = (S - S.T) / 2.0
                worst = max(worst, np.abs(nd.rot_log(nd.rot_exp(S)) - S).max())
        self.assertLessEqual(_note("TOL_LOGEXP", worst), TOL_LOGEXP)

    def test_axis_angle_vs_scipy(self):
        """Property 3: rot_axis_angle(k, a) == scipy Rotation.from_rotvec(a * unit(k)) on 1000 random 3D
        rotations: both are the right-handed turn by a about k."""
        rng = np.random.default_rng(105)
        worst = 0.0
        for _ in range(1000):
            k = rng.normal(size=3)
            a = rng.uniform(-np.pi, np.pi)
            ref = Rotation.from_rotvec(a * k / np.linalg.norm(k)).as_matrix()
            worst = max(worst, np.abs(nd.rot_axis_angle(k, a) - ref).max())
        self.assertLessEqual(_note("TOL_SCIPY_ROT", worst), TOL_SCIPY_ROT)

    def test_euler_vs_scipy(self):
        """Property 3: rot_euler(yaw, pitch, roll) == Rotation.from_euler("YXZ", [yaw, pitch, roll]).

        Why "YXZ" (uppercase = intrinsic, so the matrix is R_Y(yaw) R_X(pitch) R_Z(roll)): the docstring
        says R = yaw @ pitch @ roll, and
          yaw turns z toward x: R e_z = cos e_z + sin e_x, which is the right-handed turn about +y, R_Y;
          pitch turns y toward z: R e_y = cos e_y + sin e_z, the right-handed turn about +x, R_X;
          roll turns x toward y: R e_x = cos e_x + sin e_y, the right-handed turn about +z, R_Z.
        scipy's intrinsic sequence "YXZ" with angles (a, b, c) is exactly R_Y(a) R_X(b) R_Z(c)."""
        rng = np.random.default_rng(106)
        worst = 0.0
        for _ in range(1000):
            yaw, pitch, roll = rng.uniform(-180, 180, 3)
            ref = Rotation.from_euler("YXZ", [yaw, pitch, roll], degrees=True).as_matrix()
            worst = max(worst, np.abs(nd.rot_euler(yaw, pitch, roll) - ref).max())
        self.assertLessEqual(_note("TOL_SCIPY_ROT", worst), TOL_SCIPY_ROT)
        # and the docstring's worded example: a figure facing +z, yawed +90, faces +x
        self.assertTrue(np.allclose(nd.rot_euler(90, 0, 0) @ [0, 0, 1], [1, 0, 0], atol=1e-15))

    def test_exp_vs_scipy_expm(self):
        """Property 3: rot_exp(S) == scipy.linalg.expm(S) for random generators, n = 2..7."""
        rng = np.random.default_rng(107)
        worst = 0.0
        for n in DIMS:
            for _ in range(100):
                S = _skew(rng, n, 1.5)
                worst = max(worst, np.abs(nd.rot_exp(S) - scipy.linalg.expm(S)).max())
        self.assertLessEqual(_note("TOL_EXPM", worst), TOL_EXPM)

    def test_log_vs_scipy_logm(self):
        """Property 3: rot_log(R) == scipy.linalg.logm(R) when every plane angle is below 3 radians
        (both then return the principal logarithm)."""
        rng = np.random.default_rng(108)
        worst = 0.0
        for n in DIMS:
            for _ in range(60):
                Q = nd.random_rotation(n, rng)
                R = Q @ nd.rot_exp(_block_generator(n, rng.uniform(0.0, 3.0, n // 2))) @ Q.T
                ref = np.real(scipy.linalg.logm(R))
                worst = max(worst, np.abs(nd.rot_log(R) - ref).max())
        self.assertLessEqual(_note("TOL_LOGM", worst), TOL_LOGM)

    def test_between_interp_angles(self):
        """Property 7: rot_between(a, b) takes unit(a) to unit(b), also for exactly opposite a and b;
        rot_interp is R0 at t = 0 and R1 at t = 1, and at t = 0.5 its plane angles relative to R0 are half
        the full turn's; rot_angles returns the plane angles a rotation was built from."""
        rng = np.random.default_rng(109)
        w_between = w_ends = w_ang = 0.0
        for n in DIMS:
            for _ in range(50):
                a, b = rng.normal(size=n), rng.normal(size=n)
                ua, ub = a / np.linalg.norm(a), b / np.linalg.norm(b)
                w_between = max(w_between, np.abs(nd.rot_between(a, b) @ ua - ub).max(),
                                np.abs(nd.rot_between(a, -2.5 * a) @ ua + ua).max())
                Rr = nd.rot_between(a, -a)
                w_between = max(w_between, _rot_err(Rr))
                R0, R1 = nd.random_rotation(n, rng), nd.random_rotation(n, rng)
                w_ends = max(w_ends, np.abs(nd.rot_interp(R0, R1, 0.0) - R0).max(),
                             np.abs(nd.rot_interp(R0, R1, 1.0) - R1).max())
                full = nd.rot_angles(R0.T @ R1)
                half = nd.rot_angles(R0.T @ nd.rot_interp(R0, R1, 0.5))
                w_ang = max(w_ang, np.abs(half - full / 2.0).max())
                Q = nd.random_rotation(n, rng)
                put = np.sort(rng.uniform(0.0, np.pi, n // 2))[::-1]
                w_ang = max(w_ang, np.abs(nd.rot_angles(Q @ nd.rot_exp(_block_generator(n, put)) @ Q.T) - put).max())
        self.assertLessEqual(_note("TOL_BETWEEN", max(w_between, w_ends)), TOL_BETWEEN)
        self.assertLessEqual(_note("TOL_ANGLES", w_ang), TOL_ANGLES)


class Transforms(unittest.TestCase):

    def _random_transforms(self, rng, n, projective):
        T = nd.affine(rng.normal(size=(n, n)) + 3 * np.eye(n), rng.normal(size=n))
        if projective:
            T[-1, :-1] = rng.normal(size=n) * 0.2
        return T

    def test_compose_inverse_apply(self):
        """Property 4: compose is associative; inverse(compose(A, B)) == compose(inverse(B), inverse(A));
        apply(inverse(T), apply(T, X)) == X; affine and projective transforms, n = 2..7."""
        rng = np.random.default_rng(201)
        worst = 0.0
        for n in DIMS:
            for proj in (False, True):
                for _ in range(20):
                    A, B, C = (self._random_transforms(rng, n, proj) for _ in range(3))
                    L = nd.compose(nd.compose(A, B), C)
                    Rr = nd.compose(A, nd.compose(B, C))
                    worst = max(worst, np.abs(L - Rr).max() / np.abs(L).max())
                    I1 = nd.inverse(nd.compose(A, B))
                    I2 = nd.compose(nd.inverse(B), nd.inverse(A))
                    worst = max(worst, np.abs(I1 - I2).max() / np.abs(I1).max())
                    X = rng.normal(size=(50, n))
                    back = nd.apply(nd.inverse(A), nd.apply(A, X))
                    worst = max(worst, np.abs(back - X).max() / (1 + np.abs(X).max()))
        self.assertLessEqual(_note("TOL_AFFINE", worst), TOL_AFFINE)

    def test_similarity_order(self):
        """Property 4: similarity() applies the scale first, then the rotation, then the translation:
        (1, 0) scaled by 2 is (2, 0), turned 90 degrees is (0, 2), moved by (10, 0) is (10, 2). The other
        orders would give (10, 1)*2-type answers: (20, 2) or (0, 22) or (10, 2) only for this order."""
        T = nd.similarity(rotate=nd.rot_plane(2, 0, 1, np.pi / 2), translate=[10.0, 0.0], scale=2.0)
        self.assertTrue(np.allclose(nd.apply(T, [1.0, 0.0]), [10.0, 2.0], atol=1e-14, rtol=0))
        # the same point under T S R... orders (rotation before scale makes no difference for a uniform
        # scale, so also use a per-axis one): scale (2, 3) then turn: (1, 1) -> (2, 3) -> (-3, 2) -> (7, 2)
        T = nd.similarity(rotate=nd.rot_plane(2, 0, 1, np.pi / 2), translate=[10.0, 0.0], scale=[2.0, 3.0])
        self.assertTrue(np.allclose(nd.apply(T, [1.0, 1.0]), [7.0, 2.0], atol=1e-14, rtol=0))

    def test_projective_and_dimension_checks(self):
        """Property 4: a projective transform divides by w = T[-1] . (X, 1), and a point at w == 0 comes
        back as NaN (every coordinate), not as a huge number; apply() refuses points of the wrong
        dimension."""
        rng = np.random.default_rng(202)
        n = 3
        T = np.eye(4)
        T[:3, :3] = rng.normal(size=(3, 3))
        T[:3, 3] = rng.normal(size=3)
        T[3] = [1.0, 0.0, 0.0, -2.0]                  # w = x - 2
        X = np.array([[0.0, 1.0, 2.0], [2.0, 5.0, -1.0], [4.0, 0.0, 1.0]])
        out = nd.apply(T, X)
        w = X[:, 0] - 2.0
        with np.errstate(divide="ignore", invalid="ignore"):
            expect = (X @ T[:3, :3].T + T[:3, 3]) / w[:, None]
        self.assertTrue(np.all(np.isnan(out[1])), "w == 0 must give NaN")
        self.assertTrue(np.allclose(out[[0, 2]], expect[[0, 2]], rtol=1e-14, atol=0))
        with self.assertRaises(ValueError):
            nd.apply(T, np.zeros((5, n + 1)))
        with self.assertRaises(ValueError):
            nd.apply(nd.identity(4), np.zeros(3))


class CrossAndLookAt(unittest.TestCase):

    def test_cross_nd(self):
        """Property 5: cross_nd == np.cross for n = 3; for n = 2..7 the result is perpendicular to every
        input row, det([V; c]) == |c|^2 (so the orientation is the documented one), and |c|^2 == det(V V.T),
        the squared volume the rows span."""
        rng = np.random.default_rng(301)
        worst = 0.0
        for _ in range(200):
            V = rng.normal(size=(2, 3))
            c = nd.cross_nd(V)
            worst = max(worst, np.abs(c - np.cross(V[0], V[1])).max() / np.linalg.norm(c))
        for n in DIMS:
            for _ in range(100):
                V = rng.normal(size=(n - 1, n))
                c = nd.cross_nd(V)
                c2 = c @ c
                # errors are scaled by the Hadamard bound prod |v_i|^2 (the largest |c|^2 those rows could
                # have): a determinant is only accurate to rounding RELATIVE TO that bound, so dividing by
                # a small c2 itself would measure numpy's det of a near-degenerate V, not cross_nd
                had = np.prod(np.sum(V * V, axis=1))
                worst = max(worst, np.abs(V @ c).max() / (np.linalg.norm(c) * np.abs(V).max()),
                            abs(np.linalg.det(np.vstack([V, c])) - c2) / had,
                            abs(np.linalg.det(V @ V.T) - c2) / had)
                self.assertGreater(np.linalg.det(np.vstack([V, c])), 0.0)
        self.assertLessEqual(_note("TOL_CROSS", worst), TOL_CROSS)

    def test_look_at_axes(self):
        """Property 6: R @ unit(target - eye) is the last basis vector; the world `up` has no component on
        camera axis 0 and a negative one on axis 1 (picture y grows down); each given `extra` has none on
        axis 0 and a positive one on its own axis; n = 2..7."""
        rng = np.random.default_rng(302)
        worst = 0.0
        for n in DIMS:
            for _ in range(50):
                eye, target = rng.normal(size=n), rng.normal(size=n) * 3
                up = rng.normal(size=n) if n >= 3 else None
                extra = [rng.normal(size=n) for _ in range(n - 3)] if n >= 4 and rng.uniform() < 0.5 else None
                R, c = nd.look_at(eye, target, up=up, extra=extra)
                self.assertTrue(np.array_equal(c, eye))
                f = (target - eye) / np.linalg.norm(target - eye)
                e_last = np.eye(n)[-1]
                worst = max(worst, _rot_err(R), np.abs(R @ f - e_last).max())
                if n >= 3:
                    u = R @ (up / np.linalg.norm(up))
                    worst = max(worst, abs(u[0]))
                    self.assertLess(u[1], 0.0, "world up must point up the picture (camera axis 1 negative)")
                    for k, e in enumerate(extra or []):
                        v = R @ (e / np.linalg.norm(e))
                        worst = max(worst, abs(v[0]))
                        self.assertGreater(v[2 + k], 0.0)
        self.assertLessEqual(_note("TOL_LOOKAT", worst), TOL_LOOKAT)
        # 3D, the default up (+y): camera axis 1 (down) is -y
        R, _ = nd.look_at([0, 0, -5], [0, 0, 0])
        self.assertTrue(np.allclose(R[1], [0, -1, 0], atol=1e-15))

    def test_look_at_refuses(self):
        """Property 6: eye == target and an `up` (or `extra`) along the directions already fixed raise
        ValueError rather than return a degenerate pose."""
        with self.assertRaises(ValueError):
            nd.look_at([1, 2, 3], [1, 2, 3])
        with self.assertRaises(ValueError):
            nd.look_at([0, 0, 0], [0, 5, 0], up=[0, 1, 0])
        with self.assertRaises(ValueError):
            nd.look_at([0, 0, 0], [0, 0, 5], up=[0, 0, -2])
        with self.assertRaises(ValueError):
            nd.look_at([0, 0, 0, 0], [0, 0, 0, 1], up=[0, 1, 0, 0], extra=[[0, 2, 0, 1]])
        with self.assertRaises(ValueError):
            nd.look_at([0, 0], [0, 0])
        # the default 4D/5D fallbacks complete the frame
        for n in (4, 5):
            R, _ = nd.look_at(np.zeros(n), np.eye(n)[-1])
            self.assertLessEqual(_rot_err(R), TOL_ROT)


# ======================================================================================
# lens.py
# ======================================================================================

class Lenses(unittest.TestCase):

    def test_registry_is_covered(self):
        """Every registered lens type appears in LENS_CASES, so 'every lens' below means every lens."""
        self.assertEqual({nd.make_lens(s).name for _, s in LENS_CASES}, set(ln.LENSES))

    def test_jacobian_homogeneity_roundtrip(self):
        """Property 8, for every central lens and n from its min_dim to 6: jacobian == central differences
        of project (directions EDGE_MARGIN inside the domain, |p| < P_MAX); jacobian(Y) @ Y == 0;
        project(s Y) == project(Y) for s > 0; project(unproject(p)) == p; unproject is unit length."""
        rng = np.random.default_rng(401)
        w_fd = w_jy = w_h = w_rt = w_u = 0.0
        for label, spec in CENTRAL:
            lens = nd.make_lens(spec)
            for n in _lens_dims(lens):
                Y = _sphere(rng, 400, n)
                Y[0] = np.eye(n)[-1]                        # also the optical axis itself
                keep = _interior(lens, Y)
                _min_count(self, keep, 100, "%s n=%d" % (label, n))
                Y = Y[keep] * rng.uniform(0.5, 2.0, (int(keep.sum()), 1))
                J = lens.jacobian(Y)
                Jn = np.abs(J).max(axis=(1, 2))
                Jfd = _fd(lens.project, Y, 1e-6)
                w_fd = max(w_fd, (np.abs(J - Jfd).max(axis=(1, 2)) / Jn).max())
                w_jy = max(w_jy, (np.abs(np.einsum("...ij,...j->...i", J, Y)).max(axis=1) / Jn).max())
                p = lens.project(Y)
                s = rng.uniform(0.01, 100.0, (len(Y), 1))
                w_h = max(w_h, (np.abs(lens.project(s * Y) - p).max(axis=1) / (1 + np.abs(p).max(axis=1))).max())
                U = lens.unproject(p)
                w_u = max(w_u, np.abs(np.linalg.norm(U, axis=1) - 1.0).max())
                w_rt = max(w_rt, np.abs(lens.project(U) - p).max())
        self.assertLessEqual(_note("TOL_FD", w_fd), TOL_FD)
        self.assertLessEqual(_note("TOL_JY", w_jy), TOL_JY)
        self.assertLessEqual(_note("TOL_HOMOG", w_h), TOL_HOMOG)
        self.assertLessEqual(_note("TOL_ROUNDTRIP", w_rt), TOL_ROUNDTRIP)
        self.assertLessEqual(_note("TOL_UNIT", w_u), TOL_UNIT)

    def test_parallel_lens(self):
        """Property 8 for the one non-central lens: its jacobian equals central differences (with and
        without a shear and with k < n - 1), unproject refuses (there is no eye), and project is LINEAR
        in Y (degree 1), not homogeneous of degree 0: the module docstring's "every lens is homogeneous of
        degree 0" holds for the central lenses only."""
        rng = np.random.default_rng(402)
        worst = 0.0
        for n in range(2, 7):
            for lens in (nd.make_lens("orthographic"), nd.make_lens({"type": "orthographic", "shear": list(rng.normal(size=n - 1))}),
                         nd.make_lens({"type": "orthographic", "k": max(1, n - 2)})):
                Y = rng.normal(size=(50, n))
                J = lens.jacobian(Y)
                worst = max(worst, np.abs(J - _fd(lens.project, Y, 1e-6)).max() / np.abs(J).max())
                self.assertTrue(np.allclose(lens.project(3.0 * Y), 3.0 * lens.project(Y), rtol=1e-14, atol=1e-14))
                with self.assertRaises(ValueError):
                    lens.unproject(np.zeros(lens.dim_out(n)))
        self.assertLessEqual(_note("TOL_FD", worst), TOL_FD)

    def test_outside_the_domain(self):
        """Property 9: straight behind gives NaN / not valid for every azimuthal lens; at or behind 90 degrees
        for the gnomonic lens; the exact back half-plane (Y[0] == 0, Y[-1] < 0) for the cylindrical,
        equirectangular, mercator and panini(d >= 1) panoramas; max_theta cuts the field; and on random
        directions project's NaNs agree with valid() for every lens."""
        rng = np.random.default_rng(403)
        for label, spec in AZIMUTHAL:
            lens = nd.make_lens(spec)
            for n in _lens_dims(lens):
                back = -np.eye(n)[-1] * rng.uniform(0.1, 10.0)
                self.assertTrue(np.all(np.isnan(lens.project(back))), label)
                self.assertFalse(bool(lens.valid(back)), label)
        g = nd.make_lens("gnomonic")
        for n in range(2, 7):
            Y = _sphere(rng, 200, n)
            Y[:100, -1] = 0.0
            Y[100:, -1] = -np.abs(Y[100:, -1])
            self.assertTrue(np.all(np.isnan(g.project(Y))))
            self.assertFalse(np.any(g.valid(Y)))
        for spec in ("cylindrical", "equirectangular", "mercator", {"type": "panini", "d": 1.0},
                     {"type": "panini", "d": 2.5}):
            lens = nd.make_lens(spec)
            for n in range(3, 7):
                Y = rng.normal(size=(100, n))
                Y[:, 0] = 0.0
                Y[:, -1] = -np.abs(Y[:, -1]) - 0.01
                Y[:50, 0] = -0.0                            # both signs of zero lie on the cut
                self.assertTrue(np.all(np.isnan(lens.project(Y))), lens.name)
                self.assertFalse(np.any(lens.valid(Y)), lens.name)
        # panini(d < 1) reaches only |pan| < arccos(-d)
        p4 = nd.make_lens({"type": "panini", "d": 0.4})
        lim = np.arccos(-0.4)
        Y = np.array([[np.sin(lim + 0.01), 0.3, np.cos(lim + 0.01)], [np.sin(lim - 0.01), 0.3, np.cos(lim - 0.01)]])
        self.assertEqual(p4.valid(Y).tolist(), [False, True])
        # max_theta cuts every azimuthal lens at that angle
        for label, spec in AZIMUTHAL:
            base = nd.make_lens(spec)
            cut = min(1.0, base.theta_limit * 0.9)
            lens = type(base)(**dict(base.params(), max_theta=cut))
            for n in _lens_dims(lens):
                e = np.eye(n)
                Y = np.array([np.sin(cut - 1e-6) * e[0] + np.cos(cut - 1e-6) * e[-1],
                              np.sin(cut + 1e-6) * e[0] + np.cos(cut + 1e-6) * e[-1]])
                self.assertEqual(lens.valid(Y).tolist(), [True, False], label)
                p = lens.project(Y)
                self.assertTrue(np.all(np.isfinite(p[0])) and np.all(np.isnan(p[1])), label)
        # everywhere: NaN exactly where not valid
        for label, spec in CENTRAL:
            lens = nd.make_lens(spec)
            for n in _lens_dims(lens):
                Y = _sphere(rng, 500, n)
                bad = np.any(np.isnan(lens.project(Y)), axis=1)
                self.assertTrue(np.array_equal(bad, ~lens.valid(Y)), "%s n=%d" % (label, n))

    def test_known_values(self):
        """Property 10, in 3D at f = 1: gnomonic is Y[:2] / Y[2]; the equidistant radius is the angle from
        the axis; at 90 degrees off-axis the radius is 2 (stereographic), pi/2 (equidistant), sqrt(2)
        (equisolid), 1 (sine); ucm(0) == gnomonic, ucm(1) == stereographic and panini(0) == gnomonic on
        their shared domain; cylindrical is (pan angle, height / horizontal distance)."""
        rng = np.random.default_rng(404)
        L = nd.make_lens
        Y = _sphere(rng, 2000, 3)
        front = Y[Y[:, 2] > 0.05]
        _min_count(self, np.ones(len(front)), 800, "front directions")
        worst = 0.0

        def rel(a, b):
            return (np.abs(a - b).max(axis=-1) / (1 + np.abs(b).max(axis=-1))).max()

        worst = max(worst, rel(L("gnomonic").project(front), front[:, :2] / front[:, 2:]))
        live = Y[Y[:, 2] > -0.95]
        theta = np.arctan2(np.linalg.norm(live[:, :2], axis=1), live[:, 2])
        worst = max(worst, np.abs(np.linalg.norm(L("equidistant").project(live), axis=1) - theta).max())
        side = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [np.sqrt(0.5), -np.sqrt(0.5), 0.0]])
        for name, r in (("stereographic", 2.0), ("equidistant", np.pi / 2), ("equisolid", np.sqrt(2.0)), ("sine", 1.0)):
            worst = max(worst, np.abs(np.linalg.norm(L(name).project(side), axis=1) - r).max())
        worst = max(worst, rel(L({"type": "ucm", "xi": 0.0}).project(front), L("gnomonic").project(front)),
                    rel(L({"type": "ucm", "xi": 1.0}).project(live), L("stereographic").project(live)),
                    rel(L({"type": "panini", "d": 0.0}).project(front), L("gnomonic").project(front)))
        cyl = L("cylindrical").project(live)
        expect = np.stack([np.arctan2(live[:, 0], live[:, 2]), live[:, 1] / np.hypot(live[:, 0], live[:, 2])], axis=1)
        worst = max(worst, rel(cyl, expect))
        self.assertLessEqual(_note("TOL_KNOWN", worst), TOL_KNOWN)

    def _restricted(self, lens, Y):
        """The Jacobian at unit Y restricted to the tangent plane of the unit sphere: (n-1) x (n-1)."""
        out = []
        J = lens.jacobian(Y)
        for y, j in zip(Y, J):
            T = np.linalg.svd(y[None, :])[2][1:].T     # orthonormal basis of y's tangent plane
            out.append(j @ T)
        return np.array(out)

    def test_conformal_and_equal_area(self):
        """Property 11: stereographic (n = 3..6) and mercator (n = 3) are conformal: the restricted
        Jacobian's singular values are equal; equidistant, the control, is not (away from the axis).
        Equisolid keeps area: |det| of the restricted Jacobian is 1 (n = 3); stereographic, the control,
        does not."""
        rng = np.random.default_rng(405)
        worst_c = worst_a = 0.0
        for spec, dims in (("stereographic", range(3, 7)), ("mercator", [3])):
            lens = nd.make_lens(spec)
            for n in dims:
                Y = _sphere(rng, 400, n)
                Y = Y[_interior(lens, Y)]
                _min_count(self, np.ones(len(Y)), 100, spec)
                sv = np.linalg.svd(self._restricted(lens, Y), compute_uv=False)
                worst_c = max(worst_c, (sv[:, 0] / sv[:, -1] - 1.0).max())
        self.assertLessEqual(_note("TOL_CONFORMAL", worst_c), TOL_CONFORMAL)
        eqd = nd.make_lens("equidistant")
        Y = _sphere(rng, 400, 3)
        th = np.arctan2(np.linalg.norm(Y[:, :2], axis=1), Y[:, 2])
        Y = Y[(th > 0.5) & (th < 2.5)]
        _min_count(self, np.ones(len(Y)), 100, "equidistant control")
        sv = np.linalg.svd(self._restricted(eqd, Y), compute_uv=False)
        self.assertGreater((sv[:, 0] / sv[:, -1] - 1.0).min(), 0.04, "equidistant must NOT be conformal")
        eqs, ster = nd.make_lens("equisolid"), nd.make_lens("stereographic")
        Y = _sphere(rng, 400, 3)
        Y = Y[_interior(eqs, Y)]
        _min_count(self, np.ones(len(Y)), 100, "equisolid")
        worst_a = np.abs(np.abs(np.linalg.det(self._restricted(eqs, Y))) - 1.0).max()
        self.assertLessEqual(_note("TOL_AREA", worst_a), TOL_AREA)
        th = np.arctan2(np.linalg.norm(Y[:, :2], axis=1), Y[:, 2])
        Ys = Y[th > 0.5]
        self.assertGreater((np.abs(np.linalg.det(self._restricted(ster, Ys))) - 1.0).min(), 0.1,
                           "stereographic must NOT keep area")

    def test_make_lens(self):
        """Property 12: every alias resolves to its lens; an unknown name raises ValueError naming every
        lens; max_theta_deg is read in degrees; a lens's spec() dict makes the same lens again."""
        for alias, name in ln.ALIASES.items():
            self.assertIsInstance(nd.make_lens(alias), ln.LENSES[name])
            self.assertIsInstance(nd.make_lens(alias.upper()), ln.LENSES[name])
        with self.assertRaises(ValueError) as ctx:
            nd.make_lens("no-such-lens")
        for name in ln.LENSES:
            self.assertIn(name, str(ctx.exception))
        self.assertAlmostEqual(nd.make_lens("fisheye", max_theta_deg=90).max_theta, np.pi / 2, places=15)
        self.assertAlmostEqual(nd.make_lens({"type": "stereographic", "max_theta_deg": 150}).max_theta,
                               np.deg2rad(150.0), places=15)
        with self.assertRaises(ValueError):
            nd.make_lens("gnomonic", max_theta_deg=120)        # beyond the pinhole's reach
        specs = [s for _, s in LENS_CASES] + [{"type": "equidistant", "max_theta": 2.0},
                                              {"type": "ucm", "xi": 0.3, "max_theta": 1.5},
                                              {"type": "orthographic", "k": 2, "shear": [0.5, 0.25]}]
        for spec in specs:
            lens = nd.make_lens(spec)
            again = nd.make_lens(lens.spec())
            self.assertIs(type(again), type(lens))
            self.assertEqual(again.spec(), lens.spec())
        self.assertIs(nd.make_lens(nd.make_lens("sine")).name, "sine")


# ======================================================================================
# camera.py
# ======================================================================================

def _points_in_view(rng, cam, count, near=0.5, far=8.0, interior=True):
    """World points the camera shows, at distances in [near, far] from the eye."""
    n = cam.dim
    Y = _sphere(rng, count * 40, n)
    keep = _interior(cam.lens, Y) if (interior and cam.central) else cam.lens.valid(Y)
    Y = Y[keep][:count] * rng.uniform(near, far, (min(count, int(keep.sum())), 1))
    return Y @ cam.R + cam.c


class Cameras(unittest.TestCase):

    def test_gnomonic_is_the_textbook_matrix(self):
        """Property 13: a gnomonic Camera is x = K [R | -R c] X with K = [[f, 0, cx], [0, f, cy], [0, 0, 1]],
        on 1000 random cameras with points in front."""
        rng = np.random.default_rng(501)
        worst = 0.0
        for _ in range(1000):
            R, c = _random_pose(rng, 3)
            f = rng.uniform(100, 2000)
            cx, cy = rng.uniform(0, 1000, 2)
            cam = nd.Camera(R=R, c=c, lens="gnomonic", f=f, center=(cx, cy))
            Y = rng.normal(size=(5, 3))
            Y[:, 2] = np.abs(Y[:, 2]) + 0.2
            X = Y @ R + c
            K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
            P = K @ np.hstack([R, (-R @ c)[:, None]])
            h = np.hstack([X, np.ones((5, 1))]) @ P.T
            worst = max(worst, np.abs(cam.project(X) - h[:, :2] / h[:, 2:]).max())
        self.assertLessEqual(_note("TOL_TEXTBOOK_PX", worst), TOL_TEXTBOOK_PX)

    def test_vanishing_points(self):
        """Property 14: vanishing(d) is the limit of project(X + s d) (s = 1e8) for every central lens;
        under a parallel camera it is NaN; a pinhole never shows both ends of a direction, while an
        equidistant and a stereographic camera show both ends of at least 99% of random directions."""
        rng = np.random.default_rng(502)
        worst = 0.0
        for label, spec in CENTRAL:
            lens = nd.make_lens(spec)
            for n in _lens_dims(lens):
                R, c = _random_pose(rng, n)
                cam = nd.Camera(R=R, c=c, lens=lens, f=300.0, center=np.full(n - 1, 50.0))
                Yd = _sphere(rng, 300, n)
                Yd = Yd[_interior(lens, Yd)]
                _min_count(self, np.ones(len(Yd)), 50, label)
                d = Yd @ R
                X = c + rng.normal(size=d.shape)
                v = cam.vanishing(d)
                lim = cam.project(X + 1e8 * d)
                worst = max(worst, (np.abs(v - lim).max(axis=1) / (300.0 * (1 + np.abs(v - 50.0).max(axis=1) / 300.0))).max())
        self.assertLessEqual(_note("TOL_VANISH", worst), TOL_VANISH)
        ortho = nd.Camera(R=nd.random_rotation(3, rng), c=[1, 2, 3], lens="orthographic", f=2.0)
        self.assertTrue(np.all(np.isnan(ortho.vanishing(rng.normal(size=(20, 3))))))
        d = _sphere(rng, 500, 3)
        R, c = _random_pose(rng, 3)
        pin = nd.Camera(R=R, c=c, lens="gnomonic", f=500)
        vp = pin.vanishing_pair(d)
        both = np.all(np.isfinite(vp["+"]), axis=1) & np.all(np.isfinite(vp["-"]), axis=1)
        self.assertFalse(np.any(both))
        self.assertGreater(int(np.sum(np.all(np.isfinite(vp["+"]), axis=1) | np.all(np.isfinite(vp["-"]), axis=1))), 490)
        for name in ("equidistant", "stereographic"):
            vp = nd.Camera(R=R, c=c, lens=name, f=500).vanishing_pair(d)
            both = np.all(np.isfinite(vp["+"]), axis=1) & np.all(np.isfinite(vp["-"]), axis=1)
            self.assertGreaterEqual(both.mean(), 0.99, name)

    def _five_points(self, lens):
        cam = nd.Camera.look_at([0, 0, 0], [0, 0, 1], up=[0, 1, 0], lens=lens, f=100.0, center=(0.0, 0.0))
        E = np.eye(3)
        return {k: cam.vanishing(v) for k, v in
                (("+x", E[0]), ("-x", -E[0]), ("+y", E[1]), ("-y", -E[1]), ("+z", E[2]), ("-z", -E[2]))}

    def _five_point_error(self, lens):
        """Worst pixel error against the five-point picture. R's rows are (right, down, forward) with
        det R = +1, so right = down x forward = (-y) x (+z) = -x: looking along +z with up +y, world +x is
        on the picture's LEFT. Hence +x lands at (-f pi/2, 0), -x at (+f pi/2, 0), +y at (0, -f pi/2)
        (up the picture: picture y grows down) and -y at (0, +f pi/2)."""
        a = 100.0 * np.pi / 2.0
        expect = {"+x": [-a, 0.0], "-x": [a, 0.0], "+y": [0.0, -a], "-y": [0.0, a], "+z": [0.0, 0.0]}
        got = self._five_points(lens)
        err = max(np.abs(np.asarray(got[k]) - v).max() if np.all(np.isfinite(got[k])) else np.inf
                  for k, v in expect.items())
        return err, got

    def test_five_point_perspective(self):
        """Property 15: an equidistant camera at the origin looking along +z (up +y, f = 100, centre 0)
        shows the vanishing points of +x, -x, +y, -y at distance 100 pi / 2 on the picture's axes
        (+x at (-157.08, 0), -x at (+157.08, 0), +y at (0, -157.08), -y at (0, +157.08)), +z at the centre,
        and not -z. The gnomonic control fails the same assertions (it shows only +z)."""
        err, got = self._five_point_error("equidistant")
        self.assertLessEqual(_note("TOL_PX_EXACT", err), TOL_PX_EXACT)
        self.assertTrue(np.all(np.isnan(got["-z"])))
        err_g, got_g = self._five_point_error("gnomonic")
        self.assertGreater(err_g, 1.0, "the gnomonic control must fail the five-point check")
        shown = [k for k, v in got_g.items() if np.all(np.isfinite(v))]
        self.assertEqual(shown, ["+z"])

    def test_lines(self):
        """Property 16: a gnomonic camera maps a segment in front of it onto a straight line; a
        stereographic camera onto one circle (circle through three of its points, the rest on it); the
        equidistant camera, the control, misses that circle by a clear margin on a long edge."""
        rng = np.random.default_rng(503)
        w_line = w_circ = 0.0
        t = np.linspace(0.0, 1.0, 300)
        for _ in range(30):
            R, c = _random_pose(rng, 3)
            gn = nd.Camera(R=R, c=c, lens="gnomonic", f=500, center=(400, 300))
            a, b = _points_in_view(rng, gn, 2, near=1.0, far=6.0)
            Q = gn.project(a + t[:, None] * (b - a))
            d = (Q[-1] - Q[0]) / np.linalg.norm(Q[-1] - Q[0])
            off = (Q - Q[0]) @ np.array([-d[1], d[0]])
            w_line = max(w_line, np.abs(off).max())
        self.assertLessEqual(_note("TOL_LINE_PX", w_line), TOL_LINE_PX)

        def circle_miss(cam, a, b):
            Q = cam.project(a + t[:, None] * (b - a))
            Q = Q[np.all(np.isfinite(Q), axis=1)]
            p1, p2, p3 = Q[0], Q[len(Q) // 2], Q[-1]
            M = 2.0 * np.array([p2 - p1, p3 - p1])
            ctr = np.linalg.solve(M, [p2 @ p2 - p1 @ p1, p3 @ p3 - p1 @ p1])
            r = np.linalg.norm(p1 - ctr)
            return np.abs(np.linalg.norm(Q - ctr, axis=1) - r).max()

        for _ in range(30):
            R, c = _random_pose(rng, 3)
            st = nd.Camera(R=R, c=c, lens="stereographic", f=300, center=(400, 300))
            a, b = _points_in_view(rng, st, 2, near=1.0, far=6.0)
            w_circ = max(w_circ, circle_miss(st, a, b))
        self.assertLessEqual(_note("TOL_CIRCLE_PX", w_circ), TOL_CIRCLE_PX)
        # control: a long edge passing beside the eye, through a wide angle
        a, b = np.array([-6.0, 1.0, 1.0]), np.array([6.0, 1.0, 1.0])
        eq = nd.Camera.look_at([0, 0, 0], [0, 0, 1], lens="equidistant", f=300)
        st = nd.Camera.look_at([0, 0, 0], [0, 0, 1], lens="stereographic", f=300)
        self.assertLessEqual(circle_miss(st, a, b), TOL_CIRCLE_PX)
        self.assertGreater(circle_miss(eq, a, b), 1.0, "equidistant must NOT map the line onto a circle")

    def test_camera_jacobian_unproject_depth_view(self):
        """Property 17: Camera.jacobian equals central differences (central and parallel cameras);
        unproject(project(X)) is a ray through X; depth is |X - c| (central) or the forward coordinate
        (orthographic); view()'s valid mask is exactly where project is not NaN."""
        rng = np.random.default_rng(504)
        w_fd = w_ray = w_depth = 0.0
        cases = CENTRAL + [("orthographic", "orthographic"),
                           ("oblique", {"type": "orthographic", "shear": [0.4, -0.2]})]
        for label, spec in cases:
            lens = nd.make_lens(spec)
            for n in (3, 4):
                if label == "oblique" and n != 3:
                    continue
                R, c = _random_pose(rng, n)
                cam = nd.Camera(R=R, c=c, lens=lens, f=250.0, center=np.full(n - 1, 10.0))
                if cam.central:
                    X = _points_in_view(rng, cam, 60)
                else:
                    X = rng.normal(size=(60, n)) * 3 + c
                _min_count(self, np.ones(len(X)), 50, label)
                J = cam.jacobian(X)
                Jfd = _fd(cam.project, X, 1e-6)
                w_fd = max(w_fd, (np.abs(J - Jfd).max(axis=(1, 2)) / np.abs(J).max(axis=(1, 2))).max())
                o, u = cam.unproject(cam.project(X))
                r = X - o
                along = np.einsum("ij,ij->i", r, u)
                w_ray = max(w_ray, np.linalg.norm(r - along[:, None] * u, axis=1).max())
                self.assertTrue(np.allclose(np.linalg.norm(u, axis=1), 1.0, atol=1e-12))
                if cam.central:
                    self.assertTrue(np.all(along > 0), "%s: the ray must point toward X" % label)
                    ref = np.linalg.norm(X - c, axis=1)
                else:
                    ref = (X - c) @ R[-1]
                w_depth = max(w_depth, (np.abs(cam.depth(X) - ref) / np.abs(ref)).max())
                Z = rng.normal(size=(400, n)) * 5 + c
                v = cam.view(Z)
                self.assertTrue(np.array_equal(v["valid"], ~np.any(np.isnan(cam.project(Z)), axis=1)), label)
                self.assertTrue(np.array_equal(v["inside"], v["valid"]))      # no size: inside == valid
        self.assertLessEqual(_note("TOL_FD", w_fd), TOL_FD)
        self.assertLessEqual(_note("TOL_RAY", w_ray), TOL_RAY)
        self.assertLessEqual(_note("TOL_DEPTH", w_depth), TOL_DEPTH)

    def test_size_and_fov(self):
        """Property 17: `size` puts the principal point at the middle and view()["inside"] is valid and
        within [0, size]; fov_for_focal inverts focal_for_fov for each azimuthal lens."""
        rng = np.random.default_rng(505)
        cam = nd.Camera.look_at([0, 0, -5], [0, 0, 0], lens="stereographic", f=400, size=(832, 1216))
        self.assertTrue(np.array_equal(cam.center, [416.0, 608.0]))
        X = rng.normal(size=(3000, 3)) * 4
        v = cam.view(X)
        with np.errstate(invalid="ignore"):
            box = np.all((v["px"] >= 0) & (v["px"] <= [832, 1216]), axis=1)
        self.assertTrue(np.array_equal(v["inside"], v["valid"] & box))
        self.assertTrue(0 < v["inside"].sum() < v["valid"].sum())
        worst = 0.0
        for label, spec in AZIMUTHAL:
            lens = nd.make_lens(spec)
            reach = np.rad2deg(2 * lens.theta_limit)
            for fov in (10.0, 60.0, 120.0, 170.0, 250.0, 330.0):
                if fov >= reach - 1.0:
                    continue
                f = nd.focal_for_fov(lens, fov, 1000.0)
                worst = max(worst, abs(nd.fov_for_focal(lens, f, 1000.0) - fov))
                fc = nd.Camera(n=3, lens=lens, fov=fov, size=(1000, 800))
                self.assertAlmostEqual(fc.f, f, places=9)
        self.assertLessEqual(_note("TOL_FOV_DEG", worst), TOL_FOV_DEG)


class Chains(unittest.TestCase):

    def _cams(self, lens4="gnomonic", lens3="gnomonic"):
        c4 = nd.Camera.look_at([0.3, -0.2, 0.1, -4.0], [0, 0, 0, 0], lens=lens4, f=1.0, id="c4")
        c3 = nd.Camera.look_at([0.4, 0.3, -1.5], [0, 0, 0], lens=lens3, f=600.0, size=(800, 600), id="c3")
        return c4, c3

    def test_chain(self):
        """Property 18: Chain([c4, c3]).project == c3.project(c4.project) exactly; the chain's jacobian
        equals central differences; a dimension mismatch raises; all 16 tesseract vertices project to
        finite points; chain.vanishing(d) is the limit of project(X + s d), also through a parallel
        first camera."""
        rng = np.random.default_rng(601)
        c4, c3 = self._cams()
        ch = nd.Chain([c4, c3])
        X = rng.normal(size=(200, 4)) * 0.4
        self.assertTrue(np.array_equal(ch.project(X), c3.project(c4.project(X))))
        J = ch.jacobian(X)
        Jfd = _fd(ch.project, X, 1e-6)
        w_fd = (np.abs(J - Jfd).max(axis=(1, 2)) / np.abs(J).max(axis=(1, 2))).max()
        self.assertLessEqual(_note("TOL_FD", w_fd), TOL_FD)
        with self.assertRaises(ValueError):
            nd.Chain([c3, c4])
        V = np.array(list(itertools.product([-0.5, 0.5], repeat=4)))
        self.assertEqual(V.shape, (16, 4))
        self.assertTrue(np.all(np.isfinite(ch.project(V))))
        w = 0.0
        for chain in (ch, nd.Chain([c4, c3.with_(lens="equidistant", f=300.0)]),
                      nd.Chain([nd.Camera(R=nd.random_rotation(4, rng), c=np.zeros(4), lens="orthographic", f=1.0), c3])):
            d = _sphere(rng, 400, 4)
            v = chain.vanishing(d)
            # the limit s = 1e8 converges like |X| / (s * forward component): keep the direction inside the
            # first CENTRAL camera's view by EDGE_MARGIN / P_MAX, as the single-camera test does
            first, dd = None, d
            for cam in chain.cameras:
                if cam.central:
                    first = cam
                    break
                dd = cam.lens.project(dd @ cam.R.T) @ cam.A.T
            ok = np.all(np.isfinite(v), axis=1) & _interior(first.lens, dd @ first.R.T)
            _min_count(self, ok, 50, repr(chain))
            lim = chain.project(rng.normal(size=(int(ok.sum()), 4)) * 0.3 + 1e8 * d[ok])
            w = max(w, (np.abs(v[ok] - lim).max(axis=1) / (600.0 + np.abs(v[ok]).max(axis=1))).max())
        self.assertLessEqual(_note("TOL_VANISH", w), TOL_VANISH)


# ---------- polylines ----------

def _coverage(cam, A, B, pieces, rmax, samples=20000):
    """For each edge: the largest distance from a valid dense sample of its picture (within rmax of the
    picture centre) to the nearest returned stroke. Strokes are clipped to a box of half-width 1.5 rmax
    and cut into collinear sub-strokes of at most 1 px (which changes no distance), then searched by
    their midpoints with a k-d tree. The result is an UPPER bound on the true distance."""
    worst, counted = 0.0, 0
    t = np.linspace(0.0, 1.0, samples)
    lo, hi = cam.center - 1.5 * rmax, cam.center + 1.5 * rmax
    for i in range(len(A)):
        v = cam.view(A[i] + t[:, None] * (B[i] - A[i]))
        P = v["px"][v["valid"]]
        P = P[np.linalg.norm(P - cam.center, axis=1) < rmax]
        counted += len(P)
        if not len(P):
            continue
        if not pieces[i]:
            return np.inf, counted
        S0 = np.concatenate([p[:-1] for p in pieces[i]])
        S1 = np.concatenate([p[1:] for p in pieces[i]])
        d = S1 - S0
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (lo - S0) / d, (hi - S0) / d
            tin = np.where(d != 0, np.minimum(t1, t2), np.where((S0 >= lo) & (S0 <= hi), -np.inf, np.inf)).max(axis=1)
            tout = np.where(d != 0, np.maximum(t1, t2), np.where((S0 >= lo) & (S0 <= hi), np.inf, -np.inf)).min(axis=1)
        ta, tb = np.maximum(tin, 0.0), np.minimum(tout, 1.0)
        keep = ta <= tb
        a, b = S0[keep] + ta[keep, None] * d[keep], S0[keep] + tb[keep, None] * d[keep]
        if not len(a):
            return np.inf, counted
        k = np.maximum(1, np.ceil(np.linalg.norm(b - a, axis=1))).astype(int)
        idx = np.repeat(np.arange(len(a)), k)
        frac = np.concatenate([np.arange(m) for m in k]) / np.repeat(k, k)
        step = (b - a) / k[:, None]
        sa = a[idx] + frac[:, None] * (b - a)[idx]
        sb = sa + step[idx]
        tree = cKDTree((sa + sb) / 2.0)
        kk = min(8, len(sa))
        _, nb = tree.query(P, k=kk)
        nb = nb.reshape(len(P), kk)
        ea, eb = sa[nb], sb[nb]
        dd = eb - ea
        L2 = np.einsum("ijk,ijk->ij", dd, dd)
        L2 = np.where(L2 > 0, L2, 1.0)
        tt = np.clip(np.einsum("ijk,ijk->ij", P[:, None, :] - ea, dd) / L2, 0.0, 1.0)
        dist = np.linalg.norm(P[:, None, :] - (ea + tt[..., None] * dd), axis=-1).min(axis=1)
        worst = max(worst, dist.max())
    return worst, counted


def _random_edges(rng, m, lo=-3.0, hi=3.0, clear=0.5):
    """m random edges in the cube [lo, hi]^3 whose closest approach to the origin exceeds `clear`."""
    A, B = [], []
    while len(A) < m:
        a, b = rng.uniform(lo, hi, 3), rng.uniform(lo, hi, 3)
        d = b - a
        s = np.clip(-(a @ d) / (d @ d), 0.0, 1.0)
        if np.linalg.norm(a + s * d) > clear:
            A.append(a)
            B.append(b)
    return np.array(A), np.array(B)


POLY_LENSES = [("gnomonic", "gnomonic"), ("equidistant", "equidistant"), ("stereographic", "stereographic"),
               ("cylindrical", "cylindrical"), ("equirectangular", "equirectangular"),
               ("panini(1)", {"type": "panini", "d": 1.0}), ("ucm(0.8)", {"type": "ucm", "xi": 0.8})]


class Polylines(unittest.TestCase):

    def test_pieces_follow_the_curve(self):
        """Property 19: for random edges and each of gnomonic, equidistant, stereographic, cylindrical,
        equirectangular, panini(1) and ucm(0.8), every valid dense sample (20,000 per edge, within 20 focal
        lengths of the centre) lies within tol = 0.25 px of the returned strokes. Two scenes: the camera
        outside the edges' cube looking in, and (all but the pinhole) the camera inside it, so edges pass
        beside and behind it and leave the view part-way."""
        rng = np.random.default_rng(701)
        f = 200.0
        worst, where = 0.0, None
        for label, spec in POLY_LENSES:
            scenes = [([0.2, 0.1, -6.0], [0, 0, 0])]
            if label != "gnomonic":
                scenes.append(([0.0, 0.0, 0.0], [0.1, 0.05, 1.0]))
            for eye, target in scenes:
                cam = nd.Camera.look_at(eye, target, lens=spec, f=f, size=(800, 600))
                A, B = _random_edges(rng, 10)          # clear of the eye at the origin; the outside eye is far
                pieces, info = cam.polylines(A, B, tol=POLY_TOL)
                self.assertIsInstance(info["capped"], list)
                w, counted = _coverage(cam, A, B, pieces, rmax=20 * f)
                self.assertGreater(counted, 100000, "%s: too few dense samples in view" % label)
                if w > worst:
                    worst, where = w, (label, eye)
        self.assertLessEqual(_note("POLY_TOL", worst), POLY_TOL, "worst at %r" % (where,))

    def test_straight_and_split_cases(self):
        """Property 19: under gnomonic and orthographic cameras every piece is exactly 2 points; an edge
        passing behind an equirectangular camera comes back as 2 pieces (cut at the seam); an edge
        crossing a pinhole's eye plane is 1 piece with no NaN; an edge entirely behind a pinhole is no
        pieces."""
        rng = np.random.default_rng(702)
        A = rng.uniform(-2, 2, (30, 3))
        B = rng.uniform(-2, 2, (30, 3))
        for spec in ("gnomonic", "orthographic"):
            cam = nd.Camera.look_at([0.1, 0.2, -6], [0, 0, 0], lens=spec, f=300)
            pieces, info = cam.polylines(A, B)
            self.assertIsInstance(info["capped"], list)
            self.assertEqual(sum(len(p) for p in pieces), 30, spec)
            for ps in pieces:
                for p in ps:
                    self.assertEqual(p.shape, (2, 2), spec)
        eq = nd.Camera.look_at([0, 0, 0], [0, 0, 1], lens="equirectangular", f=300)
        ps = eq.polyline([-1.0, 0.3, -2.0], [1.2, -0.2, -2.5])
        self.assertEqual(len(ps), 2)
        pin = nd.Camera.look_at([0, 0, 0], [0, 0, 1], lens="gnomonic", f=300)
        ps = pin.polyline([0.2, 0.1, 2.0], [0.3, -0.1, -2.0])
        self.assertEqual(len(ps), 1)
        self.assertTrue(np.all(np.isfinite(ps[0])))
        self.assertEqual(pin.polyline([0.2, 0.1, -2.0], [0.3, -0.1, -3.0]), [])


class Speed(unittest.TestCase):

    def test_project_speed(self):
        """Property 20: 10,000 points through Camera.project, p95 over 200 runs: gnomonic must stay under
        5 ms (a loose gate; the measured numbers are printed for the report), equidistant printed only."""
        rng = np.random.default_rng(801)
        X = rng.normal(size=(10000, 3)) + [0, 0, 6]
        out = {}
        for name in ("gnomonic", "equidistant"):
            cam = nd.Camera.look_at([0, 0, 0], [0, 0, 1], lens=name, f=500, size=(800, 600))
            cam.project(X)
            runs = []
            for _ in range(200):
                t0 = time.perf_counter()
                cam.project(X)
                runs.append(time.perf_counter() - t0)
            out[name] = (np.median(runs), np.percentile(runs, 95))
            print("\n  speed %-12s 10k points: median %.3f ms, p95 %.3f ms"
                  % (name, out[name][0] * 1e3, out[name][1] * 1e3), end="")
        self.assertLess(out["gnomonic"][1], SPEED_P95_S)


# ======================================================================================
# kernel findings: two properties the kernel MISSED when this file was first run against it.
# Both were fixed; the tests stay as the regression checks for them.
# ======================================================================================

class KernelFindings(unittest.TestCase):

    def test_panini_fold(self):
        """lens.py:452: Panini(d > 1) keeps pan_limit = pi, but its pan map F(pan) = (d+1) sin / (d + cos)
        turns back at cos(pan) = -1/d (113.58 degrees for d = 2.5). Pans past the fold are valid() yet land
        on the picture points of pans before it, so the camera ray of their picture point misses them.
        Contract: a direction the lens cannot show faithfully is invalid (NaN), never a wrong number."""
        lens = nd.make_lens({"type": "panini", "d": 2.5})
        lam = np.deg2rad(160.0)
        Y = np.array([np.sin(lam), 0.2, np.cos(lam)])
        self.assertFalse(bool(lens.valid(Y)), "a pan past the fold must be outside the lens's view")
        self.assertTrue(np.all(np.isnan(lens.project(Y))))
        inside = np.array([np.sin(np.deg2rad(100.0)), 0.2, np.cos(np.deg2rad(100.0))])     # before the fold
        self.assertTrue(bool(lens.valid(inside)))
        U = lens.unproject(lens.project(inside))
        self.assertLessEqual(np.abs(U - inside / np.linalg.norm(inside)).max(), TOL_ROUNDTRIP)   # was 1.58 past the fold

    def test_rot_between_nearly_opposite(self):
        """transform.py:347-356: rot_between(a, b) = I + K + K^2 / (1 + c) loses precision as b nears -a:
        at a gap of 1e-5 rad from opposite the result is a rotation only to 2.6e-5 (and Camera() rejects
        poses worse than 1e-8); the half-turn branch starts only at 1 + c < 1e-12 (gap < 1.4e-6)."""
        worst = 0.0
        for gap in (1e-3, 1e-4, 1e-5):
            a = np.array([1.0, 0.0, 0.0])
            b = np.array([np.cos(np.pi - gap), np.sin(np.pi - gap), 0.0])
            R = nd.rot_between(a, b)
            worst = max(worst, _rot_err(R), np.abs(R @ a - b).max())
        self.assertLessEqual(worst, TOL_ROT)              # today: 3.3e-7 (random 3..7-D pairs: up to 2.6e-5)


# ======================================================================================
# mutation controls
# ======================================================================================

class SeededBugs(unittest.TestCase):
    """Each test: a property check returning the worst error; small on the real code; LARGE once one bug
    is seeded with mock.patch.object. A check that does not move under its bug would be a vacuous test."""

    def _small_then_large(self, check, small, patcher):
        real = check()
        self.assertLessEqual(real, small)
        with patcher:
            bugged = check()
        self.assertGreater(bugged, BUG_LARGE, "the seeded bug was NOT caught (error %g)" % bugged)
        return real, bugged

    def test_rot_plane_sine_flipped(self):
        """rot_plane with the sine's sign flipped is still a rotation, so only the convention oracle
        (rot_euler vs scipy "YXZ") can catch it."""
        rng = np.random.default_rng(901)
        angles = rng.uniform(-180, 180, (50, 3))

        def check():
            return max(np.abs(tf.rot_euler(*a) - Rotation.from_euler("YXZ", a, degrees=True).as_matrix()).max()
                       for a in angles)

        orig = tf.rot_plane

        def bug(n, i, j, angle):
            return orig(n, i, j, -angle)

        self._small_then_large(check, TOL_SCIPY_ROT, mock.patch.object(tf, "rot_plane", bug))

    def test_look_at_first_row_negated(self):
        """look_at returning R with its first row negated (a mirror camera) is caught by det R == +1."""
        rng = np.random.default_rng(902)
        poses = [(rng.normal(size=n), rng.normal(size=n) + 3) for n in DIMS for _ in range(5)]

        def check():
            return max(_rot_err(tf.look_at(e, t)[0]) for e, t in poses)

        orig = tf.look_at

        def bug(*a, **k):
            R, c = orig(*a, **k)
            R = R.copy()
            R[0] = -R[0]
            return R, c

        self._small_then_large(check, TOL_ROT, mock.patch.object(tf, "look_at", bug))

    def test_gnomonic_jacobian_sign(self):
        """Gnomonic.jacobian without the minus sign on its last column is caught by central differences."""
        rng = np.random.default_rng(903)
        lens = ln.Gnomonic()
        Y = _sphere(rng, 300, 4)
        Y = Y[_interior(lens, Y)]

        def check():
            J = lens.jacobian(Y)
            return (np.abs(J - _fd(lens.project, Y, 1e-6)).max(axis=(1, 2)) / np.abs(J).max(axis=(1, 2))).max()

        def bug(self_, Y_):
            Y_ = np.asarray(Y_, dtype=float)
            n = Y_.shape[-1]
            c = Y_[..., -1]
            J = np.zeros(Y_.shape[:-1] + (n - 1, n))
            J[..., :, :-1] = np.eye(n - 1) / c[..., None, None]
            J[..., :, -1] = Y_[..., :-1] / (c * c)[..., None]
            return J

        self._small_then_large(check, TOL_FD, mock.patch.object(ln.Gnomonic, "jacobian", bug))

    def test_equidistant_r_is_tan(self):
        """Equidistant._r returning tan(theta) is caught by the known value radius == angle."""
        rng = np.random.default_rng(904)
        Y = _sphere(rng, 500, 3)
        theta = np.arctan2(np.linalg.norm(Y[:, :2], axis=1), Y[:, 2])
        Y, theta = Y[theta < 1.4], theta[theta < 1.4]

        def check():
            return np.abs(np.linalg.norm(ln.Equidistant().project(Y), axis=1) - theta).max()

        self._small_then_large(check, TOL_KNOWN, mock.patch.object(ln.Equidistant, "_r", lambda s, th: np.tan(th)))

    def test_cross_nd_sign(self):
        """cross_nd with the sign exponent off by one ((-1)**(n + i)) is caught by det([V; c]) == |c|^2."""
        rng = np.random.default_rng(905)
        Vs = [rng.normal(size=(n - 1, n)) for n in DIMS for _ in range(5)]

        def check():
            out = 0.0
            for V in Vs:
                c = tf.cross_nd(V)
                out = max(out, abs(np.linalg.det(np.vstack([V, c])) - c @ c) / (c @ c))
            return out

        def bug(V):
            V = np.asarray(V, dtype=float)
            n = V.shape[1]
            return np.array([(-1.0) ** (n + i) * np.linalg.det(np.delete(V, i, axis=1)) for i in range(n)])

        self._small_then_large(check, TOL_CROSS, mock.patch.object(tf, "cross_nd", bug))

    def test_to_camera_forgets_the_eye(self):
        """Camera.to_camera not subtracting c is caught by the textbook K [R | -R c] X formula."""
        rng = np.random.default_rng(906)
        cams = []
        for _ in range(20):
            R, c = _random_pose(rng, 3)
            c = c * 3
            Y = rng.normal(size=(5, 3))
            Y[:, 2] = np.abs(Y[:, 2]) + 0.5
            cams.append((R, c, Y @ R + c))

        def check():
            out = 0.0
            for R, c, X in cams:
                cam = nd.Camera(R=R, c=c, f=500, center=(400, 300))
                K = np.array([[500, 0, 400], [0, 500, 300], [0, 0, 1.0]])
                h = np.hstack([X, np.ones((len(X), 1))]) @ (K @ np.hstack([R, (-R @ c)[:, None]])).T
                out = max(out, np.nan_to_num(np.abs(cam.project(X) - h[:, :2] / h[:, 2:]), nan=np.inf).max())
            return out

        def bug(self_, X):
            return np.asarray(X, dtype=float) @ self_.R.T

        self._small_then_large(check, TOL_TEXTBOOK_PX, mock.patch.object(nd.Camera, "to_camera", bug))

    def test_polylines_without_subdivision(self):
        """polylines run with start=1, max_level=0 (no subdivision at all) is caught by the dense-sample
        coverage check on a long curved edge under an equidistant camera."""
        cam = nd.Camera.look_at([0, 0, 0], [0, 0, 1], lens="equidistant", f=200.0)
        A = np.array([[-6.0, 1.0, 1.0], [-3.0, -2.0, 0.5]])
        B = np.array([[6.0, 1.0, 1.0], [2.0, 2.5, -1.0]])

        def check():
            pieces, _ = cam.polylines(A, B, tol=POLY_TOL)
            return _coverage(cam, A, B, pieces, rmax=4000.0)[0]

        orig = cm.polylines
        self._small_then_large(check, POLY_TOL, mock.patch.object(
            cm, "polylines", functools.partial(orig, start=1, max_level=0)))

    def test_stereographic_made_equal_area(self):
        """Stereographic._r replaced by the equisolid profile 2 sin(theta / 2) is caught by the
        conformality check (Jacobian singular values equal), with the jacobian's own _dr left alone."""
        rng = np.random.default_rng(907)
        lens = ln.Stereographic()
        Y = _sphere(rng, 300, 3)
        Y = Y[_interior(lens, Y)]
        Y = Y[np.arctan2(np.linalg.norm(Y[:, :2], axis=1), Y[:, 2]) > 0.3]

        def check():
            sv = np.linalg.svd(Lenses._restricted(None, lens, Y), compute_uv=False)
            return (sv[:, 0] / sv[:, -1] - 1.0).max()

        self._small_then_large(check, TOL_CONFORMAL, mock.patch.object(
            ln.Stereographic, "_r", lambda s, th: 2.0 * np.sin(th / 2.0)))


from structural3d.scene_nd import lens as lens_mod, shapes  # noqa: E402


class OutOfReach(unittest.TestCase):
    """A picture point beyond a lens's own image has no line of sight (structural-3d v1 list).

    Before this, six bounded azimuthal cases and four panoramic ones answered such a point with the
    direction of another point (wrapped by a periodic inverse) or with the edge's direction (clamped):
    a ray caster or a texture bake that trusted unproject() sampled the scene for pixels the lens
    cannot have. project() already answered nan for a direction outside the domain; unproject() now
    mirrors it. The controls are the points inside, which must still round-trip."""

    AZIMUTHAL = [("equidistant", lambda: lens_mod.Equidistant(), 3.0, 3.5),
                 ("equisolid", lambda: lens_mod.Equisolid(), 1.9, 2.3),
                 ("sine", lambda: lens_mod.Sine(), 0.95, 1.2),
                 ("ucm xi 1.5", lambda: lens_mod.UCM(1.5), None, None),
                 ("equidistant cut at 60", lambda: lens_mod.Equidistant(max_theta=np.pi / 3), 1.0, 1.4),
                 ("gnomonic cut at 30", lambda: lens_mod.Gnomonic(max_theta=np.pi / 6), 0.5, 0.9)]

    def _radii(self, lens, inside, outside):
        if inside is None:
            edge = float(lens._r(lens.theta_limit))
            return 0.9 * edge, 1.3 * edge
        return inside, outside

    def test_azimuthal_beyond_the_image_is_nan_and_inside_still_round_trips(self):
        for name, make, r_in, r_out in self.AZIMUTHAL:
            lens = make()
            r_in, r_out = self._radii(lens, r_in, r_out)
            for ang in (0.0, 1.1, 4.0):
                e = np.array([np.cos(ang), np.sin(ang)])
                inside, outside = lens.unproject(e * r_in), lens.unproject(e * r_out)
                self.assertTrue(np.all(np.isfinite(inside)), name)
                np.testing.assert_allclose(lens.project(inside), e * r_in, atol=1e-9, err_msg=name)
                self.assertTrue(np.all(np.isnan(outside)), "%s: r=%g answered %s" % (name, r_out, outside))

    def test_the_cut_itself_is_inside(self):
        for lens in (lens_mod.Equidistant(max_theta=np.pi / 3), lens_mod.Gnomonic(max_theta=np.pi / 6), lens_mod.Sine()):
            lim = lens.max_theta if lens.max_theta is not None else lens.theta_limit
            Y = np.array([np.sin(lim), 0.0, np.cos(lim)])
            p = lens.project(Y)
            self.assertTrue(np.all(np.isfinite(p)), lens)
            np.testing.assert_allclose(lens.unproject(p), Y, atol=1e-9)

    def test_lenses_without_an_edge_are_untouched(self):
        for lens in (lens_mod.Gnomonic(), lens_mod.Stereographic(), lens_mod.UCM(0.8)):
            self.assertEqual(lens.reach(), (np.inf, True), lens)
            p = np.array([[50.0, -20.0], [0.0, 0.0], [1e-9, 0.0]])
            U = lens.unproject(p)
            self.assertTrue(np.all(np.isfinite(U)), lens)
            np.testing.assert_allclose(lens.project(U), p, atol=1e-7)

    def test_reach_is_the_profile_at_its_limit(self):
        self.assertEqual(lens_mod.Equidistant().reach(), (np.pi, False))
        self.assertEqual(lens_mod.Sine().reach(), (1.0, True))
        r, inclusive = lens_mod.Equisolid().reach()
        self.assertAlmostEqual(r, 2.0, places=12)
        self.assertFalse(inclusive)
        r, inclusive = lens_mod.Equidistant(max_theta=1.0).reach()
        self.assertEqual((r, inclusive), (1.0, True))

    def test_panoramic_beyond_the_picture_is_nan(self):
        for lens, inside, outside in ((lens_mod.Cylindrical(), [2.5, 0.3], [4.0, 0.3]),
                                      (lens_mod.Equirectangular(), [2.5, 1.2], [4.0, 0.3]),
                                      (lens_mod.Equirectangular(), [0.5, 1.5], [0.5, 2.0]),
                                      (lens_mod.Mercator(), [-3.0, 0.3], [4.0, 0.3])):
            good, bad = lens.unproject(np.array(inside)), lens.unproject(np.array(outside))
            np.testing.assert_allclose(lens.project(good), inside, atol=1e-9, err_msg=repr(lens))
            self.assertTrue(np.all(np.isnan(bad)), "%r: %s answered %s" % (lens, outside, bad))
        pan = lens_mod.Panini()
        p = np.array([[5.0, 0.3], [0.2, -0.4]])
        np.testing.assert_allclose(pan.project(pan.unproject(p)), p, atol=1e-9)        # CONTROL: its whole plane is picture

    def test_a_fisheye_camera_gives_no_ray_for_a_corner_outside_its_circle(self):
        """An all-round fisheye (350 degrees across the picture's width): the whole sphere is a disc
        inside the picture, and the picture's corners lie outside it."""
        cam = nd.Camera.look_at([0, 1.5, 4], [0, 1, 0], lens="equidistant", fov=350, size=(832, 1216))
        q = np.array([[416.0, 608.0], [416.0, 308.0], [0.0, 0.0], [832.0, 1216.0]])
        angle = np.linalg.norm((q - cam.center) @ np.linalg.inv(cam.A).T, axis=1)
        self.assertTrue(angle[1] < np.pi < angle[2], angle)            # the premise: one point inside, the corners outside
        o, d = cam.unproject(q)
        self.assertTrue(np.all(np.isfinite(d[:2])))
        np.testing.assert_allclose(cam.project(o[:2] + d[:2]), q[:2], atol=1e-6)
        self.assertTrue(np.all(np.isnan(d[2:])), d[2:])

    def test_hidden_behind_refuses_a_direction_that_is_none(self):
        v = {"centre": np.zeros(3), "axes": np.eye(3), "radii": np.array([1.0, 1.0, 2.0])}
        with self.assertRaisesRegex(ValueError, "non-zero"):
            shapes.hidden_behind(v, [0, 0, -3], direction=[0, 0, 0])
        with self.assertRaisesRegex(ValueError, "eye .* or a direction"):
            shapes.hidden_behind(v, [0, 0, -3])
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error")              # and the answers that were right stay right, without a warning
            self.assertTrue(shapes.hidden_behind(v, [0, 0, -3], direction=[0, 0, -1]))
            self.assertFalse(shapes.hidden_behind(v, [3, 0, -3], direction=[0, 0, -1]))
            self.assertTrue(shapes.hidden_behind(v, [0, 0, -3], eye=[0, 0, 10]))


if __name__ == "__main__":
    unittest.main(verbosity=1)
