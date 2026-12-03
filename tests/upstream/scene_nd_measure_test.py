"""Tests for priv/geometry/scene_nd/measure.py (the analytical side of scene_nd: PCA, PCA and frame
cameras, the grand tour, principal angles, hulls, Procrustes, distances), run as
`python3 -I test/python/scene_nd_measure_test.py` from the worktree root.

scipy is an oracle here (it is installed wherever these tests run); measure.py itself needs it only
for hull(). Every tolerance is a named constant with the worst value measured
(Python 3.12.3, numpy 2.5.4, scipy 1.18.1); SCENE_ND_WORST=1 prints the worst values again."""
import itertools
import math
import os
import sys
import unittest

import numpy as np
from scipy.spatial import ConvexHull  # noqa: F401  (the oracle must be importable: no skips)
from scipy.spatial import distance as spd
from scipy.spatial import procrustes as sp_procrustes

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from structural3d.scene_nd import measure  # noqa: E402
from structural3d.scene_nd import transform as tf  # noqa: E402

# tolerances; the comment is the worst value measured
PCA_EIG_TOL = 1e-10        # pca vs eigh(np.cov), components and variances, n = 2..8: worst 7.2e-15
ORTHO_TOL = 1e-12          # |F F^T - I| for pca components and every tour frame: worst 2.6e-15
TRACE_TOL = 1e-12          # relative |sum(variance) - trace(cov)|: worst 7.9e-16
CAMERA_TOL = 1e-10         # pca_camera.project vs the stated formula, depth vs the component: worst 7.1e-15
STEP_TOL = 1e-9            # tour: |geodesic step - step| inside a leg: worst 5.1e-16
HULL_TOL = 1e-10           # hull content of cube / simplex / embedded square: worst 3.2e-14
PROCRUSTES_TOL = 1e-10     # exact recovery of R, s, t and the aligned points: worst 7.1e-15
DIST_TOL = 1e-12           # distances vs scipy cdist / pdist: worst 1.8e-16 (relative to the max distance)
MAHAL_TOL = 1e-10          # relative error of the mean squared Mahalanobis distance: worst 6.6e-15

_WORST = {}


def _w(name, value):
    value = float(value)
    _WORST[name] = max(_WORST.get(name, 0.0), value)
    return value


def _ortho_err(F):
    return float(np.abs(F @ F.T - np.eye(F.shape[0])).max())


def _sign_fix(V):
    idx = np.argmax(np.abs(V), axis=1)
    return V * np.where(V[np.arange(V.shape[0]), idx] < 0, -1.0, 1.0)[:, None]


def _aniso(rng, m, n):
    """m points with well separated variances along random axes (eigenvalue gaps >= ~30 %)."""
    scales = 1.6 ** np.arange(n, 0, -1)
    return rng.normal(size=(m, n)) * scales @ tf.random_rotation(n, rng).T + rng.normal(size=n) * 3.0


class PCA(unittest.TestCase):

    def test_equals_eigendecomposition_of_np_cov(self):
        rng = np.random.default_rng(11)
        for n in range(2, 9):
            X = _aniso(rng, 400, n)
            P = measure.pca(X)
            w, V = np.linalg.eigh(np.cov(X, rowvar=False))
            w, V = w[::-1], _sign_fix(V[:, ::-1].T)
            self.assertLessEqual(_w("pca_eig", np.abs(P["components"] - V).max()), PCA_EIG_TOL, n)
            self.assertLessEqual(_w("pca_eig", np.abs(P["variance"] - w).max() / w[0]), PCA_EIG_TOL, n)
            self.assertLessEqual(_w("ortho", _ortho_err(P["components"])), ORTHO_TOL)
            tr = np.trace(np.cov(X, rowvar=False))
            self.assertLessEqual(_w("trace", abs(P["variance"].sum() - tr) / tr), TRACE_TOL)
            self.assertLessEqual(abs(P["total_variance"] - tr) / tr, TRACE_TOL)
            np.testing.assert_allclose(P["ratio"].sum(), 1.0, atol=TRACE_TOL)
            np.testing.assert_allclose(P["mean"], X.mean(axis=0), atol=1e-12)
            self.assertEqual(P["rank"], n)
            self.assertTrue(np.all(np.diff(P["variance"]) <= 0))
            # the sign convention: each row's largest-magnitude entry is positive
            C = P["components"]
            self.assertTrue(np.all(C[np.arange(n), np.argmax(np.abs(C), axis=1)] > 0))

    def test_control_permuting_two_axes_permutes_the_basis(self):
        rng = np.random.default_rng(12)
        X = _aniso(rng, 300, 5)
        perm = [1, 0, 2, 3, 4]
        C = measure.pca(X)["components"]
        Cp = measure.pca(X[:, perm])["components"]
        self.assertLessEqual(np.abs(Cp - C[:, perm]).max(), PCA_EIG_TOL)
        # CONTROL: the permuted data's basis is NOT the original one (a pca that ignored the data's
        # axis order, or a comparison that could not tell, would pass the line above trivially)
        self.assertGreater(np.abs(Cp - C).max(), 0.1)

    def test_rank_k_and_refusals(self):
        rng = np.random.default_rng(13)
        X = rng.normal(size=(50, 2)) @ rng.normal(size=(2, 5))       # a 2-plane through the origin
        P = measure.pca(X, k=3)
        self.assertEqual(P["rank"], 2)
        self.assertEqual(P["components"].shape, (3, 5))
        self.assertLess(P["variance"][2], 1e-20 + 1e-12 * P["variance"][0])
        with self.assertRaisesRegex(ValueError, "at least 2 points"):
            measure.pca(X[:1])
        with self.assertRaisesRegex(ValueError, "k must lie in 1..5"):
            measure.pca(X, k=6)
        with self.assertRaisesRegex(ValueError, r"reshape"):
            measure.pca(np.zeros((2, 3, 4)))
        with self.assertRaisesRegex(ValueError, "no variance"):
            measure.pca(np.ones((4, 3)))


class PCACamera(unittest.TestCase):

    def test_projection_depth_and_rotation(self):
        rng = np.random.default_rng(21)
        for n in range(3, 8):
            X = _aniso(rng, 200, n)
            P = measure.pca(X)
            C, mu = P["components"], P["mean"]
            cam = measure.pca_camera(X)
            self.assertAlmostEqual(np.linalg.det(cam.R), 1.0, delta=1e-12)
            self.assertTrue(tf.is_rotation(cam.R, tol=1e-12))
            np.testing.assert_array_equal(cam.R[:2], C[:2])            # kept axes untouched
            # the exact relation: project(X) = f * (X - mean) @ C[:2].T + centre (f = 1, centre 0)
            self.assertLessEqual(_w("camera", np.abs(cam.project(X) - (X - mu) @ C[:2].T).max()), CAMERA_TOL)
            # depth: the third component, with sign +1 whenever n >= 4 (the det fix lands on a later row)
            sgn = 1.0 if n >= 4 else float(np.sign(cam.R[2] @ C[2]))
            self.assertLessEqual(np.abs(cam.R[2] - sgn * C[2]).max(), 1e-15)
            self.assertLessEqual(_w("camera", np.abs(cam.depth(X) - sgn * (X - mu) @ C[2]).max()), CAMERA_TOL)

    def test_n3_det_fix_falls_on_depth_and_never_on_a_kept_axis(self):
        # find a 3D set whose components have det -1, so the depth axis must be the one negated
        rng = np.random.default_rng(22)
        for _ in range(50):
            X = _aniso(rng, 60, 3)
            C = measure.pca(X)["components"]
            if np.linalg.det(C) < 0:
                break
        self.assertLess(np.linalg.det(C), 0)
        cam = measure.pca_camera(X)
        np.testing.assert_array_equal(cam.R[:2], C[:2])
        np.testing.assert_array_equal(cam.R[2], -C[2])

    def test_size_fits_every_point_with_the_margin(self):
        rng = np.random.default_rng(23)
        for n, (w, h), margin in [(3, (832, 1216), 0.05), (5, (800, 600), 0.1), (7, (300, 300), 0.0)]:
            X = _aniso(rng, 500, n)
            P = measure.pca(X)
            cam = measure.pca_camera(X, size=(w, h), margin=margin)
            q = cam.project(X)
            size = np.array([w, h], dtype=float)
            self.assertTrue(np.all(cam.view(X)["inside"]))
            lo, hi = q.min(axis=0), q.max(axis=0)
            self.assertTrue(np.all(lo >= margin * size - 1e-9), (lo, margin * size))
            self.assertTrue(np.all(hi <= (1 - margin) * size + 1e-9), (hi, (1 - margin) * size))
            # uniform scale, as large as the margin allows: the binding axis touches both margins
            touch = np.isclose(lo, margin * size, atol=1e-9) & np.isclose(hi, (1 - margin) * size, atol=1e-9)
            self.assertTrue(touch.any())
            # picture y grows down: q = f * (X - mean) @ C[:2].T + centre, same f on both axes
            f = cam.f
            expect = f * (X - P["mean"]) @ P["components"][:2].T + cam.center
            self.assertLessEqual(_w("camera", np.abs(q - expect).max() / max(w, h)), CAMERA_TOL)

    def test_refusals(self):
        X = np.random.default_rng(24).normal(size=(20, 3))
        with self.assertRaisesRegex(ValueError, "n >= k \\+ 1"):
            measure.pca_camera(X, k=3)
        with self.assertRaisesRegex(ValueError, "margin"):
            measure.pca_camera(X, size=(100, 100), margin=0.5)
        with self.assertRaisesRegex(ValueError, "2 positive extents"):
            measure.pca_camera(X, size=(100,))


class FrameCamera(unittest.TestCase):

    def test_frame_is_kept_and_completed_deterministically(self):
        rng = np.random.default_rng(31)
        for n in range(2, 8):
            for k in range(1, n):
                F = measure.grand_tour(n, k, frames=1, seed=int(rng.integers(1 << 30)))[0]
                cam = measure.frame_camera(F, c=np.ones(n), f=2.0)
                self.assertTrue(tf.is_rotation(cam.R, tol=1e-12))
                np.testing.assert_array_equal(cam.R[:k], F)
                np.testing.assert_array_equal(cam.R, measure.frame_camera(F).R)
                X = rng.normal(size=(10, n))
                np.testing.assert_allclose(cam.project(X), 2.0 * (X - 1.0) @ F.T, atol=1e-12)

    def test_refuses_a_non_orthonormal_frame(self):
        with self.assertRaisesRegex(ValueError, "orthonormalize"):
            measure.frame_camera(np.array([[1.0, 0, 0], [1.0, 1.0, 0]]))
        with self.assertRaisesRegex(ValueError, "at most n - 1"):
            measure.frame_camera(np.eye(3))


SCIPY_SUBSPACE_ATOL = 1e-7     # the worst the oracle itself is off at an exact zero angle (scipy 1.10.1: 1.49e-8)


class PrincipalAngles(unittest.TestCase):

    def test_against_scipy_subspace_angles(self):
        from scipy.linalg import subspace_angles
        rng = np.random.default_rng(41)
        for n in range(2, 8):
            for ka in range(1, n + 1):
                kb = int(rng.integers(1, n + 1))
                Fa = np.linalg.qr(rng.normal(size=(n, ka)))[0].T
                Fb = np.linalg.qr(rng.normal(size=(n, kb)))[0].T
                got = measure.principal_angles(Fa, Fb)
                want = np.sort(subspace_angles(Fa.T, Fb.T))
                # The ORACLE sets this tolerance, not the code under test. scipy 1.10.1 returns 1.49e-8 for an angle that is exactly zero; scipy 1.18 returns 1e-16 for the
                # same input. Measured: ours 1.1e-16, scipy 1.10.1 1.49e-8.
                # test_small_angle_keeps_accuracy below holds OUR small angles to full precision.
                np.testing.assert_allclose(got, want, atol=SCIPY_SUBSPACE_ATOL)

    def test_small_angle_keeps_accuracy(self):
        a = 1e-9
        Fa = np.array([[1.0, 0, 0]])
        Fb = np.array([[math.cos(a), math.sin(a), 0]])
        self.assertAlmostEqual(measure.principal_angles(Fa, Fb)[0] / a, 1.0, delta=1e-6)


class GrandTour(unittest.TestCase):

    def _steps(self, T):
        return np.array([np.linalg.norm(measure.principal_angles(T[i], T[i + 1])) for i in range(len(T) - 1)])

    def test_orthonormal_constant_step_and_continuous(self):
        for n in range(3, 8):
            for k in (1, 2, 3):
                if k >= n:
                    continue
                step = (np.pi / 2) * math.sqrt(min(k, n - k)) / 30      # the documented default
                T, starts = measure.grand_tour(n, k, frames=80, seed=n * 10 + k, legs=True)
                self.assertEqual(T.shape, (80, k, n))
                self.assertEqual(starts[0], 0)
                self.assertGreaterEqual(len(starts), 3, "the test should cross at least two targets")
                for F in T:
                    self.assertLessEqual(_w("ortho", _ortho_err(F)), ORTHO_TOL)
                d = self._steps(T)
                arrive = set(int(s) - 1 for s in starts[1:])        # step i goes from frame i to i + 1
                for i, di in enumerate(d):
                    if i in arrive:
                        # the one shortened step per leg: in (0, step]
                        self.assertGreater(di, 0.0)
                        self.assertLessEqual(di, step + STEP_TOL)
                    else:
                        self.assertLessEqual(_w("step", abs(di - step)), STEP_TOL, (n, k, i))
                # the FRAME (not only its plane) never jumps, across targets included
                jumps = np.linalg.norm(np.diff(T, axis=0), axis=(1, 2))
                self.assertLessEqual(jumps.max(), step + STEP_TOL)

    def test_control_a_tour_that_snaps_to_the_target_frame_jumps(self):
        # CONTROL for the continuity check above: arriving at the target plane in the target's OWN
        # frame (Fb, instead of U V^T Fb) keeps the plane path continuous but makes the frame jump
        rng = np.random.default_rng(51)
        n, k = 5, 2
        Fa = np.linalg.qr(rng.normal(size=(n, k)))[0].T
        Fb = np.linalg.qr(rng.normal(size=(n, k)))[0].T
        theta, U, Ga, H, Gb = measure._principal(Fa, Fb)
        arrival = U @ (np.cos(theta)[:, None] * Ga + np.sin(theta)[:, None] * H)
        self.assertLessEqual(np.linalg.norm(measure.principal_angles(arrival, Fb)), 1e-7)   # same plane
        self.assertGreater(np.linalg.norm(arrival - Fb), 0.1)                                # other frame

    def test_seeds(self):
        a = measure.grand_tour(6, 2, frames=30, seed=3)
        np.testing.assert_array_equal(a, measure.grand_tour(6, 2, frames=30, seed=3))
        self.assertGreater(np.abs(a - measure.grand_tour(6, 2, frames=30, seed=4)).max(), 0.1)
        g1, g2 = np.random.default_rng(9), np.random.default_rng(9)
        np.testing.assert_array_equal(measure.grand_tour(4, 1, 10, seed=g1), measure.grand_tour(4, 1, 10, seed=g2))

    def test_explicit_step_and_refusals(self):
        T = measure.grand_tour(4, 2, frames=40, seed=1, step=0.05)
        d = self._steps(T)
        self.assertLessEqual(d.max(), 0.05 + STEP_TOL)
        self.assertGreater(np.mean(np.abs(d - 0.05) <= STEP_TOL), 0.8)
        with self.assertRaisesRegex(ValueError, "1 <= k <= n - 1"):
            measure.grand_tour(3, 3)
        with self.assertRaisesRegex(ValueError, "positive"):
            measure.grand_tour(3, 1, step=0)


class Hull(unittest.TestCase):

    def test_cube_and_simplex(self):
        for n in range(2, 7):
            cube = np.array(list(itertools.product([0.0, 1.0], repeat=n)))
            h = measure.hull(cube)
            self.assertLessEqual(_w("hull", abs(h["volume"] - 1.0)), HULL_TOL, n)
            self.assertLessEqual(_w("hull", abs(h["area"] - 2 * n)), HULL_TOL, n)
            self.assertEqual(h["n_vertices"], 2 ** n)
            self.assertEqual(h["dim"], n)
            simplex = np.vstack([np.zeros(n), np.eye(n)])
            hs = measure.hull(simplex)
            self.assertLessEqual(_w("hull", abs(hs["volume"] - 1.0 / math.factorial(n)) * math.factorial(n)), HULL_TOL, n)
            self.assertEqual(sorted(hs["vertices"].tolist()), list(range(n + 1)))

    def test_degenerate_input_names_the_rank(self):
        rng = np.random.default_rng(61)
        X = rng.normal(size=(30, 2)) @ rng.normal(size=(2, 4))
        with self.assertRaisesRegex(ValueError, r"span only 2 dimension\(s\) of 4-space.*flat=True"):
            measure.hull(X)
        with self.assertRaisesRegex(ValueError, r"span only 2 dimension"):
            measure.hull(np.vstack([np.zeros(3), np.eye(3)[:2]]))          # too few points
        with self.assertRaisesRegex(ValueError, "coincide"):
            measure.hull(np.ones((5, 3)))

    def test_flat_square_in_5_space(self):
        rng = np.random.default_rng(62)
        sq = np.array([[0, 0], [2, 0], [2, 3], [0, 3], [1, 1.5]], dtype=float)      # 2 x 3, one inner point
        X = np.hstack([sq, np.zeros((5, 3))]) @ tf.random_rotation(5, rng).T + rng.normal(size=5)
        h = measure.hull(X, flat=True)
        self.assertEqual(h["dim"], 2)
        self.assertLessEqual(_w("hull", abs(h["volume"] - 6.0)), HULL_TOL)
        self.assertLessEqual(_w("hull", abs(h["area"] - 10.0)), HULL_TOL)
        self.assertEqual(sorted(h["vertices"].tolist()), [0, 1, 2, 3])
        seg = measure.hull(np.outer([0.0, 0.5, 2.0], [3.0, 4.0]), flat=True)
        self.assertAlmostEqual(seg["volume"], 10.0, delta=1e-12)
        self.assertEqual(seg["dim"], 1)

    def test_without_scipy_raises_runtime_error(self):
        import builtins
        real = builtins.__import__

        def no_scipy(name, *a, **kw):
            if name == "scipy" or name.startswith("scipy."):
                raise ImportError("no scipy here")
            return real(name, *a, **kw)
        builtins.__import__ = no_scipy
        try:
            with self.assertRaisesRegex(RuntimeError, r"hull\(\) needs scipy"):
                measure.hull(np.eye(3))
            # the rest of the module needs numpy only
            measure.pca(np.eye(3))
            measure.distances(np.eye(3))
        finally:
            builtins.__import__ = real


class Procrustes(unittest.TestCase):

    def test_recovers_a_similarity_exactly(self):
        rng = np.random.default_rng(71)
        for n in range(2, 8):
            A = rng.normal(size=(40, n))
            R, s, t = tf.random_rotation(n, rng), float(rng.uniform(0.3, 3.0)), rng.normal(size=n) * 5
            B = s * A @ R.T + t
            out = measure.procrustes(A, B)
            for key, want in (("R", R), ("t", t), ("aligned", B)):
                self.assertLessEqual(_w("procrustes", np.abs(out[key] - want).max()), PROCRUSTES_TOL, (n, key))
            self.assertLessEqual(_w("procrustes", abs(out["s"] - s)), PROCRUSTES_TOL)
            self.assertLessEqual(out["rmsd"], PROCRUSTES_TOL)
            self.assertAlmostEqual(np.linalg.det(out["R"]), 1.0, delta=1e-12)

    def test_noise_is_below_its_bound(self):
        rng = np.random.default_rng(72)
        n, m, sigma = 4, 200, 0.01
        A = rng.normal(size=(m, n))
        noise = rng.normal(size=(m, n)) * sigma
        B = 2.0 * A @ tf.random_rotation(n, rng).T + 1.0 + noise
        out = measure.procrustes(A, B)
        # the optimum is at most the residual of the true similarity, which is the noise itself
        self.assertLessEqual(out["rmsd"], math.sqrt(np.sum(noise ** 2) / m))
        self.assertGreater(out["rmsd"], 0.5 * sigma * math.sqrt(n))

    def test_reflection(self):
        rng = np.random.default_rng(73)
        n = 3
        A = rng.normal(size=(30, n))
        Mirror = np.diag([1.0, 1.0, -1.0]) @ tf.random_rotation(n, rng)
        B = A @ Mirror.T + 0.5
        no = measure.procrustes(A, B, reflection=False)
        yes = measure.procrustes(A, B, reflection=True)
        self.assertAlmostEqual(np.linalg.det(no["R"]), 1.0, delta=1e-12)
        self.assertGreater(no["rmsd"], 0.1)            # CONTROL: a rotation cannot match a mirror image
        self.assertLessEqual(yes["rmsd"], PROCRUSTES_TOL)
        self.assertAlmostEqual(np.linalg.det(yes["R"]), -1.0, delta=1e-12)
        # disparity agrees with scipy's (which always allows the reflection and the scale)
        A2 = A + np.random.default_rng(74).normal(size=A.shape) * 0.1
        _, _, d = sp_procrustes(B, A2)
        self.assertAlmostEqual(measure.procrustes(A2, B, reflection=True)["disparity"], d, delta=1e-12)

    def test_refusals(self):
        with self.assertRaisesRegex(ValueError, "pair point for point"):
            measure.procrustes(np.zeros((3, 2)), np.zeros((4, 2)))
        with self.assertRaisesRegex(ValueError, "all points of A coincide"):
            measure.procrustes(np.ones((3, 2)), np.eye(3)[:, :2])


class Distances(unittest.TestCase):

    def _check(self, got, D, nearest):
        scale = D.max()
        for key, want in (("min", D.min()), ("max", D.max()), ("mean", D.mean()), ("median", np.median(D))):
            self.assertLessEqual(_w("dist", abs(got[key] - want) / scale), DIST_TOL, key)
        self.assertLessEqual(_w("dist", np.abs(got["nearest"] - nearest).max() / scale), DIST_TOL)
        self.assertEqual(got["count"], D.size)

    def test_against_pdist_and_cdist(self):
        rng = np.random.default_rng(81)
        for n, m in ((1, 7), (2, 300), (5, 1001), (8, 64)):
            X = rng.normal(size=(m, n)) * 10
            full = spd.squareform(spd.pdist(X))
            np.fill_diagonal(full, np.inf)
            self._check(measure.distances(X), spd.pdist(X), full.min(axis=1))
            Y = rng.normal(size=(m // 2 + 1, n)) * 10
            C = spd.cdist(X, Y)
            self._check(measure.distances(X, Y), C.ravel(), C.min(axis=1))

    def test_blocks_do_not_change_the_answer(self):
        # more rows than one block holds: 3000 x 3000 x 1 > 2**21, so several blocks
        X = np.random.default_rng(82).normal(size=(3000, 1))
        D = spd.pdist(X)
        full = spd.squareform(D)
        np.fill_diagonal(full, np.inf)
        self._check(measure.distances(X), D, full.min(axis=1))

    def test_refuses_above_max_pairs_and_names_both_numbers(self):
        X = np.zeros((101, 2))
        X[:, 0] = np.arange(101)
        with self.assertRaisesRegex(ValueError, r"5050 pairs is more than max_pairs = 5000"):
            measure.distances(X, max_pairs=5000)
        self.assertEqual(measure.distances(X, max_pairs=5050)["count"], 5050)
        # the default limit: 7072 points have 7072 * 7071 / 2 = 25003056 pairs, refused before any work
        with self.assertRaisesRegex(ValueError, r"25003056 pairs is more than max_pairs = 25000000"):
            measure.distances(np.zeros((7072, 1)))
        with self.assertRaisesRegex(ValueError, r"25005000 pairs is more than max_pairs = 25000000"):
            measure.distances(np.zeros((5000, 1)), np.zeros((5001, 1)))
        with self.assertRaisesRegex(ValueError, "at least 2 points"):
            measure.distances(np.zeros((1, 3)))


class Small(unittest.TestCase):

    def test_mahalanobis_mean_square_is_m_minus_1_over_m_times_rank(self):
        rng = np.random.default_rng(91)
        for n in range(1, 7):
            m = 50
            X = _aniso(rng, m, n) if n > 1 else rng.normal(size=(m, 1))
            d = measure.mahalanobis(X)
            want = (m - 1) / m * n
            self.assertLessEqual(_w("mahal", abs(np.mean(d ** 2) - want) / want), MAHAL_TOL, n)
        # rank-deficient: points in a 2-plane of 5-space, the pseudo-inverse gives rank 2
        X = rng.normal(size=(40, 2)) @ rng.normal(size=(2, 5)) + 1.0
        d = measure.mahalanobis(X)
        self.assertLessEqual(_w("mahal", abs(np.mean(d ** 2) - 39 / 40 * 2) / 2), MAHAL_TOL)
        # the pseudo-inverse measures within the flat: a point moved OFF it by 1e-3 is as far as before
        mu, C = X.mean(axis=0), np.cov(X, rowvar=False)
        normal = np.linalg.svd(X - mu)[2][-1]                     # a direction perpendicular to the flat
        p = X[:1] + 1e-3 * normal
        self.assertAlmostEqual(measure.mahalanobis(p, mu, C)[0], d[0], delta=1e-9)
        # CONTROL: the plain inverse (cond ~ 1e17) turns that 1e-3 into an enormous distance
        q = (p - mu)[0]
        self.assertGreater(math.sqrt(abs(q @ np.linalg.inv(C) @ q)), 1e3)
        # against scipy for a full-rank case with given mean and cov
        X = rng.normal(size=(20, 3))
        mu, C = np.array([0.1, -0.2, 0.3]), np.array([[2.0, 0.3, 0.0], [0.3, 1.0, 0.2], [0.0, 0.2, 0.5]])
        VI = np.linalg.inv(C)
        np.testing.assert_allclose(measure.mahalanobis(X, mu, C),
                                   [spd.mahalanobis(x, mu, VI) for x in X], rtol=1e-12)

    def test_covariance_centroid_bounding_box(self):
        rng = np.random.default_rng(92)
        X = rng.normal(size=(30, 4))
        np.testing.assert_allclose(measure.covariance(X), np.cov(X, rowvar=False), atol=1e-14)
        np.testing.assert_allclose(measure.centroid(X), X.mean(axis=0), atol=1e-15)
        bb = measure.bounding_box(X)
        np.testing.assert_array_equal(bb["min"], X.min(axis=0))
        np.testing.assert_array_equal(bb["max"], X.max(axis=0))
        self.assertEqual(measure.covariance(rng.normal(size=(5, 1))).shape, (1, 1))
        with self.assertRaisesRegex(ValueError, "non-finite coordinate \\(first in row 2\\)"):
            measure.centroid([[0.0, 1.0], [1.0, 2.0], [np.nan, 0.0]])
        with self.assertRaisesRegex(ValueError, "at least 2 points"):
            measure.covariance(np.zeros((1, 3)))


if __name__ == "__main__":
    prog = unittest.main(verbosity=1, exit=False)
    if os.environ.get("SCENE_ND_WORST"):
        for key in sorted(_WORST):
            print(f"worst {key}: {_WORST[key]:.2g}")
    sys.exit(not prog.result.wasSuccessful())
