"""Tests for priv/geometry/scene_nd/vanishing.py (the artist's vanishing-point construction run backwards),
run as `python3 -I test/python/scene_nd_vanishing_test.py` from the worktree root."""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from structural3d.scene_nd import vanishing  # noqa: E402
from structural3d.scene_nd.camera import Camera  # noqa: E402

# Worst values measured with Python 3.12.3 + numpy 2.5.4, seeds as below.
#: rotation recovered, max |R - R_true| (worst measured 1.6e-15 three-point; 1.7e-14 two-point)
TOL_R = 1e-9
#: focal length, relative (worst measured 2.0e-15 three-point; 1.6e-15 two-point)
TOL_F_REL = 1e-7
#: principal point, px (worst measured 3.2e-12 three-point; 3.5e-11 two-point)
TOL_PP = 1e-6
#: fitted-line intersection vs the chosen vanishing point, px (worst measured 1.9e-12 three-point,
#: 4.4e-12 two-point, 3.8e-13 one-point; the 5 px CONTROL reads 5.000000000000545 on the moved axis)
TOL_FIT = 1e-6
#: a projected axis-parallel edge's drift across the page axis, px (worst measured 0.0 in both the
#: two-point verticals and the one-point frontal edges)
TOL_PARALLEL = 1e-9

SIZE = (1200.0, 900.0)


def _random_cameras(rng, count, level=False, min_forward=0.2):
    """Gnomonic look_at cameras that are NOT axis-aligned: every world axis is at least
    asin(min_forward) off the picture plane (or, with level=True, the forward axis is horizontal and
    x, z are that far off it)."""
    out = []
    while len(out) < count:
        target = rng.uniform(-2, 2, 3)
        az = rng.uniform(0, 2 * np.pi)
        el = 0.0 if level else rng.uniform(-1.2, 1.2)
        dist = rng.uniform(5, 30)
        eye = target + dist * np.array([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)])
        up = np.array([0.0, 1.0, 0.0]) if level else np.array([0.0, 1.0, 0.0]) + rng.normal(0, 0.3, 3)
        f = rng.uniform(300, 2000)
        center = np.array(SIZE) / 2 + rng.uniform(-200, 200, 2)
        try:
            cam = Camera.look_at(eye, target, up=up, f=f, size=SIZE, center=center)
        except ValueError:
            continue
        fw = np.abs(cam.R[2])
        if level:
            if min(fw[0], fw[2]) < min_forward:
                continue
        elif fw.min() < min_forward:
            continue
        out.append(cam)
    return out


def _lattice_edges(n=3, origin=(0.0, 0.0, 0.0)):
    """{axis: (A, B)}: the edges of an n x n x n lattice of unit cubes, grouped by direction."""
    g = np.arange(n + 1, dtype=float)
    P = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3) + np.asarray(origin)
    out = {}
    for a in range(3):
        A = P[P[:, a] < n]
        out[a] = (A, A + np.eye(3)[a])
    return out


def _fitted_intersection(cam, A, B, samples=5):
    """Fit a line (total least squares) to the projected samples of each edge A[i] -> B[i] and
    intersect all the lines in least squares."""
    t = np.linspace(0.0, 1.0, samples)
    N, c = [], []
    for a, b in zip(A, B):
        q = cam.project(a + t[:, None] * (b - a))
        assert np.all(np.isfinite(q)), "a lattice point fell behind the camera"
        m = q.mean(axis=0)
        _, _, Vt = np.linalg.svd(q - m)
        nrm = Vt[1]                                     # the normal: the least-spread direction
        N.append(nrm)
        c.append(nrm @ m)
    N, c = np.array(N), np.array(c)
    return np.linalg.lstsq(N, c, rcond=None)[0]


def _key_of(vps, axis):
    for k in vps:
        if k[1] == axis:
            return k
    raise KeyError(axis)


class ThreePointRoundTrip(unittest.TestCase):
    def test_500_random_cameras(self):
        rng = np.random.default_rng(20261125)
        worst = {"R": 0.0, "f": 0.0, "pp": 0.0}
        for cam in _random_cameras(rng, 500):
            vps = vanishing.vanishing_points(cam)
            self.assertTrue(all(v is not None for v in vps.values()))
            got = vanishing.camera_from_vanishing_points(vps, size=SIZE, eye=cam.c)
            worst["R"] = max(worst["R"], np.abs(got.R - cam.R).max())
            worst["f"] = max(worst["f"], abs(got.f - cam.f) / cam.f)
            worst["pp"] = max(worst["pp"], np.abs(got.center - cam.center).max())
        self.assertLessEqual(worst["R"], TOL_R, worst)
        self.assertLessEqual(worst["f"], TOL_F_REL, worst)
        self.assertLessEqual(worst["pp"], TOL_PP, worst)

    def test_given_center_and_f_must_agree(self):
        cam = _random_cameras(np.random.default_rng(3), 1)[0]
        vps = vanishing.vanishing_points(cam)
        ok = vanishing.camera_from_vanishing_points(vps, center=cam.center, f=cam.f)
        self.assertLess(np.abs(ok.R - cam.R).max(), TOL_R)
        with self.assertRaisesRegex(ValueError, "disagrees with the principal point"):
            vanishing.camera_from_vanishing_points(vps, center=cam.center + 3.0)
        with self.assertRaisesRegex(ValueError, "disagrees with the focal length"):
            vanishing.camera_from_vanishing_points(vps, f=cam.f * 1.01)


CHOSEN = {"-x": np.array([-650.0, 300.0]), "-z": np.array([1800.0, 340.0]), "-y": np.array([560.0, 2900.0])}


class FittedLinesMeetAtTheChosenPoints(unittest.TestCase):
    """The real property, with no round trip: draw a lattice of cubes with the built camera, fit lines
    to each axis's projected edges, and intersect them."""

    def _errors(self, chosen, built_from):
        cam = vanishing.camera_from_vanishing_points(built_from, size=SIZE, target=(1.5, 1.5, 1.5), distance=14.0)
        edges = _lattice_edges(3)
        errs = {}
        for key, v in chosen.items():
            a = "xyz".index(key[1])
            errs[key] = float(np.linalg.norm(_fitted_intersection(cam, *edges[a]) - v))
        return errs, cam

    def test_lattice_edges_converge_at_the_chosen_points(self):
        errs, cam = self._errors(CHOSEN, CHOSEN)
        self.assertEqual(vanishing.perspective_kind(cam), "three-point")
        for key, e in errs.items():
            self.assertLessEqual(e, TOL_FIT, (key, errs))

    def test_control_a_moved_point_is_caught(self):
        # CONTROL: build from a point moved 5 px; checked against the CHOSEN points, that axis must fail
        # and the other two (still where they were asked to be) must pass
        moved = dict(CHOSEN)
        moved["-z"] = CHOSEN["-z"] + np.array([3.0, 4.0])
        errs, _ = self._errors(CHOSEN, moved)
        self.assertGreater(errs["-z"], TOL_FIT, errs)
        self.assertAlmostEqual(errs["-z"], 5.0, delta=1e-6)
        self.assertLessEqual(errs["-x"], TOL_FIT, errs)
        self.assertLessEqual(errs["-y"], TOL_FIT, errs)


class TwoPoint(unittest.TestCase):
    def test_level_cameras_round_trip_and_verticals_stay_vertical(self):
        rng = np.random.default_rng(7)
        worst = {"R": 0.0, "f": 0.0, "pp": 0.0, "vert": 0.0}
        verts_a = np.array([[x, -1.0, z] for x in (-2.0, 0.0, 2.0) for z in (-2.0, 0.0, 2.0)])
        verts_b = verts_a + np.array([0.0, 3.0, 0.0])
        for n_, cam in enumerate(_random_cameras(rng, 200, level=True)):
            vps = vanishing.vanishing_points(cam)
            self.assertIsNone(vps["+y"])
            self.assertEqual(vanishing.perspective_kind(cam), "two-point")
            # half from the principal point, half from f and the picture's size
            if n_ % 2:
                got = vanishing.camera_from_vanishing_points(vps, center=cam.center, eye=cam.c)
            else:
                got = vanishing.camera_from_vanishing_points(vps, f=cam.f, size=(2 * cam.center[0], 2 * cam.center[1]),
                                                             eye=cam.c)
            worst["R"] = max(worst["R"], np.abs(got.R - cam.R).max())
            worst["f"] = max(worst["f"], abs(got.f - cam.f) / cam.f)
            worst["pp"] = max(worst["pp"], np.abs(got.center - cam.center).max())
            qa, qb = got.project(verts_a), got.project(verts_b)
            ok = np.all(np.isfinite(qa), axis=1) & np.all(np.isfinite(qb), axis=1)
            worst["vert"] = max(worst["vert"], np.abs(qa[ok, 0] - qb[ok, 0]).max(initial=0.0))
        self.assertLessEqual(worst["R"], TOL_R, worst)
        self.assertLessEqual(worst["f"], TOL_F_REL, worst)
        self.assertLessEqual(worst["pp"], TOL_PP, worst)
        self.assertLessEqual(worst["vert"], TOL_PARALLEL, worst)

    def test_chosen_points_on_a_level_horizon(self):
        vps = {"-x": (-300.0, 420.0), "-z": (1500.0, 420.0), "+y": None}
        cam = vanishing.camera_from_vanishing_points(vps, size=SIZE, target=(0, 0, 0), distance=10.0)
        self.assertEqual(cam.center.tolist(), [600.0, 420.0])          # the middle, lowered onto the horizon
        up = cam.project(np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
        self.assertLess(abs(up[1, 0] - up[0, 0]), TOL_PARALLEL)
        self.assertLess(up[1, 1], up[0, 1])                              # +y goes up the page
        edges = _lattice_edges(2, origin=(-1.0, -1.0, -1.0))
        for key in ("-x", "-z"):
            q = _fitted_intersection(cam, *edges["xyz".index(key[1])])
            self.assertLess(np.linalg.norm(q - np.array(vps[key])), TOL_FIT)

    def test_f_without_a_centre_is_ambiguous(self):
        with self.assertRaisesRegex(ValueError, "either of two places"):
            vanishing.camera_from_vanishing_points({"-x": (-300.0, 420.0), "-z": (1500.0, 420.0), "y": None}, f=700)


class OnePoint(unittest.TestCase):
    def test_frontal_camera(self):
        v = np.array([520.0, 380.0])
        cam = vanishing.camera_from_vanishing_points({"-z": v, "x": None, "y": None}, f=900, size=SIZE,
                                                     target=(0, 0, 0), distance=8.0)
        self.assertEqual(vanishing.perspective_kind(cam), "one-point")
        np.testing.assert_allclose(cam.center, v)
        edges = _lattice_edges(2, origin=(-1.0, -1.0, -1.0))
        self.assertLess(np.linalg.norm(_fitted_intersection(cam, *edges[2]) - v), TOL_FIT)
        A, B = edges[0]
        qa, qb = cam.project(A), cam.project(B)
        self.assertLess(np.abs(qa[:, 1] - qb[:, 1]).max(), TOL_PARALLEL)   # x edges horizontal
        self.assertTrue(np.all(qb[:, 0] > qa[:, 0]))                       # +x to the right
        A, B = edges[1]
        qa, qb = cam.project(A), cam.project(B)
        self.assertLess(np.abs(qa[:, 0] - qb[:, 0]).max(), TOL_PARALLEL)   # y edges vertical
        self.assertTrue(np.all(qb[:, 1] < qa[:, 1]))                       # +y up the page

    def test_shift_is_a_frame_not_a_principal_point(self):
        # a frame whose middle is away from the vanishing point is fine (the view camera's shift) ...
        cam = vanishing.camera_from_vanishing_points({"-z": (200.0, 150.0), "x": None, "y": None}, f=900, size=SIZE)
        np.testing.assert_allclose(cam.center, [200.0, 150.0])
        # ... an explicit principal point away from it is refused
        with self.assertRaisesRegex(ValueError, "principal point is the vanishing point"):
            vanishing.camera_from_vanishing_points({"-z": (200.0, 150.0), "x": None, "y": None}, f=900,
                                                   center=(600.0, 450.0))

    def test_f_required(self):
        with self.assertRaisesRegex(ValueError, "give f"):
            vanishing.camera_from_vanishing_points({"-z": (200.0, 150.0), "x": None, "y": None})


class Refusals(unittest.TestCase):
    def test_obtuse_triangle(self):
        with self.assertRaisesRegex(ValueError, r"always form an ACUTE triangle.*angle at '-y'"):
            vanishing.camera_from_vanishing_points({"-x": (-500.0, 300.0), "-z": (1700.0, 300.0), "-y": (600.0, 500.0)})

    def test_centre_not_between_the_points(self):
        with self.assertRaisesRegex(ValueError, "does not fall between the two vanishing points"):
            vanishing.camera_from_vanishing_points({"-x": (700.0, 420.0), "-z": (1500.0, 420.0), "+y": None},
                                                   size=SIZE)

    def test_centre_off_the_line(self):
        with self.assertRaisesRegex(ValueError, "off the line through"):
            vanishing.camera_from_vanishing_points({"-x": (-300.0, 420.0), "-z": (1500.0, 420.0), "+y": None},
                                                   center=(600.0, 450.0))

    def test_left_handed_signs(self):
        flipped = dict(CHOSEN)
        flipped["+z"] = flipped.pop("-z")
        with self.assertRaisesRegex(ValueError, r"LEFT-handed.*flip exactly one key"):
            vanishing.camera_from_vanishing_points(flipped)
        with self.assertRaisesRegex(ValueError, r"LEFT-handed.*'\+z' -> '-z'"):
            vanishing.camera_from_vanishing_points({"+z": (600.0, 450.0), "x": None, "y": None}, f=800)

    def test_missing_axis(self):
        with self.assertRaisesRegex(ValueError, "missing axis 'y'"):
            vanishing.camera_from_vanishing_points({"-x": (-300.0, 420.0), "-z": (1500.0, 420.0)})

    def test_zero_finite_points(self):
        with self.assertRaisesRegex(ValueError, "parallel .*projection, not a pinhole"):
            vanishing.camera_from_vanishing_points({"x": None, "y": None, "z": None}, f=800)

    def test_axis_given_twice_and_bad_key(self):
        with self.assertRaisesRegex(ValueError, "given twice"):
            vanishing.camera_from_vanishing_points({"x": None, "-x": (0.0, 0.0), "y": None, "z": None})
        with self.assertRaisesRegex(ValueError, "unknown vanishing point key"):
            vanishing.camera_from_vanishing_points({"+w": None, "y": None, "z": None})


class KindAndHorizon(unittest.TestCase):
    def test_perspective_kind(self):
        three = vanishing.camera_from_vanishing_points(CHOSEN)
        two = vanishing.camera_from_vanishing_points({"-x": (-300.0, 420.0), "-z": (1500.0, 420.0), "y": None},
                                                     size=SIZE)
        one = vanishing.camera_from_vanishing_points({"-z": (600.0, 450.0), "x": None, "y": None}, f=800)
        ortho = Camera(R=three.R, c=(0.0, 0.0, 0.0), lens="orthographic", f=50.0, size=SIZE)
        self.assertEqual([vanishing.perspective_kind(c) for c in (one, two, three, ortho)],
                         ["one-point", "two-point", "three-point", "parallel"])
        self.assertTrue(all(v is None for v in vanishing.vanishing_points(ortho).values()))

    def test_horizon_through_horizontal_vanishing_points(self):
        rng = np.random.default_rng(11)
        dirs = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 2.0], [-3.0, 0.0, 1.0]])
        worst = 0.0
        for cam in _random_cameras(rng, 50):
            q0, dq = vanishing.horizon(cam)
            self.assertAlmostEqual(float(np.linalg.norm(dq)), 1.0, places=12)
            for v in vanishing.vanishing_points(cam, dirs).values():
                if v is None:
                    continue
                r = v - q0
                worst = max(worst, abs(r[0] * dq[1] - r[1] * dq[0]) / max(1.0, np.linalg.norm(r)))
        self.assertLess(worst, 1e-9)
        down = Camera.look_at((0, 10, 0), (0, 0, 0), up=(0, 0, -1), f=800)
        self.assertIsNone(vanishing.horizon(down))


from structural3d import scene_nd as nd  # noqa: E402


class Fitted(unittest.TestCase):
    """camera_fitted_to_vanishing_points: the nearest pinhole to points that were measured (an item of the library's v1 list).

    The construction needs its facts to agree to 1e-6 of f, so measured points with a known principal
    point were refused every time (300 of 300 at 2 px of noise). Expectations are computed from the
    true camera; the controls are the construction refusing the same input, and the orthocentre route
    (no principal point given), which the fit must beat when the principal point is known."""

    SIZE_F = (832, 1216)

    @staticmethod
    def _truth(rng):
        eye = np.array([rng.uniform(2, 6) * rng.choice([-1, 1]), rng.uniform(1.5, 5), rng.uniform(3, 8)])
        return nd.Camera.look_at(eye, [0, rng.uniform(0, 1), 0], fov=rng.uniform(35, 70), size=Fitted.SIZE_F)

    @staticmethod
    def _rot_err(Ra, Rb):
        return float(np.degrees(np.arccos(np.clip((np.trace(Ra @ Rb.T) - 1) / 2, -1, 1))))

    def test_clean_points_give_the_construction_s_camera(self):
        rng = np.random.default_rng(5)
        for _ in range(20):
            cam = self._truth(rng)
            vps = nd.vanishing_points(cam)
            got = nd.camera_fitted_to_vanishing_points(vps, size=self.SIZE_F)
            self.assertLess(np.abs(got["camera"].R - cam.R).max(), 1e-9)       # (an arccos of a trace bottoms out at 1e-6 degrees)
            self.assertAlmostEqual(got["f"] / cam.f, 1.0, places=9)
            self.assertTrue(got["exact"])
            self.assertLess(got["max_residual_deg"], 1e-5)
            self.assertLess(max(got["moved"].values()), 1e-5)
            self.assertEqual(got["kind"], "three-point")
            self.assertEqual(got["center_source"], "size")

    def test_measured_points_are_fitted_where_the_construction_refuses(self):
        rng = np.random.default_rng(1201)
        fit, ortho, refused = [], [], 0
        for _ in range(120):
            cam = self._truth(rng)
            vps = nd.vanishing_points(cam)
            noisy = {k: v + 10.0 * rng.standard_normal(2) for k, v in vps.items()}
            with self.assertRaises(ValueError):                  # CONTROL: the construction cannot take them
                nd.camera_from_vanishing_points(noisy, size=self.SIZE_F, center=np.array(self.SIZE_F) / 2.0)
            got = nd.camera_fitted_to_vanishing_points(noisy, size=self.SIZE_F)
            self.assertFalse(got["exact"])
            self.assertGreater(got["max_residual_deg"], 0.0)
            self.assertLess(got["max_residual_deg"], 5.0)        # ten pixels of noise is not "probably wrong"
            self.assertEqual(got["cautions"], [])
            fit.append(self._rot_err(got["camera"].R, cam.R))
            try:
                ortho.append(self._rot_err(nd.camera_from_vanishing_points(noisy).R, cam.R))
            except ValueError:
                refused += 1
        sys.stderr.write("fitted: median %.3f, p95 %.3f deg | orthocentre route: median %.3f, p95 %.3f deg, refused %d\n" % (
            np.median(fit), np.percentile(fit, 95), np.median(ortho), np.percentile(ortho, 95), refused))
        self.assertLess(np.median(fit), 0.6)                     # measured 0.36 at 10 px
        self.assertLess(np.percentile(fit, 95), 1.5)             # measured 0.78
        self.assertLess(np.median(fit), np.median(ortho))        # knowing the principal point must help
        self.assertLess(np.percentile(fit, 95), np.percentile(ortho, 95))

    def test_the_report_says_how_far_the_points_were_moved(self):
        cam = nd.Camera.look_at([4, 3, 6], [0, 0.5, 0], fov=50, size=self.SIZE_F)
        vps = nd.vanishing_points(cam)
        key = sorted(vps)[0]
        moved = dict(vps)
        moved[key] = vps[key] + np.array([40.0, -25.0])
        got = nd.camera_fitted_to_vanishing_points(moved, size=self.SIZE_F)
        self.assertEqual(set(got["moved"]), set(vps))
        self.assertGreater(got["moved"][key], 1.0)
        self.assertLess(got["moved"][key], np.hypot(40.0, 25.0) + 1e-9 + max(got["moved"].values()))
        back = nd.vanishing_points(got["camera"])
        for k in vps:                                            # "fitted" is what the camera really shows
            np.testing.assert_allclose(got["fitted"][k], back[k], atol=1e-6)
        self.assertEqual(len(got["f_pairs"]), 3)
        self.assertGreater(got["f_spread"], 0.0)

    def test_an_obtuse_triangle_needs_a_principal_point_and_gets_a_caution(self):
        vps = {"+x": [2600.0, 500.0], "-z": [-1500.0, 560.0], "-y": [420.0, 700.0]}       # nearly a line: obtuse at -y
        with self.assertRaisesRegex(ValueError, "give .size."):
            nd.camera_fitted_to_vanishing_points(vps)
        try:
            got = nd.camera_fitted_to_vanishing_points(vps, size=self.SIZE_F)
        except ValueError as e:                                  # with this principal point there may be no camera at all
            self.assertIn("focal length", str(e))
        else:
            self.assertGreater(got["max_residual_deg"], 5.0)
            self.assertTrue(any("probably wrong" in c for c in got["cautions"]))

    def test_two_point_moves_a_centre_onto_the_line_and_says_so(self):
        vps = {"+x": [1500.0, 580.0], "-z": [-700.0, 600.0], "y": None}
        with self.assertRaises(ValueError):                      # CONTROL: the construction refuses a centre off the line
            nd.camera_from_vanishing_points(vps, center=[416.0, 640.0])
        got = nd.camera_fitted_to_vanishing_points(vps, center=[416.0, 640.0])
        self.assertEqual(got["kind"], "two-point")
        self.assertGreater(got["center_moved"], 10.0)
        self.assertTrue(any("moved" in c for c in got["cautions"]))
        self.assertIsNone(got["fitted"]["+y"])                    # the axis said to be parallel stays parallel
        np.testing.assert_allclose(got["fitted"]["+x"], vps["+x"], atol=1e-6)
        np.testing.assert_allclose(got["fitted"]["-z"], vps["-z"], atol=1e-6)
        on = nd.camera_fitted_to_vanishing_points(vps, center=got["center"])
        self.assertTrue(on["exact"])
        self.assertLess(on["center_moved"], 1e-6)

    def test_a_given_f_is_kept_and_left_handed_keys_are_refused(self):
        cam = nd.Camera.look_at([4, 3, 6], [0, 0.5, 0], fov=50, size=self.SIZE_F)
        vps = nd.vanishing_points(cam)
        noisy = {k: v + 3.0 for k, v in vps.items()}
        got = nd.camera_fitted_to_vanishing_points(noisy, size=self.SIZE_F, f=cam.f)
        self.assertEqual(got["f"], cam.f)
        self.assertLess(self._rot_err(got["camera"].R, cam.R), 1.0)
        key = sorted(noisy)[0]
        flipped = {(("-" if k[0] == "+" else "+") + k[1] if k == key else k): v for k, v in noisy.items()}
        with self.assertRaisesRegex(ValueError, "LEFT-handed"):
            nd.camera_fitted_to_vanishing_points(flipped, size=self.SIZE_F)

    def test_one_point_is_the_construction(self):
        got = nd.camera_fitted_to_vanishing_points({"-z": [416.0, 500.0], "x": None, "y": None}, size=self.SIZE_F, f=900.0)
        self.assertTrue(got["exact"])
        self.assertEqual(got["kind"], "one-point")
        np.testing.assert_allclose(got["center"], [416.0, 500.0])


if __name__ == "__main__":
    unittest.main()
