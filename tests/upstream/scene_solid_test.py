"""Tests for priv/geometry/scene_solid.py: the body-18 figure as solids, analytic ray casting, point
maps. Run as `python3 test/python/scene_solid_test.py` from the worktree root.

Truth is either a closed form (a ray down an axis of a sphere, capsule, ellipsoid, box, plane), the
solid's own implicit surface function (a hit lies on it; marching along the ray finds no earlier
inside point), or the kernel (scene_nd Camera.project / to_camera / depth, shapes.figure_volumes,
shapes.figure_visibility). Every claim has a control that would go red if the claim were vacuous.
"""
import json
import math
import os
import sys
import time
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from structural3d import scene_nd as nd  # noqa: E402
from structural3d.scene_nd import shapes as sh  # noqa: E402
from structural3d import figure_poses as fp  # noqa: E402
from structural3d import scene_solid as ss  # noqa: E402

POSES = ("stand", "wave", "walk", "sit", "kneel", "run", "hands_on_hips", "point", "crouch", "lie")
FACE = ("nose", "l_eye", "r_eye", "l_ear", "r_ear")


def figure_joints(name, stature=1.75):
    shape = fp.figure(name, stature=stature)
    return {k: np.array(v) for k, v in fp.joints(shape["pose"], shape["stature"], root=shape["root"]).items()}


def rot(axis, deg):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    th = math.radians(deg)
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


# ------------------------------------------------------------------ implicit functions (< 0 inside)

def implicit(s, P):
    P = np.atleast_2d(P)
    if s["type"] == "capsule":
        a, b, r = np.array(s["a"]), np.array(s["b"]), s["radius"]
        ab = b - a
        L2 = ab @ ab
        u = np.clip(((P - a) @ ab) / L2, 0, 1) if L2 > 0 else np.zeros(len(P))
        return np.linalg.norm(P - (a + u[:, None] * ab), axis=1) - r
    if s["type"] == "ellipsoid":
        q = ((P - np.array(s["centre"])) @ np.array(s["axes"]).T) / np.array(s["radii"])
        return np.linalg.norm(q, axis=1) - 1.0
    if s["type"] == "box":
        q = ((P - np.array(s["centre"])) @ np.array(s["axes"]).T) / np.array(s["half"])
        return np.max(np.abs(q), axis=1) - 1.0
    raise AssertionError(s["type"])


def centroid(s):
    if s["type"] == "capsule":
        return (np.array(s["a"]) + np.array(s["b"])) / 2
    return np.array(s["centre"])


def random_solids(rng):
    out = []
    for _ in range(3):
        a = rng.normal(size=3)
        out.append({"type": "capsule", "a": a.tolist(), "b": (a + rng.normal(size=3)).tolist(),
                    "radius": float(rng.uniform(0.2, 0.6))})
        A = rot(rng.normal(size=3), rng.uniform(0, 180))
        out.append({"type": "ellipsoid", "centre": rng.normal(size=3).tolist(), "axes": A.tolist(),
                    "radii": rng.uniform(0.2, 1.0, 3).tolist()})
        A = rot(rng.normal(size=3), rng.uniform(0, 180))
        out.append({"type": "box", "centre": rng.normal(size=3).tolist(), "axes": A.tolist(),
                    "half": rng.uniform(0.2, 0.8, 3).tolist()})
    return out


class ClosedForms(unittest.TestCase):
    def test_ball_closed_form_and_miss_control(self):
        ball = {"type": "capsule", "a": [0, 0, 0], "b": [0, 0, 0], "radius": 1.0}
        r = ss.raycast([ball], [[0, 0, -5], [0.6, 0, -5], [1.01, 0, -5]], [[0, 0, 1]] * 3)
        self.assertAlmostEqual(r["t"][0], 4.0, places=12)
        self.assertAlmostEqual(r["t"][1], 5.0 - 0.8, places=12)
        np.testing.assert_allclose(r["normal"][0], [0, 0, -1], atol=1e-12)
        np.testing.assert_allclose(r["normal"][1], [0.6, 0, -0.8], atol=1e-12)
        self.assertTrue(np.isinf(r["t"][2]))             # control: just outside the radius misses
        self.assertEqual(r["index"].tolist(), [0, 0, -1])
        self.assertTrue(np.all(np.isnan(r["normal"][2])) and np.all(np.isnan(r["point"][2])))

    def test_capsule_side_axis_and_cap(self):
        cap = {"type": "capsule", "a": [0, -1, 0], "b": [0, 1, 0], "radius": 0.5}
        r = ss.raycast([cap], [[-3, 0.3, 0], [0, -5, 0], [0.3, 5, 0], [-3, 1.6, 0]],
                       [[1, 0, 0], [0, 1, 0], [0, -1, 0], [1, 0, 0]])
        np.testing.assert_allclose(r["t"][:3], [2.5, 3.5, 3.6], atol=1e-12)
        np.testing.assert_allclose(r["normal"][0], [-1, 0, 0], atol=1e-12)
        np.testing.assert_allclose(r["normal"][1], [0, -1, 0], atol=1e-12)
        np.testing.assert_allclose(r["normal"][2], [0.6, 0.8, 0], atol=1e-12)
        self.assertTrue(np.isinf(r["t"][3]))             # control: passes just above the top ball

    def test_ellipsoid_rotated_along_its_axes(self):
        A = rot([1, 2, 3], 37)
        c = np.array([0.5, -0.2, 1.0])
        radii = np.array([2.0, 1.0, 0.5])
        e = {"type": "ellipsoid", "centre": c.tolist(), "axes": A.tolist(), "radii": radii.tolist()}
        for k in range(3):
            o = c + 10 * A[k]
            r = ss.raycast([e], o, -A[k])
            self.assertAlmostEqual(r["t"][0], 10 - radii[k], places=11)
            np.testing.assert_allclose(r["normal"][0], A[k], atol=1e-11)
        # control: a ray offset sideways by more than the radius across misses
        self.assertTrue(np.isinf(ss.raycast([e], c + 10 * A[2] + 1.01 * A[1], -A[2])["t"][0]))

    def test_box_rotated_along_its_axes(self):
        A = rot([0.3, 1, -0.2], 61)
        c = np.array([1.0, 2.0, -0.5])
        half = np.array([0.4, 0.7, 1.3])
        b = {"type": "box", "centre": c.tolist(), "axes": A.tolist(), "half": half.tolist()}
        for k in range(3):
            for sgn in (1, -1):
                r = ss.raycast([], c + sgn * 6 * A[k], -sgn * A[k], extras=[b])
                self.assertAlmostEqual(r["t"][0], 6 - half[k], places=11)
                np.testing.assert_allclose(r["normal"][0], sgn * A[k], atol=1e-11)
        corner_miss = c + 6 * A[0] + 1.01 * (half[1] * A[1])
        self.assertTrue(np.isinf(ss.raycast([b], corner_miss, -A[0])["t"][0]))

    def test_plane_both_sides_parallel_and_on_plane(self):
        pl = {"type": "plane", "point": [0, 1, 0], "normal": [0, 2, 0]}
        r = ss.raycast([], [[0, 3, 0], [0, -2, 0], [0, 3, 0], [0, 1, 0], [0, 3, 0]],
                       [[0, -1, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0], [1, -1, 0]], extras=[pl])
        self.assertAlmostEqual(r["t"][0], 2.0)
        self.assertAlmostEqual(r["t"][1], 3.0)
        np.testing.assert_allclose(r["normal"][0], [0, 1, 0])      # faces the origin above
        np.testing.assert_allclose(r["normal"][1], [0, -1, 0])     # faces the origin below
        self.assertTrue(np.isinf(r["t"][2]))                       # parallel
        self.assertTrue(np.isinf(r["t"][3]))                       # starts on the plane
        self.assertAlmostEqual(r["t"][4], 2 * math.sqrt(2))        # unit-direction distance
        self.assertTrue(np.isinf(ss.raycast([pl], [0, 3, 0], [0, 1, 0])["t"][0]))   # pointing away

    def test_inside_start_returns_exit_with_outward_normal(self):
        ball = {"type": "capsule", "a": [0, 0, 0], "b": [0, 0, 0], "radius": 1.0}
        box = {"type": "box", "centre": [5, 0, 0], "axes": np.eye(3).tolist(), "half": [1, 1, 1]}
        r = ss.raycast([ball, box], [[0, 0, 0], [5, 0, 0]], [[0, 0, 1], [-1, 0, 0]])
        np.testing.assert_allclose(r["t"], [1.0, 1.0])
        np.testing.assert_allclose(r["normal"], [[0, 0, 1], [-1, 0, 0]], atol=1e-12)
        self.assertEqual(r["index"].tolist(), [0, 1])

    def test_nearest_wins_and_index_runs_into_extras(self):
        far = {"type": "capsule", "a": [0, 0, 0], "b": [0, 0, 0], "radius": 1.0}
        near = {"type": "capsule", "a": [0, 0, 3], "b": [0, 0, 3], "radius": 0.5}
        pl = {"type": "plane", "point": [0, 0, 4], "normal": [0, 0, 1]}
        o = [0, 0, 10]
        self.assertEqual(ss.raycast([far, near], o, [0, 0, -1])["index"][0], 1)
        r = ss.raycast([far, near], o, [0, 0, -1], extras=[pl])
        self.assertEqual(r["index"][0], 2)
        self.assertAlmostEqual(r["t"][0], 6.0)
        self.assertEqual(ss.raycast([near, far], o, [0, 0, -1])["index"][0], 0)   # order does not decide

    def test_directions_need_not_be_unit_and_origins_broadcast(self):
        ball = {"type": "capsule", "a": [0, 0, 0], "b": [0, 0, 0], "radius": 1.0}
        d = np.array([[0, 0, 1], [0, 0, 7], [0.1, 0, 3]])
        r = ss.raycast([ball], [0, 0, -5], d)
        self.assertAlmostEqual(r["t"][0], r["t"][1])
        np.testing.assert_allclose(np.linalg.norm(r["point"][2] - [0, 0, -5]), r["t"][2])
        np.testing.assert_allclose(np.linalg.norm(r["point"], axis=1), 1.0, atol=1e-12)


class BruteForce(unittest.TestCase):
    """Random rays at random capsules, ellipsoids and boxes: every hit lies on its solid's surface
    to 1e-9, no earlier point along the ray is inside ANY solid, normals are unit, outward, and
    match the implicit function's gradient; every miss is a true miss by marching."""

    def setUp(self):
        rng = np.random.default_rng(1129)
        self.solids = random_solids(rng)
        n = 3000
        self.O = rng.normal(size=(n, 3)) * 4
        self.D = rng.normal(size=self.O.shape) * 0.3 - self.O / np.linalg.norm(self.O, axis=1, keepdims=True)
        self.r = ss.raycast(self.solids, self.O, self.D)
        self.Du = self.D / np.linalg.norm(self.D, axis=1, keepdims=True)

    def test_hits_on_surface_and_nothing_earlier(self):
        r = self.r
        hit = np.nonzero(r["index"] >= 0)[0]
        self.assertGreater(len(hit), 500)
        self.assertGreater(np.sum(r["index"] < 0), 200)
        worst = 0.0
        for k, s in enumerate(self.solids):
            sel = hit[r["index"][hit] == k]
            self.assertGreater(len(sel), 0, f"solid {k} never hit: the sample is too thin")
            worst = max(worst, float(np.max(np.abs(implicit(s, r["point"][sel])))))
        self.assertLess(worst, 1e-9)
        fr = np.linspace(0, 1, 400, endpoint=False)[1:]
        early = 0
        # a ray starting INSIDE a solid returns its exit (every point before is inside): left out here
        starts_out = [i for i in hit if all(implicit(s, self.O[i])[0] > 0 for s in self.solids)]
        self.assertGreater(len(starts_out), 500)
        for i in starts_out[:600]:
            P = self.O[i] + (r["t"][i] * fr)[:, None] * self.Du[i]
            early += sum(int(np.any(implicit(s, P) < -1e-9)) for s in self.solids)
        self.assertEqual(early, 0)
        # control: marching PAST the hit does find inside points (so the march can see them)
        i = hit[0]
        P = self.O[i] + (r["t"][i] + np.linspace(1e-6, 1e-3, 50))[:, None] * self.Du[i]
        self.assertTrue(np.any(implicit(self.solids[r["index"][i]], P) < 0))

    def test_misses_are_true_misses(self):
        miss = np.nonzero(self.r["index"] < 0)[0][:300]
        fr = np.linspace(0, 20, 4000)
        found = 0
        for i in miss:
            P = self.O[i] + fr[:, None] * self.Du[i]
            found += sum(int(np.any(implicit(s, P) < -1e-6)) for s in self.solids)
        self.assertEqual(found, 0)

    def test_normals_unit_outward_and_gradient(self):
        r = self.r
        hit = np.nonzero(r["index"] >= 0)[0]
        np.testing.assert_allclose(np.linalg.norm(r["normal"][hit], axis=1), 1.0, atol=1e-12)
        bad_out = bad_grad = 0
        for i in hit:
            s = self.solids[r["index"][i]]
            p, nv = r["point"][i], r["normal"][i]
            bad_out += int(nv @ (p - centroid(s)) <= 0)
            h = 1e-6
            g = np.array([(implicit(s, p + h * e) - implicit(s, p - h * e))[0] / (2 * h) for e in np.eye(3)])
            g /= np.linalg.norm(g)
            bad_grad += int(g @ nv < 0.999)
        self.assertEqual(bad_out, 0)
        self.assertLessEqual(bad_grad, 2)          # a box edge or corner may pick either face
        # control: entry hits face the ray (normal . direction < 0) almost always from outside
        outside = [i for i in hit if all(implicit(s, self.O[i])[0] > 0 for s in self.solids)]
        self.assertGreater(len(outside), 300)
        self.assertTrue(all(r["normal"][i] @ self.Du[i] < 0 for i in outside))


class PointMaps(unittest.TestCase):
    def setUp(self):
        self.solids = ss.figure_solids(figure_joints("wave"))
        self.floor = {"type": "plane", "point": [0, 0, 0], "normal": [0, 1, 0]}
        self.cam = nd.Camera.look_at([2.5, 1.6, 4.0], [0, 0.9, 0], fov=45, size=(160, 240))

    def test_shape_step_and_pixel_centres(self):
        pm = ss.pointmap(self.solids, self.cam, size=(161, 239), step=4, extras=[self.floor])
        self.assertEqual(pm["points"].shape, (60, 41, 3))
        self.assertEqual(pm["depth"].shape, (60, 41))
        self.assertEqual(pm["index"].dtype.kind, "i")
        hit = pm["mask"]
        self.assertTrue(hit.any() and (~hit).any())
        jj, ii = np.nonzero(hit)
        px = self.cam.project(ss.to_world(pm["points"][jj, ii], self.cam))
        np.testing.assert_allclose(px[:, 0], ii * 4 + 2.0, atol=1e-6)
        np.testing.assert_allclose(px[:, 1], jj * 4 + 2.0, atol=1e-6)

    def test_agrees_with_the_kernel(self):
        pm = ss.pointmap(self.solids, self.cam, extras=[self.floor])
        m = pm["mask"]
        self.assertGreater(m.sum(), 5000)
        self.assertTrue(np.all(np.isnan(pm["points"][~m])) and np.all(pm["index"][~m] == -1))
        jj, ii = np.nonzero(m)
        Pw = ss.to_world(pm["points"][m], self.cam)
        px = self.cam.project(Pw)
        self.assertLess(np.max(np.abs(px - np.stack([ii + 0.5, jj + 0.5], 1))), 1e-6)
        np.testing.assert_allclose(self.cam.to_camera(Pw), pm["points"][m], atol=1e-12)
        np.testing.assert_allclose(self.cam.to_camera(Pw)[:, 2], pm["depth"][m], atol=1e-12)
        np.testing.assert_allclose(self.cam.depth(Pw), np.linalg.norm(pm["points"][m], axis=1), atol=1e-12)
        # camera frame is right / down / forward: y / z and x / z are the pixel's offset over f
        P = pm["points"][m]
        f = self.cam.f
        np.testing.assert_allclose(P[:, 0] / P[:, 2], (ii + 0.5 - 80) / f, atol=1e-12)
        np.testing.assert_allclose(P[:, 1] / P[:, 2], (jj + 0.5 - 120) / f, atol=1e-12)
        self.assertTrue(np.all(P[:, 2] > 0))
        floor_px = pm["index"] == len(self.solids)
        self.assertTrue(floor_px.any())
        # normals: unit, in the camera frame, facing the camera (entry hits)
        nrm = pm["normal"][m]
        np.testing.assert_allclose(np.linalg.norm(nrm, axis=1), 1.0, atol=1e-12)
        self.assertTrue(np.all(np.einsum("ij,ij->i", nrm, pm["points"][m]) < 1e-9))
        np.testing.assert_allclose(nrm[floor_px[m]], np.tile(self.cam.R @ [0, 1, 0], (floor_px.sum(), 1)), atol=1e-12)

    def test_floor_depth_closed_form(self):
        cam = nd.Camera.look_at([0, 2, 0], [0, 2, 5], fov=60, size=(64, 48))    # level
        pm = ss.pointmap([], cam, extras=[self.floor])
        j, i = 40, 10
        o, d = cam.unproject(np.array([i + 0.5, j + 0.5]))
        t = 2.0 / -d[1]
        np.testing.assert_allclose(pm["points"][j, i], cam.to_camera(o + t * d), atol=1e-12)
        self.assertFalse(pm["mask"][:24].any())         # control: the top half looks at the sky
        self.assertTrue(pm["mask"][24:].all())

    def test_fisheye_lens_also_agrees(self):
        cam = nd.Camera.look_at([0.0, 1.0, 1.2], [0, 0.9, 0], lens="equidistant", fov=340, size=(120, 120))
        pm = ss.pointmap(self.solids, cam, extras=[self.floor])
        m = pm["mask"]
        self.assertGreater(m.sum(), 1000)
        jj, ii = np.nonzero(m)
        px = cam.project(ss.to_world(pm["points"][m], cam))
        self.assertLess(np.max(np.abs(px - np.stack([ii + 0.5, jj + 0.5], 1))), 1e-6)
        self.assertTrue(np.any(pm["depth"][m] < 0))     # a 340-degree lens sees behind the eye: z < 0
        # the corner is outside the image circle (r > pi f). The lens itself now gives it no line of
        # sight (it used to wrap it to a direction that projects elsewhere, which this test pinned,
        # and pointmap's own round trip check was the only guard); pointmap gives it no ray either way
        o, d = cam.unproject(np.array([0.5, 0.5]))
        self.assertTrue(np.all(np.isnan(d)), d)
        self.assertFalse(pm["mask"][0, 0])
        self.assertTrue(np.all(np.isnan(pm["rays"][0, 0])))

    def test_orthographic_camera(self):
        cam = nd.Camera.look_at([0, 1, 10], [0, 1, 0], lens="orthographic", f=40, size=(80, 80))
        ball = {"type": "capsule", "a": [0, 1, 0], "b": [0, 1, 0], "radius": 0.5}
        pm = ss.pointmap([ball], cam)
        self.assertAlmostEqual(pm["depth"][40, 40], 9.5 + 0.5 - math.sqrt(0.25 - (0.5 / 40) ** 2 * 2), places=9)
        self.assertEqual(int(pm["mask"].sum()), int(np.sum(((np.arange(80) + 0.5 - 40)[:, None] ** 2
                                                            + (np.arange(80) + 0.5 - 40)[None] ** 2) < 400)))

    def test_bad_camera_size_step(self):
        cam4 = nd.Camera.look_at([0, 0, 0, 5], [0, 0, 0, 0], fov=50, size=(10, 10, 10))
        chain = nd.Chain([cam4, self.cam])
        for bad in (chain, cam4, "camera"):
            with self.assertRaisesRegex(ValueError, "3D"):
                ss.pointmap(self.solids, bad)
        with self.assertRaisesRegex(ValueError, "step"):
            ss.pointmap(self.solids, self.cam, step=0)
        with self.assertRaisesRegex(ValueError, "size"):
            ss.pointmap(self.solids, self.cam, size=(10, -1))
        with self.assertRaisesRegex(ValueError, "size"):
            ss.pointmap(self.solids, nd.Camera.look_at([0, 0, 5], [0, 0, 0], f=100))

    def test_to_world_to_camera_roundtrip_keeps_nan(self):
        X = np.random.default_rng(3).normal(size=(4, 5, 3))
        X[1, 2] = np.nan
        Y = ss.to_camera(X, self.cam)
        np.testing.assert_allclose(Y, self.cam.to_camera(X), atol=1e-12)
        back = ss.to_world(Y, self.cam)
        self.assertTrue(np.all(np.isnan(back[1, 2])))
        np.testing.assert_allclose(back[~np.isnan(X)], X[~np.isnan(X)], atol=1e-12)
        with self.assertRaisesRegex(ValueError, r"\(\.\.\., 3\)"):
            ss.to_world(np.zeros((4, 2)), self.cam)


class Sampling(unittest.TestCase):
    def setUp(self):
        self.solids = ss.figure_solids(figure_joints("stand"))
        self.floor = {"type": "plane", "point": [0, 0, 0], "normal": [0, 1, 0]}
        self.cam = nd.Camera.look_at([0, 1.2, 4.0], [0, 0.9, 0], fov=40, size=(200, 300))
        self.pm = ss.pointmap(self.solids, self.cam, step=2, extras=[self.floor])

    def test_window0_reads_the_pixel_and_handles_step(self):
        pm = self.pm
        xy = np.array([[100.3, 150.9], [101.9, 151.2], [-1, 10], [200.0, 10], [10, 5]])
        s = ss.sample(pm, xy)
        np.testing.assert_allclose(s["point"][0], pm["points"][75, 50])
        np.testing.assert_allclose(s["point"][1], pm["points"][75, 50])      # same 2 x 2 block
        self.assertEqual(s["hit"].tolist(), [True, True, False, False, False])  # sky at the top
        self.assertEqual(s["index"][2], -1)
        self.assertTrue(np.isnan(s["depth"][3]))
        self.assertEqual(s["index"][0], pm["index"][75, 50])

    def test_window_median_resists_one_outlier(self):
        pm = dict(self.pm)
        pm["depth"] = pm["depth"].copy()
        pm["points"] = pm["points"].copy()
        j, i = 75, 50
        true = pm["depth"][j, i]
        pm["depth"][j, i] = 99.0
        pm["points"][j, i] = pm["points"][j, i] * 99.0 / true
        xy = [[i * 2 + 1, j * 2 + 1]]
        self.assertAlmostEqual(ss.sample(pm, xy)["depth"][0], 99.0)            # control: window 0 sees it
        s = ss.sample(pm, xy, window=1)
        self.assertLess(abs(s["depth"][0] - true), 0.02)
        # the point is the centre ray carried to the median depth
        ray = self.pm["rays"][j, i]
        np.testing.assert_allclose(s["point"][0], ray * s["depth"][0] / ray[2], atol=1e-12)
        np.testing.assert_allclose(s["point"][0][2], s["depth"][0])

    def test_window_at_silhouette_and_sky(self):
        jj, ii = np.nonzero(~self.pm["mask"][:, :])
        s = ss.sample(self.pm, [[1, 1]], window=2)
        self.assertFalse(s["hit"][0])
        # an empty pixel beside hit pixels: window 0 misses, window 1 reads the neighbours
        m = self.pm["mask"]
        edge = np.nonzero(~m[1:-1, 1:-1] & (m[2:, 1:-1] | m[:-2, 1:-1] | m[1:-1, 2:] | m[1:-1, :-2]))
        j, i = edge[0][0] + 1, edge[1][0] + 1
        xy = [[i * 2 + 1, j * 2 + 1]]
        self.assertFalse(ss.sample(self.pm, xy)["hit"][0])
        s = ss.sample(self.pm, xy, window=1)
        self.assertTrue(s["hit"][0])
        self.assertGreaterEqual(s["index"][0], 0)

    def test_bad_input(self):
        with self.assertRaisesRegex(ValueError, "keys"):
            ss.sample({"depth": 1}, [[0, 0]])
        with self.assertRaisesRegex(ValueError, r"\(n, 2\)"):
            ss.sample(self.pm, [[0, 0, 0]])
        with self.assertRaisesRegex(ValueError, "window"):
            ss.sample(self.pm, [[0, 0]], window=-1)


class FigureSolids(unittest.TestCase):
    def test_parts_types_order_and_json(self):
        S = ss.figure_solids(figure_joints("stand"))
        self.assertEqual([s["part"] for s in S], list(ss.PARTS))
        self.assertEqual({s["part"]: s["type"] for s in S if s["type"] == "ellipsoid"}.keys(), {"head", "trunk"})
        self.assertEqual(json.loads(json.dumps(S)), S)

    def test_radii_at_stature_175(self):
        S = {s["part"]: s for s in ss.figure_solids(figure_joints("stand", 1.75))}
        want = {"l_upper_arm": 0.045, "r_forearm": 0.035, "l_thigh": 0.075, "r_shin": 0.048, "neck": 0.050}
        for p, r in want.items():
            self.assertAlmostEqual(S[p]["radius"], r, delta=0.0005, msg=p)
        # the soles rest on the floor (the figure stands with its soles at y = 0)
        for p in ("l_foot", "r_foot"):
            low = min(S[p]["a"][1], S[p]["b"][1]) - S[p]["radius"]
            self.assertAlmostEqual(low, 0.0, places=9)
            self.assertGreater(S[p]["b"][2] - S[p]["a"][2], 0.15)          # toes point forward (+z)

    def test_head_and_trunk_are_the_kernels_volumes(self):
        J = figure_joints("walk")
        vol = sh.figure_volumes(J)
        S = {s["part"]: s for s in ss.figure_solids(J, build=1.3)}
        np.testing.assert_allclose(S["head"]["centre"], vol["head"]["centre"])
        np.testing.assert_allclose(S["head"]["radii"], vol["head"]["radii"])          # build: not the head
        np.testing.assert_allclose(S["trunk"]["axes"], vol["trunk"]["axes"])
        np.testing.assert_allclose(S["trunk"]["radii"], vol["trunk"]["radii"] * [1.3, 1.0, 1.3])

    def test_build_scales_radii_not_lengths(self):
        J = figure_joints("run")
        a = {s["part"]: s for s in ss.figure_solids(J)}
        b = {s["part"]: s for s in ss.figure_solids(J, build=0.8)}
        for p in ss.PARTS:
            if a[p]["type"] == "capsule":
                self.assertAlmostEqual(b[p]["radius"], 0.8 * a[p]["radius"], places=12)
                if p not in ("l_foot", "r_foot"):
                    np.testing.assert_allclose(b[p]["a"], a[p]["a"])
                    np.testing.assert_allclose(b[p]["b"], a[p]["b"])

    def test_every_body_joint_inside_or_near_a_solid(self):
        n = 0
        for name in POSES:
            for stature in (1.75, 1.2):
                J = figure_joints(name, stature)
                S = ss.figure_solids(J)
                for k, p in J.items():
                    if k in FACE:
                        continue
                    d = min(float(implicit(s, p)[0]) * (min(s["radii"]) if s["type"] == "ellipsoid" else 1)
                            for s in S)
                    self.assertLess(d, 0.01 * stature / 1.75, f"{name} {stature} {k}")
                    n += 1
                # control: a point half a metre in front of the chest is in no solid
                f = sh.figure_facing(J)
                p = (J["neck"] + J["r_hip"]) / 2 + 0.5 * stature / 1.75 * f
                self.assertGreater(min(float(implicit(s, p)[0]) for s in S), 0.1, name)
        self.assertEqual(n, len(POSES) * 2 * 13)

    def test_scale_and_translation_equivariance(self):
        J = figure_joints("wave")
        A = ss.figure_solids(J)
        shift = np.array([1.0, -2.0, 0.5])
        B = ss.figure_solids({k: 2.0 * v + shift for k, v in J.items()})
        self.assertEqual([s["part"] for s in A], [s["part"] for s in B])
        for a, b in zip(A, B):
            if a["type"] == "capsule":
                np.testing.assert_allclose(b["a"], 2 * np.array(a["a"]) + shift, atol=1e-12)
                np.testing.assert_allclose(b["b"], 2 * np.array(a["b"]) + shift, atol=1e-12)
                self.assertAlmostEqual(b["radius"], 2 * a["radius"], places=12)
            else:
                np.testing.assert_allclose(b["centre"], 2 * np.array(a["centre"]) + shift, atol=1e-12)
                np.testing.assert_allclose(b["radii"], 2 * np.array(a["radii"]), atol=1e-12)
                np.testing.assert_allclose(b["axes"], a["axes"], atol=1e-12)

    def test_rotation_and_mirror_equivariance(self):
        for name in ("wave", "walk", "kneel"):
            J = figure_joints(name)
            A = ss.figure_solids(J)
            for M in (rot([0.2, 1, 0.1], 70), np.diag([-1.0, 1, 1])):     # a turn, then x -> -x
                B = ss.figure_solids({k: M @ v for k, v in J.items()})
                self.assertEqual([s["part"] for s in A], [s["part"] for s in B])
                for a, b in zip(A, B):
                    if a["type"] == "capsule":
                        np.testing.assert_allclose(b["a"], M @ a["a"], atol=1e-12, err_msg=f"{name} {a['part']}")
                        np.testing.assert_allclose(b["b"], M @ a["b"], atol=1e-12, err_msg=f"{name} {a['part']}")
                    else:
                        np.testing.assert_allclose(b["centre"], M @ a["centre"], atol=1e-12)
                        np.testing.assert_allclose(b["radii"], a["radii"], atol=1e-12)
                        # each axis maps to the mirrored axis up to its sign
                        dots = np.abs(np.einsum("ij,ij->i", np.array(b["axes"]), np.array(a["axes"]) @ M.T))
                        np.testing.assert_allclose(dots, 1.0, atol=1e-12)

    def test_foot_follows_facing_and_kneeling_fallback(self):
        J = figure_joints("stand")
        M = rot([0, 1, 0], 90)                          # facing +z -> +x
        S = {s["part"]: s for s in ss.figure_solids({k: M @ v for k, v in J.items()})}
        d = np.array(S["l_foot"]["b"]) - S["l_foot"]["a"]
        np.testing.assert_allclose(d / np.linalg.norm(d), [1, 0, 0], atol=1e-12)
        K = figure_joints("kneel")
        S = {s["part"]: s for s in ss.figure_solids(K)}
        for side in ("l_", "r_"):
            shin = K[side + "ankle"] - K[side + "knee"]
            foot = np.array(S[side + "foot"]["b"]) - S[side + "foot"]["a"]
            self.assertLess(abs(shin @ foot) / np.linalg.norm(shin) / np.linalg.norm(foot), 1e-9)
        # no facing (no shoulders) and a straight leg: a pointed foot along the shin, no exception
        S = {s["part"]: s for s in ss.figure_solids({k: J[k] for k in ("l_knee", "l_ankle")})}
        foot = np.array(S["l_foot"]["b"]) - S["l_foot"]["a"]
        self.assertGreater(foot @ (J["l_ankle"] - J["l_knee"]), 0)
        self.assertEqual(list(S), ["l_shin", "l_foot"])

    def test_missing_joints_drop_parts_never_raise(self):
        J = figure_joints("wave")
        full = [s["part"] for s in ss.figure_solids(J)]
        need = {"l_wrist": {"l_forearm", "l_hand"}, "r_knee": {"r_thigh", "r_shin", "r_foot"},
                "l_ear": {"head", "neck"}, "neck": {"head", "neck", "trunk"}, "l_shoulder": {"trunk", "l_upper_arm"}}
        for k in sh.BODY18_JOINTS:
            sub = {n: v for n, v in J.items() if n != k}
            got = set(s["part"] for s in ss.figure_solids(sub))
            if k in need:
                self.assertEqual(set(full) - got, need[k], k)
        self.assertEqual(ss.figure_solids({}), [])
        nan = dict(J, l_wrist=[np.nan] * 3, r_wrist=None, pelvis=[0, 1, 0])
        got = set(s["part"] for s in ss.figure_solids(nan))
        self.assertEqual(set(full) - got, {"l_forearm", "l_hand", "r_forearm", "r_hand"})
        same = dict(J)
        same["r_elbow"] = same["r_wrist"]               # a zero-length forearm is left out
        self.assertNotIn("r_forearm", [s["part"] for s in ss.figure_solids(same)])

    def test_bad_figure_input(self):
        J = figure_joints("stand")
        with self.assertRaisesRegex(ValueError, r"\[x, y, z\]"):
            ss.figure_solids(dict(J, l_knee=[0, 1]))
        with self.assertRaisesRegex(ValueError, "dict"):
            ss.figure_solids([1, 2, 3])
        for b in (0, -1, float("nan"), "big", True):
            with self.assertRaisesRegex(ValueError, "build"):
                ss.figure_solids(J, build=b)


class Visibility(unittest.TestCase):
    """The kernel's figure_visibility says a joint is hidden "behind the trunk/head" when its sight
    line runs inside that ellipsoid for more than HIDDEN_DEPTH (0.5) of the depth radius before it
    arrives; it ignores the limbs, and knows nothing about where the line first meets the body. Ours
    adds: the analytic FIRST hit along that same sight line lies in front of the joint (by at least
    the kernel's margin, on the head / trunk solids alone), still does with the whole body, and the
    limbs hide things the kernel cannot (a forearm across the chest)."""

    def test_kernel_hidden_joints_have_a_nearer_hit(self):
        cases = 0
        visible_free = 0
        for name in ("stand", "wave", "walk", "hands_on_hips", "point", "sit"):
            J = figure_joints(name)
            S = ss.figure_solids(J)
            ht = [s for s in S if s["part"] in ("head", "trunk")]
            for eye in ([4, 1.4, 0.3], [-4, 1.0, -0.5], [2.5, 2.2, -3], [-3, 0.8, -3], [0, 1.4, 4]):
                vis = sh.figure_visibility(J, eye=eye)
                for k in sh.BODY18_JOINTS:
                    if k in FACE or k == "neck":
                        continue
                    dist = float(np.linalg.norm(J[k] - eye))
                    r_ht = ss.raycast(ht, eye, J[k] - eye)
                    why = vis["why"].get(k, "")
                    if why.startswith("behind the"):
                        part = why.split()[-1]
                        rz = [s for s in ht if s["part"] == part][0]["radii"][2]
                        self.assertLessEqual(r_ht["t"][0], dist - 0.5 * rz + 1e-9, f"{name} {eye} {k}")
                        self.assertLess(ss.raycast(S, eye, J[k] - eye)["t"][0], dist)
                        cases += 1
                    elif not (r_ht["t"][0] < dist - 1e-6):
                        visible_free += 1          # control: seen joints with nothing in front exist
        self.assertGreaterEqual(cases, 10)
        self.assertGreaterEqual(visible_free, 50)

    def test_forearm_across_the_chest_hides_the_trunk(self):
        J = figure_joints("stand")
        pose = {"r_shoulder": [-0.15, -1, 0.35], "r_elbow": [1, 0.15, 0.25]}
        Jx = {k: np.array(v) for k, v in fp.joints(pose, 1.75, root=[0, 0.9275, 0]).items()}
        S = ss.figure_solids(Jx)
        mid = (Jx["r_elbow"] + Jx["r_wrist"]) / 2
        eye = np.array([mid[0], mid[1], 4.0])
        r = ss.raycast(S, eye, [0, 0, -1])
        self.assertEqual(S[r["index"][0]]["part"], "r_forearm")
        ht = [s for s in S if s["part"] == "trunk"]
        r2 = ss.raycast(ht, eye, [0, 0, -1])
        self.assertTrue(np.isfinite(r2["t"][0]) and r2["t"][0] > r["t"][0])   # the trunk is behind it
        self.assertIsNotNone(J)


class BadInput(unittest.TestCase):
    ball = {"type": "capsule", "a": [0, 0, 0], "b": [0, 0, 0], "radius": 1.0}

    def test_ray_shapes_and_zero_direction(self):
        with self.assertRaisesRegex(ValueError, r"\(n, 3\)"):
            ss.raycast([self.ball], [[0, 0]], [[0, 0, 1]])
        with self.assertRaisesRegex(ValueError, "same number of rows"):
            ss.raycast([self.ball], np.zeros((2, 3)), np.ones((3, 3)))
        with self.assertRaisesRegex(ValueError, r"directions\[1\] has zero length"):
            ss.raycast([self.ball], [0, 0, -5], [[0, 0, 1], [0, 0, 0]])
        with self.assertRaisesRegex(ValueError, "finite"):
            ss.raycast([self.ball], [0, 0, np.nan], [0, 0, 1])

    def test_bad_solids_name_what_is_valid(self):
        o, d = [0, 0, -5], [0, 0, 1]
        with self.assertRaisesRegex(ValueError, "capsule, ellipsoid, box, plane"):
            ss.raycast([{"type": "cone"}], o, d)
        with self.assertRaisesRegex(ValueError, "radius"):
            ss.raycast([dict(self.ball, radius=0)], o, d)
        with self.assertRaisesRegex(ValueError, "orthonormal"):
            ss.raycast([], o, d, extras=[{"type": "box", "centre": [0, 0, 0], "axes": [[1, 0, 0], [1, 0, 0], [0, 0, 1]],
                                          "half": [1, 1, 1]}])
        with self.assertRaisesRegex(ValueError, "radii"):
            ss.raycast([{"type": "ellipsoid", "centre": [0, 0, 0], "axes": np.eye(3).tolist(), "radii": [1, 0, 1]}], o, d)
        with self.assertRaisesRegex(ValueError, "normal"):
            ss.raycast([], o, d, extras=[{"type": "plane", "point": [0, 0, 0], "normal": [0, 0, 0]}])
        with self.assertRaisesRegex(ValueError, "'b'"):
            ss.raycast([{"type": "capsule", "a": [0, 0, 0], "radius": 1}], o, d)
        with self.assertRaisesRegex(ValueError, "LISTS"):
            ss.raycast(self.ball, o, d)


class Performance(unittest.TestCase):
    def test_200k_rays_full_figure(self):
        S = ss.figure_solids(figure_joints("walk"))
        floor = {"type": "plane", "point": [0, 0, 0], "normal": [0, 1, 0]}
        rng = np.random.default_rng(5)
        n = 200_000
        D = np.column_stack([rng.uniform(-0.15, 0.15, n), rng.uniform(-0.25, 0.1, n), -np.ones(n)])
        t0 = time.time()
        r = ss.raycast(S, [0, 1.0, 4.0], D, extras=[floor])
        dt = time.time() - t0
        self.assertEqual(r["t"].shape, (n,))
        self.assertGreater(np.mean(r["index"] >= 0), 0.3)
        self.assertGreater(np.mean(r["index"] < len(S)) - np.mean(r["index"] < 0), 0.05)   # the body is hit
        self.assertLess(dt, 5.0, f"{dt:.2f} s")


if __name__ == "__main__":
    unittest.main(verbosity=1)
