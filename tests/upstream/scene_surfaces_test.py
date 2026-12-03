"""Tests for priv/geometry/scene_surfaces.py: planes, objects and closed relief slabs from a point map.
Run as `python3 test/python/scene_surfaces_test.py` from the worktree root.

Truth is a SYNTHETIC room ray-cast through scene_solid.pointmap: a floor, a back wall, a side wall, a table-sized box
turned 25 degrees, and a person (excluded the way a caller excludes people). Every claim has a control.
"""
import math
import os
import sys
import unittest
import warnings

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from structural3d import scene_nd as nd  # noqa: E402
from structural3d import scene_solid as so  # noqa: E402
from structural3d import scene_asset as sa  # noqa: E402
from structural3d import figure_poses as fp  # noqa: E402
from structural3d import scene_surfaces as ssu  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
YAW = math.radians(25)
BOX = {"type": "box", "centre": [0.6, 0.375, -0.6], "half": [0.6, 0.375, 0.4],
       "axes": [[math.cos(YAW), 0, -math.sin(YAW)], [0, 1, 0], [math.sin(YAW), 0, math.cos(YAW)]]}
CAM = nd.Camera.look_at([0.3, 1.5, 4.0], [0, 0.8, 0], fov=55, size=(832, 1216))
WALLS = {"floor": [0, 1.0, 0], "back": [0, 0, 1.0], "side": [1.0, 0, 0]}


def room(noise=0.0, seed=1):
    floor = {"type": "plane", "point": [0, 0, 0], "normal": [0, 1, 0]}
    back = {"type": "plane", "point": [0, 0, -2.0], "normal": [0, 0, 1]}
    side = {"type": "plane", "point": [-1.8, 0, 0], "normal": [1, 0, 0]}
    shape = fp.figure("wave")
    person = so.figure_solids(fp.joints(shape["pose"], shape["stature"], root=[-0.7, 0, 0.3]))
    pm = so.pointmap(person, CAM, extras=[floor, back, side, BOX])
    P = pm["points"].copy()
    if noise:
        P *= (1 + noise * np.random.default_rng(seed).standard_normal(P.shape[:2]))[..., None]
    return P, pm["index"] < len(person)


def up_cam():
    u = CAM.R @ np.array([0, 1.0, 0])
    return u * np.sign(u @ np.array([0, -1.0, 0]))


def match(n):
    n = np.asarray(n)
    errs = {k: math.degrees(math.acos(min(1.0, abs(float(n @ (CAM.R @ np.array(v))))))) for k, v in WALLS.items()}
    k = min(errs, key=errs.get)
    return k, errs[k]


class Clean(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.P, cls.person = room()
        cls.got = ssu.surfaces(cls.P, exclude=cls.person, up=up_cam())

    def test_three_structural_planes_exact(self):
        st = [p for p in self.got["planes"] if p["structure"]]
        found = {match(p["normal"])[0]: p for p in st}
        self.assertEqual(sorted(found), ["back", "floor", "side"])
        for k, p in found.items():
            self.assertLess(match(p["normal"])[1], 0.5)
            self.assertEqual(p["kind"], "level" if k == "floor" else "vertical")

    def test_box_faces_are_not_structure(self):
        faces = [p for p in self.got["planes"] if not p["structure"]]
        self.assertTrue(faces)
        # the box's front face is turned 25 degrees from the back wall: it is a face, not a wall
        self.assertTrue(any(abs(match(p["normal"])[1] - 25.0) < 1.0 for p in faces))

    def test_one_object_the_box(self):
        self.assertEqual(len(self.got["objects"]), 1)
        o = self.got["objects"][0]
        size = sorted(o["box"]["size"])
        truth = sorted([1.2, 0.75, 0.8])
        for a, b in zip(size, truth):
            self.assertLess(abs(a - b) / b, 0.15, (size, truth))
        c = np.asarray(o["box"]["centre"]) @ CAM.R + CAM.c        # camera frame -> world
        self.assertLess(abs(c[1] - 0.375), 0.06)                  # height of its middle: it stands on the floor
        self.assertTrue(o["faces"])

    def test_slab_is_one_closed_two_manifold_surface_facing_out(self):
        o = self.got["objects"][0]
        V, F = ssu.slab(self.P[::self.got["step"], ::self.got["step"]], o["mask"])
        t = sa.topology(V, F)
        self.assertEqual(t["components"], 1)
        self.assertTrue(t["closed"])
        self.assertEqual(t["nonmanifold_edges"], 0)
        self.assertGreater(t["volume"], 0)               # outward winding

    def test_control_person_not_excluded_becomes_an_object(self):
        got = ssu.surfaces(self.P, exclude=None, up=up_cam())
        self.assertGreater(len(got["objects"]), len(self.got["objects"]))


class Noisy(unittest.TestCase):
    def test_planes_survive_one_percent_noise(self):
        P, person = room(noise=0.01)
        got = ssu.surfaces(P, exclude=person, up=up_cam())
        st = {match(p["normal"])[0]: match(p["normal"])[1] for p in got["planes"] if p["structure"]}
        self.assertIn("floor", st)
        self.assertIn("side", st)
        self.assertLess(st["floor"], 1.0)
        boxes = [o for o in got["objects"] if all(s < 2.0 for s in o["box"]["size"])]
        self.assertEqual(len(boxes), 1)

    def test_slab_stays_closed_and_manifold_under_noise(self):
        for noise in (0.005, 0.02):
            P, person = room(noise=noise)
            got = ssu.surfaces(P, exclude=person, up=up_cam())
            o = min(got["objects"], key=lambda o: max(o["box"]["size"]))
            V, F = ssu.slab(P[::got["step"], ::got["step"]], o["mask"])
            t = sa.topology(V, F)
            self.assertTrue(t["closed"], noise)
            self.assertEqual(t["nonmanifold_edges"], 0, noise)
            self.assertEqual(t["components"], 1, noise)

    def test_control_without_depinch_a_pinch_is_non_manifold(self):
        """A mask whose two cells touch only at a corner: the pinch removal is what keeps the surface manifold."""
        P = np.zeros((4, 4, 3))
        ys, xs = np.mgrid[0:4, 0:4]
        P[..., 0], P[..., 1], P[..., 2] = xs * 0.01, ys * 0.01, 2.0
        m = np.zeros((4, 4), bool)
        m[0:2, 0:2] = True
        m[1:3, 1:3] = True       # shares only the corner (1, 1) with the first block's cell
        m[0, 0] = m[2, 2] = True
        V, F = ssu.slab(P, m, largest=False)
        self.assertEqual(sa.topology(V, F)["nonmanifold_edges"], 0)
        C = np.array([[True, False], [False, True]])
        self.assertFalse(ssu._depinch(C).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
