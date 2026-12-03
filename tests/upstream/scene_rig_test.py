"""Tests for priv/geometry/scene_rig.py: smooth skin weights, the rest (A) pose, linear-blend re-posing, and the
smooth skin written by scene_mesh.to_glb. Run as `python3 test/python/scene_rig_test.py`.

Truth: figure_poses figures (known joints), their scene_solid solids and scene_mesh shells. A shell vertex well
inside one part must move rigidly with that part, so after re-posing it must lie on the TARGET pose's solid.
Every claim has a control (rigid weights, an unwelded seam, a wrong-shape weight array).
"""
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from structural3d import figure_poses as fp  # noqa: E402
from structural3d import scene_solid as so  # noqa: E402
from structural3d import scene_mesh as sm  # noqa: E402
from structural3d import scene_asset as sa  # noqa: E402
from structural3d import scene_rig as srig  # noqa: E402


def joints_of(pose, root=(0.3, 0.0, -0.2)):
    shp = fp.figure(pose)
    return {k: np.asarray(v, float) for k, v in fp.joints(shp["pose"], shp["stature"], root=list(shp["root"])).items()}


def shells(J, detail=24):
    S = sa.bridge_solids(so.figure_solids({k: v.tolist() for k, v in J.items()}), {k: v.tolist() for k, v in J.items()})
    V, F = sm.weld(sm.mesh_of(S, detail=detail))
    return np.asarray(V, float), np.asarray(F, np.int64), S


class Transforms(unittest.TestCase):
    def test_identity_when_the_pose_does_not_change(self):
        J = joints_of("wave")
        for g, M in srig.transforms(J, J).items():
            self.assertTrue(np.allclose(M, np.eye(4), atol=1e-9), g)

    def test_each_bone_lands_on_its_target(self):
        A, B = joints_of("wave"), srig.rest_joints(joints_of("wave"), 1.75)
        T = srig.transforms(A, B)
        for g, (p0, p1) in srig._BONE.items():
            if p1.startswith("_") or g in srig._PIVOT:
                continue
            M = T[g]
            a0 = M[:3, :3] @ A[p0] + M[:3, 3]
            a1 = M[:3, :3] @ A[p1] + M[:3, 3]
            self.assertLess(np.linalg.norm(a0 - B[p0]), 1e-6, g)
            self.assertLess(np.linalg.norm(a1 - B[p1]), 1e-6, g)       # same bone length, same direction

    def test_rest_pose_stands_at_the_origin_facing_plus_z(self):
        R = srig.rest_joints(joints_of("walk"), 1.62, {"thigh": 1.1})
        self.assertLess(abs(min(R["l_ankle"][1], R["r_ankle"][1])), 0.12)
        self.assertLess(abs((R["l_hip"][0] + R["r_hip"][0]) / 2), 1e-6)
        self.assertGreater(R["nose"][2], (R["l_ear"][2] + R["r_ear"][2]) / 2)
        self.assertGreater(R["l_shoulder"][0], R["r_shoulder"][0])     # glTF: facing +Z, the left side is +X


class Weights(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.J = joints_of("wave")
        cls.V, cls.F, cls.S = shells(cls.J)
        cls.W = srig.weights(cls.V, cls.F, cls.S, stature=1.75)

    def test_rows_are_a_partition_of_one_with_at_most_four(self):
        self.assertTrue(np.allclose(self.W.sum(axis=1), 1.0))
        self.assertLessEqual(int((self.W > 0).sum(axis=1).max()), 4)

    def test_mid_forearm_is_forearm_and_the_elbow_blends(self):
        gi = {g: i for i, g in enumerate(srig.SKIN_JOINTS)}
        mid = (self.J["l_elbow"] + self.J["l_wrist"]) / 2
        i_mid = int(np.argmin(np.linalg.norm(self.V - mid, axis=1)))
        self.assertGreater(self.W[i_mid, gi["l_forearm"]], 0.9)
        i_el = int(np.argmin(np.linalg.norm(self.V - self.J["l_elbow"], axis=1)))
        self.assertGreater(self.W[i_el, gi["l_forearm"]], 0.15)
        self.assertGreater(self.W[i_el, gi["l_upper_arm"]], 0.15)
        # control: no falloff and no smoothing is the rigid skin; the elbow is then one part only
        Wr = srig.weights(self.V, self.F, self.S, stature=1.75, falloff=1e-6, smooth=0)
        self.assertGreater(Wr[i_el].max(), 0.999)

    def test_a_split_seam_gets_one_weight(self):
        """An unwrapped mesh splits vertices along its UV seams: both copies must get the same weights."""
        V, F = self.V, self.F
        k = int(np.argmin(np.linalg.norm(V - self.J["l_elbow"], axis=1)))
        V2 = np.vstack([V, V[k]])
        F2 = F.copy()
        use = np.nonzero((F2 == k).any(axis=1))[0][:2]
        F2[use[0]][F2[use[0]] == k] = len(V)          # one face now uses the copy
        W2 = srig.weights(V2, F2, self.S, stature=1.75)
        self.assertTrue(np.allclose(W2[k], W2[len(V)]))


class Repose(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.J = joints_of("wave")
        cls.R = srig.rest_joints(cls.J, 1.75)
        cls.V, cls.F, cls.S = shells(cls.J)
        cls.W = srig.weights(cls.V, cls.F, cls.S, stature=1.75)
        cls.VA, cls.T = srig.repose(cls.V, cls.W, cls.J, cls.R)
        cls.SA = sa.bridge_solids(so.figure_solids({k: v.tolist() for k, v in cls.R.items()}),
                                  {k: v.tolist() for k, v in cls.R.items()})

    def _arms(self):
        gi = {g: i for i, g in enumerate(srig.SKIN_JOINTS)}
        arm = [gi[g] for g in ("l_upper_arm", "l_forearm", "l_hand", "r_upper_arm", "r_forearm", "r_hand")]
        return self.W[:, arm].sum(axis=1) > 0.99

    def test_reposed_surface_lies_on_the_rest_pose_solids(self):
        d = np.min(np.stack([np.abs(sa._solid_distance(s, self.VA)) for s in self.SA]), axis=0)
        self.assertLess(float(np.median(d)), 0.005)
        arms = self._arms()
        self.assertLess(float(np.median(d[arms])), 0.005)
        # control: the ARMS of the un-reposed surface are not on the rest-pose solids (the wave really differs there)
        d0 = np.min(np.stack([np.abs(sa._solid_distance(s, self.V)) for s in self.SA]), axis=0)
        self.assertGreater(float(np.median(d0[arms])), 0.05)

    def test_rigid_regions_move_rigidly_and_pose_back_is_exact_there(self):
        q = srig.quality(self.V, self.VA, srig.pose_back(self.VA, self.W, self.T), self.F)
        self.assertLess(q["pose_back_mm"]["median"], 1.0)
        rigid = (self.W.max(axis=1) > 0.999)[self.F].all(axis=1)
        a0, a1 = srig._areas(self.V, self.F), srig._areas(self.VA, self.F)
        ok = rigid & (a0 > 1e-10)
        self.assertGreater(int(ok.sum()), 1000)
        self.assertTrue(np.allclose(a1[ok], a0[ok], rtol=1e-6))
        # overlapping solid SHELLS distort where they interpenetrate at a joint (a real single surface did not: <= 1.6 %
        # of faces doubled on ten real assets); this is the shells' number, reported, held only loosely
        self.assertLess(q["area_ratio"]["share_above_double"], 0.2)

    def test_glb_carries_the_smooth_skin(self):
        idx, w = srig.top4(self.W)
        mesh = sa.as_mesh(self.VA, self.F, np.zeros((len(self.VA), 2)), self.SA)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "f.glb")
            sm.to_glb(mesh, p, skeleton={"joints": {k: v.tolist() for k, v in self.R.items()}, "weights": (idx, w)})
            g = sm.read_glb(p)
            pr = g["json"]["meshes"][0]["primitives"][0]
            self.assertTrue(np.array_equal(g["accessor"](pr["attributes"]["JOINTS_0"]), idx))
            self.assertTrue(np.allclose(g["accessor"](pr["attributes"]["WEIGHTS_0"]), w))
            self.assertGreater(int((np.asarray(g["accessor"](pr["attributes"]["WEIGHTS_0"])) > 1e-3).sum(axis=1).max()), 1)
            with self.assertRaises(ValueError):
                sm.to_glb(mesh, p, skeleton={"joints": {k: v.tolist() for k, v in self.R.items()}, "weights": (idx[:5], w[:5])})
            # control: without weights the skin is still the rigid one
            sm.to_glb(mesh, p, skeleton={"joints": {k: v.tolist() for k, v in self.R.items()}})
            g = sm.read_glb(p)
            pr = g["json"]["meshes"][0]["primitives"][0]
            self.assertEqual(int((np.asarray(g["accessor"](pr["attributes"]["WEIGHTS_0"])) > 1e-3).sum(axis=1).max()), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
