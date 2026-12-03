"""Tests for priv/geometry/scene_weld.py: one closed surface from overlapping solids (surface nets on the union's
signed distance) and the rigged single-surface figure. Run as `python3 test/python/scene_weld_test.py`.

Truth: analytic solids (a capsule's volume and area), topology counted independently of the weld (scene_asset.topology
on the faces it returns), and a GLB read back by a parser written here from the glTF 2.0 binary layout, not by
scene_mesh's own reader. Every claim has a control that must come out the other way (two solids apart are two
components; a ring is genus 1; the figure without its clavicle bridges is not one piece; a rest-pose surface does
NOT lie on the target pose's solids until it is re-posed).
"""
import json
import math
import os
import struct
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
from structural3d import scene_weld as sw  # noqa: E402


def capsule(a, b, r):
    return {"type": "capsule", "a": list(a), "b": list(b), "radius": r}


def joints_of(pose):
    shp = fp.figure(pose)
    J = fp.joints(shp["pose"], shp["stature"], root=list(shp["root"]))
    return {k: [float(x) for x in v] for k, v in J.items()}, shp["stature"]


def read_glb(path):
    """A minimal glTF 2.0 binary reader: header, JSON chunk, BIN chunk, and accessors as numpy arrays."""
    with open(path, "rb") as fh:
        data = fh.read()
    magic, version, length = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67 and version == 2 and length == len(data), (hex(magic), version, length, len(data))
    jlen, jtype = struct.unpack_from("<II", data, 12)
    assert jtype == 0x4E4F534A
    doc = json.loads(data[20:20 + jlen].decode("utf-8"))
    off = 20 + jlen
    blen, btype = struct.unpack_from("<II", data, off)
    assert btype == 0x004E4942
    binary = data[off + 8:off + 8 + blen]
    comps = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
    dtypes = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}

    def accessor(i):
        a = doc["accessors"][i]
        bv = doc["bufferViews"][a["bufferView"]]
        start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        n = a["count"] * comps[a["type"]]
        arr = np.frombuffer(binary, dtype=dtypes[a["componentType"]], count=n, offset=start)
        return arr.reshape(a["count"], comps[a["type"]]) if comps[a["type"]] > 1 else arr
    return doc, accessor


class Weld(unittest.TestCase):

    def test_one_capsule_is_one_closed_sphere_like_surface_with_its_volume_and_area(self):
        r, L = 0.1, 0.4
        w = sw.weld([capsule([0, 0, 0], [0, L, 0], r)], voxel=0.01, blend=0.0)
        t = w["topology"]
        self.assertEqual((t["components"], t["closed"], t["genus"]), (1, True, 0.0))
        vol = math.pi * r * r * L + 4.0 / 3.0 * math.pi * r ** 3
        area = 2 * math.pi * r * L + 4 * math.pi * r * r
        self.assertAlmostEqual(t["volume"] / vol, 1.0, delta=0.03)
        self.assertAlmostEqual(t["area"] / area, 1.0, delta=0.04)
        self.assertGreater(t["volume"], 0, "outward orientation")
        self.assertLess(w["max_off_mm"], 1.0)

    def test_control_two_solids_apart_are_two_components_and_overlapping_ones_one(self):
        apart = sw.weld([capsule([0, 0, 0], [0, 0.3, 0], 0.05), capsule([0.5, 0, 0], [0.5, 0.3, 0], 0.05)], voxel=0.01)
        self.assertEqual(apart["topology"]["components"], 2)
        self.assertTrue(apart["topology"]["closed"])
        touching = sw.weld([capsule([0, 0, 0], [0, 0.3, 0], 0.05), capsule([0, 0.3, 0], [0.3, 0.3, 0], 0.05)], voxel=0.01)
        self.assertEqual((touching["topology"]["components"], touching["topology"]["closed"], touching["topology"]["genus"]), (1, True, 0.0))

    def test_control_a_ring_of_capsules_is_genus_one(self):
        k, R = 10, 0.3
        pts = [(R * math.cos(2 * math.pi * i / k), 0.0, R * math.sin(2 * math.pi * i / k)) for i in range(k)]
        ring = [capsule(pts[i], pts[(i + 1) % k], 0.05) for i in range(k)]
        t = sw.weld(ring, voxel=0.01)["topology"]
        self.assertEqual((t["components"], t["closed"], t["genus"]), (1, True, 1.0))

    def test_the_blend_rounds_the_crease_and_adds_volume_only_there(self):
        S = [capsule([0, 0, 0], [0, 0.3, 0], 0.05), capsule([0, 0.15, 0], [0.3, 0.15, 0], 0.05)]
        sharp = sw.weld(S, voxel=0.008, blend=0.0)["topology"]["volume"]
        soft = sw.weld(S, voxel=0.008, blend=0.03)["topology"]["volume"]
        self.assertGreater(soft, sharp)
        self.assertLess(soft / sharp, 1.08)

    def test_the_a_pose_figure_is_one_closed_genus_zero_surface(self):
        J, _ = joints_of("a_pose")
        S = sa.bridge_solids(so.figure_solids(J), J)
        t = sw.weld(S)["topology"]
        self.assertEqual((t["components"], t["closed"], t["genus"]), (1, True, 0.0))

    def test_control_without_the_clavicle_bridges_the_arms_come_apart(self):
        J, _ = joints_of("a_pose")
        t = sw.weld(so.figure_solids(J))["topology"]
        self.assertGreater(t["components"], 1)

    def test_the_rest_figure_welds_clean_at_every_stature_and_a_single_grid_does_not(self):
        # a real run welded a 1.70 m runner with 6 non-manifold edges: sampling
        # saddles at the diagonal arms' elbows and wrists, which depend on where the grid falls
        from structural3d import scene_rig as srig
        shp = fp.figure("stand")
        single_bad = 0
        for st in (1.58, 1.65, 1.70, 1.80, 1.90):
            J = {k: np.asarray(v) for k, v in fp.joints(shp["pose"], st, root=[0, 0, 0]).items()}
            rest = {k: v.tolist() for k, v in srig.rest_joints(J, st).items()}
            S = sa.bridge_solids(so.figure_solids(rest), rest)
            w = sw.weld(S)
            t = w["topology"]
            self.assertTrue(w["clean"], (st, w["tries"], t["nonmanifold_edges"]))
            self.assertEqual((t["components"], t["closed"], t["genus"]), (1, True, 0.0), st)
            one = sw.weld(S, shifts=((0.0, 0.0, 0.0),))            # control: one grid, no retry
            single_bad += not one["clean"]
            self.assertEqual(one["tries"], 1)
        self.assertGreaterEqual(single_bad, 3, "the control lost its teeth: a single grid was clean almost everywhere")

    def test_refusals_say_what_to_do(self):
        with self.assertRaisesRegex(ValueError, "use a larger voxel"):
            sw.weld([capsule([0, 0, 0], [0, 10, 0], 0.5)], voxel=0.001)
        with self.assertRaisesRegex(ValueError, "capsule, an ellipsoid or a box"):
            sw.weld([{"type": "cone"}])
        with self.assertRaisesRegex(ValueError, "thinner than the grid"):
            sw.weld([capsule([0, 0, 0], [0, 0.2, 0], 0.001)], voxel=0.02)
        with self.assertRaisesRegex(ValueError, "non-empty list"):
            sw.weld([])


class Rigged(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.J, cls.stature = joints_of("run")
        cls.r = sw.rigged_figure(cls.J, stature=cls.stature)

    def test_the_rest_surface_is_one_closed_piece_and_the_weights_are_a_partition(self):
        t = self.r["weld"]["topology"]
        self.assertEqual((t["components"], t["closed"], t["genus"]), (1, True, 0.0))
        W = self.r["weights"]
        self.assertEqual(W.shape[0], len(self.r["rest_mesh"]["vertices"]))
        self.assertTrue(np.allclose(W.sum(axis=1), 1.0, atol=1e-6))
        self.assertTrue(((W > 0).sum(axis=1) <= 4).all())

    def test_the_rest_is_an_a_pose_on_the_origin(self):
        rest = {k: np.asarray(v) for k, v in self.r["rest_joints"].items()}
        feet = min(rest["l_ankle"][1], rest["r_ankle"][1])
        self.assertLess(abs(feet), 0.15)
        # A-pose: the wrists hang below the shoulders and outside them
        for s in ("l", "r"):
            self.assertLess(rest[f"{s}_wrist"][1], rest[f"{s}_shoulder"][1])
            self.assertGreater(abs(rest[f"{s}_wrist"][0]), abs(rest[f"{s}_shoulder"][0]))

    def test_re_posed_it_hugs_the_run_pose_solids_and_the_rest_does_not(self):
        S_run = sa.bridge_solids(so.figure_solids(self.J), self.J)
        d_posed = np.abs(sw.union_distance(S_run, self.r["posed_mesh"]["vertices"], blend=0.0))
        d_rest = np.abs(sw.union_distance(S_run, self.r["rest_mesh"]["vertices"], blend=0.0))
        self.assertLess(float(np.median(d_posed)), 0.01)
        self.assertGreater(float(np.median(d_rest)), 0.05)      # control: the rest surface is elsewhere
        q = self.r["quality"]
        self.assertLess(q["flipped_faces"] / q["faces"], 0.05)
        self.assertLess(q["pose_back_mm"]["median"], 1.0)

    def test_the_glb_carries_a_smooth_skin_read_back_by_an_independent_parser(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "run.glb")
            sm.to_glb(self.r["rest_mesh"], path, name="run", skeleton=self.r["skeleton"])
            doc, acc = read_glb(path)
        prim = doc["meshes"][0]["primitives"][0]
        n = len(self.r["rest_mesh"]["vertices"])
        V = acc(prim["attributes"]["POSITION"])
        self.assertEqual(len(V), n)
        J4 = acc(prim["attributes"]["JOINTS_0"]).astype(int)
        W4 = acc(prim["attributes"]["WEIGHTS_0"]).astype(float)
        self.assertEqual(len(J4), n)
        self.assertTrue(np.allclose(W4.sum(axis=1), 1.0, atol=1e-3))
        skin = doc["skins"][0]
        self.assertLess(J4.max(), len(skin["joints"]))
        self.assertEqual(doc["accessors"][skin["inverseBindMatrices"]]["count"], len(skin["joints"]))
        self.assertGreater(int(((W4 > 0.01).sum(axis=1) > 1).sum()), n // 10, "smooth, not rigid: many vertices have 2+ joints")
        F = acc(prim["indices"]).reshape(-1, 3)
        self.assertEqual(sa.topology(V.astype(float), F.astype(np.int64))["closed"], True)

    def test_uvs_are_in_range(self):
        uv = self.r["rest_mesh"]["uvs"]
        self.assertTrue(((uv >= 0) & (uv <= 1)).all())


if __name__ == "__main__":
    unittest.main(verbosity=1)
