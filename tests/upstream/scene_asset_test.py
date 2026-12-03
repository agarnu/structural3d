"""Tests for priv/geometry/scene_asset.py: one closed surface, the seen side fused from a point map, any
unwrapped mesh baked from one picture. Also scene_mesh.bake's `mask`.
Run as `python3 test/python/scene_asset_test.py` from the worktree root.

Truth is a closed form (an ellipsoid's volume and surface), a SYNTHETIC point map ray-cast from KNOWN solids
(scene_solid.pointmap), a synthetic picture whose colour is a known function of the world point it shows, or
scene_mesh's own tangents (whose convention its tests already pin by finite differences). Every claim has a control
that goes red if the claim is vacuous. No ComfyUI here: the remesh is ComfyUI's and was checked on real runs
outside this suite; this file tests what this module promises.
"""
import math
import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from structural3d import scene_nd as nd  # noqa: E402
from structural3d import figure_poses as fp  # noqa: E402
from structural3d import scene_solid as ss  # noqa: E402
from structural3d import scene_mesh as sm  # noqa: E402
from structural3d import scene_asset as sa  # noqa: E402

PHASE = np.array([1.0, 2.0, 3.0])


def colour_of(W):
    return 0.5 + 0.5 * np.sin(6.0 * np.asarray(W, float) + PHASE)


def ellipsoid(centre=(0.0, 1.0, 0.0), radii=(0.20, 0.30, 0.15), part="body"):
    return {"type": "ellipsoid", "part": part, "centre": list(centre), "axes": np.eye(3).tolist(), "radii": list(radii)}


def welded(solids, detail=48):
    m = sm.mesh_of(solids, detail=detail)
    return sm.weld(m)


def camera(size=(320, 480)):
    return nd.Camera.look_at([0.0, 1.0, 3.0], [0.0, 1.0, 0.0], fov=30, size=size)


def angle_deg(a, b):
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.degrees(np.arccos(np.clip(np.sum(a * b, axis=-1), -1, 1)))


class CubeAndTopology(unittest.TestCase):
    def test_cube_fit_maps_into_the_remesh_cube_and_back(self):
        V = np.array([[0.1, 0.0, -2.3], [0.5, 1.8, -2.0], [-0.2, 0.9, -2.6]])
        c, k = sa.cube_fit(V, extent=0.9)
        Vc = (V - c) * k
        self.assertLessEqual(np.abs(Vc).max(), 0.45 + 1e-12)
        self.assertAlmostEqual(float((Vc.max(0) - Vc.min(0)).max()), 0.9, places=12)
        np.testing.assert_allclose(sa.uncube(Vc, c, k), V, atol=1e-12)
        # control: the raw figure is OUTSIDE the cube (the silent-empty case this exists for)
        self.assertGreater(np.abs(V).max(), 0.5)

    def test_cube_fit_refuses_no_extent_and_bad_extent(self):
        with self.assertRaises(ValueError):
            sa.cube_fit(np.zeros((4, 3)))
        with self.assertRaises(ValueError):
            sa.cube_fit(np.eye(3), extent=1.2)

    def test_one_closed_shell(self):
        V, F = welded([ellipsoid()])
        t = sa.topology(V, F)
        self.assertEqual(t["components"], 1)
        self.assertTrue(t["closed"])
        self.assertEqual(t["boundary_edges"], 0)
        self.assertEqual(t["genus"], 0.0)
        exact = 4 / 3 * math.pi * 0.20 * 0.30 * 0.15
        self.assertAlmostEqual(t["volume"] / exact, 1.0, delta=0.02)

    def test_two_shells_and_an_open_one(self):
        V, F = welded([ellipsoid(), ellipsoid(centre=(1.0, 1.0, 0.0), part="b")])
        self.assertEqual(sa.topology(V, F)["components"], 2)
        V1, F1 = welded([ellipsoid()])
        t = sa.topology(V1, F1[1:])                          # one face removed: a hole of three edges
        self.assertFalse(t["closed"])
        self.assertEqual(t["boundary_edges"], 3)
        self.assertIsNone(t["genus"])

    def test_vertex_normals_point_outward(self):
        V, F = welded([ellipsoid()])
        N = sa.vertex_normals(V, F)
        q = (V - [0.0, 1.0, 0.0]) / [0.20, 0.30, 0.15]
        g = q / np.array([0.20, 0.30, 0.15])                  # the implicit surface's gradient direction
        self.assertLess(np.median(angle_deg(N, g)), 2.0)


class Bridges(unittest.TestCase):
    def test_the_shoulder_lies_outside_the_trunk_and_the_bridge_reaches_it(self):
        J = {k: np.array(v) for k, v in fp.joints(fp.pose("stand"), 1.75).items()}
        S = ss.figure_solids(J)
        trunk = [s for s in S if s["part"] == "trunk"][0]
        neck = [s for s in S if s["part"] == "neck"][0]
        # the defect premise (positive control): the shoulder joint is inside neither trunk nor neck
        for side in ("l", "r"):
            P = J[f"{side}_shoulder"][None, :]
            self.assertFalse(sm._inside(trunk, P, 0.0)[0])
            self.assertFalse(sm._inside(neck, P, 0.0)[0])
        SB = sa.bridge_solids(S, J)
        self.assertEqual(len(SB), len(S) + 2)
        for side in ("l", "r"):
            cl = [s for s in SB if s["part"] == f"{side}_clavicle"][0]
            np.testing.assert_allclose(cl["b"], J[f"{side}_shoulder"])
            np.testing.assert_allclose(cl["a"], neck["a"])
        self.assertEqual(len(S), len(ss.figure_solids(J)))   # the input list is not changed

    def test_as_mesh_skins_a_clavicle_to_the_trunk(self):
        J = {k: np.array(v) for k, v in fp.joints(fp.pose("stand"), 1.75).items()}
        SB = sa.bridge_solids(ss.figure_solids(J), J)
        V, F = welded(SB, detail=16)
        m = sa.as_mesh(V, F, np.zeros((len(V), 2)), SB)
        self.assertNotIn("l_clavicle", m["parts"])
        self.assertEqual(m["parts"].count("trunk"), 3)


class PersonMaskAndFusion(unittest.TestCase):
    def setUp(self):
        self.cam = camera()
        self.fitted = [ellipsoid()]
        self.V, self.F = welded(self.fitted, detail=64)

    def truth_map(self, solids):
        return ss.pointmap(solids, self.cam)["points"]

    def test_person_mask_bands(self):
        P = self.truth_map([ellipsoid(centre=(0.0, 1.0, -0.05))])     # the real surface 5 cm behind the fit
        m = sa.person_mask(P, self.fitted, self.cam)
        self.assertGreater(m["mask"].sum(), 0.9 * (m["hit"] & ~m["edge"]).sum())
        self.assertEqual(int(m["background"].sum()), 0)
        far = P.copy()
        far[..., 2] += 1.0                                            # everything a metre behind: background
        mb = sa.person_mask(far, self.fitted, self.cam)
        self.assertEqual(int(mb["mask"].sum()), 0)
        self.assertGreater(mb["background"].sum(), 0.9 * (mb["hit"] & ~mb["edge"]).sum())
        near = P.copy()
        near[..., 2] -= 0.5                                           # something in front of the figure
        self.assertGreater(sa.person_mask(near, self.fitted, self.cam)["in_front"].sum(), 0)

    def test_fusion_puts_the_seen_side_on_the_real_surface(self):
        truth = ellipsoid(radii=(0.20, 0.30, 0.11))                    # a flatter body than the fit
        P = self.truth_map([truth])
        V1, info = sa.fuse_seen(self.V, self.F, P, self.cam, self.fitted, align=False, relax_rounds=0)
        c = np.asarray(self.cam.c)
        u = (self.V - c) / np.linalg.norm(self.V - c, axis=1, keepdims=True)
        N = sa.vertex_normals(self.V, self.F)
        core = (-(N * u).sum(1) > math.cos(math.radians(55)))         # well inside the fully-weighted band
        r = ss.raycast([truth], np.broadcast_to(c, self.V.shape), u)
        d_after = np.abs(np.linalg.norm(V1 - c, axis=1) - r["t"])[core]
        d_before = np.abs(np.linalg.norm(self.V - c, axis=1) - r["t"])[core]
        self.assertLess(np.median(d_after), 0.003)
        self.assertGreater(np.median(d_before), 0.02)                 # control: there was something to fix
        back = (N * u).sum(1) > 0.5
        self.assertLess(np.abs(np.linalg.norm(V1 - self.V, axis=1)[back]).max(), 0.005)
        self.assertGreater(info["anchored"], 0)

    def test_alignment_moves_a_whole_part(self):
        truth = ellipsoid(centre=(0.0, 1.0, -0.10))                    # the part sits 10 cm too near
        P = self.truth_map([truth])
        V1, info = sa.fuse_seen(self.V, self.F, P, self.cam, self.fitted, align=True)
        self.assertAlmostEqual(info["offsets"]["body"]["median_m"], 0.10, delta=0.01)
        N = sa.vertex_normals(self.V, self.F)
        c = np.asarray(self.cam.c)
        u = (self.V - c) / np.linalg.norm(self.V - c, axis=1, keepdims=True)
        back = (N * u).sum(1) > 0.5
        moved = (V1 - self.V)[back] @ (-np.asarray(self.cam.R)[2])    # along the camera's forward... sign below
        fwd = np.asarray(self.cam.R)[2]
        self.assertGreater(np.median((V1 - self.V)[back] @ fwd), 0.08)  # the BACK moved back too
        V0, info0 = sa.fuse_seen(self.V, self.F, P, self.cam, self.fitted, align=False)
        self.assertLess(np.median(np.abs((V0 - self.V)[back] @ fwd)), 0.005)   # control: without it, it does not
        del moved

    def test_background_is_not_fused(self):
        P = self.truth_map(self.fitted)
        P[..., 2] += 1.0
        V1, info = sa.fuse_seen(self.V, self.F, P, self.cam, self.fitted, align=True)
        self.assertEqual(info["anchored"], 0)
        self.assertGreater(info["background"], 0)
        self.assertLess(np.abs(V1 - self.V).max(), 1e-9)


class Bake(unittest.TestCase):
    def setUp(self):
        self.cam = camera()
        self.solids = [ellipsoid()]
        self.mesh = sm.mesh_of(self.solids, detail=48)
        pm = ss.pointmap(self.solids, self.cam)
        W = ss.to_world(pm["points"], self.cam)
        self.img = np.round(np.where(pm["mask"][..., None], colour_of(np.nan_to_num(W)), 0.0) * 255).astype(np.uint8)
        self.pm = pm

    def test_tangents_match_scene_mesh_convention(self):
        T = sa.tangents(self.mesh["vertices"], self.mesh["faces"], self.mesh["uvs"], self.mesh["normals"])
        ref = self.mesh["tangents"]
        q = self.mesh["uvs"][:, 1]
        mid = (q > 0.2) & (q < 0.8)                                    # away from the poles' fans
        self.assertLess(np.median(angle_deg(T[mid, :3], ref[mid, :3])), 3.0)
        np.testing.assert_array_equal(T[mid, 3], ref[mid, 3])
        # control: the flipped convention disagrees everywhere
        Tf = T.copy()
        Tf[:, 3] *= -1
        self.assertFalse(np.any(Tf[mid, 3] == ref[mid, 3]))

    def test_decode_normal_png_inverts_comfyui_encoding(self):
        n = np.array([[0.3, -0.4, -0.866], [0.0, 0.0, -1.0], [-0.6, 0.48, -0.64]])
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        enc = np.round(((n * [1.0, -1.0, -1.0]) * 0.5 + 0.5) * 255).astype(np.uint8)[None]
        back = sa.decode_normal_png(enc)[0]
        self.assertLess(angle_deg(back, n).max(), 1.0)
        self.assertGreater(angle_deg(sa.decode_normal_png(enc, "directx")[0], n).max(), 20.0)

    def test_seen_texels_take_the_picture_and_the_normals(self):
        normals = self.pm["normal"]
        tex = sa.bake_surface(self.mesh, self.img, self.cam, points=self.pm["points"], normals=normals, size=256)
        seen = tex["seen"]
        self.assertGreater(tex["coverage"]["share"], 0.25)
        self.assertLess(tex["coverage"]["share"], 0.55)
        P = tex["points"][seen]
        want = colour_of(P)
        got = tex["base_color"][seen] / 255.0
        q = self.cam.project(P)
        interior = (q[:, 0] > 20) & (q[:, 0] < 300) & (q[:, 1] > 20) & (q[:, 1] < 460)
        self.assertLess(np.median(np.abs(got - want)[interior]), 0.02)
        self.assertLess(tex["agreement"]["median_deg"], 2.0)        # model normals = the true surface's here
        # the normal map, decoded with scene_mesh's frames, is the surface normal
        nm = tex["normal"][seen].astype(float) / 255 * 2 - 1
        self.assertGreater(np.median(nm[:, 2]), 0.97)

    def test_background_point_map_sees_nothing_and_fallback_fills(self):
        P = self.pm["points"].copy()
        P[..., 2] += 1.0
        fb = sm.bake(self.mesh, self.img, self.cam, size=256)
        tex = sa.bake_surface(self.mesh, self.img, self.cam, points=P, size=256, fallback=fb)
        self.assertEqual(tex["coverage"]["seen"], 0)
        inside = tex["alpha"] > 0
        # every texel took a fallback colour: the nearest of scene_mesh's own atlas
        self.assertGreater(np.mean(tex["base_color"][inside].astype(float)), 10.0)
        tex0 = sa.bake_surface(self.mesh, self.img, self.cam, points=self.pm["points"], size=256)
        self.assertGreater(tex0["coverage"]["seen"], 0)               # control

    def test_scene_mesh_bake_mask(self):
        H, W = self.img.shape[:2]
        full = sm.bake(self.mesh, self.img, self.cam, size=256)
        ones = sm.bake(self.mesh, self.img, self.cam, size=256, mask=np.ones((H, W), bool))
        self.assertEqual(full["coverage"]["seen"], ones["coverage"]["seen"])
        none = sm.bake(self.mesh, self.img, self.cam, size=256, mask=np.zeros((H, W), bool))
        self.assertEqual(none["coverage"]["seen"], 0)
        half = np.zeros((H, W), bool)
        half[:, : W // 2] = True
        h = sm.bake(self.mesh, self.img, self.cam, size=256, mask=half)
        self.assertGreater(h["coverage"]["seen"], 0.3 * full["coverage"]["seen"])
        self.assertLess(h["coverage"]["seen"], 0.7 * full["coverage"]["seen"])
        q = self.cam.project(h["points"][h["seen"]])
        self.assertLess(q[:, 0].max(), W / 2 + 1.0)
        with self.assertRaises(ValueError):
            sm.bake(self.mesh, self.img, self.cam, size=64, mask=np.ones((H, W)))

    def test_as_mesh_exports(self):
        import tempfile
        V, F = welded(self.solids, detail=24)
        uv = (V[:, :2] - V[:, :2].min(0)) / np.ptp(V[:, :2], axis=0)
        m = sa.as_mesh(V, F, uv, self.solids)
        with tempfile.TemporaryDirectory() as d:
            r = sm.to_glb(m, os.path.join(d, "x.glb"))
            g = sm.read_glb(os.path.join(d, "x.glb"))
            prim = g["json"]["meshes"][0]["primitives"][0]
            self.assertEqual(len(g["accessor"](prim["attributes"]["POSITION"])), len(V))
            self.assertEqual(r["triangles"], len(F))
            st = sm.to_stl(m, os.path.join(d, "x.stl"))
            self.assertEqual(st["triangles"], len(F))


if __name__ == "__main__":
    unittest.main(verbosity=1)
