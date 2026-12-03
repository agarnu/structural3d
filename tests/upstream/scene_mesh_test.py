"""Tests for priv/geometry/scene_mesh.py: solids -> textured mesh, a bake from one picture, PNG /
GLB / STL / OBJ export. Run as `python3 test/python/scene_mesh_test.py` from
the worktree root.

Truth is a closed form (a capsule's and an ellipsoid's volume, a solid's implicit surface), finite
differences of position over uv (the tangent convention), a SYNTHETIC picture whose colour is a known
smooth function of the world point it shows (scene_solid.pointmap gives the world point per pixel),
or an independent re-implementation in this file (a UV rasteriser, a PNG writer with all five
filters, a GLB with interleaved strided accessors). Every claim has a control that would go red if
the claim were vacuous.

Demo: SCENE_MESH_DEMO=<dir> python3 test/python/scene_mesh_test.py writes the "wave" figure as a
skinned GLB with a baked procedural texture and normal map, an STL and an OBJ into <dir>, and prints
the numbers (the tests are not run then).
"""
import math
import os
import struct
import sys
import tempfile
import time
import unittest
import zlib

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from structural3d import scene_nd as nd  # noqa: E402
from structural3d import figure_poses as fp  # noqa: E402
from structural3d import scene_solid as ss  # noqa: E402
from structural3d import scene_mesh as sm  # noqa: E402

PHASE = np.array([1.0, 2.0, 3.0])
FREQ = 6.0                                   # rad / m: the procedural colour's spatial frequency


def joints_of(pose="wave", root=None):
    p = fp.pose(pose) if isinstance(pose, str) else pose
    return {k: np.array(v) for k, v in fp.joints(p, 1.75, root=root).items()}


def colour_of(W):
    """The procedural colour of world points: smooth, per channel 0.5 + 0.5 sin(6 x + phase)."""
    return 0.5 + 0.5 * np.sin(FREQ * np.asarray(W, float) + PHASE)


def picture(solids, cam):
    """A synthetic picture of the solids: colour = colour_of(world point), background black."""
    pm = ss.pointmap(solids, cam)
    W = ss.to_world(pm["points"], cam)
    img = np.where(pm["mask"][..., None], colour_of(np.nan_to_num(W)), 0.0)
    return np.round(img * 255).astype(np.uint8), pm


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
    q = ((P - np.array(s["centre"])) @ np.array(s["axes"]).T) / np.array(s["half"])
    return np.max(np.abs(q), axis=1) - 1.0


def gradient(s, P, h=1e-6):
    g = np.zeros_like(P)
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        g[:, k] = (implicit(s, P + e) - implicit(s, P - e)) / (2 * h)
    return g / np.linalg.norm(g, axis=1, keepdims=True)


def rot(axis, deg):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    th = math.radians(deg)
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def angle_deg(a, b):
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.degrees(np.arccos(np.clip(np.sum(a * b, axis=-1), -1, 1)))


def uv_lookup(mesh, q):
    """(face, barycentrics) of the triangle containing the uv point q, by brute force."""
    uv, F = mesh["uvs"], mesh["faces"]
    A, B, C = uv[F[:, 0]], uv[F[:, 1]], uv[F[:, 2]]
    e1, e2, r = B - A, C - A, np.asarray(q, float) - A
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    b1 = (r[:, 0] * e2[:, 1] - r[:, 1] * e2[:, 0]) / det
    b2 = (e1[:, 0] * r[:, 1] - e1[:, 1] * r[:, 0]) / det
    hit = np.nonzero((b1 >= -1e-9) & (b2 >= -1e-9) & (b1 + b2 <= 1 + 1e-9))[0]
    if len(hit) == 0:
        return None, None
    f = hit[0]
    return f, np.array([1 - b1[f] - b2[f], b1[f], b2[f]])


def tbn_at(mesh, q):
    """The renderer's tangent frame at uv q: normalised interpolated N, T made perpendicular, B."""
    f, b = uv_lookup(mesh, q)
    idx = mesh["faces"][f]
    n = b @ mesh["normals"][idx]
    n /= np.linalg.norm(n)
    t = b @ mesh["tangents"][idx, :3]
    t -= (t @ n) * n
    t /= np.linalg.norm(t)
    return np.array([t, np.cross(n, t) * mesh["tangents"][idx[0], 3], n])


def interior(tex, pm, cam):
    """Seen texels whose 2 x 2 bilinear pixel footprint all shows the texel's own solid (away from
    silhouettes and from where one solid passes in front of another)."""
    seen = tex["seen"]
    P = tex["points"][seen].astype(float)
    px = cam.project(P)
    H, W = pm["index"].shape
    i = np.clip(np.floor(px[:, 0] - 0.5).astype(int), 0, W - 2)
    j = np.clip(np.floor(px[:, 1] - 0.5).astype(int), 0, H - 2)
    ch = tex["chart"][seen]
    idx = pm["index"]
    ok = (idx[j, i] == ch) & (idx[j + 1, i] == ch) & (idx[j, i + 1] == ch) & (idx[j + 1, i + 1] == ch)
    return seen, ok


def chart_local(mesh, k, xs, ys, size):
    u0, v0, u1, v1 = mesh["charts"][k]["uv"]
    return ((xs + 0.5) / size - u0) / (u1 - u0), ((ys + 0.5) / size - v0) / (v1 - v0)


def raster_parts(mesh, size):
    """An independent rasteriser: per texel, the set of parts whose triangles contain its centre
    (returned as a count of distinct parts and the last part)."""
    uv, F, part = mesh["uvs"], mesh["faces"], mesh["part"]
    claim = np.zeros((len(mesh["parts"]), size, size), dtype=bool)
    for f in F:
        T = uv[f] * size - 0.5
        x0, x1 = int(np.ceil(T[:, 0].min())), int(np.floor(T[:, 0].max()))
        y0, y1 = int(np.ceil(T[:, 1].min())), int(np.floor(T[:, 1].max()))
        if x1 < x0 or y1 < y0:
            continue
        X, Y = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        M = np.array([[T[1, 0] - T[0, 0], T[2, 0] - T[0, 0]], [T[1, 1] - T[0, 1], T[2, 1] - T[0, 1]]])
        if abs(np.linalg.det(M)) < 1e-12:
            continue
        b = np.linalg.solve(M, np.stack([X.ravel() - T[0, 0], Y.ravel() - T[0, 1]]))
        inside = (b[0] >= -1e-9) & (b[1] >= -1e-9) & (b[0] + b[1] <= 1 + 1e-9)
        claim[part[f[0]], Y.ravel()[inside], X.ravel()[inside]] = True
    return claim


# ------------------------------------------------------------------ shared fixtures

_CACHE = {}


def wave_scene():
    if "wave" not in _CACHE:
        S = ss.figure_solids(joints_of("wave"))
        mesh = sm.mesh_of(S, detail=16)
        cam = nd.Camera.look_at([0.6, 1.2, 4.0], [0, 0.95, 0], fov=30, size=(624, 912))
        img, pm = picture(S, cam)
        tex = sm.bake(mesh, img, cam, size=1024, normals=pm["normal"])
        _CACHE["wave"] = (S, mesh, cam, img, pm, tex)
    return _CACHE["wave"]


# ================================================================== 1. tessellation

class Tessellation(unittest.TestCase):
    def test_every_shell_watertight_after_welding_and_not_as_indexed(self):
        S, mesh = wave_scene()[:2]
        c = sm.check(mesh)
        self.assertTrue(c["watertight"])
        self.assertEqual(len(c["shells"]), len(S))
        self.assertTrue(all(s["watertight"] for s in c["shells"]))
        self.assertEqual((c["boundary_edges"], c["nonmanifold_edges"], c["degenerate_faces"]), (0, 0, 0))
        # control: AS INDEXED (no weld) the UV seams and pole copies leave open edges
        b, _ = sm._edge_stats(mesh["faces"])
        self.assertGreater(b, 100)

    def test_a_missing_face_or_a_flipped_face_is_caught(self):
        mesh = sm.mesh_of([{"type": "capsule", "a": [0, 0, 0], "b": [0, 1, 0], "radius": 0.2}], 12)
        cut = dict(mesh, faces=mesh["faces"][1:], shells=[(0, len(mesh["faces"]) - 1)])
        c = sm.check(cut)
        self.assertFalse(c["watertight"])
        self.assertEqual(c["boundary_edges"], 3)
        F = mesh["faces"].copy()
        F[5] = F[5][::-1]
        c2 = sm.check(dict(mesh, faces=F))
        self.assertFalse(c2["watertight"])
        self.assertGreater(c2["nonmanifold_edges"], 0)

    def test_outward_winding_positive_volume_flipped_control(self):
        S, mesh = wave_scene()[:2]
        c = sm.check(mesh)
        self.assertTrue(all(s["volume"] > 0 for s in c["shells"]))
        flipped = dict(mesh, faces=mesh["faces"][:, ::-1])
        self.assertTrue(all(s["volume"] < 0 for s in sm.check(flipped)["shells"]))
        # and each face's geometric normal agrees with its corners' outward normals
        V, F, N = mesh["vertices"], mesh["faces"], mesh["normals"]
        fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        self.assertTrue(np.all(np.einsum("ij,ij->i", fn, N[F].mean(axis=1)) > 0))

    def test_capsule_volume_converges_to_closed_form(self):
        r, L = 0.07, 0.4
        cap = {"type": "capsule", "a": [0.1, 0.2, -0.3], "b": (np.array([0.1, 0.2, -0.3]) + L * np.array([0.6, 0.8, 0])).tolist(),
               "radius": r}
        exact = math.pi * r * r * L + 4 / 3 * math.pi * r ** 3
        errs = [abs(sm.check(sm.mesh_of([cap], d))["volume"] - exact) / exact for d in (8, 16, 32, 64)]
        self.assertLess(errs[2], 0.02)
        self.assertTrue(all(e1 > e2 for e1, e2 in zip(errs, errs[1:])), errs)
        self.assertGreater(errs[0], 0.02)          # control: a coarse mesh is measurably off

    def test_ellipsoid_volume_converges_also_with_mirrored_axes(self):
        for A in (rot([1, 2, 3], 37), np.diag([-1.0, 1, 1]) @ rot([1, 2, 3], 37)):
            e = {"type": "ellipsoid", "centre": [0.3, 1.0, -0.2], "axes": A.tolist(), "radii": [0.15, 0.3, 0.1]}
            exact = 4 / 3 * math.pi * 0.15 * 0.3 * 0.1
            vols = [sm.check(sm.mesh_of([e], d))["volume"] for d in (8, 16, 32, 64)]
            errs = [abs(v - exact) / exact for v in vols]
            self.assertTrue(all(v > 0 for v in vols), f"det {np.linalg.det(A):+.0f}: {vols}")
            self.assertLess(errs[2], 0.02)
            self.assertTrue(all(e1 > e2 for e1, e2 in zip(errs, errs[1:])), errs)

    def test_vertices_on_the_surface_normals_unit_and_outward(self):
        S, mesh = wave_scene()[:2]
        V, N = mesh["vertices"], mesh["normals"]
        np.testing.assert_allclose(np.linalg.norm(N, axis=1), 1.0, atol=1e-12)
        for i, s in enumerate(S):
            sel = mesh["part"] == i
            self.assertLess(np.abs(implicit(s, V[sel])).max(), 1e-9, s["part"])
            self.assertLess(angle_deg(N[sel], gradient(s, V[sel])).max(), 1e-3, s["part"])
        # control: a vertex pushed 1 mm out is detected off the surface
        self.assertGreater(abs(implicit(S[0], V[0] + 1e-3 * N[0])[0]), 1e-4)

    def test_no_degenerate_faces_and_poles_are_single_positions(self):
        cap = {"type": "capsule", "a": [0, 0, 0], "b": [0, 1, 0], "radius": 0.2}
        for d in (4, 5, 16, 33):
            mesh = sm.mesh_of([cap], d)
            V, F = mesh["vertices"], mesh["faces"]
            area = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1) / 2
            self.assertGreater(area.min(), 1e-6, d)
            Vw, Fw = sm.weld(mesh)
            top = np.nonzero(np.all(np.abs(Vw - [0, 1.2, 0]) < 1e-12, axis=1))[0]
            self.assertEqual(len(top), 1)
            self.assertEqual(int(np.sum(np.any(Fw == top[0], axis=1))), d)     # a fan of `detail` triangles
            self.assertEqual(int(np.sum(np.all(np.abs(V - [0, 1.2, 0]) < 1e-12, axis=1))), d)   # UV copies

    def test_box_is_twelve_triangles_and_closed_ball_capsule_too(self):
        box = {"type": "box", "part": "crate", "centre": [0, 0.5, 0], "axes": rot([0, 1, 0], 30).tolist(),
               "half": [0.3, 0.2, 0.1]}
        ball = {"type": "capsule", "part": "ball", "a": [1, 1, 1], "b": [1, 1, 1], "radius": 0.1}
        mesh = sm.mesh_of([box, ball], 16)
        self.assertEqual(mesh["shells"][0], (0, 12))
        c = sm.check(mesh)
        self.assertTrue(c["watertight"])
        self.assertAlmostEqual(c["shells"][0]["volume"], 8 * 0.3 * 0.2 * 0.1, places=12)
        self.assertAlmostEqual(c["shells"][1]["volume"], 4 / 3 * math.pi * 0.001, delta=0.05 * 4 / 3 * math.pi * 0.001)
        Vw, Fw = sm.weld(sm.mesh_of([box], 16))
        self.assertEqual((len(Vw), len(Fw)), (8, 12))                       # 24 UV vertices weld to 8 corners
        self.assertEqual(len(sm.mesh_of([box], 16)["vertices"]), 24)

    def test_weld_merges_within_tol_and_drops_collapsed_faces(self):
        mesh = sm.mesh_of([{"type": "capsule", "a": [0, 0, 0], "b": [0, 1, 0], "radius": 0.2}], 8)
        V = mesh["vertices"].copy()
        f = mesh["faces"][40]
        V[f[1]] = V[f[0]]                     # an exact copy (weld's grid can split points 1e-10 apart)
        Vw, Fw = sm.weld(dict(mesh, vertices=V))
        V0, F0 = sm.weld(mesh)
        self.assertEqual(len(Vw), len(V0) - 1)
        self.assertLess(len(Fw), len(F0))                                   # the faces on that edge collapse
        self.assertTrue(np.all((Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 0] != Fw[:, 2])))
        V[f[1]] = V[f[0]] + 1e-6                                            # control: beyond tol stays apart
        self.assertEqual(len(sm.weld(dict(mesh, vertices=V))[1]), len(F0))

    def test_pole_uv_copies_sit_midway_over_their_fan_triangle(self):
        mesh = sm.mesh_of([{"type": "capsule", "a": [0, 0, 0], "b": [0, 1, 0], "radius": 0.2},
                           {"type": "ellipsoid", "centre": [1, 0, 0], "axes": np.eye(3).tolist(), "radii": [0.2, 0.3, 0.1]}], 12)
        V, F, uv = mesh["vertices"], mesh["faces"], mesh["uvs"]
        pole = np.zeros(len(V), dtype=bool)
        for k, s in enumerate(mesh["solids"]):
            sel = mesh["part"] == k
            ys = V[sel, 1]
            pole[np.nonzero(sel)[0][(ys == ys.max()) | (ys == ys.min())]] = True
        n = 0
        for f in F:
            ps = f[pole[f]]
            if len(ps) == 1:
                others = f[~pole[f]]
                self.assertAlmostEqual(uv[ps[0], 0], uv[others, 0].mean(), places=12)
                n += 1
        self.assertEqual(n, 4 * 12)

    def test_overlapping_shells_reported(self):
        c = sm.check(wave_scene()[1])
        self.assertTrue(c["overlapping_shells"])
        self.assertIn(["l_forearm", "l_upper_arm"], c["overlaps"])
        apart = sm.mesh_of([{"type": "capsule", "a": [0, 0, 0], "b": [0, 1, 0], "radius": 0.1},
                            {"type": "capsule", "a": [1, 0, 0], "b": [1, 1, 0], "radius": 0.1}], 8)
        self.assertFalse(sm.check(apart)["overlapping_shells"])               # control


# ================================================================== 2. UVs

class UVs(unittest.TestCase):
    def test_uvs_in_unit_square_and_every_triangle_inside_its_own_chart(self):
        mesh = wave_scene()[1]
        uv, F, part = mesh["uvs"], mesh["faces"], mesh["part"]
        self.assertTrue(np.all((uv >= 0) & (uv <= 1)))
        for f in F[::7]:
            self.assertTrue(np.all(part[f] == part[f[0]]))
        rect = np.array([c["uv"] for c in mesh["charts"]])[part[F[:, 0]]]
        U = uv[F]
        self.assertTrue(np.all(U[..., 0] >= rect[:, None, 0] - 1e-12) and np.all(U[..., 0] <= rect[:, None, 2] + 1e-12))
        self.assertTrue(np.all(U[..., 1] >= rect[:, None, 1] - 1e-12) and np.all(U[..., 1] <= rect[:, None, 3] + 1e-12))
        # control: the chart is FILLED (u spans the whole width, v the whole height)
        for k, c in enumerate(mesh["charts"]):
            sel = part == k
            self.assertAlmostEqual(uv[sel, 0].min(), c["uv"][0], places=12)
            self.assertAlmostEqual(uv[sel, 1].max(), c["uv"][3], places=12)

    def test_charts_do_not_overlap_rasterised_and_are_padded(self):
        mesh = wave_scene()[1]
        claim = raster_parts(mesh, 512)
        self.assertEqual(int(np.max(claim.sum(axis=0))), 1)
        self.assertGreater(int(claim.sum()), 0.4 * 512 * 512)                 # control: the atlas is used
        R = np.array([c["uv"] for c in mesh["charts"]]) * 1024
        for i in range(len(R)):
            for j in range(i + 1, len(R)):
                gap = max(R[j, 0] - R[i, 2], R[i, 0] - R[j, 2], R[j, 1] - R[i, 3], R[i, 1] - R[j, 3])
                self.assertGreaterEqual(gap, 4.0 - 1e-9, (mesh["parts"][i], mesh["parts"][j]))
        # control: the same rasteriser DOES see a double claim when two charts are made to overlap
        head = mesh["charts"][0]["uv"]
        moved = mesh["uvs"].copy()
        sel = mesh["part"] == 1
        moved[sel] = (moved[sel] - [mesh["charts"][1]["uv"][0], mesh["charts"][1]["uv"][1]]) * 0.5 + [head[0], head[1]]
        self.assertGreater(int(np.max(raster_parts(dict(mesh, uvs=moved), 128).sum(axis=0))), 1)

    def test_chart_area_proportional_to_surface_area(self):
        mesh = wave_scene()[1]
        c = sm.check(mesh)
        area = np.array([s["area"] for s in c["shells"]])
        chart = np.array([(r["uv"][2] - r["uv"][0]) * (r["uv"][3] - r["uv"][1]) for r in mesh["charts"]])
        ratio = (chart / chart.sum()) / (area / area.sum())
        self.assertLess(ratio.max() / ratio.min(), 1.1, ratio)               # the brief asked for 3; it is ~1.02
        ra, rc = np.argsort(np.argsort(area)), np.argsort(np.argsort(chart))
        self.assertGreater(np.corrcoef(ra, rc)[0, 1], 0.95)

    def test_v_runs_along_the_axis_and_u_half_is_the_front(self):
        S, mesh = wave_scene()[:2]
        V, uv, N = mesh["vertices"], mesh["uvs"], mesh["normals"]
        for k, s in enumerate(S):
            if s["type"] != "capsule" or s["part"] == "neck":
                continue
            sel = mesh["part"] == k
            u0, v0, u1, v1 = mesh["charts"][k]["uv"]
            su, tv = (uv[sel, 0] - u0) / (u1 - u0), (uv[sel, 1] - v0) / (v1 - v0)
            a, b = np.array(s["a"]), np.array(s["b"])
            along = (V[sel] - a) @ (b - a) / np.linalg.norm(b - a)
            self.assertGreater(np.corrcoef(tv, along)[0, 1], 0.95, s["part"])   # v = 0 at a, grows to b
            w = (b - a) / np.linalg.norm(b - a)
            fwd = np.array([0, 0, 1.0]) - w[2] * w
            if np.linalg.norm(fwd) < 0.3:
                continue
            front = (np.abs(su - 0.5) < 0.02) & (tv > 0.02) & (tv < 0.98)
            back = ((su < 0.02) | (su > 0.98)) & (tv > 0.02) & (tv < 0.98)
            self.assertTrue(front.any() and back.any())
            self.assertTrue(np.all(N[sel][front] @ fwd > 0), s["part"])
            self.assertTrue(np.all(N[sel][back] @ fwd < 0), s["part"])

    def test_twin_charts_are_mirror_images_in_a_symmetric_pose(self):
        S = ss.figure_solids(joints_of("stand"))
        mesh = sm.mesh_of(S, 16)
        names = mesh["parts"]
        mirrored = 0
        for k, p in enumerate(names):
            if not p.startswith("l_"):
                continue
            j = names.index("r_" + p[2:])
            A, B = mesh["part"] == k, mesh["part"] == j
            ca, cb = mesh["charts"][k]["uv"], mesh["charts"][j]["uv"]
            la = np.column_stack([(mesh["uvs"][A, 0] - ca[0]) / (ca[2] - ca[0]), (mesh["uvs"][A, 1] - ca[1]) / (ca[3] - ca[1])])
            lb = np.column_stack([(mesh["uvs"][B, 0] - cb[0]) / (cb[2] - cb[0]), (mesh["uvs"][B, 1] - cb[1]) / (cb[3] - cb[1])])
            key_b = {(round(1 - x, 6) % 1.0, round(y, 6)): i for i, (x, y) in enumerate(lb)}
            VA, VB = mesh["vertices"][A], mesh["vertices"][B]
            for i, (x, y) in enumerate(la):
                kk = (round(x, 6) % 1.0, round(y, 6))
                if kk in key_b:
                    np.testing.assert_allclose(VA[i] * [-1, 1, 1], VB[key_b[kk]], atol=1e-9)
                    mirrored += 1
        self.assertGreater(mirrored, 1000)
        # control: WITHOUT the u flip the vertices are not mirror images
        k, j = names.index("l_forearm"), names.index("r_forearm")
        np.testing.assert_raises(AssertionError, np.testing.assert_allclose,
                                 mesh["vertices"][mesh["part"] == k][20] * [-1, 1, 1],
                                 mesh["vertices"][mesh["part"] == j][20], 0, 1e-6)


# ================================================================== 3. tangents

class Tangents(unittest.TestCase):
    def fd(self, mesh):
        V, F, uv = mesh["vertices"], mesh["faces"], mesh["uvs"]
        E1, E2 = V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]
        d1, d2 = uv[F[:, 1]] - uv[F[:, 0]], uv[F[:, 2]] - uv[F[:, 0]]
        det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
        dPdu = (E1 * d2[:, 1:2] - E2 * d1[:, 1:2]) / det[:, None]
        dPdv = (E2 * d1[:, 0:1] - E1 * d2[:, 0:1]) / det[:, None]
        n = mesh["normals"][F].mean(axis=1)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        t = mesh["tangents"][F][..., :3].mean(axis=1)
        t -= np.sum(t * n, axis=1, keepdims=True) * n
        w = mesh["tangents"][F[:, 0], 3]
        return dPdu, dPdv, n, t, w

    def test_tangent_is_dPdu_and_bitangent_points_toward_decreasing_v(self):
        S = ss.figure_solids(joints_of("wave"))
        mesh = sm.mesh_of(S + [{"type": "box", "part": "prop", "centre": [1, 1, 0], "axes": rot([1, 1, 0], 20).tolist(),
                                 "half": [0.1, 0.2, 0.3]}], 32)
        dPdu, dPdv, n, t, w = self.fd(mesh)
        perp = lambda x: x - np.sum(x * n, axis=1, keepdims=True) * n      # noqa: E731
        e_t = angle_deg(t, perp(dPdu))
        B = np.cross(n, t) * w[:, None]
        # glTF's bitangent is perpendicular to the tangent; where u and v are not at right angles on
        # the surface (an ellipsoid) it is the part of -dP/dv perpendicular to the tangent
        tu = t / np.linalg.norm(t, axis=1, keepdims=True)
        mv = perp(-dPdv)
        e_b = angle_deg(B, mv - np.sum(mv * tu, axis=1, keepdims=True) * tu)
        self.assertTrue(np.all(np.sum(B * -dPdv, axis=1) > 0))              # toward DECREASING v
        self.assertLess(np.percentile(e_t, 99), 3.0)
        self.assertLess(np.percentile(e_b, 99), 3.0)
        self.assertLess(e_t.max(), 12.0)
        self.assertLess(e_b.max(), 12.0)
        self.assertTrue(np.all(w == 1.0))
        # control: the other handedness (w = -1) puts the bitangent along +v: every check fails
        e_flip = angle_deg(np.cross(n, t) * -w[:, None], perp(-dPdv))
        self.assertGreater(e_flip.min(), 150.0)

    def test_tangents_unit_and_perpendicular_to_normals(self):
        mesh = wave_scene()[1]
        T, N = mesh["tangents"], mesh["normals"]
        np.testing.assert_allclose(np.linalg.norm(T[:, :3], axis=1), 1.0, atol=1e-12)
        self.assertLess(np.abs(np.sum(T[:, :3] * N, axis=1)).max(), 1e-9)
        self.assertTrue(set(np.unique(T[:, 3]).tolist()) <= {1.0, -1.0})


# ================================================================== 4. bake

class Bake(unittest.TestCase):
    def test_seen_colours_are_the_surface_points_own_colours(self):
        S, mesh, cam, img, pm, tex = wave_scene()
        seen, ok = interior(tex, pm, cam)
        f = colour_of(tex["points"][seen].astype(float))
        err = np.abs(tex["base_color"][seen] / 255.0 - f).max(axis=1) * 255
        self.assertGreater(ok.mean(), 0.85)
        # picture and texture are both rounded to 1/255 (0.5 each), bilinear between pixel centres of
        # a smooth function adds ~1e-3; so 4/255 is generous for texels away from edges
        self.assertGreater(np.mean(err[ok] <= 4.0), 0.995, np.percentile(err[ok], [50, 99, 100]))
        self.assertGreater(np.mean(err <= 12.0), 0.95)

    def test_control_a_camera_shifted_by_30cm_fails_the_colour_check(self):
        S, mesh, cam, img, pm, tex = wave_scene()
        off = np.array([0.3, 0, 0])
        cam2 = nd.Camera.look_at(cam.c + off, np.array([0, 0.95, 0]) + off, fov=30, size=(624, 912))
        t2 = sm.bake(mesh, img, cam2, size=256)
        f = colour_of(t2["points"][t2["seen"]].astype(float))
        err = np.abs(t2["base_color"][t2["seen"]] / 255.0 - f).max(axis=1) * 255
        self.assertLess(np.mean(err <= 4.0), 0.3)

    def test_texel_points_match_an_independent_uv_lookup(self):
        S, mesh, cam, img, pm, tex = wave_scene()
        size = 1024
        rng = np.random.default_rng(3)
        ys, xs = np.nonzero(tex["chart"] >= 0)
        pick = rng.choice(len(xs), 300, replace=False)
        uv, F, V = mesh["uvs"], mesh["faces"], mesh["vertices"]
        A, B, C = uv[F[:, 0]], uv[F[:, 1]], uv[F[:, 2]]
        M = np.stack([B - A, C - A], axis=2)
        det = M[:, 0, 0] * M[:, 1, 1] - M[:, 0, 1] * M[:, 1, 0]
        for p in pick:
            q = np.array([(xs[p] + 0.5) / size, (ys[p] + 0.5) / size])
            r = q - A
            b1 = (r[:, 0] * M[:, 1, 1] - r[:, 1] * M[:, 0, 1]) / det
            b2 = (M[:, 0, 0] * r[:, 1] - M[:, 1, 0] * r[:, 0]) / det
            hit = np.nonzero((b1 >= -1e-9) & (b2 >= -1e-9) & (b1 + b2 <= 1 + 1e-9))[0]
            self.assertGreaterEqual(len(hit), 1)
            f = hit[0]
            P = (1 - b1[f] - b2[f]) * V[F[f, 0]] + b1[f] * V[F[f, 1]] + b2[f] * V[F[f, 2]]
            k = mesh["part"][F[f, 0]]
            self.assertEqual(tex["chart"][ys[p], xs[p]], k)
            got = tex["points"][ys[p], xs[p]].astype(float)
            self.assertLess(np.linalg.norm(got - P), 0.01)                   # within a facet's sagitta
            self.assertLess(abs(implicit(S[k], got)[0]), 1e-5)                # and ON the solid (float32)
            n = gradient(S[k], got[None])[0]
            self.assertGreater(float((got - P) @ n), -1e-6)                  # pushed OUT (a facet is inside)

    def test_bake_rasterises_exactly_the_texels_an_independent_rasteriser_finds(self):
        S, mesh, cam, img, pm, tex = wave_scene()
        t = sm.bake(mesh, img, cam, size=256, fill="none")
        claim = raster_parts(mesh, 256)
        mine = t["chart"] >= 0
        theirs = claim.any(axis=0)
        self.assertLessEqual(int(np.sum(mine != theirs)), 2)               # ties exactly on an edge
        np.testing.assert_array_equal(t["chart"][mine & theirs], np.argmax(claim, axis=0)[mine & theirs])

    def test_fill_mirror_self_takes_the_front_for_the_back_of_the_trunk(self):
        S, mesh, cam, img, pm, tex = wave_scene()
        size = 1024
        it = mesh["parts"].index("trunk")
        ys, xs = np.nonzero((tex["chart"] == it) & (tex["source"] == sm.SOURCES.index("mirror_self")))
        self.assertGreater(len(xs), 20000)
        s, t = chart_local(mesh, it, xs, ys, size)
        u0, v0, u1, v1 = mesh["charts"][it]["uv"]
        gx = np.floor((u0 + np.mod(0.5 - s, 1.0) * (u1 - u0)) * size).astype(int)
        gy = np.floor((v0 + t * (v1 - v0)) * size).astype(int)
        self.assertTrue(np.all(tex["seen"][gy, gx]))
        np.testing.assert_array_equal(tex["base_color"][ys, xs], tex["base_color"][gy, gx])
        # the source is the mirror image in the trunk's own left-up plane (front <-> back)
        tr = S[it]
        c, A = np.array(tr["centre"]), np.array(tr["axes"])
        Pb = tex["points"][ys, xs].astype(float)
        Pf = tex["points"][gy, gx].astype(float)
        q = (Pb - c) @ A.T
        q[:, 2] *= -1
        self.assertLess(np.percentile(np.linalg.norm(q @ A + c - Pf, axis=1), 95), 0.008)   # ~4 texels
        self.assertTrue(np.all(((Pb - c) @ A[2]) < 0.02))                    # the filled ones are at the back

    def test_far_side_is_never_seen(self):
        S, mesh, cam, img, pm, tex = wave_scene()
        cov = tex["chart"] >= 0
        P = tex["points"][cov].astype(float)
        k = tex["chart"][cov]
        n = np.zeros_like(P)
        for i, s in enumerate(S):
            n[k == i] = gradient(s, P[k == i])
        away = np.sum(n * (cam.c - P), axis=1) < 0
        self.assertGreater(away.sum(), 0.3 * len(P))
        self.assertEqual(int(np.sum(tex["seen"][cov] & away)), 0)
        self.assertGreater(int(np.sum(tex["seen"][cov] & ~away)), 0.25 * len(P))   # control

    def test_a_forearm_across_the_chest_hides_the_trunk_behind_it(self):
        pose = {"r_shoulder": [-0.15, -1, 0.35], "r_elbow": [1, 0.15, 0.25]}
        S = ss.figure_solids(joints_of(pose, root=[0, 0.9275, 0]))
        mesh = sm.mesh_of(S, 16)
        cam = nd.Camera.look_at([0.0, 1.15, 4.0], [0, 1.1, 0], fov=25, size=(480, 640))
        img, pm = picture(S, cam)
        tex = sm.bake(mesh, img, cam, size=512)
        it = mesh["parts"].index("trunk")
        arm = [s for s in S if s["part"] in ("r_forearm", "r_hand")]
        sel = tex["chart"] == it
        P = tex["points"][sel].astype(float)
        n = gradient(S[it], P)
        facing = np.sum(n * (cam.c - P), axis=1) / np.linalg.norm(cam.c - P, axis=1) > 0.3
        dist = np.linalg.norm(P - cam.c, axis=1)
        behind_arm = ss.raycast(arm, cam.c, P - cam.c)["t"] < dist - 1e-6
        free = ss.raycast(S, cam.c, P - cam.c)["t"] >= dist * (1 - 1e-6)
        seen = tex["seen"][sel]
        self.assertGreater(int(np.sum(facing & behind_arm)), 300)
        self.assertEqual(int(np.sum(seen & facing & behind_arm)), 0)
        self.assertGreater(np.mean(seen[facing & free]), 0.99)              # control: the rest is seen

    def test_front_view_sees_the_front_of_the_trunk_not_its_back(self):
        S, mesh, cam, img, pm, tex = wave_scene()
        self.assertTrue(0.3 <= tex["coverage"]["share"] <= 0.6, tex["coverage"]["share"])
        it = mesh["parts"].index("trunk")
        ys, xs = np.nonzero(tex["chart"] == it)
        s, t = chart_local(mesh, it, xs, ys, 1024)
        seen = tex["seen"][ys, xs]
        mid = (t > 0.25) & (t < 0.75)
        front = mid & (np.abs(s - 0.5) < 0.15)
        back = mid & ((s < 0.1) | (s > 0.9))
        self.assertGreater(seen[front].mean(), 0.9)
        self.assertEqual(int(seen[back].sum()), 0)
        cv = tex["coverage"]
        self.assertEqual(cv["seen"], int(tex["seen"].sum()))
        self.assertEqual(cv["texels"], int(np.sum(tex["chart"] >= 0)))
        self.assertAlmostEqual(cv["by_part"]["trunk"], seen.mean(), places=12)

    def test_fill_none_leaves_unseen_texels_black_with_alpha_zero(self):
        S, mesh, cam, img, pm, tex = wave_scene()
        t0 = sm.bake(mesh, img, cam, size=256, fill="none")
        cov = t0["chart"] >= 0
        un = cov & ~t0["seen"]
        self.assertTrue(np.all(t0["alpha"][un] == 0) and np.all(t0["base_color"][un] == 0))
        self.assertTrue(np.all(t0["alpha"][t0["seen"]] == 255))
        self.assertEqual(sum(t0["filled"].values()), 0)
        t1 = sm.bake(mesh, img, cam, size=256, fill="mean")                   # control
        self.assertTrue(np.all(t1["alpha"][cov] == 255))
        self.assertGreater(np.mean(t1["base_color"][un].max(axis=1) > 0), 0.99)
        self.assertEqual(t1["filled"]["mirror_twin"] + t1["filled"]["mirror_self"], 0)
        # "mean": an unseen texel has its part's mean seen colour
        it = mesh["parts"].index("trunk")
        m = (t1["chart"] == it)
        want = np.round(np.mean(t1["base_color"][m & t1["seen"]] / 255.0, axis=0) * 255)
        np.testing.assert_allclose(t1["base_color"][m & ~t1["seen"]][:50], np.tile(want, (50, 1)), atol=1.0)

    def test_fill_mirror_copies_the_seen_left_forearm_onto_the_hidden_right_one(self):
        S = ss.figure_solids(joints_of("stand"))
        mesh = sm.mesh_of(S, 16)
        cam = nd.Camera.look_at([4.0, 1.1, 0.3], [0, 1.0, 0], fov=25, size=(480, 640))   # the figure's LEFT side
        img, pm = picture(S, cam)
        size = 512
        tex = sm.bake(mesh, img, cam, size=size)
        names = mesh["parts"]
        il, ir = names.index("l_forearm"), names.index("r_forearm")
        self.assertGreater(tex["coverage"]["by_part"]["l_forearm"], 0.2)
        self.assertLess(tex["coverage"]["by_part"]["r_forearm"], 0.05)
        ys, xs = np.nonzero((tex["chart"] == ir) & (tex["source"] == sm.SOURCES.index("mirror_twin")))
        self.assertGreater(len(xs), 300)
        s, t = chart_local(mesh, ir, xs, ys, size)
        u0, v0, u1, v1 = mesh["charts"][il]["uv"]
        gx = np.floor((u0 + (1 - s) * (u1 - u0)) * size).astype(int)
        gy = np.floor((v0 + t * (v1 - v0)) * size).astype(int)
        self.assertTrue(np.all(tex["chart"][gy, gx] == il) and np.all(tex["seen"][gy, gx]))
        np.testing.assert_array_equal(tex["base_color"][ys, xs], tex["base_color"][gy, gx])
        # the twin texel shows the mirror image of the hidden texel's own point (a symmetric pose)
        Pr = tex["points"][ys, xs].astype(float)
        Pl = tex["points"][gy, gx].astype(float)
        self.assertLess(np.percentile(np.linalg.norm(Pr * [-1, 1, 1] - Pl, axis=1), 95), 0.004)
        # control: the colours are NOT what the right forearm's own points would have had
        own = np.round(colour_of(Pr) * 255)
        self.assertGreater(np.mean(np.abs(own - tex["base_color"][ys, xs]).max(axis=1) > 8), 0.5)
        self.assertEqual(tex["filled"]["mirror_twin"], int(np.sum(tex["source"] == sm.SOURCES.index("mirror_twin"))))

    def test_an_extra_occluder_hides_what_is_behind_it(self):
        S, mesh, cam, img, pm, tex0 = wave_scene()
        prop = {"type": "box", "centre": [0.0, 1.15, 0.6], "axes": np.eye(3).tolist(), "half": [0.1, 0.1, 0.02]}
        a = sm.bake(mesh, img, cam, size=256)
        b = sm.bake(mesh, img, cam, size=256, solids=[prop])
        it = mesh["parts"].index("trunk")
        sa, sb = a["seen"][a["chart"] == it].sum(), b["seen"][b["chart"] == it].sum()
        self.assertLess(sb, sa - 200)
        self.assertTrue(np.all(b["seen"] <= a["seen"]))                         # only hides, never reveals

    def test_dilation_colours_the_padding_but_stays_out_of_other_charts(self):
        S, mesh, cam, img, pm, tex = wave_scene()
        cov = tex["chart"] >= 0
        dil = tex["source"] == sm.SOURCES.index("dilated")
        self.assertGreater(dil.sum(), 1000)
        self.assertFalse(np.any(dil & cov))
        self.assertTrue(np.all(tex["alpha"][dil] == 0))
        self.assertGreater(np.mean(tex["base_color"][dil].max(axis=1) > 0), 0.95)
        # no texel outside a chart's rectangle grown by DILATE_TEXELS + 1 is touched
        R = np.array([c["uv"] for c in mesh["charts"]]) * 1024
        ys, xs = np.nonzero(dil)
        near = np.zeros(len(xs), dtype=bool)
        g = 5                                  # "a few" texels: 4 (+1 for texel centres), under half the 12-texel gap
        for r in R:
            near |= (xs + 0.5 >= r[0] - g) & (xs + 0.5 <= r[2] + g) & (ys + 0.5 >= r[1] - g) & (ys + 0.5 <= r[3] + g)
        self.assertTrue(np.all(near))
        far = ~cov & ~dil
        self.assertTrue(np.all(tex["base_color"][far] == 0))                    # control: the rest stays black


# ================================================================== 5. normal map

class NormalMap(unittest.TestCase):
    def decode(self, tex, sel):
        return tex["normal"][sel].astype(float) / 255.0 * 2 - 1

    def test_the_pictures_own_normals_bake_flat(self):
        S, mesh, cam, img, pm, tex = wave_scene()
        seen, ok = interior(tex, pm, cam)
        n = self.decode(tex, seen)[ok]
        dev = np.abs(tex["normal"][seen][ok].astype(int) - [128, 128, 255]).max(axis=1)
        self.assertGreater(np.mean(dev <= 6), 0.97, np.percentile(dev, [50, 95, 99]))
        self.assertLess(np.median(angle_deg(n, np.array([0, 0, 1.0]))), 1.5)
        flat = tex["normal"][tex["chart"] >= 0][~tex["seen"][tex["chart"] >= 0]]
        self.assertTrue(np.all(flat == [128, 128, 255]))                      # unseen: flat

    def test_normals_rotated_20_degrees_bake_a_20_degree_tilt_the_right_way(self):
        S, mesh, cam, img, pm, tex = wave_scene()
        # about the camera's y axis the tilt lies mostly along the limbs' tangents (u, around them);
        # about its x axis mostly along their bitangents (v): the second one tests the green channel
        for axis in ([0, 1, 0], [1, 0, 0]):
            Rc = rot(axis, 20)
            t2 = sm.bake(mesh, img, cam, size=512, normals=pm["normal"] @ Rc.T)
            seen, ok = interior(t2, pm, cam)
            tn = self.decode(t2, seen)[ok]
            tilt = angle_deg(tn, np.array([0, 0, 1.0]))
            if axis[1] == 1:
                self.assertLess(abs(np.mean(tilt) - 20.0), 3.0, (axis, np.mean(tilt)))
            # direction: rebuild the world normal from the mesh's own TBN at the texel (interpolated as
            # a renderer does, from an independent uv lookup) and compare with the rotated truth
            ys, xs = np.nonzero(seen)
            ys, xs = ys[ok], xs[ok]
            pick = np.random.default_rng(4).choice(len(xs), 300, replace=False)
            P = t2["points"][ys[pick], xs[pick]].astype(float)
            k = t2["chart"][ys[pick], xs[pick]]
            n_true = np.zeros_like(P)
            for i in np.unique(k):
                n_true[k == i] = gradient(S[i], P[k == i])
            want = (n_true @ cam.R.T) @ Rc.T @ cam.R                        # camera frame, rotate, back
            tbn = np.array([tbn_at(mesh, [(x + 0.5) / 512, (y + 0.5) / 512]) for x, y in zip(xs[pick], ys[pick])])
            tp = tn[pick]
            got = tp[:, 0:1] * tbn[:, 0] + tp[:, 1:2] * tbn[:, 1] + tp[:, 2:3] * tbn[:, 2]
            err = angle_deg(got, want)
            self.assertLess(np.percentile(err, 95), 3.0, (axis, np.percentile(err, [50, 95])))
            # a normal turned by 20 degrees about an axis tilts by less the more it points along it
            expect = angle_deg(n_true, want)
            self.assertLess(abs(np.mean(tilt[pick]) - np.mean(expect)), 1.0, (axis, np.mean(tilt[pick]), np.mean(expect)))
            if axis[0] == 1:
                # control: the green channel read the DirectX way (Y flipped) gives the wrong normal
                flipped = tp[:, 0:1] * tbn[:, 0] - tp[:, 1:2] * tbn[:, 1] + tp[:, 2:3] * tbn[:, 2]
                self.assertGreater(np.mean(angle_deg(flipped, want) > 10.0), 0.6)

    def test_without_normals_the_map_is_flat_everywhere(self):
        S, mesh, cam, img, pm, tex = wave_scene()
        t = sm.bake(mesh, img, cam, size=128)
        self.assertTrue(np.all(t["normal"][t["chart"] >= 0] == [128, 128, 255]))


# ================================================================== 6. PNG

def png_with_filters(a, filters):
    """An independent PNG writer applying the given filter type per row (cycled)."""
    a = np.asarray(a, dtype=np.uint8)
    if a.ndim == 2:
        a = a[:, :, None]
    H, W, C = a.shape
    rows = a.reshape(H, W * C).astype(int)
    out = bytearray()
    prev = np.zeros(W * C, dtype=int)
    for y in range(H):
        f = filters[y % len(filters)]
        r = rows[y]
        left = np.concatenate([np.zeros(C, int), r[:-C]])
        upleft = np.concatenate([np.zeros(C, int), prev[:-C]])
        if f == 0:
            e = r
        elif f == 1:
            e = r - left
        elif f == 2:
            e = r - prev
        elif f == 3:
            e = r - (left + prev) // 2
        else:
            p = left + prev - upleft
            pa, pb, pc = abs(p - left), abs(p - prev), abs(p - upleft)
            pred = np.where((pa <= pb) & (pa <= pc), left, np.where(pb <= pc, prev, upleft))
            e = r - pred
        out.append(f)
        out += bytes((e % 256).astype(np.uint8))
        prev = r

    def chunk(k, d):
        return struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d) & 0xFFFFFFFF)
    ct = {1: 0, 2: 4, 3: 2, 4: 6}[C]
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, ct, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(bytes(out))) + chunk(b"IEND", b""))


class PNG(unittest.TestCase):
    def test_round_trip_rgb_rgba_gray_odd_sizes(self):
        rng = np.random.default_rng(0)
        for shape in ((1, 1, 3), (7, 13, 3), (5, 3, 4), (9, 11), (1, 17), (31, 2, 4)):
            a = rng.integers(0, 256, shape, dtype=np.uint8)
            b = sm.read_png(sm.png_bytes(a))
            self.assertEqual(b.shape, a.shape)
            np.testing.assert_array_equal(a, b)
        data = sm.png_bytes(np.zeros((4, 4, 3), np.uint8))
        self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual(data[12:16], b"IHDR")

    def test_decoder_reads_all_five_filter_types(self):
        rng = np.random.default_rng(1)
        yy, xx = np.mgrid[0:9, 0:12]
        ramp = np.stack([(3 * xx + 5 * yy) % 256, (7 * xx) % 256, np.full_like(xx, 40) + 2 * yy], axis=2).astype(np.uint8)
        cases = [rng.integers(0, 256, shape, dtype=np.uint8) for shape in ((6, 9, 3), (5, 7, 4), (8, 5), (4, 6, 2))]
        ramp2 = (150 - 6 * xx + 3 * yy).astype(np.uint8)          # d/dx = -2 d/dy: Paeth's pb == pc ties
        for a in cases + [ramp, ramp[..., 0], np.repeat(np.repeat(ramp, 2, 0), 2, 1), ramp2,
                          np.stack([ramp2, ramp2[::-1], ramp2[:, ::-1]], axis=2)]:
            for filters in ([0], [1], [2], [3], [4], [0, 1, 2, 3, 4]):
                    np.testing.assert_array_equal(sm.read_png(png_with_filters(a, filters)), a, f"{a.shape} {filters}")

    def test_bad_crc_and_unsupported_pngs_are_refused(self):
        data = bytearray(sm.png_bytes(np.full((3, 3, 3), 7, np.uint8)))
        data[40] ^= 0xFF
        with self.assertRaisesRegex(ValueError, "CRC"):
            sm.read_png(bytes(data))
        with self.assertRaisesRegex(ValueError, "signature"):
            sm.read_png(b"GIF89a....")
        d16 = bytearray(sm.png_bytes(np.zeros((2, 2, 3), np.uint8)))
        d16[24] = 16                                             # bit depth byte of IHDR
        crc = zlib.crc32(bytes(d16[12:29])) & 0xFFFFFFFF
        d16[29:33] = struct.pack(">I", crc)
        with self.assertRaisesRegex(ValueError, "8-bit"):
            sm.read_png(bytes(d16))


# ================================================================== 7. GLB

class GLB(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        S, mesh, cam, img, pm, tex = wave_scene()
        cls.mesh, cls.tex, cls.S = mesh, tex, S
        cls.dir = tempfile.mkdtemp(prefix="scene_mesh_")
        cls.joints = joints_of("wave")
        cls.plain = sm.to_glb(mesh, os.path.join(cls.dir, "plain.glb"))
        cls.full = sm.to_glb(mesh, os.path.join(cls.dir, "full.glb"), textures=tex,
                             skeleton={"joints": cls.joints})

    def test_header_chunks_alignment_and_views_in_range(self):
        for info in (self.plain, self.full):
            with open(info["path"], "rb") as fh:
                data = fh.read()
            self.assertEqual(info["bytes"], len(data))
            magic, ver, length = struct.unpack("<III", data[:12])
            self.assertEqual((magic, ver, length), (0x46546C67, 2, len(data)))
            jl, jt = struct.unpack("<II", data[12:20])
            self.assertEqual(jt, 0x4E4F534A)
            self.assertEqual(jl % 4, 0)
            bl, bt = struct.unpack("<II", data[20 + jl:28 + jl])
            self.assertEqual(bt, 0x004E4942)
            self.assertEqual(bl % 4, 0)
            self.assertEqual(28 + jl + bl, len(data))
            g = sm.read_glb(data)
            js = g["json"]
            self.assertEqual(js["asset"]["version"], "2.0")
            self.assertIn("scene_mesh", js["asset"]["generator"])
            self.assertEqual(js["buffers"][0]["byteLength"], bl)
            for bv in js["bufferViews"]:
                self.assertEqual(bv["byteOffset"] % 4, 0)
                self.assertLessEqual(bv["byteOffset"] + bv["byteLength"], bl)
            for i, acc in enumerate(js["accessors"]):
                a = g["accessor"](i)
                self.assertEqual(len(a), acc["count"])
        # control: a truncated file is refused
        with self.assertRaisesRegex(ValueError, "bytes"):
            sm.read_glb(data[:-4])

    def test_attributes_read_back_equal_the_mesh_and_minmax_is_right(self):
        g = sm.read_glb(self.full["path"])
        prim = g["json"]["meshes"][0]["primitives"][0]
        at = prim["attributes"]
        m = self.mesh
        pos = g["accessor"](at["POSITION"])
        np.testing.assert_allclose(pos, m["vertices"], atol=1e-6)
        np.testing.assert_allclose(g["accessor"](at["NORMAL"]), m["normals"], atol=1e-6)
        np.testing.assert_allclose(g["accessor"](at["TANGENT"]), m["tangents"], atol=1e-6)
        np.testing.assert_allclose(g["accessor"](at["TEXCOORD_0"]), m["uvs"], atol=1e-6)
        acc = g["json"]["accessors"][at["POSITION"]]
        self.assertEqual(acc["min"], pos.min(axis=0).tolist())
        self.assertEqual(acc["max"], pos.max(axis=0).tolist())
        idx = g["accessor"](prim["indices"])
        self.assertEqual(g["json"]["accessors"][prim["indices"]]["componentType"], 5123)   # uint16: fits
        np.testing.assert_array_equal(idx.reshape(-1, 3), m["faces"])
        self.assertLess(int(idx.max()), len(pos))
        self.assertEqual(prim["mode"], 4)
        self.assertEqual((self.full["vertices"], self.full["triangles"]), (len(m["vertices"]), len(m["faces"])))

    def test_material_texture_image_wiring_and_bit_exact_textures(self):
        g = sm.read_glb(self.full["path"])
        js = g["json"]
        mat = js["materials"][js["meshes"][0]["primitives"][0]["material"]]
        pbr = mat["pbrMetallicRoughness"]
        self.assertEqual(pbr["metallicFactor"], 0.0)
        self.assertAlmostEqual(pbr["roughnessFactor"], 0.8)
        for ref, key in ((pbr["baseColorTexture"], "base_color"), (mat["normalTexture"], "normal")):
            img = js["images"][js["textures"][ref["index"]]["source"]]
            self.assertEqual(img["mimeType"], "image/png")
            bv = js["bufferViews"][img["bufferView"]]
            png = g["bin"][bv["byteOffset"]:bv["byteOffset"] + bv["byteLength"]]
            np.testing.assert_array_equal(sm.read_png(png), self.tex[key])
        self.assertNotIn("images", sm.read_glb(self.plain["path"])["json"])        # control: no textures given
        self.assertNotIn("baseColorTexture", sm.read_glb(self.plain["path"])["json"]["materials"][0]["pbrMetallicRoughness"])

    def test_rigid_skin_is_valid(self):
        self.assertTrue(self.full["skinned"])
        self.assertFalse(self.plain["skinned"])
        g = sm.read_glb(self.full["path"])
        js = g["json"]
        skin = js["skins"][0]
        nodes = js["nodes"]
        nj = len(skin["joints"])
        self.assertEqual(nj, len(sm.SKIN_JOINTS))
        acc = js["accessors"][skin["inverseBindMatrices"]]
        self.assertEqual((acc["type"], acc["count"]), ("MAT4", nj))
        ibm = g["accessor"](skin["inverseBindMatrices"])
        parent = {}
        for i, n in enumerate(nodes):
            for c in n.get("children", []):
                parent[c] = i
        roots = [j for j in skin["joints"] if j not in parent]
        self.assertEqual([nodes[j]["name"] for j in roots], ["pelvis"])
        self.assertEqual(skin["skeleton"], roots[0])

        def glob(i):
            M = np.eye(4)
            M[:3, 3] = nodes[i].get("translation", [0, 0, 0])
            return glob(parent[i]) @ M if i in parent else M
        for k, j in enumerate(skin["joints"]):
            np.testing.assert_allclose(ibm[k] @ glob(j), np.eye(4), atol=1e-6)
            self.assertEqual(nodes[j]["name"], sm.SKIN_JOINTS[k])
            par = sm.SKIN_PARENT[sm.SKIN_JOINTS[k]]
            if par:
                self.assertEqual(nodes[parent[j]]["name"], par)
        # joint positions are the parts' proximal joints
        name_glob = {nodes[j]["name"]: glob(j)[:3, 3] for j in skin["joints"]}
        np.testing.assert_allclose(name_glob["l_forearm"], self.joints["l_elbow"], atol=1e-6)
        np.testing.assert_allclose(name_glob["r_shin"], self.joints["r_knee"], atol=1e-6)
        neck = [x for x in self.S if x["part"] == "neck"][0]
        np.testing.assert_allclose(name_glob["head"], neck["b"], atol=1e-6)        # the head turns on the neck's top
        np.testing.assert_allclose(name_glob["neck"], self.joints["neck"], atol=1e-6)
        np.testing.assert_allclose(name_glob["pelvis"], (self.joints["l_hip"] + self.joints["r_hip"]) / 2, atol=1e-6)
        at = js["meshes"][0]["primitives"][0]["attributes"]
        J0, W0 = g["accessor"](at["JOINTS_0"]), g["accessor"](at["WEIGHTS_0"])
        self.assertTrue(np.all(J0 < nj))
        np.testing.assert_allclose(W0.sum(axis=1), 1.0, atol=1e-6)
        names = [sm.SKIN_JOINTS[j] for j in J0[:, 0]]
        self.assertEqual(names, [self.mesh["parts"][p] for p in self.mesh["part"]])
        mesh_node = [n for n in nodes if "mesh" in n][0]
        self.assertEqual(mesh_node["skin"], 0)

    def test_read_glb_handles_strided_offset_and_small_integer_accessors(self):
        # an independent hand-built GLB: interleaved POSITION (float) + TEXCOORD (ushort), stride 20,
        # a ubyte SCALAR with an accessor byteOffset, and a MAT4
        n = 5
        rng = np.random.default_rng(2)
        P = rng.normal(size=(n, 3)).astype("<f4")
        T = rng.integers(0, 65535, (n, 2)).astype("<u2")
        inter = b"".join(P[i].tobytes() + T[i].tobytes() + b"\x00\x00\x00\x00" for i in range(n))
        sc = bytes([9, 9, 9, 1, 2, 3, 4])
        M = np.arange(32, dtype="<f4").reshape(2, 4, 4)
        mat = b"".join(M[i].T.tobytes() for i in range(2))       # column-major
        binb = inter + b"\x00" * ((-len(inter)) % 4)
        o_sc = len(binb)
        binb += sc + b"\x00" * ((-len(sc)) % 4)
        o_m = len(binb)
        binb += mat
        import json as _json
        js = {"asset": {"version": "2.0"}, "buffers": [{"byteLength": len(binb)}],
              "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(inter), "byteStride": 20},
                              {"buffer": 0, "byteOffset": o_sc, "byteLength": len(sc)},
                              {"buffer": 0, "byteOffset": o_m, "byteLength": len(mat)}],
              "accessors": [{"bufferView": 0, "componentType": 5126, "count": n, "type": "VEC3"},
                            {"bufferView": 0, "byteOffset": 12, "componentType": 5123, "count": n, "type": "VEC2"},
                            {"bufferView": 1, "byteOffset": 3, "componentType": 5121, "count": 4, "type": "SCALAR"},
                            {"bufferView": 2, "componentType": 5126, "count": 2, "type": "MAT4"}]}
        jb = _json.dumps(js).encode()
        jb += b" " * ((-len(jb)) % 4)
        glb = struct.pack("<III", 0x46546C67, 2, 28 + len(jb) + len(binb)) + struct.pack("<II", len(jb), 0x4E4F534A) \
            + jb + struct.pack("<II", len(binb), 0x004E4942) + binb
        g = sm.read_glb(glb)
        np.testing.assert_array_equal(g["accessor"](0), P)
        np.testing.assert_array_equal(g["accessor"](1), T)
        np.testing.assert_array_equal(g["accessor"](2), [1, 2, 3, 4])
        np.testing.assert_array_equal(g["accessor"](3), M)
        js["accessors"][0]["count"] = n + 1                        # control: runs past its view
        jb2 = _json.dumps(js).encode()
        jb2 += b" " * ((-len(jb2)) % 4)
        glb2 = struct.pack("<III", 0x46546C67, 2, 28 + len(jb2) + len(binb)) + struct.pack("<II", len(jb2), 0x4E4F534A) \
            + jb2 + struct.pack("<II", len(binb), 0x004E4942) + binb
        with self.assertRaisesRegex(ValueError, "past the end"):
            sm.read_glb(glb2)["accessor"](0)


# ================================================================== 8. STL / OBJ

class STLOBJ(unittest.TestCase):
    def test_binary_stl_size_count_bounds_and_normals(self):
        mesh = wave_scene()[1]
        d = tempfile.mkdtemp(prefix="scene_mesh_")
        info = sm.to_stl(mesh, os.path.join(d, "f.stl"))
        Vw, Fw = sm.weld(mesh)
        self.assertEqual(info["triangles"], len(Fw))
        self.assertEqual(os.path.getsize(info["path"]), 84 + 50 * len(Fw))
        c = sm.check(mesh)
        np.testing.assert_allclose(info["bounds_mm"], np.array(c["bounds"]) * 1000, atol=1e-9)
        with open(info["path"], "rb") as fh:
            data = fh.read()
        self.assertFalse(data[:5] == b"solid")
        self.assertEqual(struct.unpack("<I", data[80:84])[0], len(Fw))
        rec = np.frombuffer(data[84:], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
        np.testing.assert_allclose(rec["v"], Vw[Fw] * 1000, atol=1e-3)
        fn = np.cross(rec["v"][:, 1] - rec["v"][:, 0], rec["v"][:, 2] - rec["v"][:, 0])
        self.assertTrue(np.all(np.einsum("ij,ij->i", fn, rec["n"]) > 0))
        np.testing.assert_allclose(np.linalg.norm(rec["n"], axis=1), 1.0, atol=1e-5)
        info_m = sm.to_stl(mesh, os.path.join(d, "m.stl"), scale=1.0)            # control: metres
        np.testing.assert_allclose(info_m["bounds_mm"], c["bounds"], atol=1e-12)

    def test_obj_reparses_and_the_mtl_names_the_pngs_written(self):
        S, mesh, cam, img, pm, tex = wave_scene()
        d = tempfile.mkdtemp(prefix="scene_mesh_")
        paths = sm.to_obj(mesh, os.path.join(d, "fig.obj"), textures=tex, name="fig")
        self.assertEqual(sorted(os.path.basename(p) for p in paths),
                         ["fig.mtl", "fig.obj", "fig_base_color.png", "fig_normal.png"])
        v, vt, f = [], [], []
        with open(os.path.join(d, "fig.obj")) as fh:
            for line in fh:
                k = line.split()
                if not k:
                    continue
                if k[0] == "v":
                    v.append([float(x) for x in k[1:]])
                elif k[0] == "vt":
                    vt.append([float(x) for x in k[1:]])
                elif k[0] == "f":
                    f.append([int(x.split("/")[0]) - 1 for x in k[1:]])
        self.assertEqual((len(v), len(vt), len(f)), (len(mesh["vertices"]), len(mesh["uvs"]), len(mesh["faces"])))
        np.testing.assert_allclose(np.array(v)[::97], mesh["vertices"][::97], atol=1e-8)
        np.testing.assert_allclose(np.array(vt)[::97], np.column_stack([mesh["uvs"][::97, 0], 1 - mesh["uvs"][::97, 1]]),
                                   atol=1e-8)                                  # v flipped for OBJ
        np.testing.assert_array_equal(np.array(f), mesh["faces"])
        with open(os.path.join(d, "fig.mtl")) as fh:
            mtl = fh.read()
        self.assertIn("map_Kd fig_base_color.png", mtl)
        self.assertIn("norm fig_normal.png", mtl)
        for name in ("fig_base_color.png", "fig_normal.png"):
            self.assertTrue(os.path.exists(os.path.join(d, name)))
        np.testing.assert_array_equal(sm.read_png(os.path.join(d, "fig_base_color.png")), tex["base_color"])
        bare = sm.to_obj(mesh, os.path.join(d, "bare.obj"))                    # control: no textures
        self.assertEqual(len(bare), 2)
        with open(os.path.join(d, "bare.mtl")) as fh:
            self.assertNotIn("map_Kd", fh.read())


# ================================================================== 9. bad input

class BadInput(unittest.TestCase):
    cap = {"type": "capsule", "a": [0, 0, 0], "b": [0, 1, 0], "radius": 0.1}

    def test_mesh_of_refuses_with_plain_messages(self):
        with self.assertRaisesRegex(ValueError, "infinite"):
            sm.mesh_of([{"type": "plane", "point": [0, 0, 0], "normal": [0, 1, 0]}])
        with self.assertRaisesRegex(ValueError, "capsule, ellipsoid, box"):
            sm.mesh_of([{"type": "cone"}])
        with self.assertRaisesRegex(ValueError, "empty"):
            sm.mesh_of([])
        with self.assertRaisesRegex(ValueError, "LIST"):
            sm.mesh_of(self.cap)
        for d in (3, 2.5, True, "16"):
            with self.assertRaisesRegex(ValueError, "detail"):
                sm.mesh_of([self.cap], d)
        with self.assertRaisesRegex(ValueError, "radius"):
            sm.mesh_of([dict(self.cap, radius=-1)])

    def test_bake_and_exporters_refuse_with_plain_messages(self):
        mesh = sm.mesh_of([self.cap], 8)
        cam = nd.Camera.look_at([0, 0.5, 3], [0, 0.5, 0], fov=40, size=(64, 64))
        img = np.zeros((64, 64, 3), np.uint8)
        with self.assertRaisesRegex(ValueError, "mesh_of"):
            sm.bake({"vertices": []}, img, cam)
        with self.assertRaisesRegex(ValueError, r"\(H, W, 3 or 4\)"):
            sm.bake(mesh, np.zeros((64, 64)), cam)
        with self.assertRaisesRegex(ValueError, "mirror, mean, none"):
            sm.bake(mesh, img, cam, size=64, fill="nearest")
        with self.assertRaisesRegex(ValueError, "size"):
            sm.bake(mesh, img, cam, size=8)
        with self.assertRaisesRegex(ValueError, "Camera"):
            sm.bake(mesh, img, object(), size=64)
        with self.assertRaisesRegex(ValueError, "normals"):
            sm.bake(mesh, img, cam, size=64, normals=np.zeros((64, 64)))
        with self.assertRaisesRegex(ValueError, "LIST"):
            sm.bake(mesh, img, cam, size=64, solids=self.cap)
        with self.assertRaisesRegex(ValueError, "y_up"):
            sm.to_glb(mesh, os.path.join(tempfile.gettempdir(), "x.glb"), y_up=False)
        with self.assertRaisesRegex(ValueError, "skeleton"):
            sm.to_glb(mesh, os.path.join(tempfile.gettempdir(), "x.glb"), skeleton={"neck": [0, 1, 0]})
        with self.assertRaisesRegex(ValueError, "uint8"):
            sm.png_bytes(np.zeros((4, 4, 3)))
        with self.assertRaisesRegex(ValueError, "RGB"):
            sm.png_bytes(np.zeros((4, 4, 2), np.uint8))
        with self.assertRaisesRegex(ValueError, "magic"):
            sm.read_glb(b"x" * 40)
        with self.assertRaisesRegex(ValueError, "scale"):
            sm.to_stl(mesh, os.path.join(tempfile.gettempdir(), "x.stl"), scale=0)
        with self.assertRaisesRegex(ValueError, "tol"):
            sm.weld(mesh, tol=0)


# ================================================================== demo

def demo(out):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    joints = joints_of("wave")
    S = ss.figure_solids(joints)
    mesh = sm.mesh_of(S, detail=24)
    cam = nd.Camera.look_at([0.6, 1.2, 4.0], [0, 0.95, 0], fov=30, size=(832, 1216))
    img, pm = picture(S, cam)
    with open(os.path.join(out, "source_picture.png"), "wb") as fh:
        fh.write(sm.png_bytes(img))
    tex = sm.bake(mesh, img, cam, size=1024, normals=pm["normal"])
    c = sm.check(mesh)
    glb = sm.to_glb(mesh, os.path.join(out, "wave_figure.glb"), textures=tex, skeleton={"joints": joints})
    stl = sm.to_stl(mesh, os.path.join(out, "wave_figure.stl"))
    obj = sm.to_obj(mesh, os.path.join(out, "wave_figure.obj"), textures=tex, name="wave_figure")
    print("scene_mesh demo: the 'wave' figure, detail 24, a 1024 atlas baked from a synthetic 832 x 1216 front view")
    print(f"  vertices {len(mesh['vertices'])}, triangles {len(mesh['faces'])}, shells {len(mesh['shells'])}, "
          f"welded vertices {len(sm.weld(mesh)[0])}")
    print(f"  check: watertight {c['watertight']}, boundary {c['boundary_edges']}, nonmanifold {c['nonmanifold_edges']}, "
          f"degenerate {c['degenerate_faces']}, volume {c['volume']:.5f} m^3 (sum of overlapping shells), "
          f"area {c['area']:.4f} m^2, overlapping_shells {c['overlapping_shells']} ({len(c['overlaps'])} pairs)")
    print(f"  bounds {np.round(c['bounds'], 4).tolist()}")
    cv = tex["coverage"]
    print(f"  coverage: {cv['seen']} of {cv['texels']} texels seen, share {cv['share']:.3f}")
    print("  by part: " + ", ".join(f"{k} {v:.2f}" for k, v in cv["by_part"].items()))
    print(f"  filled: {tex['filled']}")
    for p in [glb["path"], stl["path"]] + obj:
        print(f"  {p}  {os.path.getsize(p)} bytes")
    print(f"  glb: {glb}")
    print(f"  stl: triangles {stl['triangles']}, bounds_mm {np.round(stl['bounds_mm'], 1).tolist()}")
    print(f"  took {time.time() - t0:.1f} s")


if __name__ == "__main__":
    if os.environ.get("SCENE_MESH_DEMO"):
        demo(os.environ["SCENE_MESH_DEMO"])
    else:
        unittest.main(verbosity=1)
