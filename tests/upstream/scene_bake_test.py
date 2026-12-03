"""Tests for priv/geometry/scene_bake.py: per-vertex colour from one picture (glTF COLOR_0) onto a welded surface, and
the seam other bakers plug into. Run as `python3 test/python/scene_bake_test.py`.

Truth: a picture DRAWN from known per-vertex colours (scene_bake.preview, flat colours interpolated across each
triangle) and baked back; visibility checked against an independent method (scene_solid.raycast against the
figure's solids, not the depth buffer the bake uses); the GLB read back by a parser written here from the glTF 2.0
binary layout. Every claim has a control that must come out the other way: the picture through the WRONG camera
reads wrong colours; with occlusion switched off the hidden side is read; fill="none" leaves the unseen
transparent; a GLB written without colours has no COLOR_0; a baker that breaks the contract is refused.
"""
import json
import os
import struct
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from structural3d import figure_poses as fp  # noqa: E402
from structural3d import scene_asset as sa  # noqa: E402
from structural3d import scene_bake as sb  # noqa: E402
from structural3d import tool as door  # noqa: E402
from structural3d import scene_mesh as sm  # noqa: E402
from structural3d import scene_nd as nd  # noqa: E402
from structural3d import scene_project as sp  # noqa: E402
from structural3d import scene_solid as so  # noqa: E402
from structural3d import scene_weld as sw  # noqa: E402

SIZE = (600, 800)


def field(P):
    """The ground-truth colour of a surface point: a smooth function of position, 0..255."""
    c = np.asarray(P, dtype=float) - np.array([0.0, 1.0, 0.0])
    return np.clip(np.stack([0.5 + 1.2 * c[:, 0], 0.5 + 0.6 * c[:, 1], 0.5 + 1.2 * c[:, 2]], 1), 0, 1) * 255.0


def lines(path):
    with open(path) as fh:
        return fh.read().splitlines()


def read_glb(path):
    """A minimal glTF 2.0 binary reader: the JSON chunk and accessors as numpy arrays (no scene_mesh)."""
    with open(path, "rb") as fh:
        data = fh.read()
    magic, _version, length = struct.unpack("<III", data[:12])
    assert magic == 0x46546C67 and length == len(data)
    jl, _ = struct.unpack("<II", data[12:20])
    js = json.loads(data[20:20 + jl])
    bl, _ = struct.unpack("<II", data[20 + jl:28 + jl])
    binb = data[28 + jl:28 + jl + bl]
    ctype = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
    ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

    def acc(i):
        a = js["accessors"][i]
        bv = js["bufferViews"][a["bufferView"]]
        dt = np.dtype(ctype[a["componentType"]])
        k = ncomp[a["type"]]
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(binb, dtype=dt, count=a["count"] * k, offset=off).reshape(a["count"], k), a

    return js, acc


class Fixture:
    _cache = None

    @classmethod
    def get(cls):
        if cls._cache is None:
            shp = fp.figure("run")
            J = {k: [float(x) for x in v] for k, v in fp.joints(shp["pose"], shp["stature"], root=list(shp["root"])).items()}
            solids = sa.bridge_solids(so.figure_solids(J), J)
            w = sw.weld(solids, voxel=0.02)
            V, F = w["vertices"], w["faces"]
            ctr = V.mean(axis=0)
            cam = nd.Camera.look_at(eye=ctr + np.array([2.2, 0.4, 2.6]), target=ctr, fov=40, size=SIZE)
            wrong = nd.Camera.look_at(eye=ctr + np.array([-2.6, 0.4, -2.2]), target=ctr, fov=40, size=SIZE)
            truth = field(V).round().astype(np.uint8)
            pic = sb.preview(V, F, truth, cam, SIZE)
            cls._cache = {"J": J, "solids": solids, "V": V, "F": F, "cam": cam, "wrong": wrong, "truth": truth, "pic": pic}
        return cls._cache


class VertexColours(unittest.TestCase):
    def setUp(self):
        self.f = Fixture.get()

    def test_seen_vertices_read_the_picture_exactly(self):
        f = self.f
        r = sb.vertex_colours(f["V"], f["F"], f["pic"], f["cam"])
        seen = r["seen"]
        self.assertGreater(seen.mean(), 0.15)
        self.assertLess(seen.mean(), 0.6)                       # one side of a figure, never all of it
        err = np.abs(r["colours"][:, :3].astype(int) - f["truth"].astype(int)).max(axis=1)
        self.assertLess(float(err[seen].mean()), 1.0)
        self.assertLessEqual(float(np.percentile(err[seen], 99)), 3.0)
        self.assertTrue(np.all(r["colours"][:, 3] == 255))
        self.assertEqual(r["coverage"]["seen"], int(seen.sum()))

    def test_control_the_wrong_camera_reads_wrong_colours(self):
        f = self.f
        r = sb.vertex_colours(f["V"], f["F"], f["pic"], f["wrong"])
        err = np.abs(r["colours"][:, :3].astype(int) - f["truth"].astype(int)).max(axis=1)
        self.assertGreater(float(err[r["seen"]].mean()), 40.0)

    def test_seen_means_visible_by_an_independent_ray_cast(self):
        f = self.f
        V, cam = f["V"], f["cam"]
        vis = sb.visibility(V, f["F"], cam, SIZE)
        c = np.asarray(cam.c, dtype=float)
        d = V - c
        dist = np.linalg.norm(d, axis=1)
        hit = so.raycast(f["solids"], np.broadcast_to(c, V.shape), d / dist[:, None])["t"]
        # the welded surface lies on or just outside the solids' union (the fillet), so a seen vertex's ray reaches
        # the solids no earlier than ~2 cm before the vertex
        seen = vis["seen"]
        self.assertGreater(float((hit[seen] >= dist[seen] - 0.02).mean()), 0.99)
        # vertices facing the camera, in frame, but behind another part: the ray hits a solid well before them
        hidden = vis["in_frame"] & vis["facing_ok"] & ~vis["unoccluded"]
        self.assertGreater(int(hidden.sum()), 50)
        self.assertGreater(float((hit[hidden] < dist[hidden] - 0.05).mean()), 0.9)

    def test_control_without_occlusion_the_hidden_side_is_read(self):
        f = self.f
        V, cam = f["V"], f["cam"]
        loose = sb.visibility(V, f["F"], cam, SIZE, depth_tol=10.0)
        c = np.asarray(cam.c, dtype=float)
        d = V - c
        dist = np.linalg.norm(d, axis=1)
        hit = so.raycast(f["solids"], np.broadcast_to(c, V.shape), d / dist[:, None])["t"]
        wrongly = loose["seen"] & (hit < dist - 0.05)
        self.assertGreater(float(wrongly.sum() / max(loose["seen"].sum(), 1)), 0.03)

    def test_unseen_vertices_are_filled_from_neighbours_and_said_so(self):
        f = self.f
        r = sb.vertex_colours(f["V"], f["F"], f["pic"], f["cam"])
        unseen = ~r["seen"]
        self.assertTrue(np.all(r["source"][r["seen"]] == 0))
        self.assertTrue(np.all(r["source"][unseen] > 0))
        self.assertEqual(r["filled"]["neighbours"] + r["filled"]["mean"] + r["filled"]["grey"], int(unseen.sum()))
        err = np.abs(r["colours"][:, :3].astype(int) - f["truth"].astype(int)).max(axis=1)
        self.assertLess(float(np.median(err[unseen])), 25.0)     # a smooth field carries round; a guess, measured

    def test_control_fill_none_leaves_the_unseen_transparent(self):
        f = self.f
        r = sb.vertex_colours(f["V"], f["F"], f["pic"], f["cam"], fill="none")
        self.assertTrue(np.all(r["colours"][~r["seen"], 3] == 0))
        self.assertTrue(np.all(r["colours"][r["seen"], 3] == 255))

    def test_a_mask_restricts_what_is_read(self):
        f = self.f
        H, W = SIZE[1], SIZE[0]
        left = np.zeros((H, W), dtype=bool)
        left[:, : W // 2] = True
        r = sb.vertex_colours(f["V"], f["F"], f["pic"], f["cam"], mask=left)
        px = sb.visibility(f["V"], f["F"], f["cam"], SIZE)["px"]
        self.assertTrue(np.all(px[r["seen"], 0] < W / 2 + 1))
        self.assertGreater(r["why_unseen"]["off_mask"], 0)

    def test_bad_inputs_are_refused_in_words(self):
        f = self.f
        with self.assertRaisesRegex(ValueError, "vertices must be"):
            sb.vertex_colours(np.zeros((2, 3)), f["F"], f["pic"], f["cam"])
        with self.assertRaisesRegex(ValueError, "picture must be"):
            sb.vertex_colours(f["V"], f["F"], np.zeros((10, 10)), f["cam"])
        with self.assertRaisesRegex(ValueError, "camera must be"):
            sb.vertex_colours(f["V"], f["F"], f["pic"], object())
        with self.assertRaisesRegex(ValueError, "fill must be"):
            sb.vertex_colours(f["V"], f["F"], f["pic"], f["cam"], fill="mirror")


class Seam(unittest.TestCase):
    def setUp(self):
        self.f = Fixture.get()
        self.surface = {"vertices": self.f["V"], "faces": self.f["F"]}

    def tearDown(self):
        for name in ("test_ok", "test_bad", "test_net"):
            sb.unregister(name)

    def test_the_built_in_baker_is_listed_network_free(self):
        names = {b["name"]: b for b in sb.bakers()}
        self.assertIn("vertex_colour", names)
        self.assertFalse(names["vertex_colour"]["network"])
        self.assertEqual(names["vertex_colour"]["attributes"], ["COLOR_0"])
        out = sb.bake(self.surface, self.f["pic"], self.f["cam"])
        self.assertEqual(out["attributes"]["COLOR_0"].shape, (len(self.f["V"]), 4))

    def test_a_plugged_baker_is_held_to_the_contract(self):
        n = len(self.f["V"])
        sb.register("test_ok", lambda s, p, c, **o: {"attributes": {"COLOR_0": np.zeros((n, 4), np.uint8)}, "report": {"x": 1}})
        self.assertEqual(sb.bake(self.surface, self.f["pic"], self.f["cam"], method="test_ok")["report"], {"x": 1})
        sb.register("test_bad", lambda s, p, c, **o: {"attributes": {"COLOR_0": np.zeros((n - 1, 4), np.uint8)}})
        with self.assertRaisesRegex(ValueError, "one numeric row per vertex"):
            sb.bake(self.surface, self.f["pic"], self.f["cam"], method="test_bad")
        sb.register("test_bad", lambda s, p, c, **o: {"attributes": {"TEXCOORD_0": np.zeros((n, 2))}})
        with self.assertRaisesRegex(ValueError, "promised"):
            sb.bake(self.surface, self.f["pic"], self.f["cam"], method="test_bad")

    def test_a_network_baker_is_refused_where_none_is_allowed(self):
        n = len(self.f["V"])
        sb.register("test_net", lambda s, p, c, **o: {"attributes": {"COLOR_0": np.zeros((n, 4), np.uint8)}}, network=True)
        self.assertIn("test_net", [b["name"] for b in sb.bakers(network=True)])
        self.assertNotIn("test_net", [b["name"] for b in sb.bakers(network=False)])
        with self.assertRaisesRegex(ValueError, "calls a service"):
            sb.bake(self.surface, self.f["pic"], self.f["cam"], method="test_net", allow_network=False)
        sb.bake(self.surface, self.f["pic"], self.f["cam"], method="test_net")           # allowed by default

    def test_unknown_and_built_in(self):
        with self.assertRaisesRegex(ValueError, "no baker"):
            sb.bake(self.surface, self.f["pic"], self.f["cam"], method="nope")
        with self.assertRaisesRegex(ValueError, "built in"):
            sb.unregister("vertex_colour")


class Export(unittest.TestCase):
    def test_glb_carries_color_0_as_normalized_bytes_and_obj_as_vertex_colours(self):
        f = Fixture.get()
        mesh = sa.as_mesh(f["V"], f["F"], sw.cylindrical_uvs(f["V"]), f["solids"])
        cols = sb.vertex_colours(f["V"], f["F"], f["pic"], f["cam"])["colours"]
        with tempfile.TemporaryDirectory() as d:
            sm.to_glb(mesh, os.path.join(d, "a.glb"), colours=cols)
            js, acc = read_glb(os.path.join(d, "a.glb"))
            attrs = js["meshes"][0]["primitives"][0]["attributes"]
            self.assertIn("COLOR_0", attrs)
            arr, a = acc(attrs["COLOR_0"])
            self.assertEqual((a["componentType"], a["type"], a.get("normalized")), (5121, "VEC4", True))
            self.assertTrue(np.array_equal(arr, cols))
            # control: written without colours, there is no COLOR_0
            sm.to_glb(mesh, os.path.join(d, "b.glb"))
            js2, _ = read_glb(os.path.join(d, "b.glb"))
            self.assertNotIn("COLOR_0", js2["meshes"][0]["primitives"][0]["attributes"])
            sm.to_obj(mesh, os.path.join(d, "a.obj"), colours=cols)
            v = [l.split()[1:] for l in lines(os.path.join(d, "a.obj")) if l.startswith("v ")]
            self.assertTrue(all(len(x) == 6 for x in v))
            rgb = np.array([[float(t) for t in x[3:]] for x in v])
            self.assertLess(float(np.abs(rgb * 255 - cols[:, :3]).max()), 0.6)
            with self.assertRaisesRegex(ValueError, "colours must be"):
                sm.to_glb(mesh, os.path.join(d, "c.glb"), colours=cols[:-1])


class Door(unittest.TestCase):
    """figure_mesh through the tool door: welded and rigged surfaces take colours from a picture of their scene."""

    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp()
        a = door.call("figure_view", {"pose": "run", "yaw": 135, "pitch": 10, "frame": list(SIZE), "save_scene": "out/run.json"}, cls.root)
        assert a["ok"], a
        with open(os.path.join(cls.root, "out/run.json")) as fh:
            sc = json.load(fh)
        cam = sp.build_camera(sc["cameras"][0], sc)
        node = next(n["id"] for n in sc["nodes"] if (n.get("shape") or {}).get("type") == "skeleton")
        g = sp.evaluate(sc).geom[node]
        J = dict(zip(g["names"], g["points"].tolist()))
        solids = sa.bridge_solids(so.figure_solids(J), J)
        w = sw.weld(solids, voxel=0.02)
        pic = sb.preview(w["vertices"], w["faces"], field(w["vertices"]).round().astype(np.uint8), cam, SIZE)
        with open(os.path.join(cls.root, "pic.png"), "wb") as fh:
            fh.write(sm.png_bytes(pic))

    def _obj(self, r):
        p = os.path.join(self.root, next(x["path"] for x in r["files"] if x["kind"] == "obj"))
        rows = [l.split()[1:] for l in lines(p) if l.startswith("v ")]
        P = np.array([[float(t) for t in q[:3]] for q in rows])
        C = np.array([[float(t) for t in q[3:6]] for q in rows]) * 255.0
        return P, C

    def test_rigged_with_a_picture_bakes_color_0_on_the_posed_surface_and_carries_it_to_the_rest(self):
        r = door.call("figure_mesh", {"scene": "out/run.json", "surface": "rigged", "voxel": 0.02, "picture": "pic.png",
                                      "formats": ["glb", "obj"], "name": "rig"}, self.root)
        self.assertTrue(r["ok"], r.get("error"))
        c = r["result"]["colours"]
        self.assertEqual((c["method"], c["attribute"]), ("vertex_colour", "COLOR_0"))
        self.assertGreater(c["seen_share"], 0.15)
        self.assertIn("COLOR_0", r["summary"])
        self.assertTrue(any("guess" in a for a in r["assumed"]))
        js, acc = read_glb(os.path.join(self.root, next(x["path"] for x in r["files"] if x["kind"] == "glb")))
        glb_cols, _ = acc(js["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"])
        P, C = self._obj(r)                                   # the OBJ holds the surface POSED as in the scene
        self.assertLess(float(np.abs(glb_cols[:, :3].astype(float) - C).max()), 0.6)
        err = np.abs(C - field(P)).max(axis=1)
        self.assertLess(float(np.median(err)), 20.0)

    def test_welded_with_a_picture(self):
        r = door.call("figure_mesh", {"scene": "out/run.json", "surface": "welded", "voxel": 0.02, "picture": "pic.png",
                                      "formats": ["obj", "stl"], "name": "weld"}, self.root)
        self.assertTrue(r["ok"], r.get("error"))
        P, C = self._obj(r)
        self.assertLess(float(np.median(np.abs(C - field(P)).max(axis=1))), 20.0)
        self.assertTrue(any("STL has no colour" in x for x in r["cautions"]))

    def test_control_without_a_picture_there_are_no_colours(self):
        r = door.call("figure_mesh", {"scene": "out/run.json", "surface": "rigged", "voxel": 0.02, "name": "plain"}, self.root)
        self.assertTrue(r["ok"], r.get("error"))
        self.assertNotIn("colours", r["result"])
        js, _ = read_glb(os.path.join(self.root, next(x["path"] for x in r["files"] if x["kind"] == "glb")))
        self.assertNotIn("COLOR_0", js["meshes"][0]["primitives"][0]["attributes"])

    def test_a_missing_picture_is_an_error_in_words(self):
        r = door.call("figure_mesh", {"scene": "out/run.json", "surface": "welded", "voxel": 0.02, "picture": "nope.png"}, self.root)
        self.assertFalse(r["ok"])
        self.assertIn(r["error"]["kind"], ("bad_input", "not_found", "bad_params"))


if __name__ == "__main__":
    unittest.main(verbosity=1)
