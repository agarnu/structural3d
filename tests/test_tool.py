"""The tool door (structural3d.tool): its contract, every operation, every kind of error.

Run as `python3 -I tests/test_tool.py` from the repository root. Each claim about a result is checked
against something computed without the door (the library called directly, or a known geometry), and
the error tests are the controls: a door that answered ok to everything would fail half this file.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np  # noqa: E402
from structural3d import tool  # noqa: E402
from structural3d import scene_record as sr, scene_project as sp, scene_solid as ss, scene_mesh as sm, figure_poses as fp  # noqa: E402

SIZE = [832, 1216]
OK_KEYS = {"ok", "op", "version", "summary", "result", "files", "cautions", "assumed"}
ERR_KEYS = {"ok", "op", "version", "error"}
USED = set()
FLOOR = {"type": "box", "centre": [0, -0.05, 0], "axes": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "half": [4, 0.05, 4]}
CRATE = {"type": "box", "centre": [1.3, 0.4, -0.4], "axes": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "half": [0.4, 0.4, 0.4]}


def known_scene(pose="wave", at=(-0.3, 0.0, 0.3), extra=()):
    nodes = [sr.node("ann", shape=fp.figure(pose), translate=list(at), caption="A woman in a yellow raincoat.")]
    nodes += list(extra)
    return sr.scene(dim=3, id="known", nodes=nodes,
                    cameras=[sr.camera("main", eye=[1.2, 1.9, 4.2], target=[0, 0.9, 0], fov=50, w=SIZE[0], h=SIZE[1])])


def evidence(scene, node="ann", extras=(FLOOR,)):
    """(keypoints, point map) of a figure of a known scene: what a detector and a depth model would hand over."""
    rec, _ = sp.project(scene, "main")
    kp = [e for e in rec["elements"] if e["id"] == node][0]["keypoints"]
    cam = sp.build_camera(scene["cameras"][0], scene)
    g = sp.evaluate(scene).geom[node]
    joints = dict(zip(g["names"], g["points"].tolist()))
    pm = ss.pointmap(ss.figure_solids(joints), cam, step=4, extras=list(extras))
    return kp, pm["points"]


class Door(unittest.TestCase):

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="s3d-tool-")
        self.addCleanup(shutil.rmtree, self.root, True)

    def ok(self, op, params):
        a = tool.call(op, params, root=self.root)
        self.assertTrue(a["ok"], a.get("error"))
        self.assertEqual(set(a), OK_KEYS)
        self.assertEqual(json.loads(json.dumps(a)), a, "the answer is plain JSON")
        self.assertIsInstance(a["summary"], str)
        for f in a["files"]:
            full = os.path.join(self.root, f["path"])
            self.assertTrue(os.path.isfile(full), f)
            self.assertEqual(os.path.getsize(full), f["bytes"])
            self.assertFalse(os.path.isabs(f["path"]))
        USED.add(op)
        return a

    def err(self, op, params, kind):
        a = tool.call(op, params, root=self.root)
        self.assertFalse(a["ok"], "expected %s, got ok" % kind)
        self.assertEqual(set(a), ERR_KEYS)
        self.assertEqual(a["error"]["kind"], kind, a["error"])
        self.assertTrue(a["error"]["message"])
        return a["error"]

    def write(self, name, value):
        with open(os.path.join(self.root, name), "w") as fh:
            json.dump(value, fh)
        return name


class A_Contract(Door):

    def test_unknown_operation_names_the_nearest_and_then_all(self):
        e = self.err("figure_veiw", {}, "unknown_op")
        self.assertTrue(e["hint"].startswith("nearest: figure_view"), e["hint"])
        for name in tool.OPS:                      # a hint that lists three names must not read as the whole list
            self.assertIn(name, e["hint"])
        e = self.err("zzzzzz", {}, "unknown_op")
        self.assertTrue(e["hint"].startswith("all operations: "), e["hint"])

    def test_no_operation_says_the_op_is_missing_not_unknown(self):
        # a call whose params were lost used to answer "no operation None"
        e = self.err(None, {}, "unknown_op")
        self.assertIn('no "op"', e["message"])
        self.assertIn('"op"', e["hint"])
        self.assertNotIn("None", e["message"])
        e = self.err("zzzzzz", {}, "unknown_op")          # control: a wrong name is still "no operation"
        self.assertIn("no operation 'zzzzzz'", e["message"])

    def test_single_tool_reads_the_parameters_beside_op_or_op_inside_params(self):
        sc = tool.SCENE_JSON_EXAMPLE
        for args in ({"op": "scene_check", "params": {"scene": sc}},      # as documented
                     {"op": "scene_check", "scene": sc},                  # beside "op"
                     {"params": {"op": "scene_check", "scene": sc}}):     # "op" inside "params"
            a = tool.dispatch("s3d", args, root=self.root)
            self.assertTrue(a["ok"], (args.keys(), a.get("error")))
            self.assertTrue(a["result"]["valid"])
        a = tool.dispatch("s3d", {"params": {"scene": sc}}, root=self.root)   # control: no op anywhere
        self.assertFalse(a["ok"])
        self.assertIn('no "op"', a["error"]["message"])

    def test_a_missing_op_is_inferred_only_when_one_operation_fits(self):
        a = tool.dispatch("s3d", {"params": {"vanishing": {"+x": [1474, 307.2], "-z": [-450, 307.2], "y": None},
                                             "size": [1024, 768]}}, root=self.root)
        self.assertTrue(a["ok"], a.get("error"))
        self.assertEqual(a["op"], "camera_from_vanishing_points")
        self.assertIn("op: not given", a["assumed"][0])
        h = tool.dispatch("s3d", {"params": {"topic": "figure_view"}}, root=self.root)
        self.assertEqual((h["ok"], h["op"]), (True, "help"))                          # only help takes `topic`
        e = tool.dispatch("s3d", {"params": {"pose": "run"}}, root=self.root)       # control: three operations fit
        self.assertFalse(e["ok"])
        self.assertIn("figure_poses or figure_view or turnaround", e["error"]["hint"])

    def test_a_bare_scene_record_is_told_to_go_under_scene(self):
        e = self.err("scene_check", dict(tool.SCENE_JSON_EXAMPLE), "bad_params")
        self.assertIn("bare scene record", e["message"])
        self.assertIn('{"scene": <the record>}', e["hint"])
        self.assertIn('{"scene": <the record>}', tool.call("help", {"topic": "scene_json"})["summary"])

    def test_no_parameters_at_all_says_so(self):
        e = self.err("scene_check", {}, "bad_params")
        self.assertIn("no parameters at all", e["hint"])
        e = self.err("picture_to_scene", {"people": []}, "bad_params")   # control: some parameters came
        self.assertNotIn("no parameters at all", e["hint"])

    def test_the_yaw_text_names_the_three_quarter_diagonals(self):
        yaw = tool.OPS["figure_view"]["schema"]["properties"]["yaw"]["description"]
        self.assertIn("135/225 three-quarter behind", yaw)
        self.assertIn("45/315 three-quarter front", yaw)

    def test_the_command_line_says_when_params_were_not_given(self):
        env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
        cmd = [sys.executable, "-m", "structural3d", "call", "scene_check", "--root", self.root]
        piped = subprocess.run(cmd, input='{"scene": {}}', capture_output=True, text=True, env=env)
        hint = json.loads(piped.stdout)["error"]["hint"]
        self.assertIn("waiting on stdin", hint)
        empty = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, env=env)
        hint = json.loads(empty.stdout)["error"]["hint"]
        self.assertNotIn("waiting on stdin", hint)
        self.assertIn("No PARAMS argument was given", hint)
        dash = subprocess.run(cmd[:5] + ["-"] + cmd[5:], input=json.dumps({"scene": tool.SCENE_JSON_EXAMPLE}),
                              capture_output=True, text=True, env=env)
        self.assertTrue(json.loads(dash.stdout)["ok"])                   # control: with "-" it reads stdin

    def test_the_command_line_says_where_its_json_broke(self):
        env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
        base = [sys.executable, "-m", "structural3d", "call", "picture_to_scene", "--root", self.root]
        bad = '{"people": [{"keypoints": {"nose": [1, 2]}}, "flip": ["l_elbow"], "size": [1024, 1024]}'   # the [ never closed
        e = json.loads(subprocess.run(base + [bad], capture_output=True, text=True, env=env).stdout)["error"]
        self.assertIn("at character", e["message"])
        self.assertIn("close it with ]", e["message"])
        bad2 = '{"scene": {"nodes": [{"id": "a"}, {"id": "b"}}, "schema": "x"}}'                        # [ closed with }
        e2 = json.loads(subprocess.run(base[:4] + ["scene_check", base[5], base[6], bad2], capture_output=True, text=True,
                                       env=env).stdout)["error"]
        self.assertIn("is closed here with }: it needs ]", e2["message"])
        good = '{"people": [{"keypoints": {"nose": [1, 2]}}], "size": [1024, 1024]}'                     # control: valid JSON
        r = json.loads(subprocess.run(base + [good], capture_output=True, text=True, env=env).stdout)
        self.assertNotIn("not a JSON object", json.dumps(r))

    def test_a_parameter_named_as_small_models_name_it_gets_the_real_name(self):
        scene = known_scene()
        e = self.err("figure_mesh", {"scene": scene, "type": "GLB"}, "bad_params")
        self.assertIn('use "formats": ["glb"]', e["hint"])
        e = self.err("camera_from_vanishing_points", {"image": {"w": 1024, "h": 768},
                                                      "vanishing": {"+x": [2000, 307.2], "-z": [-200, 307.2], "y": None}}, "bad_params")
        self.assertIn('use "size": [1024, 768]', e["hint"])
        self.assertNotIn("did you mean target", e["hint"])                  # the old steer, by spelling alone
        e = self.err("figure_mesh", {"scene": scene, "save_mesh": "out/x.glb"}, "bad_params")
        self.assertIn('"name" is the file stem', e["hint"])
        e = self.err("figure_view", {"pose": "wave", "image": [1, 2]}, "bad_params")   # control: no "size" here, no synonym
        self.assertNotIn('use "size"', e["hint"])

    def test_formats_are_read_whatever_their_case(self):
        a = self.ok("figure_mesh", {"scene": known_scene(), "formats": ["GLB", ".stl"], "out_dir": "fc"})
        self.assertEqual(sorted(f["kind"] for f in a["files"]), ["glb", "stl"])
        self.err("figure_mesh", {"scene": known_scene(), "formats": ["FBX"]}, "bad_params")   # control: still only three

    def test_misspelt_parameter_is_refused_with_the_right_name(self):
        e = self.err("figure_view", {"pose": "wave", "yaww": 30}, "bad_params")
        self.assertIn("yaw", e["hint"])

    def test_missing_required_parameter(self):
        e = self.err("picture_to_scene", {"people": []}, "bad_params")
        self.assertIn("size", e["message"])

    def test_wrong_type(self):
        self.err("figure_view", {"pose": "wave", "yaw": "behind"}, "bad_params")
        self.err("figure_view", {"pose": "wave", "yaw": True}, "bad_params")
        self.err("figure_view", ["wave"], "bad_params")

    def test_enum(self):
        self.err("figure_view", {"pose": "wave", "align": "diagonal"}, "bad_params")

    def test_unknown_pose_names_the_nearest(self):
        e = self.err("figure_view", {"pose": "wavee"}, "bad_params")
        self.assertIn("wave", e["hint"])

    def test_a_file_that_is_not_there(self):
        self.err("scene_check", {"scene": "nothing.json"}, "bad_input")
        with open(os.path.join(self.root, "broken.json"), "w") as fh:
            fh.write("{not json")
        self.err("scene_check", {"scene": "broken.json"}, "bad_input")
        self.err("picture_surfaces", {"points": "nothing.npy"}, "bad_input")

    def test_an_invalid_scene_is_bad_input_and_says_why(self):
        e = self.err("scene_project", {"scene": {"schema": "crane-scene/1", "dim": 3, "nodes": [{"id": "a", "shape": {"type": "cone"}}]}}, "bad_input")
        self.assertIn("scene_check", e["hint"])

    def test_the_library_refusing_is_refused_with_its_own_sentence(self):
        e = self.err("camera_from_lines", {"segments": [[0, 0, 10, 10], [5, 0, 9, 3]], "size": SIZE}, "refused")
        self.assertIn("too few", e["message"])

    def test_the_door_never_raises(self):
        for params in ({"scene": 5}, {"scene": {"nodes": 7}}, {"scene": []}):
            a = tool.call("scene_project", params, root=self.root)
            self.assertFalse(a["ok"])
            self.assertIn(a["error"]["kind"], ("bad_params", "bad_input", "refused"))
        a = tool.call("adherence", {"plan": {"id": "x"}, "found": {"nose": "here"}}, root=self.root)
        self.assertFalse(a["ok"])
        self.assertNotEqual(a["error"]["kind"], "internal", a["error"])

    def test_same_call_same_answer(self):
        p = {"pose": "run", "yaw": 70, "pitch": 12}
        self.assertEqual(self.ok("figure_view", p), self.ok("figure_view", p))


class B_Root(Door):

    def test_a_path_that_leaves_the_root_is_refused(self):
        outside = tempfile.mkdtemp(prefix="s3d-outside-")
        self.addCleanup(shutil.rmtree, outside, True)
        target = os.path.join(outside, "x.json")
        for path in ("../x.json", target, "a/../../x.json"):
            self.err("figure_view", {"pose": "wave", "save_scene": path}, "refused")
        self.assertFalse(os.path.exists(target))
        with open(target, "w") as fh:
            json.dump(known_scene(), fh)
        self.err("scene_check", {"scene": target}, "refused")

    def test_a_symlink_out_of_the_root_is_refused(self):
        outside = tempfile.mkdtemp(prefix="s3d-outside-")
        self.addCleanup(shutil.rmtree, outside, True)
        os.symlink(outside, os.path.join(self.root, "door"))
        self.err("figure_view", {"pose": "wave", "save_scene": "door/x.json"}, "refused")
        self.assertEqual(os.listdir(outside), [])

    def test_control_inside_the_root_is_written(self):
        a = self.ok("figure_view", {"pose": "wave", "save_scene": "deep/er/x.json"})
        self.assertEqual(a["files"][0]["path"], os.path.join("deep", "er", "x.json"))

    def test_the_root_from_the_environment(self):
        code = ("import sys, json; sys.path.insert(0, %r); from structural3d import tool; "
                "a = tool.call('figure_view', {'pose': 'wave', 'save_scene': 's.json'}); print(a['ok'], a['files'][0]['path'])"
                % os.path.join(ROOT, "src"))
        env = dict(os.environ, STRUCTURAL3D_ROOT=self.root)
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=tempfile.gettempdir())
        self.assertEqual(r.stdout.strip(), "True s.json", r.stderr)
        self.assertTrue(os.path.isfile(os.path.join(self.root, "s.json")))


class C_Operations(Door):

    def test_help(self):
        a = self.ok("help", {})
        for name in tool.OPS:
            self.assertIn(name, a["summary"])
        self.assertIn("scene", self.ok("help", {"topic": "scene"})["summary"].lower())
        self.assertIn("yaw", self.ok("help", {"topic": "figure_view"})["summary"])
        self.assertIn("y DOWN", self.ok("help", {"topic": "conventions"})["summary"])
        self.assertIn("mannequin", self.ok("help", {"topic": "limits"})["summary"])
        self.err("help", {"topic": "everything"}, "bad_params")

    def test_every_help_topic_resolves(self):
        for topic in self.ok("help", {})["result"]["topics"]:
            self.assertGreater(len(self.ok("help", {"topic": topic})["summary"]), 200, topic)

    def test_the_json_reference_s_own_example_is_a_valid_scene(self):
        a = self.ok("help", {"topic": "scene_json"})
        example = a["result"]["example"]
        self.assertIn(json.dumps(example, indent=1), a["summary"])
        self.assertTrue(self.ok("scene_check", {"scene": example})["result"]["valid"])
        got = self.ok("scene_project", {"scene": example})
        self.assertEqual({e["id"] for e in got["result"]["elements"]}, {"floor", "table", "ann"})
        # the two mistakes the reference warns about are the ones the checker names
        wrong = json.loads(json.dumps(example))
        wrong["nodes"][1]["translate"] = [1, 0, 0]
        wrong["cameras"][0]["w"] = 1024
        problems = " ".join(self.ok("scene_check", {"scene": wrong})["result"]["problems"])
        self.assertIn("transform", problems)
        self.assertIn("image", problems)
        # a figure with the rest pose and no turn faces +z, as the reference says
        front = {"schema": "crane-scene/1", "dim": 3, "nodes": [{"id": "f", "shape": {"type": "skeleton", "rig": "body18", "stature": 1.7, "pose": {}}}],
                 "cameras": [{"id": "c", "pose": {"eye": [0, 1.2, 5], "target": [0, 1, 0]}, "lens": "gnomonic", "fov": 40, "image": {"w": 800, "h": 800}}]}
        self.assertEqual(self.ok("scene_project", {"scene": front})["result"]["elements"][0]["figure"]["facing"], "toward the viewer")

    def test_scene_check_says_not_valid_in_words_while_ok_says_it_ran(self):
        a = self.ok("scene_check", {"scene": {"schema": "crane-scene/1", "dim": 3, "nodes": [{"id": "a", "shape": {"type": "cone"}}]}})
        self.assertTrue(a["summary"].startswith("NOT VALID"))
        self.assertFalse(a["result"]["valid"])

    def test_versions(self):
        v = self.ok("versions", {})["result"]
        self.assertEqual(v["numpy"], np.version.version)
        self.assertEqual(v["structural3d"], tool._version())

    def test_scene_check(self):
        a = self.ok("scene_check", {"scene": known_scene()})
        self.assertEqual((a["result"]["valid"], a["result"]["nodes"], a["result"]["views"]), (True, ["ann"], ["main"]))
        bad = known_scene()
        bad["nodes"][0]["shape"] = {"type": "cone"}
        b = self.ok("scene_check", {"scene": self.write("bad.json", bad)})
        self.assertFalse(b["result"]["valid"])
        self.assertEqual(b["result"]["problems"], [str(x) for x in sr.validate(bad)])

    def test_scene_project_is_the_library_s_projection(self):
        scene = known_scene(extra=[sr.node("crate", shape=sr.box([0.8, 0.8, 0.8], anchor="base"), translate=[1.3, 0, -0.4])])
        a = self.ok("scene_project", {"scene": scene, "svg": "p.svg", "png": "p.png", "save_record": "rec.json"})
        rec, info = sp.project(scene, "main")
        self.assertEqual(a["summary"], sp.table(rec))
        self.assertEqual([e["id"] for e in a["result"]["elements"]], info["order"])
        ann = [e for e in a["result"]["elements"] if e["id"] == "ann"][0]
        truth = [e for e in rec["elements"] if e["id"] == "ann"][0]
        self.assertEqual(ann["figure"], truth["figure"])
        np.testing.assert_allclose(ann["bbox"], truth["bbox"], atol=0.05)
        with open(os.path.join(self.root, "rec.json")) as fh:
            self.assertEqual(json.load(fh)["elements"][0]["id"], rec["elements"][0]["id"])
        self.assertEqual(sorted(f["kind"] for f in a["files"]), ["page-record", "png", "svg"])
        self.err("scene_project", {"scene": scene, "view": "side"}, "bad_params")

    def test_figure_poses(self):
        a = self.ok("figure_poses", {})
        self.assertEqual(sorted(a["result"]["poses"]), sorted(fp.names()))
        b = self.ok("figure_poses", {"pose": "wave", "stature": 1.6})
        self.assertEqual(b["result"]["shape"], fp.figure("wave", stature=1.6))
        self.assertEqual(sr.validate(sr.scene(dim=3, nodes=[sr.node("a", shape=b["result"]["shape"])])), [])

    def test_figure_view_lands_in_the_slot_and_turns(self):
        slot = [116, 96, 716, 1160]
        seen = {}
        for yaw in (0, 180):
            a = self.ok("figure_view", {"pose": "stand", "slot": slot, "frame": SIZE, "yaw": yaw})
            e = a["result"]["elements"][0]
            x0, y0, x1, y1 = e["bbox"]
            self.assertGreaterEqual(x0, slot[0] - 0.5)
            self.assertLessEqual(x1, slot[2] + 0.5)
            self.assertAlmostEqual(y1, slot[3], delta=0.5)            # standing on the slot's lower edge
            self.assertAlmostEqual(y0, slot[1], delta=0.5)            # and filling its height
            seen[yaw] = e["figure"]
            self.assertTrue(a["result"]["pose_words"])
        self.assertEqual(seen[0]["facing"], "toward the viewer")
        self.assertEqual(seen[180]["facing"], "away from the viewer")
        self.assertNotEqual(seen[0]["left_is"], seen[180]["left_is"])
        self.assertIn("nose", seen[180]["hidden"])

    def test_figure_view_of_a_scene_s_own_figure(self):
        a = self.ok("figure_view", {"scene": self.write("s.json", known_scene()), "yaw": 90, "png": "v.png", "save_record": "plan.json"})
        self.assertEqual(a["result"]["node"], "ann")
        self.assertEqual(a["result"]["elements"][0]["caption"], "A woman in a yellow raincoat.")
        self.err("figure_view", {"scene": "s.json", "node": "bob"}, "bad_params")

    def test_turnaround(self):
        a = self.ok("turnaround", {"pose": "walk", "yaws": [0, 90, 180, 270], "png": "sheet.png"})
        facing = [v["figure"]["facing"] for v in a["result"]["views"]]
        self.assertEqual(facing[0], "toward the viewer")
        self.assertEqual(facing[2], "away from the viewer")
        self.assertEqual(len(a["summary"].split("\n")), 4)
        entities = {v["elements"][0].get("entity") for v in a["result"]["views"]}
        self.assertEqual(len(entities), 1)

    def test_camera_from_lines_recovers_a_known_camera(self):
        from structural3d import scene_lines as lines
        boxes = sr.scene(dim=3, nodes=[sr.node("b%d" % i, shape=sr.box([1.0 + i % 2, 1.2, 0.8 + i % 3], anchor="base"),
                                               translate=[i * 1.7 - 3.0, 0.0, -(i % 3) * 1.5]) for i in range(5)],
                         cameras=[sr.camera("known", eye=[5.0, 2.4, 7.0], target=[0.0, 0.6, -1.0], fov=55, w=SIZE[0], h=SIZE[1])])
        a = self.ok("camera_from_lines", {"segments": self.write("segs.json", lines.segments_of(boxes, "known")), "size": SIZE})
        self.assertAlmostEqual(a["result"]["fov"], 55.0, delta=0.5)
        self.assertTrue(a["result"]["reliable"])
        self.assertEqual(a["result"]["camera"]["image"]["w"], SIZE[0])

    def test_camera_from_vanishing_points_by_design_and_by_measurement(self):
        from structural3d import scene_nd as nd
        true = nd.Camera.look_at([4, 3, 6], [0, 0.5, 0], fov=50, size=tuple(SIZE))
        vps = {k: v.tolist() for k, v in nd.vanishing_points(true).items()}
        # by design: points that agree give the construction's camera, and it draws what the true camera draws
        scene = known_scene()
        a = self.ok("camera_from_vanishing_points", {"vanishing": vps, "size": SIZE, "eye": [4, 3, 6], "id": "vp",
                                                     "scene": scene, "save_scene": "with_vp.json"})
        self.assertTrue(a["result"]["exact"])
        self.assertEqual(a["result"]["kind"], "three-point")
        self.assertAlmostEqual(a["result"]["fov_width_deg"], 50.0, delta=0.01)
        got = self.ok("scene_project", {"scene": "with_vp.json", "view": "vp"})["result"]["elements"][0]
        want_scene = dict(scene, cameras=[sr.camera("true", eye=[4, 3, 6], target=[0, 0.5, 0], fov=50, w=SIZE[0], h=SIZE[1])])
        want = sp.project(want_scene, "true")[0]["elements"][0]
        np.testing.assert_allclose(got["bbox"], want["bbox"], atol=0.06)
        # by measurement: the same points 12 px off, with the principal point known
        noisy = {k: [v[0] + 12.0, v[1] - 7.0] for k, v in vps.items()}
        b = self.ok("camera_from_vanishing_points", {"vanishing": noisy, "size": SIZE})
        self.assertFalse(b["result"]["exact"])
        self.assertGreater(max(b["result"]["moved"].values()), 1.0)
        self.assertLess(b["result"]["max_residual_deg"], 1.0)
        self.assertTrue(any("middle of the picture" in s for s in b["assumed"]))
        self.assertIn("fitted", b["summary"])
        # CONTROL: asked for the construction, the same measured points and centre are refused, in its own words
        e = self.err("camera_from_vanishing_points", {"vanishing": noisy, "size": SIZE, "center": [SIZE[0] / 2, SIZE[1] / 2], "exact": True}, "refused")
        self.assertIn("orthocentre", e["message"])
        # two-point: verticals stay parallel
        c = self.ok("camera_from_vanishing_points", {"vanishing": {"+x": [1500, 600], "-z": [-700, 600], "y": None}, "size": SIZE})
        self.assertEqual(c["result"]["kind"], "two-point")
        self.assertIsNone(c["result"]["fitted"]["+y"])
        self.assertAlmostEqual(c["result"]["center"][1], 600.0, delta=0.01)      # on the horizon, not at the middle (608)
        self.assertIn("moved", c["summary"])                                     # and the first line says so
        self.assertAlmostEqual(c["result"]["f"] ** 2, (1500 - 416) * (416 + 700), delta=5.0)
        self.err("camera_from_vanishing_points", {"vanishing": {"+x": [1500, 600]}, "size": SIZE}, "refused")
        self.err("camera_from_vanishing_points", {"vanishing": [], "size": SIZE}, "bad_params")

    def test_picture_to_scene_without_depth_says_what_it_assumed(self):
        kp, _ = evidence(known_scene())
        a = self.ok("picture_to_scene", {"size": SIZE, "people": [{"keypoints": kp}]})
        self.assertEqual(a["result"]["camera"]["source"], "assumed")
        self.assertFalse(a["result"]["camera"]["reliable"])
        self.assertGreater(len(a["assumed"]), 0)
        self.assertGreater(len(a["result"]["figures"][0]["ambiguous"]), 0)

    def test_picture_to_scene_flip_reads_a_limb_the_other_way(self):
        kp, _ = evidence(known_scene())
        base = self.ok("picture_to_scene", {"size": SIZE, "people": [{"keypoints": kp}], "save_scene": "a.json"})
        fig = base["result"]["figures"][0]
        self.assertIn("flip", base["summary"])                       # the answer says how to reach the other reading
        self.assertNotIn("None", base["summary"])
        name = fig["ambiguous"][0]
        self.assertIn(fig["ambiguous_detail"][name]["reads"], ("toward the viewer", "away from the viewer"))
        other = self.ok("picture_to_scene", {"size": SIZE, "people": [{"keypoints": kp}], "flip": [name], "save_scene": "b.json"})
        self.assertEqual(other["result"]["figures"][0]["flipped"], [name])
        self.assertLess(other["result"]["figures"][0]["off_joints_heads"], 0.1)       # the same picture
        with open(os.path.join(self.root, "a.json")) as fa, open(os.path.join(self.root, "b.json")) as fb:
            sa, sb = json.load(fa), json.load(fb)
        self.assertEqual(sr.validate(sb), [])
        # the other reading lives in the SAME scene: the ground and the picture's camera are still there
        self.assertEqual([n["id"] for n in sb["nodes"]], [n["id"] for n in sa["nodes"]])
        self.assertEqual(sb["cameras"], sa["cameras"])
        self.assertEqual(other["result"]["nodes"], base["result"]["nodes"])
        ja = dict(zip(*[sp.evaluate(sa).geom["figure"][k] for k in ("names", "points")]))
        jb = dict(zip(*[sp.evaluate(sb).geom["figure"][k] for k in ("names", "points")]))
        moved = max(float(np.linalg.norm(np.asarray(ja[k]) - np.asarray(jb[k]))) for k in ja)
        self.assertGreater(moved, 0.03)                                # a different figure in 3D
        # and it is the same PICTURE: seen through the picture's own camera its joints land where the first reading's do
        pa = sp.project(sa, sa["cameras"][0]["id"])[0]["elements"]
        pb = sp.project(sb, sb["cameras"][0]["id"])[0]["elements"]
        ka = [e for e in pa if e.get("keypoints")][0]["keypoints"]
        kb = [e for e in pb if e.get("keypoints")][0]["keypoints"]
        head = [e for e in pa if e.get("keypoints")][0]["head_size"]
        off = max(float(np.hypot(ka[k][0] - kb[k][0], ka[k][1] - kb[k][1])) for k in ka if k in kb)
        self.assertLess(off / head, 0.15, "the flipped figure draws a different picture")
        e = self.err("picture_to_scene", {"size": SIZE, "people": [{"keypoints": kp}], "flip": ["tail"]}, "bad_params")
        self.assertIn(name, e["hint"])
        self.err("picture_to_scene", {"size": SIZE, "people": [{"keypoints": kp}, {"keypoints": kp}], "flip": [name]}, "bad_params")

    def test_picture_to_scene_with_a_point_map_measures_the_camera(self):
        scene = known_scene()
        kp, points = evidence(scene)
        np.save(os.path.join(self.root, "points.npy"), points)
        a = self.ok("picture_to_scene", {"size": SIZE, "people": self.write("people.json", [{"keypoints": kp}]),
                                         "points": "points.npy", "save_scene": "fitted.json"})
        cam = a["result"]["camera"]
        self.assertEqual((cam["source"], cam["reliable"]), ("points", True))
        self.assertAlmostEqual(cam["fov"], 50.0, delta=1.0)
        self.assertAlmostEqual(cam["height"], 1.9, delta=0.05)
        fig = a["result"]["figures"][0]
        self.assertLess(fig["off_joints_heads"], 0.1)
        self.assertAlmostEqual(fig["stature"], 1.75, delta=0.12)
        with open(os.path.join(self.root, "fitted.json")) as fh:
            self.assertEqual(sr.validate(json.load(fh)), [])
        # the scene goes on to the other operations by its path
        b = self.ok("turnaround", {"scene": "fitted.json", "yaws": [0, 180]})
        self.assertEqual(len(b["result"]["views"]), 2)
        np.savez(os.path.join(self.root, "points.npz"), points=points)
        c = self.ok("picture_to_scene", {"size": SIZE, "people": [{"keypoints": kp}], "points": "points.npz"})
        self.assertEqual(c["result"]["camera"]["fov"], cam["fov"])

    def test_picture_to_scene_several_people(self):
        other = sr.node("bob", shape=fp.figure("stand"), translate=[0.9, 0.0, -0.2])
        scene = known_scene(extra=[other])
        rec, _ = sp.project(scene, "main")
        people = [{"keypoints": e["keypoints"]} for e in rec["elements"] if e.get("keypoints")]
        self.assertEqual(len(people), 2)
        a = self.ok("picture_to_scene", {"size": SIZE, "people": people})
        self.assertEqual(a["result"]["mode"], "ensemble")
        self.assertEqual([q["role"] for q in a["result"]["people"]], ["main", "main"])
        self.assertEqual(len(a["result"]["figures"]), 2)

    def test_picture_to_scene_reads_a_detector_s_json(self):
        kp, _ = evidence(known_scene())
        from structural3d import figure_poses  # noqa: F401
        names = ["nose", "neck", "r_shoulder", "r_elbow", "r_wrist", "l_shoulder", "l_elbow", "l_wrist", "r_hip", "r_knee",
                 "r_ankle", "l_hip", "l_knee", "l_ankle", "r_eye", "l_eye", "r_ear", "l_ear"]
        flat = []
        for n in names:
            x, y = kp.get(n, [0, 0])
            flat += [x, y, 0.9 if n in kp else 0.0]
        detector = {"people": [{"pose_keypoints_2d": flat}], "canvas_width": SIZE[0], "canvas_height": SIZE[1]}
        a = self.ok("picture_to_scene", {"size": SIZE, "openpose": detector})
        self.assertLess(a["result"]["figures"][0]["off_joints_heads"], 0.1)
        self.err("picture_to_scene", {"size": SIZE, "people": []}, "bad_input")

    def test_picture_surfaces_finds_the_floor_and_the_crate(self):
        _, points = evidence(known_scene(), extras=(FLOOR, CRATE))
        np.save(os.path.join(self.root, "points.npy"), points)
        a = self.ok("picture_surfaces", {"points": "points.npy"})
        kinds = [q["kind"] for q in a["result"]["planes"]]
        self.assertIn("level", kinds)
        self.assertGreaterEqual(len(a["result"]["objects"]), 1)
        self.assertNotIn("mask", a["result"]["objects"][0])
        self.assertLess(len(json.dumps(a)), 6000)

    def test_figure_mesh_writes_files_a_reader_accepts(self):
        scene = known_scene()
        a = self.ok("figure_mesh", {"scene": scene, "formats": ["glb", "stl", "obj"], "out_dir": "m", "name": "ann"})
        self.assertTrue(a["result"]["watertight"])
        self.assertEqual(sorted(f["kind"] for f in a["files"]), ["glb", "mtl", "obj", "stl"])
        glb = sm.read_glb(os.path.join(self.root, "m", "ann.glb"))
        self.assertEqual(len(glb["json"].get("skins", [])), 1)
        self.assertAlmostEqual(a["result"]["bounds_height"], 1.75, delta=0.25)
        self.assertIn("not its stature", a["summary"])
        self.assertTrue(any("mannequin" in s for s in a["assumed"]))
        self.err("figure_mesh", {"scene": scene, "formats": ["fbx"]}, "bad_params")

    def test_figure_mesh_welded_and_rigged_are_one_closed_surface(self):
        scene = known_scene(pose="run")
        r = self.ok("figure_mesh", {"scene": scene, "surface": "rigged", "formats": ["glb", "stl"], "out_dir": "w", "name": "ann"})
        self.assertEqual((r["result"]["closed"], r["result"]["components"], r["result"]["genus"]), (True, 1, 0.0))
        self.assertTrue(r["result"]["posed"]["closed"])
        self.assertLess(r["result"]["posed"]["folded_share"], 0.05)
        glb = sm.read_glb(os.path.join(self.root, "w", "ann.glb"))
        prim = glb["json"]["meshes"][0]["primitives"][0]
        self.assertIn("WEIGHTS_0", prim["attributes"])
        w = self.ok("figure_mesh", {"scene": scene, "surface": "welded", "out_dir": "w2"})
        self.assertEqual(w["result"]["components"], 1)
        s = self.ok("figure_mesh", {"scene": scene, "out_dir": "w3"})              # control: the shells are not one surface
        self.assertTrue(s["result"]["overlapping_shells"])
        self.err("figure_mesh", {"scene": scene, "surface": "rigged", "picture": "p.png"}, "bad_input")   # no such picture
        self.err("figure_mesh", {"scene": scene, "surface": "rigged", "voxel": 0.5}, "bad_params")

    def test_figure_mesh_rigged_takes_colours_per_vertex_from_a_picture(self):
        """A welded/rigged surface has no atlas; a picture taken by the scene's camera colours it per vertex (glTF
        COLOR_0). The picture here is the surface drawn red on its +x
        side and blue on its -x side, through the scene's own camera; the seen colours must say which side is which."""
        from structural3d import scene_bake as sb, scene_project as sp, scene_solid as so, scene_asset as sa, scene_weld as sw
        scene = known_scene(pose="stand")
        sc = scene
        cam = sp.build_camera(sc["cameras"][0], sc)
        node = next(n["id"] for n in sc["nodes"] if (n.get("shape") or {}).get("type") == "skeleton")
        g = sp.evaluate(sc).geom[node]
        J = dict(zip(g["names"], g["points"].tolist()))
        w = sw.weld(sa.bridge_solids(so.figure_solids(J), J), voxel=0.02)
        side = np.where(w["vertices"][:, 0:1] > np.median(w["vertices"][:, 0]), [[230, 20, 20]], [[20, 20, 230]]).astype(np.uint8)
        size = (int(sc["cameras"][0]["image"]["w"]), int(sc["cameras"][0]["image"]["h"]))
        with open(os.path.join(self.root, "lr.png"), "wb") as fh:
            fh.write(sm.png_bytes(sb.preview(w["vertices"], w["faces"], side, cam, size)))
        a = self.ok("figure_mesh", {"scene": scene, "surface": "rigged", "voxel": 0.02, "picture": "lr.png", "formats": ["glb", "obj"],
                                    "out_dir": "c", "name": "lr"})
        c = a["result"]["colours"]
        self.assertEqual((c["method"], c["attribute"]), ("vertex_colour", "COLOR_0"))
        self.assertGreater(c["seen_share"], 0.1)
        glb = sm.read_glb(os.path.join(self.root, "c", "lr.glb"))
        attrs = glb["json"]["meshes"][0]["primitives"][0]["attributes"]
        self.assertIn("COLOR_0", attrs)
        with open(os.path.join(self.root, "c", "lr.obj")) as fh:
            rows = [l.split()[1:] for l in fh if l.startswith("v ")]
        P = np.array([[float(t) for t in q[:3]] for q in rows])
        C = np.array([[float(t) for t in q[3:6]] for q in rows])
        right = P[:, 0] > np.median(P[:, 0]) + 0.05
        left = P[:, 0] < np.median(P[:, 0]) - 0.05
        self.assertGreater(float(np.mean(C[right, 0] > C[right, 2])), 0.9)       # the +x side reads red
        self.assertGreater(float(np.mean(C[left, 2] > C[left, 0])), 0.9)         # the -x side reads blue
        plain = self.ok("figure_mesh", {"scene": scene, "surface": "rigged", "voxel": 0.02, "out_dir": "c", "name": "plain"})
        self.assertNotIn("colours", plain["result"])                              # control: no picture, no colours

    def test_vanishing_points_that_need_an_upside_down_camera_are_refused(self):
        bad = {"+x": [-450, 307.2], "-z": [1474, 307.2], "y": None}
        e = self.err("camera_from_vanishing_points", {"vanishing": bad, "size": [1024, 768]}, "refused")
        self.assertIn("upside down", e["message"])
        self.assertIn("swap", e["hint"])
        good = {"+x": [1474, 307.2], "-z": [-450, 307.2], "y": None}              # control: the same points swapped
        a = self.ok("camera_from_vanishing_points", {"vanishing": good, "size": [1024, 768]})
        self.assertLess(a["result"]["camera"]["pose"]["matrix"][1][1], 0)          # down axis points down the world

    def test_vanishing_point_camera_frames_a_given_scene(self):
        sc = dict(tool.SCENE_JSON_EXAMPLE, cameras=[])
        good = {"+x": [1474, 307.2], "-z": [-450, 307.2], "y": None}
        a = self.ok("camera_from_vanishing_points", {"vanishing": good, "size": [1024, 768], "id": "v", "scene": sc,
                                                     "save_scene": "framed.json"})
        self.assertIn("framed", a["result"])
        self.assertTrue(any("frame" in x for x in a["assumed"]))
        b = self.ok("scene_project", {"scene": "framed.json", "view": "v"})
        for el in b["result"]["elements"]:
            if el["id"] in ("table", "ann"):                                         # the things are in the picture
                x0, y0, x1, y1 = el["bbox"]
                self.assertTrue(0 <= x0 < x1 <= 1024 and 0 <= y0 < y1 <= 768, el)
        c = self.ok("camera_from_vanishing_points", {"vanishing": good, "size": [1024, 768], "eye": [0, 1.6, 0]})
        self.assertNotIn("framed", c["result"])                                     # control: a given eye is kept
        self.assertEqual(c["result"]["camera"]["pose"]["eye"], [0.0, 1.6, 0.0])

    def test_figure_mesh_textured_from_a_picture(self):
        scene = known_scene()
        picture = np.full((SIZE[1] // 4, SIZE[0] // 4, 3), 90, dtype=np.uint8)
        picture[:, : SIZE[0] // 8] = [200, 60, 40]
        with open(os.path.join(self.root, "shot.png"), "wb") as fh:
            fh.write(sm.png_bytes(picture))
        a = self.ok("figure_mesh", {"scene": scene, "picture": "shot.png", "texture_size": 256})
        self.assertGreater(a["result"]["texture"]["seen_share"], 0.2)
        self.assertTrue(any("guess" in s for s in a["assumed"]))
        self.err("figure_mesh", {"scene": scene, "picture": "none.png"}, "bad_input")

    def test_adherence(self):
        a = self.ok("figure_view", {"pose": "wave", "yaw": 20, "save_record": "plan.json"})
        kp = a["result"]["elements"][0]["keypoints"]
        same = self.ok("adherence", {"plan": "plan.json", "found": kp})["result"]
        self.assertEqual(same["placed"], same["compared"])
        self.assertLess(same["mean_off_heads"], 0.01)
        moved = {k: [v[0] + 140, v[1]] for k, v in kp.items()}
        off = self.ok("adherence", {"plan": "plan.json", "found": self.write("found.json", {"keypoints": moved})})["result"]
        self.assertLess(off["placed"], off["compared"])                 # CONTROL: a shifted reading does not adhere

    def test_measure_data_sees_structure_and_the_control_does_not(self):
        rng = np.random.default_rng(7)
        t = rng.normal(size=300)
        rows = np.column_stack([t, 2 * t + 0.1 * rng.normal(size=300), -t + 0.1 * rng.normal(size=300), rng.normal(size=300)])
        a = self.ok("measure_data", {"rows": rows.tolist(), "standardize": True, "hull": True, "save_points": "pts.json"})
        self.assertGreater(a["result"]["ratio"][0], 0.7)
        self.assertLess(a["result"]["shuffled_control_ratio"][0], 0.4)
        self.assertGreater(a["result"]["hull"]["volume"], 0)
        self.err("measure_data", {"rows": [[1, 2]]}, "bad_input")


class D_Describe(unittest.TestCase):

    def test_every_operation_is_described_and_well_formed(self):
        defs = tool.describe()
        self.assertEqual([d["name"] for d in defs], ["s3d_" + n for n in tool.OPS])
        for d in defs:
            s = d["input_schema"]
            self.assertEqual(s["type"], "object")
            self.assertFalse(s["additionalProperties"])
            self.assertLessEqual(set(s["required"]), set(s["properties"]), d["name"])
            for k, prop in s["properties"].items():
                self.assertIn("type", prop, (d["name"], k))
                self.assertGreater(len(prop.get("description", "")), 8, (d["name"], k))
            self.assertGreater(len(d["description"]), 40)

    def test_single_mode_is_one_small_tool_that_reaches_everything(self):
        one = tool.describe(mode="single")
        self.assertEqual(len(one), 1)
        self.assertEqual(one[0]["input_schema"]["properties"]["op"]["enum"], list(tool.OPS))
        for name in tool.OPS:
            self.assertIn(name, one[0]["description"])
        a = tool.dispatch(one[0]["name"], {"op": "figure_poses", "params": {"pose": "bow"}})
        self.assertTrue(a["ok"])
        b = tool.dispatch("s3d_figure_poses", {"pose": "bow"})
        self.assertEqual(a, b)
        self.assertFalse(tool.dispatch(one[0]["name"], {"op": "nothing"})["ok"])

    def test_the_catalogue_stays_inside_its_budget(self):
        """A tool's description is prompt a harness pays on every step. These are ceilings, not targets."""
        single = len(json.dumps(tool.describe(mode="single")))
        multi = len(json.dumps(tool.describe()))
        sys.stderr.write("catalogue: single %d characters, multi %d characters\n" % (single, multi))
        self.assertLess(single, 2600)
        self.assertLess(multi, 18000)

    def test_bad_mode(self):
        with self.assertRaises(ValueError):
            tool.describe(mode="triple")


class E_WithoutNumpy(unittest.TestCase):

    def run_blocked(self, body):
        code = ("import sys, json; sys.modules['numpy'] = None; sys.path.insert(0, %r); from structural3d import tool; " % os.path.join(ROOT, "src")) + body
        r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout.strip()

    def test_the_record_only_operations_work_where_numpy_is_absent(self):
        scene = json.dumps(sr.scene(dim=3, nodes=[sr.node("a", shape=sr.box([1, 1, 1]))]))
        out = self.run_blocked("a = tool.call('scene_check', {'scene': json.loads(%r)}); b = tool.call('figure_poses', {}); "
                               "c = tool.call('help', {}); print(a['ok'], a['result']['valid'], b['ok'], c['ok'])" % scene)
        self.assertEqual(out, "True True True True")

    def test_the_others_say_unavailable(self):
        out = self.run_blocked("a = tool.call('figure_view', {'pose': 'wave'}); print(a['ok'], a['error']['kind'])")
        self.assertEqual(out, "False unavailable")


class Z_Coverage(unittest.TestCase):

    def test_every_operation_was_exercised_by_a_passing_call(self):
        self.assertEqual(sorted(set(tool.OPS) - USED), [])


if __name__ == "__main__":
    unittest.main(verbosity=1)
