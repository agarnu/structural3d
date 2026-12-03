"""Tests for priv/geometry/scene_record.py (the crane-scene/1 record and its validator), run as
`python3 -I test/python/scene_record_test.py` from the worktree root. Fixtures: test/fixtures/scene_1125/, generated
by make_fixtures.py and re-derived here."""
import copy
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import tokenize
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src")); GEOMETRY = os.path.dirname(os.path.abspath(__import__("structural3d").__file__))
MODULE = os.path.join(GEOMETRY, "scene_record.py")
sys.path.insert(0, os.path.dirname(GEOMETRY))
sys.path.insert(0, os.path.join(ROOT, "src"))
from structural3d import scene_record as sr  # noqa: E402

FIXTURES = os.path.join(ROOT, "tests", "fixtures", "scene_1125")


def _make_fixtures():
    spec = importlib.util.spec_from_file_location("make_fixtures", os.path.join(FIXTURES, "make_fixtures.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load(name):
    with open(os.path.join(FIXTURES, name)) as fh:
        return json.load(fh)


def module_codes():
    """Every problem code the module can emit, read from its source: self.add("code", ...) and code="code"."""
    with open(MODULE) as fh:
        src = fh.read()
    return set(re.findall(r'(?:self\.add\(\s*|code=)"([a-z][a-z0-9_]*)"', src))


VALID = _load("valid.json")
BROKEN = _load("broken.json")
SCENES = {s["name"]: s["scene"] for s in VALID["scenes"]}


class Files(unittest.TestCase):
    """Both files are what the generator gives now: a hand edit it does not produce goes red here."""

    def test_valid_json_is_exactly_what_the_generator_gives(self):
        self.assertEqual(json.loads(json.dumps(_make_fixtures().build_valid())), VALID)

    def test_broken_json_is_exactly_what_the_generator_gives(self):
        self.assertEqual(json.loads(json.dumps(_make_fixtures().build_broken())), BROKEN)


class ValidScenes(unittest.TestCase):

    def test_enough_named_and_noted(self):
        self.assertGreaterEqual(len(VALID["scenes"]), 32)
        self.assertEqual(len(SCENES), len(VALID["scenes"]), "scene names repeat")
        for s in VALID["scenes"]:
            self.assertTrue(isinstance(s["note"], str) and s["note"].strip(), s["name"])

    def test_every_valid_scene_validates_and_survives_a_json_round_trip(self):
        for name, sc in SCENES.items():
            before = json.dumps(sc, sort_keys=True)
            self.assertEqual(sr.validate(sc), [], name)
            self.assertIs(sr.check(sc), sc)
            self.assertEqual(json.dumps(sc, sort_keys=True), before, f"{name}: validate() modified the scene")
            again = json.loads(json.dumps(sc))
            self.assertEqual(again, sc, name)
            self.assertEqual(sr.validate(again), [], name)

    def test_coverage_the_brief_asks_for(self):
        shapes, lenses, rotations, views, dims = set(), set(), set(), set(), set()

        def rot(r):
            if isinstance(r, dict):
                rotations.update(k for k in r if k in sr.ROTATIONS)

        for sc in SCENES.values():
            dims.add(sc["dim"])
            for n in sc["nodes"]:
                s = n.get("shape") or {}
                shapes.add(s.get("type"))
                rot((n.get("transform") or {}).get("rotate"))
                for r in (s.get("pose") or {}).values():
                    rot(r)
            for c in sc["cameras"]:
                lenses.add(sr.lens_name(c["lens"]))
            views.update(v["type"] for v in sc.get("views", []))
        self.assertTrue(set(sr.SHAPES) <= shapes, set(sr.SHAPES) - shapes)
        self.assertTrue(set(sr.LENSES) <= lenses, set(sr.LENSES) - lenses)
        self.assertTrue(set(sr.ROTATIONS) <= rotations, set(sr.ROTATIONS) - rotations)
        self.assertEqual(views, set(sr.VIEW_TYPES))
        self.assertTrue({2, 3, 4, 5} <= dims)

    def test_every_2d_picture_has_one_of_the_two_image_sizes(self):
        for name, sc in SCENES.items():
            for c in sc["cameras"]:
                if sr.picture_dim(sc, c) == 2:
                    self.assertIn((c["image"]["w"], c["image"]["h"]), ((832, 1216), (1024, 1024)), f"{name} {c['id']}")
                else:
                    self.assertNotIn("image", c, f"{name} {c['id']}")


class BrokenCases(unittest.TestCase):

    def test_each_case_reports_its_code_and_its_control_reports_nothing(self):
        singles = [c for c in BROKEN["cases"] if "code" in c]
        self.assertGreaterEqual(len(singles), 45)
        for c in BROKEN["cases"]:
            self.assertIn(c["from"], SCENES, c["name"])
            self.assertEqual(sr.problems(SCENES[c["from"]]), [], f"{c['name']}: the control {c['from']} is not valid")
            found = sr.problems(c["scene"])
            want = set(c.get("codes") or [c["code"]])
            # ONE thing broken: its code, and nothing else, is reported (no cascade, no silence)
            self.assertEqual({p[0] for p in found}, want, f"{c['name']}: {sr.validate(c['scene'])}")
            for (code, where, msg), line in zip(found, sr.validate(c["scene"])):
                self.assertTrue(where and isinstance(where, str), c["name"])
                self.assertTrue(line.startswith(f"[{code}] {where}: "), line)
                self.assertTrue(len(msg) > 20, line)
            with self.assertRaises(ValueError) as ctx:
                sr.check(c["scene"])
            self.assertTrue(str(ctx.exception).startswith(f"{len(found)} problem(s): "), c["name"])

    def test_three_at_once_reports_all_three_in_one_call(self):
        c = next(c for c in BROKEN["cases"] if c["name"] == "three_at_once")
        self.assertEqual(len(c["codes"]), 3)
        self.assertEqual(sorted(p[0] for p in sr.problems(c["scene"])), sorted(c["codes"]))

    def test_every_code_the_module_can_emit_has_a_case(self):
        codes = module_codes()
        self.assertGreaterEqual(len(codes), 45)
        covered = set()
        for c in BROKEN["cases"]:
            covered.update(c.get("codes") or [c["code"]])
        self.assertEqual(codes - covered, set(), "codes with no fixture")
        self.assertEqual(covered - codes, set(), "fixture codes the module cannot emit")

    def test_the_messages_name_the_element_and_the_wheres_are_findable(self):
        # where starts at the scene, a node / camera / view by its id (or index when the id is the problem)
        pat = re.compile(r"^(scene|(nodes|cameras|views)\[('[^']*'|\d+)\])")
        for c in BROKEN["cases"]:
            for code, where, msg in sr.problems(c["scene"]):
                self.assertRegex(where, pat, c["name"])


class Behaviour(unittest.TestCase):

    def test_extra_members_at_node_and_scene_level_survive(self):
        sc = copy.deepcopy(SCENES["extra_members"])
        self.assertEqual(sc["source"], {"tool": "hand", "at": "1970-01-01"})
        self.assertEqual(sc["nodes"][0]["note"], "seen from the gate")
        sc["nodes"][0]["notes_for_texture"] = {"anything": [1, 2]}
        sc["provenance"] = "hand"
        before = json.dumps(sc, sort_keys=True)
        self.assertEqual(sr.validate(sc), [])
        self.assertEqual(json.dumps(sc, sort_keys=True), before)
        self.assertEqual(json.loads(json.dumps(sc)), sc)

    def test_near_miss_keys_are_did_you_mean(self):
        sc = copy.deepcopy(SCENES["box_crate"])
        sc["nodes"][0]["transfrom"] = sc["nodes"][0].pop("transform")
        sc["cameraz"] = []
        got = sr.validate(sc)
        self.assertEqual(len(got), 2, got)
        self.assertTrue(any("nodes['crate'].transfrom" in g and "did you mean 'transform'" in g for g in got), got)
        self.assertTrue(any("scene.cameraz" in g and "did you mean 'cameras'" in g for g in got), got)

    def test_closed_objects_refuse_any_unknown_key(self):
        sc = copy.deepcopy(SCENES["box_crate"])
        sc["nodes"][0]["shape"]["colour"] = "brown"
        sc["cameras"][0]["image"]["dpi"] = 300
        got = sr.problems(sc)
        self.assertEqual([(c, w) for c, w, m in got], [("unknown_key", "nodes['crate'].shape.colour"),
                                                       ("unknown_key", "cameras['main'].image.dpi")])

    def test_picture_dim_view_ids_find_view(self):
        self.assertEqual(sr.picture_dim(SCENES["box_crate"], "main"), 2)
        self.assertEqual(sr.picture_dim(SCENES["flat_2d"], "eye"), 1)
        self.assertEqual(sr.picture_dim(SCENES["tesseract_4d"], "c4"), 3)
        self.assertEqual(sr.picture_dim(SCENES["tesseract_4d"], "c3"), 2)
        self.assertEqual(sr.picture_dim(SCENES["cloud_5d"], SCENES["cloud_5d"]["cameras"][0]), 2)
        sc = SCENES["composite_two_groups"]
        self.assertEqual(sr.view_ids(sc), ["master", "low", "mixed"])
        self.assertEqual(sr.find_view(sc, "low")[0], "camera")
        self.assertEqual(sr.find_view(sc, "mixed")[0], "composite")
        self.assertEqual(sr.find_view(SCENES["tesseract_4d"], "tess_view")[0], "chain")
        self.assertEqual(sr.find_view(SCENES["regions_halves"], "split")[0], "regions")
        with self.assertRaises(KeyError) as ctx:
            sr.find_view(sc, "nobody")
        self.assertIn("'master', 'low', 'mixed'", str(ctx.exception))

    def test_a_non_scene_is_one_schema_problem(self):
        for bad in (None, [], "x", {"schema": "crane-element/1"}):
            self.assertEqual([p[0] for p in sr.problems(bad)], ["schema"])

    def test_command_line(self):
        with tempfile.TemporaryDirectory() as d:
            for name, sc, code in (("ok", SCENES["room"], 0), ("bad", BROKEN["cases"][-1]["scene"], 1)):
                path = os.path.join(d, name + ".json")
                with open(path, "w") as fh:
                    json.dump(sc, fh)
                r = subprocess.run([sys.executable, "-I", MODULE, path], capture_output=True, text=True, timeout=30)
                self.assertEqual(r.returncode, code, r.stdout + r.stderr)
                self.assertEqual(len(r.stdout.splitlines()), 0 if code == 0 else 3, r.stdout)


class DriftGuards(unittest.TestCase):

    def test_lenses_and_aliases_are_scene_nd_s(self):
        from structural3d.scene_nd import lens  # numpy: in the TEST only, never in scene_record
        self.assertEqual(tuple(lens.LENSES), sr.LENSES)
        self.assertEqual(lens.ALIASES, sr.LENS_ALIASES)

    def test_body18_and_parts_are_skeleton_s(self):
        from structural3d import skeleton
        self.assertEqual(sr.BODY18, skeleton.JOINTS)
        self.assertEqual(sr.BODY_PARTS, skeleton.PARTS)
        self.assertEqual(sr._PART_NEEDS, skeleton.PART_NEEDS)

    def test_imports_and_validates_with_numpy_unimportable(self):
        with tempfile.TemporaryDirectory() as d:
            os.mkdir(os.path.join(d, "numpy"))
            with open(os.path.join(d, "numpy", "__init__.py"), "w") as fh:
                fh.write("raise ImportError('numpy is not available here (scene_record_test)')\n")
            scene = os.path.join(d, "scene.json")
            with open(scene, "w") as fh:
                json.dump(SCENES["tesseract_4d"], fh)
            code = ("import sys, json\n"
                    f"sys.path.insert(0, {d!r}); sys.path.insert(1, {os.path.dirname(GEOMETRY)!r})\n"
                    "try:\n    import numpy\nexcept ImportError:\n    pass\nelse:\n    sys.exit('fake numpy imported')\n"
                    "from structural3d import scene_record as sr\n"
                    "assert 'numpy' not in sys.modules or sys.modules['numpy'] is None\n"
                    f"sc = json.load(open({scene!r}))\n"
                    "assert sr.validate(sc) == [], sr.validate(sc)\n"
                    "sc['dim'] = 0\n"
                    "assert sr.validate(sc), 'a broken scene validated'\n"
                    "print('ok')\n")
            r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=30)
            self.assertEqual((r.returncode, r.stdout.strip()), (0, "ok"), r.stderr)

    def test_python_3_11_f_string_syntax(self):
        # 3.12 accepts a quote inside an f-string's braces that matches the f-string's own; 3.11 does not.
        # (On 3.11 itself the import above already proves it; the tokenizer only splits f-strings from 3.12 on.)
        if sys.version_info < (3, 12):
            return
        with open(MODULE) as fh:
            toks = list(tokenize.generate_tokens(io.StringIO(fh.read()).readline))
        stack, bad = [], []
        for t in toks:
            if t.type == tokenize.FSTRING_START:
                q = t.string.lstrip("rRfFbBuU")[0]
                if stack and q == stack[-1]:
                    bad.append(t.start)
                stack.append(q)
            elif t.type == tokenize.FSTRING_END:
                stack.pop()
            elif t.type == tokenize.STRING and stack:
                if t.string.lstrip("rRbBuU")[0] == stack[-1]:
                    bad.append(t.start)
            elif t.type == tokenize.FSTRING_MIDDLE:
                pass
        self.assertEqual(bad, [], "same-quote string nested in an f-string (3.12-only syntax) at line:col")


if __name__ == "__main__":
    unittest.main(verbosity=1)
