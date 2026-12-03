"""Tests for priv/geometry/figure_poses.py: named body18 poses and the operations on them.
Run as `python3 -I test/python/figure_poses_test.py` from the worktree root.

Geometry is checked against scene_nd.shapes.body18 run directly (the rest figure's bone lengths, the
joint heights a contact rule promises) and against scene_project's picture (which side of the neck a
raised wrist lands on). Every loop asserts its sample count; each property that could hold vacuously
has a CONTROL that must go red: a perturbed bone, a figure left on its default root, an unmirrored
wave, three deliberately bad poses for warnings().
"""
import copy
import json
import math
import os
import subprocess
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from structural3d import figure_poses as fp  # noqa: E402
from structural3d import scene_record as sr  # noqa: E402
from structural3d import scene_project as sp  # noqa: E402
from structural3d.scene_nd import shapes as sh  # noqa: E402

# ---------------------------------------------------------------------------------------------------
# Named tolerances. Each carries the worst value measured when it was set (Python 3.12.3 /
# numpy 2.5); none was loosened to make a test pass.
# ---------------------------------------------------------------------------------------------------
#: a bone's length against the rest figure's, relative. Worst measured 2.5e-15.
TOL_BONE_REL = 1e-12
#: a contact height (ankle / pelvis / knee / lowest joint) against the rule, metres. Worst measured 1.1e-16.
TOL_GROUND = 1e-12
#: a blended direction's length against 1, and blend endpoints against the normalised inputs. Worst 2.2e-16.
TOL_UNIT = 1e-12
#: slerp's angle from a against t x angle(a, b), degrees. Worst measured 3.5e-13.
TOL_SLERP_DEG = 1e-9
#: what a control perturbs a bone by, relative: far above TOL_BONE_REL
CONTROL_STRETCH = 1e-6

LISTED = ("stand", "attention", "a_pose", "t_pose", "arms_up", "wave", "point", "hands_on_hips", "walk",
          "run", "sit", "sit_floor", "kneel", "crouch", "lie", "reach_up", "bow")
N_POSES = len(fp.POSES)
STATURES = (1.0, 1.75)
HEIGHTS = (0.0, 0.3)

WORST = {}


def note(name, value):
    WORST[name] = max(WORST.get(name, 0.0), float(value))
    return float(value)


def tearDownModule():
    if os.environ.get("FIGURE_POSES_WORST"):
        for k in sorted(WORST):
            print(f"worst {k}: {WORST[k]:.3g}", file=sys.stderr)


def cams():
    return [sr.camera("front", eye=[0, 1.0, 5], target=[0, 0.9, 0], fov=35, w=400, h=500),
            sr.camera("side", eye=[5, 1.0, 0], target=[0, 0.9, 0], fov=35, w=400, h=500),
            sr.camera("q", eye=[3.5, 1.6, 3.5], target=[0, 0.9, 0], fov=35, w=400, h=500)]


def scene_of(shape):
    return sr.scene(dim=3, nodes=[sr.node("fig", shape=shape)], cameras=cams())


def bone_lengths(j):
    return [math.dist(j[a], j[b]) for a, b in sh.BODY18_BONES]


def angle_deg(a, b):
    """the angle between two vectors, accurate near 0 and 180 (acos is not: 1e-6 degrees at 0)."""
    return math.degrees(math.atan2(np.linalg.norm(np.cross(a, b)), float(np.dot(a, b))))


def bones_match(j, rest):
    worst = max(abs(a - b) / b for a, b in zip(bone_lengths(j), bone_lengths(rest)))
    return worst


class TestLibrary(unittest.TestCase):
    def test_entries(self):
        for n in LISTED:
            self.assertIn(n, fp.POSES)
        self.assertGreaterEqual(N_POSES, 17)
        self.assertEqual(fp.names(), sorted(fp.POSES))
        seen = 0
        for n, e in fp.POSES.items():
            self.assertEqual(set(e), {"pose", "contact", "says"}, n)
            self.assertIn(e["contact"], fp.CONTACTS, n)
            self.assertTrue(e["says"] and "\n" not in e["says"], n)
            self.assertTrue(set(e["pose"]) <= set(fp.POSE_JOINTS), n)
            for k, v in e["pose"].items():
                self.assertTrue(isinstance(v, list) and len(v) == 3 and any(v), (n, k))
            json.dumps(e)
            seen += 1
        self.assertEqual(seen, N_POSES)
        self.assertEqual(fp.POSE_JOINTS, sh.BODY18_POSE_JOINTS)

    def test_one_arm_poses_use_the_right_arm(self):
        for n in ("wave", "point", "reach_up"):
            p = fp.POSES[n]["pose"]
            self.assertIn("r_shoulder", p, n)
            self.assertNotIn("l_shoulder", p, n)
            self.assertNotIn("l_elbow", p, n)

    def test_validates_and_projects(self):
        count = 0
        for n in fp.names():
            sc = scene_of(fp.figure(n))
            self.assertEqual(sr.validate(sc), [], n)
            for v in ("front", "side", "q"):
                rec, info = sp.project(sc, v)
                self.assertEqual(len(rec["elements"]), 1, (n, v))
                el = rec["elements"][0]
                self.assertEqual(el["kind"], "skeleton")
                # every joint is in the picture; the only ones left out of `keypoints` are an eye or an ear
                # on the far side of the head (scene_project leaves those out, as a
                # pose detector would; they stay listed in figure.hidden)
                far = [j for j in (el.get("figure") or {}).get("hidden", []) if j in ("l_eye", "r_eye", "l_ear", "r_ear")]
                self.assertEqual(len(el["keypoints"]) + len(far), 18, (n, v))
                self.assertFalse(set(far) & set(el["keypoints"]), (n, v))
                self.assertEqual(info["dropped_joints"], {}, (n, v))
                self.assertEqual(info["outside"], [], (n, v))
                count += 1
        self.assertEqual(count, 3 * N_POSES)

    def test_json_roundtrip_of_figure(self):
        for n in fp.names():
            s = fp.figure(n)
            self.assertEqual(json.loads(json.dumps(s)), s)
            self.assertEqual(s["type"], "skeleton")
            self.assertEqual(s["rig"], "body18")


class TestBones(unittest.TestCase):
    def test_bone_lengths_equal_rest(self):
        count = 0
        for s in STATURES:
            rest = fp.joints("stand", s)
            for n in fp.names():
                for p in (fp.pose(n), fp.mirror(n)):
                    j = fp.joints(p, s, fp.root_for(p, s))
                    self.assertLess(note("bone_rel", bones_match(j, rest)), TOL_BONE_REL, (n, s))
                    count += 1
        self.assertEqual(count, 2 * 2 * N_POSES)

    def test_control_stretched_bone_goes_red(self):
        rest = fp.joints("stand")
        j = fp.joints("wave")
        j["r_wrist"] = [x + CONTROL_STRETCH for x in j["r_wrist"]]
        self.assertGreater(bones_match(j, rest), TOL_BONE_REL)

    def test_joints_are_plain_lists(self):
        j = fp.joints("walk")
        self.assertEqual(set(j), set(sh.BODY18_JOINTS))
        for v in j.values():
            self.assertIs(type(v), list)
            self.assertTrue(all(type(x) is float for x in v))


class TestGrounding(unittest.TestCase):
    def check(self, n, s, h, contact=None):
        root = fp.root_for(n, s, contact, h)
        self.assertEqual((root[0], root[2]), (0.0, 0.0))
        j = fp.joints(n, s, root)
        c = contact or fp.POSES[n]["contact"]
        if c == "feet":
            got, want = min(j["l_ankle"][1], j["r_ankle"][1]), (h or 0.0) + fp.ANKLE_ABOVE_SOLE * s
        elif c == "seat":
            if h is None:
                feet = min(j["l_ankle"][1], j["r_ankle"][1])
                got = root[1]
                want = max(fp.PELVIS_ABOVE_SEAT * s, root[1] - feet + fp.ANKLE_ABOVE_SOLE * s)
            else:
                got, want = root[1], h + fp.PELVIS_ABOVE_SEAT * s
        elif c == "knees":
            got, want = min(j["l_knee"][1], j["r_knee"][1]), (h or 0.0) + fp.KNEE_ABOVE_FLOOR * s
        else:
            got, want = min(v[1] for v in j.values()), (h or 0.0) + fp.BODY_ABOVE_FLOOR * s
        self.assertLess(note("ground", abs(got - want)), TOL_GROUND, (n, s, h, c, got, want))
        return c

    def test_every_pose_every_contact_rule(self):
        kinds, count = set(), 0
        for n in fp.names():
            for s in STATURES:
                for h in (None,) + HEIGHTS:
                    kinds.add(self.check(n, s, h))
                    count += 1
        self.assertEqual(count, N_POSES * 2 * 3)
        self.assertEqual(kinds, {"feet", "seat", "knees", "back"})

    def test_explicit_contacts_including_front(self):
        count = 0
        for c in fp.CONTACTS:
            for n in ("lie", "stand", "kneel"):
                self.check(n, 1.75, 0.2, contact=c)
                count += 1
        self.assertEqual(count, 15)

    def test_seat_on_a_chair(self):
        r = fp.root_for("sit", 1.75, height=0.45)
        self.assertLess(abs(r[1] - (0.45 + 0.055 * 1.75)), TOL_GROUND)
        # default: a chair that puts the feet on the floor
        j = fp.joints("sit", root=fp.figure("sit")["root"])
        self.assertLess(abs(min(j["l_ankle"][1], j["r_ankle"][1]) - 0.039 * 1.75), TOL_GROUND)

    def test_no_joint_under_the_floor(self):
        count = 0
        for n in fp.names():
            for s in STATURES:
                shape = fp.figure(n, stature=s)
                j = fp.joints(shape["pose"], s, shape["root"])
                low = min(v[1] for v in j.values())
                self.assertGreaterEqual(low, 0.0, n)
                if fp.POSES[n]["contact"] in ("back", "front"):
                    self.assertLess(abs(low - 0.06 * s), TOL_GROUND)
                count += 1
        self.assertEqual(count, 2 * N_POSES)

    def test_control_default_root_is_not_grounded(self):
        # body18's own default root (pelvis 0.53 up) leaves bent-leg poses floating: the rule is not vacuous
        bad = 0
        for n in ("crouch", "kneel", "sit", "run", "lie"):
            j = fp.joints(n)
            ok = abs(min(j["l_ankle"][1], j["r_ankle"][1]) - 0.039 * 1.75) < TOL_GROUND
            bad += not ok
        self.assertEqual(bad, 5)
        # a seat at the floor itself sends a chair-sitter's shins through it
        j = fp.joints("sit", root=fp.root_for("sit", height=0.0))
        self.assertLess(min(v[1] for v in j.values()), 0.0)

    def test_bad_contact_names_all(self):
        with self.assertRaises(ValueError) as cm:
            fp.root_for("stand", contact="hands")
        for c in fp.CONTACTS:
            self.assertIn(c, str(cm.exception))


class TestRenderedFixes(unittest.TestCase):
    """What looking at the renders caught: an arm left out of a pose is carried by the torso, so a
    bowing torso swung "hanging" arms back along it to the hips. Bow lists its arms absolutely."""

    def test_bow_arms_hang_in_front(self):
        j = fp.joints("bow")
        for s in ("l_", "r_"):
            self.assertLess(j[s + "wrist"][1], j[s + "elbow"][1])           # hanging, not lifted
            self.assertGreater(j[s + "wrist"][2], j[s + "hip"][2] + 0.1)    # in front of the thighs
        # CONTROL: the same bow without its arm entries fails both
        j = fp.joints(fp.without("bow", "arms"))
        self.assertLess(j["l_wrist"][2], j["l_hip"][2] + 0.1)


class TestMirror(unittest.TestCase):
    def test_involution_and_swap(self):
        count = 0
        for n in fp.names():
            p = fp.pose(n)
            m = fp.mirror(p)
            self.assertEqual(fp.mirror(m), p, n)
            for k, v in p.items():
                k2 = fp._swap(k)
                self.assertEqual(m[k2], [-v[0], v[1], v[2]])
            count += 1
        self.assertEqual(count, N_POSES)

    def test_rotation_entries(self):
        R = sh.tf.rot_axis_angle([0.3, 0.5, 0.8], 0.7).tolist()
        m = fp.mirror({"l_elbow": R})
        self.assertEqual(set(m), {"r_elbow"})
        back = fp.mirror(m)["l_elbow"]
        self.assertLess(np.abs(np.array(back) - np.array(R)).max(), 1e-15)
        # the mirrored rotation places the mirrored joints
        a = fp.joints({"l_elbow": R})
        b = fp.joints(m)
        self.assertLess(abs(a["l_wrist"][0] + b["r_wrist"][0]), 1e-12)

    def raised_wrist_side(self, p, wrist):
        rec, _ = sp.project(scene_of(fp.figure(p)), "front")
        kp = rec["elements"][0]["keypoints"]
        return kp[wrist][0] - kp["neck"][0]

    def test_picture_side_swaps(self):
        dx = self.raised_wrist_side(fp.pose("wave"), "r_wrist")
        dxm = self.raised_wrist_side(fp.mirror("wave"), "l_wrist")
        # CONTROL: the figure faces the front camera, so its own right is on picture LEFT
        self.assertLess(dx, -20)
        self.assertGreater(dxm, 20)
        self.assertLess(abs(dx + dxm), 1e-2)


class TestGroups(unittest.TestCase):
    def test_only_without_partition(self):
        count = 0
        for n in fp.names():
            p = fp.pose(n)
            for g in fp.GROUPS:
                a, b = fp.only(p, g), fp.without(p, g)
                self.assertEqual({**a, **b}, p)
                self.assertFalse(set(a) & set(b))
                self.assertTrue(set(a) <= set(fp.GROUPS[g]))
                count += 1
        self.assertEqual(count, N_POSES * len(fp.GROUPS))
        self.assertEqual(set(fp.GROUPS["upper"]) | set(fp.GROUPS["lower"]), set(fp.POSE_JOINTS))
        self.assertEqual(set(fp.GROUPS["arms"]), set(fp.GROUPS["l_arm"]) | set(fp.GROUPS["r_arm"]))
        self.assertEqual(set(fp.GROUPS["legs"]), set(fp.GROUPS["l_leg"]) | set(fp.GROUPS["r_leg"]))

    def test_combine_later_wins(self):
        c = fp.combine(fp.pose("walk"), fp.only(fp.pose("wave"), "arms"))
        self.assertEqual(c["r_shoulder"], fp.POSES["wave"]["pose"]["r_shoulder"])
        self.assertEqual(c["l_shoulder"], fp.POSES["walk"]["pose"]["l_shoulder"])
        self.assertEqual(c["r_hip"], fp.POSES["walk"]["pose"]["r_hip"])
        self.assertEqual(fp.combine("t_pose", "arms_up")["l_elbow"], fp.POSES["arms_up"]["pose"]["l_elbow"])
        self.assertEqual(fp.combine(), {})
        c["r_hip"][0] = 99
        self.assertNotEqual(fp.POSES["walk"]["pose"]["r_hip"][0], 99)

    def test_unknown_group_names_all(self):
        with self.assertRaises(ValueError) as cm:
            fp.only("walk", "wings")
        for g in fp.GROUPS:
            self.assertIn(g, str(cm.exception))


class TestBlend(unittest.TestCase):
    def test_endpoints_unit_and_rate(self):
        count = 0
        pairs = [(a, b) for a in fp.names() for b in ("stand", "walk", "arms_up", "sit")]
        for a, b in pairs:
            pa, pb = fp.pose(a), fp.pose(b)
            for t in (0.0, 0.25, 0.5, 0.8, 1.0):
                bl = fp.blend(pa, pb, t)
                self.assertEqual(set(bl), set(pa) | set(pb))
                for k, v in bl.items():
                    note("unit", abs(math.hypot(*v) - 1))
                    self.assertLess(abs(math.hypot(*v) - 1), TOL_UNIT)
                    ua = np.array(pa.get(k, fp.REST_DIRECTION[k]), float)
                    ub = np.array(pb.get(k, fp.REST_DIRECTION[k]), float)
                    ua, ub = ua / np.linalg.norm(ua), ub / np.linalg.norm(ub)
                    if t == 0:
                        self.assertLess(np.abs(v - ua).max(), TOL_UNIT)
                    if t == 1:
                        self.assertLess(np.abs(v - ub).max(), TOL_UNIT)
                    total = angle_deg(ua, ub)
                    if total < 179:
                        got = angle_deg(ua, np.array(v))
                        self.assertLess(note("slerp_deg", abs(got - t * total)), TOL_SLERP_DEG, (a, b, k, t))
                    count += 1
        self.assertGreater(count, 1000)

    def test_antipodal_goes_through_the_front(self):
        # hanging [0,-1,0] to raised [0,1,0]: no unique great circle; the documented choice is via forward
        m = fp.blend({"r_shoulder": [0, -1, 0]}, {"r_shoulder": [0, 1, 0]}, 0.5)["r_shoulder"]
        self.assertLess(np.abs(np.array(m) - [0, 0, 1]).max(), TOL_UNIT)
        # forward to backward: forward is along them, so the turn goes through up
        m = fp.blend({"head": [0, 0, 1]}, {"head": [0, 0, -1]}, 0.5)["head"]
        self.assertLess(np.abs(np.array(m) - [0, 1, 0]).max(), TOL_UNIT)
        e = fp.blend({"head": [0, 0, 1]}, {"head": [0, 0, -1]}, 1.0)["head"]
        self.assertEqual(e, [0.0, 0.0, -1.0])

    def test_missing_side_uses_rest(self):
        bl = fp.blend({}, {"l_shoulder": [1, 0, 0]}, 0.5)["l_shoulder"]
        s = math.sqrt(0.5)
        self.assertLess(np.abs(np.array(bl) - [s, -s, 0]).max(), TOL_UNIT)

    def test_refusals(self):
        for t in (-0.1, 1.1, "0.5", None):
            with self.assertRaises(ValueError):
                fp.blend("stand", "walk", t)
        with self.assertRaises(ValueError):
            fp.blend({"head": np.eye(3).tolist()}, "stand", 0.5)


class TestPoseCopiesAndErrors(unittest.TestCase):
    def test_pose_returns_copies(self):
        before = copy.deepcopy(fp.POSES)
        p = fp.pose("walk")
        p["r_hip"][0] = 42.0
        p["head"] = [1, 0, 0]
        q = fp.pose("walk", torso=[0, 1, 0.2])
        q["torso"][2] = 5
        fp.figure("run")["pose"]["l_hip"][1] = 7
        fp.mirror("run"), fp.only("run", "arms"), fp.without("run", "legs")
        self.assertEqual(fp.POSES, before)

    def test_overrides(self):
        p = fp.pose("walk", head=[0.3, 1, 0])
        self.assertEqual(p["head"], [0.3, 1, 0])
        self.assertNotIn("torso", fp.pose("walk", torso=None))
        s = fp.figure("sit", head=[0, 1, 0.3])
        self.assertEqual(s["pose"]["head"], [0, 1, 0.3])
        self.assertEqual(s["root"], fp.root_for(s["pose"], contact="seat"))

    def test_unknown_name_names_every_pose_and_closest(self):
        with self.assertRaises(ValueError) as cm:
            fp.pose("wlak")
        msg = str(cm.exception)
        for n in fp.names():
            self.assertIn(n, msg)
        self.assertIn("closest: 'walk'", msg)
        for f in (fp.joints, fp.root_for, fp.figure, fp.mirror):
            with self.assertRaises(ValueError):
                f("wlak")

    def test_bad_joint_names_the_ten(self):
        for call in (lambda: fp.pose("walk", neck=[0, 1, 0]), lambda: fp.mirror({"elbow": [0, 1, 0]}),
                     lambda: fp.figure("stand", l_wrist=[0, 1, 0])):
            with self.assertRaises(ValueError) as cm:
                call()
            for j in fp.POSE_JOINTS:
                self.assertIn(j, str(cm.exception))

    def test_bad_stature(self):
        for s in (0, -1, float("nan"), "tall"):
            with self.assertRaises(ValueError):
                fp.figure("stand", stature=s)


class TestWarnings(unittest.TestCase):
    def test_library_is_clean(self):
        count = 0
        for n in fp.names():
            self.assertEqual(fp.warnings(n), [], n)
            self.assertEqual(fp.warnings(fp.mirror(n)), [], n)
            count += 1
        self.assertEqual(count, N_POSES)

    def fires(self, p, joint, number):
        w = fp.warnings(p)
        hits = [s for s in w if s.startswith(joint + ":")]
        self.assertEqual(len(hits), 1, w)
        self.assertIn(str(number), hits[0])
        return hits[0]

    def test_control_forward_knee(self):
        s = self.fires({"l_hip": [0, -1, 0.4], "l_knee": [0, -0.3, 1]}, "l_knee", "FORWARD")
        self.assertIn("degrees", s)
        # the same shin bent BACKWARD is fine
        self.assertEqual(fp.warnings({"l_hip": [0, -1, 0.4], "l_knee": [0, -0.3, -1]}), [])

    def test_control_elbow_folded_170(self):
        a = math.radians(10)
        self.fires({"r_shoulder": [0, -1, 0], "r_elbow": [0, math.cos(a), math.sin(a)]}, "r_elbow", 170)

    def test_control_head_backward(self):
        self.fires({"head": [0, -0.2, -1]}, "head", 101)

    def test_thigh_back_and_zero_and_junk(self):
        self.fires({"r_hip": [0, -1, -1.2]}, "r_hip", 50)
        self.fires({"l_elbow": [0, 0, 0]}, "l_elbow", "zero length")
        self.assertTrue(fp.warnings({"tail": [0, 1, 0]}))
        self.assertTrue(fp.warnings({"head": "up"}))
        self.assertTrue(fp.warnings(None))
        self.assertTrue(fp.warnings("nope"))

    def test_torso_carries_unlisted_head(self):
        # a head left out follows the torso: no warning however far the torso leans
        self.assertEqual(fp.warnings({"torso": [0, 0.2, 1]}), [])


class TestDescribe(unittest.TestCase):
    def test_sentences(self):
        for n in fp.names():
            d = fp.describe(n)
            self.assertTrue(isinstance(d, str) and d, n)
        self.assertIn("right arm held out to the side with the forearm up", fp.describe("wave"))
        self.assertIn("left arm held out to the side with the forearm up", fp.describe(fp.mirror("wave")))
        self.assertIn("lying on the back", fp.describe("lie"))
        self.assertTrue(fp.describe("stand").startswith("both arms at the sides; legs straight; torso upright"))


class TestNoNumpy(unittest.TestCase):
    def test_imports_without_numpy(self):
        code = ("import sys; sys.modules['numpy'] = None; sys.path.insert(0, sys.argv[1]);"
                "from structural3d import figure_poses as fp;"
                "assert 'numpy' not in [m for m in sys.modules if sys.modules[m] is not None];"
                "p = fp.pose('walk', head=[0.3, 1, 0]); m = fp.mirror(p);"
                "assert fp.mirror(m) == p and len(fp.POSES) >= 17;"
                "assert fp.warnings('run') == [] and fp.blend('stand', 'arms_up', 0.5);"
                "print(len(fp.POSES), sorted(m)[0], fp.describe('wave'))")
        r = subprocess.run([sys.executable, "-I", "-c", code, os.path.join(ROOT, "src")],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("arm", r.stdout)
        # CONTROL: the blocking works (numpy really is refused in that interpreter)
        r = subprocess.run([sys.executable, "-I", "-c", code.replace("print(", "fp.joints('walk'); print(", 1),
                            os.path.join(ROOT, "src")], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("numpy", r.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=1)
