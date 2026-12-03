"""Tests for priv/geometry/scene_layout.py, the visibility functions at the end of scene_nd/shapes.py
(figure_volumes, hidden_behind, figure_visibility) and what scene_project.py does with them (figure.head_shows,
head_turn_deg, hidden, foreshortened; parts a view cannot show; far-side eyes and ears left out of keypoints;
pose_text false on a foreshortened figure; facing under a parallel camera).
Run as `python3 -I test/python/scene_layout_test.py` from the worktree root.

Written from the DOCSTRINGS (the contract), not from the implementation. Every geometric expectation is
computed WITHOUT the function under test: plain trigonometry for where an orbit eye stands, the kernel
(scene_nd.Camera built by hand from a record camera's numbers) as an independent projector, the figure's own
joints for its facing and for the bearing round its head, skeleton.py's own proportions for part-box sizes,
moss_layout.to_moss_layout called directly for what readiness() must repeat. Every check that could pass
vacuously asserts its sample count; each property has a CONTROL that must go red. A real miss of the code
under test is pinned as an expectedFailure whose docstring is the minimal reproduction.
"""
import copy
import math
import os
import random
import re
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "src"))
from structural3d import scene_record as sr  # noqa: E402
from structural3d import scene_project as sp  # noqa: E402
from structural3d import scene_layout as sl  # noqa: E402
from structural3d import scene_nd as nd  # noqa: E402
from structural3d.scene_nd import shapes as sh  # noqa: E402
from structural3d import figure_poses as fp  # noqa: E402
from structural3d import skeleton as sk  # noqa: E402
from structural3d import moss_layout as ml  # noqa: E402

# ---------------------------------------------------------------------------------------------------
# Named tolerances. Each carries the worst value measured when it was set (Python 3.12.3 /
# numpy 2.5); none was loosened to make a test pass.
# ---------------------------------------------------------------------------------------------------
#: |orbit eye - target| against the distance asked (orbit_eye rounds to 9 decimals). Worst measured 7.2e-10.
TOL_EYE = 1e-8
#: a world direction against the hand-built one (unit vectors, absolute). Worst measured 1.7e-10.
TOL_DIR = 1e-8
#: facing_yaw against the node's own euler yaw, degrees. Worst measured 2.8e-14.
TOL_YAW_DEG = 1e-6
#: fitted picture against scale * old + shift, through the kernel (unrounded). Worst measured 3.7e-13 px.
TOL_AFFINE_EXACT_PX = 1e-6
#: the same from the record's keypoints (3 decimals), per unit of (1 + scale); scale and shift derived from two
#: joints, so two roundings enter the scale. Worst measured 9.7e-4.
TOL_AFFINE_ROUND_PX = 3e-3
#: how far a fitted footprint may stand outside its slot (bbox rounded to 3 decimals, keypoints rounded before
#: the part boxes are derived from them). Worst measured 2.0e-3 px (see the expectedFailure on 5e-4).
TOL_SLOT_PX = 1e-2
#: the gap left on the tighter side at fill=1.0, px. CONTRACT CHANGED after this suite's own finding
#: (the footprint left the slot by 0.002 px): fit_camera now keeps the footprint 0.01 px clear of EACH slot edge,
#: so the gap is 2 x 0.01 plus rounding. Worst measured 2.2e-2 (was 3.0e-3 under the 1e-6 relative margin).
TOL_TOUCH_PX = 2.5e-2
#: where `align` puts the footprint in the slack, px: the 0.01 px clearance plus rounding. Worst measured 1.1e-2
#: (was 1.0e-3 before the clearance).
TOL_ALIGN_PX = 1.5e-2
#: camera_around stops refining the distance when the footprint is within 1 % of `fill`; allowed overshoot, relative.
TOL_FRAME_REL = 1.5e-2
#: report["footprint"] (2 decimals) against the union of the fitted bboxes (3 decimals). Worst measured 5.0e-3.
TOL_REPORT_PX = 1e-2
#: fill=0.5 footprint width / height against half the fill=1.0 one (both bboxes rounded), px. Worst measured 1.0e-3.
TOL_FILL_PX = 1e-2
#: head_turn_deg against the bearing round the head computed here from its ears, nose and neck. The module's
#: reference point sits 0.15 of a head depth in front of the ears, and it rounds to 0.1. Worst measured 0.19 deg.
TOL_TURN_DEG = 0.75
#: head_turn_deg of a camera_around(relative=True) view: the camera aims at the figure's extent centre, not at
#: its head, so the head sees it slightly off-axis. Worst measured 1.5 deg (relative=False control: >= 30 deg).
TOL_CHEST_DEG = 3.0
#: the foreshortening sweep skips true ratios this close to the 0.5 threshold (which point the magnification
#: is taken at is not documented; here: the segment's midpoint). With NO band every one of the 296 samples
#: agreed, the closest 4.7e-4 from 0.5.
FORESHORTEN_BAND = 1e-3
#: a pixel channel against the blend of a black base with white at `dim`, 0..255. Worst measured 0.75.
TOL_RGB = 2

#: the worst value each tolerance met on this run; printed by `SCENE_LAYOUT_WORST=1 python3 -I ...`
WORST = {}


def note(name, value):
    WORST[name] = max(WORST.get(name, 0.0), float(value))
    return float(value)


def tearDownModule():
    if os.environ.get("SCENE_LAYOUT_WORST"):
        for k in sorted(WORST):
            print(f"worst {k}: {WORST[k]:.3g}", file=sys.stderr)


SCRATCH = os.path.join(tempfile.gettempdir(), "scene_layout_test")
os.makedirs(SCRATCH, exist_ok=True)
PAGE = (832, 1216)


# ---------------------------------------------------------------------------------------------------
# independent calculators
# ---------------------------------------------------------------------------------------------------

def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def hand_eye(target, d, yaw, pitch):
    """THE ANGLES by hand for the default scene (y up, front +z, a figure's own left +x)."""
    y, p = math.radians(yaw), math.radians(pitch)
    return np.asarray(target, dtype=float) + d * np.array([math.cos(p) * math.sin(y), math.sin(p),
                                                           math.cos(p) * math.cos(y)])


def hand_camera(c):
    """A record camera through the kernel, built by hand from its numbers."""
    kw = {"lens": c.get("lens", "gnomonic"), "id": c["id"]}
    if c.get("image"):
        kw["size"] = (c["image"]["w"], c["image"]["h"])
    if c.get("fov") is not None:
        kw["fov"] = c["fov"]
    if c.get("f") is not None:
        kw["f"] = c["f"]
    if c.get("center") is not None:
        kw["center"] = c["center"]
    return nd.Camera.look_at(c["pose"]["eye"], c["pose"]["target"], up=c["pose"].get("up", [0.0, 1.0, 0.0]), **kw)


def joints(sc, nid):
    g = sp.evaluate(sc).geom[nid]
    return {k: np.asarray(g["points"][i], dtype=float) for i, k in enumerate(g["names"])}


def hand_facing(J):
    """The chest normal from the joints: (own left) x (up), on the side the nose is on."""
    f = np.cross(J["l_shoulder"] - J["r_shoulder"], J["neck"] - (J["l_hip"] + J["r_hip"]) / 2.0)
    f = unit(f)
    return -f if f @ (J["nose"] - J["neck"]) < 0 else f


def hand_head_turn(J, eye):
    """The viewer's bearing round the head, from its ears, nose and neck (degrees, + = toward own left)."""
    mid = (J["l_ear"] + J["r_ear"]) / 2.0
    ex = unit(J["l_ear"] - J["r_ear"])
    up = mid - J["neck"]
    up = unit(up - (up @ ex) * ex)
    fw = J["nose"] - mid
    fw = unit(fw - (fw @ ex) * ex - (fw @ up) * up)
    v = np.asarray(eye, dtype=float) - mid
    return math.degrees(math.atan2(v @ ex, v @ fw))


def shows_for(turn):
    a = abs(turn)
    return "face" if a <= 60 else "back" if a > 120 else ("left profile" if turn > 0 else "right profile")


def ang_diff(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def one(rec, eid):
    return next(e for e in rec["elements"] if e["id"] == eid)


def project_one(sc, cid, nid="f"):
    rec, info = sp.project(sc, cid)
    return one(rec, nid), info


def ortho(cam, f=300.0):
    c = dict(cam)
    c.pop("fov", None)
    c["f"] = f
    return c


def union(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def outside(bb, slot):
    return max(slot[0] - bb[0], slot[1] - bb[1], bb[2] - slot[2], bb[3] - slot[3])


def fig_scene(pose=None, yaw=0.0, scale=None, parts=None, cams=(), shape=None, **extra):
    n = sr.node("f", shape or sr.figure(pose=pose), rotate=sr.euler(yaw=yaw) if yaw else None, scale=scale,
                caption="A figure.", **({"parts": parts} if parts else {}), **extra)
    return sr.scene(3, [n], list(cams))


#: a right hand held behind the back: upper arm down and back, forearm across behind the lower back
BEHIND = {"r_shoulder": [0, -1, -0.6], "r_elbow": [1, 0.15, -0.25]}
#: the control: the same arm with every z negated, the hand held across the belly in front
IN_FRONT = {"r_shoulder": [0, -1, 0.6], "r_elbow": [1, 0.15, 0.25]}
#: the right arm straight at a camera on +z, and the same arm straight out to the figure's right side
ARM_AT = {"r_shoulder": [0, 0, 1], "r_elbow": [0, 0, 1]}
ARM_SIDE = {"r_shoulder": [-1, 0, 0], "r_elbow": [-1, 0, 0]}


# ---------------------------------------------------------------------------------------------------
# A. orbit_eye / orbit_camera
# ---------------------------------------------------------------------------------------------------

class A_Orbit(unittest.TestCase):

    def test_eye_is_exactly_where_the_angles_say(self):
        rng = random.Random(1)
        n = 0
        for _ in range(200):
            t = [rng.uniform(-5, 5) for _ in range(3)]
            d, yaw, pitch = rng.uniform(0.1, 50), rng.uniform(-400, 400), rng.uniform(-89.9, 89.9)
            eye = np.array(sl.orbit_eye(t, d, yaw, pitch))
            note("TOL_EYE", abs(np.linalg.norm(eye - t) - d))
            self.assertLessEqual(abs(np.linalg.norm(eye - t) - d), TOL_EYE)
            self.assertLessEqual(note("TOL_EYE", np.abs(eye - hand_eye(t, d, yaw, pitch)).max()), TOL_EYE)
            n += 1
        self.assertEqual(n, 200)

    def test_named_sides(self):
        t = [1.0, 0.9, -2.0]
        want = {0: [0, 0, 1], 90: [1, 0, 0], 180: [0, 0, -1], 270: [-1, 0, 0], -90: [-1, 0, 0]}
        for yaw, d in want.items():
            got = unit(np.array(sl.orbit_eye(t, 4.0, yaw, 0.0)) - t)
            self.assertLessEqual(note("TOL_DIR", np.abs(got - d).max()), TOL_DIR, yaw)
        for p in (10, 45, 80):
            eye = sl.orbit_eye(t, 4.0, 30, p)
            self.assertAlmostEqual(eye[1] - t[1], 4.0 * math.sin(math.radians(p)), delta=TOL_EYE)
            self.assertGreater(eye[1], t[1])
        self.assertLess(sl.orbit_eye(t, 4.0, 30, -20)[1], t[1])

    def test_control_negating_yaw_puts_the_eye_on_the_other_side(self):
        t = [0.0, 1.0, 0.0]
        for yaw in (20, 75, 135):
            a, b = sl.orbit_eye(t, 5, yaw, 10), sl.orbit_eye(t, 5, -yaw, 10)
            self.assertGreater(a[0], 0.5)
            self.assertLess(b[0], -0.5)
            self.assertAlmostEqual(a[0], -b[0], delta=TOL_EYE)
            self.assertAlmostEqual(a[2], b[2], delta=TOL_EYE)

    def test_yaw_90_sees_the_figures_own_left(self):
        for yaw, want in ((90, "left profile"), (-90, "right profile"), (270, "right profile")):
            sc = fig_scene(cams=[sl.orbit_camera("c", [0, 0.9, 0], 5, yaw, 0)])
            e, _ = project_one(sc, "c")
            self.assertEqual(e["figure"]["head_shows"], want, yaw)

    def test_errors(self):
        for d in (0, -1.0, 0.0):
            with self.assertRaises(ValueError) as cm:
                sl.orbit_eye([0, 0, 0], d, 0, 0)
            self.assertIn("distance", str(cm.exception))
        for p in (90, -90, 89.95, -120):
            with self.assertRaises(ValueError) as cm:
                sl.orbit_eye([0, 0, 0], 1, 0, p)
            self.assertIn("pitch", str(cm.exception))
            with self.assertRaises(ValueError):
                sl.orbit_camera("c", [0, 0, 0], 1, 0, p)
        sl.orbit_eye([0, 0, 0], 1, 0, 89.9)          # the edge itself is allowed
        sl.orbit_eye([0, 0, 0], 1, 0, -89.9)

    def test_orbit_camera_is_a_valid_record_camera(self):
        cam = sl.orbit_camera("c", [0.5, 1, -1], 6, 33, 12, lens="stereographic", fov=55, w=640, h=480, name="pg")
        self.assertEqual(cam["pose"]["eye"], sl.orbit_eye([0.5, 1, -1], 6, 33, 12))
        self.assertEqual(cam["pose"]["target"], [0.5, 1.0, -1.0])
        self.assertEqual((cam["lens"], cam["fov"], cam["image"]["w"], cam["image"]["h"]), ("stereographic", 55, 640, 480))
        self.assertEqual(sr.validate(fig_scene(cams=[cam])), [])

    def test_a_z_up_scene_gets_a_ValueError_not_a_TypeError(self):
        """DEFECT: in a scene whose `up` is +z (scene_record allows any up), camera_around / figure_into_slot /
        sweep / orbit_eye(up=[0,0,1]) default `front` to +z, which is along up; the ValueError meant for that
        case is built with list(front) where front is None, so it is a TypeError instead
        ("'NoneType' object is not iterable"). figure_into_slot and sweep take no `front`, so a z-up scene
        cannot be used with them at all.
            sc = sr.scene(3, [sr.node("b", sr.box([1, 1, 1]))], up=[0, 0, 1])
            sl.figure_into_slot(sc, "b", [0, 0, 100, 100], (200, 200))     # TypeError
            sl.orbit_eye([0, 0, 0], 5, up=[0, 0, 1])                          # TypeError"""
        sc = sr.scene(3, [sr.node("b", sr.box([1, 1, 1]))], up=[0, 0, 1])
        for fn in (lambda: sl.orbit_eye([0, 0, 0], 5, up=[0, 0, 1]),
                   lambda: sl.figure_into_slot(sc, "b", [0, 0, 100, 100], (200, 200))):
            try:
                fn()
            except ValueError:
                pass


# ---------------------------------------------------------------------------------------------------
# B. extent / facing_yaw / camera_around
# ---------------------------------------------------------------------------------------------------

NODE_YAWS = (-170.0, -120.0, -45.0, 0.0, 30.0, 90.0, 135.0, 179.0)


class B_Facing(unittest.TestCase):

    def test_extent_of_a_box_by_hand(self):
        sc = sr.scene(3, [sr.node("crate", sr.box([1.0, 0.8, 1.2], anchor="base"), translate=[0.5, 0, -1.0])])
        ext = sl.extent(sc)
        self.assertEqual([round(v, 12) for v in ext["lo"]], [0.0, 0.0, -1.6])
        self.assertEqual([round(v, 12) for v in ext["hi"]], [1.0, 0.8, -0.4])
        self.assertAlmostEqual(ext["radius"], math.sqrt(0.5 ** 2 + 0.4 ** 2 + 0.6 ** 2), delta=1e-12)
        self.assertEqual([round(v, 12) for v in ext["centre"]], [0.5, 0.4, -1.0])

    def test_facing_yaw_is_the_nodes_own_yaw(self):
        n = 0
        for pose in ("stand", "walk", "wave"):
            for yaw in NODE_YAWS:
                sc = sr.scene(3, [sr.node("f", fp.figure(pose), rotate=sr.euler(yaw=yaw), translate=[1, 0, -2])])
                got = sl.facing_yaw(sc, "f")
                self.assertLessEqual(note("TOL_YAW_DEG", ang_diff(got, yaw)), TOL_YAW_DEG, (pose, yaw))
                f = hand_facing(joints(sc, "f"))
                self.assertLessEqual(ang_diff(got, math.degrees(math.atan2(f[0], f[2]))), TOL_YAW_DEG)
                n += 1
        self.assertEqual(n, 24)

    def test_facing_yaw_is_none_for_what_is_not_a_figure(self):
        sc = sr.scene(3, [sr.node("b", sr.box([1, 1, 1])),
                          sr.node("p", sr.points([[0, 0, 0], [1, 1, 1]])),
                          sr.node("s", sr.skeleton({"a": [0, 0, 0], "b": [0, 1, 0]}))])
        for nid in ("b", "p", "s"):
            self.assertIsNone(sl.facing_yaw(sc, nid), nid)

    def test_camera_around_relative_looks_the_figure_in_the_chest(self):
        n = 0
        for yaw in NODE_YAWS:
            sc = sr.scene(3, [sr.node("f", fp.figure("walk"), rotate=sr.euler(yaw=yaw), translate=[1, 0, -2])])
            cam = sl.camera_around("c", sc, ["f"])
            f = hand_facing(joints(sc, "f"))
            look = np.array(cam["pose"]["eye"]) - np.array(cam["pose"]["target"])
            flat_f, flat_l = unit([f[0], 0, f[2]]), unit([look[0], 0, look[2]])
            self.assertLessEqual(note("TOL_DIR", np.abs(flat_f - flat_l).max()), TOL_DIR, yaw)
            e, _ = project_one(sl.with_camera(sc, cam), "c")
            self.assertEqual(e["figure"]["facing"], "toward the viewer", yaw)
            self.assertLessEqual(note("TOL_CHEST_DEG", abs(e["figure"]["head_turn_deg"])), TOL_CHEST_DEG, yaw)
            n += 1
        self.assertEqual(n, 8)

    def test_control_relative_false_does_not(self):
        red = 0
        for yaw in NODE_YAWS:
            sc = sr.scene(3, [sr.node("f", fp.figure("walk"), rotate=sr.euler(yaw=yaw), translate=[1, 0, -2])])
            e, _ = project_one(sl.with_camera(sc, sl.camera_around("c", sc, ["f"], relative=False)), "c")
            if abs(yaw) > 60:
                self.assertNotEqual(e["figure"]["facing"], "toward the viewer", yaw)
                self.assertGreater(abs(e["figure"]["head_turn_deg"]), 30)
                red += 1
        self.assertEqual(red, 5)

    def test_camera_around_frames_and_distance_overrides(self):
        """CONTRACT CHANGED (this suite's finding 4: the ball round the JOINTS was framed, and the
        figure's own box, which adds head, hand and foot boxes and padding, was cut at the picture's edge).
        camera_around now frames the FOOTPRINT: it takes about `fill` of the picture on its tighter side and fits
        inside the fill x (w, h) rectangle. Checked on the element's own box, which is that footprint."""
        n = 0
        W, H = PAGE
        for lens in ("gnomonic", "equidistant", "stereographic"):
            for pose in ("stand", "t_pose", "sit", "lie"):
                for fill in (0.5, 0.85):
                    sc = sr.scene(3, [sr.node("f", fp.figure(pose), translate=[0.3, 0, 0.7])])
                    cam = sl.camera_around("c", sc, ["f"], yaw=25, pitch=15, fill=fill, lens=lens)
                    self.assertEqual(cam["pose"]["target"], sl.extent(sc, ["f"])["centre"])
                    e, _ = project_one(sl.with_camera(sc, cam), "c")
                    bw, bh = e["bbox"][2] - e["bbox"][0], e["bbox"][3] - e["bbox"][1]
                    need = max(bw / (fill * W), bh / (fill * H))
                    note("TOL_FRAME_REL", abs(need - 1.0))
                    self.assertLessEqual(need, 1.0 + TOL_FRAME_REL, (lens, pose, fill, bw, bh))     # inside the fill rectangle
                    self.assertGreaterEqual(need, 1.0 - TOL_FRAME_REL, (lens, pose, fill, bw, bh))  # and reaching it on one side
                    self.assertFalse(e.get("clipped", False), (lens, pose, fill))
                    n += 1
        self.assertEqual(n, 24)
        cam = sl.camera_around("c", sc, ["f"], distance=7.5)
        self.assertAlmostEqual(float(np.linalg.norm(np.subtract(cam["pose"]["eye"], cam["pose"]["target"]))), 7.5, delta=TOL_EYE)

    def test_default_camera_around_keeps_the_footprint_in_the_picture(self):
        """DEFECT (or a docstring that promises too much): camera_around() frames the ball round the JOINTS,
        but the footprint (the skeleton element's bbox: head, hand and foot boxes and padding) reaches up to
        1.21 x `fill` of the smaller side (measured: stand 1.14, sit 1.21). At the default fill=0.85 that is
        more than the whole picture, and the footprint is cut at its edge (and clamped, with no `clipped`):
            sc = sr.scene(3, [sr.node("f", fp.figure("stand"))])
            cam = sl.camera_around("c", sc, ["f"], yaw=30, w=1024, h=1024)
            sp.project(sl.with_camera(sc, cam), "c")[0]["elements"][0]["bbox"]   # [..., 1024.0]: cut at the bottom"""
        sc = sr.scene(3, [sr.node("f", fp.figure("stand"))])
        cam = sl.camera_around("c", sc, ["f"], yaw=30, w=1024, h=1024)
        bb = project_one(sl.with_camera(sc, cam), "c")[0]["bbox"]
        self.assertLess(bb[3], 1024.0)

    def test_with_camera_adds_or_replaces_and_leaves_the_scene_alone(self):
        sc = fig_scene(cams=[sl.orbit_camera("c", [0, 1, 0], 5, 0, 0)])
        before = copy.deepcopy(sc)
        new = sl.orbit_camera("c", [0, 1, 0], 9, 0, 0)
        out = sl.with_camera(sc, new)
        self.assertEqual(sc, before)
        self.assertEqual([c["id"] for c in out["cameras"]], ["c"])
        self.assertEqual(out["cameras"][0]["pose"]["eye"], new["pose"]["eye"])
        out2 = sl.with_camera(sc, sl.orbit_camera("d", [0, 1, 0], 9, 0, 0))
        self.assertEqual(sorted(c["id"] for c in out2["cameras"]), ["c", "d"])


# ---------------------------------------------------------------------------------------------------
# C. fit_camera: the picture is the old one moved and resized, exactly
# ---------------------------------------------------------------------------------------------------

LENSES = ("gnomonic", "equidistant", "stereographic", "orthographic")
FIT_POSES = ("stand", "walk", "wave", "sit", "crouch", "t_pose", "point", "bow", "kneel", "run")
FRAMES = ((832, 1216), (1216, 832), (1024, 1024))


def fit_cases(n=48, seed=1125):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        lens = LENSES[i % 4]
        sc = sr.scene(3, [sr.node("f", fp.figure(rng.choice(FIT_POSES)), rotate=sr.euler(yaw=rng.uniform(-180, 180)),
                                  translate=[rng.uniform(-1, 1), 0, rng.uniform(-1, 1)], caption="A figure.",
                                  parts={"head": "h", "r_hand": "r", "l_foot": "l"}),
                          sr.node("crate", sr.box([0.6, 0.5, 0.6], anchor="base"), translate=[1.5, 0, -0.4])])
        tx, tz = sc["nodes"][0]["transform"]["translate"][0], sc["nodes"][0]["transform"]["translate"][2]
        w, h = rng.choice(((640, 800), (832, 1216), (1024, 1024)))
        cam = sl.orbit_camera("c", [tx, 0.8, tz], rng.uniform(4, 8), rng.uniform(-180, 180), rng.uniform(-25, 40),
                              lens=lens, fov=rng.uniform(35, 60), w=w, h=h)
        if lens == "orthographic":
            cam = ortho(cam, rng.uniform(120, 300))
        W, H = rng.choice(FRAMES)
        x0, y0 = rng.uniform(0, W - 80), rng.uniform(0, H - 80)
        slot = [round(x0, 1), round(y0, 1), round(rng.uniform(x0 + 60, W), 1), round(rng.uniform(y0 + 60, H), 1)]
        out.append((lens, sl.with_camera(sc, cam), cam, slot, (W, H)))
    return out


CASES = fit_cases()


class C_Fit(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.fitted = []
        for lens, sc, cam, slot, frame in CASES:
            nc, rep = sl.fit_camera(sc, "c", slot, ["f"], frame=frame)
            rec, info = sp.project(sl.with_camera(sc, nc), nc["id"])
            cls.fitted.append((lens, sc, cam, slot, frame, nc, rep, rec))

    def test_case_mix(self):
        self.assertGreaterEqual(len(self.fitted), 40)
        self.assertEqual(sorted({c[0] for c in self.fitted}), sorted(LENSES))

    def test_exact_through_the_kernel(self):
        n = 0
        for lens, sc, cam, slot, frame, nc, rep, rec in self.fitted:
            J = joints(sc, "f")
            names = sorted(J)
            X = np.array([J[k] for k in names])
            A, B = hand_camera(cam).project(X), hand_camera(nc).project(X)
            s = np.linalg.norm(B[0] - B[1]) / np.linalg.norm(A[0] - A[1])
            t = B[0] - s * A[0]
            res = float(np.abs(B - (s * A + t)).max())
            self.assertLessEqual(note("TOL_AFFINE_EXACT_PX", res), TOL_AFFINE_EXACT_PX, lens)
            n += 1
        self.assertEqual(n, len(CASES))

    def test_control_a_moved_eye_is_not_a_resize(self):
        red = 0
        for lens, sc, cam, slot, frame, nc, rep, rec in self.fitted[:8]:
            X = np.array(list(joints(sc, "f").values()))
            wrong = dict(nc, pose=dict(nc["pose"], eye=list(np.add(nc["pose"]["eye"], [0.6, 0.3, 0.0]))))
            A, B = hand_camera(cam).project(X), hand_camera(wrong).project(X)
            s = np.linalg.norm(B[0] - B[1]) / np.linalg.norm(A[0] - A[1])
            self.assertGreater(float(np.abs(B - (s * A + (B[0] - s * A[0]))).max()), 1000 * TOL_AFFINE_EXACT_PX)
            red += 1
        self.assertEqual(red, 8)

    def test_record_keypoints_are_one_scale_and_shift_of_the_old(self):
        n = 0
        for lens, sc, cam, slot, frame, nc, rep, rec in self.fitted:
            old = one(sp.project(sc, "c")[0], "f")["keypoints"]
            new = one(rec, "f")["keypoints"]
            ks = [k for k in old if k in new]
            self.assertGreaterEqual(len(ks), 10)
            A, B = np.array([old[k] for k in ks]), np.array([new[k] for k in ks])
            i, j = max(((i, j) for i in range(len(ks)) for j in range(i)), key=lambda p: np.linalg.norm(A[p[0]] - A[p[1]]))
            s = np.linalg.norm(B[i] - B[j]) / np.linalg.norm(A[i] - A[j])
            t = B[i] - s * A[i]
            res = float(np.abs(B - (s * A + t)).max()) / (1.0 + s)
            self.assertLessEqual(note("TOL_AFFINE_ROUND_PX", res), TOL_AFFINE_ROUND_PX, lens)
            n += len(ks) - 2
        self.assertGreater(n, 40 * 8)

    def test_footprint_in_the_slot_touching_its_tighter_side(self):
        n = 0
        for lens, sc, cam, slot, frame, nc, rep, rec in self.fitted:
            bb = union([e["bbox"] for e in rec["elements"] if e["pose"]["node"] == "f"])
            self.assertLessEqual(note("TOL_SLOT_PX", max(0.0, outside(bb, slot))), TOL_SLOT_PX, (lens, slot, bb))
            gap = min((bb[0] - slot[0]) + (slot[2] - bb[2]), (bb[1] - slot[1]) + (slot[3] - bb[3]))
            self.assertLessEqual(note("TOL_TOUCH_PX", abs(gap)), TOL_TOUCH_PX, (lens, slot, bb))
            self.assertLessEqual(note("TOL_REPORT_PX", max(abs(a - b) for a, b in zip(rep["footprint"], bb))), TOL_REPORT_PX)
            self.assertEqual(rep["slot"], [float(v) for v in slot])
            for e in rec["elements"]:
                self.assertEqual((e["frame"]["w"], e["frame"]["h"]), frame)
            n += 1
        self.assertEqual(n, len(CASES))

    def test_control_the_unfitted_camera_misses_the_slot(self):
        red = 0
        for lens, sc, cam, slot, frame, nc, rep, rec in self.fitted:
            old = one(sp.project(sc, "c")[0], "f")["bbox"]
            k = (frame[0] / cam["image"]["w"], frame[1] / cam["image"]["h"])      # the old picture stretched to the page
            old = [old[0] * k[0], old[1] * k[1], old[2] * k[0], old[3] * k[1]]
            gap = min(abs((old[0] - slot[0]) + (slot[2] - old[2])), abs((old[1] - slot[1]) + (slot[3] - old[3])))
            red += outside(old, slot) > 10 * TOL_SLOT_PX or gap > 10 * TOL_TOUCH_PX
        self.assertEqual(red, len(CASES))

    def test_only_f_center_and_image_change(self):
        for lens, sc, cam, slot, frame, nc, rep, rec in self.fitted:
            self.assertEqual(nc["pose"], cam["pose"])
            self.assertEqual(nc["lens"], cam["lens"])
            self.assertNotIn("fov", nc)
            self.assertEqual(nc["id"], "c@slot")
            self.assertEqual((nc["image"]["w"], nc["image"]["h"]), frame)
            self.assertEqual((rep["f"], rep["center"]), (nc["f"], nc["center"]))
            self.assertEqual(len(nc["center"]), 2)
            self.assertEqual(set(nc) - {"f", "center"}, set(cam) - {"fov", "f", "center"})
        sc = CASES[0][1]
        self.assertEqual(sl.fit_camera(sc, "c", [0, 0, 100, 100], ["f"], frame=(200, 200), id="x")[0]["id"], "x")

    def test_default_frame_is_the_cameras_image(self):
        lens, sc, cam, *_ = CASES[0]
        nc, _ = sl.fit_camera(sc, cam, [10, 10, 200, 300], ["f"])
        self.assertEqual(nc["image"], {"w": cam["image"]["w"], "h": cam["image"]["h"]})
        bare = {k: v for k, v in cam.items() if k != "image"}
        bare["fov"] = None
        bare.pop("fov")
        bare["f"] = 500.0
        with self.assertRaises(ValueError) as cm:
            sl.fit_camera(sc, bare, [10, 10, 200, 300], ["f"])
        self.assertIn("frame", str(cm.exception))

    def _align_check(self, sc, cam, nodes, slot, align, want):
        nc, _ = sl.fit_camera(sc, cam, slot, nodes, frame=PAGE, align=align)
        rec, _ = sp.project(sl.with_camera(sc, nc), nc["id"])
        bb = union([e["bbox"] for e in rec["elements"] if e["pose"]["node"] in nodes])
        sx, sy = (slot[2] - slot[0]) - (bb[2] - bb[0]), (slot[3] - slot[1]) - (bb[3] - bb[1])
        ax, ay = want
        self.assertLessEqual(note("TOL_ALIGN_PX", abs((bb[0] - slot[0]) - ax * sx)), TOL_ALIGN_PX, (align, slot))
        self.assertLessEqual(note("TOL_ALIGN_PX", abs((bb[1] - slot[1]) - ay * sy)), TOL_ALIGN_PX, (align, slot))
        return sx, sy

    def test_align(self):
        # a standing figure in a wide slot has slack across; a lying one in a tall slot has slack up and down
        tall = sr.scene(3, [sr.node("f", fp.figure("stand"))], [sl.orbit_camera("c", [0, 0.9, 0], 6, 20, 10)])
        flat = sr.scene(3, [sr.node("f", fp.figure("lie"))], [sl.orbit_camera("c", [0, 0.3, 0], 6, 20, 10)])
        named = {"centre": (0.5, 0.5), "center": (0.5, 0.5), "bottom": (0.5, 1.0), "top": (0.5, 0.0),
                 "left": (0.0, 0.5), "right": (1.0, 0.5), (0.2, 0.9): (0.2, 0.9), (1, 0): (1.0, 0.0)}
        slack = []
        for align, want in named.items():
            slack.append(self._align_check(tall, "c", ["f"], [100, 300, 800, 900], align, want)[0])
            slack.append(self._align_check(flat, "c", ["f"], [300, 100, 600, 1100], align, want)[1])
        self.assertEqual(len(slack), 16)
        self.assertGreater(min(slack), 50)          # there was slack to place it in, so align was exercised

    def test_control_a_different_align_moves_it(self):
        tall = sr.scene(3, [sr.node("f", fp.figure("stand"))], [sl.orbit_camera("c", [0, 0.9, 0], 6, 20, 10)])
        a = sl.fit_camera(tall, "c", [100, 300, 800, 900], ["f"], frame=PAGE, align="left")[1]["footprint"]
        b = sl.fit_camera(tall, "c", [100, 300, 800, 900], ["f"], frame=PAGE, align="right")[1]["footprint"]
        self.assertGreater(b[0] - a[0], 50)

    def test_fill_half_is_half_the_size(self):
        n = 0
        for lens, sc, cam, slot, frame, nc, rep, rec in self.fitted[:12]:
            hc, half = sl.fit_camera(sc, "c", slot, ["f"], frame=frame, fill=0.5)
            hb = union([e["bbox"] for e in sp.project(sl.with_camera(sc, hc), hc["id"])[0]["elements"] if e["pose"]["node"] == "f"])
            fb = union([e["bbox"] for e in rec["elements"] if e["pose"]["node"] == "f"])
            for k in (0, 1):
                d = abs((hb[k + 2] - hb[k]) - 0.5 * (fb[k + 2] - fb[k]))
                self.assertLessEqual(note("TOL_FILL_PX", d), TOL_FILL_PX, lens)
            self.assertAlmostEqual(half["scale"] / rep["scale"], 0.5, delta=1e-9)
            n += 1
        self.assertEqual(n, 12)

    def test_errors_name_what_is_allowed(self):
        lens, sc, cam, slot, frame, *_ = CASES[0]
        with self.assertRaises(ValueError) as cm:
            sl.fit_camera(sc, "c", [700, 100, 900, 300], ["f"], frame=(832, 1216))
        self.assertIn("832", str(cm.exception))
        self.assertIn("1216", str(cm.exception))
        for bad in ([100, 100, 100, 300], [100, 300, 200, 300], [200, 100, 100, 300]):
            with self.assertRaises(ValueError) as cm:
                sl.fit_camera(sc, "c", bad, ["f"], frame=PAGE)
            self.assertIn("area", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            sl.fit_camera(sc, "c", [10, 10, 300, 300], ["f"], frame=PAGE, align="middle")
        for word in ("centre", "bottom", "top", "left", "right"):
            self.assertIn(word, str(cm.exception))
        for fill in (0, -0.5, 1.5):
            with self.assertRaises(ValueError):
                sl.fit_camera(sc, "c", [10, 10, 300, 300], ["f"], frame=PAGE, fill=fill)
        with self.assertRaises(KeyError) as cm:
            sl.fit_camera(sc, "nope", [10, 10, 300, 300], ["f"], frame=PAGE)
        self.assertIn("'c'", str(cm.exception))
        with self.assertRaises(KeyError):
            sl.fit_camera(sc, "c", [10, 10, 300, 300], ["ghost"], frame=PAGE)

    def test_a_node_the_camera_cannot_see(self):
        sc = sr.scene(3, [sr.node("f", sr.figure()), sr.node("crate", sr.box([0.5, 0.5, 0.5]), translate=[0, 1, 9])],
                      [sr.camera("c", [0, 1, 5], [0, 1, 0], fov=40, w=832, h=1216)])
        with self.assertRaises(ValueError) as cm:
            sl.fit_camera(sc, "c", [10, 10, 300, 300], ["crate"])
        self.assertIn("crate", str(cm.exception))
        self.assertIn("'f'", str(cm.exception))                 # names what it does show
        sl.fit_camera(sc, "c", [10, 10, 300, 300], ["f"])       # control: the figure it sees fits

    def test_footprint_never_leaves_the_slot_past_record_rounding(self):
        """MINOR DEFECT: "The thing's whole footprint lands inside the slot" (module docstring; the code's own
        comment: "a hair inside: rounding must not leave the slot"). The 1e-6 relative margin is smaller than
        the rounding the skeleton's bbox goes through (keypoints rounded to 3 decimals, then part boxes and
        padding derived from them), so the fitted bbox pokes out by up to 2e-3 px, beyond its own 5e-4 rounding:
            sc = sr.scene(3, [sr.node("f", fp.figure("attention"))])
            got = sl.figure_into_slot(sc, "f", [100, 100, 500, 900], (832, 1216), yaw=60, pitch=10)
            got["elements"][0]["bbox"]       # [191.348, 100.001, 408.65, 900.002]: y1 > 900"""
        sc = sr.scene(3, [sr.node("f", fp.figure("attention"))])
        got = sl.figure_into_slot(sc, "f", [100, 100, 500, 900], PAGE, yaw=60, pitch=10)
        self.assertLessEqual(outside(got["elements"][0]["bbox"], [100, 100, 500, 900]), 5e-4)


# ---------------------------------------------------------------------------------------------------
# D. figure_into_slot / fragment / sweep
# ---------------------------------------------------------------------------------------------------

class D_IntoSlot(unittest.TestCase):

    def test_96_views_land_in_the_slot_in_page_pixels(self):
        n = 0
        slot = [120, 260, 520, 1100]
        for pose in ("walk", "sit", "wave", "crouch"):
            sc = sr.scene(3, [sr.node("f", fp.figure(pose), rotate=sr.euler(yaw=30), translate=[0.5, 0, 1],
                                      caption="A figure.", parts={"head": "h", "l_hand": "a", "r_hand": "b"})])
            before = copy.deepcopy(sc)
            for yaw in range(0, 360, 45):
                for pitch in (-20, 10, 45):
                    got = sl.figure_into_slot(sc, "f", slot, PAGE, yaw=yaw, pitch=pitch)
                    self.assertEqual(sorted(got), ["camera", "elements", "fit", "info", "scene"])
                    els = got["elements"]
                    self.assertEqual([e["id"] for e in els], ["f"])
                    e = els[0]
                    self.assertEqual((e["frame"]["w"], e["frame"]["h"]), PAGE)
                    self.assertLessEqual(note("TOL_SLOT_PX", max(0.0, outside(e["bbox"], slot))), TOL_SLOT_PX, (pose, yaw, pitch))
                    # align bottom: it stands on the slot's lower edge
                    self.assertLessEqual(abs(e["bbox"][3] - slot[3]), TOL_TOUCH_PX, (pose, yaw, pitch))
                    self.assertIn(got["camera"], got["scene"]["cameras"])
                    self.assertEqual(e["pose"]["camera"], got["camera"]["id"])
                    self.assertEqual(got["info"]["view"], got["camera"]["id"])
                    n += 1
            self.assertEqual(sc, before)
        self.assertEqual(n, 96)

    def test_the_yaw_is_counted_from_the_way_the_figure_faces(self):
        for node_yaw in (0, 70, -140):
            sc = sr.scene(3, [sr.node("f", sr.figure(), rotate=sr.euler(yaw=node_yaw))])
            for yaw, want in ((0, "face"), (90, "left profile"), (180, "back"), (-90, "right profile")):
                e = sl.figure_into_slot(sc, "f", [0, 0, 400, 1000], PAGE, yaw=yaw)["elements"][0]
                self.assertEqual(e["figure"]["head_shows"], want, (node_yaw, yaw))

    def test_with_scene_brings_the_others_and_prefix_renames(self):
        sc = sr.scene(3, [sr.node("f", sr.figure(), caption="A figure.", parts={"l_eye": "e", "r_eye": "e", "head": "h"}),
                          sr.node("crate", sr.box([0.4, 0.4, 0.4], anchor="base"), translate=[0.5, 0, 0.3])])
        alone = sl.figure_into_slot(sc, "f", [200, 200, 600, 1100], PAGE, yaw=180)
        both = sl.figure_into_slot(sc, "f", [200, 200, 600, 1100], PAGE, yaw=180, with_scene=True, prefix="A/", image="page-7")
        self.assertEqual([e["id"] for e in alone["elements"]], ["f"])
        self.assertIn("crate", alone["info"]["left_out"])
        self.assertEqual(sorted(e["id"] for e in both["elements"]), ["A/crate", "A/f"])
        self.assertEqual({e["pose"]["node"] for e in both["elements"]}, {"f", "crate"})
        self.assertEqual({e["entity"] for e in both["elements"]}, {"f", "crate"})       # entity is not prefixed
        self.assertEqual({e["frame"]["image"] for e in both["elements"]}, {"page-7"})
        self.assertEqual(set(alone["info"]["hidden_parts"]), {"f"})
        self.assertEqual(set(both["info"]["hidden_parts"]), {"A/f"})
        self.assertEqual(both["info"]["hidden_parts"]["A/f"], alone["info"]["hidden_parts"]["f"])

    def test_sweep_keeps_the_entity_and_the_slot(self):
        sc = sr.scene(3, [sr.node("f", fp.figure("wave"), entity="guard-7", caption="A guard.")])
        views = sl.sweep(sc, "f", [0, 45, 90, 135, 180, 225, 270, 315])
        self.assertEqual(len(views), 8)
        W, H = PAGE
        inset = [0.05 * W, 0.05 * H, 0.95 * W, 0.95 * H]
        ents = set()
        for v in views:
            self.assertEqual(sorted(v), ["camera", "elements", "info", "scene", "yaw"])
            self.assertEqual(len(v["elements"]), 1)
            for e in v["elements"]:
                ents.add(e["entity"])
                self.assertLessEqual(max(0.0, outside(e["bbox"], inset)), TOL_SLOT_PX)
        self.assertEqual(ents, {"guard-7"})
        self.assertEqual([v["yaw"] for v in views], [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0])
        shows = [v["elements"][0]["figure"]["head_shows"] for v in views]
        self.assertEqual((shows[0], shows[2], shows[4], shows[6]), ("face", "left profile", "back", "right profile"))


# ---------------------------------------------------------------------------------------------------
# E. place
# ---------------------------------------------------------------------------------------------------

def page_with(*ids, frame=PAGE):
    return {"schema": "crane-element/1",
            "elements": [{"id": i, "kind": "object", "bbox": [10, 10, 50, 50], "caption": f"{i}.",
                          "frame": {"w": frame[0], "h": frame[1], "space": "px"}} for i in ids]}


class E_Place(unittest.TestCase):

    def setUp(self):
        sc = sr.scene(3, [sr.node("f", sr.figure(), caption="A figure.")])
        self.frag = sl.figure_into_slot(sc, "f", [400, 300, 800, 1100], PAGE)["elements"]

    def test_order(self):
        page = page_with("sky", "wall", "lamp")
        self.assertEqual([e["id"] for e in sl.place(page, self.frag)["elements"]], ["sky", "wall", "lamp", "f"])
        self.assertEqual([e["id"] for e in sl.place(page, self.frag, after="sky")["elements"]], ["sky", "f", "wall", "lamp"])
        new = sl.place(None, self.frag)
        self.assertEqual((new["schema"], [e["id"] for e in new["elements"]]), ("crane-element/1", ["f"]))
        with self.assertRaises(KeyError) as cm:
            sl.place(page, self.frag, after="door")
        self.assertIn("door", str(cm.exception))

    def test_refusals_name_them(self):
        with self.assertRaises(ValueError) as cm:
            sl.place(page_with("sky", "f"), self.frag)
        self.assertIn("'f'", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            sl.place(page_with("sky", frame=(1024, 1024)), self.frag)
        self.assertIn("1024", str(cm.exception))
        self.assertIn("832", str(cm.exception))

    def test_inputs_are_not_changed(self):
        page = page_with("sky", "wall")
        p0, f0 = copy.deepcopy(page), copy.deepcopy(self.frag)
        out = sl.place(page, self.frag, after="sky")
        self.assertEqual((page, self.frag), (p0, f0))
        out["elements"][1]["bbox"][0] = -1                     # the fragment's copy is its own
        self.assertEqual(self.frag, f0)

    def test_the_new_record_does_not_share_the_pages_elements(self):
        """DOCSTRING/CODE DISAGREEMENT: place() promises "A new record; neither input is changed", and the
        fragment's elements are deep-copied, but the page's own elements are not: the result aliases them,
        so editing the returned page edits the page passed in.
            p0 = {"schema": "crane-element/1", "elements": [{"id": "a", "kind": "object", "bbox": [0, 0, 10, 10]}]}
            p1 = sl.place(p0, [])
            p1["elements"][0]["bbox"][0] = 5
            p0["elements"][0]["bbox"]          # [5, 0, 10, 10]"""
        page = page_with("sky")
        before = copy.deepcopy(page)
        out = sl.place(page, self.frag)
        out["elements"][0]["bbox"][0] = 999
        self.assertEqual(page, before)


# ---------------------------------------------------------------------------------------------------
# F. visibility: the kernel functions and what project() does with them
# ---------------------------------------------------------------------------------------------------

def ball(radii=(1.0, 1.0, 1.0), centre=(0.0, 0.0, 0.0)):
    return {"centre": np.array(centre, dtype=float), "axes": np.eye(3), "radii": np.array(radii, dtype=float)}


class F_Visibility(unittest.TestCase):

    def test_hidden_behind_by_hand(self):
        v = ball((1.0, 1.0, 2.0))          # depth radius 2: a sight line must run 0.5 x 2 = 1.0 inside
        eye = [0, 0, 10]
        self.assertTrue(sh.hidden_behind(v, [0, 0, -3], eye=eye))          # straight behind the centre
        self.assertTrue(sh.hidden_behind(v, [0, 0, -2], eye=eye))          # on the far surface: 4 inside
        self.assertFalse(sh.hidden_behind(v, [3, 0, -3], eye=eye))         # beside it
        self.assertFalse(sh.hidden_behind(v, [0, 0, 2], eye=eye))          # on the near surface
        self.assertFalse(sh.hidden_behind(v, [0, 0, 1.2], eye=eye))        # 0.8 inside: under the threshold
        self.assertTrue(sh.hidden_behind(v, [0, 0, 0.8], eye=eye))         # 1.2 inside: over it
        self.assertFalse(sh.hidden_behind(v, [0, 0, -3], eye=[0, 0, -10]))  # control: the eye on the other side
        # parallel: the same answers along the direction of sight
        d = [0, 0, -1]
        self.assertTrue(sh.hidden_behind(v, [0, 0, -3], direction=d))
        self.assertFalse(sh.hidden_behind(v, [3, 0, -3], direction=d))
        self.assertFalse(sh.hidden_behind(v, [0, 0, 2], direction=d))
        self.assertFalse(sh.hidden_behind(v, [0, 0, -3], direction=[0, 0, 1]))
        # a turned, moved volume: the same in its own frame
        a, b = math.radians(30), math.radians(20)
        Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
        Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
        R = (Ry @ Rx).T                                     # rows: the volume's own axes
        c = np.array([1.0, 2.0, -1.0])
        tv = {"centre": c, "axes": R, "radii": np.array([1.0, 1.0, 2.0])}
        back = c - 3.0 * R[2]                               # 3 behind the centre, along its own depth axis
        self.assertTrue(sh.hidden_behind(tv, back, eye=c + 10.0 * R[2]))
        self.assertFalse(sh.hidden_behind(tv, back + 3.0 * R[0], eye=c + 10.0 * R[2]))

    def test_figure_volumes_frames(self):
        n = 0
        for scale in (None, [-1, 1, 1]):
            for yaw in (0, 60, -120):
                J = joints(fig_scene(pose={"head": [0.3, 1, 0.2]}, yaw=yaw, scale=scale), "f")
                vol = sh.figure_volumes(J)
                self.assertEqual(sorted(vol), ["head", "trunk"])
                for name, v in vol.items():
                    A = np.asarray(v["axes"])
                    self.assertLessEqual(np.abs(A @ A.T - np.eye(3)).max(), 1e-9)
                    self.assertTrue(np.all(np.asarray(v["radii"]) > 0))
                hd, tr = vol["head"], vol["trunk"]
                self.assertGreater(hd["axes"][0] @ (J["l_ear"] - J["r_ear"]), 0)              # own left
                self.assertGreater(hd["axes"][1] @ ((J["l_ear"] + J["r_ear"]) / 2 - J["neck"]), 0)  # up
                self.assertGreater(hd["axes"][2] @ (J["nose"] - (J["l_ear"] + J["r_ear"]) / 2), 0)  # toward the nose
                self.assertGreater(tr["axes"][0] @ (J["l_shoulder"] - J["r_shoulder"]), 0)
                self.assertGreater(tr["axes"][1] @ (J["neck"] - J["l_hip"]), 0)
                self.assertGreater(tr["axes"][2] @ hand_facing(J), 0.99)
                n += 1
        self.assertEqual(n, 6)
        J = joints(fig_scene(), "f")
        self.assertEqual(sorted(sh.figure_volumes({k: v for k, v in J.items() if k != "l_ear"})), ["trunk"])
        self.assertEqual(sorted(sh.figure_volumes({k: v for k, v in J.items() if k not in ("l_hip", "r_hip")})), ["head"])
        self.assertEqual(sh.figure_volumes({"nose": [0, 0, 0]}), {})

    def test_figure_visibility_needs_a_line_of_sight(self):
        J = joints(fig_scene(), "f")
        self.assertIsNone(sh.figure_visibility(J))
        self.assertIsNotNone(sh.figure_visibility(J, eye=[0, 1, 5]))
        self.assertIsNotNone(sh.figure_visibility(J, direction=[0, 0, -1]))

    def test_head_shows_round_a_full_turn_against_the_hand_bearing(self):
        n = 0
        for scale in (None, [-1, 1, 1]):
            for lens in ("gnomonic", "orthographic"):
                for yaw in range(-175, 180, 10):
                    cam = sl.orbit_camera("c", [0, 1.5, 0], 5, yaw, 5)
                    if lens == "orthographic":
                        cam = ortho(cam)
                    sc = fig_scene(scale=scale, cams=[cam])
                    J = joints(sc, "f")
                    e, _ = project_one(sc, "c")
                    eye = np.array(cam["pose"]["eye"])
                    if lens == "orthographic":           # parallel: the bearing of the direction of sight
                        eye = (J["l_ear"] + J["r_ear"]) / 2 + 1e6 * unit(eye - np.array(cam["pose"]["target"]))
                    want = hand_head_turn(J, eye)
                    self.assertLessEqual(note("TOL_TURN_DEG", ang_diff(e["figure"]["head_turn_deg"], want)), TOL_TURN_DEG)
                    if min(abs(abs(want) - 60), abs(abs(want) - 120)) > 2:
                        self.assertEqual(e["figure"]["head_shows"], shows_for(want), (scale, lens, yaw))
                        n += 1
        self.assertGreater(n, 120)

    def test_four_sides_plain_and_mirrored(self):
        want = {None: ("face", "left profile", "back", "right profile"),
                (-1, 1, 1): ("face", "right profile", "back", "left profile")}
        for scale, names in want.items():
            for lens in ("gnomonic", "orthographic"):
                got = []
                for yaw in (0, 90, 180, 270):
                    cam = sl.orbit_camera("c", [0, 0.9, 0], 5, yaw, 0)
                    sc = fig_scene(scale=list(scale) if scale else None, cams=[ortho(cam) if lens == "orthographic" else cam])
                    e, _ = project_one(sc, "c")
                    got.append(e["figure"]["head_shows"])
                    if yaw in (0, 180):        # facing under a parallel camera too
                        self.assertEqual(e["figure"]["facing"], "toward the viewer" if yaw == 0 else "away from the viewer")
                self.assertEqual(tuple(got), names, (scale, lens))

    def test_from_behind_the_eyes_are_hidden_and_their_parts_go(self):
        parts = {"head": "h", "l_eye": "le", "r_eye": "re", "l_hand": "lh"}
        for lens in ("gnomonic", "orthographic"):
            cam = sl.orbit_camera("c", [0, 1.2, 0], 5, 180, 0)
            sc = fig_scene(parts=parts, cams=[ortho(cam) if lens == "orthographic" else cam])
            e, info = project_one(sc, "c")
            self.assertLessEqual({"l_eye", "r_eye"}, set(e["figure"]["hidden"]))
            self.assertNotIn("l_eye", e["keypoints"])
            self.assertNotIn("r_eye", e["keypoints"])
            self.assertEqual(e["parts"], {"head": "h", "l_hand": "lh"})
            self.assertEqual(info["hidden_parts"], {"f": {"l_eye": "far side of the head", "r_eye": "far side of the head"}})
            self.assertEqual(sc["nodes"][0]["parts"], parts)                # the node itself is not changed
            # the compiled page has no eye boxes either
            prompt, minfo = ml.to_moss_layout({"schema": "crane-element/1", "elements": [e]}, "c", 832, 1216)
            self.assertNotIn("f.l_eye", prompt)
            self.assertNotIn("f.eyes", prompt)

    def test_control_from_the_front_nothing_is_hidden(self):
        parts = {"head": "h", "l_eye": "le", "r_eye": "re", "l_hand": "lh", "r_hand": "rh"}
        for lens in ("gnomonic", "orthographic"):
            cam = sl.orbit_camera("c", [0, 1.2, 0], 5, 0, 0)
            e, info = project_one(fig_scene(parts=parts, cams=[ortho(cam) if lens == "orthographic" else cam]), "c")
            self.assertEqual(e["figure"].get("hidden", []), [])
            self.assertEqual(len(e["keypoints"]), 18)
            self.assertEqual(e["parts"], parts)
            self.assertEqual(info["hidden_parts"], {})

    def test_a_far_side_ear_is_left_out(self):
        for yaw, far in ((90, "r_ear"), (270, "l_ear")):
            e, _ = project_one(fig_scene(cams=[sl.orbit_camera("c", [0, 1.5, 0], 5, yaw, 0)]), "c")
            self.assertIn(far, e["figure"]["hidden"])
            self.assertNotIn(far, e["keypoints"])
            near = "l_ear" if far == "r_ear" else "r_ear"
            self.assertIn(near, e["keypoints"])

    def test_the_hand_behind_the_back(self):
        parts = {"r_hand": "rh", "l_hand": "lh"}
        n = 0
        for scale in (None, [-1, 1, 1]):
            for lens in ("gnomonic", "orthographic"):
                sc = fig_scene(pose=BEHIND, scale=scale, parts=parts)
                J = joints(sc, "f")
                f = hand_facing(J)
                left = J["l_shoulder"] - J["r_shoulder"]
                # plain geometry: the wrist is behind the torso plane, and within the shoulders' span
                self.assertLess((J["r_wrist"] - J["neck"]) @ f, -0.1)
                self.assertLess(abs((J["r_wrist"] - J["neck"]) @ unit(left)), np.linalg.norm(left) / 2)
                for yaw, hidden in ((0, True), (180, False)):
                    cam = sl.orbit_camera("c", [0, 1.0, 0], 4, yaw, 0)
                    e, info = project_one(sl.with_camera(sc, ortho(cam) if lens == "orthographic" else cam), "c")
                    self.assertEqual("r_wrist" in e["figure"].get("hidden", []), hidden, (scale, lens, yaw))
                    self.assertEqual("r_hand" in e["parts"], not hidden, (scale, lens, yaw))
                    self.assertIn("l_hand", e["parts"])
                    if hidden:
                        self.assertEqual(info["hidden_parts"]["f"], {"r_hand": "behind the trunk"})
                    n += 1
        self.assertEqual(n, 8)

    def test_control_the_hand_in_front_is_seen(self):
        sc = fig_scene(pose=IN_FRONT, parts={"r_hand": "rh"}, cams=[sl.orbit_camera("c", [0, 1.0, 0], 4, 0, 0)])
        J = joints(sc, "f")
        self.assertGreater((J["r_wrist"] - J["neck"]) @ hand_facing(J), 0.1)
        e, info = project_one(sc, "c")
        self.assertNotIn("r_wrist", e["figure"].get("hidden", []))
        self.assertIn("r_hand", e["parts"])
        self.assertEqual(info["hidden_parts"], {})

    def test_mirrored_figure_side_parts(self):
        """Mirrored by scale [-1, 1, 1]: its own LEFT is now on -x, so from yaw 90 (+x) its RIGHT cheek shows."""
        parts = {"l_eye": "le", "r_eye": "re"}
        cam = sl.orbit_camera("c", [0, 1.5, 0], 5, 90, 0)
        plain, pinfo = project_one(fig_scene(parts=parts, cams=[cam]), "c")
        mirr, minfo = project_one(fig_scene(parts=parts, scale=[-1, 1, 1], cams=[cam]), "c")
        self.assertEqual(plain["parts"], {"l_eye": "le"})
        self.assertEqual(mirr["parts"], {"r_eye": "re"})
        self.assertEqual(minfo["hidden_parts"], {"f": {"l_eye": "far side of the head"}})


# ---------------------------------------------------------------------------------------------------
# G. foreshortening
# ---------------------------------------------------------------------------------------------------

class G_Foreshortening(unittest.TestCase):

    def test_arm_at_the_camera_against_arm_to_the_side(self):
        for lens in ("gnomonic", "orthographic"):
            cam = sl.orbit_camera("c", [0, 1.4, 0], 5, 0, 0)
            cam = ortho(cam) if lens == "orthographic" else cam
            at, _ = project_one(fig_scene(pose=ARM_AT, cams=[cam]), "c")
            side, _ = project_one(fig_scene(pose=ARM_SIDE, cams=[cam]), "c")
            self.assertLessEqual({"r_upper_arm", "r_forearm"}, set(at["figure"]["foreshortened"]), lens)
            self.assertIs(at["pose_text"], False)
            self.assertNotIn("r_upper_arm", side["figure"].get("foreshortened", []))
            self.assertNotIn("pose_text", side)
            kept, _ = project_one(fig_scene(pose=ARM_AT, cams=[cam], pose_text=True), "c")
            self.assertIs(kept["pose_text"], True)
            asked, _ = project_one(fig_scene(pose=ARM_SIDE, cams=[cam], pose_text=False), "c")
            self.assertIs(asked["pose_text"], False)

    def test_pose_text_false_keeps_the_flat_sentence_out_of_the_prompt(self):
        cam = sl.orbit_camera("c", [0, 1.4, 0], 5, 0, 0)
        e, _ = project_one(fig_scene(pose=ARM_AT, cams=[cam]), "c")
        sentence = sk.pose_sentence(e)
        self.assertTrue(sentence)
        prompt, _ = ml.to_moss_layout({"schema": "crane-element/1", "elements": [e]}, "c", 832, 1216)
        self.assertNotIn(sentence, prompt)
        forced, _ = ml.to_moss_layout({"schema": "crane-element/1", "elements": [dict(e, pose_text=True)]}, "c", 832, 1216)
        self.assertIn(sentence, forced)                    # control: the sentence would be there

    def test_the_half_length_threshold_against_the_true_ratio(self):
        segs = {"r_upper_arm": ("r_shoulder", "r_elbow"), "r_forearm": ("r_elbow", "r_wrist")}
        n, closest = 0, 1.0
        listed_seen = {True: 0, False: 0}
        for lens in ("gnomonic", "orthographic"):
            for pitch in (0, 25):
                for k in range(0, 37):
                    a = math.radians(2.5 * k)
                    d = [-math.cos(a), 0.0, math.sin(a)]        # out to its right side, swinging toward +z
                    cam = sl.orbit_camera("c", [0, 1.3, 0], 4, 0, pitch)
                    cam = ortho(cam) if lens == "orthographic" else cam
                    sc = fig_scene(pose={"r_shoulder": d, "r_elbow": d}, cams=[cam])
                    J = joints(sc, "f")
                    C = hand_camera(cam)
                    e, _ = project_one(sc, "c")
                    fs = e["figure"].get("foreshortened", [])
                    for name, (p, q) in segs.items():
                        P = C.project(np.array([J[p], J[q]]))
                        mag = float(nd.magnification(C, (J[p] + J[q]) / 2))
                        ratio = float(np.linalg.norm(P[0] - P[1]) / (np.linalg.norm(J[q] - J[p]) * mag))
                        if abs(ratio - sp.FORESHORTENED) < FORESHORTEN_BAND:
                            continue
                        closest = min(closest, abs(ratio - sp.FORESHORTENED))
                        self.assertEqual(name in fs, ratio < sp.FORESHORTENED, (lens, pitch, 2.5 * k, name, ratio))
                        listed_seen[ratio < sp.FORESHORTENED] += 1
                        n += 1
        WORST["FORESHORTEN_BAND (closest decided, not a max)"] = closest
        WORST["foreshortening samples decided"] = n
        self.assertGreater(n, 250)
        self.assertGreater(min(listed_seen.values()), 50)       # both sides of the threshold were sampled

    def test_the_torso_toward_the_viewer(self):
        cam = sl.orbit_camera("c", [0, 1.0, 0], 5, 0, 60)             # looking down on a bow from the front
        e, _ = project_one(fig_scene(shape=fp.figure("bow"), cams=[cam]), "c")
        J = joints(fig_scene(shape=fp.figure("bow")), "f")
        hips = (J["l_hip"] + J["r_hip"]) / 2
        C = hand_camera(cam)
        P = C.project(np.array([hips, J["neck"]]))
        ratio = np.linalg.norm(P[0] - P[1]) / (np.linalg.norm(J["neck"] - hips) * float(nd.magnification(C, (hips + J["neck"]) / 2)))
        self.assertEqual("torso" in e["figure"].get("foreshortened", []), ratio < 0.5, ratio)
        self.assertLess(abs(ratio - 0.5), 1.0)


# ---------------------------------------------------------------------------------------------------
# H. pose_words
# ---------------------------------------------------------------------------------------------------

def limb_clauses(text):
    return [c for c in re.split(r"[.;]", text) if re.search(r"\b(arm|leg)\b", c)]


class H_PoseWords(unittest.TestCase):

    def test_empty_for_a_box_and_for_a_regions_view(self):
        sc = sr.scene(3, [sr.node("f", sr.figure()), sr.node("b", sr.box([1, 1, 1]), translate=[2, 0, 0])],
                      [sl.orbit_camera("c", [0, 1, 0], 6, 0, 0)],
                      [sr.regions("rg", [("c", [[0, 0], [832, 0], [832, 1216], [0, 1216]])])])
        self.assertEqual(sl.pose_words(sc, "b", "c"), "")
        self.assertEqual(sl.pose_words(sc, "f", "rg"), "")
        self.assertNotEqual(sl.pose_words(sc, "f", "c"), "")          # control

    def test_an_arm_at_the_viewer(self):
        for lens in ("gnomonic", "orthographic"):
            cam = sl.orbit_camera("c", [0, 1.4, 0], 5, 0, 0)
            cam = ortho(cam) if lens == "orthographic" else cam
            at = limb_clauses(sl.pose_words(fig_scene(pose=ARM_AT, cams=[cam]), "f", "c"))
            side = limb_clauses(sl.pose_words(fig_scene(pose=ARM_SIDE, cams=[cam]), "f", "c"))
            self.assertEqual(len(at), 1, at)
            self.assertIn("toward the viewer", at[0])
            self.assertEqual(len(side), 1, side)
            self.assertNotIn("toward the viewer", side[0])               # control
            self.assertIn("picture's left", side[0])

    def test_the_other_side_swaps_the_pictures_left_and_right(self):
        n = 0
        for pose in (ARM_SIDE, fp.pose("wave"), fp.pose("point"), fp.pose("t_pose")):
            sc = fig_scene(pose=pose, cams=[sl.orbit_camera("c", [0, 1.2, 0], 5, 0, 0),
                                            sl.orbit_camera("d", [0, 1.2, 0], 5, 180, 0)])
            front, back = sl.pose_words(sc, "f", "c"), sl.pose_words(sc, "f", "d")
            self.assertGreater(front.count("picture's left") + front.count("picture's right"), 0)
            self.assertEqual(front.count("picture's left"), back.count("picture's right"), (front, back))
            self.assertEqual(front.count("picture's right"), back.count("picture's left"), (front, back))
            n += 1
        self.assertEqual(n, 4)

    def test_rest_mentions_no_limb(self):
        for yaw in (0, 40, 90, 180):
            words = sl.pose_words(fig_scene(cams=[sl.orbit_camera("c", [0, 1, 0], 5, yaw, 10)]), "f", "c")
            self.assertTrue(words)
            self.assertEqual(limb_clauses(words), [], words)

    def test_the_two_limbs_of_a_pair_never_share_a_name(self):
        """Found by two outside readers of the sentence (structural-3d standalone wrap-up): a running
        figure seen from behind and above had "the leg on the picture's right" twice, because each hip
        was compared with the neck and both lay to its right. Over every named pose, 24 yaws and 3
        pitches the old rule gave a pair one name in 212 of 1,224 views. The sweep here is a subset."""
        def names(words, limb):
            return re.findall(r"the ((?:nearer |farther )?%s(?: on the picture's (?:left|right))?)" % limb, words.lower())
        seen = shared = 0
        for pose in fp.names():
            for yaw in range(0, 360, 45):
                for pitch in (0, 15):
                    sc = fig_scene(shape=fp.figure(pose), cams=[sl.orbit_camera("c", [0, 1, 0], 5, yaw, pitch)])
                    words = sl.pose_words(sc, "f", "c")
                    for limb in ("arm", "leg"):
                        got = names(words, limb)
                        self.assertLessEqual(len(got), 2, words)
                        if len(got) == 2:
                            seen += 1
                            shared += got[0] == got[1]
        self.assertGreater(seen, 100)
        self.assertEqual(shared, 0)
        # the very view: a run, from behind its left shoulder, from above
        sc = fig_scene(shape=fp.figure("run"), cams=[sl.orbit_camera("c", [0, 1, 0], 5, 135, 15)])
        legs = names(sl.pose_words(sc, "f", "c"), "leg")
        self.assertEqual(len(legs), 2)
        self.assertNotEqual(legs[0], legs[1])

    def test_seen_from_the_side_the_limbs_are_nearer_and_farther(self):
        sc = fig_scene(shape=fp.figure("a_pose"), cams=[sl.orbit_camera("c", [0, 1, 0], 5, 90, 0)])
        words = sl.pose_words(sc, "f", "c")
        self.assertIn("the nearer arm", words.lower())
        self.assertIn("the farther arm", words.lower())
        # CONTROL: from the front the same arms are told apart by the picture's sides
        sc = fig_scene(shape=fp.figure("a_pose"), cams=[sl.orbit_camera("c", [0, 1, 0], 5, 0, 0)])
        words = sl.pose_words(sc, "f", "c")
        self.assertIn("picture's left", words)
        self.assertIn("picture's right", words)
        self.assertNotIn("nearer", words)

    def test_sides_are_only_ever_the_pictures(self):
        n = 0
        for pose in ("wave", "point", "walk", "t_pose", "run", "kneel"):
            for yaw in (0, 60, 150, 250):
                sc = fig_scene(shape=fp.figure(pose), cams=[sl.orbit_camera("c", [0, 1, 0], 5, yaw, 10)])
                words = sl.pose_words(sc, "f", "c")
                for m in re.finditer(r"\b(left|right)\b", words):
                    self.assertEqual(words[max(0, m.start() - 10):m.start()], "picture's ", words)
                    n += 1
        self.assertGreater(n, 20)


# ---------------------------------------------------------------------------------------------------
# I. readiness
# ---------------------------------------------------------------------------------------------------

def hand_page(slot_h, parts=None):
    sc = sr.scene(3, [sr.node("f", fp.figure("stand"), caption="A man in a grey coat.", parts=parts or {"r_hand": "A glove."})])
    got = sl.figure_into_slot(sc, "f", [100, 100, 700, 100 + slot_h], PAGE)
    return sl.place(page_with("sky"), got["elements"]), got["elements"][0]


def slot_for_hand(px):
    """The slot height that gives an r_hand box of `px`: the box is skeleton.py's HAND_BOX x head_size, and
    head_size grows linearly with the slot when the height is the slot's tighter side."""
    _, e = hand_page(500)
    return 500.0 * px / (sk.HAND_BOX * e["head_size"])


class I_Readiness(unittest.TestCase):

    def test_same_compiler_byte_for_byte(self):
        page, _ = hand_page(700, {"head": "A cap.", "r_hand": "A glove.", "l_foot": "A boot."})
        r = sl.readiness(page, "A night platform.", 832, 1216)
        prompt, info = ml.to_moss_layout(page, "A night platform.", 832, 1216)
        self.assertTrue(r["ok"])
        self.assertIsNone(r["refusal"])
        self.assertEqual(r["prompt"], prompt)
        self.assertEqual(r["items"], info["items"])
        self.assertEqual(r["prompt_chars"], len(prompt))
        self.assertGreater(r["items"], len(page["elements"]))           # the figure was expanded into parts
        self.assertEqual([f["id"] for f in r["figures"]], ["f"])

    def test_part_box_under_and_over_49_px(self):
        cases = {45.0: True, 30.0: True, 55.0: False, 70.0: False}
        for px, noted in cases.items():
            page, e = hand_page(slot_for_hand(px))
            b = sk.part_box(e, "r_hand")
            got = b[2] - b[0]
            self.assertAlmostEqual(got, px, delta=0.05)                   # the construction did what it says
            self.assertAlmostEqual(got, sk.HAND_BOX * e["head_size"], delta=1e-6)
            r = sl.readiness(page, "c", 832, 1216)
            mine = [n_ for n_ in r["notes"] if "r_hand" in n_]
            self.assertEqual(bool(mine), noted, (px, r["notes"]))
            self.assertEqual("r_hand" in r["figures"][0]["small_parts"], noted)
            self.assertAlmostEqual(r["figures"][0]["parts"]["r_hand"][0], px, delta=0.1)
            if noted:
                self.assertEqual(len(mine), 1)
                self.assertIn(f"{round(px):g}", mine[0])
        # rendering at twice the size doubles every part box: the 45 px hand is then 90 px and unremarked
        page, _ = hand_page(slot_for_hand(45.0))
        r = sl.readiness(page, "c", 1664, 2432)
        self.assertFalse([n_ for n_ in r["notes"] if "r_hand" in n_])
        self.assertAlmostEqual(r["figures"][0]["parts"]["r_hand"][0], 90.0, delta=0.2)

    def test_a_part_box_just_under_49_px_is_named(self):
        """DEFECT: the part sizes are rounded to 0.1 px BEFORE the "< 49 px" test, so a 48.97 px box (under the
        smallest size measured to be followed) is reported as 49.0 and gets no note. Same at the 25 px verdict:
        25.03 px is told "at 25 px a part box was NOT followed".
            sc = sr.scene(3, [sr.node("f", fp.figure("stand"), caption="A man.", parts={"r_hand": "b"})])
            # choose the slot so that sk.part_box(e, "r_hand") is 48.97 px wide
            got = sl.figure_into_slot(sc, "f", [100, 100, 700, 100 + H], (832, 1216))
            sl.readiness(sl.place(None, got["elements"]), "c", 832, 1216)["notes"]     # []"""
        page, e = hand_page(slot_for_hand(48.97))
        b = sk.part_box(e, "r_hand")
        self.assertLess(b[2] - b[0], 49.0)
        r = sl.readiness(page, "c", 832, 1216)
        self.assertTrue([n_ for n_ in r["notes"] if "r_hand" in n_])

    def test_a_refused_page(self):
        bad = page_with("sky")
        bad["elements"].append({"id": "x", "kind": "object", "bbox": [-300, 0, 50, 50], "caption": "A box.",
                                "frame": {"w": 832, "h": 1216, "space": "px"}})
        with self.assertRaises(ValueError) as cm:
            ml.to_moss_layout(bad, "c", 832, 1216)
        r = sl.readiness(bad, "c", 832, 1216)
        self.assertIs(r["ok"], False)
        self.assertEqual(r["refusal"], str(cm.exception))
        self.assertTrue(any(str(cm.exception) in n_ for n_ in r["notes"]))

    def test_a_prompt_over_8000_characters(self):
        long = {"schema": "crane-element/1",
                "elements": [{"id": f"x{i}", "kind": "object", "bbox": [20 * i, 10, 20 * i + 19, 60], "caption": "word " * 60,
                              "frame": {"w": 832, "h": 1216, "space": "px"}} for i in range(30)]}
        r = sl.readiness(long, "c", 832, 1216)
        self.assertGreater(len(ml.to_moss_layout(long, "c", 832, 1216)[0]), 8000)
        self.assertIs(r["ok"], False)
        self.assertIsNone(r["refusal"])
        self.assertTrue(any("8000" in n_ for n_ in r["notes"]), r["notes"])
        long["elements"] = long["elements"][:3]                           # control: a short one
        r = sl.readiness(long, "c", 832, 1216)
        self.assertIs(r["ok"], True)
        self.assertFalse(any("8000" in n_ for n_ in r["notes"]))


# ---------------------------------------------------------------------------------------------------
# J. overlay / sheet
# ---------------------------------------------------------------------------------------------------

class J_Pictures(unittest.TestCase):

    def _page(self, pose):
        sc = sr.scene(3, [sr.node("f", sr.figure(pose=pose), caption="A figure.")])
        got = sl.figure_into_slot(sc, "f", [100, 100, 700, 1100], PAGE)
        return sl.place(None, got["elements"]), got["elements"][0]

    def test_size_path_and_base(self):
        from PIL import Image
        page, _ = self._page(None)
        path = os.path.join(SCRATCH, "overlay.png")
        if os.path.exists(path):
            os.remove(path)
        im = sl.overlay(page, path)
        self.assertEqual(im.size, PAGE)
        with Image.open(path) as saved:
            self.assertEqual(saved.size, PAGE)
        self.assertEqual(sl.overlay(page, scale=0.5).size, (416, 608))
        black = Image.new("RGB", (100, 100), "#000000")              # any size: it is resized to the page
        bpath = os.path.join(SCRATCH, "black.png")
        black.save(bpath)
        for base in (black, bpath):
            im = sl.overlay(page, base=base, dim=0.45, labels=False)
            self.assertEqual(im.size, PAGE)
            px = im.getpixel((5, 5))                                  # far from every box
            self.assertLessEqual(note("TOL_RGB", max(abs(c - 255 * 0.45) for c in px)), TOL_RGB)

    def test_hidden_joint_hollow_seen_joint_filled(self):
        page, e = self._page(BEHIND)
        self.assertIn("r_wrist", e["figure"]["hidden"])
        im = sl.overlay(page, expand=False, labels=False)
        x, y = (int(round(v)) for v in e["keypoints"]["r_wrist"])
        self.assertEqual(im.getpixel((x, y)), (255, 255, 255))              # hollow: white centre
        ring = [im.getpixel((x + dx, y)) for dx in range(2, 8)] + [im.getpixel((x - dx, y)) for dx in range(2, 8)]
        self.assertTrue(any(max(p) < 128 for p in ring))                    # but drawn: a dark ring round it
        lx, ly = (int(round(v)) for v in e["keypoints"]["l_wrist"])
        self.assertLess(max(im.getpixel((lx, ly))), 128)                    # a seen joint: filled
        # control: the hand in front is seen, so the same joint is filled
        page2, e2 = self._page(IN_FRONT)
        im2 = sl.overlay(page2, expand=False, labels=False)
        x2, y2 = (int(round(v)) for v in e2["keypoints"]["r_wrist"])
        self.assertLess(max(im2.getpixel((x2, y2))), 128)

    def test_sheet(self):
        from PIL import Image
        tiles = [Image.new("RGB", (100, 80), "#ff0000"), Image.new("RGB", (50, 40), "#00ff00"),
                 Image.new("RGB", (100, 80), "#0000ff")]
        path = os.path.join(SCRATCH, "sheet.png")
        out = sl.sheet(tiles, path, cols=2, labels=["a", "b", "c"])
        with Image.open(path) as saved:
            self.assertEqual(saved.size, out.size)
        self.assertGreaterEqual(out.size[0], 200)
        self.assertGreaterEqual(out.size[1], 160)
        px = np.asarray(out.convert("RGB")).reshape(-1, 3)
        counts = {c: int(np.all(px == c, axis=1).sum()) for c in ((255, 0, 0), (0, 255, 0), (0, 0, 255))}
        self.assertEqual(set(counts.values()), {8000})                     # every tile at the first tile's size
        tp = os.path.join(SCRATCH, "tile.png")
        tiles[1].save(tp)
        self.assertEqual(sl.sheet([tp]).size[0] >= 50, True)                # paths are read too
        with self.assertRaises(ValueError):
            sl.sheet([])


# ---------------------------------------------------------------------------------------------------
# K. the module docstring's example
# ---------------------------------------------------------------------------------------------------

def docstring_example():
    lines = sl.__doc__.split("\n")
    start = next(i for i, l in enumerate(lines) if l.strip().startswith("from structural3d import"))
    end = next(i for i, l in enumerate(lines) if l.strip().startswith("sl.overlay("))
    return "\n".join(l[4:] for l in lines[start:end + 1])


class K_DocExample(unittest.TestCase):

    def _run(self, code):
        code = re.sub(r'sys\.path\.insert\(0, "[^"]*"\)', lambda _m: "sys.path.insert(0, %r)" % os.path.join(ROOT, "priv", "geometry"), code)
        code = code.replace('"plan.png"', repr(os.path.join(SCRATCH, "plan.png")))
        ns = {}
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()) as out:
            exec(compile(code, "<scene_layout docstring>", "exec"), ns)
        return ns, out.getvalue()

    def test_example_runs_with_page_defined(self):
        code = docstring_example()
        self.assertEqual(code.count("sl."), 5)
        code = code.replace("page = sl.place(page,", "page = None\npage = sl.place(page,")
        ns, out = self._run(code)
        self.assertTrue(ns["report"]["ok"])
        self.assertEqual(ns["report"]["notes"], [])
        self.assertTrue(os.path.exists(os.path.join(SCRATCH, "plan.png")))
        self.assertIn("guard", out)
        # "seen from 40 degrees round to his own left": his left cheek is toward the viewer
        self.assertGreater(ns["got"]["elements"][0]["figure"]["head_turn_deg"], 30)
        self.assertLessEqual(max(0.0, outside(ns["got"]["elements"][0]["bbox"], [420, 300, 760, 1100])), TOL_SLOT_PX)

    def test_example_runs_as_written(self):
        """DOCSTRING DEFECT: the module docstring's example uses `page` before it is defined
        (`page = sl.place(page, got["elements"])` with no page above it): run as written it is a NameError.
        `sl.place(None, ...)` (documented: "None for a new one") is what it means."""
        self._run(docstring_example())


if __name__ == "__main__":
    unittest.main(verbosity=1)
