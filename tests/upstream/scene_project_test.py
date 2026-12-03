"""Tests for priv/geometry/scene_project.py: a crane-scene/1 record + one of its views -> a crane-element/1
record. Run as `python3 -I test/python/scene_project_test.py` from the worktree root.

Every geometric expectation is computed WITHOUT scene_project: the textbook pinhole K [R | -R c] built
here from a scene's own numbers, the dual quadric of an ellipsoid, and the scene_nd kernel used as an
independent calculator (an nd.Camera / nd.Composite built by hand from the same numbers). Every check
that can be vacuous asserts its sample count, and each property that can go red has a CONTROL that
must. A real miss of scene_project.py is pinned as an expectedFailure whose docstring is the minimal
reproduction, so it runs on every run and turns into an "unexpected success" when it is fixed.
"""
import copy
import importlib.util
import json
import math
import os
import re
import sys
import unittest
import xml.etree.ElementTree as ET
from collections import Counter

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "src"))
from structural3d import scene_record as sr  # noqa: E402
from structural3d import scene_project as sp  # noqa: E402
from structural3d import scene_nd as nd  # noqa: E402
from structural3d import page_record as pr  # noqa: E402
from structural3d import skeleton as sk  # noqa: E402
from structural3d import moss_layout as ml  # noqa: E402

FIXTURES = os.path.join(ROOT, "tests", "fixtures", "scene_1125")
with open(os.path.join(FIXTURES, "valid.json")) as _fh:
    VALID = json.load(_fh)["scenes"]
BY_NAME = {s["name"]: s["scene"] for s in VALID}

# ---------------------------------------------------------------------------------------------------
# Named tolerances. Each carries the worst value measured when it was set (Python 3.12.3 /
# numpy 2.5.4); none was loosened to make a test pass.
# ---------------------------------------------------------------------------------------------------
#: a bbox edge against the textbook pinhole: the record rounds to 3 decimals (<= 5e-4). Worst measured 4.98e-4.
TOL_BOX_PX = 1e-3
#: polygon area against the hull of the hand-projected corners, relative. Worst measured 6.3e-6.
TOL_AREA_REL = 1e-4
#: an ellipsoid's bbox against the exact outline conic (the module samples the rim at 96 points). Worst 0.064 px.
TOL_CONIC_PX = 0.5
#: world geometry moved by a parent translation, absolute. Worst measured 1.1e-16.
TOL_WORLD = 1e-12
#: head_size against 0.13 * stature * magnification (the record rounds to 3 decimals). Worst measured 2.3e-4.
TOL_HEAD_PX = 1e-3
#: a rig bone's length / stature against the rest pose, across poses. Worst measured 1.7e-16.
TOL_BONE = 1e-9
#: J against surface_map(at="centre") and against central differences, relative to max |J|. Worst 3.6e-9.
TOL_J_REL = 1e-5
#: central-difference step in (u, v) units for the hand Jacobian
FD_STEP = 1e-5
#: a vanishing point against nd.Camera.vanishing (the module rounds to 3 decimals). Worst measured 4.4e-4.
TOL_VP_PX = 1e-3
#: "boxes differ": the smallest bbox change a control counts as a real change, px. Smallest change seen 2.2 px.
DIFFERS_PX = 1.0
#: the gap a foreshortened figure's 2D head estimate must show against the 3D one. Measured 67 % leaning (upright control: 4.6 %).
HEAD_GAP = 0.10

#: the worst value each tolerance met on this run; printed by `SCENE_PROJECT_WORST=1 python3 -I ...`
WORST = {}


def note(name, value):
    WORST[name] = max(WORST.get(name, 0.0), float(value))
    return float(value)


def tearDownModule():
    if os.environ.get("SCENE_PROJECT_WORST"):
        for k in sorted(WORST):
            print(f"worst {k}: {WORST[k]:.3g}", file=sys.stderr)


LEFT_RGB = tuple(int(sp._LEFT[i:i + 2], 16) for i in (1, 3, 5))       # a figure's own left, as scene_project draws it
RIGHT_RGB = tuple(int(sp._RIGHT[i:i + 2], 16) for i in (1, 3, 5))


# ---------------------------------------------------------------------------------------------------
# independent calculators
# ---------------------------------------------------------------------------------------------------

def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def cam_record(sc, cid):
    return next(c for c in sc["cameras"] if c["id"] == cid)


def textbook_P(cam, scene_up=(0.0, 1.0, 0.0)):
    """The 3 x 4 pinhole P = K [R | -R c] from a record camera's eye / target / up and f or fov,
    built from scratch: rows right, down, forward (x right, y down: crane-element/1 px)."""
    eye = np.asarray(cam["pose"]["eye"], dtype=float)
    fwd = unit(np.asarray(cam["pose"]["target"], dtype=float) - eye)
    up = np.asarray(cam["pose"].get("up", scene_up), dtype=float)
    right = unit(np.cross(fwd, up))
    down = np.cross(fwd, right)
    R = np.array([right, down, fwd])
    w, h = cam["image"]["w"], cam["image"]["h"]
    f = cam["f"] if cam.get("f") is not None else (w / 2.0) / math.tan(math.radians(cam["fov"]) / 2.0)
    cx, cy = cam.get("center") or (w / 2.0, h / 2.0)
    K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])
    return K @ np.hstack([R, (-R @ eye)[:, None]])


def pinhole(P, X):
    X = np.atleast_2d(np.asarray(X, dtype=float))
    x = np.hstack([X, np.ones((len(X), 1))]) @ P.T
    return x[:, :2] / x[:, 2:3]


def hand_camera(sc, cid):
    """The same camera through the kernel, built by hand from the record's numbers."""
    c = cam_record(sc, cid)
    kw = {"lens": c.get("lens", "gnomonic"), "id": cid}
    if c.get("image"):
        kw["size"] = (c["image"]["w"], c["image"]["h"])
    if c.get("fov") is not None:
        kw["fov"] = c["fov"]
    if c.get("f") is not None:
        kw["f"] = c["f"]
    if c.get("center") is not None:
        kw["center"] = c["center"]
    up = [1.0 if i == 1 else 0.0 for i in range(len(c["pose"]["eye"]))]          # the scene's default up: axis 1
    return nd.Camera.look_at(c["pose"]["eye"], c["pose"]["target"], up=c["pose"].get("up", up), **kw)


def yaw_matrix(deg):
    """The record's euler yaw by hand: z turns toward x."""
    a = math.radians(deg)
    return np.array([[math.cos(a), 0.0, math.sin(a)], [0.0, 1.0, 0.0], [-math.sin(a), 0.0, math.cos(a)]])


def hull_area(P):
    """Convex hull area of 2D points (monotone chain + shoelace), written here."""
    pts = sorted(set(map(tuple, np.asarray(P, dtype=float).tolist())))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    h = lower[:-1] + upper[:-1]
    return shoelace(h)


def shoelace(poly):
    poly = np.asarray(poly, dtype=float)
    x, y = poly[:, 0], poly[:, 1]
    return abs(float(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))) / 2.0


def conic_bounds(P, A, t):
    """[x0, y0, x1, y1] of the outline of the ellipsoid X = A s + t (|s| = 1) under P: the dual quadric
    Q* = H diag(1, 1, 1, -1) H^T, its image conic C* = P Q* P^T, and the tangent lines x = a, y = b."""
    H = np.eye(4)
    H[:3, :3], H[:3, 3] = A, t
    C = P @ (H @ np.diag([1.0, 1.0, 1.0, -1.0]) @ H.T) @ P.T
    xs = np.roots([C[2, 2], -2.0 * C[0, 2], C[0, 0]])
    ys = np.roots([C[2, 2], -2.0 * C[1, 2], C[1, 1]])
    return [float(min(xs.real)), float(min(ys.real)), float(max(xs.real)), float(max(ys.real))]


def max_abs(a, b):
    return float(np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))


def plain_json_types(obj, path="$"):
    """Paths whose value is not a plain JSON type (a numpy scalar is a float SUBCLASS that json.dumps
    accepts and loads back equal, so a round trip alone cannot see it)."""
    bad = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if type(k) is not str:
                bad.append(f"{path} key {k!r}")
            bad += plain_json_types(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad += plain_json_types(v, f"{path}[{i}]")
    elif type(obj) not in (str, int, float, bool, type(None)):
        bad.append(f"{path}: {type(obj).__name__}")
    return bad


def picture_dim(sc, cam):
    lens = cam.get("lens", "gnomonic")
    name = lens.get("type") if isinstance(lens, dict) else lens
    if name in ("orthographic", "parallel", "oblique") and isinstance(lens, dict) and "k" in lens:
        return lens["k"]
    return cam.get("dim", sc["dim"]) - 1


def expected_frame(sc, vid):
    """(projects?, frame or None), straight from the fixture: the view's final camera, its picture
    dimension, the dimension it starts in, and the image the frame names."""
    cams = {c["id"]: c for c in sc["cameras"]}
    views = {v["id"]: v for v in sc.get("views", [])}

    def first_last(i):
        if i in cams:
            return cams[i], cams[i]
        v = views[i]
        if v["type"] == "chain":
            return first_last(v["cameras"][0])[0], first_last(v["cameras"][-1])[1]
        if v["type"] == "composite":
            return first_last(v["master"])
        return first_last(v["regions"][0]["camera"])

    first, last = first_last(vid)
    ok = picture_dim(sc, last) == 2 and first.get("dim", sc["dim"]) == sc["dim"]
    if not ok:
        return False, None
    name = last["image"].get("name") or f"scene:{sc.get('id') or 'scene'}:{vid}"
    return True, {"image": name, "w": last["image"]["w"], "h": last["image"]["h"], "space": "px"}


def project_all():
    out, refused = [], []
    for s in VALID:
        for vid in sr.view_ids(s["scene"]):
            try:
                rec, info = sp.project(s["scene"], vid)
            except ValueError as e:
                refused.append((s["name"], vid, str(e)))
                continue
            out.append((s["name"], vid, rec, info))
    return out, refused


PROJECTED, REFUSED = project_all()


def one(rec, eid):
    return next(e for e in rec["elements"] if e["id"] == eid)


def shaped(sc):
    return [n["id"] for n in sc["nodes"] if n.get("shape")]


# ---------------------------------------------------------------------------------------------------
# A. every fixture, every view
# ---------------------------------------------------------------------------------------------------

class A_EveryView(unittest.TestCase):

    def test_which_views_project_is_exactly_what_the_fixture_says(self):
        want_ok, want_refused = set(), set()
        for s in VALID:
            for vid in sr.view_ids(s["scene"]):
                (want_ok if expected_frame(s["scene"], vid)[0] else want_refused).add((s["name"], vid))
        got_ok = {(n, v) for n, v, _, _ in PROJECTED}
        got_refused = {(n, v) for n, v, _ in REFUSED}
        self.assertEqual(got_ok, want_ok)
        self.assertEqual(got_refused, want_refused)
        # pinned counts, so a change in either direction (or in the fixture) is seen
        self.assertEqual(len(got_ok), 49)
        self.assertEqual(len(got_refused), 3)
        self.assertEqual(sum(len(r["elements"]) for _, _, r, _ in PROJECTED), 117)

    def test_a_refusal_says_why(self):
        msgs = {(n, v): m for n, v, m in REFUSED}
        self.assertIn("1-dimensional picture", msgs[("flat_2d", "eye")])
        self.assertIn("3-dimensional picture", msgs[("tesseract_4d", "c4")])
        # the 3D camera of a 4D scene: refused, but by the kernel's message, not by project() itself
        self.assertIn("looks at 3-space", msgs[("tesseract_4d", "c3")])
        self.assertIn("chain", msgs[("tesseract_4d", "c3")])

    def test_every_record_is_a_valid_page_record(self):
        for name, vid, rec, info in PROJECTED:
            with self.subTest(scene=name, view=vid):
                self.assertEqual(pr.validate(rec), [])
                self.assertEqual(rec["schema"], "crane-element/1")
                self.assertEqual(info["count"], len(rec["elements"]))

    def test_records_are_plain_json(self):
        for name, vid, rec, _ in PROJECTED:
            with self.subTest(scene=name, view=vid):
                self.assertEqual(plain_json_types(rec), [])
                self.assertEqual(json.loads(json.dumps(rec)), rec)

    def test_control_the_plain_json_check_sees_a_numpy_scalar(self):
        rec = copy.deepcopy(PROJECTED[0][2])
        rec["elements"][0]["depth"] = np.float64(rec["elements"][0]["depth"])
        self.assertEqual(json.loads(json.dumps(rec)), rec)          # the round trip alone cannot see it
        self.assertEqual(len(plain_json_types(rec)), 1)

    def test_paint_order_and_z(self):
        checked = 0
        for name, vid, rec, info in PROJECTED:
            els = rec["elements"]
            with self.subTest(scene=name, view=vid):
                self.assertEqual([e["z"] for e in els], list(range(len(els))))
                self.assertEqual(info["order"], [e["id"] for e in els])
                explicit = isinstance(next((v for v in BY_NAME[name].get("views", []) if v["id"] == vid),
                                           {}).get("order"), list)
                if not explicit:
                    far = [e["depth_far"] for e in els]
                    self.assertEqual(far, sorted(far, reverse=True))
                    checked += 1
        self.assertEqual(checked, 48)

    def test_every_element_says_where_it_came_from(self):
        n = 0
        for name, vid, rec, _ in PROJECTED:
            sc = BY_NAME[name]
            _, frame = expected_frame(sc, vid)
            for e in rec["elements"]:
                with self.subTest(scene=name, view=vid, el=e["id"]):
                    n += 1
                    node = next(x for x in sc["nodes"] if x["id"] == e["pose"]["node"])
                    self.assertEqual(e["entity"], node.get("entity") or node["id"])
                    self.assertEqual(set(e["pose"]) - {"region"}, {"scene", "node", "view", "camera"})
                    self.assertEqual(e["pose"]["scene"], sc.get("id"))
                    self.assertEqual(e["pose"]["view"], vid)
                    self.assertIsInstance(e["pose"]["camera"], str)
                    self.assertIsInstance(e["depth"], float)
                    self.assertEqual(e["shape"], node["shape"]["type"])
                    self.assertEqual(e["evidence"]["grade"], "derived")
                    self.assertEqual(e["frame"], frame)
                    if isinstance(node.get("caption"), str):
                        self.assertEqual(e["caption"], node["caption"])
        self.assertEqual(n, 117)

    def test_boxes_lie_in_the_frame_and_polygons_in_their_box(self):
        boxes = polys = 0
        for name, vid, rec, _ in PROJECTED:
            for e in rec["elements"]:
                W, H = e["frame"]["w"], e["frame"]["h"]
                x0, y0, x1, y1 = e["bbox"]
                with self.subTest(scene=name, view=vid, el=e["id"]):
                    self.assertTrue(0 <= x0 <= x1 <= W and 0 <= y0 <= y1 <= H, e["bbox"])
                    self.assertGreater(x1 - x0, 0)
                    self.assertGreater(y1 - y0, 0)
                    boxes += 1
                    if "polygon" in e:
                        polys += 1
                        P = np.asarray(e["polygon"])
                        self.assertGreaterEqual(len(P), 3)
                        self.assertTrue(np.all((P[:, 0] >= x0) & (P[:, 0] <= x1) & (P[:, 1] >= y0) & (P[:, 1] <= y1)))
        self.assertEqual(boxes, 117)
        self.assertGreater(polys, 60)

    def test_every_shaped_node_is_accounted_for(self):
        n = 0
        for name, vid, rec, info in PROJECTED:
            sc = BY_NAME[name]
            drawn = Counter(e["pose"]["node"] for e in rec["elements"])
            lists = Counter(info["unseen"] + info["outside"])
            with self.subTest(scene=name, view=vid):
                if info["kind"] != "regions":
                    self.assertEqual(drawn + lists, Counter(shaped(sc)))
                else:
                    # a regions view: a node is drawn by one or more cameras, or listed once, never both
                    k = len(next(v for v in sc["views"] if v["id"] == vid)["regions"])
                    for nid in shaped(sc):
                        self.assertEqual((drawn[nid] > 0) + lists[nid], 1, nid)
                        self.assertLessEqual(drawn[nid], k)
                n += len(shaped(sc))
        self.assertGreater(n, 100)

    def test_control_accounting_goes_red_when_a_node_is_dropped(self):
        name, vid, rec, info = next(p for p in PROJECTED if p[0] == "room" and p[1] == "outside")
        drawn = Counter(e["pose"]["node"] for e in rec["elements"][1:])
        self.assertNotEqual(drawn + Counter(info["unseen"] + info["outside"]), Counter(shaped(BY_NAME[name])))

    def test_projecting_twice_gives_the_same_json(self):
        for name in ("room", "composite_two_groups", "regions_halves", "rig_directions", "lens_central_tour"):
            sc = BY_NAME[name]
            for vid in sr.view_ids(sc):
                a = sp.project(copy.deepcopy(sc), vid)
                b = sp.project(copy.deepcopy(sc), vid)
                self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))

    def test_project_does_not_modify_the_scene(self):
        for name in ("room", "composite_two_groups", "regions_halves"):
            sc = copy.deepcopy(BY_NAME[name])
            for vid in sr.view_ids(sc):
                sp.project(sc, vid)
            self.assertEqual(sc, BY_NAME[name])


# ---------------------------------------------------------------------------------------------------
# B. the three consumers
# ---------------------------------------------------------------------------------------------------

class B_Consumers(unittest.TestCase):

    def test_skeleton_elements_have_no_problems(self):
        n = 0
        for name, vid, rec, _ in PROJECTED:
            for e in rec["elements"]:
                if e["kind"] == "skeleton":
                    n += 1
                    with self.subTest(scene=name, view=vid, el=e["id"]):
                        self.assertEqual(sk.problems(e), [])
        self.assertEqual(n, 7)

    def test_control_a_joint_off_the_frame_is_a_problem(self):
        e = copy.deepcopy(one(dict(PROJECTED_BY[("rig_standing", "main")][0]), "walker"))
        e["keypoints"]["l_wrist"] = [-50.0, 600.0]
        self.assertEqual(len(sk.problems(e)), 1)

    def test_every_record_compiles_to_a_moss_layout(self):
        n = with_skeleton = 0
        for name, vid, rec, _ in PROJECTED:
            f = rec["elements"][0]["frame"]
            W, H = int(f["w"]) // 16 * 16, int(f["h"]) // 16 * 16
            with self.subTest(scene=name, view=vid):
                prompt, info = ml.to_moss_layout(rec, "a scene", W, H)
                n += 1
                self.assertEqual(len(json.loads(prompt)["items"]), info["items"])
                skel = [e["id"] for e in rec["elements"] if e["kind"] == "skeleton"]
                self.assertEqual([s["id"] for s in info["skeletons"]], skel)
                with_skeleton += bool(skel)
        self.assertEqual(n, 49)
        self.assertEqual(with_skeleton, 7)

    def test_the_standing_rig_from_the_front_has_no_warnings(self):
        e = one(PROJECTED_BY[("rig_standing", "main")][0], "walker")
        self.assertEqual(e["kind"], "skeleton")
        self.assertEqual(sk.warnings(e), [])
        # control: the same element judged by the 2D head estimate, halved, is warned about
        bad = dict(e, head_size=e["head_size"] / 2.0)
        self.assertGreater(len(sk.warnings(bad)), 0)


PROJECTED_BY = {(n, v): (r, i) for n, v, r, i in PROJECTED}


# ---------------------------------------------------------------------------------------------------
# C. geometry against numbers computed without scene_project
# ---------------------------------------------------------------------------------------------------

def crate_corners(size=(1.0, 0.8, 1.2), yaw=0.0, t=(0.6, 0.0, -0.5), base=True):
    hx, hy, hz = (s / 2.0 for s in size)
    ys = (0.0, 2 * hy) if base else (-hy, hy)
    local = np.array([[x, y, z] for x in (-hx, hx) for y in ys for z in (-hz, hz)])
    return local @ yaw_matrix(yaw).T + np.asarray(t)


class C_Geometry(unittest.TestCase):

    def test_box_under_a_pinhole_is_the_textbook_projection(self):
        cases = [("box_crate", "main", "crate", 30.0), ("rotation_matrix", "front", "crate", 90.0),
                 ("box_face_surface", "front", "crate", 0.0), ("shared_entity", "front", None, None)]
        n = 0
        for name, vid, nid, yaw in cases:
            sc = BY_NAME[name]
            P = textbook_P(cam_record(sc, vid))
            rec, _ = PROJECTED_BY[(name, vid)]
            if nid is None:                   # two dogs, plain boxes on the ground
                targets = [("dog_before", crate_corners((0.8, 0.6, 0.3), 0.0, (-1.2, 0, 0))),
                           ("dog_after", crate_corners((0.8, 0.6, 0.3), 0.0, (1.2, 0, 0)))]
            else:
                targets = [(nid, crate_corners(yaw=yaw))]
            for eid, X in targets:
                q = pinhole(P, X)
                e = one(rec, eid)
                want = [q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()]
                note("TOL_BOX_PX", max_abs(e["bbox"], want))
                self.assertLessEqual(max_abs(e["bbox"], want), TOL_BOX_PX, (name, eid))
                a = hull_area(q)
                rel = abs(shoelace(e["polygon"]) - a) / a
                note("TOL_AREA_REL", rel)
                self.assertLessEqual(rel, TOL_AREA_REL, (name, eid))
                n += 1
        self.assertEqual(n, 5)

    def test_control_the_textbook_check_sees_a_wrong_turn(self):
        sc = BY_NAME["box_crate"]
        q = pinhole(textbook_P(cam_record(sc, "main")), crate_corners(yaw=-30.0))
        e = one(PROJECTED_BY[("box_crate", "main")][0], "crate")
        self.assertGreater(max_abs(e["bbox"], [q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()]), DIFFERS_PX)

    def test_ellipsoid_bbox_is_the_outline_conic(self):
        cases = [("ellipsoid_lonlat", "main", "globe", np.diag([1.2, 1.0, 1.2]), [0, 1.0, 0]),
                 ("capsule_post", "main", "ball", np.diag([0.4, 0.4, 0.4]), [-1.0, 0.4, 0.6])]
        # one of our own: turned and stretched, so A is not diagonal
        sc = sr.scene(3, [sr.node("egg", sr.ellipsoid([0.9, 0.5, 0.3]), translate=[0.3, 1.0, -0.4],
                                  rotate=sr.euler(yaw=35, pitch=20, roll=10))],
                      [sr.camera("c", [1.5, 2.0, 6.0], [0, 0.9, 0], fov=45, w=832, h=1216)])
        Rr = nd.rot_euler(35, 20, 10)
        n = 0
        for name, vid, nid, A, t in cases + [(sc, "c", "egg", Rr @ np.diag([0.9, 0.5, 0.3]), [0.3, 1.0, -0.4])]:
            s = BY_NAME[name] if isinstance(name, str) else name
            rec, _ = sp.project(s, vid)
            e = one(rec, nid)
            want = conic_bounds(textbook_P(cam_record(s, vid)), A, np.asarray(t, dtype=float))
            note("TOL_CONIC_PX", max_abs(e["bbox"], want))
            self.assertLessEqual(max_abs(e["bbox"], want), TOL_CONIC_PX, nid)
            n += 1
        self.assertEqual(n, 3)

    def test_control_the_conic_check_sees_a_lost_anchor(self):
        s = BY_NAME["ellipsoid_lonlat"]
        e = one(PROJECTED_BY[("ellipsoid_lonlat", "main")][0], "globe")
        wrong = conic_bounds(textbook_P(cam_record(s, "main")), np.diag([1.2, 1.0, 1.2]), np.zeros(3))
        self.assertGreater(max_abs(e["bbox"], wrong), 10 * TOL_CONIC_PX)

    def _level(self, anchor):
        sc = sr.scene(3, [sr.node("crate", sr.box([1.0, 0.8, 1.2], anchor=anchor), translate=[0.4, 0, -0.5],
                                  rotate=sr.euler(yaw=25))],
                      [sr.camera("level", [0, 0, 8], [0, 0, 0], fov=40, w=832, h=1216)])
        return sc, one(sp.project(sc, "level")[0], "crate")

    def test_a_base_anchored_box_stands_on_its_origin(self):
        sc, e = self._level("base")
        # a camera level with the ground sees the ground plane as the horizon, y = h / 2
        self.assertLessEqual(abs(e["bbox"][3] - 608.0), TOL_BOX_PX)
        self.assertEqual(float(sp.evaluate(sc).geom["crate"]["points"][:, 1].min()), 0.0)

    def test_control_a_centre_anchored_box_reaches_below_the_ground(self):
        sc, e = self._level("centre")
        self.assertGreater(e["bbox"][3], 608.0 + 10)
        self.assertLess(float(sp.evaluate(sc).geom["crate"]["points"][:, 1].min()), -0.39)

    def test_a_child_moves_with_its_parent(self):
        sc = copy.deepcopy(BY_NAME["nested_three_deep"])
        d = np.array([0.3, -0.2, 0.5])
        before = sp.evaluate(sc)
        next(n for n in sc["nodes"] if n["id"] == "table")["transform"] = {"translate": d.tolist()}
        after = sp.evaluate(sc)
        moved = sr.subtree(sc, "table")
        self.assertEqual(moved, ["table", "tray", "cup", "spoon"])
        worst = 0.0
        for nid in moved:
            g0, g1 = before.geom[nid], after.geom[nid]
            for a, b in [(g0["points"], g1["points"]), (g0["anchor"], g1["anchor"])] + list(zip(g0["loops"], g1["loops"])):
                if len(a):
                    worst = max(worst, note("TOL_WORLD", max_abs(np.asarray(b) - d, a)))
        self.assertLessEqual(worst, TOL_WORLD)
        # control: a node outside the subtree stays where it was
        self.assertEqual(max_abs(after.geom["plate"]["anchor"], before.geom["plate"]["anchor"]), 0.0)
        self.assertGreater(max_abs(after.geom["cup"]["anchor"], before.geom["cup"]["anchor"]), 0.4)


# ---------------------------------------------------------------------------------------------------
# D. turning things: a figure
# ---------------------------------------------------------------------------------------------------

EYE = [0.5, 1.0, 6.0]


def figure_scene(yaw=0.0, scale=None, pose=None, stature=1.75, eye=EYE, target=(0, 0.9, 0)):
    return sr.scene(3, [sr.node("f", sr.figure(stature=stature, pose=pose), rotate=sr.euler(yaw=yaw), scale=scale,
                                caption="A figure.")],
                    [sr.camera("c", eye, list(target), fov=40, w=832, h=1216)])


def rig_bone_ratios(sc, nid):
    g = sp.evaluate(sc).geom[nid]
    idx = {k: i for i, k in enumerate(g["names"])}
    return np.array([np.linalg.norm(g["points"][idx[a]] - g["points"][idx[b]]) for a, b in g["bones"]]) / g["stature"]


class D_Figures(unittest.TestCase):

    def test_facing_and_left_through_a_full_turn(self):
        seen, told, untold = [], 0, 0
        for k in range(8):
            yaw = 45.0 * k
            rec, _ = sp.project(figure_scene(yaw), "c")
            e = one(rec, "f")
            # by hand: the figure faces its own +z, turned by the yaw; the eye is at EYE, the pelvis at 0.53 h
            to_eye = unit(np.asarray(EYE) - np.array([0.0, 0.53 * 1.75, 0.0]))
            c = float(yaw_matrix(yaw) @ np.array([0.0, 0.0, 1.0]) @ to_eye)
            want = "toward the viewer" if c > 0.5 else ("away from the viewer" if c < -0.5 else "side-on")
            self.assertEqual(e["figure"]["facing"], want, yaw)
            dx = e["keypoints"]["l_shoulder"][0] - e["keypoints"]["r_shoulder"][0]
            # seen from the side the shoulders are one behind the other and the figure has
            # no left side of the picture; left_is is given only while they are drawn at least sp.SIDE_TOLD of
            # their real distance apart. By hand: the shoulder line is the figure's x axis, turned by the yaw.
            across = abs(float(yaw_matrix(yaw) @ np.array([1.0, 0.0, 0.0]) @ unit(np.cross([0.0, 1.0, 0.0], to_eye))))
            if across >= sp.SIDE_TOLD + 0.05:
                self.assertEqual(e["figure"]["left_is"], "picture right" if dx > 0 else "picture left", yaw)
                told += 1
            elif across <= sp.SIDE_TOLD - 0.05:
                self.assertNotIn("left_is", e["figure"], yaw)
                untold += 1
            seen.append(e["figure"]["facing"])
        self.assertEqual(seen[0], "toward the viewer")
        self.assertEqual(seen[4], "away from the viewer")
        self.assertEqual((seen[2], seen[6]), ("side-on", "side-on"))
        self.assertEqual(len(seen), 8)
        self.assertGreaterEqual(told, 4)          # the front, the back and the three-quarter views say a side
        self.assertGreaterEqual(untold, 1)        # and a view from the side does not (the control for the rule above)

    def test_a_mirrored_figure_has_its_left_on_the_other_side(self):
        plain = one(sp.project(figure_scene(), "c")[0], "f")
        mirrored = one(sp.project(figure_scene(scale=[-1, 1, 1]), "c")[0], "f")
        self.assertEqual(plain["figure"]["left_is"], "picture right")
        self.assertEqual(mirrored["figure"]["left_is"], "picture left")

    def test_a_mirrored_figure_still_faces_the_viewer(self):
        """Found by this file on its first run, and fixed: the chest direction was
        cross(left, up), which assumes a right-handed body. A figure mirrored by scale [-1, 1, 1] keeps its
        nose and chest toward +z (the camera) and was reported "away from the viewer":
            sc = sr.scene(3, [sr.node("f", sr.figure(), scale=[-1, 1, 1])],
                          [sr.camera("c", [0.5, 1, 6], [0, 0.9, 0], fov=40, w=832, h=1216)])
            sp.project(sc, "c")[0]["elements"][0]["figure"]["facing"]   # 'away from the viewer'"""
        mirrored = one(sp.project(figure_scene(scale=[-1, 1, 1]), "c")[0], "f")
        g = sp.evaluate(figure_scene(scale=[-1, 1, 1])).geom["f"]
        self.assertGreater(g["points"][g["names"].index("nose")][2], 0)     # the nose is still toward the camera
        self.assertEqual(mirrored["figure"]["facing"], "toward the viewer")

    def _head(self, pose):
        sc = figure_scene(pose=pose, eye=[0.3, 1.0, 4.0])
        e = one(sp.project(sc, "c")[0], "f")
        g = sp.evaluate(sc).geom["f"]
        nose = g["points"][g["names"].index("nose")]
        want = 0.13 * 1.75 * nd.magnification(hand_camera(sc, "c"), nose)
        kp = e["keypoints"]
        est2d = 1.4 * math.hypot(kp["nose"][0] - kp["neck"][0], kp["nose"][1] - kp["neck"][1])
        return e, want, est2d

    def test_head_size_is_the_real_head(self):
        e, want, est2d = self._head({"torso": [0, 0.3, 1]})
        self.assertEqual(e["kind"], "skeleton")
        self.assertLessEqual(note("TOL_HEAD_PX", abs(e["head_size"] - want)), TOL_HEAD_PX)
        self.assertGreater(note("HEAD_GAP leaning", abs(est2d - want) / want), HEAD_GAP)       # the foreshortened 2D estimate is far off
        self.assertEqual(sk.head_size(e), e["head_size"])             # and skeleton.py reads the member

    def test_control_upright_the_two_head_estimates_agree(self):
        e, want, est2d = self._head(None)
        self.assertLessEqual(note("TOL_HEAD_PX", abs(e["head_size"] - want)), TOL_HEAD_PX)
        self.assertLess(note("HEAD_GAP upright", abs(est2d - want) / want), HEAD_GAP)

    def test_bone_lengths_do_not_change_with_pose(self):
        rest = rig_bone_ratios(figure_scene(), "f")
        scenes = [figure_scene(45.0 * k) for k in range(8)]
        scenes += [figure_scene(pose={"torso": [0, 0.3, 1]}), figure_scene(scale=[-1, 1, 1])]
        posed = copy.deepcopy(BY_NAME["rig_posed"])
        directed = copy.deepcopy(BY_NAME["rig_directions"])
        worst = 0.0
        for sc, nid in [(s, "f") for s in scenes] + [(posed, "waver"), (directed, "signaller")]:
            r = rig_bone_ratios(sc, nid)
            self.assertEqual(len(r), 17)
            worst = max(worst, note("TOL_BONE", max_abs(r, rest)))
        self.assertLessEqual(worst, TOL_BONE)
        # control: a uniform scale does change world bone lengths (stature stays the record's)
        self.assertGreater(max_abs(rig_bone_ratios(figure_scene(scale=1.2), "f"), rest), 0.01)


# ---------------------------------------------------------------------------------------------------
# E. lenses
# ---------------------------------------------------------------------------------------------------

def lens_scene(lens):
    return sr.scene(3, [sr.node("crate", sr.box([1.0, 0.8, 1.2], anchor="base"), translate=[1.2, 0, -0.5]),
                        sr.node("ball", sr.ellipsoid([0.4, 0.4, 0.4]), translate=[-1.0, 0.4, 0.6]),
                        sr.node("rail", sr.wire([[-3, 0.05, 1.0], [3, 0.05, 1.0]], [[0, 1]]))],
                    [sr.camera("c", [0.5, 1.6, 4.5], [0, 0.6, 0], lens=lens, f=500, w=1024, h=1024)])


class E_Lenses(unittest.TestCase):

    def test_gnomonic_and_equidistant_give_different_boxes(self):
        a, _ = sp.project(lens_scene("gnomonic"), "c")
        b, _ = sp.project(lens_scene("equidistant"), "c")
        self.assertEqual([e["id"] for e in a["elements"]], [e["id"] for e in b["elements"]])
        self.assertEqual(len(a["elements"]), 3)
        for ea, eb in zip(a["elements"], b["elements"]):
            self.assertGreater(max_abs(ea["bbox"], eb["bbox"]), DIFFERS_PX, ea["id"])
            WORST["DIFFERS_PX smallest"] = min(WORST.get("DIFFERS_PX smallest", 1e9), max_abs(ea["bbox"], eb["bbox"]))
        # control: the same lens twice gives the same boxes
        c, _ = sp.project(lens_scene("gnomonic"), "c")
        self.assertEqual(a, c)

    def test_a_straight_edge_is_straight_only_through_a_pinhole(self):
        def rail(lens):
            items, _, _ = sp.draw(lens_scene(lens), "c")
            it = next(i for i in items if i["id"] == "rail")
            self.assertEqual(len(it["strokes"]), 1)
            return it["strokes"][0]
        self.assertEqual(len(rail("gnomonic")), 2)
        self.assertGreater(len(rail("equidistant")), 2)

    def test_a_tesseract_through_a_chain(self):
        rec, info = PROJECTED_BY[("tesseract_4d", "tess_view")]
        self.assertEqual(len(rec["elements"]), 1)
        e = rec["elements"][0]
        self.assertEqual((e["id"], e["shape"], e["pose"]["camera"]), ("tess", "box", "tess_view"))
        self.assertTrue(all(math.isfinite(v) for v in e["bbox"]))
        self.assertGreater(e["bbox"][2] - e["bbox"][0], 50)
        self.assertEqual(info["kind"], "chain")

    def test_a_5d_cloud_names_every_point(self):
        rec, _ = PROJECTED_BY[("cloud_5d", "pca")]
        e = one(rec, "cloud")
        self.assertEqual(sorted(e["points"], key=int), [str(i) for i in range(12)])
        P = sp.evaluate(BY_NAME["cloud_5d"]).geom["cloud"]["points"]
        q = hand_camera(BY_NAME["cloud_5d"], "pca").project(P)
        self.assertLessEqual(note("TOL_BOX_PX", max_abs([e["points"][str(i)] for i in range(12)], q)), TOL_BOX_PX)


# ---------------------------------------------------------------------------------------------------
# F. what is cut is said
# ---------------------------------------------------------------------------------------------------

def cut_scene(x=5.2, z=0.0):
    """A pinhole 10 units out on +z; at z = 0 the picture spans x in [-5.2, 5.2]."""
    return sr.scene(3, [sr.node("b", sr.box([1.0, 1.0, 1.0]), translate=[x, 0.0, z])],
                    [sr.camera("c", [0, 0, 10], [0, 0, 0], f=800, w=832, h=1216)])


class F_Cuts(unittest.TestCase):

    def test_half_out_is_clipped_and_touches_the_edge(self):
        rec, info = sp.project(cut_scene(5.2), "c")
        e = one(rec, "b")
        self.assertIs(e["clipped"], True)
        self.assertEqual(info["clipped"], ["b"])
        self.assertEqual(e["bbox"][2], 832.0)

    def test_beside_the_picture_is_outside(self):
        rec, info = sp.project(cut_scene(8.0), "c")
        self.assertEqual(rec["elements"], [])
        self.assertEqual((info["outside"], info["unseen"]), (["b"], []))

    def test_behind_a_pinhole_is_unseen(self):
        rec, info = sp.project(cut_scene(0.0, 12.0), "c")
        self.assertEqual(rec["elements"], [])
        self.assertEqual((info["unseen"], info["outside"]), (["b"], []))

    def test_control_moved_into_view_it_is_in_no_list(self):
        rec, info = sp.project(cut_scene(0.0), "c")
        e = one(rec, "b")
        self.assertNotIn("clipped", e)
        self.assertEqual((info["clipped"], info["outside"], info["unseen"]), ([], [], []))
        self.assertTrue(0 < e["bbox"][0] and e["bbox"][2] < 832)

    def test_a_figure_without_its_head_is_a_character_with_points(self):
        sc = figure_scene(eye=[0, 0.3, 1.6], target=(0, 0.2, 0))
        rec, info = sp.project(sc, "c")
        e = one(rec, "f")
        self.assertEqual(e["kind"], "character")
        self.assertNotIn("keypoints", e)
        self.assertGreater(len(e["points"]), 5)
        self.assertEqual(len(info["warnings"]), 1)
        self.assertIn("'f'", info["warnings"][0])
        dropped = info["dropped_joints"]["f"]
        self.assertIn("nose", dropped)
        self.assertEqual(sorted(dropped + list(e["points"])), sorted(sk.JOINTS))
        self.assertIs(e["clipped"], True)
        self.assertEqual(pr.validate(rec), [])

    def test_a_single_point_is_a_box_inside_the_frame(self):
        sc = sr.scene(3, [sr.node("p", sr.points([[0.3, 0.2, 0.0]]))],
                      [sr.camera("c", [0, 0, 5], [0, 0, 0], f=800, w=832, h=1216)])
        x0, y0, x1, y1 = one(sp.project(sc, "c")[0], "p")["bbox"]
        self.assertGreaterEqual(x1 - x0, sp.MIN_BOX)
        self.assertGreaterEqual(y1 - y0, sp.MIN_BOX)
        self.assertTrue(0 <= x0 and x1 <= 832 and 0 <= y0 and y1 <= 1216)

    def test_a_point_near_the_edge_is_still_min_box_wide(self):
        """Found by this file on its first run, and fixed: the degenerate footprint
        was widened to MIN_BOX about its centre and THEN clamped to the picture, so a point within 0.5 px of
        an edge got a box narrower than MIN_BOX. Before the fix:
            sc = sr.scene(3, [sr.node("p", sr.points([[0, 0, 0]]))],
                          [sr.camera("c", [0, 0, 5], [0, 0, 0], f=800, w=832, h=1216, center=[0.2, 600])])
            sp.project(sc, "c")[0]["elements"][0]["bbox"]     # [0.0, 599.5, 0.7, 600.5]: 0.7 px wide"""
        sc = sr.scene(3, [sr.node("p", sr.points([[0, 0, 0]]))],
                      [sr.camera("c", [0, 0, 5], [0, 0, 0], f=800, w=832, h=1216, center=[0.2, 600])])
        x0, _, x1, _ = one(sp.project(sc, "c")[0], "p")["bbox"]
        self.assertGreaterEqual(x1 - x0, sp.MIN_BOX)


# ---------------------------------------------------------------------------------------------------
# G. composite and regions
# ---------------------------------------------------------------------------------------------------

def my_composite(order="master", swap=False):
    base = copy.deepcopy(BY_NAME["composite_two_groups"])
    cams = base["cameras"]
    g = [sr.group(["crate"], "low" if swap else "direct"), sr.group(["lamp"], "direct" if swap else "low", size="master")]
    return sr.scene(3, base["nodes"], cams, [sr.composite("mine", "master", g, order=order)])


class G_Compound(unittest.TestCase):

    def hand_composite(self, sc, crate_at):
        master = hand_camera(sc, "master")
        low = hand_camera(sc, "low")
        comp = nd.Composite(master)
        comp.add("g0", camera="direct", at=crate_at)
        comp.add("g1", camera=low, at=[-1.0, 0.4, 0.6], size="master")
        return comp, low

    def _check_fixture(self, crate_at, record=True):
        sc = BY_NAME["composite_two_groups"]
        rec, info = PROJECTED_BY[("composite_two_groups", "mixed")]
        comp, low = self.hand_composite(sc, crate_at)
        crate, ball, lamp = one(rec, "crate"), one(rec, "ball"), one(rec, "lamp")
        q = comp.project(crate_corners(), "g0")
        d = max_abs(crate["bbox"], [q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()])
        if record:
            note("TOL_BOX_PX", d)
        self.assertLessEqual(d, TOL_BOX_PX)
        g1 = comp.group("g1")
        b = conic_bounds(textbook_P(cam_record(sc, "low")), np.diag([0.4] * 3), np.array([-1.0, 0.4, 0.6]))
        want = [g1["scale"] * b[0] + g1["shift"][0], g1["scale"] * b[1] + g1["shift"][1],
                g1["scale"] * b[2] + g1["shift"][0], g1["scale"] * b[3] + g1["shift"][1]]
        self.assertLessEqual(note("TOL_CONIC_PX", max_abs(ball["bbox"], want)), TOL_CONIC_PX)
        self.assertEqual((crate["pose"]["camera"], ball["pose"]["camera"], lamp["pose"]["camera"]),
                         (comp.label("g0"), "low", "master"))
        # the master decides the order: crate's farthest corner from the master's eye, by hand
        eye = np.asarray(cam_record(sc, "master")["pose"]["eye"])
        self.assertAlmostEqual(crate["depth_far"], float(np.linalg.norm(crate_corners() - eye, axis=1).max()), places=5)
        far = [e["depth_far"] for e in rec["elements"]]
        self.assertEqual(far, sorted(far, reverse=True))

    def test_composite_boxes_are_the_hand_built_composite(self):
        # the anchor of the crate's group as the code takes it: the box's centre (its shape anchor)
        self._check_fixture([0.6, 0.4, -0.5])

    def test_control_the_default_anchor_is_the_shapes_middle_not_the_nodes_origin(self):
        """A group's `at` defaults to the middle of its first node's shape (scene_record's docstring said
        "origin" until this file caught the mismatch; the middle is what a direct camera should look at).
        For the base-anchored crate the origin is [0.6, 0, -0.5] and the middle [0.6, 0.4, -0.5]: a
        composite built by hand on the ORIGIN misses the projected crate by a clear margin."""
        sc = BY_NAME["composite_two_groups"]
        rec, _ = PROJECTED_BY[("composite_two_groups", "mixed")]
        comp, _ = self.hand_composite(sc, [0.6, 0.0, -0.5])
        q = comp.project(crate_corners(), "g0")
        d = max_abs(one(rec, "crate")["bbox"], [q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()])
        self.assertGreater(d, 100 * TOL_BOX_PX)

    def test_control_swapping_the_cameras_changes_the_boxes(self):
        a, _ = sp.project(my_composite(), "mine")
        b, _ = sp.project(my_composite(swap=True), "mine")
        for nid in ("crate", "lamp"):
            self.assertGreater(max_abs(one(a, nid)["bbox"], one(b, nid)["bbox"]), DIFFERS_PX, nid)
            WORST["DIFFERS_PX smallest"] = min(WORST.get("DIFFERS_PX smallest", 1e9), max_abs(one(a, nid)["bbox"], one(b, nid)["bbox"]))
            self.assertNotEqual(one(a, nid)["pose"]["camera"], one(b, nid)["pose"]["camera"])
        self.assertEqual(one(a, "ball")["bbox"], one(b, "ball")["bbox"])        # ungrouped: the master's, unchanged

    def test_explicit_order_puts_the_named_nodes_last(self):
        rec, _ = sp.project(my_composite(order=["ball", "crate"]), "mine")
        self.assertEqual([e["id"] for e in rec["elements"]], ["lamp", "ball", "crate"])
        self.assertEqual([e["z"] for e in rec["elements"]], [0, 1, 2])
        rec2, _ = sp.project(my_composite(order=["crate", "ball"]), "mine")
        self.assertEqual([e["id"] for e in rec2["elements"]], ["lamp", "crate", "ball"])
        fixture, _ = PROJECTED_BY[("composite_anchor_none", "free")]
        self.assertEqual([e["id"] for e in fixture["elements"]], ["lamp", "crate", "ball"])
        # control: by the master, the order is the depth_far order, which differs here
        rec3, _ = sp.project(my_composite(), "mine")
        far = [e["depth_far"] for e in rec3["elements"]]
        self.assertEqual(far, sorted(far, reverse=True))
        self.assertNotEqual([e["id"] for e in rec3["elements"]], ["lamp", "ball", "crate"])

    def test_regions(self):
        sc = BY_NAME["regions_halves"]
        rec, info = PROJECTED_BY[("regions_halves", "split")]
        polys = {k: np.asarray(r["polygon"], dtype=float) for k, r in enumerate(sc["views"][0]["regions"])}
        cams = {k: r["camera"] for k, r in enumerate(sc["views"][0]["regions"])}
        n = 0
        for e in rec["elements"]:
            k = e["pose"]["region"]
            self.assertEqual(e["id"], f"{e['pose']['node']}@{cams[k]}")
            self.assertEqual(e["pose"]["camera"], cams[k])
            x0, y0, x1, y1 = e["bbox"]
            P = polys[k]
            self.assertTrue(P[:, 0].min() - TOL_BOX_PX <= x0 and x1 <= P[:, 0].max() + TOL_BOX_PX
                            and P[:, 1].min() - TOL_BOX_PX <= y0 and y1 <= P[:, 1].max() + TOL_BOX_PX, e["id"])
            n += 1
        self.assertEqual(n, 5)
        twice = [nid for nid, c in Counter(e["pose"]["node"] for e in rec["elements"]).items() if c == 2]
        self.assertIn("crate", twice)
        # control: the same box against the other region's polygon does not fit
        e = one(rec, "crate@high")
        self.assertGreater(polys[1][:, 1].min(), e["bbox"][1])


# ---------------------------------------------------------------------------------------------------
# H. the texture seam member
# ---------------------------------------------------------------------------------------------------

def fd_jacobian(P, world_of):
    def px(u, v):
        return pinhole(P, world_of(u, v))[0]
    h = FD_STEP
    du = (px(h, 0) - px(-h, 0)) / (2 * h)
    dv = (px(0, h) - px(0, -h)) / (2 * h)
    return np.stack([du, dv], axis=-1)


SURFACE_CASES = [
    # (fixture, view, node, chart, world point of the chart at (u, v), by hand from the node's numbers)
    ("plane_poster", "main", "poster", "plane",
     lambda u, v: np.array([0.0, 1.4, -1.0]) + u * np.array([1.0, 0, 0]) + v * np.array([0, 1.0, 0])),
    ("box_face_surface", "front", "crate", "face:+z",
     lambda u, v: np.array([0.6, 0.0, -0.5]) + np.array([0.0, 0.4, 0.6]) + u * np.array([1.0, 0, 0])
     + v * np.array([0, 1.0, 0])),
    ("ellipsoid_lonlat", "main", "globe", "lonlat",
     lambda u, v: np.array([0.0, 1.0, 0.0]) + np.array([1.2 * math.cos(v) * math.sin(u), 1.0 * math.sin(v),
                                                         1.2 * math.cos(v) * math.cos(u)])),
]


class H_Surface(unittest.TestCase):

    def test_the_surface_member_is_the_jacobian_of_the_chart(self):
        for name, vid, nid, chart, world_of in SURFACE_CASES:
            sc = BY_NAME[name]
            e = one(PROJECTED_BY[(name, vid)][0], nid)
            s = e["surface"]
            for k in ("chart", "uv", "px", "J", "det", "sv", "camera"):
                self.assertIn(k, s, (name, k))
            self.assertEqual((s["chart"], s["camera"], s["uv"]), (chart, vid, [0.0, 0.0]))
            J = np.asarray(s["J"])
            scale = float(np.abs(J).max())
            sm = sp.surface_map(sc, nid, vid, at="centre")
            note("TOL_J_REL", max_abs(J, sm["J"]) / scale)
            Jfd = fd_jacobian(textbook_P(cam_record(sc, vid)), world_of)
            note("TOL_J_REL", max_abs(J, Jfd) / scale)
            self.assertLessEqual(max_abs(J, sm["J"]) / scale, TOL_J_REL, name)
            self.assertLessEqual(max_abs(J, Jfd) / scale, TOL_J_REL, name)
            self.assertAlmostEqual(s["det"], float(np.linalg.det(J)), delta=TOL_J_REL * scale * scale)
            self.assertLessEqual(max_abs(s["px"], pinhole(textbook_P(cam_record(sc, vid)), world_of(0, 0))[0]),
                                 TOL_BOX_PX)
        self.assertEqual(len(SURFACE_CASES), 3)

    def test_turning_the_node_changes_j(self):
        sc = copy.deepcopy(BY_NAME["plane_poster"])
        J0 = np.asarray(one(sp.project(sc, "main")[0], "poster")["surface"]["J"])
        sc["nodes"][0]["transform"]["rotate"] = sr.euler(yaw=30)
        J1 = np.asarray(one(sp.project(sc, "main")[0], "poster")["surface"]["J"])
        self.assertGreater(max_abs(J0, J1), DIFFERS_PX)
        # control: the hand Jacobian of the turned plane agrees with the new J, not the old
        R = yaw_matrix(30)
        Jfd = fd_jacobian(textbook_P(cam_record(sc, "main")),
                          lambda u, v: np.array([0.0, 1.4, -1.0]) + R @ np.array([u, v, 0.0]))
        self.assertLessEqual(max_abs(J1, Jfd) / float(np.abs(J1).max()), TOL_J_REL)

    def test_the_default_grid(self):
        sm = sp.surface_map(BY_NAME["plane_poster"], "poster", "main")
        self.assertEqual(sm["uv"].shape, (9, 9, 2))
        self.assertEqual(sm["px"].shape, (9, 9, 2))
        self.assertEqual(sm["J"].shape, (9, 9, 2, 2))
        self.assertEqual(sm["det"].shape, (9, 9))
        self.assertTrue(np.all(sm["valid"]))

    def test_a_regions_view_has_no_single_map(self):
        sc = copy.deepcopy(BY_NAME["regions_halves"])
        next(n for n in sc["nodes"] if n["id"] == "crate")["surface"] = {"chart": "face:+z"}
        self.assertEqual(sr.validate(sc), [])
        with self.assertRaises(ValueError) as cm:
            sp.surface_map(sc, "crate", "split")
        self.assertIn("each camera", str(cm.exception))
        # control: each of its cameras does answer
        for cid in ("high", "level"):
            self.assertEqual(sp.surface_map(sc, "crate", cid, at="centre")["camera"], cid)
        # and the regions record carries no `surface` member at all (undocumented, see the report)
        rec, _ = sp.project(sc, "split")
        self.assertFalse(any("surface" in e for e in rec["elements"]))


# ---------------------------------------------------------------------------------------------------
# I. vanishing points, table, diagnose
# ---------------------------------------------------------------------------------------------------

AXES3 = {"+x": [1, 0, 0], "-x": [-1, 0, 0], "+y": [0, 1, 0], "-y": [0, -1, 0], "+z": [0, 0, 1], "-z": [0, 0, -1]}


class I_Reading(unittest.TestCase):

    def test_vanishing_points_of_the_room(self):
        sc = BY_NAME["room"]
        finite = 0
        for cid in ("outside", "threshold", "inside"):
            vps = sp.vanishing_points(sc, cid)
            self.assertEqual(sorted(vps), sorted(AXES3))
            cam = hand_camera(sc, cid)
            P = textbook_P(cam_record(sc, cid))
            for k, d in AXES3.items():
                want = cam.vanishing(np.asarray(d, dtype=float))
                if vps[k] is None:
                    self.assertFalse(np.all(np.isfinite(want)), (cid, k))
                else:
                    finite += 1
                    note("TOL_VP_PX", max_abs(vps[k], want))
                    self.assertLessEqual(max_abs(vps[k], want), TOL_VP_PX)
                    # and the textbook: K R d, in front of the camera
                    x = P[:, :3] @ np.asarray(d, dtype=float)
                    self.assertGreater(x[2], 0)
                    self.assertLessEqual(max_abs(vps[k], x[:2] / x[2]), TOL_VP_PX)
        self.assertEqual(finite, 9)            # a pinhole shows at most one end of each axis

    def test_vanishing_points_of_a_chain_and_an_orthographic_camera(self):
        self.assertEqual(sorted(sp.vanishing_points(BY_NAME["tesseract_4d"], "tess_view")),
                         sorted(f"{s}{a}" for a in "xyzw" for s in "+-"))
        iso = sp.vanishing_points(BY_NAME["lens_isometric"], "iso")
        self.assertEqual(len(iso), 6)
        self.assertTrue(all(v is None for v in iso.values()))
        # control: the same directions under a pinhole are not all None
        self.assertTrue(any(v is not None for v in sp.vanishing_points(BY_NAME["box_crate"], "main").values()))

    def test_table(self):
        n = 0
        for name, vid, rec, _ in PROJECTED:
            lines = sp.table(rec).splitlines() if rec["elements"] else []
            self.assertEqual(len(lines), len(rec["elements"]))
            for line, e in zip(lines, rec["elements"]):
                self.assertIn(e["id"], line)
                n += 1
        self.assertEqual(n, 117)

    def test_diagnose_a_clean_scene(self):
        self.assertEqual(sp.diagnose(BY_NAME["box_crate"]), [])
        self.assertEqual(sp.diagnose(BY_NAME["room"]), [])

    def _diag(self, nodes, eye, target=(0, 0.5, 0)):
        return sp.diagnose(sr.scene(3, nodes, [sr.camera("c", list(eye), list(target), fov=50, w=832, h=1216)]))

    def test_diagnose_names_what_is_probably_not_meant(self):
        crate = sr.node("crate", sr.box([1.0, 0.8, 1.2], anchor="base"))
        big = sr.node("hall", sr.box([10, 10, 10], anchor="base"))
        balloon = sr.node("balloon", sr.ellipsoid([3, 3, 3]))
        far_pea = sr.node("pea", sr.box([0.01, 0.01, 0.01]), translate=[0, 0.5, -3])
        d = self._diag([crate, big], [1, 1.5, 3])
        self.assertTrue(any("'c'" in m and "inside 'hall'" in m for m in d), d)
        d = self._diag([crate, balloon], [0.5, 0.5, 1])
        self.assertTrue(any("'c'" in m and "inside 'balloon'" in m for m in d), d)
        d = self._diag([crate], [0, 0.5, 6], target=(0, 0.5, 12))
        self.assertTrue(any("view 'c' shows nothing" in m for m in d), d)
        d = self._diag([crate, far_pea], [0, 0.5, 6])
        self.assertTrue(any("'pea'" in m and "too small" in m for m in d), d)
        # control: the same things placed sensibly are not named
        self.assertEqual(self._diag([crate], [0, 0.5, 6]), [])
        self.assertEqual(self._diag([crate, sr.node("hall", sr.box([1, 1, 1]), translate=[2, 0, 0])], [1, 1.5, 6]), [])


# ---------------------------------------------------------------------------------------------------
# J. drawing
# ---------------------------------------------------------------------------------------------------

class J_Drawing(unittest.TestCase):

    def test_svg(self):
        n = 0
        for name in ("room", "composite_two_groups", "regions_halves", "rig_directions", "lens_central_tour",
                     "tesseract_4d", "cloud_5d"):
            sc = BY_NAME[name]
            for vid in sr.view_ids(sc):
                if (name, vid) not in PROJECTED_BY:
                    continue
                svg = sp.to_svg(sc, vid)
                root = ET.fromstring(svg)
                gs = [g.get("id") for g in root.iter("{http://www.w3.org/2000/svg}g") if g.get("id") is not None]
                items, _, _ = sp.draw(sc, vid)
                self.assertEqual(gs, [it["id"] for it in items])
                self.assertEqual(len(set(gs)), len(gs))
                regions = next((len(v["regions"]) for v in sc.get("views", []) if v["id"] == vid
                                and v["type"] == "regions"), 1)
                self.assertEqual(len(gs), regions * len(shaped(sc)))
                self.assertIsNone(re.search(r"\b(nan|inf)\b", svg, re.I), (name, vid))
                n += 1
        self.assertEqual(n, 17)

    def test_svg_marks_vanishing_points(self):
        svg = sp.to_svg(BY_NAME["room"], "threshold", vanishing=True)
        marks = [g for g in ET.fromstring(svg).iter("{http://www.w3.org/2000/svg}g") if g.get("data-vanishing")]
        self.assertGreaterEqual(len(marks), 1)
        # control: not asked, not drawn
        plain = sp.to_svg(BY_NAME["room"], "threshold")
        self.assertNotIn("data-vanishing", plain)

    def _colours(self, im):
        return {c for _, c in im.getcolors(maxcolors=1 << 20)}

    def test_png(self):
        for name, vid in (("room", "inside"), ("box_crate", "main"), ("rig_standing", "main")):
            im = sp.to_png(BY_NAME[name], vid)
            rec, _ = PROJECTED_BY[(name, vid)]
            f = rec["elements"][0]["frame"]
            self.assertEqual(im.size, (f["w"], f["h"]))
            self.assertGreater(len(self._colours(im) - {(255, 255, 255)}), 0, name)
        cols = self._colours(sp.to_png(BY_NAME["rig_standing"], "main"))
        self.assertIn(LEFT_RGB, cols)
        self.assertIn(RIGHT_RGB, cols)

    def test_control_png_of_nothing_is_blank(self):
        sc = sr.scene(3, [sr.node("crate", sr.box([1, 1, 1]))],
                      [sr.camera("c", [0, 0.5, 6], [0, 0.5, 12], fov=50, w=832, h=1216)])
        self.assertEqual(self._colours(sp.to_png(sc, "c")), {(255, 255, 255)})
        # and a box alone carries neither of the figure's side colours (this file's first run found the
        # right side sharing the first palette colour; the sides have colours of their own since)
        cols = self._colours(sp.to_png(BY_NAME["box_crate"], "main"))
        self.assertNotIn(LEFT_RGB, cols)
        self.assertNotIn(RIGHT_RGB, cols)
        self.assertNotIn(sp._LEFT, sp._PALETTE)
        self.assertNotIn(sp._RIGHT, sp._PALETTE)


# ---------------------------------------------------------------------------------------------------
# the generated golden for the Elixir side
# ---------------------------------------------------------------------------------------------------

def _make_projected():
    spec = importlib.util.spec_from_file_location("make_projected", os.path.join(FIXTURES, "make_projected.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Golden(unittest.TestCase):

    def setUp(self):
        with open(os.path.join(FIXTURES, "projected.json")) as fh:
            self.golden = json.load(fh)

    def test_the_file_is_exactly_what_the_generator_gives_now(self):
        self.assertEqual(json.loads(json.dumps(_make_projected().build())), self.golden)

    def test_every_prompt_parses_with_its_items(self):
        cases = self.golden["cases"]
        self.assertEqual(len(cases), 8)
        for c in cases:
            with self.subTest(case=c["name"]):
                self.assertEqual(c["width"] % 16, 0)
                self.assertEqual(c["height"] % 16, 0)
                p = json.loads(c["prompt"])
                self.assertEqual(len(p["items"]), c["items"])
                self.assertEqual(p["summary"]["caption"], c["caption"])
                self.assertEqual(pr.validate(c["record"]), [])
                self.assertTrue(all(i["caption"] != "An element of the composition." for i in p["items"]))
        kinds = Counter(e["kind"] for c in cases for e in c["record"]["elements"])
        self.assertGreaterEqual(kinds["skeleton"], 5)
        # the rig with parts expands into part boxes in the prompt
        rig = next(c for c in cases if c["name"] == "rig_standing_parts")
        self.assertGreater(rig["items"], len(rig["record"]["elements"]))


if __name__ == "__main__":
    unittest.main(verbosity=1)
