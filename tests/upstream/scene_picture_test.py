"""Tests for priv/geometry/scene_picture.py: a picture's evidence (people's 2D joints, a point map, a
relative depth map, line segments) put together into one crane-scene/1 scene.
Run as `python3 -I test/python/scene_picture_test.py` from the worktree root.

Written from the module's DOCSTRING, not its code. The truth is a crane-scene/1 record built with
scene_record (figures on a floor, boxes around them for lines, a known camera); its keypoints come from
scene_project.project, its point map from scene_solid.pointmap, its line segments from
scene_lines.segments_of. Every claim that could pass vacuously has a control (segments from a different
camera must raise a caution; a figure's keypoints moved off must not redraw). Where the module does not
do what its docstring says, the test is an expectedFailure whose docstring holds the measured number.
Each scene_from_picture call fits figures (seconds each), so every case runs ONCE in a process pool
before the tests (setUpModule). SCENE_FIT_FULL=1 runs more scenes. Numbers go to stderr.
"""
# NOTE for whoever edits this file: the ExUnit wrapper (scene_geometry_1125_test.exs) fails a suite whose OUTPUT
# contains the word that unittest prints for a test it did not run. Verbose output prints test names and the first
# docstring line, so that word must not appear in either (got["skipped"] as a key in the code is fine).
import copy
import json
import math
import multiprocessing as mp
import os
import sys
import time
import unittest

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from structural3d import scene_record as sr  # noqa: E402
from structural3d import scene_project as sp  # noqa: E402
from structural3d import scene_solid as so  # noqa: E402
from structural3d import scene_lines as slines  # noqa: E402
from structural3d import scene_picture as spi  # noqa: E402
from structural3d.scene_nd import transform as tf  # noqa: E402
from structural3d.scene_nd import shapes as sh  # noqa: E402

FULL = os.environ.get("SCENE_FIT_FULL") == "1"
N_POINTS = 8 if FULL else 3            # claim 12: scenes with a clean point map
JOBS = int(os.environ.get("SCENE_FIT_JOBS", str(max(1, min(16, (os.cpu_count() or 2) - 2)))))

W, H = 832, 1216
SEED = 2911
FLOOR = {"type": "plane", "point": [0, 0, 0], "normal": [0, 1, 0]}
BODY = tuple(k for k in sh.BODY18_JOINTS if k not in ("l_eye", "r_eye", "l_ear", "r_ear"))
SEGS = ("torso", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_hip", "r_hip", "l_knee", "r_knee")
ENDS = {"l_shoulder": ("l_shoulder", "l_elbow"), "r_shoulder": ("r_shoulder", "r_elbow"),
        "l_elbow": ("l_elbow", "l_wrist"), "r_elbow": ("r_elbow", "r_wrist"), "l_hip": ("l_hip", "l_knee"),
        "r_hip": ("r_hip", "r_knee"), "l_knee": ("l_knee", "l_ankle"), "r_knee": ("r_knee", "r_ankle")}
_LOW_OF = {"l_shoulder": "l_elbow", "r_shoulder": "r_elbow", "l_hip": "l_knee", "r_hip": "r_knee"}

#: claim 12, clean map (the brief's bars): pitch within 1 degree, fov within 2 %. Measured 5e-14 deg, 1e-15.
TOL_PITCH = 1.0
TOL_FOV = 0.02
#: sp.project(got["scene"], "picture") vs the keypoints, worst joint, pixels. Measured worst 0.43 px (clean evidence).
TOL_REDRAW_PX = 4.0
#: claim 15: segments neither ambiguous nor hanging from an ambiguous one, degrees. Measured worst 0.82.
TOL_OTHER_KEEP = 15.0

REPORT = []


def say(msg):
    print(msg, file=sys.stderr, flush=True)
    REPORT.append(msg)


# ---------------------------------------------------------------------------------------------------
# synthetic pictures (independent of scene_picture / scene_fit)
# ---------------------------------------------------------------------------------------------------

def _rad(rng, lo, hi):
    return math.radians(rng.uniform(lo, hi))


def random_pose(rng):
    """Limb directions inside plausible ranges (scene_lift_test's generator)."""
    p = {}
    a, b = _rad(rng, -10, 35), _rad(rng, -10, 10)
    p["torso"] = [math.sin(b), math.cos(a) * math.cos(b), math.sin(a) * math.cos(b)]
    p["head"] = [math.sin(_rad(rng, -15, 15)), 1.0, math.sin(_rad(rng, -20, 30))]
    for side, sx in (("l", 1), ("r", -1)):
        fl, ab = _rad(rng, -15, 90), _rad(rng, -5, 30)
        th = np.array([sx * math.sin(ab), -math.cos(fl) * math.cos(ab), math.sin(fl) * math.cos(ab)])
        p[side + "_hip"] = th.tolist()
        kf = _rad(rng, 0, 110)
        p[side + "_knee"] = (tf.rot_between([0, -1, 0], th) @ np.array([0, -math.cos(kf), -math.sin(kf)])).tolist()
        fl, ab = _rad(rng, -40, 150), _rad(rng, 0, 90)
        ua = np.array([sx * math.sin(ab), -math.cos(fl) * math.cos(ab), math.sin(fl) * math.cos(ab)])
        p[side + "_shoulder"] = ua.tolist()
        ef, rot = _rad(rng, 0, 140), _rad(rng, -60, 60)
        fa = np.array([sx * math.sin(rot) * math.sin(ef), -math.cos(ef), math.cos(rot) * math.sin(ef)])
        p[side + "_elbow"] = (tf.rot_between([0, -1, 0], ua) @ fa).tolist()
    return p


def standing_node(node_id, stature, pose, x=0.0, z=0.0, yaw=0.0, y=0.0):
    """A figure on y = 0: its lower ankle 0.039 x stature above the floor, nothing below it."""
    fig = sh.body18(stature, pose)
    low = min(float(v[1]) for v in fig["joints"].values())
    ank = min(float(fig["joints"][k][1]) for k in ("l_ankle", "r_ankle"))
    lift = 0.039 * stature - ank
    if low + lift < 0.01 * stature:
        lift = 0.01 * stature - low
    root = (fig["pelvis"] + np.array([0.0, lift, 0.0])).tolist()
    return sr.node(node_id, shape=sr.figure(stature, pose, root), translate=[x, y, z], rotate=sr.euler(yaw=yaw))


def keypoints_of(sc, cam_id="cam"):
    rec, _ = sp.project(sc, cam_id)
    return {e["id"]: {k: [float(v[0]), float(v[1])] for k, v in e["keypoints"].items()}
            for e in rec["elements"] if "keypoints" in e}


def make_scene(index, people=1):
    """Figure(s) standing on y = 0 seen whole by a random camera -> (scene, camera record, keypoints by node)."""
    rng = np.random.default_rng([SEED, index, people])
    for _ in range(200):
        nodes = []
        for p in range(people):
            nid = "figure" if p == 0 else f"figure{p + 1}"
            x = 0.0 if people == 1 else (-0.7 + 1.4 * p / (people - 1))
            nodes.append(standing_node(nid, float(rng.uniform(1.55, 1.9)), random_pose(rng), x=x,
                                       z=float(rng.uniform(-0.3, 0.3)), yaw=float(rng.uniform(0, 360))))
        cyaw = rng.uniform(-50, 50) if people > 1 else rng.uniform(0, 360)
        pitch, dist, fov = rng.uniform(-5, 30), rng.uniform(4, 8), float(rng.uniform(35, 65))
        tgt = np.array([0.0, 0.9, 0.0])
        cr, cp = math.radians(cyaw), math.radians(pitch)
        eye = tgt + dist * np.array([math.sin(cr) * math.cos(cp), math.sin(cp), math.cos(cr) * math.cos(cp)])
        if eye[1] < 0.3:
            continue
        cam = sr.camera("cam", eye=eye.tolist(), target=tgt.tolist(), fov=fov, w=W, h=H)
        sc = sr.scene(nodes=nodes, cameras=[cam])
        kps = keypoints_of(sc)
        if len(kps) == people and all(all(k in kp for k in BODY) for kp in kps.values()):
            c = sp.build_camera(cam, sc)
            return sc, cam, kps, {"pitch": math.degrees(math.asin(float(np.clip(-c.forward[1], -1, 1)))), "fov": fov}
    raise RuntimeError("no camera saw every figure whole")


def joints_of(sc, node_id="figure"):
    g = sp.evaluate(sc).geom[node_id]
    return {k: np.asarray(g["points"][i], dtype=float) for i, k in enumerate(g["names"])}


def seg_dirs(X):
    out = {"torso": X["neck"] - (X["l_hip"] + X["r_hip"]) / 2}
    for j, (a, b) in ENDS.items():
        out[j] = X[b] - X[a]
    return {j: v / np.linalg.norm(v) for j, v in out.items()}


def ang(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return math.degrees(math.acos(float(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))


def point_map(sc, cam_rec, step=2):
    cam = sp.build_camera(cam_rec, sc)
    solids = []
    for n in sc["nodes"]:
        if n.get("shape", {}).get("type") == "skeleton":
            solids += so.figure_solids(joints_of(sc, n["id"]))
    P = np.array(so.pointmap(solids, cam, step=step, extras=[FLOOR])["points"], dtype=float)
    P[np.isfinite(P[..., 2]) & (P[..., 2] > 60.0)] = np.nan
    return P


def boxes_around(sc, cam_rec, rng, n=7):
    """Axis-aligned boxes on rays through the picture, 6..20 units out: a room's worth of straight lines."""
    c = sp.build_camera(cam_rec, sc)
    out = []
    for k in range(n):
        q = np.array([rng.uniform(0.05, 0.95) * W, rng.uniform(0.05, 0.95) * H])
        o, d = c.unproject(q)
        X = o + d * rng.uniform(6, 20)
        out.append(sr.node(f"box{k}", shape=sr.box(rng.uniform(0.5, 3.0, 3).tolist()), translate=X.tolist()))
    return out


def segments(sc, cam_rec, rng):
    return slines.segments_of(sr.scene(nodes=sc["nodes"] + boxes_around(sc, cam_rec, rng), cameras=[cam_rec]), "cam")


def redraw_px(scene, cam_id, kp, node_id="figure"):
    """Worst pixel distance between the keypoints and the scene's figure as sp.project draws it (None: not drawn)."""
    rec, _ = sp.project(scene, cam_id)
    el = [e for e in rec["elements"] if "keypoints" in e and e["id"] == node_id]
    if not el:
        return None
    return max(math.dist(el[0]["keypoints"][k], v) for k, v in kp.items() if k in el[0]["keypoints"])


def world_dirs(scene, node_id):
    return seg_dirs(joints_of(scene, node_id))


# ---------------------------------------------------------------------------------------------------
# the cases (one scene_from_picture each), run once in a pool
# ---------------------------------------------------------------------------------------------------

def _summary(got, kps, extra=None):
    """What the tests read, plus checks that need the live result (other_reading, turnaround)."""
    json.dumps(got)
    out = {"got": json.loads(json.dumps(got)), "kps": kps}
    o = spi.other_reading(got)
    out["other"] = json.loads(json.dumps(o))
    out.update(extra or {})
    return out


def job(task):
    kind, i = task
    t0 = time.time()
    try:
        if kind == "points":
            sc, cam, kps, meta = make_scene(i)
            P = point_map(sc, cam)
            got = spi.scene_from_picture((W, H), [{"keypoints": kps["figure"]}], points=P)
            ta = spi.turnaround(got, yaws=(0, 90, 180))
            facing = [[e.get("figure", {}).get("facing") for e in rec["elements"] if "keypoints" in e] for _, rec, _ in ta]
            r = _summary(got, kps, {"meta": meta, "turn": facing, "turn_ids": [c["id"] for c, _, _ in ta]})
        elif kind == "near":
            sc, cam, kps, meta = make_scene(i)
            z = point_map(sc, cam)[..., 2]
            got = spi.scene_from_picture((W, H), [{"keypoints": kps["figure"]}], nearness=1.7 / z + 0.05)
            r = _summary(got, kps, {"meta": meta})
        elif kind in ("lines", "both", "other"):
            sc, cam, kps, meta = make_scene(i)
            cam_l = cam
            if kind == "other":
                e, t = np.asarray(cam["pose"]["eye"]), np.asarray(cam["pose"]["target"])
                cam_l = sr.camera("cam", eye=(e + [0.0, 2.5, 0.0]).tolist(), target=t.tolist(), fov=cam["fov"] * 1.3, w=W, h=H)
            segs = segments(sc, cam_l, np.random.default_rng([SEED, i, 5]))
            P = None if kind == "lines" else point_map(sc, cam)
            got = spi.scene_from_picture((W, H), [{"keypoints": kps["figure"]}], points=P, segments=segs)
            r = _summary(got, kps, {"meta": meta, "n_segs": len(segs)})
        elif kind == "two":
            sc, cam, kps, meta = make_scene(i, people=2)
            P = point_map(sc, cam)
            nohip = {k: v for k, v in kps["figure"].items() if k not in ("l_hip", "r_hip")}
            people = [{"keypoints": kps["figure"]}, {"keypoints": nohip}, {"keypoints": kps["figure2"]}]
            got = spi.scene_from_picture((W, H), people, points=P)
            r = _summary(got, kps, {"meta": meta})
        elif kind == "given":
            sc, cam, kps, meta = make_scene(i)
            got = spi.scene_from_picture((W, H), [{"keypoints": kps["figure"]}], camera=cam)
            r = _summary(got, kps, {"meta": meta})
        elif kind == "givenP":
            sc, cam, kps, meta = make_scene(i)
            got = spi.scene_from_picture((W, H), [{"keypoints": kps["figure"]}], camera=cam, points=point_map(sc, cam))
            r = _summary(got, kps, {"meta": meta})
        elif kind == "plain":
            # a figure standing straight, seen level from the front from far away (every segment nearly in the
            # picture plane: no second reading worth keeping), in a world whose floor is at y = 3 (so the
            # "feet" ground has a real shift to apply)
            node = standing_node("figure", 1.75, {}, y=3.0)
            cam = sr.camera("cam", eye=[0.2, 3.75, 12.0], target=[0.0, 3.75, 0.0], fov=22.0, w=W, h=H)
            sc = sr.scene(nodes=[node], cameras=[cam])
            kps = keypoints_of(sc)
            got = spi.scene_from_picture((W, H), [{"keypoints": kps["figure"]}], camera=cam)
            r = _summary(got, kps, {})
        else:
            raise KeyError(kind)
    except Exception as e:  # noqa: BLE001 - reported by the test that needs it
        import traceback
        r = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]}
    r["i"] = i
    r["seconds"] = time.time() - t0
    return kind, r


CASES = {}


def setUpModule():
    tasks = ([("near", 0), ("two", 0)] + [("points", i) for i in range(N_POINTS)]
             + [("lines", 0), ("both", 0), ("other", 0), ("given", 0), ("givenP", 0), ("plain", 0)])
    t0 = time.time()
    out = {}
    try:
        ctx = mp.get_context("fork")
    except ValueError:
        ctx = None
    if ctx is not None and JOBS > 1:
        with ctx.Pool(min(JOBS, len(tasks))) as pool:
            res = list(pool.imap_unordered(job, tasks, chunksize=1))
    else:
        res = [job(t) for t in tasks]
    for kind, r in res:
        out.setdefault(kind, []).append(r)
    for v in out.values():
        v.sort(key=lambda r: r["i"])
    CASES.update(out)
    say(f"scene_picture_test: {len(tasks)} pictures in {time.time() - t0:.1f} s wall "
        f"(slowest {max(r['seconds'] for _, r in res):.1f} s)")


def case(kind, tc, i=0):
    r = CASES[kind][i]
    if "error" in r:
        tc.fail(f"{kind} case raised: {r['error']}\n{r['trace']}")
    return r


# ---------------------------------------------------------------------------------------------------
# 12. a point map
# ---------------------------------------------------------------------------------------------------

class T12PointMap(unittest.TestCase):
    def test_camera_ground_figure(self):
        pe, fe, px = [], [], []
        for i in range(N_POINTS):
            r = case("points", self, i)
            g = r["got"]
            self.assertEqual(g["camera"]["source"], "points")
            self.assertTrue(g["camera"]["reliable"])
            pe.append(abs(g["camera"]["pitch_deg"] - r["meta"]["pitch"]))
            fe.append(abs(g["camera"]["fov"] / r["meta"]["fov"] - 1.0))
            self.assertEqual(sr.validate(g["scene"]), [])
            nodes = {n["id"]: n for n in g["scene"]["nodes"]}
            self.assertEqual(nodes["ground"].get("kind"), "mask")
            self.assertEqual(nodes["figure"]["shape"]["type"], "skeleton")
            self.assertEqual([c["id"] for c in g["scene"]["cameras"]], ["picture"])
            self.assertEqual(g["ground"]["source"], "points")
            self.assertEqual(g["ground"]["y"], 0.0)
            self.assertIsNotNone(g["camera"]["height"])
            rec, _ = sp.project(g["scene"], "picture")
            kinds = {e["id"]: e.get("kind") for e in rec["elements"]}
            self.assertEqual(kinds.get("ground"), "mask")
            px.append(redraw_px(g["scene"], "picture", r["kps"]["figure"]))
            self.assertEqual(g["evidence"], {"points": True, "nearness": False, "segments": 0, "people": 1})
            self.assertEqual(g["skipped"], [])
            self.assertEqual(set(g["reusable"]), {"camera", "ground", "figures", "scene"})
        say(f"T12 point map (n={N_POINTS}): |pitch error| worst {max(pe):.2e} deg, |fov ratio - 1| worst {max(fe):.2e}, "
            f"redraw worst {max(px):.2f} px")
        self.assertLess(max(pe), TOL_PITCH)
        self.assertLess(max(fe), TOL_FOV)
        self.assertLess(max(px), TOL_REDRAW_PX)

    def test_redraw_control(self):
        """Control: the same scene does NOT redraw keypoints moved by 30 px."""
        r = case("points", self)
        moved = {k: [v[0] + 30.0, v[1]] for k, v in r["kps"]["figure"].items()}
        self.assertGreater(redraw_px(r["got"]["scene"], "picture", moved), 20.0)

    def test_ground_under_the_feet(self):
        """Each figure node stands on the ground: its lower ankle 0.039 x stature above y = 0 (within 0.02)."""
        for i in range(N_POINTS):
            g = case("points", self, i)["got"]
            J = joints_of(g["scene"], "figure")
            s = g["figures"][0]["stature"]
            self.assertLess(abs(min(J["l_ankle"][1], J["r_ankle"][1]) / s - 0.039), 0.02)


# ---------------------------------------------------------------------------------------------------
# 13. the evidence ladder
# ---------------------------------------------------------------------------------------------------

class T13Evidence(unittest.TestCase):
    def test_nearness_only(self):
        r = case("near", self)
        g = r["got"]
        say(f"T13 nearness only: camera {g['camera']['source']} pitch {g['camera']['pitch_deg']:.2f} (true "
            f"{r['meta']['pitch']:.2f}) fov {g['camera']['fov']:.2f};  ground {g['ground']['source']};  assumed[:2] {g['assumed'][:2]}")
        self.assertEqual(g["camera"]["source"], "assumed")
        self.assertFalse(g["camera"]["reliable"])
        self.assertEqual(g["ground"]["source"], "feet")
        self.assertEqual(g["figures"][0]["depth"]["kind"], "disparity")
        self.assertTrue(g["evidence"]["nearness"])
        self.assertTrue(any(a.startswith("camera: ASSUMED") for a in g["assumed"]), g["assumed"])
        self.assertTrue(any(a.startswith("ground: not measured") for a in g["assumed"]), g["assumed"])
        self.assertEqual(sr.validate(g["scene"]), [])
        self.assertLess(redraw_px(g["scene"], "picture", r["kps"]["figure"]), TOL_REDRAW_PX)

    def test_lines_only(self):
        r = case("lines", self)
        g = r["got"]
        say(f"T13 lines only ({r['n_segs']} segments): camera {g['camera']['source']} reliable {g['camera']['reliable']} "
            f"pitch error {abs(g['camera']['pitch_deg'] - r['meta']['pitch']):.2e} fov ratio {g['camera']['fov'] / r['meta']['fov']:.6f}")
        self.assertEqual(g["camera"]["source"], "lines")
        self.assertTrue(g["camera"]["reliable"])
        self.assertLess(abs(g["camera"]["pitch_deg"] - r["meta"]["pitch"]), TOL_PITCH)
        self.assertLess(abs(g["camera"]["fov"] / r["meta"]["fov"] - 1.0), TOL_FOV)
        self.assertEqual(g["ground"]["source"], "feet")
        self.assertIsNone(g["camera"]["height"])
        self.assertEqual(sr.validate(g["scene"]), [])
        self.assertLess(redraw_px(g["scene"], "picture", r["kps"]["figure"]), TOL_REDRAW_PX)

    def test_points_and_lines_agree(self):
        g = case("both", self)["got"]
        a = g["camera"]["agreement"]
        say(f"T13 points + lines (same camera): agreement {a}")
        self.assertEqual(g["camera"]["source"], "points")
        self.assertIsNotNone(a)
        self.assertTrue(a["agree"])
        self.assertFalse(any("disagree" in c for c in g["cautions"]))

    def test_lines_from_another_camera_disagree(self):
        """Control: segments drawn by a camera 2.5 units higher with a 30 % wider lens."""
        g = case("other", self)["got"]
        a = g["camera"]["agreement"]
        say(f"T13 points + lines (another camera): agreement pitch {a['pitch_deg']:.2f}, fov ratio {a['fov_ratio']:.3f}")
        self.assertFalse(a["agree"])
        self.assertTrue(any("disagree" in c for c in g["cautions"]), g["cautions"])
        self.assertEqual(g["camera"]["source"], "points")


# ---------------------------------------------------------------------------------------------------
# 14. several people
# ---------------------------------------------------------------------------------------------------

class T14People(unittest.TestCase):
    def test_two_figures_and_one_left_out(self):
        r = case("two", self)
        g = r["got"]
        ids = [n["id"] for n in g["scene"]["nodes"] if n.get("shape", {}).get("type") == "skeleton"]
        self.assertEqual(ids, ["figure", "figure2"])
        self.assertEqual(len(g["figures"]), 2)
        self.assertEqual(g["evidence"]["people"], 3)
        self.assertEqual([s["index"] for s in g["skipped"]], [1])
        self.assertIn("hip", g["skipped"][0]["why"])
        self.assertEqual(sr.validate(g["scene"]), [])
        # person 0 -> "figure", person 2 -> "figure2", each redrawn where it was
        px = [redraw_px(g["scene"], "picture", r["kps"]["figure"], "figure"),
              redraw_px(g["scene"], "picture", r["kps"]["figure2"], "figure2")]
        say(f"T14 two figures: redraw worst px {px};  residuals {[f['residual']['mean_off_heads'] for f in g['figures']]}")
        self.assertLess(max(px), TOL_REDRAW_PX)
        # control: the two are not the same figure
        self.assertGreater(redraw_px(g["scene"], "picture", r["kps"]["figure2"], "figure"), 50.0)

    def test_a_none_hip_is_left_out(self):   # was pinned as a FINDING by an independent test writer; fixed
        """FINDING (scene_picture.py:220-226, 152): the skip test asks `k in kp`, but a joint whose value is
        None counts as missing everywhere else (scene_lift drops it), so a person given as {"l_hip": None,
        "r_hip": None, ...} passes the skip test and the WHOLE call dies with a TypeError ('NoneType' object
        is not subscriptable, in _box at line 152) instead of the person being left out. Repro:
        spi.scene_from_picture((832, 1216), [{"keypoints": {"neck": [400, 300], "l_shoulder": [450, 320],
        "r_shoulder": [350, 320], "l_hip": None, "r_hip": None}}])."""
        kp = {"neck": [400.0, 300.0], "l_shoulder": [450.0, 320.0], "r_shoulder": [350.0, 320.0], "l_hip": None, "r_hip": None}
        got = spi.scene_from_picture((W, H), [{"keypoints": kp}])
        self.assertEqual([s["index"] for s in got["skipped"]], [0])


# ---------------------------------------------------------------------------------------------------
# 15. other_reading and turnaround
# ---------------------------------------------------------------------------------------------------

class T15OtherAndTurnaround(unittest.TestCase):
    def test_other_reading_differs_in_ambiguous_segments(self):
        moved, kept, n_amb = [], [], 0
        for kind, n in (("points", N_POINTS), ("both", 1), ("two", 1)):
            for i in range(n):
                r = case(kind, self, i)
                g, o = r["got"], r["other"]
                self.assertEqual(sr.validate(o["scene"]), [])
                self.assertEqual(o["camera"], g["camera"])
                self.assertEqual([n_["id"] for n_ in o["scene"]["nodes"]], [n_["id"] for n_ in g["scene"]["nodes"]])
                for f, m in zip(g["figures"], o["figures"]):
                    nid = f["node"]["id"]
                    A, B = world_dirs(g["scene"], nid), world_dirs(o["scene"], nid)
                    amb = set(f["ambiguous"])
                    n_amb += bool(amb)
                    below = {_LOW_OF[j] for j in amb if j in _LOW_OF}
                    for j in SEGS:
                        if j in amb:
                            moved.append(ang(A[j], B[j]))
                        elif j not in below and "torso" not in amb:
                            kept.append(ang(A[j], B[j]))
                    # "flipped" lists what DID turn (since a fix: it used to list what was asked for,
                    # turned or not): never a segment that was not ambiguous
                    self.assertTrue(set(m["flipped"]) <= set(f["ambiguous"]), (m["flipped"], f["ambiguous"]))
        say(f"T15 other_reading: ambiguous segments moved {sorted(round(x, 1) for x in moved)};  others worst "
            f"{max(kept):.2f} deg (n={len(kept)});  figures with ambiguity {n_amb}")
        self.assertGreaterEqual(n_amb, 2)
        self.assertLess(max(kept), TOL_OTHER_KEEP)
        # at least most of the ambiguous ones did move (see scene_fit_test for those that do not)
        self.assertGreater(float(np.mean([x > 5.0 for x in moved])), 0.5)

    def test_other_reading_redraws_the_picture(self):
        px = []
        for i in range(N_POINTS):
            r = case("points", self, i)
            px.append(redraw_px(r["other"]["scene"], "picture", r["kps"]["figure"]))
        say(f"T15 other_reading redraw worst px per scene {[round(x, 2) for x in px]}")
        self.assertLess(max(px), 3 * TOL_REDRAW_PX)

    def test_turnaround(self):
        for i in range(N_POINTS):
            r = case("points", self, i)
            self.assertEqual(r["turn"], [["toward the viewer"], ["side-on"], ["away from the viewer"]])
            self.assertEqual(r["turn_ids"], ["around000", "around090", "around180"])

    def test_plain_case_is_unambiguous_and_shifted(self):
        """The precondition of the next test (kept out of the expectedFailure so it cannot hide there)."""
        g = case("plain", self)["got"]
        self.assertEqual(g["figures"][0]["ambiguous"], [])
        self.assertEqual(g["ground"]["source"], "feet")
        self.assertGreater(abs(g["ground"].get("shift") or 0.0), 1.0)

    def test_other_reading_equals_got_when_nothing_is_ambiguous(self):   # was pinned as a FINDING by an independent test writer; fixed
        """FINDING (scene_picture.py:370-389 + 340-341): "When nothing is ambiguous the result equals got".
        It does not: (1) the figures become fit["pair"][1], which lacks "pair" and "_handle"; and (2) with a
        "feet" ground that was SHIFTED (a given or lines camera, or a pitched assumed one), pair[1]'s node
        is the very dict scene_from_picture already shifted in place, so other_reading shifts it a second
        time. Measured before the fix on a straight standing figure with a given camera (shift -3.0): the figure
        node's y is 0.0 in got and -3.0 in other_reading, which then misses the picture by 540 px."""
        r = case("plain", self)
        g, o = r["got"], r["other"]
        yg = [n["transform"]["translate"][1] for n in g["scene"]["nodes"] if n["id"] == "figure"]
        yo = [n["transform"]["translate"][1] for n in o["scene"]["nodes"] if n["id"] == "figure"]
        say(f"T15 nothing ambiguous, ground {g['ground']}: figure node y in got {yg}, in other_reading {yo};  "
            f"redraw got {redraw_px(g['scene'], 'picture', r['kps']['figure']):.2f} px, other "
            f"{redraw_px(o['scene'], 'picture', r['kps']['figure'])} px;  figures equal {o['figures'] == g['figures']}")
        self.assertEqual(o["scene"], g["scene"])
        self.assertEqual(o["figures"], g["figures"])


# ---------------------------------------------------------------------------------------------------
# the parts of the result on their own
# ---------------------------------------------------------------------------------------------------

class TPartsOnTheirOwn(unittest.TestCase):
    def test_each_figure_scene_still_redraws(self):   # was pinned as a FINDING by an independent test writer; fixed
        """FINDING (scene_picture.py:340-341): with a shifted "feet" ground the figures' nodes are moved IN
        PLACE; each node dict is also inside that figure's own fit["scene"] (and fit["pair"]), whose camera
        is not moved, so got["figures"][i]["scene"] no longer redraws the picture. Measured before the fix (worst
        joint): given camera 4.2 px, lines camera 103.6 px, nearness only (pitched assumed camera) 277.8 px;
        with a point map (no shift) 0.1 px."""
        out = {}
        for kind in ("given", "near", "lines"):
            r = case(kind, self)
            f = r["got"]["figures"][0]
            out[kind] = redraw_px(f["scene"], f["camera"]["id"], r["kps"]["figure"])
        say(f"T   figure's own fit['scene'] redraw (worst px; None = not in the picture): {out}")
        for v in out.values():
            self.assertIsNotNone(v)
            self.assertLess(v, TOL_REDRAW_PX)

    def test_figure_scene_redraws_without_a_shift(self):
        r = case("points", self)
        f = r["got"]["figures"][0]
        self.assertLess(redraw_px(f["scene"], f["camera"]["id"], r["kps"]["figure"]), TOL_REDRAW_PX)

    def test_given_camera_and_points_measure_the_ground(self):   # was pinned as a FINDING by an independent test writer; fixed
        """FINDING (scene_picture.py:249-256): the docstring says a given camera's "ground is unknown unless
        `points` is given too", but with camera= the point-map branch is an `elif` and never runs: the ground
        is "feet" even when a point map is given. Measured before the fix: ground source 'feet'."""
        g = case("givenP", self)["got"]
        say(f"T   camera given + points: ground source {g['ground']['source']}, camera source {g['camera']['source']}")
        self.assertEqual(g["ground"]["source"], "points")

    def test_given_camera(self):
        r = case("given", self)
        g = r["got"]
        self.assertEqual(g["camera"]["source"], "given")
        self.assertTrue(any(a.startswith("camera: the record given") for a in g["assumed"]))
        self.assertEqual(sr.validate(g["scene"]), [])
        self.assertLess(redraw_px(g["scene"], "picture", r["kps"]["figure"]), TOL_REDRAW_PX)
        # the camera given keeps its lens: the same fov
        self.assertAlmostEqual(g["camera"]["fov"], r["meta"]["fov"], places=6)


# ---------------------------------------------------------------------------------------------------
# 16. bad input
# ---------------------------------------------------------------------------------------------------

class T16BadInput(unittest.TestCase):
    KP = {"neck": [400, 300], "l_shoulder": [450, 320], "r_shoulder": [350, 320], "l_hip": [430, 600], "r_hip": [370, 600]}

    def test_bad(self):
        for args, kw, word in (
                (((0, 100), [{"keypoints": self.KP}]), {}, "size"),
                (((W, H), "people"), {}, "read_openpose"),
                (((W, H), [{"kp": self.KP}]), {}, "keypoints"),
                (((W, H), [["not", "a", "dict"]]), {}, "keypoints"),
                (((W, H), [{"keypoints": self.KP}]), {"points": np.zeros((10, 10))}, "(H, W, 3)"),
                (((W, H), [{"keypoints": self.KP}]), {"points": np.zeros((10, 10, 2))}, "(H, W, 3)")):
            with self.assertRaises(ValueError, msg=(args, kw)) as cm:
                spi.scene_from_picture(*args, **kw)
            self.assertIn(word, str(cm.exception))

    def test_turnaround_without_figures(self):
        """Everyone left out: no figure, and turnaround says so."""
        got = spi.scene_from_picture((W, H), [{"keypoints": {"neck": [1.0, 1.0]}}])
        self.assertEqual(got["figures"], [])
        self.assertEqual(len(got["skipped"]), 1)
        with self.assertRaises(ValueError):
            spi.turnaround(got)


def tearDownModule():
    say("---- scene_picture_test numbers ----")
    for line in REPORT[:-1]:
        print("  " + line, file=sys.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
