"""Tests for priv/geometry/scene_lines.py: line segments -> vanishing points -> the camera.
Run as `python3 -I test/python/scene_lines_test.py` from the worktree root.

The truth is a known camera (a pose matrix built here from heading / pitch / roll, and a fov) looking
at axis-aligned boxes; the segments are that scene's own picture strokes (scene_lines.segments_of over
scene_project.draw). A recovered camera is compared with the truth UP TO the ambiguities lines cannot
resolve: which horizontal axis is x and which z, and the sign of each axis, so rotations are compared
as SETS of axis lines (each true axis line against the nearest recovered one). Every check that can be
vacuous asserts its sample count, and each property that could pass vacuously has a CONTROL that must
go red. A bar that is not met is kept as an expectedFailure carrying the measured number.
"""
import copy
import math
import os
import sys
import time
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from structural3d import scene_record as sr  # noqa: E402
from structural3d import scene_project as sp  # noqa: E402
from structural3d import scene_nd as nd  # noqa: E402
from structural3d import scene_lines as sl  # noqa: E402

# ---------------------------------------------------------------------------------------------------
# Named tolerances (the bars of the brief). Beside each, the worst value MEASURED
# (Python 3.12.3 / numpy 2.5.4) with the seeds below; none was loosened to pass.
# ---------------------------------------------------------------------------------------------------
#: T1 clean: focal length, relative, median. Measured median 4.4e-16.
TOL_F_MED_CLEAN = 0.03
#: T1 clean: focal length, relative, worst kept case. Measured worst 1.7e-15.
TOL_F_WORST_CLEAN = 0.10
#: T1 clean: rotation (sets of axis lines), degrees, median. Measured median 8.5e-7, worst 1.5e-6.
TOL_ROT_MED_CLEAN = 1.0
#: T1 clean: pitch, degrees (every case). Measured worst 2.8e-14.
TOL_PITCH_CLEAN = 1.0
#: T1 clean three-point: f_spread of the three raw pair estimates. Measured worst 1.3e-3 (38 of 39 cases
#: under 3e-14; one has a stray segment lying between two families, within 2 degrees of both).
#: (On T2's noisy input the spread is a median 0.064, worst 1.09: f_pairs is a diagnostic, not the answer.)
TOL_F_SPREAD_CLEAN = 0.01
#: T2 noisy (sigma 1 px + 30 % outliers): focal, relative, median. Measured median 0.0113 (p90 0.041, worst 0.135).
TOL_F_MED_NOISY = 0.06
#: T2 noisy: rotation, degrees, median. Measured median 0.40 (p90 1.2, worst 4.0).
TOL_ROT_MED_NOISY = 2.0
#: T2: outright failure = raise or rotation > this. Measured failures 0 / 40.
FAIL_ROT_DEG = 15.0
#: T2: allowed outright-failure fraction. Measured 0.0.
MAX_FAIL_FRAC = 0.10
#: T3: the one-point vanishing point against the truth, px. Measured worst 3.4e-13.
TOL_ONE_POINT_PX = 3.0
#: T4: support fraction of the strongest point among random segments. Measured worst 0.113.
MAX_RANDOM_SUPPORT = 0.25
#: T4: mirrored heading (mod 90) against 90 - heading, degrees. Measured worst 4.3e-14.
TOL_MIRROR_DEG = 0.1
#: T5: kernel round trip, fraction of the picture diagonal. Measured worst 0.0 (sp rounds to 3 decimals; 99 ends).
TOL_RT_DIAG = 0.01
#: T5: only axis ends within this many diagonals of the centre are compared
RT_WITHIN_DIAG = 3.0
#: T5: scene_nd.camera_from_vanishing_points fed the recovered camera's own "vanishing", three-point:
#: max |R difference| and relative f. Measured worst 1.2e-14 (77 cases, T1 + T2).
TOL_KERNEL_3PT = 1e-9
#: ... two-point: the kernel makes the third axis EXACTLY parallel and moves the principal point onto
#: the line between the two points, so the camera turns. Degrees. Measured worst 0.84 (3 cases).
TOL_KERNEL_2PT_DEG = 1.5

N_CASES = 40
SEED_CASES = 20261125
SEED_NOISE = 1125


def true_R(heading, pitch, roll):
    """scene_nd's R (rows: right, down, forward in world) for a camera turned `heading` from -z toward
    +x, `pitch` degrees below horizontal (positive = looking down) and rolled `roll` about forward."""
    h, p = math.radians(heading), math.radians(pitch)
    fwd = np.array([math.sin(h) * math.cos(p), -math.sin(p), -math.cos(h) * math.cos(p)])
    R, _ = nd.look_at([0, 0, 0], fwd, up=[0, 1, 0])
    r = math.radians(roll)
    Rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    return Rz @ R


def box_scene(rng, R, fov, size, n_boxes, eye=(0.0, 1.6, 0.0)):
    """n_boxes axis-aligned boxes in front of the camera (centres on rays through the inner 70 % of the
    picture, 5..20 units away), and the record camera "main" that is the truth."""
    w, h = size
    cam = nd.Camera(R=R, c=np.array(eye), fov=fov, size=size)
    nodes = []
    for k in range(n_boxes):
        q = np.array([rng.uniform(0.15, 0.85) * w, rng.uniform(0.15, 0.85) * h])
        o, d = cam.unproject(q)
        X = o + d * rng.uniform(5, 20)
        nodes.append(sr.node(f"box{k}", shape=sr.box(rng.uniform(0.5, 3.0, 3).tolist()), translate=X.tolist()))
    rec = {"id": "main", "pose": {"eye": list(eye), "matrix": R.tolist()}, "lens": "gnomonic", "fov": fov,
           "image": {"w": w, "h": h}}
    return sr.scene(nodes=nodes, cameras=[rec]), cam


def make_cases(seed, count):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        heading = rng.uniform(10, 80) + 90 * int(rng.integers(0, 4))
        pitch = rng.uniform(-5, 30)
        roll = rng.uniform(-3, 3)
        fov = rng.uniform(35, 90)
        size = (832, 1216) if rng.random() < 0.5 else (1216, 832)
        R = true_R(heading, pitch, roll)
        sc, cam = box_scene(rng, R, fov, size, int(rng.integers(4, 9)))
        out.append({"heading": heading, "pitch": pitch, "roll": roll, "fov": fov, "size": size, "R": R,
                    "f": cam.f, "scene": sc, "segs": sl.segments_of(sc, "main")})
    return out


def rot_err_deg(R_true, R_rec):
    """The largest angle between a true camera-frame axis line and the nearest recovered one: the two
    rotations compared as SETS of axis lines (axis labels and signs are not recoverable from lines)."""
    worst = 0.0
    for a in range(3):
        c = float(np.abs(R_rec.T @ R_true[:, a]).max())
        worst = max(worst, math.degrees(math.acos(min(1.0, c))))
    return worst


def rec_R(result):
    return np.array(result["camera"]["pose"]["matrix"], dtype=float)


def noisy(segs, size, rng, sigma=1.0, outlier_frac=0.3):
    w, h = size
    S = np.asarray(segs, dtype=float) + rng.normal(0, sigma, (len(segs), 4))
    n_out = int(round(outlier_frac * len(segs)))
    out = []
    while len(out) < n_out:
        a = rng.uniform([0, 0], [w, h])
        ang = rng.uniform(0, np.pi)
        b = a + rng.uniform(20, 300) * np.array([math.cos(ang), math.sin(ang)])
        if 0 <= b[0] <= w and 0 <= b[1] <= h:
            out.append([a[0], a[1], b[0], b[1]])
    return np.vstack([S, out]).tolist(), n_out


def stats(v):
    v = np.asarray(v, dtype=float)
    return float(np.median(v)), float(np.percentile(v, 90)), float(v.max())


def run_cases(cases, noise_seed=None):
    """[(case, result or None, error message or None, n outliers)]"""
    rng = None if noise_seed is None else np.random.default_rng(noise_seed)
    out = []
    for c in cases:
        segs, n_out = (c["segs"], 0) if rng is None else noisy(c["segs"], c["size"], rng)
        try:
            out.append((c, sl.camera_from_segments(segs, c["size"]), None, n_out, segs))
        except ValueError as e:
            out.append((c, None, str(e), n_out, segs))
    return out


_CACHE = {}


def clean_runs():
    if "clean" not in _CACHE:
        _CACHE["cases"] = make_cases(SEED_CASES, N_CASES)
        _CACHE["clean"] = run_cases(_CACHE["cases"])
    return _CACHE["clean"]


def noisy_runs():
    if "noisy" not in _CACHE:
        clean_runs()
        _CACHE["noisy"] = run_cases(_CACHE["cases"], SEED_NOISE)
    return _CACHE["noisy"]


def report(name, rows):
    """Print the measured numbers (they are what the tolerances above were set from)."""
    print(f"\n  {name}: " + "; ".join(f"{k} median {a:.3g} p90 {b:.3g} worst {c:.3g}" for k, (a, b, c) in rows),
          file=sys.stderr)


# ---------------------------------------------------------------------------------------------------
class T1Clean(unittest.TestCase):
    """>= 40 random cameras, clean segments: f, rotation, pitch against the truth."""

    def test_focal_rotation_pitch(self):
        runs = clean_runs()
        self.assertGreaterEqual(len(runs), N_CASES)
        kept = [(c, r) for c, r, e, _, _ in runs if r is not None and rot_err_deg(c["R"], rec_R(r)) <= FAIL_ROT_DEG]
        self.assertEqual(len(kept), len(runs), [e for _, r, e, _, _ in runs if r is None])
        fe = [abs(r["f"] / c["f"] - 1) for c, r in kept]
        re_ = [rot_err_deg(c["R"], rec_R(r)) for c, r in kept]
        pe = [abs(r["pitch_deg"] - c["pitch"]) for c, r in kept]
        report("T1 clean", [("f rel", stats(fe)), ("rot deg", stats(re_)), ("pitch deg", stats(pe))])
        self.assertLess(np.median(fe), TOL_F_MED_CLEAN)
        self.assertLess(max(fe), TOL_F_WORST_CLEAN)
        self.assertLess(np.median(re_), TOL_ROT_MED_CLEAN)
        self.assertLess(max(pe), TOL_PITCH_CLEAN)
        # the cases really span the brief's ranges, both picture shapes, and more than one kind
        hs = [c["heading"] % 90 for c, _ in kept]
        self.assertTrue(min(hs) >= 10 and max(hs) <= 80 and max(hs) - min(hs) > 40)
        self.assertEqual({tuple(c["size"]) for c, _ in kept}, {(832, 1216), (1216, 832)})
        self.assertGreater(min(len(c["segs"]) for c, _ in kept), 20)

    def test_control_metrics_go_red(self):
        """CONTROL: a 2-degree turn of the true camera, and a 5 % longer f, are caught by the same metrics."""
        c, r, _, _, _ = clean_runs()[0]
        turn = nd.rot_axis_angle([0.3, 1.0, 0.2], math.radians(2.0))
        self.assertGreater(rot_err_deg(c["R"], c["R"] @ turn), TOL_ROT_MED_CLEAN)
        self.assertGreater(abs(1.05 * c["f"] / c["f"] - 1), TOL_F_MED_CLEAN)
        # and the axis-set comparison really is label/sign-free: a relabelled recovered camera scores 0
        P = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], dtype=float)
        self.assertLess(rot_err_deg(c["R"], c["R"] @ P), 1e-6)

    def test_result_shape(self):
        c, r, _, _, _ = clean_runs()[0]
        for k in ("camera", "f", "fov", "pitch_deg", "roll_deg", "kind", "axes", "vanishing", "residual_deg",
                  "assumed", "points"):
            self.assertIn(k, r)
        self.assertEqual(r["camera"]["lens"], "gnomonic")
        self.assertEqual(r["camera"]["pose"]["eye"], [0.0, 1.6, 0.0])
        self.assertEqual(r["camera"]["image"], {"w": c["size"][0], "h": c["size"][1]})
        self.assertEqual(set(r["axes"]), {"x", "y", "z"})
        self.assertTrue(any("principal point" in a for a in r["assumed"]))
        self.assertTrue(any("square pixels" in a for a in r["assumed"]))
        self.assertEqual(sr.validate(sr.scene(nodes=[], cameras=[r["camera"]])), [])
        # the vertical family is y and its + end points up the page
        y = r["axes"]["y"]
        self.assertIsNotNone(y)
        d = r["points"]["points"][y]["direction"]
        self.assertGreater(abs(d[1]), abs(d[0]))
        # f_pairs: a three-point case gives three pair estimates that agree
        three = [r for _, r, _, _, _ in clean_runs() if r is not None and r["kind"] == "three-point"]
        self.assertGreater(len(three), 10)
        for r3 in three:
            self.assertEqual(len(r3["f_pairs"]), 3)
            self.assertLess(r3["f_spread"], TOL_F_SPREAD_CLEAN)


class T2Noisy(unittest.TestCase):
    """Endpoint noise sigma 1 px and 30 % random extra segments."""

    def test_focal_rotation_failures(self):
        runs = noisy_runs()
        self.assertEqual(len(runs), N_CASES)
        fails, fe, re_, pe = 0, [], [], []
        for c, r, e, _, _ in runs:
            if r is None:
                fails += 1
                continue
            rot = rot_err_deg(c["R"], rec_R(r))
            if rot > FAIL_ROT_DEG:
                fails += 1
                continue
            fe.append(abs(r["f"] / c["f"] - 1))
            re_.append(rot)
            pe.append(abs(r["pitch_deg"] - c["pitch"]))
        report("T2 noisy", [("f rel", stats(fe)), ("rot deg", stats(re_)), ("pitch deg", stats(pe))])
        print(f"  T2 outright failures: {fails} / {len(runs)}", file=sys.stderr)
        self.assertLessEqual(fails / len(runs), MAX_FAIL_FRAC)
        self.assertLess(np.median(fe), TOL_F_MED_NOISY)
        self.assertLess(np.median(re_), TOL_ROT_MED_NOISY)

    def test_control_noise_and_outliers_are_real(self):
        """CONTROL: the noisy input differs from the clean by about 1 px per coordinate, and 30 % of
        it is outliers; otherwise T2 would only repeat T1."""
        for c, r, _, n_out, segs in noisy_runs()[:5]:
            n = len(c["segs"])
            self.assertEqual(n_out, round(0.3 * n))
            self.assertEqual(len(segs), n + n_out)
            d = np.asarray(segs[:n]) - np.asarray(c["segs"])
            self.assertTrue(0.8 < float(d.std()) < 1.2, float(d.std()))
            self.assertGreater(r["residual_deg"], 0.05)   # clean fits are 0


class T3OnePoint(unittest.TestCase):
    """The camera looks straight down -z: one finite point, f not measurable."""

    def setUp(self):
        self.rng = np.random.default_rng(7)

    def _case(self, fov, size):
        R = true_R(0.0, 0.0, 0.0)
        sc, cam = box_scene(self.rng, R, fov, size, 6)
        return sl.segments_of(sc, "main"), cam

    def test_one_point(self):
        n = 0
        for fov in (40.0, 70.0):
            for size in ((1216, 832), (832, 1216)):
                segs, cam = self._case(fov, size)
                truth = cam.vanishing(np.array([0, 0, -1.0]))
                for hint in (None, fov, 30.0):
                    r = sl.camera_from_segments(segs, size, fov_hint=hint)
                    n += 1
                    self.assertEqual(r["kind"], "one-point")
                    self.assertFalse(r["f_measured"])
                    self.assertIsNotNone(r["vanishing"]["-z"])
                    self.assertLess(np.linalg.norm(np.array(r["vanishing"]["-z"]) - truth), TOL_ONE_POINT_PX)
                    finite = [p for p in r["points"]["points"] if p["finite"]]
                    self.assertEqual(len(finite), 1)
                    self.assertLess(np.linalg.norm(np.array(finite[0]["at"]) - truth), TOL_ONE_POINT_PX)
                    self.assertTrue(any("focal length could not be measured" in a for a in r["assumed"]))
                    want = sl.DEFAULT_FOV if hint is None else hint
                    self.assertAlmostEqual(r["fov"], want, places=6)
                    src = "default of 50" if hint is None else f"fov_hint = {hint:g}"
                    self.assertTrue(any(src in a for a in r["assumed"]), r["assumed"])
                    self.assertLess(rot_err_deg(cam.R, rec_R(r)), 1e-6)
        self.assertEqual(n, 12)

    def test_control_hint_changes_answer(self):
        """CONTROL: the fov_hint check above is not vacuous: different hints give different f."""
        segs, _ = self._case(55.0, (1216, 832))
        a = sl.camera_from_segments(segs, (1216, 832), fov_hint=30.0)
        b = sl.camera_from_segments(segs, (1216, 832), fov_hint=80.0)
        self.assertGreater(abs(a["f"] - b["f"]), 100)

    def test_control_two_point_is_measured(self):
        """CONTROL: the same scene turned 30 degrees is NOT one-point and its f IS measured (no assumption)."""
        R = true_R(30.0, 0.0, 0.0)
        sc, cam = box_scene(self.rng, R, 55.0, (1216, 832), 6)
        r = sl.camera_from_segments(sl.segments_of(sc, "main"), (1216, 832), fov_hint=80.0)
        self.assertEqual(r["kind"], "two-point")
        self.assertTrue(r["f_measured"])
        self.assertAlmostEqual(r["f"] / cam.f, 1.0, places=6)
        self.assertFalse(any("could not be measured" in a for a in r["assumed"]))


class T4Controls(unittest.TestCase):

    def test_random_segments_have_no_structure(self):
        rng = np.random.default_rng(99)
        n_runs, worst = 0, 0.0
        for trial in range(10):
            size = (832, 1216)
            S = []
            while len(S) < 80:
                a = rng.uniform([0, 0], size)
                ang = rng.uniform(0, np.pi)
                b = a + rng.uniform(20, 300) * np.array([math.cos(ang), math.sin(ang)])
                S.append([a[0], a[1], b[0], b[1]])
            n_runs += 1
            try:
                vp = sl.vanishing_points(S, size)
            except ValueError:
                continue
            top = max([p["support"] for p in vp["points"]] or [0]) / len(S)
            worst = max(worst, top)
            self.assertLess(top, MAX_RANDOM_SUPPORT)
        self.assertEqual(n_runs, 10)
        print(f"\n  T4 random: strongest support fraction worst {worst:.3f}", file=sys.stderr)

    def test_control_structured_support_is_high(self):
        """CONTROL: real structure clears the same 25 % bar, so the random check can go red."""
        c, _, _, _, _ = clean_runs()[0]
        vp = sl.vanishing_points(c["segs"], c["size"])
        self.assertGreater(vp["points"][0]["support"] / len(c["segs"]), MAX_RANDOM_SUPPORT)

    def test_mirror(self):
        """x -> W - x: heading (mod 90) becomes 90 - heading, roll changes sign, f and pitch stay."""
        n = 0
        worst = 0.0
        for c, r, _, _, _ in clean_runs()[:12]:
            h0 = c["heading"] % 90
            if abs(h0 - 45) < 5:
                continue
            w = c["size"][0]
            S = np.array(c["segs"])
            S[:, [0, 2]] = w - S[:, [0, 2]]
            m = sl.camera_from_segments(S.tolist(), c["size"])
            hm = m["heading_deg"] % 90
            worst = max(worst, abs(hm - (90 - h0)))
            self.assertLess(abs(hm - (90 - h0)), TOL_MIRROR_DEG)
            self.assertLess(abs((r["heading_deg"] % 90) - h0), TOL_MIRROR_DEG)
            # CONTROL: the mirrored heading is really different from the unmirrored one
            self.assertGreater(abs(hm - h0), 8.0)
            self.assertAlmostEqual(m["roll_deg"], -r["roll_deg"], places=4)
            self.assertAlmostEqual(m["pitch_deg"], r["pitch_deg"], places=4)
            self.assertAlmostEqual(m["f"], r["f"], delta=1e-6 * r["f"])
            n += 1
        self.assertGreaterEqual(n, 8)

    def test_deterministic_and_input_untouched(self):
        c, _, _, _, segs_noisy = noisy_runs()[3]
        lst = copy.deepcopy(segs_noisy)
        arr = np.array(segs_noisy)
        arr0 = arr.copy()
        a = sl.vanishing_points(lst, c["size"], seed=5)
        b = sl.vanishing_points(lst, c["size"], seed=5)
        cc = sl.vanishing_points(arr, c["size"], seed=5)
        self.assertEqual(a, b)
        self.assertEqual(a, cc)
        self.assertEqual(lst, segs_noisy)
        self.assertTrue(np.array_equal(arr, arr0))
        # every segment is in exactly one place: one point's members, or unassigned
        allm = sorted(sum((p["members"] for p in a["points"]), []) + a["unassigned"])
        self.assertEqual(allm, list(range(len(lst))))
        self.assertEqual(a["segments"], len(lst))
        for p in a["points"]:
            self.assertEqual(p["support"], len(p["members"]))
            self.assertGreaterEqual(p["support"], 4)
        lengths = [p["length"] for p in a["points"]]
        self.assertEqual(lengths, sorted(lengths, reverse=True))

    def test_control_seed_matters(self):
        """CONTROL: the determinism check is not vacuous: the sampler really uses the seed (on hard,
        noisy input different seeds pick different RANSAC samples, so SOME result differs)."""
        diffs = 0
        for c, _, _, _, segs in noisy_runs()[:10]:
            a = sl.vanishing_points(segs, c["size"], seed=1)
            b = sl.vanishing_points(segs, c["size"], seed=2)
            diffs += a != b
        self.assertGreater(diffs, 0)

    def test_far_point_is_not_finite(self):
        """Parallel lines (pitch 0: the verticals): their point is not finite, `at` None, direction up-down."""
        segs = [[100 + 40 * k, 100, 100 + 40 * k, 600] for k in range(6)]
        vp = sl.vanishing_points(segs, (832, 1216))
        self.assertEqual(len(vp["points"]), 1)
        p = vp["points"][0]
        self.assertFalse(p["finite"])
        self.assertIsNone(p["at"])
        self.assertAlmostEqual(abs(p["direction"][1]), 1.0, places=9)
        # CONTROL: lines converging 20 diagonals away are finite (inside the 50-diagonal rule)
        far = np.array([416.0, 608.0 - 20 * math.hypot(832, 1216)])
        segs2 = []
        for k in range(6):
            x0 = 100 + 120 * k
            a = np.array([x0, 900.0])
            b = a + 300 * (far - a) / np.linalg.norm(far - a)
            segs2.append([*a, *b])
        p2 = sl.vanishing_points(segs2, (832, 1216))["points"][0]
        self.assertTrue(p2["finite"])
        self.assertLess(np.linalg.norm(np.array(p2["at"]) - far), 1e-3 * np.linalg.norm(far))

    def test_errors(self):
        with self.assertRaisesRegex(ValueError, "too few"):
            sl.camera_from_segments([[0, 0, 10, 10]] * 3, (100, 100))
        with self.assertRaisesRegex(ValueError, "no vanishing point"):
            rng = np.random.default_rng(3)
            sl.camera_from_segments([[*rng.uniform(0, 100, 2), *rng.uniform(0, 100, 2)] for _ in range(9)],
                                    (100, 100))
        with self.assertRaisesRegex(ValueError, "zero length"):
            sl.vanishing_points([[1, 1, 1, 1]], (100, 100))
        with self.assertRaisesRegex(ValueError, r"\[x0, y0, x1, y1\]"):
            sl.vanishing_points([[1, 2, 3]], (100, 100))
        with self.assertRaisesRegex(ValueError, "non-finite"):
            sl.vanishing_points([[1, 2, 3, float("nan")]], (100, 100))
        with self.assertRaisesRegex(ValueError, r"\(w, h\)"):
            sl.vanishing_points([[1, 2, 3, 4]], (100,))
        with self.assertRaisesRegex(ValueError, "'x', 'y' or 'z'"):
            sl.camera_from_segments([[0, 0, 10, 10]] * 9, (100, 100), up="w")


class T5RoundTrip(unittest.TestCase):
    """scene_project.vanishing_points of the RECOVERED record camera, against the true camera's."""

    def test_round_trip(self):
        n_cases, n_ends, worst = 0, 0, 0.0
        for c, r, _, _, _ in clean_runs():
            sc = copy.deepcopy(c["scene"])
            sc["cameras"].append(r["camera"])
            true = sp.vanishing_points(sc, "main")
            got = sp.vanishing_points(sc, "recovered")
            diag = math.hypot(*c["size"])
            ctr = np.array(c["size"]) / 2.0
            rec_pts = [np.array(v) for v in got.values() if v is not None]
            for k, v in true.items():
                if v is None or np.linalg.norm(np.array(v) - ctr) > RT_WITHIN_DIAG * diag:
                    continue
                d = min(np.linalg.norm(q - np.array(v)) for q in rec_pts) / diag
                worst = max(worst, d)
                self.assertLess(d, TOL_RT_DIAG, (k, v))
                n_ends += 1
            n_cases += 1
        self.assertEqual(n_cases, N_CASES)
        self.assertGreater(n_ends, 2 * N_CASES)
        print(f"\n  T5 round trip: {n_ends} axis ends over {n_cases} cases, worst {worst:.3g} of the diagonal",
              file=sys.stderr)

    def test_kernel_rebuilds_recovered_camera(self):
        """scene_nd.camera_from_vanishing_points(result["vanishing"], size) gives back the recovered camera:
        exactly for three-point; for two-point only to within the snap described at TOL_KERNEL_2PT_DEG."""
        n3 = n2 = 0
        for c, r, _, _, _ in clean_runs() + noisy_runs():
            if r is None:
                continue
            k = nd.camera_from_vanishing_points(r["vanishing"], size=c["size"])
            if r["kind"] == "three-point":
                self.assertLess(np.abs(k.R - rec_R(r)).max(), TOL_KERNEL_3PT)
                self.assertLess(abs(k.f / r["f"] - 1), TOL_KERNEL_3PT)
                n3 += 1
            elif r["kind"] == "two-point":
                self.assertLess(rot_err_deg(rec_R(r), k.R), TOL_KERNEL_2PT_DEG)
                n2 += 1
        self.assertGreater(n3, 50)
        self.assertGreater(n2, 0)

    def test_control_turned_camera_misses(self):
        """CONTROL: the true camera turned by 2 degrees misses the 1 % bar on some axis end."""
        c, r, _, _, _ = clean_runs()[1]
        sc = copy.deepcopy(c["scene"])
        cam = copy.deepcopy(r["camera"])
        cam["pose"]["matrix"] = (nd.rot_axis_angle([0, 0, 1.0], math.radians(2.0)) @ rec_R(r)).tolist()
        sc["cameras"].append(cam)
        true = sp.vanishing_points(sc, "main")
        got = [np.array(v) for v in sp.vanishing_points(sc, "recovered").values() if v is not None]
        diag = math.hypot(*c["size"])
        ds = [min(np.linalg.norm(q - np.array(v)) for q in got) / diag for v in true.values() if v is not None
              and np.linalg.norm(np.array(v) - np.array(c["size"]) / 2) < RT_WITHIN_DIAG * diag]
        self.assertGreater(len(ds), 0)
        self.assertGreater(max(ds), TOL_RT_DIAG)


class SegmentsOf(unittest.TestCase):

    def test_clipped_and_min_length(self):
        c, _, _, _, _ = clean_runs()[0]
        w, h = c["size"]
        S = np.array(sl.segments_of(c["scene"], "main", min_px=8.0))
        self.assertGreater(len(S), 20)
        self.assertTrue(np.all((S[:, [0, 2]] >= -1e-9) & (S[:, [0, 2]] <= w + 1e-9)))
        self.assertTrue(np.all((S[:, [1, 3]] >= -1e-9) & (S[:, [1, 3]] <= h + 1e-9)))
        self.assertTrue(np.all(np.hypot(S[:, 2] - S[:, 0], S[:, 3] - S[:, 1]) >= 8.0))
        # CONTROL: a larger min_px drops some
        self.assertLess(len(sl.segments_of(c["scene"], "main", min_px=200.0)), len(S))


class Cautions(unittest.TestCase):
    """`reliable` / `cautions`, added after real photographs gave small residuals and
    focal lengths anywhere between 517 and 3151 px. Three things must be said, and a clean case must stay clean."""

    def test_clean_three_point_cases_are_reliable(self):
        rows = [r for c, r, _e, _n, _s in clean_runs() if r is not None and r["kind"] == "three-point"]
        self.assertGreaterEqual(len(rows), 15)
        clean = [r for r in rows if r["reliable"]]
        # measured: 39 of 39 three-point cases reliable (and all 40 clean cases of any kind)
        self.assertEqual(len(clean), len(rows), [r["cautions"] for r in rows if not r["reliable"]][:3])
        for r in clean:
            self.assertEqual(r["cautions"], [])

    def test_an_assumed_focal_length_is_a_caution(self):
        rng = np.random.default_rng(7)
        sc, _cam = box_scene(rng, true_R(0.0, 0.0, 0.0), 50.0, (832, 1216), 6)
        r = sl.camera_from_segments(sl.segments_of(sc, "main"), (832, 1216))
        self.assertEqual(r["kind"], "one-point")
        self.assertFalse(r["reliable"])
        self.assertTrue(any("assumed, not measured" in c for c in r["cautions"]), r["cautions"])

    def test_a_picture_that_is_mostly_something_else_is_a_caution(self):
        """Three structured segments in ten: the camera found is still the scene's, and it says most lines are not its."""
        c = make_cases(5, 1)[0]
        rng = np.random.default_rng(11)
        W, H = c["size"]
        junk = []
        while len(junk) < int(2.4 * len(c["segs"])):
            x0, y0 = rng.uniform(0, W), rng.uniform(0, H)
            a, L = rng.uniform(0, math.pi), rng.uniform(40, 200)
            junk.append([x0, y0, x0 + L * math.cos(a), y0 + L * math.sin(a)])
        r = sl.camera_from_segments(list(c["segs"]) + junk, c["size"])
        self.assertFalse(r["reliable"])
        self.assertTrue(any("segments agree with this camera" in t for t in r["cautions"]), r["cautions"])
        # the control: the same scene's own segments alone raise no such caution
        r0 = sl.camera_from_segments(c["segs"], c["size"])
        self.assertFalse(any("segments agree with this camera" in t for t in r0["cautions"]), r0["cautions"])


if __name__ == "__main__":
    t0 = time.time()
    prog = unittest.main(verbosity=2, exit=False)
    print(f"runtime {time.time() - t0:.1f} s", file=sys.stderr)
    sys.exit(0 if prog.result.wasSuccessful() else 1)
