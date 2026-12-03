"""Tests for priv/geometry/scene_camera.py: a point map -> the focal length, the ground plane, and the
camera standing over it. Run as `python3 test/python/scene_camera_test.py` from
the worktree root.

The truth is a known camera (scene_nd's Camera.look_at, then rolled about its forward axis) over the
plane y = 0; the point map is made here by casting each map pixel's ray (Camera.unproject) against flat
parallelograms (a finite floor, a table top, a wall, a ramp, the faces of a box standing in for a
figure) and taking the nearest hit, in the camera's frame. True pitch and roll come from the camera's
R through scene_lines's own formulas, and for a handful of cameras scene_lines.camera_from_segments is
run on a box scene seen by the SAME camera: the control that both modules mean the same thing by pitch
and roll. Every property that could pass vacuously has a control that must go red.
"""
import math
import os
import sys
import time
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from structural3d import scene_nd as nd  # noqa: E402
from structural3d import scene_record as sr  # noqa: E402
from structural3d import scene_project as sp  # noqa: E402
from structural3d import scene_lines as sl  # noqa: E402
from structural3d import scene_camera as scam  # noqa: E402

# ---------------------------------------------------------------------------------------------------
# Named bars. Beside each, the value MEASURED (Python 3.12.3 / numpy 2.5.4) with the
# seeds below; none was loosened to pass.
# ---------------------------------------------------------------------------------------------------
#: clean: pitch and roll, degrees, every case (brief). Measured worst 2.1e-14 (pitch), 6.0e-14 (roll).
TOL_ANGLE_CLEAN = 0.05
#: clean: height and f, relative, every case (brief). Measured worst 1.7e-14 (height), 4.4e-16 (f).
TOL_REL_CLEAN = 1e-3
#: noisy: median |pitch error|, degrees (brief). Measured median 0.092, p90 0.63, worst 2.3.
TOL_PITCH_NOISY_MED = 1.5
#: noisy: median |roll error|, degrees (not in the brief; kept at the same bar). Measured median 0.33,
#: p90 2.1, worst 3.3.
TOL_ROLL_NOISY_MED = 1.5
#: noisy: height / (true height * scale error) within this, median (the depth noise and warp move it).
#: Measured median 0.0058, p90 0.015, worst 0.043.
TOL_HEIGHT_SCALE_MED = 0.03
#: round trip: projected pixel against its own pixel, pixels (brief)
TOL_RT_PX = 1e-6
#: scene_lines agreement on pitch / roll, degrees (scene_lines_test's TOL_PITCH_CLEAN)
TOL_LINES_DEG = 1.0

N_CASES = 30
SEED_CASES = 20261129
SEED_NOISE = 1129
SIZES = ((640, 480), (480, 640))
MAP_DIV = 4                      # map resolution = picture / MAP_DIV (160 x 120)
FLOOR_HALF = 60.0                # the floor is the square |x|, |z| <= this


# ---------- the truth ----------

def roll_fwd_pitch(heading, pitch, roll, eye, fov, size):
    """Camera.look_at along heading / pitch (degrees, scene_lines's conventions), then rolled `roll`
    degrees about its forward axis."""
    hd, p = math.radians(heading), math.radians(pitch)
    fwd = np.array([math.sin(hd) * math.cos(p), -math.sin(p), -math.cos(hd) * math.cos(p)])
    cam = nd.Camera.look_at(eye, np.asarray(eye) + fwd, fov=fov, size=size)
    r = math.radians(roll)
    Rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    return cam.with_(R=Rz @ cam.R)


def lines_angles(R):
    """pitch, roll exactly as scene_lines.camera_from_segments computes them (y up)."""
    upv = np.array([0.0, 1.0, 0.0])
    fwd, rgt, dwn = R[2], R[0], R[1]
    pitch = math.degrees(math.asin(float(np.clip(-fwd @ upv, -1, 1))))
    roll = math.degrees(math.atan2(float(rgt @ upv), float(-dwn @ upv)))
    return pitch, roll


# ---------- the point map ----------

def quad(q, a, b, label):
    return (np.asarray(q, float), np.asarray(a, float), np.asarray(b, float), label)


def floor_quad(half=FLOOR_HALF, label="floor"):
    return quad([-half, 0, -half], [2 * half, 0, 0], [0, 0, 2 * half], label)


def hrect(y, x0, x1, z0, z1, label):
    return quad([x0, y, z0], [x1 - x0, 0, 0], [0, 0, z1 - z0], label)


def box_quads(lo, hi, label):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    dx, dy, dz = hi - lo
    X, Y, Z = np.array([dx, 0, 0]), np.array([0, dy, 0]), np.array([0, 0, dz])
    return [quad(lo, X, Z, label), quad(lo + Y, X, Z, label), quad(lo, X, Y, label), quad(lo + Z, X, Y, label),
            quad(lo, Y, Z, label), quad(lo + X, Y, Z, label)]


def cast(cam, quads, div=MAP_DIV, size=None):
    """(points (H, W, 3) camera frame, labels (H, W) of str or ''): nearest hit per map pixel."""
    w, h = cam.size if size is None else size
    W, H = int(round(w / div)), int(round(h / div))
    u = (np.arange(W) + 0.5) * w / W
    v = (np.arange(H) + 0.5) * h / H
    q = np.stack(np.meshgrid(u, v), axis=-1)
    o, d = cam.unproject(q)
    tbest = np.full((H, W), np.inf)
    lab = np.full((H, W), "", dtype=object)
    for Q, A, B, name in quads:
        n = np.cross(A, B)
        den = d @ n
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((Q - o) @ n) / den
        Xh = o + t[..., None] * d
        rel = Xh - Q
        bn, na = np.cross(B, n), np.cross(n, A)
        a = rel @ bn / (A @ bn)
        b = rel @ na / (B @ na)
        with np.errstate(invalid="ignore"):
            hit = np.isfinite(t) & (t > 1e-9) & (a >= 0) & (a <= 1) & (b >= 0) & (b <= 1) & (t < tbest)
        tbest[hit] = t[hit]
        lab[hit] = name
    X = o + np.where(np.isfinite(tbest), tbest, np.nan)[..., None] * d
    return cam.to_camera(X), lab


def figure_on_floor(cam):
    """A 0.5 x 1.7 x 0.3 box standing where the ray through (0.5 w, 0.6 h) meets the floor, pushed out to
    at least 2.5 + 2 x the eye height from the eye along the ground (so that it is clutter, not the
    picture), if that ray meets the floor at all."""
    w, h = cam.size
    o, d = cam.unproject(np.array([0.5 * w, 0.6 * h]))
    if d[1] >= -1e-6:
        return []
    t = -o[1] / d[1]
    X = o + t * d
    g = np.array([X[0] - o[0], 0.0, X[2] - o[2]])
    dist = float(np.linalg.norm(g))
    least = 2.5 + 2.0 * o[1]
    if dist < least:
        X = np.array([o[0], 0.0, o[2]]) + g / max(dist, 1e-9) * least
    if max(abs(X[0]), abs(X[2])) > FLOOR_HALF - 1:
        return []
    return box_quads([X[0] - 0.25, 0, X[2] - 0.15], [X[0] + 0.25, 1.7, X[2] + 0.15], "figure")


def make_cases(seed, count):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        pitch = rng.uniform(-5, 60)
        roll = rng.uniform(-10, 10)
        height = rng.uniform(0.5, 3.0)
        fov = rng.uniform(30, 80)
        heading = rng.uniform(0, 360)
        size = SIZES[int(rng.integers(0, 2))]
        cam = roll_fwd_pitch(heading, pitch, roll, [0.0, height, 0.0], fov, size)
        P, lab = cast(cam, [floor_quad()] + figure_on_floor(cam))
        tp, tr = lines_angles(cam.R)
        out.append({"cam": cam, "P": P, "lab": lab, "pitch": tp, "roll": tr, "height": height, "f": cam.f,
                    "size": size, "pitch_in": pitch, "roll_in": roll})
    return out


def warp(shape, rng, amp):
    H, W = shape
    uu, vv = np.meshgrid((np.arange(W) + 0.5) / W, (np.arange(H) + 0.5) / H)
    kx, ky = rng.uniform(0.3, 1.0, 2) * rng.choice([-1, 1], 2)
    return amp * np.sin(2 * np.pi * (kx * uu + ky * vv) + rng.uniform(0, 2 * np.pi))


def corrupt(P, rng, rel_sigma=0.015, warp_amp=0.02, scale=1.0):
    """Depth noise along each ray: relative white noise, a smooth low-frequency warp, a scale error."""
    k = (1 + rel_sigma * rng.standard_normal(P.shape[:2]) + warp(P.shape[:2], rng, warp_amp)) * scale
    return P * k[..., None]


def stats(v):
    v = np.abs(np.asarray(v, dtype=float))
    return float(np.median(v)), float(np.percentile(v, 90)), float(v.max())


def report(title, rows):
    print(f"\n  SUMMARY {title}: " + "; ".join(f"{k} median {a:.3g} p90 {b:.3g} worst {c:.3g}" for k, (a, b, c) in rows))


_CASES = None


def cases():
    global _CASES
    if _CASES is None:
        _CASES = make_cases(SEED_CASES, N_CASES)
    return _CASES


def table_scene(floor=True):
    """Camera at 1.6 looking down 35 degrees at a wide table top (y = 0.75) from just in front of it to 1.5
    ahead; the floor shows beyond the table's far edge. Table pixels outnumber floor pixels."""
    cam = roll_fwd_pitch(0.0, 35.0, 0.0, [0.0, 1.6, 0.0], 60.0, (640, 480))
    quads = [hrect(0.75, -6, 6, -1.5, 0.5, "table")] + ([floor_quad()] if floor else [])
    P, lab = cast(cam, quads)
    return cam, P, lab


def wall_scene(floor=True):
    """Camera at 1.6 looking down 10 degrees at a wall (z = -4) facing it; the floor runs to the wall."""
    cam = roll_fwd_pitch(0.0, 10.0, 0.0, [0.0, 1.6, 0.0], 60.0, (640, 480))
    quads = [quad([-30, 0, -4], [60, 0, 0], [0, 30, 0], "wall")] + ([hrect(0, -30, 30, -4, 30, "floor")] if floor else [])
    P, lab = cast(cam, quads)
    return cam, P, lab


# ---------- tests ----------

class TestFocal(unittest.TestCase):
    def test_reduced_resolution_same_f(self):
        """Maps at 1, 1/2, 1/4, 1/5 of the picture give the same f in FULL-picture pixels. Control: reading
        the reduced map as if it were the picture gives f divided by the reduction."""
        cam = roll_fwd_pitch(20, 25, 4, [0, 1.6, 0], 55, (640, 480))
        fs = {}
        for div in (1, 2, 4, 5):
            P, _ = cast(cam, [floor_quad()], div=div)
            fs[div] = scam.focal_from_points(P, (640, 480))["f"]
            self.assertLess(abs(fs[div] / cam.f - 1), 1e-9, (div, fs[div], cam.f))
        P4, _ = cast(cam, [floor_quad()], div=4)
        naive = scam.focal_from_points(P4, (P4.shape[1], P4.shape[0]))["f"]
        self.assertLess(abs(naive * 4 / cam.f - 1), 1e-9)
        self.assertGreater(abs(naive / cam.f - 1), 0.5)

    def test_robust_to_outliers(self):
        """15 % of the points moved sideways at random: f within 0.1 %. Control: one plain least-squares
        step (no re-weighting) on the same points is off by more than 1 %."""
        rng = np.random.default_rng(7)
        cam = roll_fwd_pitch(0, 30, 0, [0, 1.6, 0], 50, (640, 480))
        P, _ = cast(cam, [floor_quad()])
        ok = np.all(np.isfinite(P), axis=2)
        idx = np.argwhere(ok)
        pick = idx[rng.choice(len(idx), int(0.15 * len(idx)), replace=False)]
        Q = P.copy()
        Q[pick[:, 0], pick[:, 1], 0] *= rng.uniform(1.2, 2.0, len(pick))
        res = scam.focal_from_points(Q, (640, 480))
        self.assertLess(abs(res["f"] / cam.f - 1), 1e-3, res)
        U, V = scam._pixel_grid(Q.shape[:2], (640, 480))
        okq = np.all(np.isfinite(Q), axis=2)
        X = Q[okq]
        a = np.stack([X[:, 0] / X[:, 2], X[:, 1] / X[:, 2]], 1)
        b = np.stack([U[okq] - 320, V[okq] - 240], 1)
        f_ls = float((a * b).sum() / (a * a).sum())
        self.assertGreater(abs(f_ls / cam.f - 1), 0.01)

    def test_offcentre_principal_point_cautions(self):
        """A map made by a camera whose principal point is 40 px off the middle: a residual caution.
        Control: the centred camera's map has no caution and a residual under 1e-6 px."""
        cam = roll_fwd_pitch(0, 30, 0, [0, 1.6, 0], 50, (640, 480))
        P, _ = cast(cam, [floor_quad()])
        clean = scam.focal_from_points(P, (640, 480))
        self.assertEqual(clean["cautions"], [])
        self.assertLess(clean["residual_px"], 1e-6)
        self.assertEqual(clean["center"], [320.0, 240.0])
        off = cam.with_(center=[360.0, 240.0])
        P2, _ = cast(off, [floor_quad()])
        res = scam.focal_from_points(P2, (640, 480))
        self.assertTrue(any("centred pinhole" in c for c in res["cautions"]), res)

    def test_empty_map(self):
        res = scam.focal_from_points(np.full((10, 12, 3), np.nan), (120, 100))
        self.assertIsNone(res["f"])
        self.assertEqual(res["n"], 0)
        self.assertTrue(res["cautions"])
        mask = np.zeros((10, 12), dtype=bool)
        P = np.dstack([np.ones((10, 12)), np.ones((10, 12)), np.ones((10, 12))])
        self.assertIsNone(scam.focal_from_points(P, (120, 100), mask=mask)["f"])


class TestExact(unittest.TestCase):
    def test_clean_recovery_30_cameras(self):
        """30 random cameras (pitch -5..60 down, roll -10..10, height 0.5..3, fov 30..80): pitch and roll
        within 0.05 degrees, height and f within 0.1 %, against the truth read off the camera's R with
        scene_lines's formulas. Control: the truth itself matches the generating angles (so the formula
        is not vacuous), and the recovered roll's sign is checked on cases with |roll| > 2."""
        pe, re_, he, fe = [], [], [], []
        signed = 0
        for c in cases():
            self.assertLess(abs(c["pitch"] - c["pitch_in"]), 1e-9)
            self.assertLess(abs(c["roll"] - c["roll_in"]), 1e-9)
            r = scam.camera_from_points(c["P"], c["size"])
            self.assertTrue(r["ground"]["found"], r["cautions"])
            pe.append(r["pitch_deg"] - c["pitch"])
            re_.append(r["roll_deg"] - c["roll"])
            he.append(r["height"] / c["height"] - 1)
            fe.append(r["f"] / c["f"] - 1)
            if abs(c["roll"]) > 2:
                self.assertEqual(np.sign(r["roll_deg"]), np.sign(c["roll"]))
                signed += 1
            self.assertEqual(r["f_source"], "points")
            self.assertAlmostEqual(r["heading_deg"], 0.0, places=9)
        self.assertEqual(len(pe), N_CASES)
        self.assertGreaterEqual(signed, 10)
        report("clean (30)", [("pitch deg", stats(pe)), ("roll deg", stats(re_)), ("height rel", stats(he)),
                              ("f rel", stats(fe))])
        self.assertLess(max(map(abs, pe)), TOL_ANGLE_CLEAN)
        self.assertLess(max(map(abs, re_)), TOL_ANGLE_CLEAN)
        self.assertLess(max(map(abs, he)), TOL_REL_CLEAN)
        self.assertLess(max(map(abs, fe)), TOL_REL_CLEAN)

    def test_conventions_agree_with_scene_lines(self):
        """For a handful of cameras, scene_lines.camera_from_segments on a box scene seen by the SAME camera
        and this module on a floor seen by it agree on pitch and roll (within scene_lines's own clean bar)
        and on fov. Control: the cases have |roll| >= 3 and |pitch| >= 8, so a flipped sign in either
        module would fail by more than the bar."""
        rng = np.random.default_rng(5)
        for heading, pitch, roll in ((30, 20, 5), (55, 12, -4), (20, 35, 3), (70, 8, -6)):
            cam = roll_fwd_pitch(heading, pitch, roll, [0, 1.6, 0], 55, (832, 1216))
            nodes = []
            for k in range(6):
                q = np.array([rng.uniform(0.15, 0.85) * 832, rng.uniform(0.15, 0.85) * 1216])
                o, d = cam.unproject(q)
                X = o + d * rng.uniform(5, 20)
                nodes.append(sr.node(f"b{k}", shape=sr.box(rng.uniform(0.5, 3.0, 3).tolist()), translate=X.tolist()))
            rec = {"id": "main", "pose": {"eye": [0, 1.6, 0], "matrix": cam.R.tolist()}, "lens": "gnomonic",
                   "f": cam.f, "image": {"w": 832, "h": 1216}}
            lines = sl.camera_from_segments(sl.segments_of(sr.scene(nodes=nodes, cameras=[rec]), "main"), (832, 1216))
            P, _ = cast(cam, [floor_quad()], div=8)
            mine = scam.camera_from_points(P, (832, 1216))
            self.assertLess(abs(mine["pitch_deg"] - lines["pitch_deg"]), TOL_LINES_DEG, (heading, pitch, roll))
            self.assertLess(abs(mine["roll_deg"] - lines["roll_deg"]), TOL_LINES_DEG, (heading, pitch, roll))
            self.assertLess(abs(mine["pitch_deg"] - pitch), 0.05)
            self.assertLess(abs(mine["roll_deg"] - roll), 0.05)
            cmp = scam.compare(mine, lines)
            self.assertTrue(cmp["agree"], cmp)
            # control: a sign flip would be caught
            self.assertGreater(abs(mine["roll_deg"] + lines["roll_deg"]), 2 * TOL_LINES_DEG)

    def test_world_frame(self):
        """The world: ground normal -> +y, eye at [0, h, 0], forward along the ground -> -z (heading 0),
        R a rotation; pitch / roll equal the closed forms asin(-n_z) and atan2(n_x, -n_y) of the normal."""
        c = cases()[3]
        r = scam.camera_from_points(c["P"], c["size"])
        R = np.array(r["world_from_camera"]["R"])
        self.assertLess(np.abs(R @ R.T - np.eye(3)).max(), 1e-12)
        self.assertAlmostEqual(np.linalg.det(R), 1.0, places=12)
        self.assertEqual(R.tolist(), r["camera"]["pose"]["matrix"])
        n = np.array(r["ground"]["normal"])
        self.assertLess(np.abs(R.T @ n - [0, 1, 0]).max(), 1e-12)
        fwd = R[2]
        self.assertLess(abs(fwd[0]), 1e-12)
        self.assertLess(fwd[2], 0)
        self.assertEqual(r["camera"]["pose"]["eye"], [0.0, r["height"], 0.0])
        self.assertAlmostEqual(r["pitch_deg"], math.degrees(math.asin(-n[2])), places=9)
        self.assertAlmostEqual(r["roll_deg"], math.degrees(math.atan2(n[0], -n[1])), places=9)

    def test_record_is_valid(self):
        c = cases()[0]
        r = scam.camera_from_points(c["P"], c["size"], id="mine")
        rec = r["camera"]
        self.assertEqual(set(rec), {"id", "pose", "lens", "f", "image"})
        sc = sr.scene(cameras=[rec])
        self.assertEqual(sr.problems(sc), [])
        built = sp.build_camera(rec, sc)
        self.assertEqual(built.id, "mine")
        self.assertAlmostEqual(built.f, r["f"])

    def test_deterministic(self):
        c = cases()[5]
        a = scam.ground_from_points(c["P"], seed=3)
        b = scam.ground_from_points(c["P"], seed=3)
        self.assertEqual(a, b)


class TestNoisy(unittest.TestCase):
    def test_noisy_pitch(self):
        """1.5 % relative depth noise + a 2 % smooth warp + scale x0.8..1.2, the same 30 cameras: median
        |pitch error| under 1.5 degrees (the measured distribution is printed as SUMMARY; when the bar was set:
        pitch median 0.092 / p90 0.63 / worst 2.3 degrees, roll 0.33 / 2.1 / 3.3). The height follows the
        scale error: height / (true height * scale) - 1 median 0.0058, worst 0.043."""
        rng = np.random.default_rng(SEED_NOISE)
        pe, re_, hs = [], [], []
        for c in cases():
            s = rng.uniform(0.8, 1.2)
            Q = corrupt(c["P"], rng, scale=s)
            r = scam.camera_from_points(Q, c["size"])
            self.assertTrue(r["ground"]["found"], r["cautions"])
            pe.append(r["pitch_deg"] - c["pitch"])
            re_.append(r["roll_deg"] - c["roll"])
            hs.append(r["height"] / (c["height"] * s) - 1)
        self.assertEqual(len(pe), N_CASES)
        report("noisy (30)", [("pitch deg", stats(pe)), ("roll deg", stats(re_)), ("height/(h*s) - 1", stats(hs))])
        self.assertLess(stats(pe)[0], TOL_PITCH_NOISY_MED)
        self.assertLess(stats(re_)[0], TOL_ROLL_NOISY_MED)
        self.assertLess(stats(hs)[0], TOL_HEIGHT_SCALE_MED)

    def test_pure_scale(self):
        """A pure scale error changes the height by exactly that factor and nothing else (tol is relative
        to depth, so it scales too). Control: the scaled height differs from the unscaled one."""
        c = cases()[2]
        a = scam.camera_from_points(c["P"], c["size"])
        b = scam.camera_from_points(c["P"] * 1.17, c["size"])
        self.assertAlmostEqual(b["height"] / a["height"], 1.17, places=9)
        self.assertAlmostEqual(a["pitch_deg"], b["pitch_deg"], places=9)
        self.assertAlmostEqual(a["roll_deg"], b["roll_deg"], places=9)
        self.assertAlmostEqual(a["f"], b["f"], places=6)
        self.assertGreater(abs(b["height"] - a["height"]), 0.1 * a["height"])


class TestRoundTrip(unittest.TestCase):
    def test_floor_points_on_y0(self):
        """to_world puts the floor's points on y = 0 within tol (clean: within 1e-9) and the figure's above
        it. Control: the figure's points are NOT all on y = 0."""
        checked_fig = 0
        for c in cases()[:10]:
            r = scam.camera_from_points(c["P"], c["size"])
            Xw = scam.to_world(c["P"], r)
            fl = c["lab"] == "floor"
            self.assertGreater(fl.sum(), 200)
            self.assertLess(np.abs(Xw[fl][:, 1]).max(), 1e-9)
            fig = c["lab"] == "figure"
            if fig.sum() > 20:
                checked_fig += 1
                self.assertGreater(Xw[fig][:, 1].max(), 0.05)
                self.assertGreater(Xw[fig][:, 1].min(), -1e-9)
        self.assertGreaterEqual(checked_fig, 5)

    def test_reprojects_onto_own_pixels(self):
        """scene_project.build_camera(cam["camera"]) projects to_world(points) back onto their own pixels
        to 1e-6 px. Control: a 1 % wrong f misses by more than a pixel."""
        for c in cases()[:8]:
            r = scam.camera_from_points(c["P"], c["size"])
            sc = sr.scene(cameras=[r["camera"]])
            cam = sp.build_camera(r["camera"], sc)
            Xw = scam.to_world(c["P"], r)
            ok = np.all(np.isfinite(Xw), axis=2)
            U, V = scam._pixel_grid(c["P"].shape[:2], c["size"])
            px = cam.project(Xw[ok])
            err = np.hypot(px[:, 0] - U[ok], px[:, 1] - V[ok])
            self.assertLess(err.max(), TOL_RT_PX)
            bad = cam.with_(f=r["f"] * 1.01)
            px2 = bad.project(Xw[ok])
            self.assertGreater(np.hypot(px2[:, 0] - U[ok], px2[:, 1] - V[ok]).max(), 1.0)

    def test_to_camera_inverts_and_nan_stays(self):
        c = next(c for c in cases() if not np.all(np.isfinite(c["P"])))
        r = scam.camera_from_points(c["P"], c["size"])
        Xw = scam.to_world(c["P"], r)
        back = scam.to_camera(Xw, r)
        ok = np.all(np.isfinite(c["P"]), axis=2)
        self.assertTrue((~ok).any())
        self.assertLess(np.abs(back[ok] - c["P"][ok]).max(), 1e-9)
        self.assertTrue(np.all(np.isnan(Xw[~ok])))
        # the record camera alone works too, and agrees
        self.assertLess(np.nanmax(np.abs(scam.to_world(c["P"], r["camera"]) - Xw)), 1e-12)
        # the kernel agrees about the direction: nd.Camera.to_camera of the world points is the map
        cam = sp.build_camera(r["camera"], sr.scene(cameras=[r["camera"]]))
        self.assertLess(np.abs(cam.to_camera(Xw[ok]) - c["P"][ok]).max(), 1e-9)


class TestGroundChoice(unittest.TestCase):
    def test_floor_over_table(self):
        """The table top has more pixels than the floor, but the floor shows beneath its plane: the floor
        wins (height 1.6). Control: with the 'beneath' penalty off, the table wins (height 0.85), so the
        rule is what decided."""
        _, P, lab = table_scene()
        self.assertGreater((lab == "table").sum(), (lab == "floor").sum())
        g = scam.ground_from_points(P)
        self.assertTrue(g["found"])
        self.assertAlmostEqual(g["height"], 1.6, places=6)
        old = scam.BELOW_WEIGHT
        try:
            scam.BELOW_WEIGHT = 0.0
            g0 = scam.ground_from_points(P)
        finally:
            scam.BELOW_WEIGHT = old
        self.assertAlmostEqual(g0["height"], 0.85, places=6)

    def test_table_when_it_is_the_lowest(self):
        """Control for the rule: no floor in view, the table is the lowest flat thing -> the table."""
        _, P, _ = table_scene(floor=False)
        g = scam.ground_from_points(P)
        self.assertTrue(g["found"])
        self.assertAlmostEqual(g["height"], 0.85, places=6)
        self.assertLess(g["below_share"], 1e-9)

    def test_floor_over_wall(self):
        """The wall facing the camera has more pixels than the floor: the floor wins, because the wall's
        normal is beyond max_tilt_deg of up_hint (nothing is ever seen beneath a wall: its far side is
        hidden). Control: with max_tilt_deg = 179 the wall wins."""
        _, P, lab = wall_scene()
        self.assertGreater((lab == "wall").sum(), (lab == "floor").sum())
        g = scam.ground_from_points(P)
        self.assertTrue(g["found"])
        self.assertAlmostEqual(g["height"], 1.6, places=6)
        g2 = scam.ground_from_points(P, max_tilt_deg=179)
        self.assertTrue(g2["found"])
        self.assertAlmostEqual(g2["height"], 4.0, places=6)

    def test_exclude_mask_and_boxes(self):
        """Excluding the floor (beyond the table's far edge, the top rows of the picture) leaves the table:
        as a bool mask, and as a box in full-picture pixels (the map is 1/4 size). Control: without the
        exclusion the floor is found."""
        cam, P, lab = table_scene()
        floor_mask = lab == "floor"
        g = scam.ground_from_points(P, exclude=floor_mask)
        self.assertAlmostEqual(g["height"], 0.85, places=6)
        rows = np.nonzero(floor_mask.any(axis=1))[0]
        self.assertFalse((lab[: rows.max() + 1] == "table").any())     # the floor is a band of top rows
        y1 = (rows.max() + 1) * 480 / P.shape[0] - 0.01
        gb = scam.ground_from_points(P, exclude=[[0, 0, 640, y1]], size=(640, 480))
        self.assertAlmostEqual(gb["height"], 0.85, places=6)
        self.assertEqual(gb["inliers"], g["inliers"])
        cb = scam.camera_from_points(P, (640, 480), exclude=[[0, 0, 640, y1]])
        self.assertAlmostEqual(cb["height"], 0.85, places=6)
        self.assertAlmostEqual(scam.ground_from_points(P)["height"], 1.6, places=6)
        # control: without size the same box is read in MAP pixels (4 x the rows): a different exclusion
        gm = scam.ground_from_points(P, exclude=[[0, 0, 640, y1]])
        self.assertLess(gm["considered"], gb["considered"])

    def test_mask_argument(self):
        """mask=False pixels are ignored exactly like excluded ones."""
        _, P, lab = table_scene()
        g = scam.ground_from_points(P, mask=lab != "floor")
        self.assertAlmostEqual(g["height"], 0.85, places=6)

    def test_beneath_caution(self):
        """The table with a little floor left beneath it (450 points: too few to be the ground, more than 2 %
        of the points): found, but cautioned.
        Control: the same table with no floor at all has no such caution."""
        _, P, lab = table_scene()
        fl = np.argwhere(lab == "floor")
        rng = np.random.default_rng(2)
        keep = np.zeros(lab.shape, dtype=bool)
        keep[tuple(fl[rng.choice(len(fl), 450, replace=False)].T)] = True
        excl = (lab == "floor") & ~keep
        g = scam.ground_from_points(P, exclude=excl)
        self.assertAlmostEqual(g["height"], 0.85, places=6)
        self.assertTrue(any("beneath" in c for c in g["cautions"]), g["cautions"])
        self.assertFalse(g["reliable"])
        _, P0, _ = table_scene(floor=False)
        self.assertFalse(any("beneath" in c for c in scam.ground_from_points(P0)["cautions"]))

    def test_ambiguous_alternative(self):
        """A floor and, beyond it, a full-width ramp (25 degrees) of similar size, neither with anything
        beneath it: an 'alternative' and a caution. Control: the floor alone has neither."""
        cam = roll_fwd_pitch(0.0, 30.0, 0.0, [0.0, 1.6, 0.0], 70.0, (640, 480))
        a = math.radians(25)
        ramp = quad([-20.0, 0.0, -2.0], [40, 0, 0], [0, 3 * math.sin(a), -3 * math.cos(a)], "ramp")
        P, lab = cast(cam, [hrect(0, -20, 20, -2, 10, "floor"), ramp])
        self.assertGreater((lab == "ramp").sum(), 0.3 * (lab == "floor").sum())
        g = scam.ground_from_points(P)
        self.assertTrue(g["found"])
        self.assertIsNotNone(g["alternative"], g)
        self.assertGreater(g["alternative"]["angle_deg"], 20)
        self.assertTrue(any("ambiguous" in c for c in g["cautions"]))
        P0, _ = cast(cam, [hrect(0, -20, 20, -2, 10, "floor")])
        g0 = scam.ground_from_points(P0)
        self.assertTrue(g0["found"])
        self.assertIsNone(g0["alternative"])
        self.assertFalse(any("ambiguous" in c for c in g0["cautions"]))

    def test_edge_on_caution(self):
        """A camera 0.15 above a floor that it sees only from 3 m away on: even the best-seen part is seen
        at under 3 degrees -> caution. Control: at 1.6, looking down 30 degrees, no caution at all.
        (The measure was once the ray to the mean of ALL the inliers, which also called a
        floor seen to the horizon from 2.2 m "edge-on"; it is now the best-seen part. Second control: the
        same low camera over a floor that reaches its feet sees the near floor at 20 degrees and more,
        and gets no caution: the height and the tilt rest on that near part.)"""
        cam = roll_fwd_pitch(0.0, 0.0, 0.0, [0.0, 0.15, 0.0], 60.0, (640, 480))
        P, _ = cast(cam, [hrect(0.0, -20, 20, -30, -3, "floor")])
        g = scam.ground_from_points(P)
        self.assertTrue(g["found"])
        self.assertTrue(any("edge-on" in c for c in g["cautions"]), g["cautions"])
        self.assertLess(g["grazing_deg"], 3.5)
        Pn, _ = cast(cam, [floor_quad()])
        gn = scam.ground_from_points(Pn)
        self.assertFalse(any("edge-on" in c for c in gn["cautions"]), gn["cautions"])
        self.assertGreater(gn["grazing_deg"], 15.0)
        cam2 = roll_fwd_pitch(0.0, 30.0, 0.0, [0.0, 1.6, 0.0], 60.0, (640, 480))
        P2, _ = cast(cam2, [floor_quad()])
        g2 = scam.ground_from_points(P2)
        self.assertEqual(g2["cautions"], [])
        self.assertTrue(g2["reliable"])

    def test_straight_down(self):
        """Looking straight down: the floor's normal is 90 degrees from the default up_hint, so the caller
        must say where up is (control: with the defaults no ground is found). Given that: pitch 90, heading
        from page-up, a caution, a valid record."""
        cam = nd.Camera.look_at([0, 2.0, 0], [0, 0, 0], up=[0, 0, -1], fov=60, size=(640, 480))
        P, _ = cast(cam, [floor_quad()])
        self.assertFalse(scam.ground_from_points(P)["found"])
        g = scam.ground_from_points(P, up_hint=(0, 0, -1))
        r = scam.camera_from_points(P, (640, 480), ground=g)
        self.assertAlmostEqual(r["pitch_deg"], 90.0, places=6)
        self.assertAlmostEqual(r["height"], 2.0, places=6)
        self.assertTrue(any("straight down" in c for c in r["cautions"]))
        self.assertEqual(sr.problems(sr.scene(cameras=[r["camera"]])), [])
        R = np.array(r["world_from_camera"]["R"])
        self.assertLess(np.abs(R[1] - [0, 0, 1]).max(), 1e-9)       # page-up (-down) is the world's -z
        self.assertLess(np.abs(scam.to_world(P, r)[..., 1][np.isfinite(P[..., 1])]).max(), 1e-9)


class TestNoGround(unittest.TestCase):
    def test_wall_only(self):
        """Only a wall facing the camera: found False, the camera level by assumption at 1.6, unreliable,
        no exception; f is still measured."""
        cam, P, _ = wall_scene(floor=False)
        r = scam.camera_from_points(P, (640, 480))
        self.assertFalse(r["ground"]["found"])
        self.assertTrue(any(c.startswith("no ground") for c in r["cautions"]))
        self.assertEqual((r["pitch_deg"], r["roll_deg"]), (0.0, 0.0))
        self.assertEqual(r["height"], 1.6)
        self.assertFalse(r["reliable"])
        self.assertLess(abs(r["f"] / cam.f - 1), 1e-9)
        self.assertTrue(any("LEVEL" in a for a in r["assumed"]))
        self.assertEqual(sr.problems(sr.scene(cameras=[r["camera"]])), [])

    def test_all_nan(self):
        P = np.full((30, 40, 3), np.nan)
        r = scam.camera_from_points(P, (640, 480))
        self.assertFalse(r["ground"]["found"])
        self.assertEqual(r["f_source"], "default")
        self.assertFalse(r["f_measured"])
        self.assertAlmostEqual(r["fov"], scam.DEFAULT_FOV)
        self.assertFalse(r["reliable"])
        self.assertEqual(r["pitch_deg"], 0.0)
        g = scam.ground_from_points(P)
        self.assertFalse(g["found"])
        self.assertEqual(g["considered"], 0)

    def test_too_little_floor(self):
        """A floor patch of 150 points: found False, and the caution names the support needed. Control: the
        same floor with 400 points is found."""
        _, P, lab = table_scene(floor=False)
        _, Pf, labf = table_scene()
        fl = np.argwhere(labf == "floor")
        rng = np.random.default_rng(4)
        for n_keep, expect in ((150, False), (400, True)):
            Q = np.full(Pf.shape, np.nan)
            sel = fl[rng.choice(len(fl), n_keep, replace=False)]
            Q[sel[:, 0], sel[:, 1]] = Pf[sel[:, 0], sel[:, 1]]
            g = scam.ground_from_points(Q)
            self.assertEqual(g["found"], expect, g["cautions"])
            if not expect:
                self.assertIn("needed", g["cautions"][0])


class TestGivenAndCompare(unittest.TestCase):
    def test_given_f_and_fov(self):
        c = cases()[0]
        r = scam.camera_from_points(c["P"], c["size"], f=c["f"])
        self.assertEqual(r["f_source"], "given")
        self.assertFalse(r["f_measured"])
        self.assertEqual(r["f"], c["f"])
        self.assertFalse(any("differs from the map" in x for x in r["cautions"]))
        r2 = scam.camera_from_points(c["P"], c["size"], fov=40.0)
        self.assertAlmostEqual(r2["fov"], 40.0, places=9)
        self.assertTrue(abs(c["f"] / r2["f"] - 1) < 0.05 or any("differs from the map" in x for x in r2["cautions"]))
        r3 = scam.camera_from_points(c["P"], c["size"], f=c["f"] * 1.3)
        self.assertTrue(any("differs from the map" in x for x in r3["cautions"]))

    def test_precomputed_ground(self):
        _, P, lab = table_scene()
        g = scam.ground_from_points(P, exclude=lab == "floor")
        r = scam.camera_from_points(P, (640, 480), ground=g)
        self.assertAlmostEqual(r["height"], 0.85, places=6)
        self.assertIs(r["ground"], g)

    def test_compare(self):
        a = {"pitch_deg": 10.0, "roll_deg": 1.0, "fov": 50.0}
        self.assertTrue(scam.compare(a, {"pitch_deg": 12.9, "roll_deg": -1.9, "fov": 57.0})["agree"])
        for b in ({"pitch_deg": 13.2, "roll_deg": 1.0, "fov": 50.0}, {"pitch_deg": 10, "roll_deg": 4.2, "fov": 50},
                  {"pitch_deg": 10, "roll_deg": 1, "fov": 42.0}):
            res = scam.compare(a, b)
            self.assertFalse(res["agree"], b)
            self.assertTrue(res["notes"])
        res = scam.compare(a, a)
        self.assertEqual((res["pitch_deg"], res["roll_deg"], res["fov_ratio"]), (0.0, 0.0, 1.0))


class TestBadInput(unittest.TestCase):
    def test_value_errors(self):
        P = np.zeros((4, 5, 3))
        P[..., 2] = 1
        bad = [
            lambda: scam.focal_from_points(np.zeros((4, 5, 2)), (50, 40)),
            lambda: scam.focal_from_points(np.zeros((4, 5)), (50, 40)),
            lambda: scam.focal_from_points([["a"]], (50, 40)),
            lambda: scam.focal_from_points(P, (0, 40)),
            lambda: scam.focal_from_points(P, "big"),
            lambda: scam.focal_from_points(P, (50, 40), mask=np.ones((3, 3), bool)),
            lambda: scam.ground_from_points(P, exclude=np.ones((3, 3), bool)),
            lambda: scam.ground_from_points(P, exclude=[[10, 0, 5, 4]]),
            lambda: scam.ground_from_points(P, exclude=[[1, 2, 3]]),
            lambda: scam.ground_from_points(P, exclude=[[0, 0, np.nan, 4]]),
            lambda: scam.ground_from_points(P, tol=-1),
            lambda: scam.ground_from_points(P, tol="x"),
            lambda: scam.ground_from_points(P, max_tilt_deg=0),
            lambda: scam.ground_from_points(P, up_hint=(0, 0, 0)),
            lambda: scam.ground_from_points(P, up_hint=(0, 1)),
            lambda: scam.camera_from_points(P, (50, 40), f=500, fov=50),
            lambda: scam.camera_from_points(P, (50, 40), f=-3),
            lambda: scam.camera_from_points(P, (50, 40), fov=180),
            lambda: scam.camera_from_points(P, (50, 40), ground={"normal": [0, -1, 0]}),
            lambda: scam.camera_from_points(P, (50, 40), ground={"found": True, "normal": [0, -1, 0], "height": -1}),
            lambda: scam.camera_from_points(P, (50, 40), id=3),
            lambda: scam.to_world(P, {"pose": {"eye": [0, 0, 0]}}),
            lambda: scam.to_world(np.zeros((3, 2)), {"pose": {"eye": [0, 0, 0], "matrix": np.eye(3).tolist()}}),
            lambda: scam.compare({"pitch_deg": 1}, {"pitch_deg": 1, "roll_deg": 0, "fov": 50}),
            lambda: scam.compare({"pitch_deg": 1, "roll_deg": 0, "fov": 0}, {"pitch_deg": 1, "roll_deg": 0, "fov": 50}),
        ]
        for k, fn in enumerate(bad):
            with self.subTest(k=k):
                with self.assertRaises(ValueError) as cm:
                    fn()
                msg = str(cm.exception)
                self.assertGreater(len(msg), 15)
        # controls: the same calls with good arguments do not raise
        scam.focal_from_points(P, (50, 40), mask=np.ones((4, 5), bool))
        scam.ground_from_points(P, exclude=np.ones((4, 5), bool))
        scam.ground_from_points(P, exclude=[[0, 0, 5, 4]])
        scam.ground_from_points(P, exclude=[0, 0, 5, 4])
        scam.camera_from_points(P, (50, 40), fov=50)


if __name__ == "__main__":
    t0 = time.time()
    prog = unittest.main(exit=False, verbosity=1)
    print(f"\n  total {time.time() - t0:.1f} s")
    sys.exit(not prog.result.wasSuccessful())
