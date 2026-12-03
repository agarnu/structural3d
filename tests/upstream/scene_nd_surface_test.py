"""Tests for priv/geometry/scene_nd/surface.py: the seam between the structural core and a future
texture / frequency module. Run as `python3 -I test/python/scene_nd_surface_test.py` from the
worktree root.

The two integration claims under test (the owner's):
  T1  a texture on a posed surface is seen in the picture at image_frequency(surface_map(...), w)
      = J^-T w cycles per pixel, J the 2 x 2 Jacobian the core hands over per point: turn the object
      and the texture's transform-domain description turns with it, through J, relative to the
      observer.
  T2  rectify() decodes the picture back to the flat (u, v) plane, where the texture is analysed.

Every picture is drawn by a TEST-ONLY renderer (no shading, no filtering): each pixel's (u, v) comes
from uv_of_pixels() and the texture function is evaluated there; a pixel of a composite group is
first taken back through the group's placement. Frequencies are measured with a windowed FFT peak
whose own accuracy is measured first (Instrument)."""
import functools
import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from structural3d import scene_nd as nd  # noqa: E402

# ---------------------------------------------------------------------------------------------------
# Named constants. Every tolerance carries the worst value measured when it was set (Python 3.12.3 /
# numpy 2.5.4, the fixed seeds below); none was loosened to make a test pass.
# ---------------------------------------------------------------------------------------------------
SIZE = 384                      # picture side, pixels
HALF = 32                       # measuring-window half-size: windows are (2 HALF + 1)^2 pixels
PAD = 512                       # zero-padded FFT size of the instrument
INSTRUMENT_REL = 0.007          # instrument on a pure grating, 0.03 .. 0.4 cycles / px: worst 0.0066
                                # (at 0.03, where the conjugate peak's main lobe overlaps); <= 2e-4 from 0.05 up
T1_IN_BAND = 0.0075             # T1, every in-band window, 4 views x 50 poses: worst 0.0070
RADIUS_MULT = 0.25              # in band needs radius_px (tol 0.5 px) >= RADIUS_MULT * HALF. radius_px bounds the
                                # POSITION error to 0.5 px; frequency is its derivative and the symmetric window
                                # cancels the linear chirp, so 1/4 of the window half-size is what holds T1 to
                                # < 1 % (measured: >= 8 px -> worst 0.0070; >= 6 px -> 0.018; >= 4 px -> 0.029)
BAND_MAX = 0.45                 # in band: |each predicted component| below this, cycles / px
NYQUIST = 0.5                   # cycles / px
OFF = 0.05                      # "off": relative error above 5 %
MIN_IN_BAND = 300               # T1 needs at least this many in-band windows (measured: 343 of 600)
CONTROL_MIN_MEDIAN = 0.05       # T1 control, master's J for a group: median error must exceed this
                                # (measured: 0.62 for group "plane", 0.30 for "plane_sized")
MIN_ALIASED = 25                # aliasing sweep must produce at least this many off windows (measured 37 of 405)
T2_L = 0.8                      # T2 grid: u, v in [-0.4, 0.4), T2_N x T2_N samples
T2_N = 64
T2_BIN = 1.0 / T2_L             # one FFT bin of the rectified grid: 1.25 cycles per (u, v) unit
                                # (measured: every qualified case within 0.0011 bin)
T2_MIN_QUALIFIED = 90           # of 120 (30 poses x 4 views); measured 105
T2_CONTROL_MEDIAN_BINS = 3.0    # wrong pose: median miss must exceed this many bins (measured 3.76)
T2_CONTROL_P10_BINS = 1.0       # ... and 90 % of cases miss by more than one bin (measured 10th pct 1.66,
                                # min 0.80: a few "other" poses happen to look alike)
EXACT = 1e-9                    # identities that hold to rounding (measured <= 1e-14 relative)
W_TEX = np.array([10.0, 6.0])   # the grating, cycles per (u, v) unit; the plane spans u, v in [-1, 1]
POSE_SEED = 20261125
N_POSES = 50
N_T2 = 30
ALIAS_SWEEPS = ((3.0, 7), (3.6, 8), (4.2, 9))     # (texture frequency multiple, pose seed), 20 poses each


# ---------------------------------------------------------------------------------------------------
# the instrument
# ---------------------------------------------------------------------------------------------------
def _hann(n):
    k = np.arange(n)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * (k + 1) / (n + 1))     # no zero samples at the ends


def measure_frequency(patch, pad=PAD):
    """The dominant spatial frequency (fx, fy) of a real 2D patch, in cycles per sample (fx along
    axis 1, fy along axis 0): subtract the Hann-weighted mean, apply a 2D Hann window, zero-pad to
    pad x pad, take |FFT|, argmax over the half-plane fy >= 0, then refine each axis by a parabola
    through log |F| at the peak and its two neighbours (periodic). A real grating's sign is moot."""
    p = np.asarray(patch, dtype=float)
    win = _hann(p.shape[0])[:, None] * _hann(p.shape[1])[None, :]
    p = (p - (p * win).sum() / win.sum()) * win
    L = np.log(np.abs(np.fft.fft2(p, s=(pad, pad))) + 1e-300)
    half = L[: pad // 2 + 1]
    iy, ix = np.unravel_index(int(np.argmax(half)), half.shape)

    def parab(a, b, c):
        den = a - 2.0 * b + c
        return 0.0 if den == 0 else 0.5 * (a - c) / den

    dx = parab(L[iy, (ix - 1) % pad], L[iy, ix], L[iy, (ix + 1) % pad])
    dy = parab(L[(iy - 1) % pad, ix], L[iy, ix], L[(iy + 1) % pad, ix])
    fx = ((ix + dx + pad / 2) % pad - pad / 2) / pad
    fy = ((iy + dy + pad / 2) % pad - pad / 2) / pad
    return np.array([fx, fy])


def rel_err(meas, pred):
    """|meas - pred| / |pred|, the grating's sign moot."""
    pred = np.asarray(pred, dtype=float)
    return min(np.linalg.norm(meas - pred), np.linalg.norm(meas + pred)) / np.linalg.norm(pred)


# ---------------------------------------------------------------------------------------------------
# the scene: a textured plane, seen through a pinhole, a fisheye, and two groups of a composite
# ---------------------------------------------------------------------------------------------------
CHART = nd.plane_chart([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
EYE = np.array([0.0, 0.0, 2.6])
F_PX = 330.0
SZ = (float(SIZE), float(SIZE))


def gnomonic_cam():
    return nd.Camera.look_at(EYE, [0.0, 0.0, 0.0], lens="gnomonic", f=F_PX, size=SZ, id="pinhole")


def fisheye_cam():
    return nd.Camera.look_at(EYE, [0.0, 0.0, 0.0], lens="equidistant", f=F_PX, size=SZ, id="fisheye")


def composite():
    """A wide gnomonic master; the plane drawn in group "plane" by its own camera standing elsewhere
    (anchor "master", scale 1), and in group "plane_sized" by another camera, anchored AND sized to
    the master (scale ~0.61)."""
    master = nd.Camera.look_at([1.6, 1.0, 3.2], [0.0, 0.0, 0.0], lens="gnomonic", fov=64.0, size=SZ, id="master")
    local = nd.Camera.look_at([-0.9, 0.6, 2.4], [0.0, 0.0, 0.0], lens="gnomonic", f=F_PX, size=SZ, id="local")
    sized = nd.Camera.look_at([0.7, -0.8, 2.2], [0.0, 0.0, 0.0], lens="gnomonic", f=F_PX, size=SZ, id="sized")
    return nd.Composite(master, {"plane": {"camera": local, "at": [0.0, 0.0, 0.0], "anchor": "master"},
                                 "plane_sized": {"camera": sized, "at": [0.0, 0.0, 0.0], "anchor": "master",
                                                 "size": "master"}}, id="comp")


class View:
    """One way the plane is drawn: a camera, or one group of a composite."""

    def __init__(self, name, view, group=None):
        self.name, self.view, self.group = name, view, group
        if group is None:
            self.cam, self.scale, self.shift = view, 1.0, np.zeros(2)
        else:
            g = view.group(group)
            self.cam, self.scale, self.shift = g["camera"], g["scale"], np.asarray(g["shift"], dtype=float)

    def uv_at(self, q, T):
        """The (u, v) drawn at picture points q: a group's point q came from its own camera at
        (q - shift) / scale."""
        return nd.uv_of_pixels(self.cam, CHART, (np.asarray(q, dtype=float) - self.shift) / self.scale, T)

    def sm(self, uv, T, **kw):
        return nd.surface_map(self.view, CHART, uv, T, group=self.group, **kw)


def views():
    comp = composite()
    return [View("gnomonic", gnomonic_cam()), View("fisheye", fisheye_cam()),
            View("composite", comp, "plane"), View("composite_sized", comp, "plane_sized")]


_PIX = np.stack(np.meshgrid(np.arange(SIZE, dtype=float), np.arange(SIZE, dtype=float), indexing="xy"), axis=-1)


def render(view, T, w=W_TEX):
    """The test-only renderer: (picture with pixel (x, y) at [y, x], mask of pixels on the plane)."""
    uv = view.uv_at(_PIX, T)
    on = np.all(np.isfinite(uv), axis=-1)
    with np.errstate(invalid="ignore"):
        on &= np.all(np.abs(uv) <= 1.0, axis=-1)
    return np.where(on, np.cos(2.0 * np.pi * (np.nan_to_num(uv) @ w)), 0.0), on


def pose(yaw, pitch, roll):
    return nd.linear(nd.rot_euler(yaw, pitch, roll))


def random_poses(n, seed):
    rng = np.random.default_rng(seed)
    return [pose(rng.uniform(-65, 65), rng.uniform(-65, 65), rng.uniform(-30, 30)) for _ in range(n)]


WINDOW_UV = np.array([[-0.30, -0.25], [0.30, -0.05], [0.0, 0.30]])


def window(img, c):
    cx, cy = c
    return img[cy - HALF: cy + HALF + 1, cx - HALF: cx + HALF + 1]


def windows_of(view, T, img, on, w=W_TEX):
    """Three windows per picture, centred on the pixel nearest the picture of each WINDOW_UV point,
    classified by the surface map at the (u, v) drawn at that pixel."""
    out = []
    for c in view.sm(WINDOW_UV, T)["px"]:
        rec = {"inside": False}
        out.append(rec)
        if not np.all(np.isfinite(c)):
            continue
        cx, cy = int(round(c[0])), int(round(c[1]))
        if cx - HALF < 0 or cy - HALF < 0 or cx + HALF >= SIZE or cy + HALF >= SIZE:
            continue
        rec["inside"] = bool(window(on, (cx, cy)).all())
        uv0 = view.uv_at(np.array([cx, cy], dtype=float), T)[None, :]
        sm = view.sm(uv0, T)
        pred = nd.image_frequency(sm, w)[0]
        meas = measure_frequency(window(img, (cx, cy)))
        rec.update(uv=uv0, pred=pred, meas=meas, err=rel_err(meas, pred), radius_px=float(sm["radius_px"][0]),
                   low=bool(np.all(np.abs(pred) < BAND_MAX)), flagged=bool(np.any(np.abs(pred) > NYQUIST)),
                   chirp_ok=bool(sm["radius_px"][0] >= RADIUS_MULT * HALF))
        rec["band"] = rec["inside"] and rec["low"] and rec["chirp_ok"]
    return out


def _t2_grid():
    g = (np.arange(T2_N) - T2_N / 2) * (T2_L / T2_N)
    return np.stack(np.meshgrid(g, g, indexing="xy"), axis=-1)       # [i, j] = (u_j, v_i)


def _t2_miss_bins(flat, w=W_TEX):
    m = measure_frequency(flat) * (T2_N / T2_L)                         # cycles per (u, v) unit
    return min(np.linalg.norm(m - w), np.linalg.norm(m + w)) / T2_BIN


@functools.lru_cache(maxsize=None)
def sweep():
    """Every (pose, view) drawn ONCE: the T1 windows of all N_POSES poses, and for the first N_T2
    poses the T2 rectification, right pose and wrong pose (that of case (i + N_T2 / 2) mod N_T2)."""
    vs = views()
    poses = random_poses(N_POSES, POSE_SEED)
    UV = _t2_grid()
    t1, t2 = [], []
    for i, T in enumerate(poses):
        for v in vs:
            img, on = render(v, T)
            for k, rec in enumerate(windows_of(v, T, img, on)):
                rec.update(view=v.name, pose=i, k=k)
                if v.group is not None and rec["inside"]:
                    master = nd.surface_map(v.view, CHART, rec["uv"], T)      # group None: the master's map
                    rec["pred_master"] = nd.image_frequency(master, W_TEX)[0]
                t1.append(rec)
            if i < N_T2:
                flat, sm = nd.rectify(img, v.view, CHART, UV, T, group=v.group)
                visible = bool(np.all(np.isfinite(flat)))
                below = bool(np.linalg.norm(W_TEX) < np.nanmin(sm["nyquist"]))
                miss = _t2_miss_bins(np.nan_to_num(flat))
                wrong, _ = nd.rectify(img, v.view, CHART, UV, poses[(i + N_T2 // 2) % N_T2], group=v.group, fill=0.0)
                t2.append({"view": v.name, "pose": i, "qualified": visible and below, "miss": miss,
                           "wrong_miss": _t2_miss_bins(wrong)})
    return t1, t2


@functools.lru_cache(maxsize=None)
def alias_sweep():
    """Windows that alias on purpose: the grating at 3x and 3.6x W_TEX over fresh random poses."""
    vs = views()
    out = []
    for mult, seed in ALIAS_SWEEPS:
        w = W_TEX * mult
        for T in random_poses(20, seed):
            for v in vs:
                img, on = render(v, T, w)
                out.extend(r for r in windows_of(v, T, img, on, w) if r["inside"])
    return out


def note(msg):
    sys.stderr.write("  [measured] " + msg + "\n")


# ---------------------------------------------------------------------------------------------------
# 1. the instrument
# ---------------------------------------------------------------------------------------------------
class Instrument(unittest.TestCase):

    def test_pure_grating(self):
        rng = np.random.default_rng(1)
        y, x = np.mgrid[0: 2 * HALF + 1, 0: 2 * HALF + 1].astype(float)
        worst = 0.0
        for f in (0.03, 0.04, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4):
            for a in np.linspace(0.0, np.pi, 12, endpoint=False):
                fv = f * np.array([np.cos(a), np.sin(a)])
                img = np.cos(2.0 * np.pi * (fv[0] * x + fv[1] * y) + rng.uniform(0.0, 2.0 * np.pi))
                worst = max(worst, rel_err(measure_frequency(img), fv))
        note(f"instrument worst relative error {worst:.5f}")
        self.assertLess(worst, INSTRUMENT_REL)


# ---------------------------------------------------------------------------------------------------
# 2. T1 across random poses
# ---------------------------------------------------------------------------------------------------
class T1AcrossPoses(unittest.TestCase):

    def test_in_band_windows_match_J_inverse_transpose(self):
        t1, _ = sweep()
        outside = [r for r in t1 if not r["inside"]]
        inside = [r for r in t1 if r["inside"]]
        high = [r for r in inside if not r["low"]]
        chirp = [r for r in inside if r["low"] and not r["chirp_ok"]]
        band = [r for r in t1 if r.get("band")]
        worst = max(r["err"] for r in band)
        note(f"T1 windows {len(t1)}: in band {len(band)}, excluded outside surface/picture {len(outside)}, "
             f"predicted >= {BAND_MAX} c/px {len(high)}, radius_px < {RADIUS_MULT} x HALF {len(chirp)}; "
             f"worst in-band error {worst:.5f}, median {np.median([r['err'] for r in band]):.5f}")
        for name in ("gnomonic", "fisheye", "composite", "composite_sized"):
            self.assertGreater(sum(1 for r in band if r["view"] == name), 30, name)
        self.assertGreaterEqual(len(band), MIN_IN_BAND)
        bad = [(r["view"], r["pose"], r["k"], round(r["err"], 5)) for r in band if r["err"] > T1_IN_BAND]
        self.assertEqual(bad, [])


# ---------------------------------------------------------------------------------------------------
# 3. the Nyquist limit is real, and the map knows it
# ---------------------------------------------------------------------------------------------------
class NyquistLimit(unittest.TestCase):

    def test_every_off_window_was_flagged(self):
        rows = [r for r in alias_sweep() if r["chirp_ok"]]       # chirp is a different failure: rule it out
        off = [r for r in rows if r["err"] > OFF]
        flagged = [r for r in rows if r["flagged"]]
        unflagged_off = [(round(float(np.abs(r["pred"]).max()), 3), round(r["err"], 3)) for r in off if not r["flagged"]]
        note(f"aliasing sweep: {len(rows)} windows (inside, radius ok), flagged {len(flagged)}, off {len(off)}, "
             f"flagged and off {sum(1 for r in flagged if r['err'] > OFF)}, off but unflagged {len(unflagged_off)}, "
             f"worst error unflagged {max(r['err'] for r in rows if not r['flagged']):.4f}")
        self.assertGreaterEqual(len(off), MIN_ALIASED)           # the aliasing is real...
        self.assertEqual(unflagged_off, [])                     # ...and the map flagged every case of it
        self.assertGreaterEqual(sum(1 for r in flagged if r["err"] > OFF), 0.8 * len(flagged))

    def test_no_in_band_window_is_off(self):
        t1, _ = sweep()
        self.assertEqual([r["err"] for r in t1 if r.get("band") and r["err"] > OFF], [])


# ---------------------------------------------------------------------------------------------------
# 4. T1 control: one J per viewpoint
# ---------------------------------------------------------------------------------------------------
class OneJPerViewpoint(unittest.TestCase):

    def test_master_J_is_wrong_for_a_group(self):
        t1, _ = sweep()
        for name in ("composite", "composite_sized"):
            rows = [r for r in t1 if r["view"] == name and r.get("band")]
            own = max(r["err"] for r in rows)
            wrong = np.median([rel_err(r["meas"], r["pred_master"]) for r in rows])
            note(f"{name}: {len(rows)} windows, own map worst {own:.5f}, master's map median error {wrong:.3f}")
            self.assertLessEqual(own, T1_IN_BAND)
            self.assertGreater(wrong, CONTROL_MIN_MEDIAN)

    def test_group_map_is_the_group_camera_scaled(self):
        comp = composite()
        rng = np.random.default_rng(4)
        uv = rng.uniform(-0.8, 0.8, (50, 2))
        T = pose(20.0, -30.0, 10.0)
        for name in ("plane", "plane_sized"):
            g = comp.group(name)
            sm = nd.surface_map(comp, CHART, uv, T, group=name)
            local = nd.surface_map(g["camera"], CHART, uv, T)
            self.assertEqual(sm["camera"], g["camera"].id)
            self.assertNotEqual(sm["camera"], comp.master.id)
            np.testing.assert_allclose(sm["J"], g["scale"] * local["J"], rtol=EXACT, atol=0)
            np.testing.assert_allclose(sm["px"], g["scale"] * local["px"] + g["shift"], rtol=EXACT)
        self.assertNotAlmostEqual(comp.group("plane_sized")["scale"], 1.0, places=2)
        self.assertEqual(comp.group("plane")["scale"], 1.0)


# ---------------------------------------------------------------------------------------------------
# 5. T2 across random poses
# ---------------------------------------------------------------------------------------------------
class T2AcrossPoses(unittest.TestCase):

    def test_rectified_frequency_within_one_bin(self):
        _, t2 = sweep()
        q = [r for r in t2 if r["qualified"]]
        worst = max(r["miss"] for r in q)
        note(f"T2: {len(q)} of {len(t2)} cases qualified (grid fully visible and below Nyquist); worst miss "
             f"{worst:.4f} bin ({worst * T2_BIN:.4f} cycles/uv); unqualified misses up to "
             f"{max([r['miss'] for r in t2 if not r['qualified']] or [0]):.1f} bins")
        self.assertGreaterEqual(len(q), T2_MIN_QUALIFIED)
        for name in ("gnomonic", "fisheye", "composite", "composite_sized"):
            self.assertGreater(sum(1 for r in q if r["view"] == name), 15, name)
        self.assertEqual([(r["view"], r["pose"], r["miss"]) for r in q if r["miss"] > 1.0], [])

    def test_control_wrong_pose_misses(self):
        _, t2 = sweep()
        wrong = np.array([r["wrong_miss"] for r in t2])
        note(f"T2 control (wrong pose): median miss {np.median(wrong):.2f} bins, 10th percentile "
             f"{np.percentile(wrong, 10):.2f}, min {wrong.min():.2f}")
        self.assertGreater(np.median(wrong), T2_CONTROL_MEDIAN_BINS)
        self.assertGreater(np.percentile(wrong, 10), T2_CONTROL_P10_BINS)


# ---------------------------------------------------------------------------------------------------
# 6. the rotation composes
# ---------------------------------------------------------------------------------------------------
def _rot2(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def _naive(J0, J1, f0):
    """The shortcut: turn the old picture frequency by the angle the picture of the u axis turned."""
    a = np.arctan2(J1[1, 0], J1[0, 0]) - np.arctan2(J0[1, 0], J0[0, 0])
    return _rot2(a) @ f0


class RotationComposes(unittest.TestCase):

    def setUp(self):
        self.T0 = pose(30.0, -20.0, 10.0)

    def _case(self, lens, centre, turn, measure=True):
        """(f0, f1, naive, measured f1, prediction at the measured window): the texture at the picture
        point `centre` under T0, then the object turned by `turn(X0)`, composed onto T0."""
        v = View(lens, nd.Camera.look_at(EYE, [0.0, 0.0, 0.0], lens=lens, f=F_PX, size=SZ, id=lens))
        uv0 = v.uv_at(np.array(centre, dtype=float), self.T0)[None, :]
        sm0 = v.sm(uv0, self.T0)
        T1 = nd.compose(turn(sm0["world"][0]), self.T0)
        sm1 = v.sm(uv0, T1)
        f0, f1 = nd.image_frequency(sm0, W_TEX)[0], nd.image_frequency(sm1, W_TEX)[0]
        naive = _naive(sm0["J"][0], sm1["J"][0], f0)
        if not measure:
            return f0, f1, naive, None, None
        img, on = render(v, T1)
        c = tuple(int(k) for k in np.round(sm1["px"][0]))
        self.assertTrue(window(on, c).all())
        pred_c = nd.image_frequency(v.sm(v.uv_at(np.array(c, dtype=float), T1)[None, :], T1), W_TEX)[0]
        return f0, f1, naive, measure_frequency(window(img, c)), pred_c

    def test_general_turn_follows_J_not_the_picture_rotation(self):
        turn = lambda X0: nd.linear(nd.rot_euler(25.0, 15.0, 0.0))      # noqa: E731
        f0, f1, naive, meas, pred = self._case("gnomonic", (192.0, 192.0), turn)
        note(f"general turn: frequency changed by {np.linalg.norm(f1 - f0) / np.linalg.norm(f0):.3f}, "
             f"J prediction vs measured {rel_err(meas, pred):.5f}, naive vs measured {rel_err(meas, naive):.3f}")
        self.assertGreater(np.linalg.norm(f1 - f0) / np.linalg.norm(f0), 0.1)      # it moved...
        self.assertLess(rel_err(meas, pred), T1_IN_BAND)                          # ...as J says...
        self.assertGreater(rel_err(meas, naive), 0.2)                             # ...not as a 2D rotation

    def test_turn_about_the_line_of_sight_is_a_picture_rotation(self):
        def turn(X0):
            return nd.compose(nd.translation(X0), nd.linear(nd.rot_axis_angle(X0 - EYE, np.deg2rad(35.0))),
                              nd.translation(-X0))
        for lens in ("gnomonic", "equidistant"):
            # on the optical axis every lens is locally conformal: the two agree exactly
            f0, f1, naive, meas, pred = self._case(lens, (192.0, 192.0), turn)
            self.assertGreater(np.linalg.norm(f1 - f0) / np.linalg.norm(f0), 0.1)
            np.testing.assert_allclose(naive, f1, rtol=EXACT, atol=1e-12)
            self.assertLess(rel_err(meas, pred), T1_IN_BAND)
        # off the axis that needs a conformal lens: exact for stereographic, NOT for the pinhole, whose
        # off-axis stretch M makes the turn M Rot M^-1 (measured: 1.6e-2 at (260, 130))
        f0, f1, naive, _, _ = self._case("stereographic", (260.0, 130.0), turn, measure=False)
        np.testing.assert_allclose(naive, f1, rtol=EXACT, atol=1e-12)
        f0, f1, naive, _, _ = self._case("gnomonic", (260.0, 130.0), turn, measure=False)
        self.assertGreater(np.linalg.norm(naive - f1) / np.linalg.norm(f1), 1e-3)


# ---------------------------------------------------------------------------------------------------
# 7. the Jacobian is the derivative of the map
# ---------------------------------------------------------------------------------------------------
ELLIPSOID = nd.ellipsoid_chart([1.0, 0.8, 0.6])
EYE4 = np.array([0.0, 0.0, 4.0])


def _cam4(lens):
    return nd.Camera.look_at(EYE4, [0.0, 0.0, 0.0], lens=lens, f=F_PX, size=SZ, id=lens)


def _cases(rng):
    yield CHART, pose(35.0, -25.0, 10.0), rng.uniform(-0.9, 0.9, (200, 2))
    yield ELLIPSOID, pose(20.0, 30.0, -10.0), np.stack([rng.uniform(-1.2, 1.2, 200), rng.uniform(-1.0, 1.0, 200)], -1)


def _visible(chart, T, uv, world):
    """Points whose surface faces the eye (by more than 3 degrees) and not near a pole of the lonlat chart."""
    A = T[:3, :3]
    if chart.kind == "ellipsoid":
        n = (chart.point(uv) / chart.params["radii"] ** 2) @ np.linalg.inv(A)      # outward normal, posed
        keep = np.abs(uv[:, 1]) < 1.3
    else:
        D = np.einsum("ij,...jk->...ik", A, chart.deriv(uv))
        n = np.cross(D[..., 0], D[..., 1])
        n = n * np.sign((n * (EYE4 - world)).sum(-1))[:, None]                       # a plane shows both sides
        keep = np.ones(len(uv), dtype=bool)
    to_eye = EYE4 - world
    cos = (n * to_eye).sum(-1) / np.linalg.norm(n, axis=-1) / np.linalg.norm(to_eye, axis=-1)
    return keep & (cos > 0.05)


class JacobianIsTheDerivative(unittest.TestCase):

    def test_J_central_differences_inverse_svd_roundtrip(self):
        rng = np.random.default_rng(3)
        h = 1e-5
        for lens in ("gnomonic", "equidistant"):
            cam = _cam4(lens)
            for chart, T, uv in _cases(rng):
                with self.subTest(lens=lens, chart=chart.kind):
                    sm = nd.surface_map(cam, chart, uv, T)
                    ok = sm["valid"]
                    self.assertGreater(ok.sum(), 150)

                    def px(q):
                        return nd.surface_map(cam, chart, q, T)["px"]
                    Jn = np.stack([(px(uv + [h, 0]) - px(uv - [h, 0])) / (2 * h),
                                   (px(uv + [0, h]) - px(uv - [0, h])) / (2 * h)], axis=-1)
                    J = sm["J"][ok]
                    self.assertLess(np.abs(Jn[ok] - J).max() / np.abs(J).max(), 1e-6)       # measured 4e-11
                    np.testing.assert_allclose(sm["J_inv"][ok] @ J, np.broadcast_to(np.eye(2), J.shape), atol=EXACT)
                    np.testing.assert_allclose(sm["sv"][ok], np.linalg.svd(J, compute_uv=False),
                                               rtol=EXACT, atol=EXACT * np.abs(J).max())
                    np.testing.assert_allclose(sm["nyquist"], 0.5 * sm["sv"][..., 1])
                    vis = ok & _visible(chart, T, uv, sm["world"])
                    self.assertGreater(vis.sum(), 150)
                    back = nd.uv_of_pixels(cam, chart, sm["px"], T)
                    self.assertLess(np.abs(back - uv)[vis].max(), 1e-8)                    # measured 9e-14

    def test_ray_that_misses_is_nan(self):
        T = pose(20.0, 30.0, -10.0)
        for lens in ("gnomonic", "equidistant"):
            uv = nd.uv_of_pixels(_cam4(lens), ELLIPSOID, np.array([[2.0, 2.0], [192.0, 192.0]]), T)
            self.assertTrue(np.all(np.isnan(uv[0])))
            self.assertTrue(np.all(np.isfinite(uv[1])))

    def test_det_flips_on_the_back(self):
        cam = _cam4("gnomonic")
        uv = np.array([[0.1, 0.2], [-0.3, 0.4]])
        front = nd.surface_map(cam, CHART, uv, pose(10.0, 5.0, 0.0))["det"]
        back = nd.surface_map(cam, CHART, uv, pose(190.0, 5.0, 0.0))["det"]
        self.assertTrue(np.all(np.sign(front) == -np.sign(back)))
        self.assertTrue(np.all(np.abs(front) > 0))


# ---------------------------------------------------------------------------------------------------
# 8. the validity radius is honest in both directions
# ---------------------------------------------------------------------------------------------------
class ValidityRadius(unittest.TestCase):

    def test_radius_under_the_fisheye(self):
        cam = fisheye_cam()
        rng = np.random.default_rng(5)
        r1, r02 = [], []
        for T in (pose(40.0, -30.0, 15.0), pose(-55.0, 20.0, -25.0), pose(10.0, 60.0, 5.0)):
            uv = rng.uniform(-0.8, 0.8, (300, 2))
            sm = nd.surface_map(cam, CHART, uv, T)
            a = rng.uniform(0.0, 2.0 * np.pi, len(uv))
            d = np.stack([np.cos(a), np.sin(a)], axis=-1)
            for frac, acc in ((1.0, r1), (0.2, r02)):
                dd = d * (frac * sm["radius_uv"])[:, None]
                true = nd.surface_map(cam, CHART, uv + dd, T)["px"]
                lin = sm["px"] + np.einsum("...ij,...j->...i", sm["J"], dd)
                acc.extend(np.linalg.norm(true - lin, axis=-1) / sm["tol"])
        r1, r02 = np.array(r1), np.array(r02)
        frac_ok = np.mean((r1 >= 0.05) & (r1 <= 5.0))
        note(f"validity radius: at r, error/tol in [{r1.min():.3f}, {r1.max():.3f}], {frac_ok:.3f} within "
             f"[0.05, 5]; at 0.2 r max {r02.max():.4f}")
        self.assertGreaterEqual(frac_ok, 0.9)                     # measured 0.98
        self.assertLess(r02.max(), 0.2)                           # measured 0.029


if __name__ == "__main__":
    unittest.main()
