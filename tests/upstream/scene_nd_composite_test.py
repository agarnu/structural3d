"""Property tests for priv/geometry/scene_nd/composite.py (several viewpoints in one picture), run as
`python3 -I test/python/scene_nd_composite_test.py` from the repository root.

The module docstring of composite.py is the contract. Composite is the thing-by-thing mode after
Agrawala, Zorin & Munzner, "Artistic Multiprojection Rendering" (2000): each group drawn by its own
camera, one MASTER camera ordering depth, and three of the paper's constraints (fixed position,
object size, direct orientation) as picture-space placements. Regions is the area-by-area mode: one
camera per convex polygon of the page.

Every tolerance is a named constant whose comment gives the worst value measured
(Python 3.12 / numpy 2.5). Set SCENE_ND_MEASURE=1 to print the measured worst values again.
numpy only (no scipy): the oracles below are written out by hand.
"""
import os
import sys
import unittest
from unittest import mock

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from structural3d import scene_nd as nd  # noqa: E402
from structural3d.scene_nd import shapes as sh  # noqa: E402

tf = nd.transform
cp = nd.composite

# ---------- tolerances (measured worst in the comment) ----------

TOL_PX = 1e-9            # placed picture vs scale * local + shift, anchors, centres, in px: measured 9.3e-12
TOL_FIT_SCALE = 1e-9     # least-squares scale fitted from the pictures vs the group's scale (relative): measured 1.4e-13
TOL_MAG = 1e-9           # placed magnification vs master's / local's (relative): measured 4.4e-16
TOL_ROUND = 1e-6         # aspect - 1 of a ball drawn through a direct camera: measured 2.2e-16
ASPECT_MIN = 1.1         # aspect of the same ball through the wide master must exceed this: measured 1.32
TOL_DIRECT = 1e-9        # direct_camera: eye kept, rotation-ness, anchor on the principal point (px): measured 4.6e-13
TOL_JAC = 1e-12          # comp.jacobian vs scale * local.jacobian, surface_map J (relative): measured 4.2e-16
JAC_DIFF_MIN = 0.1       # relative |J_group - J_master| for a group with another camera, at least: measured min 0.265
TOL_INSIDE = 1e-9        # clipped points outside the polygon / off its boundary, in picture units: measured 7.1e-15
TOL_VERTEX = 1e-12       # a kept polyline vertex vs the original (p0 + 1.0 * (p1 - p0) rounding): measured 4.4e-16
TOL_LENGTH = 1e-3        # clipped length vs dense-sampling length (relative): measured 1.4e-4
POLY_TOL = 0.25          # the polylines() tolerance (the contract, not tunable); region pieces off the curve: measured 0.065

# what the seeded bugs must exceed (the real code is many orders below each)
BUG_LARGE = 1e-3

_MEASURED = {}


def _note(key, value):
    """Remember the worst value seen for a tolerance, so SCENE_ND_MEASURE=1 can print the margins."""
    value = float(value)
    _MEASURED[key] = max(_MEASURED.get(key, 0.0), value)
    return value


def _note_min(key, value):
    value = float(value)
    _MEASURED[key] = min(_MEASURED.get(key, np.inf), value)
    return value


def tearDownModule():
    if os.environ.get("SCENE_ND_MEASURE"):
        for k in sorted(_MEASURED):
            print("  measured %-28s %.3g" % (k, _MEASURED[k]))


# ---------- helpers ----------

AZIMUTHAL = ["gnomonic", "stereographic", "equidistant", "equisolid", "sine",
             {"type": "ucm", "xi": 0.5}, {"type": "ucm", "xi": 1.6}]
PANORAMIC = ["cylindrical", "equirectangular", "mercator", {"type": "panini", "d": 1.0}]


def _cam_seeing(rng, n, at, lens, cam_id):
    """A random camera of n-space that sees the world point `at` well inside its view: a random
    rotation, a random distance, `at` at most ~27 degrees per axis off the optical axis, a random
    focal scale, picture size (or none) and principal point."""
    R = tf.random_rotation(n, rng)
    dist = rng.uniform(3.0, 30.0)
    Y = np.zeros(n)
    Y[-1] = dist
    Y[:-1] = np.clip(rng.normal(size=n - 1) * 0.25, -0.5, 0.5) * dist
    c = at - Y @ R                                   # R (at - c) == Y
    k = n - 1
    size = None if rng.uniform() < 0.3 else tuple(rng.uniform(400, 1600, k))
    center = rng.uniform(-200, 1000, k)
    return nd.Camera(R=R, c=c, lens=lens, f=rng.uniform(200, 1500), size=size, center=center, id=cam_id)


def _setups(seed, count, n=3):
    """count random set-ups: (master, local camera, anchor, composite, near points). The composite has
    the three placements of the same local camera:
        "fix"    anchor "master", size random ("own" or "master")
        "own"    anchor "none",   size "own"
        "sized"  anchor "none",   size "master"."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(count):
        at = rng.normal(size=n) * 5.0
        lenses_l = AZIMUTHAL + (PANORAMIC if n == 3 else [])
        master = _cam_seeing(rng, n, at, AZIMUTHAL[rng.integers(len(AZIMUTHAL))], "master")
        local = _cam_seeing(rng, n, at, lenses_l[rng.integers(len(lenses_l))], "local%d" % i)
        size_fix = ("own", "master")[rng.integers(2)]
        comp = nd.Composite(master, {
            "fix": {"camera": local, "at": at, "anchor": "master", "size": size_fix},
            "own": {"camera": local, "at": at, "anchor": "none", "size": "own"},
            "sized": {"camera": local, "at": at, "anchor": "none", "size": "master"},
        }, id="comp")
        d_local = np.linalg.norm(at - local.c)
        X = at + rng.normal(size=(40, n)) * 0.08 * d_local
        out.append((master, local, at, comp, X))
    return out


def _fit_scale_shift(P, Q):
    """Least squares Q ~ s * P + t (one scalar s, one shift t): returns s, t, worst residual."""
    m, k = P.shape
    M = np.zeros((m * k, 1 + k))
    M[:, 0] = P.ravel()
    for j in range(k):
        M[j::k, 1 + j] = 1.0
    sol = np.linalg.lstsq(M, Q.ravel(), rcond=None)[0]
    res = np.abs(M @ sol - Q.ravel()).max()
    return sol[0], sol[1:], res


def _geomean_sv(J):
    s = np.linalg.svd(J, compute_uv=False)
    return float(np.prod(s) ** (1.0 / len(s)))


def _aspect(P):
    s = np.linalg.svd(P - P.mean(axis=0), compute_uv=False)
    return s[0] / s[-1]


def _convex_polygon(rng, m, ccw=True):
    """A random strictly convex polygon: m sorted angles on a random rotated ellipse, moved."""
    ang = np.sort(rng.uniform(0, 2 * np.pi, m))
    while np.min(np.diff(np.concatenate([ang, [ang[0] + 2 * np.pi]]))) < 0.05:
        ang = np.sort(rng.uniform(0, 2 * np.pi, m))
    a, b = rng.uniform(1, 4), rng.uniform(1, 4)
    th = rng.uniform(0, np.pi)
    Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    P = np.stack([a * np.cos(ang), b * np.sin(ang)], axis=1) @ Rm.T + rng.uniform(-3, 3, 2)
    return P if ccw else P[::-1].copy()


def _ray_cast(poly, P):
    """Independent point-in-polygon: even-odd ray casting along +x (no cross products of edges)."""
    x, y = P[:, 0], P[:, 1]
    inside = np.zeros(len(P), dtype=bool)
    m = len(poly)
    for i in range(m):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % m]
        if y1 == y2:
            continue
        straddle = (y1 > y) != (y2 > y)
        xc = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        inside ^= straddle & (x < xc)
    return inside


def _boundary_distance(poly, P):
    """Unsigned distance of the points P (k, 2) to the polygon's boundary (its edges as segments)."""
    P = np.atleast_2d(P)
    best = np.full(len(P), np.inf)
    m = len(poly)
    for i in range(m):
        a, b = poly[i], poly[(i + 1) % m]
        d = b - a
        t = np.clip(((P - a) @ d) / (d @ d), 0.0, 1.0)
        best = np.minimum(best, np.linalg.norm(P - (a + t[:, None] * d), axis=1))
    return best


def _outside_by(poly, P):
    """How far the points lie OUTSIDE the convex polygon (0 for points inside): the largest outward
    signed distance to an edge line, the winding found from the shoelace area."""
    P = np.atleast_2d(P)
    m = len(poly)
    area2 = sum(poly[i, 0] * poly[(i + 1) % m, 1] - poly[(i + 1) % m, 0] * poly[i, 1] for i in range(m))
    sgn = 1.0 if area2 > 0 else -1.0
    worst = np.full(len(P), -np.inf)
    for i in range(m):
        a, b = poly[i], poly[(i + 1) % m]
        e = b - a
        nrm = sgn * np.array([e[1], -e[0]]) / np.linalg.norm(e)     # outward for either winding
        worst = np.maximum(worst, (P - a) @ nrm)
    return np.maximum(worst, 0.0)


def _len_inside_dense(poly, pts, N=20000):
    """Length of the polyline inside the polygon by dense midpoint sampling and ray casting."""
    total = 0.0
    for p0, p1 in zip(pts[:-1], pts[1:]):
        t = (np.arange(N) + 0.5) / N
        S = p0 + t[:, None] * (p1 - p0)
        total += np.linalg.norm(p1 - p0) * _ray_cast(poly, S).mean()
    return total


# ---------- Composite ----------

class CompositeContract(unittest.TestCase):

    def check_placement(self, setups):
        """The worst errors of property 1 over the set-ups (shared with the N-D test and SeededBugs)."""
        err = {"affine": 0.0, "fit_res": 0.0, "fit_scale": 0.0, "anchor": 0.0, "own": 0.0, "master": 0.0}
        used = 0
        for master, local, at, comp, X in setups:
            ok = local.view(X)["valid"]
            Xv = X[ok]
            if len(Xv) < 10:
                continue
            used += 1
            pl = local.project(Xv)
            for g in ("fix", "own", "sized"):
                G = comp.group(g)
                q = comp.project(Xv, g)
                err["affine"] = max(err["affine"], np.abs(q - (G["scale"] * pl + G["shift"])).max())
                s, t, res = _fit_scale_shift(pl, q)
                err["fit_res"] = max(err["fit_res"], res)
                err["fit_scale"] = max(err["fit_scale"], abs(s / G["scale"] - 1.0))
            err["anchor"] = max(err["anchor"], np.abs(comp.project(at, "fix") - master.project(at)).max())
            err["own"] = max(err["own"], np.abs(comp.project(Xv, "own") - pl).max())
            pm = master.project(X)
            for g in ("never-added", None):
                err["master"] = max(err["master"], np.nanmax(np.abs(comp.project(X, g) - pm)))
                self.assertTrue(np.array_equal(np.isnan(comp.project(X, g)), np.isnan(pm)))
        return err, used

    def _assert_placement(self, setups, minimum):
        err, used = self.check_placement(setups)
        self.assertGreaterEqual(used, minimum, "too few set-ups had enough visible points")
        _note("TOL_PX", max(err["affine"], err["fit_res"], err["anchor"]))
        _note("TOL_FIT_SCALE", err["fit_scale"])
        self.assertLessEqual(err["affine"], TOL_PX)
        self.assertLessEqual(err["fit_res"], TOL_PX)
        self.assertLessEqual(err["fit_scale"], TOL_FIT_SCALE)
        self.assertLessEqual(err["anchor"], TOL_PX)
        self.assertEqual(err["own"], 0.0)
        self.assertEqual(err["master"], 0.0)

    def test_1_one_scale_and_shift(self):
        """Proves the paper's contract over 200 random 3D set-ups (random master, random local camera
        of a random central lens, random anchor in front of both): a group's picture is its own
        camera's picture moved by ONE scale and shift (checked against the stored placement AND by a
        least-squares fit of one scalar scale + shift to the two pictures, residual <= TOL_PX); with
        anchor "master" the anchor lands where the master draws it; with anchor "none", size "own"
        the picture IS the local camera's; a never-added group and None are the master's picture."""
        setups = _setups(101, 200, 3)
        self.assertTrue(any(comp.group("fix")["scale"] != 1.0 for _, _, _, comp, _ in setups))
        self._assert_placement(setups, 190)

    def test_2_master_decides_depth(self):
        """Proves one camera decides what hides what: comp.depth and view()["depth"] are the master's
        for every group, view()["local_depth"] the group's own; order() sorts far to near by the
        master's depth (checked against |X - eye| computed here), an unseen point first. CONTROL: two
        things in opposite depth order for the group's camera are ordered as the master says."""
        n_hidden = 0
        for master, local, at, comp, X in _setups(202, 50, 3):
            dm = np.linalg.norm(X - master.c, axis=1)            # central masters: depth is the distance
            for g in ("fix", "own", "sized", None, "nope"):
                np.testing.assert_allclose(comp.depth(X, g), dm, rtol=1e-12)
                v = comp.view(X, g)
                np.testing.assert_allclose(v["depth"], dm, rtol=1e-12)
                np.testing.assert_allclose(v["local_depth"], comp.camera_of(g).depth(X), rtol=0)
            behind = master.c - 3.0 * master.forward
            anchors = {"a%d" % k: X[k] for k in range(6)}
            anchors["hidden"] = behind
            names = list(anchors)
            got = comp.order(anchors)
            expect = sorted(names[:-1], key=lambda k: -np.linalg.norm(anchors[k] - master.c))
            if master.view(behind)["valid"]:
                # straight behind to rounding is still inside a 180-degree lens's domain (theta < pi)
                continue
            n_hidden += 1
            self.assertEqual(got[0], "hidden")
            self.assertEqual(got[1:], expect)
        self.assertGreaterEqual(n_hidden, 40)
        self.assertEqual(nd.Composite(_control_scene()[0]).order({}), [])
        self.assertLessEqual(self.check_depth_control(), 0.0)

    def check_depth_control(self):
        """The CONTROL of property 2: master at the origin looking +z, the group's camera on the far
        side looking back. P is nearer the master, Q nearer the group's camera. Returns 0 when depth()
        and order() follow the master, else the size of the disagreement."""
        master, local, P, Q, comp = _control_scene()
        X = np.array([P, Q])
        dl = local.depth(X)
        self.assertGreater(dl[0], dl[1])                     # the local camera: P is the far one
        d = comp.depth(X, "fig")
        bad = 0.0
        if not d[1] > d[0]:                                  # the master: Q is the far one
            bad = max(bad, float(d[0] - d[1]))
        bad = max(bad, float(np.abs(d - master.depth(X)).max()))
        if comp.order({"P": P, "Q": Q}) != ["Q", "P"]:
            bad = max(bad, 1.0)
        return bad

    def test_3_object_size(self):
        """Proves the object-size constraint: the magnification of the placed group at its anchor
        (computed here from comp.jacobian's singular values, not by magnification()) equals the
        master's magnification there for size "master", the local camera's for size "own"; with size
        "master", anchor "none" the anchor's picture stays where the LOCAL camera put it."""
        worst, worst_px, n_master = 0.0, 0.0, 0
        for master, local, at, comp, X in _setups(303, 200, 3):
            mm, ml = cp.magnification(master, at), cp.magnification(local, at)
            for g in ("fix", "own", "sized"):
                placed = _geomean_sv(comp.jacobian(at, g))
                target = mm if comp.group(g)["size"] == "master" else ml
                n_master += comp.group(g)["size"] == "master"
                worst = max(worst, abs(placed / target - 1.0))
                worst = max(worst, abs(comp.group(g)["scale"] * ml / target - 1.0))
            worst_px = max(worst_px, np.abs(comp.project(at, "sized") - local.project(at)).max())
        self.assertGreater(n_master, 250)
        _note("TOL_MAG", worst)
        _note("TOL_PX", worst_px)
        self.assertLessEqual(worst, TOL_MAG)
        self.assertLessEqual(worst_px, TOL_PX)

    def check_direct_ball(self):
        """(aspect - 1 through the group's direct camera, centre error in px, aspect through master)."""
        master, t, comp, outline = _ball_scene()
        through_master = master.project(outline)
        placed = comp.project(outline, "ball")
        return abs(_aspect(placed) - 1.0), np.abs(placed.mean(axis=0) - master.project(t)).max(), _aspect(through_master)

    def test_4_direct_orientation(self):
        """Proves the direct-orientation constraint, the classical case: a wide gnomonic master (fov
        100 degrees) draws a ball well off its axis as an ellipse (aspect > ASPECT_MIN); its "direct"
        group draws it as a circle (aspect within TOL_ROUND of 1), centred exactly where the master
        draws the ball's centre. direct_camera keeps the eye, lens and picture scale, is a rotation of
        det +1 and puts `at` on its principal point, in 3D, 4D and 5D; a Chain or an orthographic
        master is refused."""
        round_err, centre_err, asp_master = self.check_direct_ball()
        _note("TOL_ROUND", round_err)
        _note("TOL_PX", centre_err)
        _note_min("ASPECT_MIN (measured)", asp_master)
        self.assertGreater(asp_master, ASPECT_MIN)
        self.assertLessEqual(round_err, TOL_ROUND)
        self.assertLessEqual(centre_err, TOL_PX)
        rng = np.random.default_rng(404)
        worst = 0.0
        for n in (3, 4, 5):
            for _ in range(30):
                at = rng.normal(size=n) * 4
                lens = AZIMUTHAL[rng.integers(len(AZIMUTHAL))]
                master = _cam_seeing(rng, n, at, lens, "m")
                master = master.with_(R=tf.random_rotation(n, rng))     # `at` now anywhere, even behind
                if np.linalg.norm(master.to_camera(at)[:-1]) < 1e-3:
                    continue
                d = cp.direct_camera(master, at)
                worst = max(worst, np.abs(d.c - master.c).max())
                worst = max(worst, np.abs(d.R @ d.R.T - np.eye(n)).max(), abs(np.linalg.det(d.R) - 1.0))
                worst = max(worst, np.abs(d.project(at) - d.center).max())
                self.assertIs(d.lens, master.lens)
                np.testing.assert_array_equal(d.A, master.A)
                np.testing.assert_array_equal(d.center, master.center)
                Y = d.to_camera(at)
                self.assertGreater(Y[-1], 0.0)                              # in front, on the axis
        _note("TOL_DIRECT", worst)
        self.assertLessEqual(worst, TOL_DIRECT)
        cam3 = nd.Camera.look_at([0, 0, -5], [0, 0, 0], f=500)
        cam4 = nd.Camera.look_at([0, 0, 0, -5], [0, 0, 0, 0], f=500)
        chain = nd.Chain([cam4, cam3])
        ortho = nd.Camera.look_at([0, 0, -5], [0, 0, 0], lens="orthographic", f=50)
        for m, at in ((chain, [0, 0, 1, 2]), (ortho, [1, 0, 0])):
            with self.assertRaisesRegex(ValueError, "central camera"):
                cp.direct_camera(m, at)
            with self.assertRaisesRegex(ValueError, "central camera"):
                nd.Composite(m).add("g", camera="direct", at=at)

    def test_5_one_jacobian_per_viewpoint(self):
        """Proves one Jacobian per viewpoint: comp.jacobian(X, g) == scale * local.jacobian(X), and
        differs from the master's by at least JAC_DIFF_MIN (relative) for a group with another camera;
        surface_map through a group reports the local camera's id and the J of the same map through a
        camera whose picture scale is multiplied by the group's scale."""
        worst, least_diff, used = 0.0, np.inf, 0
        for master, local, at, comp, X in _setups(505, 100, 3):
            Xv = X[local.view(X)["valid"] & master.view(X)["valid"]]
            if len(Xv) < 10:
                continue
            used += 1
            for g in ("fix", "own", "sized"):
                Jc = comp.jacobian(Xv, g)
                Jl = comp.group(g)["scale"] * local.jacobian(Xv)
                worst = max(worst, (np.abs(Jc - Jl).max(axis=(1, 2)) / np.abs(Jl).max(axis=(1, 2))).max())
                Jm = master.jacobian(Xv)
                least_diff = min(least_diff, (np.linalg.norm(Jc - Jm, axis=(1, 2)) / np.linalg.norm(Jm, axis=(1, 2))).min())
        self.assertGreaterEqual(used, 90)
        # surface_map through a group
        master, local, P, Q, comp = _control_scene()
        scale = comp.group("fig")["scale"]
        self.assertNotAlmostEqual(scale, 1.0, places=3)
        chart = nd.plane_chart([0, 0, 0], [0.5, 0, 0], [0, 0.3, 0.1])
        T = np.eye(4)
        T[:3, :3] = tf.rot_euler(20, 10, 5)
        T[:3, 3] = [0.3, -0.2, 7.0]
        u, v = np.meshgrid(np.linspace(-1, 1, 7), np.linspace(-1, 1, 5))
        uv = np.stack([u, v], axis=-1)
        sm = nd.surface_map(comp, chart, uv, T, group="fig")
        self.assertEqual(sm["camera"], local.id)
        ref = nd.surface_map(local.with_(A=scale * local.A, id="scaled"), chart, uv, T)
        self.assertTrue(np.all(ref["valid"]))
        worst = max(worst, np.abs(sm["J"] - ref["J"]).max() / np.abs(ref["J"]).max())
        smm = nd.surface_map(master, chart, uv, T)
        least_diff = min(least_diff, (np.linalg.norm(sm["J"] - smm["J"], axis=(-2, -1))
                                      / np.linalg.norm(smm["J"], axis=(-2, -1))).min())
        np.testing.assert_allclose(sm["depth"], master.depth(sm["world"]), rtol=1e-12)
        _note("TOL_JAC", worst)
        _note_min("JAC_DIFF_MIN (measured)", least_diff)
        self.assertLessEqual(worst, TOL_JAC)
        self.assertGreater(least_diff, JAC_DIFF_MIN)

    def test_6_polylines_and_vanishing(self):
        """Proves the curves of a group are the local camera's curves placed: comp.polylines(A, B,
        group=g) has the same pieces as polylines() through the local camera, at tol / scale (the
        tolerance is in picture units), each point placed by the group's scale and shift; and
        comp.vanishing(d, g) is the local camera's vanishing point placed."""
        rng = np.random.default_rng(606)
        worst, n_pts, n_van = 0.0, 0, 0
        for master, local, at, comp, X in _setups(606, 40, 3):
            if not local.central:
                continue
            A, B = X[:5], X[5:10]
            for g in ("fix", "own", "sized"):
                G = comp.group(g)
                got, _ = comp.polylines(A, B, group=g)
                ref, _ = nd.polylines(local, A, B, tol=0.25 / G["scale"])
                self.assertEqual([len(s) for s in got], [len(s) for s in ref])
                for sg, sr in zip(got, ref):
                    for pg, pr in zip(sg, sr):
                        self.assertEqual(pg.shape, pr.shape)
                        worst = max(worst, np.abs(pg - (G["scale"] * pr + G["shift"])).max())
                        n_pts += len(pg)
                d = rng.normal(size=(10, 3))
                vl = local.vanishing(d)
                ok = np.all(np.isfinite(vl), axis=1)
                n_van += ok.sum()
                vg = comp.vanishing(d, g)
                worst = max(worst, np.abs(vg[ok] - (G["scale"] * vl[ok] + G["shift"])).max())
                self.assertTrue(np.all(np.isnan(vg[~ok])))
        self.assertGreater(n_pts, 500)
        self.assertGreater(n_van, 200)
        _note("TOL_PX", worst)
        self.assertLessEqual(worst, TOL_PX)

    def test_7_refusals(self):
        """Proves each refusal is a ValueError that says why: a group camera of another dimension; an
        anchor behind the master with anchor "master"; an unknown anchor, size or camera string; a
        missing `at` where one is needed (anchor "master", size "master", "direct"); a "direct"
        group with anchor "none"."""
        master = nd.Camera.look_at([0, 0, -5], [0, 0, 0], f=500, size=(800, 600), id="m")
        local = nd.Camera.look_at([3, 1, -4], [0, 0, 0], lens="stereographic", f=400, id="l")
        cam4 = nd.Camera.look_at([0, 0, 0, -5], [0, 0, 0, 0], f=500, id="c4")
        comp = nd.Composite(master)
        cases = [
            (dict(camera=cam4, at=[0, 0, 0, 0], anchor="none"), "maps 4-space to a 3-dimensional picture"),
            (dict(camera=local, at=[0, 0, -8]), "not visible to the master"),
            (dict(camera=local, at=[0, 0, 0], anchor="fixed"), "anchor must be 'master' or 'none'"),
            (dict(camera=local, at=[0, 0, 0], size="big"), "size must be 'own' or 'master'"),
            (dict(camera="indirect", at=[0, 0, 0]), "camera must be a camera, None or 'direct'"),
            (dict(camera=local), "needs its anchor point `at`"),
            (dict(camera=local, anchor="none", size="master"), "needs its anchor point `at`"),
            (dict(camera="direct", anchor="none"), "needs its anchor point `at`"),
            (dict(camera="direct", at=[1, 0, 0], anchor="none"), "needs anchor 'master'"),
        ]
        for kw, phrase in cases:
            with self.subTest(kw=kw):
                with self.assertRaises(ValueError) as cm:
                    comp.add("g", **kw)
                self.assertIn(phrase, str(cm.exception))
        self.assertEqual(comp.groups, [])
        # the same refusals through the constructor
        with self.assertRaisesRegex(ValueError, "not visible to the master"):
            nd.Composite(master, {"g": {"camera": local, "at": [0, 0, -8]}})

    def test_8_nd_placement(self):
        """Proves property 1 in N-D: a Composite of two 4D -> 3D cameras (40 random set-ups, every
        azimuthal lens) is the local picture under one scale and shift, anchors on the master's
        picture, "own" groups unchanged, unknown groups the master's."""
        setups = _setups(808, 40, 4)
        self.assertEqual(setups[0][3].dim_out, 3)
        self._assert_placement(setups, 38)


def _control_scene():
    """Master at the origin looking +z; the group "fig" seen by a stereographic camera from z = 16
    looking back, anchored at its centre with size "master". P (z = 5) is near the master, Q (z = 11)
    near the group's camera."""
    master = nd.Camera.look_at([0, 0, 0], [0, 0, 10], f=600, size=(800, 600), id="master")
    local = nd.Camera.look_at([1.5, 0.5, 16], [0, 0, 8], lens="stereographic", f=450, size=(800, 600), id="fig-cam")
    P, Q = np.array([0.2, 0.1, 5.0]), np.array([-0.3, 0.2, 11.0])
    comp = nd.Composite(master, {"fig": {"camera": local, "at": [0, 0, 8], "anchor": "master", "size": "master"}})
    return master, local, P, Q, comp


def _ball_scene():
    """A wide gnomonic master (100 degrees across) and a unit ball 40 degrees off its axis, with a
    "direct" group anchored at the ball's centre."""
    master = nd.Camera.look_at([0, 0, 0], [0, 0, 1], fov=100, size=(1200, 900), id="wide")
    ang = np.deg2rad(40.0)
    t = 10.0 * np.array([np.sin(ang), 0.15, np.cos(ang)])
    comp = nd.Composite(master, {"ball": {"camera": "direct", "at": t, "anchor": "master"}})
    outline = sh.ellipsoid_outline(np.eye(3), t, eye=master.c)
    return master, t, comp, outline


# ---------- Regions ----------

TOP = np.array([[0, 0], [800, 0], [800, 300], [0, 300]], dtype=float)
BOTTOM = np.array([[0, 300], [0, 600], [800, 600], [800, 300]], dtype=float)     # the other winding


def _two_cams(lens="gnomonic"):
    a = nd.Camera.look_at([-2, 1, -10], [0, 0, 0], lens=lens, f=700, size=(800, 600), id="A")
    b = nd.Camera.look_at([3, -2, -9], [0.5, 1, 0], lens=lens, f=600, size=(800, 600), id="B")
    return a, b


class RegionsContract(unittest.TestCase):

    def check_in_convex(self):
        """Disagreements of in_convex with ray casting, both windings, points not within 1e-7 of an edge."""
        rng = np.random.default_rng(909)
        bad, used = 0, 0
        for trial in range(40):
            poly = _convex_polygon(rng, int(rng.integers(3, 12)), ccw=bool(trial % 2))
            P = rng.uniform(-8, 8, (5000, 2))
            keep = _boundary_distance(poly, P) > 1e-7
            got = cp.in_convex(poly, P)[keep]
            bad += int(np.sum(got != _ray_cast(poly, P[keep])))
            used += int(keep.sum())
        return bad, used

    def test_9_in_convex(self):
        """Proves in_convex agrees with an independent even-odd ray-casting test on 5000 random points
        for each of 40 random convex polygons, half of each winding (both outcomes occur in bulk);
        vertices and edge midpoints count as inside; an (a, b, 2) batch of points keeps its shape."""
        bad, used = self.check_in_convex()
        self.assertGreater(used, 199000)
        self.assertEqual(bad, 0)
        rng = np.random.default_rng(910)
        for ccw in (True, False):
            poly = _convex_polygon(rng, 6, ccw)
            P = rng.uniform(-8, 8, (5000, 2))
            r = _ray_cast(poly, P)
            self.assertGreater(r.sum(), 200)
            self.assertGreater((~r).sum(), 200)
            self.assertTrue(np.all(cp.in_convex(poly, poly)))
            self.assertTrue(np.all(cp.in_convex(poly, (poly + np.roll(poly, -1, axis=0)) / 2)))
            self.assertEqual(cp.in_convex(poly, P.reshape(50, 100, 2)).shape, (50, 100))

    def test_10_clip_polyline_convex(self):
        """Proves clip_polyline_convex keeps exactly the inside: every returned point is inside (within
        TOL_INSIDE); every piece end that is not a vertex of the polyline lies ON the boundary; every
        other point is a vertex of the polyline; the total length equals the dense-sampling length
        within TOL_LENGTH; a polyline wholly inside comes back as one unchanged piece; one wholly
        outside (even one whose box overlaps the polygon) as none."""
        rng = np.random.default_rng(1010)
        out_worst, on_worst, vert_worst, len_worst = 0.0, 0.0, 0.0, 0.0
        n_cut_ends, n_len = 0, 0
        for trial in range(150):
            poly = _convex_polygon(rng, int(rng.integers(3, 9)), ccw=bool(trial % 2))
            pts = np.cumsum(rng.normal(size=(int(rng.integers(3, 10)), 2)) * 1.5, axis=0) + poly.mean(axis=0) + rng.uniform(-2, 2, 2)
            pieces = cp.clip_polyline_convex(poly, pts)
            total = 0.0
            for p in pieces:
                self.assertGreaterEqual(len(p), 2)
                out_worst = max(out_worst, _outside_by(poly, p).max())
                total += np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
                dv = np.array([np.linalg.norm(pts - q, axis=1).min() for q in p])
                for j in (0, len(p) - 1):
                    if dv[j] > TOL_VERTEX:
                        on_worst = max(on_worst, _boundary_distance(poly, p[j])[0])
                        n_cut_ends += 1
                if len(p) > 2:
                    vert_worst = max(vert_worst, dv[1:-1].max())
            dense = _len_inside_dense(poly, pts)
            if dense > 1.0:
                n_len += 1
                len_worst = max(len_worst, abs(total / dense - 1.0))
            else:
                self.assertLess(abs(total - dense), 0.02)
        self.assertGreater(n_cut_ends, 60)
        self.assertGreater(n_len, 50)
        # wholly inside: one unchanged piece; wholly outside: nothing
        for ccw in (True, False):
            poly = _convex_polygon(rng, 7, ccw)
            c = poly.mean(axis=0)
            inner = c + (poly - c)[[0, 2, 4, 1, 3]] * 0.6
            pieces = cp.clip_polyline_convex(poly, inner)
            self.assertEqual(len(pieces), 1)
            self.assertEqual(pieces[0].shape, inner.shape)
            vert_worst = max(vert_worst, np.abs(pieces[0] - inner).max())
            self.assertEqual(cp.clip_polyline_convex(poly, inner + 100.0), [])
        tri = np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 4.0]])
        self.assertEqual(cp.clip_polyline_convex(tri, np.array([[3.0, 4.0], [4.0, 3.0], [5.0, 1.0]])), [])
        self.assertEqual(cp.clip_polyline_convex(tri, np.array([[1.0, 1.0]])), [])
        _note("TOL_INSIDE", max(out_worst, on_worst))
        _note("TOL_VERTEX", vert_worst)
        _note("TOL_LENGTH", len_worst)
        self.assertLessEqual(out_worst, TOL_INSIDE)
        self.assertLessEqual(on_worst, TOL_INSIDE)
        self.assertLessEqual(vert_worst, TOL_VERTEX)
        self.assertLessEqual(len_worst, TOL_LENGTH)

    def check_regions_views(self, X):
        """Disagreements of views()["inside"] with valid & (independent) point-in-polygon."""
        a, b = _two_cams()
        reg = nd.Regions([(a, TOP), (b, BOTTOM)])
        bad = 0
        for v, cam, poly in zip(reg.views(X), (a, b), (TOP, BOTTOM)):
            ref = cam.view(X)
            px = ref["px"]
            mine = np.zeros(len(X), dtype=bool)
            mine[ref["valid"]] = _ray_cast(poly, px[ref["valid"]])
            bad += int(np.sum(v["inside"] != mine))
        return bad

    def test_11_regions_views(self):
        """Proves Regions.views: `inside` is exactly valid & in_convex(polygon, px) (and agrees with
        ray casting); with cameras on the top and bottom halves, points drawn by both, by one and by
        neither all occur (counted); seam_mask labels picture points by region, the first region on a
        shared edge, -1 outside; a camera without a 2D picture and cameras of different dimensions
        are refused. CONTROL: swapping the polygons changes which camera draws a given point."""
        rng = np.random.default_rng(1111)
        a, b = _two_cams()
        reg = nd.Regions([(a, TOP), (b, BOTTOM)], id="split")
        X = rng.uniform(-6, 6, (4000, 3))
        X[:200, 2] = -20.0                                  # behind both cameras
        views = reg.views(X)
        self.assertEqual([v["region"] for v in views], [0, 1])
        self.assertEqual([v["camera"] for v in views], ["A", "B"])
        for v, (cam, poly) in zip(views, reg.parts):
            ref = cam.view(X)
            np.testing.assert_array_equal(v["inside"], ref["valid"] & cp.in_convex(poly, ref["px"]))
            np.testing.assert_array_equal(v["valid"], ref["valid"])
            self.assertFalse(np.any(v["inside"][:200]))
        P = rng.uniform(-6, 6, (2000, 3))
        P = P[np.min([_boundary_distance(TOP, a.project(P)), _boundary_distance(BOTTOM, b.project(P))], axis=0) > 1e-6]
        self.assertEqual(self.check_regions_views(P), 0)
        ins = np.stack([v["inside"] for v in views])
        both, one, neither = (ins.sum(0) == 2).sum(), (ins.sum(0) == 1).sum(), (ins.sum(0) == 0).sum()
        self.assertGreater(both, 50)
        self.assertGreater(one, 50)
        self.assertGreater(neither, 50)
        # seam_mask
        Q = np.stack(np.meshgrid(np.linspace(-50, 850, 37), np.linspace(-50, 650, 29)), axis=-1)
        lab = reg.seam_mask(Q)
        x, y = Q[..., 0], Q[..., 1]
        on_page = (x >= 0) & (x <= 800)
        expect = np.where(on_page & (y >= 0) & (y <= 300), 0, np.where(on_page & (y > 300) & (y <= 600), 1, -1))
        np.testing.assert_array_equal(lab, expect)
        self.assertEqual(int(reg.seam_mask([400.0, 300.0])), 0)
        self.assertEqual(int(reg.seam_mask([400.0, 300.0 + 1e-6])), 1)
        self.assertEqual(int(reg.seam_mask([-1.0, 300.0])), -1)
        # refusals
        cam4 = nd.Camera.look_at([0, 0, 0, -5], [0, 0, 0, 0], f=500, id="c4")
        cam3 = nd.Camera.look_at([0, 0, -5], [0, 0, 0], f=500, id="c3")
        with self.assertRaisesRegex(ValueError, "must make a 2D picture"):
            nd.Regions([(a, TOP), (cam4, BOTTOM)])
        with self.assertRaisesRegex(ValueError, "same space"):
            nd.Regions([(a, TOP), (nd.Chain([cam4, cam3]), BOTTOM)])
        with self.assertRaisesRegex(ValueError, "at least 3"):
            nd.Regions([(a, TOP[:2])])
        with self.assertRaisesRegex(ValueError, "at least one"):
            nd.Regions([])
        # CONTROL: swap the polygons
        self.assertGreater(self.check_swap_control(X, views), 0)

    def check_swap_control(self, X, views):
        """How many points drawn by exactly one camera change camera when the polygons are swapped
        (with an explicit point checked first)."""
        a, b = _two_cams()
        swapped = nd.Regions([(a, BOTTOM), (b, TOP)]).views(X)
        before = np.stack([v["inside"] for v in views])
        after = np.stack([v["inside"] for v in swapped])
        only_a = before[0] & ~before[1]
        k = int(np.nonzero(only_a)[0][0])
        self.assertTrue(before[0, k] and not before[1, k])
        self.assertFalse(np.array_equal(before[:, k], after[:, k]))
        return int(np.sum(np.any(before[:, only_a] != after[:, only_a], axis=0)))

    def test_12_regions_polylines(self):
        """Proves Regions.polylines(k, A, B): every returned point lies inside region k's polygon
        (within TOL_INSIDE) and on camera k's picture of its segment (within the polylines tolerance
        POLY_TOL of a 20001-sample picture of it), through a curving (stereographic) lens."""
        rng = np.random.default_rng(1212)
        a, b = _two_cams("stereographic")
        reg = nd.Regions([(a, TOP), (b, BOTTOM)])
        A = rng.uniform(-6, 6, (25, 3))
        B = rng.uniform(-6, 6, (25, 3))
        out_worst, off_worst, n_pts = 0.0, 0.0, 0
        t = np.linspace(0, 1, 20001)
        for k, (cam, poly) in enumerate(reg.parts):
            pieces, info = reg.polylines(k, A, B)
            self.assertEqual(len(pieces), len(A))
            for i, seg in enumerate(pieces):
                if not seg:
                    continue
                curve = cam.project(A[i] + t[:, None] * (B[i] - A[i]))
                curve = curve[np.all(np.isfinite(curve), axis=1)]
                for p in seg:
                    out_worst = max(out_worst, _outside_by(poly, p).max())
                    for q in p:
                        off_worst = max(off_worst, np.linalg.norm(curve - q, axis=1).min())
                        n_pts += 1
        self.assertGreater(n_pts, 100)
        _note("TOL_INSIDE", out_worst)
        _note("POLY_TOL", off_worst)
        self.assertLessEqual(out_worst, TOL_INSIDE)
        self.assertLessEqual(off_worst, POLY_TOL)


# ---------- mutation controls ----------

class SeededBugs(unittest.TestCase):
    """Each test: a property check returning the worst error; small on the real code; LARGE once one bug
    is seeded with mock.patch.object. A check that does not move under its bug would be a vacuous test."""

    def _small_then_large(self, check, small, patcher):
        real = check()
        self.assertLessEqual(real, small)
        with patcher:
            bugged = check()
        self.assertGreater(bugged, BUG_LARGE, "the seeded bug was NOT caught (error %g)" % bugged)
        _note("bug caught: %s" % self._testMethodName[5:], bugged)
        return real, bugged

    def test_depth_is_local(self):
        """Composite.depth returning the group camera's depth turns property 2's CONTROL red."""
        cc = CompositeContract("test_2_master_decides_depth")

        def bug(self_, X, group=None):
            return self_.camera_of(group).depth(X)

        self._small_then_large(cc.check_depth_control, 0.0, mock.patch.object(cp.Composite, "depth", bug))

    def test_shift_sign(self):
        """The anchoring shift with its sign flipped is caught by property 1 (the anchor lands where
        the master draws it)."""
        cc = CompositeContract("test_1_one_scale_and_shift")
        orig = cp.Composite.add

        def bug(self_, name, *a, **k):
            orig(self_, name, *a, **k)
            self_._groups[name]["shift"] = -self_._groups[name]["shift"]

        def check():
            return cc.check_placement(_setups(101, 30, 3))[0]["anchor"]

        self._small_then_large(check, TOL_PX, mock.patch.object(cp.Composite, "add", bug))

    def test_direct_is_master(self):
        """direct_camera returning the master unchanged is caught by property 4 (the ball is not round)."""
        cc = CompositeContract("test_4_direct_orientation")

        def check():
            return cc.check_direct_ball()[0]

        self._small_then_large(check, TOL_ROUND, mock.patch.object(cp, "direct_camera", lambda m, at, id=None: m))

    def test_in_convex_flipped(self):
        """in_convex with one comparison flipped (<= 1e-9 -> >= 1e-9, so one winding never holds a
        point) is caught by property 9 (ray casting) and by property 11 (Regions.views)."""
        def bug(poly, P):
            poly = np.asarray(poly, dtype=float)
            P = np.asarray(P, dtype=float)
            a, b = poly, np.roll(poly, -1, axis=0)
            e = b - a
            cross = e[:, 0] * (P[..., None, 1] - a[:, 1]) - e[:, 1] * (P[..., None, 0] - a[:, 0])
            with np.errstate(invalid="ignore"):
                return np.all(cross >= -1e-9, axis=-1) | np.all(cross >= 1e-9, axis=-1)

        cr = RegionsContract("test_9_in_convex")

        def check9():
            bad, used = cr.check_in_convex()
            return bad / used

        self._small_then_large(check9, 0.0, mock.patch.object(cp, "in_convex", bug))
        P = np.random.default_rng(1113).uniform(-6, 6, (2000, 3))
        self._small_then_large(lambda: float(cr.check_regions_views(P)), 0.0, mock.patch.object(cp, "in_convex", bug))


if __name__ == "__main__":
    unittest.main(verbosity=1)
