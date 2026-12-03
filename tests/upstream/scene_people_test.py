"""Tests for priv/geometry/scene_people.py: main / crowd / rejected triage of the people in one picture, and one
scene with all of them. Run as `python3 test/python/scene_people_test.py` from the worktree root.

Truth is a SYNTHETIC scene: figures of known poses placed in a row, projected through a known camera (what OpenPose
would read), their point map ray-cast from their solids. A merged detection is built the way OpenPose's grouping
fails on real crowds (a real case: one "person" whose arm and leg joints came from two villagers). Every claim
has a control that goes red if the claim is vacuous.
"""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from structural3d import scene_record as sr  # noqa: E402
from structural3d import scene_project as sp  # noqa: E402
from structural3d import scene_solid as so  # noqa: E402
from structural3d import figure_poses as fp  # noqa: E402
from structural3d import scene_people as spe  # noqa: E402

W, H = 1216, 832


def row(poses, spacing=0.75, depth_step=0.0, eye=(0.0, 1.5, 6.0)):
    """Figures side by side, facing the camera; their keypoints (as OpenPose would give) and the scene."""
    n = len(poses)
    nodes = [sr.node(f"p{i}", shape=fp.figure(p), translate=[(i - (n - 1) / 2) * spacing, 0.0, -i * depth_step])
             for i, p in enumerate(poses)]
    scene = sr.scene(dim=3, nodes=nodes, cameras=[sr.camera("c", eye=list(eye), target=[0, 0.9, 0], fov=50, w=W, h=H)])
    els = sp.project(scene, "c")[0]["elements"]
    by = {e["id"]: e for e in els}
    people = [{"keypoints": by[f"p{i}"]["keypoints"]} for i in range(n)]
    return scene, people


def pointmap(scene, step=4):
    g = sp.evaluate(scene).geom
    solids = [s for nid, x in g.items() for s in so.figure_solids(dict(zip(x["names"], x["points"].tolist())))]
    floor = {"type": "box", "centre": [0, -0.05, 0], "axes": np.eye(3).tolist(), "half": [8, 0.05, 8]}
    cam = sp.build_camera(scene["cameras"][0], scene)
    return so.pointmap(solids, cam, step=step, extras=[floor])["points"]


def merged(a, b):
    """One detection made of two people: a's torso and head, b's right arm and right leg."""
    kp = dict(a["keypoints"])
    for k in ("r_elbow", "r_wrist", "r_knee", "r_ankle"):
        if k in b["keypoints"]:
            kp[k] = b["keypoints"][k]
    return {"keypoints": kp}


class Plausible(unittest.TestCase):
    def test_a_real_figure_passes(self):
        _, ppl = row(["stand", "wave", "walk", "point"])
        for p in ppl:
            ok, why, T = spe.plausible(p, (W, H))
            self.assertTrue(ok, why)
            self.assertGreater(T, 10)

    def test_merged_detection_fails_and_says_why(self):
        _, ppl = row(["stand", "stand", "stand", "stand"], spacing=1.2)
        ok, why, _ = spe.plausible(merged(ppl[0], ppl[3]), (W, H))
        self.assertFalse(ok)
        self.assertTrue(any("two people" in w or "sideways" in w for w in why), why)
        # control: merging a person with ITSELF changes nothing and passes
        self.assertTrue(spe.plausible(merged(ppl[0], ppl[0]), (W, H))[0])

    def test_a_head_alone_is_not_a_person(self):
        ok, why, _ = spe.plausible({"keypoints": {"nose": [100, 100], "l_eye": [95, 95], "r_eye": [105, 95]}}, (W, H))
        self.assertFalse(ok)
        self.assertIn("torso", why[0])

    def test_torso_depth_spread_is_a_note_not_a_rejection(self):
        """Pre-registered as a rejection, it fired on 27 real single people for occlusion: now a note."""
        scene, ppl = row(["stand"])
        P = pointmap(scene)
        P2 = P.copy()
        q = ppl[0]["keypoints"]["l_hip"]
        i, j = int(q[0] / 4), int(q[1] / 4)
        P2[j - 6:j + 7, i - 6:i + 7] *= 0.6                 # something in front of the hip
        ok, notes, _ = spe.plausible(ppl[0], (W, H), points=P2)
        self.assertTrue(ok)
        self.assertTrue(any("in front" in n for n in notes), notes)


class Triage(unittest.TestCase):
    def test_three_people_are_an_ensemble_all_main(self):
        _, ppl = row(["stand", "wave", "point"])
        t = spe.triage((W, H), ppl)
        self.assertEqual(t["mode"], "ensemble")
        self.assertEqual([r["role"] for r in t["people"]], ["main"] * 3)

    def test_a_crowd_in_unison_has_no_standout(self):
        _, ppl = row(["attention"] * 7, spacing=0.6)
        t = spe.triage((W, H), ppl)
        self.assertEqual(t["mode"], "crowd")
        self.assertEqual([r["role"] for r in t["people"]].count("main"), 0)

    def test_the_one_doing_something_else_stands_out(self):
        poses = ["attention"] * 7
        poses[4] = "reach_up"
        _, ppl = row(poses, spacing=0.6)
        t = spe.triage((W, H), ppl)
        roles = [r["role"] for r in t["people"]]
        self.assertEqual(t["mode"], "crowd")
        self.assertEqual(roles[4], "main", t["people"][4])
        self.assertEqual(roles.count("main"), 1, roles)

    def test_mode_counts_present_people_not_fittable_ones(self):
        """Post-hoc fix: counting only ELIGIBLE people put 3 of 4 real crowds in ensemble mode."""
        _, ppl = row(["attention"] * 3, spacing=0.6)
        heads = [{"keypoints": {"nose": [500 + 40 * k, 200], "neck": [500 + 40 * k, 240], "l_eye": [495 + 40 * k, 195],
                                "r_eye": [505 + 40 * k, 195]}} for k in range(3)]
        t = spe.triage((W, H), ppl + heads)
        self.assertEqual(t["mode"], "crowd")
        self.assertEqual(t["present"], 6)
        self.assertEqual(t["eligible"], 3)

    def test_intent_names_a_main_and_a_group_makes_crowd(self):
        _, ppl = row(["attention"] * 6, spacing=0.6)
        box = spe._box(ppl[2]["keypoints"])
        named = {"elements": [{"id": "hero", "kind": "character", "bbox": box, "caption": "the baker"}]}
        t = spe.triage((W, H), ppl, intent=named)
        self.assertEqual(t["people"][2]["role"], "main")
        self.assertEqual(t["people"][2]["source"], "intent")
        self.assertEqual([r["role"] for r in t["people"]].count("main"), 1)
        _, few = row(["stand", "wave", "point"])
        xs = [spe._box(p["keypoints"]) for p in few]
        grp = {"elements": [{"id": "g", "kind": "character", "caption": "a group of villagers",
                             "bbox": [min(b[0] for b in xs), min(b[1] for b in xs), max(b[2] for b in xs), max(b[3] for b in xs)]}]}
        t2 = spe.triage((W, H), few, intent=grp)
        self.assertEqual([r["role"] for r in t2["people"]], ["crowd"] * 3)
        # control: without intent the same three are an ensemble
        self.assertEqual([r["role"] for r in spe.triage((W, H), few)["people"]], ["main"] * 3)


class NoSurvivor(unittest.TestCase):
    def test_fits_that_all_fail_leave_no_scale_hint(self):
        """A real case: every fit failed the post-fit check and scale_hint still reported 2.09 from them."""
        _, ppl = row(["stand", "wave"])
        old = spe.FIT_RESID
        spe.FIT_RESID = -1.0                      # every finished fit fails the residual check
        try:
            got = spe.scene_from_people((W, H), ppl)
        finally:
            spe.FIT_RESID = old
        self.assertEqual([r["role"] for r in got["people"]], ["rejected"] * 2)
        self.assertTrue(all(r["why"].startswith("fit failed") for r in got["people"]))
        self.assertIsNone(got["scale_hint"])
        self.assertEqual(got["main"] + got["crowd"], [])


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        poses = ["attention", "attention", "reach_up", "attention", "attention"]
        cls.scene, ppl = row(poses, spacing=0.7)
        cls.P = pointmap(cls.scene)
        cls.ppl = ppl + [merged(ppl[0], ppl[4])]
        cls.got = spe.scene_from_people((W, H), cls.ppl, points=cls.P)

    def test_roles(self):
        roles = [r["role"] for r in self.got["people"]]
        self.assertEqual(self.got["mode"], "crowd")
        self.assertEqual(roles[2], "main")
        self.assertEqual(roles[5], "rejected")
        self.assertEqual(sorted(roles[:5]), ["crowd"] * 4 + ["main"])

    def test_every_fitted_person_is_in_the_scene_once(self):
        ids = [n["id"] for n in self.got["scene"]["nodes"] if n["id"] != "ground"]
        self.assertEqual(sorted(ids), sorted(r["node"] for r in self.got["people"] if r["node"]))
        self.assertEqual(len(ids), 5)

    def test_crowd_fits_use_average_proportions_main_fits_its_own(self):
        for f in self.got["crowd"]:
            self.assertTrue(all(abs(v - 1.0) < 1e-9 for v in f["proportions"].values()), f["proportions"])
        self.assertEqual(len(self.got["main"]), 1)

    def test_rejected_person_is_a_presence_not_a_fit(self):
        r = self.got["people"][5]
        self.assertIsNone(r["node"])
        self.assertIn("presence", r)
        self.assertTrue(any("person 5 not fitted" in c for c in self.got["cautions"]))

    def test_fits_land_on_their_joints_and_are_one_size(self):
        for f in self.got["main"] + self.got["crowd"]:
            self.assertLess(f["residual"]["mean_off_heads"], 0.05)
        st = [f["stature"] for f in self.got["main"] + self.got["crowd"]]
        self.assertLess(max(st) / min(st), 1.15, st)
        self.assertAlmostEqual(self.got["scale_hint"], float(np.median(st)) / 1.70, places=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
