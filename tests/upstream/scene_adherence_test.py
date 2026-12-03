"""scene_layout.adherence on REAL readings. Run as
`python3 -I test/python/scene_adherence_test.py` from the worktree root.

The fixtures in test/fixtures/scene_1125/readings/ are what ComfyUI's OpenposePreprocessor returned for
renders made with MOSS-Image (seed 1124), each beside the skeleton that was planned:

  kS_plan.skeleton.json         a hand-written skeleton (case K-S, a signalman)
  kS_S1_skeleton.openpose.json  the render made WITH that skeleton
  kS_S0_prose.openpose.json     the render of the same pose asked in prose alone (no skeleton)
  turn_F180.plan.json           a figure posed in 3D and projected from BEHIND by scene_layout
  turn_F180.openpose.json       its render
  turn_P180.plan.json / turn_P180_prose.openpose.json   the same view asked in prose alone (one box)
  three_panels.openpose.json    one page, three panels, three figures: three people in one reading

They are the first real readings this code has seen, and the numbers below are the ones measured that
day. The prose arms are the controls: the same scorer on a render that did NOT follow must score low.
"""
import json
import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "src"))
from structural3d import scene_layout as sl  # noqa: E402
from structural3d import scene_lift as lift  # noqa: E402

R = os.path.join(ROOT, "tests", "fixtures", "scene_1125", "readings")
SIZE = (832, 1216)


def plan(name):
    with open(os.path.join(R, name)) as fh:
        return json.load(fh)["elements"][0]


def reading(name, size=SIZE):
    return lift.read_openpose(os.path.join(R, name), *size)


class RealReadings(unittest.TestCase):

    def test_the_detector_found_one_whole_person_in_each_single_figure_render(self):
        for name in ("kS_S1_skeleton.openpose.json", "kS_S0_prose.openpose.json", "turn_F180.openpose.json",
                     "turn_P180_prose.openpose.json"):
            people = reading(name)
            self.assertEqual(len(people), 1, name)
            kp = people[0]["keypoints"]
            self.assertGreaterEqual(len(kp), 14, name)
            for x, y in kp.values():                      # in the caller's pixels, not fractions of a canvas
                self.assertTrue(0 <= x <= SIZE[0] and 0 <= y <= SIZE[1], (name, x, y))
            self.assertGreater(max(p[1] for p in kp.values()) - min(p[1] for p in kp.values()), 400, name)

    def test_a_hand_written_skeleton_that_was_followed_and_the_prose_control(self):
        p = plan("kS_plan.skeleton.json")
        with_skeleton = sl.adherence(p, reading("kS_S1_skeleton.openpose.json")[0]["keypoints"])
        prose = sl.adherence(p, reading("kS_S0_prose.openpose.json")[0]["keypoints"])
        # measured: 13 of 14 placed at a mean of 0.25 head with the skeleton; 11 of 14 at 0.40 in prose,
        # the raised wrist 1.23 heads from its plan (the colour-marker reading of the same render said 1.24)
        self.assertEqual((with_skeleton["compared"], with_skeleton["placed"]), (14, 13))
        self.assertAlmostEqual(with_skeleton["mean_off_heads"], 0.25, delta=0.02)
        self.assertEqual((prose["compared"], prose["placed"]), (14, 11))
        self.assertAlmostEqual(prose["joints"]["r_wrist"]["off_heads"], 1.23, delta=0.03)
        self.assertGreater(prose["mean_off_heads"], with_skeleton["mean_off_heads"] + 0.1)
        self.assertFalse(with_skeleton["mirrored_better"])
        self.assertGreater(with_skeleton["mirrored_mean_off_heads"], 1.5)       # a wrong-handed reading scores far worse

    def test_a_projected_figure_seen_from_behind_and_the_prose_control(self):
        followed = sl.adherence(plan("turn_F180.plan.json"), reading("turn_F180.openpose.json")[0]["keypoints"])
        prose = sl.adherence(plan("turn_P180.plan.json"), reading("turn_P180_prose.openpose.json")[0]["keypoints"])
        # measured: 13 of 13 limb joints placed, mean 0.18 head, no face found; prose alone 1 of 13
        self.assertEqual((followed["limbs"]["compared"], followed["limbs"]["placed"]), (13, 13))
        self.assertLess(followed["mean_off_heads"], 0.25)
        self.assertEqual(followed["face_found"], [])                            # a back view: the detector sees no face
        self.assertEqual(prose["limbs"]["compared"], 13)
        self.assertLessEqual(prose["limbs"]["placed"], 2)
        self.assertGreater(prose["limbs"]["mean_off_heads"], 1.0)

    def test_three_figures_on_one_page_are_three_people(self):
        people = reading("three_panels.openpose.json", (1216, 832))
        self.assertEqual(len(people), 3)
        centres = sorted(sum(p[0] for p in q["keypoints"].values()) / len(q["keypoints"]) for q in people)
        # one per panel of a 1216-wide strip of three
        self.assertTrue(centres[0] < 405 < centres[1] < 811 < centres[2], centres)

    def test_the_score_is_in_head_heights_so_it_does_not_change_with_size(self):
        p = plan("turn_F180.plan.json")
        kp = reading("turn_F180.openpose.json")[0]["keypoints"]
        base = sl.adherence(p, kp)
        big = json.loads(json.dumps(p))
        big["keypoints"] = {j: [2 * x, 2 * y] for j, (x, y) in p["keypoints"].items()}
        big["head_size"] = 2 * p["head_size"]
        twice = sl.adherence(big, {j: [2 * x, 2 * y] for j, (x, y) in kp.items()})
        self.assertEqual(twice["placed"], base["placed"])
        self.assertAlmostEqual(twice["mean_off_heads"], base["mean_off_heads"], delta=0.011)

    def test_control_swapping_left_and_right_in_the_reading_is_noticed(self):
        p = plan("kS_plan.skeleton.json")
        kp = reading("kS_S1_skeleton.openpose.json")[0]["keypoints"]
        swapped = {(("r_" + j[2:]) if j.startswith("l_") else ("l_" + j[2:]) if j.startswith("r_") else j): q for j, q in kp.items()}
        a = sl.adherence(p, swapped)
        self.assertTrue(a["mirrored_better"])
        self.assertGreater(a["mean_off_heads"], 1.5)


if __name__ == "__main__":
    unittest.main(verbosity=1)
