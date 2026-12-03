"""scene_nd's pinhole and fisheye against OpenCV's own numbers, run by
the source tree's own suite as `python3 -I test/python/scene_nd_opencv_test.py`.

OpenCV is not a dependency of the library: test/fixtures/scene_1125/opencv_golden.json was generated
ONCE in a separate environment that has it (OpenCV 4.14.0; make_opencv_golden.py beside it says how) and holds 40
random cameras, 25 points each, through cv2.projectPoints and cv2.fisheye.projectPoints. An oracle that
shares no code with the kernel: a wrong sign, a transposed rotation or a wrong lens profile shows here."""
import json
import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from structural3d import scene_nd as nd  # noqa: E402

GOLDEN = os.path.join(ROOT, "tests", "fixtures", "scene_1125", "opencv_golden.json")
TOL_PX = 1e-9          # measured: pinhole 9.1e-13 px, fisheye 6.8e-13 px
TOL_ROT = 1e-12        # measured: 1.0e-15
WRONG_LENS_MIN = 1.0   # px: the control must miss by at least this (measured: 62 px and more)


def _skew(w):
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


class OpenCV(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        with open(GOLDEN) as fh:
            cls.g = json.load(fh)

    def _worst(self, lens, key):
        worst = 0.0
        for c in self.g["cases"]:
            cam = nd.Camera(R=np.array(c["R"]), c=np.array(c["c"]), lens=lens, f=c["f"], center=c["center"])
            worst = max(worst, float(np.abs(cam.project(np.array(c["X"])) - np.array(c[key])).max()))
        return worst

    def test_the_file_is_what_it_says(self):
        self.assertEqual(len(self.g["cases"]), 40)
        self.assertTrue(self.g["opencv"].startswith("4."))
        self.assertTrue(all(len(c["X"]) == 25 for c in self.g["cases"]))

    def test_pinhole_is_cv2_projectPoints(self):
        self.assertLessEqual(self._worst("gnomonic", "pinhole"), TOL_PX)

    def test_equidistant_is_cv2_fisheye_projectPoints(self):
        self.assertLessEqual(self._worst("equidistant", "fisheye"), TOL_PX)

    def test_control_the_other_lens_misses_each(self):
        """The same poses through the WRONG lens miss OpenCV by tens of pixels: the two agreements above
        are about the lens profile, not only about the pose."""
        self.assertGreater(self._worst("equidistant", "pinhole"), WRONG_LENS_MIN)
        self.assertGreater(self._worst("gnomonic", "fisheye"), WRONG_LENS_MIN)
        self.assertGreater(self._worst("stereographic", "fisheye"), WRONG_LENS_MIN)

    def test_control_a_transposed_rotation_misses(self):
        worst = 0.0
        for c in self.g["cases"]:
            cam = nd.Camera(R=np.array(c["R"]).T, c=np.array(c["c"]), lens="gnomonic", f=c["f"], center=c["center"])
            q = cam.project(np.array(c["X"]))
            ok = np.all(np.isfinite(q), axis=1)
            if ok.any():
                worst = max(worst, float(np.abs(q[ok] - np.array(c["pinhole"])[ok]).max()))
        self.assertGreater(worst, WRONG_LENS_MIN)

    def test_rot_exp_is_cv2_Rodrigues(self):
        worst = max(float(np.abs(nd.rot_exp(_skew(c["rvec"])) - np.array(c["R"])).max()) for c in self.g["cases"])
        self.assertLessEqual(worst, TOL_ROT)
        worst = max(float(np.abs(nd.rot_axis_angle(c["rvec"], np.linalg.norm(c["rvec"])) - np.array(c["R"])).max())
                    for c in self.g["cases"])
        self.assertLessEqual(worst, TOL_ROT)


if __name__ == "__main__":
    unittest.main(verbosity=1)
