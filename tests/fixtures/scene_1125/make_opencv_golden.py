"""Run where numpy and OpenCV are installed (OpenCV is not a dependency of the library): random cameras and points through OpenCV's own projection
functions, printed as JSON. The tests then hold scene_nd's pinhole and fisheye to these numbers.
Regenerate with: python3 make_opencv_golden.py > opencv_golden.json"""
import json, sys
import numpy as np, cv2
rng = np.random.default_rng(1125)
cases = []
for i in range(40):
    rvec = rng.normal(size=3) * rng.uniform(0.1, 1.5)
    R, _ = cv2.Rodrigues(rvec)
    c = rng.normal(size=3) * 2.0                                  # the eye, in world coordinates
    tvec = -R @ c
    f = float(rng.uniform(300, 1500)); cx, cy = float(rng.uniform(300, 600)), float(rng.uniform(400, 800))
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    Y = np.c_[rng.uniform(-1.2, 1.2, size=(25, 2)), np.ones(25)] * rng.uniform(1.0, 9.0, size=(25, 1))   # in front, up to ~60 deg off axis
    X = (Y - tvec) @ R                                            # world points: Y = R X + t
    pin, _ = cv2.projectPoints(X.reshape(-1, 1, 3), rvec, tvec, K, np.zeros(5))
    fish, _ = cv2.fisheye.projectPoints(X.reshape(-1, 1, 3), rvec, tvec, K, np.zeros(4))
    cases.append({"R": R.tolist(), "c": c.tolist(), "rvec": rvec.tolist(), "f": f, "center": [cx, cy], "X": X.tolist(),
                  "pinhole": pin.reshape(-1, 2).tolist(), "fisheye": fish.reshape(-1, 2).tolist()})
json.dump({"opencv": cv2.__version__, "numpy": np.__version__, "generated": "once, by make_opencv_golden.py",
           "what": "cv2.projectPoints (no distortion) and cv2.fisheye.projectPoints (D = 0: the equidistant model)",
           "cases": cases}, sys.stdout)
