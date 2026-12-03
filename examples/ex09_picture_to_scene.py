"""ex09: a figure read from a PICTURE becomes a posed 3D figure, and is seen again from another side.

What it shows, with a real reading (the joints ComfyUI's OpenPose detector found in a
render of a signalman, one arm up and one level, picture 832 x 1216):

  1. scene_lift.figure_from_keypoints(): the 2D joints -> a scene with one figure and one camera.
     The printed mean_off_heads says how well the fitted figure, drawn again, lands on the joints.
  2. The DEPTH of each limb cannot be read from one picture: each segment tilts toward the viewer or
     away, and both draw the same picture. "ambiguous" lists the segments where both are plausible;
     alternatives() gives the other readings. Look at them from the side before trusting one.
  3. The same figure seen from behind, as layout boxes (scene_layout.figure_into_slot).
  4. scene_layout.adherence(): a planned skeleton scored against a reading, in head heights. Here
     the plan is the figure we just fitted, so the score is near perfect; against a render it is the
     measure of whether the model followed the plan.
  5. scene_lines.camera_from_segments(): the camera of a picture from its straight lines, here the
     lines of a small scene of boxes whose camera we know, so the answer can be checked.

Run: python3 -I ex09_picture_to_scene.py [outdir]     (writes one PNG; default outdir /tmp)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from structural3d import scene_record as sr          # noqa: E402
from structural3d import scene_project as sp         # noqa: E402
from structural3d import scene_layout as sl          # noqa: E402
from structural3d import scene_lift as lift          # noqa: E402
from structural3d import scene_lines as lines        # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("-")]
OUT = args[0] if args else "/tmp"
SIZE = (832, 1216)
# what the detector found (pixels, y down; l_/r_ are the man's own left and right)
READING = {"nose": [418, 287], "neck": [421, 370], "r_shoulder": [354, 359], "r_elbow": [335, 245], "r_wrist": [375, 140],
           "l_shoulder": [498, 388], "l_elbow": [613, 400], "l_wrist": [695, 363], "r_hip": [355, 576], "r_knee": [328, 770],
           "r_ankle": [301, 962], "l_hip": [464, 589], "l_knee": [492, 766], "l_ankle": [520, 960], "r_eye": [404, 273],
           "l_eye": [435, 272], "r_ear": [376, 289], "l_ear": [458, 287]}

# 1. lift
fit = lift.figure_from_keypoints(READING, SIZE)
print("1. facing:", fit["facing"], "| mean_off_heads:", round(fit["residual"]["mean_off_heads"], 3),
      "| worst joint:", round(fit["residual"]["max_off_heads"], 3), "| scene valid:", sr.validate(fit["scene"]) == [])
print("   assumed:", len(fit["assumed"]), "things, e.g.", fit["assumed"][0][:70])

# 2. the depth is a choice
amb = sorted(k for k, v in fit["segments"].items() if v["ambiguous"])
alts = lift.alternatives(fit, limit=6)
print("2. ambiguous segments:", amb)
print("   alternatives:", len(alts), "| each redraws the same picture: worst mean_off_heads",
      round(max(a["residual"]["mean_off_heads"] for a in alts), 3))

# 3. the fitted figure from behind, as layout boxes in a slot of a page
node = fit["node"]["id"]
got = sl.figure_into_slot(fit["scene"], node, [116, 96, 716, 1160], SIZE, yaw=180, pitch=4)
print("3. from behind:")
print("  ", sp.table({"elements": got["elements"]}))
png = os.path.join(OUT, "ex09_from_behind.png")
sl.overlay({"elements": got["elements"]}, png, scale=0.5)

# 4. a plan against a reading
again, _info = sp.project(fit["scene"], fit["camera"]["id"])
plan = [e for e in again["elements"] if e["id"] == node][0]
score = sl.adherence(plan, READING)
print("4. adherence of the reading to the fitted figure:", score["placed"], "of", score["compared"], "joints placed, mean",
      score["mean_off_heads"], "head | face found:", score["face_found"])

# 5. a camera from lines (a scene whose camera we know)
boxes = sr.scene(dim=3, nodes=[sr.node(f"b{i}", shape=sr.box([1.0 + i % 2, 1.2, 0.8 + i % 3], anchor="base"),
                                       translate=[i * 1.7 - 3.0, 0.0, -(i % 3) * 1.5]) for i in range(5)],
                 cameras=[sr.camera("known", eye=[5.0, 2.4, 7.0], target=[0.0, 0.6, -1.0], fov=55, w=832, h=1216)])
cam = lines.camera_from_segments(lines.segments_of(boxes, "known"), SIZE)
print("5. camera from lines:", cam["kind"], "| fov", round(cam["fov"], 2), "(true 55) | reliable:", cam["reliable"],
      "| cautions:", cam["cautions"])
print("wrote", png)
