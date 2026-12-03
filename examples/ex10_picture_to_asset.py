"""ex10: a PICTURE's evidence becomes a whole scene (camera, ground, a figure whose limb depths are
measured), is seen again from behind, and is given a body: a textured GLB, an STL and an OBJ.

Nothing here reads pixels, and no picture file is needed: the example builds a KNOWN scene (a figure
of a non-average build, pointing with one forearm toward the camera, on a floor, seen from above and
to one side), makes from it exactly the evidence the picture tools would give, and checks what comes
back against the truth:

  1. the evidence: the joints a pose detector would read (scene_project.project's keypoints) and the
     point map a monocular geometry model (MoGe-2) would give (scene_solid.pointmap: one 3D point per
     map pixel, in the camera's frame, x right, y down, z forward; a 208 x 304 map of an 832 x 1216
     picture);
  2. scene_picture.scene_from_picture(): the camera (pitch, field of view, height) and the ground read
     from the point map, the figure fitted to joints + depth, with its build (stature, bone-length
     factors). Printed against the truth, with the worst limb-direction error in degrees (each limb
     compared in its own camera's frame, since the recovered world's compass is a convention) and the
     segments the fit leaves ambiguous;
  3. the recovered figure from behind, as layout boxes (scene_layout.figure_into_slot): a PNG;
  4. a body: scene_solid.figure_solids -> scene_mesh.mesh_of, a synthetic picture (the true figure's
     parts in flat colours, shaded by their normals) baked onto it through the RECOVERED camera
     (coverage = how much of the skin one picture showed), and figure.glb (rigid skin, bind pose = the
     fitted pose), figure.stl (millimetres; overlapping closed shells), figure.obj + .mtl + PNGs.

Run: python3 -I ex10_picture_to_asset.py [outdir]     (default outdir /tmp; about 10-20 s)
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import numpy as np                 # noqa: E402
from structural3d import scene_record as sr          # noqa: E402
from structural3d import scene_project as sp         # noqa: E402
from structural3d import scene_layout as sl          # noqa: E402
from structural3d import figure_poses as fp          # noqa: E402
from structural3d import scene_solid as ss           # noqa: E402
from structural3d import scene_picture as spi        # noqa: E402
from structural3d import scene_fit as sf             # noqa: E402
from structural3d import scene_mesh as sm            # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("-")]
OUT = args[0] if args else "/tmp"
SIZE = (832, 1216)
BUILD = {"shoulders": 1.08, "upper_arm": 0.95, "thigh": 1.04, "shin": 1.06}   # the true figure's build
LIMBS = [("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"), ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"),
         ("l_hip", "l_knee"), ("l_knee", "l_ankle"), ("r_hip", "r_knee"), ("r_knee", "r_ankle")]


def joints_of(scene, node):
    """{joint: [x, y, z]} of a figure node, in the scene's world."""
    g = sp.evaluate(scene).geom[node]
    return dict(zip(g["names"], g["points"].tolist()))


def limb_errors(j_true, cam_true, j_got, cam_got):
    """{limb: degrees} between each limb's direction in the true camera's frame and in the recovered one's."""
    out = {}
    for a, b in LIMBS:
        u = cam_true.to_camera(np.array(j_true[b])) - cam_true.to_camera(np.array(j_true[a]))
        v = cam_got.to_camera(np.array(j_got[b])) - cam_got.to_camera(np.array(j_got[a]))
        c = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))
        out[a + "-" + b] = math.degrees(math.acos(max(-1.0, min(1.0, c))))
    return out


# 1. a known scene and its evidence
pose = fp.pose("point", l_elbow=[0.1, -0.2, 1])                  # the left forearm points forward
eye, target = [1.2, 2.3, 3.8], [0.0, 0.9, 0.0]
truth = sr.scene(dim=3, id="known", nodes=[
    sr.node("ann", shape=sr.figure(1.68, pose=pose, proportions=BUILD), rotate=sr.euler(yaw=20))],
    cameras=[sr.camera("true", eye=eye, target=target, fov=48, w=SIZE[0], h=SIZE[1])])
keypoints = sp.project(truth, "true")[0]["elements"][0]["keypoints"]
j_true = joints_of(truth, "ann")
cam_true = sp.build_camera(truth["cameras"][0], truth)
floor = {"type": "box", "centre": [0, -0.05, 0], "axes": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "half": [4, 0.05, 4]}
s_true = ss.figure_solids(j_true)
pm = ss.pointmap(s_true, cam_true, step=4, extras=[floor])
print("1. evidence:", len(keypoints), "joints | point map", list(pm["points"].shape), "of a", SIZE, "picture")

# 2. the scene back
rng = np.random.default_rng(1129)                                # a real map is not clean: 1 % depth noise
noisy = pm["points"] * (1.0 + 0.01 * rng.standard_normal(pm["points"].shape[:2]))[..., None]
got = spi.scene_from_picture(SIZE, [{"keypoints": keypoints}], points=noisy)
cam, fig = got["camera"], got["figures"][0]
true_pitch = math.degrees(math.atan2(eye[1] - target[1], math.hypot(eye[0] - target[0], eye[2] - target[2])))
print(f"2. camera from {cam['source']} | pitch {cam['pitch_deg']:.2f} (true {true_pitch:.2f}) | fov {cam['fov']:.2f} (true 48)"
      f" | height {cam['height']:.3f} (true 2.3) | reliable {cam['reliable']}")
print("   ground:", got["ground"]["source"], "| figure off its joints", fig["residual"]["mean_off_heads"], "head")
print("   stature", round(fig["stature"], 3), "(true 1.68) | build", {k: round(fig["proportions"][k], 2) for k in BUILD})
print("   true build                  ", BUILD)
cam_got = sp.build_camera(cam["record"], got["scene"])
j_got = joints_of(got["scene"], "figure")
err = limb_errors(j_true, cam_true, j_got, cam_got)
worst = max(err, key=err.get)
print("   worst limb direction:", worst, round(err[worst], 1), "degrees | median",
      round(float(np.median(list(err.values()))), 1))
print("   ambiguous (read both, choose):", fig["ambiguous"], "| depth readings used:", len(fig["depth"]["used"]),
      "| hidden:", fig["depth"]["hidden"])
# the depth is what decides: the left forearm read the other way draws the same picture
flipped = sf.flip(fig, ["l_elbow"])
err2 = limb_errors(j_true, cam_true, joints_of(flipped["scene"], "figure"), sp.build_camera(flipped["camera"], flipped["scene"]))
print("   l_elbow read the other way (sf.flip): off", flipped["residual"]["mean_off_heads"], "head | l_elbow-l_wrist",
      round(err2["l_elbow-l_wrist"], 1), "degrees off | its margin was", fig["segments"]["l_elbow"]["margin"],
      "(" + fig["segments"]["l_elbow"]["evidence"] + ")")
print("   cautions:", got["cautions"])

# 3. from behind, as layout boxes
behind = sl.figure_into_slot(got["scene"], "figure", [116, 96, 716, 1160], SIZE, yaw=180, pitch=4)
print("3. from behind:")
print("  ", sp.table({"elements": behind["elements"]}))
png = os.path.join(OUT, "ex10_from_behind.png")
sl.overlay({"elements": behind["elements"]}, png, scale=0.5)

# 4. a body, a texture from a (synthetic) picture, three files
solids = ss.figure_solids(j_got)
mesh = sm.mesh_of(solids, detail=16)
chk = sm.check(mesh)
print("4. mesh:", len(mesh["vertices"]), "vertices,", len(mesh["faces"]), "triangles | watertight", chk["watertight"],
      "| overlapping shells", chk["overlapping_shells"], "| height", round(chk["bounds"][1][1] - chk["bounds"][0][1], 3))
shot = ss.pointmap(s_true, cam_true, step=2, extras=[floor])     # the "picture": 416 x 608
colours = np.array([[196, 70, 52], [52, 112, 190], [222, 188, 70], [80, 160, 96], [150, 90, 170]], dtype=float)
idx = shot["index"]
light = np.clip(-np.nan_to_num(shot["normal"][..., 2]), 0.25, 1.0)[..., None]
picture = np.where((idx >= 0)[..., None], colours[idx % 5] * light, [205, 220, 235])
picture[idx == len(s_true)] = [120, 120, 120]                       # the floor (the extra after the solids)
picture = picture.astype(np.uint8)
tex = sm.bake(mesh, picture, cam_got, size=1024)
print("   bake: coverage", round(tex["coverage"]["share"], 3), "of the skin seen | the rest filled",
      {k: v for k, v in tex["filled"].items() if v})
written = [sm.to_glb(mesh, os.path.join(OUT, "figure.glb"), textures=tex, skeleton={"joints": j_got})["path"],
           sm.to_stl(mesh, os.path.join(OUT, "figure.stl"))["path"]]
written += sm.to_obj(mesh, os.path.join(OUT, "figure.obj"), textures=tex)
with open(os.path.join(OUT, "ex10_picture.png"), "wb") as fh:
    fh.write(sm.png_bytes(picture))
written += [os.path.join(OUT, "ex10_picture.png"), png]
glb = sm.read_glb(os.path.join(OUT, "figure.glb"))
print("   glb:", len(glb["json"]["nodes"]), "nodes,", len(glb["json"].get("skins", [])), "skin")
for path in written:
    print("wrote", path, os.path.getsize(path), "bytes")
