"""ex02: one small room through three lenses, and a pinhole built from three vanishing points.

Run:  python3 -I ex02_lenses_and_vanishing_points.py [outdir]      (outdir default /tmp)

Part 1. The same room from the same eye through a pinhole (gnomonic, 90 degrees), a fisheye
(equidistant, 200 degrees across the width) and a Panini (150 degrees). For each lens it prints the six axis ends
(+x -x +y -y +z -z) from sp.vanishing_points: a picture point [x, y] where lines along that axis
converge, or None (that end cannot be shown, or the lines stay parallel). Then two counts:
`finite` = ends that have a vanishing point at all, `in frame` = those inside the 832 x 1216 picture.
A pinhole shows at most one end of each axis; a fisheye can show both.

Part 2. nd.camera_from_vanishing_points: choose where +x, -y and -z converge (three-point
perspective), get the pinhole that does it, and check by projecting a far point along each axis:
`err px` is the distance between the chosen point and where the far point lands (should be ~0).
Writes <outdir>/ex02_lenses.png: the three pictures side by side, vanishing points marked.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import numpy as np                                                   # noqa: E402
from structural3d import scene_record as sr, scene_project as sp, scene_layout as sl, scene_nd as nd   # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "/tmp"
W, H = 832, 1216
eye, target = [0.5, 1.6, 3.5], [0, 1.0, -2]
room = [
    sr.node("floor", shape=sr.plane([8, 8], axes=[0, 2]), kind="mask"),
    sr.node("back_wall", shape=sr.box([8, 3, 0.1], anchor="base"), translate=[0, 0, -4]),
    sr.node("table", shape=sr.box([1.2, 0.75, 0.8], anchor="base"), translate=[0, 0, -1]),
    sr.node("cupboard", shape=sr.box([0.6, 2.0, 0.5], anchor="base"), translate=[-2.5, 0, -2]),
    sr.node("ball", shape=sr.ellipsoid([0.3, 0.3, 0.3]), translate=[2.0, 0.3, 0]),
]
cams = [sr.camera("pinhole", eye, target, lens="gnomonic", fov=90, w=W, h=H),
        sr.camera("fisheye", eye, target, lens="equidistant", fov=200, w=W, h=H),
        sr.camera("panini", eye, target, lens={"type": "panini", "d": 1.0}, fov=150, w=W, h=H)]
scene = sr.scene(dim=3, id="room", nodes=room, cameras=cams)
print("problems:", sr.validate(scene))

for cam in ("pinhole", "fisheye", "panini"):
    vp = sp.vanishing_points(scene, cam)
    finite = [k for k, v in vp.items() if v is not None]
    inside = [k for k in finite if 0 <= vp[k][0] <= W and 0 <= vp[k][1] <= H]
    print(f"{cam:8s} finite {len(finite)} {finite}  in frame {len(inside)} {inside}")
    print("         " + "  ".join(f"{k}:{None if v is None else [round(c) for c in v]}" for k, v in vp.items()))

tiles = [sp.to_png(scene, c, vanishing=True, labels=True, scale=0.4) for c in ("pinhole", "fisheye", "panini")]
sl.sheet(tiles, os.path.join(out, "ex02_lenses.png"), cols=3, labels=["pinhole 90", "fisheye 200", "panini 150"])

# Part 2: the artist's way round. Choose the vanishing points; get the camera.
chosen = {"+x": [1500, 500], "-y": [420, 3000], "-z": [-600, 450]}
cam = nd.camera_from_vanishing_points(chosen, size=(W, H), target=[0, 0, 0], distance=6)
print("built camera:", nd.perspective_kind(cam), " f =", round(cam.f, 1),
      " eye =", [round(float(c), 2) for c in cam.c])
for key, axis in (("+x", [1, 0, 0]), ("-y", [0, -1, 0]), ("-z", [0, 0, -1])):
    far = 1e7 * np.array(axis, dtype=float)              # a point very far along that axis
    got = cam.project(far)
    err = float(np.linalg.norm(got - np.array(chosen[key])))
    print(f"  {key}: chosen {chosen[key]}  far point lands {[round(float(c), 1) for c in got]}  err px {err:.3f}")
print("wrote", os.path.join(out, "ex02_lenses.png"))
