"""ex01: a first scene. A floor, a crate and a standing figure, checked, seen through a pinhole.

Run:  python3 -I ex01_first_scene.py [outdir]      (outdir default /tmp)

What it prints:
  problems   sr.validate(scene): [] means the scene is valid
  the table  sp.table(record): one line per element, far to near: id, kind, the box in picture
             pixels (x0-x1, y0-y1, y DOWN), depth (distance from the eye), and for a figure
             facing / left_is / head_shows / hidden (what the camera sees of it)
  turned     the same figure turned 180 degrees on its node: facing, left_is and head_shows flip
It writes <outdir>/ex01_first_scene.png, a wireframe of the first picture (sp.to_png).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from structural3d import scene_record as sr, scene_project as sp, figure_poses as fp   # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "/tmp"

scene = sr.scene(dim=3, id="yard", nodes=[
    sr.node("floor", shape=sr.plane([6, 6], axes=[0, 2]), kind="mask"),
    sr.node("crate", shape=sr.box([1.0, 0.8, 1.2], anchor="base"), translate=[0.8, 0, -1.0],
            rotate=sr.euler(yaw=30), caption="A weathered wooden crate."),
    sr.node("ann", shape=fp.figure("stand"), translate=[-0.8, 0, 0.3],
            caption="A woman in a yellow raincoat."),
], cameras=[sr.camera("main", eye=[4, 1.6, 6], target=[0, 0.8, 0], fov=50, w=832, h=1216)])

print("problems:", sr.validate(scene))
rec, info = sp.project(scene, "main")
print(sp.table(rec))
print("paint order:", info["order"], " clipped:", info["clipped"])

ann = [e for e in rec["elements"] if e["id"] == "ann"][0]
print("ann.figure:", ann["figure"])
print("ann.head_size (px):", ann["head_size"])
path = os.path.join(out, "ex01_first_scene.png")
sp.to_png(scene, "main", path=path, labels=True)
print("wrote", path)

# turn the figure round: change its node's rotation, project again
for n in scene["nodes"]:
    if n["id"] == "ann":
        n["transform"]["rotate"] = sr.euler(yaw=180)
rec2, info2 = sp.project(scene, "main")
ann2 = [e for e in rec2["elements"] if e["id"] == "ann"][0]
for key in ("facing", "left_is", "head_shows", "hidden"):
    print(f"turned 180: {key:10s} {ann['figure'].get(key)!s:20s} -> {ann2['figure'].get(key)}")

