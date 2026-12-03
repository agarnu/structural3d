"""ex06: one scene, three cameras, three panels of ONE page. The same figure in each, at different places.

Run:  python3 -I ex06_one_scene_three_panels.py [outdir]      (outdir default /tmp)

A room with a doorway (two wall pieces and a lintel, kind "mask"), a door hung on a hinge node (a
node without a shape; the door is its child, so turning the hinge swings the door), a table and a
standing woman, ann. Three cameras: outside the house looking in through the door, in the
doorway, and inside in the far corner. Each camera is fitted with sl.fit_camera to its own slot
of one 832 x 1216 page that already holds three `panel` elements; sl.fragment projects it,
keeping only the nodes named for that panel and prefixing their ids; sl.place adds the fragments.

What it prints: per panel, the slot, the fitted footprint, sp.table of the fragment; then where
the entity "ann" lands in each panel (same entity, three places, three facings).
Writes <outdir>/ex06_page.json and <outdir>/ex06_plan.png (sl.overlay of the page).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from structural3d import scene_record as sr, scene_project as sp, scene_layout as sl, figure_poses as fp   # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "/tmp"
W, H = 832, 1216
scene = sr.scene(dim=3, id="cottage", nodes=[
    sr.node("floor", shape=sr.plane([6, 6], axes=[0, 2]), translate=[0, 0, -1], kind="mask"),
    sr.node("wall_l", shape=sr.box([2.5, 2.6, 0.15], anchor="base"), translate=[-1.75, 0, 2], kind="mask"),
    sr.node("wall_r", shape=sr.box([2.5, 2.6, 0.15], anchor="base"), translate=[1.75, 0, 2], kind="mask"),
    sr.node("lintel", shape=sr.box([1.0, 0.5, 0.15], anchor="base"), translate=[0, 2.1, 2], kind="mask"),
    sr.node("hinge", translate=[-0.5, 0, 2], rotate=sr.euler(yaw=70)),
    sr.node("door", parent="hinge", shape=sr.box([0.9, 2.05, 0.05], anchor="base"), translate=[0.45, 0, 0],
            caption="A heavy oak door, standing open."),
    sr.node("table", shape=sr.box([1.4, 0.75, 0.8], anchor="base"), translate=[-1.7, 0, -0.6],
            rotate=sr.euler(yaw=90), caption="A scrubbed pine table."),
    sr.node("ann", shape=fp.figure("stand"), translate=[0.3, 0, -1.2], rotate=sr.euler(yaw=15),
            caption="A woman in a grey dress."),
], cameras=[sr.camera("outside", [0.4, 1.6, 7], [0.2, 1.1, -1], fov=30, w=W, h=H),
            sr.camera("doorway", [0, 1.6, 1.8], [-0.3, 0.9, -1.2], fov=60, w=W, h=H),
            sr.camera("inside", [-2.5, 1.7, -3.7], [0.0, 1.0, 0.5], fov=60, w=W, h=H)])
print("problems:", sr.validate(scene), " diagnose:", sp.diagnose(scene))

slots = {"outside": [16, 16, 816, 400], "doorway": [16, 416, 408, 1200], "inside": [424, 416, 816, 1200]}
keep = {"outside": ["ann", "door"], "doorway": ["ann", "table"], "inside": ["ann", "door", "table"]}
says = {"outside": "Outside a stone cottage at dusk, looking in through the open door.",
        "doorway": "In the doorway of the cottage, looking in.", "inside": "Inside the cottage, from the far corner."}
F = {"image": "page", "w": W, "h": H, "space": "px"}
page = {"schema": "crane-element/1", "elements": [
    {"id": k, "kind": "panel", "bbox": v, "frame": F, "content": {}, "order": None, "parent": None,
     "evidence": {"grade": "inferred"}, "caption": says[k]} for k, v in slots.items()]}
for cam_id, slot in slots.items():
    cam, fit = sl.fit_camera(scene, cam_id, slot, keep[cam_id], frame=(W, H), fill=0.9)
    els, info = sl.fragment(sl.with_camera(scene, cam), cam["id"], keep[cam_id], prefix=cam_id + ".", image="page")
    print(f"-- {cam_id}: slot {slot} footprint {[round(v) for v in fit['footprint']]}")
    print(sp.table({"elements": els}))
    page = sl.place(page, els)

for el in page["elements"]:
    if el.get("entity") == "ann":
        print(f"entity ann -> {el['id']:12s} box {[round(v) for v in el['bbox']]}  {el['figure']['facing']}"
              f", head shows {el['figure']['head_shows']}")
print("readiness ok:", sl.readiness(page, "A three-panel comic page in ink.", W, H)["ok"])
with open(os.path.join(out, "ex06_page.json"), "w") as fh:
    json.dump(page, fh)
sl.overlay(page, os.path.join(out, "ex06_plan.png"))
print("wrote", os.path.join(out, "ex06_page.json"), "and ex06_plan.png")
