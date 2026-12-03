"""ex04: a posed 3D figure into a slot of a MOSS page. The whole pipeline, scene -> layout record.

Run:  python3 -I ex04_figure_into_slot.py [outdir]      (outdir default /tmp; in a sandbox, a folder
      it may write)

Prints, step by step: (1) fp.warnings ([] expected) and fp.describe of the pose; (3) sp.table of
the fragment sl.figure_into_slot made (yaw 35 = round toward the figure's own left, pitch 8 = a
little from above, standing on the lower edge of slot [300, 240, 800, 1160] of an 832 x 1216
page) and the skeleton's `figure` facts; (4) pose_text False (the left forearm points at the
viewer, so the flat pose sentence would be wrong) and sl.pose_words, appended to the caption;
(6) sl.readiness after sl.place onto a page with a background and a text: ok, box count, prompt
length, part sizes in px, notes; (7) writes <outdir>/ex04_page.json and <outdir>/ex04_plan.png
(sl.overlay); (8) the comfyui_submit arguments a job would pass next (printed, nothing is called).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from structural3d import scene_record as sr, scene_project as sp, scene_layout as sl, figure_poses as fp   # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "/tmp"
W, H = 832, 1216

# 1. pose: wave with the right arm; left forearm held forward; head tipped toward its own right
pose = fp.pose("wave", l_elbow=[0.2, 0.1, 1], head=[-0.25, 1, 0.1])
print("warnings:", fp.warnings(pose), " describe:", fp.describe(pose))
# 2. scene
scene = sr.scene(dim=3, id="harbour", nodes=[
    sr.node("keeper", shape=fp.figure(pose),
            caption="An old lighthouse keeper in a navy jumper and oilskin trousers.",
            parts={"head": "His head, in a scarlet wool cap.",
                   "r_hand": "His hand in a yellow mitten.", "l_hand": "His hand in a yellow mitten."}),
])
# 3. into the slot
got = sl.figure_into_slot(scene, "keeper", slot=[300, 240, 800, 1160], frame=(W, H), yaw=35, pitch=8)
print(sp.table({"elements": got["elements"]}))
keeper = got["elements"][0]
print("figure:", keeper["figure"])
print("camera:", got["camera"]["id"], " pose_text:", keeper.get("pose_text"), " head_size:", keeper["head_size"])
# 4. the sentence this view supports
words = sl.pose_words(got["scene"], "keeper", got["camera"]["id"])
print("pose_words:", words)
keeper["caption"] += " " + words
# 5. a page that already has elements
F = {"image": "page", "w": W, "h": H, "space": "px"}
page = {"schema": "crane-element/1", "elements": [
    {"id": "harbour", "kind": "object", "bbox": [0, 0, W, H], "frame": F, "content": {}, "order": None,
     "parent": None, "evidence": {"grade": "inferred"},
     "caption": "A stone harbour wall under a grey storm sky, a lighthouse far behind."},
    {"id": "title", "kind": "text", "bbox": [40, 60, 520, 180], "frame": F, "content": {"text": "THE KEEPER"},
     "order": 0, "parent": None, "evidence": {"grade": "inferred"}, "caption": "Bold white serif capitals."}]}
page = sl.place(page, got["elements"])
# 6. check it the way comfyui_submit will compile it
caption = "A photograph of an old lighthouse keeper waving on a stone harbour wall at dusk, a title at the top."
rep = sl.readiness(page, caption, W, H)
print("ok:", rep["ok"], " items:", rep["items"], " labels:", rep["labels"], " prompt_chars:", rep["prompt_chars"])
fig = rep["figures"][0]
print("parts px:", {k: [round(v) for v in wh] for k, wh in fig["parts"].items()}, " small:", fig["small_parts"])
for note in rep["notes"]:
    print("note:", note)
# 7. files
page_path = os.path.join(out, "ex04_page.json")
with open(page_path, "w") as fh:
    json.dump(page, fh)
sl.overlay(page, os.path.join(out, "ex04_plan.png"))
print("wrote", page_path, "and", os.path.join(out, "ex04_plan.png"))
# 8. what a job passes to comfyui_submit next (this script calls nothing)
args = {"template": "moss_turbo_txt2img", "params": {"layout_path": page_path, "positive": caption, "width": W, "height": H}}
print("comfyui_submit", json.dumps(args))
