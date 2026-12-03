"""ex05: a turnaround. One posed figure seen from 8 yaws with sl.sweep, read off as a table.

Run:  python3 -I ex05_turnaround.py [outdir]      (outdir default /tmp)

The figure waves with its RIGHT arm (fp "wave"). yaw is where the viewer stands: 0 in front of the
figure, 90 at its own left side, 180 behind it, 270 at its right side. One row per yaw:
  facing      toward the viewer | side-on | away from the viewer
  left_is     on which side of the PICTURE the figure's own left shoulder lands. Seen from the
              side (yaw 90, 270) it is not given: the shoulders are one behind the other.
  head        what the head shows: face, left profile, right profile, back (a profile is named
              for the figure's own cheek that shows)
  hidden      the joints its own head or trunk covers in this view
  short       the segments drawn at less than three quarters of their length (foreshortened)
  parts       the part boxes this view keeps (a part the body hides is dropped and named)
Writes <outdir>/ex05_turnaround.png: a contact sheet of the 8 plans (sl.overlay tiles, sl.sheet).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from structural3d import scene_record as sr, scene_layout as sl, figure_poses as fp   # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "/tmp"

scene = sr.scene(dim=3, id="turnaround", nodes=[
    sr.node("ann", shape=fp.figure("wave"), caption="A woman in a red coat.",
            parts={"head": "Her head, in a green beret.", "r_hand": "Her hand in a white glove.",
                   "l_hand": "Her hand in a white glove."}),
])
views = sl.sweep(scene, "ann", [0, 45, 90, 135, 180, 225, 270, 315])

print(f"{'yaw':>4}  {'facing':20} {'left_is':14} {'head':14} hidden / short / parts")
tiles = []
for v in views:
    el = v["elements"][0]
    f = el["figure"]
    print(f"{v['yaw']:4.0f}  {f['facing']:20} {f.get('left_is', '-'):14} {f.get('head_shows', '-'):14} "
          f"{','.join(f.get('hidden', [])) or '-'} / {','.join(f.get('foreshortened', [])) or '-'} / "
          f"{','.join(sorted(el.get('parts', {})))}")
    for node, why in v["info"]["hidden_parts"].items():
        print(f"      dropped part boxes of {node}: {why}")
    tiles.append(sl.overlay({"elements": v["elements"]}, scale=0.3))

entities = sorted({v["elements"][0]["entity"] for v in views})
print("entity in every view:", entities, " cameras:", [v["camera"]["id"] for v in views][:3], "...")
path = os.path.join(out, "ex05_turnaround.png")
sl.sheet(tiles, path, cols=4, labels=[f"yaw {v['yaw']:.0f}" for v in views])
print("wrote", path)
