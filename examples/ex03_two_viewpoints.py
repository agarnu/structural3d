"""ex03: two viewpoints in one picture. A ball far off the axis of a wide pinhole, made round again.

Run:  python3 -I ex03_two_viewpoints.py [outdir]      (outdir default /tmp)

A 110-degree pinhole ("wide") stretches a ball near the picture's edge into an ellipse. A
`composite` view ("mixed") draws everything through "wide" except the group ["ball"], which is
drawn through camera "direct": the same eye and lens, turned to look straight at the ball. With
anchor "master" (the default) the ball stays where "wide" puts it; only its own perspective changes.

What it prints, for each view: the ball's outline aspect (its longest width over its shortest,
measured across 180 directions of its outline polygon: 1.000 is a circle), its box, its box
centre, and the camera that drew it (element.pose.camera). Then the crate, which is not in the group
and is drawn by "wide" in every view (same box). "mixed" keeps the group's own size (size "own":
the size the ball has at the middle of the picture, so it shrinks); "mixed_sized" uses size "master"
(the size "wide" gives it there). The box centre moves a few px although the ball's own centre is
anchored: a stretched ellipse's box is not centred on the ball's centre.
Writes <outdir>/ex03_two_viewpoints.png.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from structural3d import scene_record as sr, scene_project as sp, scene_layout as sl   # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "/tmp"

scene = sr.scene(dim=3, id="yard", nodes=[
    sr.node("floor", shape=sr.plane([10, 10], axes=[0, 2]), kind="mask"),
    sr.node("ball", shape=sr.ellipsoid([0.4, 0.4, 0.4]), translate=[3.2, 0.4, -2.0]),
    sr.node("crate", shape=sr.box([0.8, 0.8, 0.8], anchor="base"), translate=[0, 0, -3]),
], cameras=[sr.camera("wide", eye=[0, 1.2, 2], target=[0, 1.0, -3], fov=110, w=1216, h=832)],
   views=[sr.composite("mixed", "wide", [sr.group(["ball"], "direct")]),
          sr.composite("mixed_sized", "wide", [sr.group(["ball"], "direct", size="master")])])
print("problems:", sr.validate(scene))


def aspect(polygon):
    """Longest over shortest width of a polygon, over 180 directions."""
    widths = []
    for k in range(180):
        a = math.radians(k)
        proj = [x * math.cos(a) + y * math.sin(a) for x, y in polygon]
        widths.append(max(proj) - min(proj))
    return max(widths) / min(widths)


for view in ("wide", "mixed", "mixed_sized"):
    rec, info = sp.project(scene, view)
    els = {e["id"]: e for e in rec["elements"]}
    ball, crate = els["ball"], els["crate"]
    x0, y0, x1, y1 = ball["bbox"]
    print(f"{view:11s} ball  aspect {aspect(ball['polygon']):.3f}  box {[round(v) for v in ball['bbox']]}"
          f"  centre {[round((x0 + x1) / 2), round((y0 + y1) / 2)]}  drawn by {ball['pose']['camera']}")
    print(f"{view:11s} crate box {[round(v) for v in crate['bbox']]}  drawn by {crate['pose']['camera']}")
    if view != "wide":
        print(" " * 12 + "groups:", {g: {k: v for k, v in d.items() if k != "shift"} for g, d in info["groups"].items()})

tiles = [sp.to_png(scene, v, labels=True, scale=0.5) for v in ("wide", "mixed", "mixed_sized")]
sl.sheet(tiles, os.path.join(out, "ex03_two_viewpoints.png"), cols=1,
         labels=["wide 110", "mixed: ball direct", "mixed_sized: direct, size master"])
print("wrote", os.path.join(out, "ex03_two_viewpoints.png"))
