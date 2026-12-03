"""ex08: four dimensions. A tesseract through a 4D camera and then a 3D one (a `chain` view).

Run:  python3 -I ex08_four_dimensions.py [outdir]      (outdir default /tmp)

The scene has dim=4 (axes x y z w). The node is a box of size [2, 2, 2, 2]: a tesseract, turned
25 degrees in the x-z plane. Camera "c4" (dim=4) stands on the w axis and looks down it: its
picture is a 3D space (it has no image). Camera "c3" (dim=3) looks at that 3D space and makes the
832 x 832 page. The view "page" is the chain [c4, c3].

What it prints:
  problems     sr.validate
  the table    sp.table: the tesseract is one element, with one box on the page
  vanishing    sp.vanishing_points for the chain: of the eight axis ends only -w has a point
               (c4 looks straight along w, toward -w; x, y and z are parallel to its picture)
  check        the 8 edges of the tesseract that run along w: extended, each passes through that
               vanishing point (`miss px` = the largest distance of the vanishing point from those
               8 lines on the page; near 0)
Writes <outdir>/ex08_tesseract.png with the vanishing point marked.
"""
import itertools
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import numpy as np                                    # noqa: E402
from structural3d import scene_record as sr, scene_project as sp, scene_nd as nd        # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "/tmp"

scene = sr.scene(dim=4, id="tesseract", nodes=[
    sr.node("tesseract", shape=sr.box([2, 2, 2, 2]), rotate=sr.planes(["x", "z", 25])),
], cameras=[
    sr.camera("c4", eye=[0, 0, 0, 4], target=[0, 0, 0, 0], f=3, dim=4),
    sr.camera("c3", eye=[3, 2, 6], target=[0, 0, 0], fov=45, w=832, h=832, dim=3),
], views=[sr.chain("page", ["c4", "c3"])])
print("problems:", sr.validate(scene))

rec, info = sp.project(scene, "page")
print(sp.table(rec))
vp = sp.vanishing_points(scene, "page")
print("vanishing:", {k: (None if v is None else [round(c, 1) for c in v]) for k, v in vp.items()})

# the w-edges: corner (x, y, z, -1) to (x, y, z, +1), turned like the node, projected by the chain
chain = nd.Chain([sp.build_camera(cam, scene) for cam in scene["cameras"]])   # c4 then c3
c, s = np.cos(np.radians(25)), np.sin(np.radians(25))
turn = np.array([[c, 0, -s, 0], [0, 1, 0, 0], [s, 0, c, 0], [0, 0, 0, 1]])   # x toward z by 25 degrees
v = np.array(vp["-w"])
misses = []
for x, y, z in itertools.product((-1, 1), repeat=3):
    a, b = chain.project(np.array([[x, y, z, -1.0], [x, y, z, 1.0]]) @ turn.T)
    d, w = (b - a) / np.linalg.norm(b - a), v - a
    misses.append(abs(float(d[0] * w[1] - d[1] * w[0])))      # distance of v from the line a-b
print(f"check: 8 w-edges, miss px {max(misses):.2e}")
path = os.path.join(out, "ex08_tesseract.png")
sp.to_png(scene, "page", path=path, vanishing=True)
print("wrote", path)
