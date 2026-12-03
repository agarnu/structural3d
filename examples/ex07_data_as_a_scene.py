"""ex07: data as a scene. Six numbers per row, principal components as a camera, hull volumes.

Run:  python3 -I ex07_data_as_a_scene.py [outdir]      (outdir default /tmp; nothing is written)

A synthetic table (seeded, so the numbers repeat): 400 rows, 6 columns, two groups "a" and "b".
Columns 0-2 share one hidden factor ("size"), columns 3-4 another ("cache"), column 5 is noise;
group b has half the spread in "size". Each column is standardised. Then:
  ratio        nd.pca(X)["ratio"]: the share of all spread along each principal direction
  top two      the share in the first two directions, against a CONTROL: every column shuffled on
               its own (the columns keep their values, lose their relation). With no structure each
               of 6 standardised columns carries 1/6 = 16.7 %; the shuffled data should be near it.
  components   the first two directions as column weights (which columns move together)
  camera       nd.pca_camera(X, size=(800, 800)): a parallel camera whose picture axes ARE the
               first two components. Picture y grows DOWN, so the row with the largest pc2 score
               lands at the largest picture y (the bottom), shown by `max pc2 row -> px`.
  hull         nd.hull volume of each group in the first three component scores (needs scipy)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import numpy as np                 # noqa: E402
from structural3d import scene_nd as nd              # noqa: E402

rng = np.random.default_rng(1125)
m = 400
group = np.where(np.arange(m) < m // 2, "a", "b")
size = rng.normal(0, 1, m) * np.where(group == "a", 1.0, 0.5)
cache = rng.normal(0, 1, m)
X = np.column_stack([size + 0.3 * rng.normal(size=m), size + 0.3 * rng.normal(size=m),
                     size + 0.5 * rng.normal(size=m), cache + 0.3 * rng.normal(size=m),
                     -0.8 * cache + 0.4 * rng.normal(size=m), rng.normal(size=m)])
X = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)

p = nd.pca(X)
print("ratio:", [round(float(r), 3) for r in p["ratio"]])
shuffled = np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])])
q = nd.pca(shuffled)
print(f"top two: {100 * p['ratio'][:2].sum():.1f} %  (each {100 * p['ratio'][0]:.1f}, {100 * p['ratio'][1]:.1f})"
      f"   shuffled control: {100 * q['ratio'][:2].sum():.1f} %  (each {100 * q['ratio'][0]:.1f},"
      f" {100 * q['ratio'][1]:.1f})   chance per direction 16.7")
for k in range(2):
    print(f"component {k + 1}:", [round(float(w), 2) for w in p["components"][k]])

cam = nd.pca_camera(X, size=(800, 800))
px = cam.project(X)
scores = (X - p["mean"]) @ p["components"][:2].T
top = int(np.argmax(scores[:, 1]))
print("camera:", cam.describe()["lens"], " all inside:", bool(cam.view(X)["inside"].all()))
print(f"max pc2 row {top}: score {scores[top, 1]:.2f} -> px {[round(float(v)) for v in px[top]]}"
      f"  (picture y max is {px[:, 1].max():.0f}: drawn at the BOTTOM)")

s3 = (X - p["mean"]) @ p["components"][:3].T
for g in ("a", "b"):
    h = nd.hull(s3[group == g])
    print(f"hull group {g}: volume {h['volume']:.1f}  vertices {h['n_vertices']}")
