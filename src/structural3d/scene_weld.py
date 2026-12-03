"""scene_weld: ONE closed surface from overlapping solids, in numpy, and a figure as a rigged single-surface asset.

    from structural3d import scene_weld as sw, scene_solid as ss
    surf = sw.weld(ss.figure_solids(joints))           # {"vertices", "faces", "voxel", "grid", "topology"}
    asset = sw.rigged_figure(joints, stature=1.75)     # the same figure welded in an A-pose rest, smooth-skinned

WHY. A figure here is a mannequin of simple solids (capsules, ellipsoids, boxes) that overlap at the joints:
scene_mesh writes them as separate closed shells, fine to look at but not one surface, so an engine cannot skin it
without tearing and a printer cannot print it. The asset line (scene_asset, scene_rig) made the single surface with
ComfyUI's RemeshMesh node, outside this library. RemeshMesh is narrow-band dual contouring of the solids' union; the
union of these solids has an exact signed distance (each solid's own, combined by a minimum), so the same family
of algorithm runs here, on the CPU, with no model and no service:

    the signed distance of the union on a regular grid (a smooth minimum, `blend` metres, rounds the creases where
    one solid enters another) -> surface nets: one vertex per grid cell the surface crosses, at the mean of the
    cell's edge crossings, then pulled onto the exact zero level along the field's gradient -> one quad per grid
    edge the surface crosses, joining the four cells around it, split into two triangles.

The result is closed by construction (every crossed edge is inside the grid, which is padded) and oriented outward;
each vertex is kept inside its own grid cell (dual contouring's rule), so the pull onto the zero level cannot merge
two vertices at a concave crease (found on a real figure: the hip crease pinched at two edges).
`topology` (scene_asset.topology) says whether it is one component, closed, and of which genus; a voxel larger
than a thin part's thickness can still pinch it, and `weld` reports that instead of hiding it.

rigged_figure() is the asset step that needed ComfyUI before (data/3d-generalization-1130 rest_first.py):
the figure's joints -> the same figure in scene_rig's A-pose rest -> its solids welded here -> scene_rig's smooth
weights -> a mesh bound in the rest pose (scene_mesh.to_glb takes it with skeleton={"joints": rest, "weights":
scene_rig.top4(w)}) plus the surface re-posed into the given pose and scene_rig.quality() of that re-pose.

Limits, plainly: the mannequin's limits (hands and feet are blocks, no fingers, face or hair); UVs are a
cylindrical projection about the vertical axis (enough for a material, not an atlas to bake a picture into: the
ComfyUI UnwrapMesh step is still the way to that); linear blend skinning's limits (scene_rig's docstring).
"""

import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    pass

from . import scene_asset as sa     # noqa: E402

__all__ = ["union_distance", "weld", "cylindrical_uvs", "rigged_figure", "DEFAULT_VOXEL", "DEFAULT_BLEND"]

#: grid step, metres (a 1.75 m figure: about 175 cells tall)
DEFAULT_VOXEL = 0.01
#: smooth-minimum width, metres: the fillet where one solid enters another (0: the exact union, sharp creases)
DEFAULT_BLEND = 0.012
#: the most grid points one weld may evaluate (memory guard; about 0.3 GB of float64 work arrays)
MAX_POINTS = 12_000_000


def _extent(s):
    kind = s.get("type")
    if kind == "capsule":
        a, b, r = np.asarray(s["a"], float), np.asarray(s["b"], float), float(s["radius"])
        return np.minimum(a, b) - r, np.maximum(a, b) + r
    if kind == "ellipsoid":
        c, rr = np.asarray(s["centre"], float), np.asarray(s["radii"], float)
        A = np.asarray(s["axes"], float)
        half = np.abs(A.T) @ rr
        return c - half, c + half
    if kind == "box":
        c, hh = np.asarray(s["centre"], float), np.asarray(s["half"], float)
        A = np.asarray(s["axes"], float)
        half = np.abs(A.T) @ hh
        return c - half, c + half
    raise ValueError("a solid must be a capsule, an ellipsoid or a box, got type %r" % (kind,))


def _check(solids):
    if not isinstance(solids, (list, tuple)) or not solids:
        raise ValueError("solids must be a non-empty list of capsule / ellipsoid / box dicts (scene_solid.figure_solids)")
    for i, s in enumerate(solids):
        if not isinstance(s, dict):
            raise ValueError("solid %d is not a dict" % i)
        _extent(s)


def union_distance(solids, P, blend=DEFAULT_BLEND):
    """Signed distance (metres, < 0 inside) of the union of `solids` at points P (n, 3), combined by a polynomial
    smooth minimum of width `blend` (0: the plain minimum). Ellipsoids use scene_asset's scaled approximation,
    which is exact on the surface and has the right sign everywhere."""
    P = np.asarray(P, dtype=float)
    k = float(blend)
    d = None
    for s in solids:
        e = sa._solid_distance(s, P)
        if d is None:
            d = e
        elif k <= 0:
            d = np.minimum(d, e)
        else:
            h = np.clip(k - np.abs(d - e), 0.0, None) / k
            d = np.minimum(d, e) - h * h * k * 0.25
    return d


def _gradient(solids, P, blend, eps):
    g = np.empty_like(P)
    for ax in range(3):
        dp = np.zeros(3)
        dp[ax] = eps
        g[:, ax] = (union_distance(solids, P + dp, blend) - union_distance(solids, P - dp, blend)) / (2 * eps)
    return g


#: grid shifts (fractions of a voxel) tried in turn until the surface is one closed manifold piece
SHIFTS = ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5), (0.25, 0.5, 0.75), (0.75, 0.25, 0.5), (0.5, 0.0, 0.25), (0.33, 0.67, 0.0))


def _clean(topo):
    return topo["closed"] and topo["nonmanifold_edges"] == 0


def weld(solids, voxel=DEFAULT_VOXEL, blend=DEFAULT_BLEND, project=2, shifts=SHIFTS):
    """One closed, outward-oriented triangle surface around the union of `solids`.

    Surface nets keeps one vertex per grid cell, so a cell whose faces the surface crosses ambiguously (a saddle,
    seen at diagonal limbs' elbows and wrists) can join two sheets at one edge: a non-manifold edge. Those are
    artefacts of where the grid falls, so the grid is shifted by a fraction of a voxel (`shifts`, in turn) until
    the surface is closed and manifold (then, as a last resort, on a grid 10 % finer); the answer says how many tries it took ("tries") and, if none was
    clean, returns the try with the fewest non-manifold edges and says so ("clean": False). The surface's
    number of COMPONENTS is a fact about the solids, not the grid, and is never retried away.

    voxel    grid step in metres (smaller: finer and slower; the cost grows with 1 / voxel**3)
    blend    smooth-minimum width in metres (0: the exact union)
    project  Newton steps pulling each vertex onto the zero level (0: the surface-nets average only)
    Returns {"vertices": (n, 3), "faces": (m, 3) int, "voxel", "blend", "grid": [nx, ny, nz], "tries", "clean",
             "topology": scene_asset.topology(...), "max_off_mm": the largest |distance| left at a vertex}."""
    best = None
    plan = [(sh, 1.0) for sh in (shifts or ((0.0, 0.0, 0.0),))]
    if shifts and len(shifts) > 1:
        plan += [(sh, 0.9) for sh in shifts[:3]]       # last resort: a slightly finer grid
    for k, (sh, scale) in enumerate(plan):
        got = _weld_once(solids, float(voxel) * scale, blend, project, sh)
        got["tries"] = k + 1
        got["clean"] = _clean(got["topology"])
        if got["clean"]:
            return got
        if best is None or got["topology"]["nonmanifold_edges"] < best["topology"]["nonmanifold_edges"]:
            best = got
    best["tries"] = len(plan)
    return best


def _weld_once(solids, voxel, blend, project, shift):
    _check(solids)
    h = float(voxel)
    if not (h > 0 and math.isfinite(h)):
        raise ValueError("voxel must be a positive number of metres, got %r" % (voxel,))
    lo = np.min([_extent(s)[0] for s in solids], axis=0) - (2 * h + max(float(blend), 0.0)) - np.asarray(shift, float) * h
    hi = np.max([_extent(s)[1] for s in solids], axis=0) + (2 * h + max(float(blend), 0.0))
    n = np.ceil((hi - lo) / h).astype(int) + 1
    if int(np.prod(n)) > MAX_POINTS:
        raise ValueError("a %.4f m voxel needs a %d x %d x %d grid (%d points, the limit is %d): use a larger voxel"
                         % (h, n[0], n[1], n[2], int(np.prod(n)), MAX_POINTS))
    xs = [lo[a] + h * np.arange(n[a]) for a in range(3)]
    G = np.stack(np.meshgrid(*xs, indexing="ij"), axis=-1).reshape(-1, 3)
    D = union_distance(solids, G, blend).reshape(n)
    D = np.where(D == 0.0, 1e-12, D)              # a corner exactly on the surface counts as outside
    inside = D < 0
    if not inside.any():
        raise ValueError("the solids enclose no grid point at voxel %.4f m: they are thinner than the grid" % h)

    cshape = n - 1
    acc = np.zeros(tuple(cshape) + (3,))
    cnt = np.zeros(tuple(cshape))
    quads = []
    for ax in range(3):
        a1, a2 = (ax + 1) % 3, (ax + 2) % 3
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[ax] = slice(0, -1)
        sl1[ax] = slice(1, None)
        d0, d1 = D[tuple(sl0)], D[tuple(sl1)]
        cross = (d0 < 0) != (d1 < 0)
        idx = np.argwhere(cross)                   # the lower corner of each crossed edge along `ax`
        if len(idx) == 0:
            continue
        t = d0[cross] / (d0[cross] - d1[cross])
        pts = lo + idx * h
        pts[:, ax] += t * h
        # the (up to) four cells sharing the edge
        for da in (0, 1):
            for db in (0, 1):
                c = idx.copy()
                c[:, a1] -= da
                c[:, a2] -= db
                ok = np.all((c >= 0) & (c < cshape), axis=1)
                ci = tuple(c[ok].T)
                np.add.at(acc, ci, pts[ok])
                np.add.at(cnt, ci, 1.0)
        # a quad per crossed edge whose four cells all exist (always, inside the padded grid)
        inner = (idx[:, a1] >= 1) & (idx[:, a2] >= 1) & (idx[:, a1] < cshape[a1]) & (idx[:, a2] < cshape[a2])
        e = idx[inner]
        flip = inside[tuple(e.T)]                  # inside at the lower end: the outward normal points along +ax
        ring = []
        for da, db in ((1, 1), (0, 1), (0, 0), (1, 0)):
            c = e.copy()
            c[:, a1] -= da
            c[:, a2] -= db
            ring.append(c)
        quads.append((np.stack(ring, axis=1), flip))

    active = cnt > 0
    vid = -np.ones(tuple(cshape), dtype=np.int64)
    vid[active] = np.arange(int(active.sum()))
    V = acc[active] / cnt[active][:, None]
    # each vertex stays inside its own cell (shrunk by a hair): two cells' vertices can then never land on one point,
    # which at a concave crease the projection below would otherwise do, pinching the surface there
    cell_lo = lo + np.argwhere(active) * h
    box_lo, box_hi = cell_lo + 0.01 * h, cell_lo + 0.99 * h
    F = []
    for ring, flip in quads:
        q = vid[ring[..., 0], ring[..., 1], ring[..., 2]]            # (m, 4) vertex ids, cyclic
        q = np.where(flip[:, None], q, q[:, ::-1])
        # split each quad along its shorter diagonal
        d02 = np.linalg.norm(V[q[:, 0]] - V[q[:, 2]], axis=1)
        d13 = np.linalg.norm(V[q[:, 1]] - V[q[:, 3]], axis=1)
        s = d02 <= d13
        F.append(np.where(s[:, None], q[:, [0, 1, 2]], q[:, [0, 1, 3]]))
        F.append(np.where(s[:, None], q[:, [0, 2, 3]], q[:, [1, 2, 3]]))
    F = np.concatenate(F).astype(np.int64)
    for _ in range(int(project)):
        d = union_distance(solids, V, blend)
        g = _gradient(solids, V, blend, h * 0.05)
        gg = np.einsum("ij,ij->i", g, g)
        step = np.where(gg > 1e-12, d / np.maximum(gg, 1e-12), 0.0)
        step = np.clip(step, -h, h)                # never further than one cell: the net's own position is close
        V = np.clip(V - step[:, None] * g, box_lo, box_hi)
    topo = sa.topology(V, F)
    if topo["volume"] < 0:                         # orient outward (by construction it already is: a safety net)
        F = F[:, ::-1]
        topo = sa.topology(V, F)
    off = np.abs(union_distance(solids, V, blend))
    return {"vertices": V, "faces": F, "voxel": h, "blend": float(blend), "grid": [int(x) for x in n],
            "topology": topo, "max_off_mm": round(float(off.max()) * 1000, 3)}


def cylindrical_uvs(V):
    """UVs by projecting about the vertical axis through the surface's centre: u around (0..1), v down (glTF).
    A placeholder that lets an engine apply a material, NOT an atlas a picture can be baked into."""
    V = np.asarray(V, dtype=float)
    c = V.mean(axis=0)
    u = (np.arctan2(V[:, 0] - c[0], V[:, 2] - c[2]) / (2 * np.pi)) + 0.5
    y0, y1 = V[:, 1].min(), V[:, 1].max()
    v = 1.0 - (V[:, 1] - y0) / max(y1 - y0, 1e-9)
    return np.stack([u, v], axis=1)


def rigged_figure(joints, stature=None, proportions=None, build=1.0, voxel=DEFAULT_VOXEL, blend=DEFAULT_BLEND):
    """A figure as one closed surface bound in an A-pose rest with smooth skin weights, and that surface posed back
    into `joints` (body-18 name -> [x, y, z], metres; the pose the caller has).

    Returns {"rest_mesh": a scene_mesh mesh dict in the rest pose (scene_mesh.to_glb / to_stl / to_obj write it),
             "skeleton": {"joints": rest joints, "weights": scene_rig.top4(w)} for scene_mesh.to_glb,
             "posed_mesh": the same surface in `joints`' pose, "rest_joints", "weights" (n, 16),
             "weld": the rest weld's grid, topology and max_off_mm, "quality": scene_rig.quality of the re-pose,
             "posed_topology"}."""
    from . import scene_solid as ss
    from . import scene_rig as srig
    J = {k: np.asarray(v, dtype=float) for k, v in joints.items() if v is not None}
    if stature is None:
        ys = [p[1] for p in J.values()]
        stature = (max(ys) - min(ys)) * 1.08 if ys else 1.75      # top of the head is above the eyes and ears
    rest = srig.rest_joints(J, float(stature), proportions)
    rest_l = {k: v.tolist() for k, v in rest.items()}
    solids = sa.bridge_solids(ss.figure_solids(rest_l, build=float(build)), rest_l)
    w = weld(solids, voxel=voxel, blend=blend)
    V, F = w["vertices"], w["faces"]
    Wt = srig.weights(V, F, solids, stature=float(stature))
    VP, T = srig.repose(V, Wt, rest, J)
    q = srig.quality(V, VP, srig.pose_back(VP, Wt, T), F)
    uvs = cylindrical_uvs(V)
    rest_mesh = sa.as_mesh(V, F, uvs, solids)
    posed_mesh = sa.as_mesh(VP, F, uvs, solids)
    pt = sa.topology(VP, F)
    return {"rest_mesh": rest_mesh, "posed_mesh": posed_mesh, "rest_joints": rest_l,
            "skeleton": {"joints": rest_l, "weights": srig.top4(Wt)}, "weights": Wt,
            "weld": {k: w[k] for k in ("voxel", "blend", "grid", "topology", "max_off_mm", "tries", "clean")},
            "quality": q, "posed_topology": pt, "stature": float(stature)}
