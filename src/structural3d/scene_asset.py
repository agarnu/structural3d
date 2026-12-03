"""scene_asset: from scene_mesh's mannequin to ONE closed surface whose seen side is the picture's real surface
(the three steps that follow scene_mesh).

scene_mesh gives the fitted figure a body of 15 overlapping closed shells and paints the picture onto
it. This module takes the next three steps, each usable alone:

  1. ONE CLOSED SURFACE. The shells are welded into one surface by a remesh. The remesh itself is ComfyUI core's
     `RemeshMesh` (narrow-band dual contouring, no weights) and runs outside this module (the caller
     runs it); this module gives what it needs and checks what comes back:
         cube_fit(V)          the [-0.5, 0.5] cube RemeshMesh works in (a mesh outside it comes back EMPTY, silently)
         topology(V, F)       components, closed or not, boundary / non-manifold edges, genus, volume
  2. THE SEEN SIDE FROM THE POINT MAP. A point map (MoGe-2: metric 3D per pixel, camera frame) is the person's real
     visible surface, in the same camera as the fit. fuse_seen() moves the surface's camera-facing vertices along
     their lines of sight onto it, where the map is the person (not background, not something in front), tapering
     into the unseen side; nothing the picture did not show is moved by more than the taper.
         person_mask(points, solids, camera)   which pixels are the figure, by depth against the fitted solids
         fuse_seen(V, F, points, camera, solids)
  3. A REAL NORMAL MAP. bake_surface() textures ANY UV-unwrapped mesh (e.g. ComfyUI's `UnwrapMesh` output) from the
     picture: seen texels take the picture's colour and, with `normals`, the model's own per-pixel normals (MoGe-2's
     normal head) in the mesh's tangent space; unseen texels take a fallback colour (by default the nearest texel of
     a scene_mesh.bake() atlas, so its mirror fill carries over) and a given normal map (e.g. ComfyUI's
     `BakeNormalMapFromMesh` of the fused high-poly), else flat.
         bake_surface(mesh, image, camera, points=, normals=, fallback=, base_normal=)
         as_mesh(V, F, uvs, solids)            a scene_mesh-compatible dict, so to_glb / to_stl / to_obj write it
                                               (parts by nearest solid: the rigid skin still works)

numpy + scipy (cKDTree) only, like the rest of priv/geometry. World, UV, tangent and normal-map conventions are
scene_mesh's (glTF: y up, v down, green up); camera frame is scene_nd's (x right, y down, z forward), which is
MoGe's.

WHAT IT IS NOT. The geometry outside the fitted solids' silhouette is not added: a skirt, a cloak, hair beyond the
head's ellipsoid stay painted on (or filled), not modelled; the fused surface moves only ALONG lines of sight, so
its silhouette is the mannequin's. The unseen side is still the mannequin's shape and a guessed colour. Lighting is
baked in.
"""

import math

import numpy as np

from . import scene_solid as ss
from . import scene_mesh as sm

__all__ = ["bridge_solids", "part_offsets", "cube_fit", "uncube", "topology", "vertex_normals", "person_mask", "fuse_seen", "tangents",
           "bake_surface", "as_mesh", "nearest_part", "decode_normal_png", "PERSON_AHEAD", "PERSON_BEHIND"]

#: a point-map pixel inside the fitted figure's silhouette is the figure when it lies at most this far IN FRONT of
#: the fitted solids (clothes, a limb the fit placed a little deep) ...
PERSON_AHEAD = 0.20
#: ... and at most this far BEHIND their front surface (a mannequin wider than the person shows background there)
PERSON_BEHIND = 0.15
#: a seen surface point must lie within this of the point map along its line of sight (bake_surface)
SEEN_TOL = 0.03
#: a point-map pixel whose 3 x 3 neighbourhood spans more depth than this is on an edge and not used
EDGE_DEPTH = 0.06
FACING_MIN_COS = math.cos(math.radians(80.0))
FACING_FULL_COS = math.cos(math.radians(60.0))


# =============================================================== step 1: the remesh's cube, topology

def bridge_solids(solids, joints, share=1.0):
    """The solids plus a clavicle capsule from the neck's lower end to each shoulder joint (radius = the upper arm's
    times `share`). scene_solid's figure has no shoulder flesh: its upper-arm capsules start AT the shoulder joint,
    which lies outside the trunk ellipsoid, so a remesh of the union leaves each arm a separate closed component
    (measured on a real picture: three components). For the asset path only; the fitter's own solids are
    unchanged."""
    J = {k: np.asarray(v, dtype=float) for k, v in joints.items() if v is not None}
    out = [dict(x) for x in solids]
    neck = [x for x in solids if x.get("part") == "neck" and x.get("type") == "capsule"]
    if not neck:
        return out
    base = np.asarray(neck[0]["a"], dtype=float)
    for side in ("l", "r"):
        arm = [x for x in solids if x.get("part") == f"{side}_upper_arm" and x.get("type") == "capsule"]
        if f"{side}_shoulder" not in J or not arm:
            continue
        out.append({"type": "capsule", "part": f"{side}_clavicle", "a": base.tolist(),
                    "b": J[f"{side}_shoulder"].tolist(), "radius": float(arm[0]["radius"]) * share})
    return out


def cube_fit(V, extent=0.9):
    """(centre (3,), scale): V' = (V - centre) * scale fits in RemeshMesh's fixed [-0.5, 0.5] cube with its longest
    side `extent` long. A mesh outside that cube comes back from RemeshMesh EMPTY, with no error (0.42.5)."""
    V = np.asarray(V, dtype=float)
    lo, hi = V.min(axis=0), V.max(axis=0)
    span = float((hi - lo).max())
    if not (span > 0 and math.isfinite(span)):
        raise ValueError("cube_fit: the vertices have no extent")
    if not (0 < extent < 1):
        raise ValueError(f"cube_fit: extent must be in (0, 1), got {extent!r}")
    return (lo + hi) / 2.0, extent / span


def uncube(V, centre, scale):
    """The inverse of cube_fit's map."""
    return np.asarray(V, dtype=float) / scale + np.asarray(centre, dtype=float)


def _components(F, n):
    """Connected component label of each vertex (faces' shared vertices), and the count."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    k, lab = connected_components(A, directed=False)
    return lab, k


def topology(V, F, weld_tol=1e-7):
    """Is it ONE closed surface? On positions welded to `weld_tol` (seams of a UV atlas duplicate vertices):
    {"vertices", "faces", "components", "closed" (every edge in exactly two faces, once each way), "boundary_edges",
     "nonmanifold_edges", "euler", "genus" (per component, assuming each is closed; None when not), "volume" (signed,
     > 0 outward), "area", "components_faces" (face count per component, largest first)}."""
    V = np.asarray(V, dtype=float)
    F = np.asarray(F, dtype=np.int64)
    key = np.round(V / weld_tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    Fw = inv[F]
    Fw = Fw[(Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 0] != Fw[:, 2])]
    Vw = V[first]
    n = len(Vw)
    d = np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]])
    und = np.sort(d, axis=1)
    _, cnt = np.unique(und, axis=0, return_counts=True)
    _, dcnt = np.unique(d, axis=0, return_counts=True)
    boundary = int((cnt == 1).sum())
    nonman = int((cnt > 2).sum() + (dcnt > 1).sum())
    lab, k = _components(Fw, n)
    used = np.zeros(n, bool)
    used[Fw.ravel()] = True
    comp_ids = np.unique(lab[used])
    flab = lab[Fw[:, 0]]
    sizes = sorted((int((flab == c).sum()) for c in comp_ids), reverse=True)
    E = len(np.unique(und, axis=0))
    chi = int(used.sum()) - E + len(Fw)
    closed = boundary == 0 and nonman == 0
    a, b, c = Vw[Fw[:, 0]], Vw[Fw[:, 1]], Vw[Fw[:, 2]]
    vol = float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)
    area = float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2.0)
    genus = (len(comp_ids) * 2 - chi) / 2.0 if closed else None
    return {"vertices": int(used.sum()), "faces": int(len(Fw)), "components": int(len(comp_ids)), "closed": bool(closed),
            "boundary_edges": boundary, "nonmanifold_edges": nonman, "euler": chi, "genus": genus,
            "volume": vol, "area": area, "components_faces": sizes[:8]}


def vertex_normals(V, F):
    """Area-weighted unit vertex normals (outward for an outward-wound mesh)."""
    V = np.asarray(V, dtype=float)
    F = np.asarray(F, dtype=np.int64)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for i in range(3):
        np.add.at(N, F[:, i], fn)
    L = np.linalg.norm(N, axis=1, keepdims=True)
    return N / np.where(L > 0, L, 1.0)


# =============================================================== step 2: the seen side from a point map

def _points(points, what="points"):
    P = np.asarray(points, dtype=float)
    if P.ndim != 3 or P.shape[2] != 3:
        raise ValueError(f"{what} must be an (H, W, 3) point map in the camera frame, got shape {P.shape}")
    return P


def _edge_mask(z, tol=EDGE_DEPTH):
    """Pixels whose 3 x 3 neighbourhood spans more than tol of depth (or touches a missing pixel)."""
    zz = np.where(np.isfinite(z), z, np.nan)
    pad = np.pad(zz, 1, mode="edge")
    H, W = z.shape
    stack = np.stack([pad[dy:dy + H, dx:dx + W] for dy in range(3) for dx in range(3)])
    import warnings
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)               # an all-NaN window is simply "an edge"
        span = np.nanmax(stack, axis=0) - np.nanmin(stack, axis=0)
    return ~np.isfinite(stack).all(axis=0) | (span > tol)


def _pix(camera, X, size, shape):
    """Point-map pixel (row, col, ok) of world points X: picture coordinates scaled to the map's grid."""
    q = np.asarray(camera.project(X), dtype=float)
    H, W = shape
    w, h = size
    with np.errstate(invalid="ignore"):
        cf = q[:, 0] * W / w
        rf = q[:, 1] * H / h
    ok = np.isfinite(cf) & np.isfinite(rf) & (cf >= 0) & (cf < W) & (rf >= 0) & (rf < H)
    col = np.where(ok, np.floor(np.where(ok, cf, 0)), 0).astype(np.int64)
    row = np.where(ok, np.floor(np.where(ok, rf, 0)), 0).astype(np.int64)
    return row, col, ok


def _size(camera, points):
    s = getattr(camera, "size", None)
    if s is None:
        H, W = points.shape[:2]
        return float(W), float(H)
    return float(s[0]), float(s[1])


def person_mask(points, solids, camera, ahead=PERSON_AHEAD, behind=PERSON_BEHIND):
    """Which pixels of a point map are the fitted figure. A pixel is the figure when the fitted solids are hit there
    and the map's depth lies within [solid front - ahead, solid front + behind]. Returns
    {"mask" (H, W) bool, "residual" (H, W) map depth - solid depth (NaN where no solid), "hit" (H, W) bool,
     "background" (H, W): hit but the map is farther than `behind` (the mannequin is wider than the person),
     "in_front" (H, W): hit but the map is nearer than `ahead` (something in front of the figure), "edge" (H, W)}."""
    P = _points(points)
    H, W = P.shape[:2]
    size = _size(camera, P)
    pm = ss.pointmap(solids, camera, size=size, step=1)
    zm = pm["depth"]
    if zm.shape != (H, W):                              # the map's grid differs from the picture's: resample
        yi = np.clip(((np.arange(H) + 0.5) * zm.shape[0] / H).astype(int), 0, zm.shape[0] - 1)
        xi = np.clip(((np.arange(W) + 0.5) * zm.shape[1] / W).astype(int), 0, zm.shape[1] - 1)
        zm = zm[np.ix_(yi, xi)]
    hit = np.isfinite(zm)
    z = P[..., 2]
    res = np.where(hit & np.isfinite(z), z - zm, np.nan)
    edge = _edge_mask(z)
    with np.errstate(invalid="ignore"):
        mask = hit & (res > -ahead) & (res < behind) & ~edge
        bg = hit & (res >= behind)
        fr = hit & (res <= -ahead)
    return {"mask": mask, "residual": res, "hit": hit, "background": bg, "in_front": fr, "edge": edge & hit}


def _neighbours(F, n):
    """CSR adjacency (indptr, indices) of the mesh's vertices."""
    from scipy.sparse import coo_matrix
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]], F[:, [1, 0]], F[:, [2, 1]], F[:, [0, 2]]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    return A


def _front_and_map(V, F, points, camera, solids):
    P = _points(points)
    R, c = np.asarray(camera.R, dtype=float), np.asarray(camera.c, dtype=float)
    N = vertex_normals(V, F)
    d = V - c
    dist = np.linalg.norm(d, axis=1)
    u = d / dist[:, None]
    facing = -(N * u).sum(axis=1)
    hit = ss.raycast(solids, np.broadcast_to(c, V.shape), u)["t"]
    front = np.isfinite(hit) & (dist - hit < np.maximum(0.015, 0.02 * dist)) & (facing > FACING_MIN_COS)
    size = _size(camera, P)
    row, col, ok = _pix(camera, V, size, P.shape[:2])
    zmap = np.full(len(V), np.nan)
    zmap[ok] = P[row[ok], col[ok], 2]
    edge = np.zeros(len(V), bool)
    edge[ok] = _edge_mask(P[..., 2])[row[ok], col[ok]]
    zc = ((V - c) @ R.T)[:, 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        move = (zmap / zc - 1.0) * dist                 # + : the map's surface is BEHIND the vertex
    cand = front & ok & np.isfinite(move) & ~edge
    return {"u": u, "dist": dist, "facing": facing, "front": front, "move": move, "cand": cand, "edge": edge}


def part_offsets(V, F, points, camera, solids, reach=0.35, min_vertices=40):
    """How far each body part's front surface is from the point map along the lines of sight: {part: {"median_m",
    "n"}} over the part's camera-facing front vertices whose map depth is within `reach` (+ = the real surface is
    BEHIND the fitted solids, the part sits too near the camera). Parts with fewer than `min_vertices` such vertices
    are left out. A direct read of the fit's depth error per part (on a real picture: the head 0.14 m too near)."""
    V = np.asarray(V, dtype=float)
    F = np.asarray(F, dtype=np.int64)
    m = _front_and_map(V, F, points, camera, solids)
    part = nearest_part(V, solids)
    names = [x.get("part", f"solid_{i}") for i, x in enumerate(solids)]
    out = {}
    with np.errstate(invalid="ignore"):
        ok = m["cand"] & (np.abs(m["move"]) < reach)
    for i, nm in enumerate(names):
        sel = ok & (part == i)
        if sel.sum() >= min_vertices:
            out[nm] = {"median_m": round(float(np.median(m["move"][sel])), 4), "n": int(sel.sum())}
    return out


def _smooth(A, deg, X, rounds, fixed=None, decay=1.0):
    for _ in range(int(rounds)):
        avg = decay * (A @ X) / deg[:, None]
        X = avg if fixed is None else np.where(fixed[:, None], X, avg)
    return X


def fuse_seen(V, F, points, camera, solids, ahead=PERSON_AHEAD, behind=PERSON_BEHIND, thickness_share=0.5,
              decay=0.92, rings=40, align=True, reach=0.35, max_shift=0.25, blend_rounds=25, relax_rounds=6):
    """Move a closed surface onto a point map's seen surface, along the lines of sight, in two layers.

    V, F    a closed surface around the solids (e.g. the remeshed mannequin), world frame, outward-wound.
    points  (H, W, 3) point map in the camera frame (MoGe's), the picture's camera `camera` (scene_nd).
    solids  the solids the surface was made from: the front surface and the thickness come from them.

    (1) ALIGN (align=True): each body part (the nearest solid) is shifted WHOLE, front and back, along each vertex's
        own line of sight by its part_offsets() median (clamped to +-max_shift; a part with too few seen vertices
        gets none), the shift field then averaged over `blend_rounds` rings so parts stay joined. This corrects the
        fit's per-part depth (a head placed 14 cm too near is moved back, its back with it).
    (2) RELIEF: after the shift, a vertex is ANCHORED when (a) it faces the camera (normal within 80 degrees of the
        line of sight), (b) it is on the solids' FRONT surface along that line, (c) its map pixel is not on a depth
        edge and the map lies within [-ahead, +behind] of the SHIFTED vertex (outside it is background, or something
        in front of the figure). It moves onto the map's point on its line of sight, clamped so it never goes back
        further than `thickness_share` of the solids' thickness there; weighted from 0 at 80 degrees to 1 at 60
        degrees of facing, spread to its neighbours by `rings` rounds of averaging with `decay` per ring.
    Finally the whole displacement field is relaxed by `relax_rounds` plain neighbour averages (removes the folds a
    sharp anchored/unanchored border makes).

    Returns (V_new, info): info = {"vertices", "front", "anchored", "background", "in_front", "clamped", "edge",
    "anchored_share_of_front", "move_median_m", "move_p90_m" (the relief, after the shift), "moved_unanchored_over_1cm",
    "offsets" (part -> median, the shift applied before clamping), "shift_max_m"}."""
    V = np.asarray(V, dtype=float)
    F = np.asarray(F, dtype=np.int64)
    A = _neighbours(F, len(V))
    deg = np.asarray(A.sum(axis=1)).ravel()
    deg[deg == 0] = 1
    names = [x.get("part", f"solid_{i}") for i, x in enumerate(solids)]
    m0 = _front_and_map(V, F, points, camera, solids)
    u = m0["u"]
    offsets = {}
    shift = np.zeros(len(V))
    if align:
        offsets = part_offsets(V, F, points, camera, solids, reach=reach)
        part = nearest_part(V, solids)
        per = np.array([np.clip(offsets.get(nm, {"median_m": 0.0})["median_m"], -max_shift, max_shift) for nm in names])
        shift = per[part]
        shift = _smooth(A, deg, shift[:, None], blend_rounds)[:, 0]
    Ds = shift[:, None] * u
    move = m0["move"] - shift
    cand = m0["cand"]
    with np.errstate(invalid="ignore"):
        bg = cand & (move >= behind)
        fr = cand & (move <= -ahead)
    anch = cand & ~bg & ~fr
    far = 4.0
    back = ss.raycast(solids, V + u * far, -u)["t"]
    thick = np.where(np.isfinite(back), (m0["dist"] + far - back) - m0["dist"], 0.0)
    lim = thickness_share * thick
    clamped = anch & (move > lim)
    mv = np.where(anch, np.minimum(move, lim), 0.0)
    w = np.clip((m0["facing"] - FACING_MIN_COS) / (FACING_FULL_COS - FACING_MIN_COS), 0.0, 1.0)
    Dfull = mv[:, None] * u
    wa = w[anch][:, None]
    Dk = np.zeros_like(V)
    Dk[anch] = wa * Dfull[anch]
    for _ in range(int(rings)):
        avg = decay * (A @ Dk) / deg[:, None]
        Dk = avg
        Dk[anch] = wa * Dfull[anch] + (1.0 - wa) * avg[anch]
    D = _smooth(A, deg, Ds + Dk, relax_rounds)
    Vn = V + D
    am = np.abs(mv[anch])
    info = {"vertices": int(len(V)), "front": int(m0["front"].sum()), "anchored": int(anch.sum()),
            "background": int(bg.sum()), "in_front": int(fr.sum()), "clamped": int(clamped.sum()),
            "edge": int((m0["front"] & m0["edge"]).sum()),
            "anchored_share_of_front": round(float(anch.sum() / max(m0["front"].sum(), 1)), 4),
            "move_median_m": round(float(np.median(am)), 4) if len(am) else None,
            "move_p90_m": round(float(np.percentile(am, 90)), 4) if len(am) else None,
            "moved_unanchored_over_1cm": int(((np.linalg.norm(Dk, axis=1) > 0.01) & ~anch).sum()),
            "offsets": offsets, "shift_max_m": round(float(np.abs(shift).max()), 4)}
    return Vn, info


# =============================================================== step 3: bake any unwrapped mesh

def tangents(V, F, uvs, N):
    """Per-vertex glTF tangents (n, 4): xyz along +u, orthogonal to N; w = +1 / -1 so that cross(N, T) * w points
    along DECREASING v (toward the top of the texture), scene_mesh's convention."""
    V, F, uv, N = (np.asarray(a, dtype=float) for a in (V, F, uvs, N))
    F = F.astype(np.int64)
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    t0, t1, t2 = uv[F[:, 0]], uv[F[:, 1]], uv[F[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    d1, d2 = t1 - t0, t2 - t0
    r = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    r = np.where(np.abs(r) > 1e-20, 1.0 / np.where(np.abs(r) > 1e-20, r, 1.0), 0.0)
    sdir = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * r[:, None]      # dP/du
    tdir = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * r[:, None]      # dP/dv
    T = np.zeros_like(V)
    Bv = np.zeros_like(V)
    for i in range(3):
        np.add.at(T, F[:, i], sdir)
        np.add.at(Bv, F[:, i], tdir)
    T = T - N * (N * T).sum(axis=1, keepdims=True)
    L = np.linalg.norm(T, axis=1, keepdims=True)
    fallback = np.cross(N, np.where(np.abs(N[:, 1:2]) < 0.9, [[0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0]]))
    T = np.where(L > 1e-12, T / np.where(L > 1e-12, L, 1.0), fallback / np.linalg.norm(fallback, axis=1, keepdims=True))
    # bitangent cross(N, T) * w must point along -dP/dv (up the image)
    w = np.where((np.cross(N, T) * -Bv).sum(axis=1) < 0, -1.0, 1.0)
    return np.column_stack([T, w])


def decode_normal_png(rgb, convention="opengl"):
    """ComfyUI MoGeRender's normal picture (uint8 (H, W, 3); `normal_opengl`: RGB = (x, -y, -z) * 0.5 + 0.5 of the
    camera-frame normal, `normal_directx`: (x, y, -z)) back to camera-frame unit normals (x right, y down, z forward;
    facing the camera has z < 0)."""
    a = np.asarray(rgb, dtype=float)[..., :3] / 255.0 * 2.0 - 1.0
    if convention == "opengl":
        n = a * np.array([1.0, -1.0, -1.0])
    elif convention == "directx":
        n = a * np.array([1.0, 1.0, -1.0])
    else:
        raise ValueError("convention must be 'opengl' or 'directx'")
    L = np.linalg.norm(n, axis=-1, keepdims=True)
    return n / np.where(L > 0, L, 1.0)


def bake_surface(mesh, image, camera, points=None, normals=None, size=1024, fallback=None, base_normal=None,
                 solids=None, seen_tol=SEEN_TOL, fallback_map=None):
    """Base colour and normal map of ANY uv-unwrapped mesh from one picture.

    mesh        {"vertices" (n, 3), "faces" (m, 3), "uvs" (n, 2) glTF v-down}, optional "normals", "tangents".
    image       the picture, (H, W, 3) uint8; camera its scene_nd camera.
    points      the picture's point map (camera frame). A texel is SEEN when it faces the camera within 80 degrees and
                its point lies within `seen_tol` of the map along its line of sight (and not on a depth edge). Without
                a point map, `solids` are ray-cast as occluders instead (scene_mesh.bake's rule).
    normals     (Hn, Wn, 3) camera-frame unit normals (decode_normal_png of MoGe's): a seen texel's normal-map value.
    fallback    colour for texels the picture did not show: a scene_mesh.bake() result (its texels' points and
                colours; the nearest is taken, so its mirror fill carries over), or None (the seen mean colour).
    base_normal (size, size, 3) uint8 tangent-space normal map in THIS mesh's UV layout (e.g. ComfyUI's
                BakeNormalMapFromMesh of the fused high-poly): unseen texels take it (seen ones too, when no
                `normals`); else flat.
    Returns {"base_color", "normal", "alpha", "seen" (size, size), "coverage" {"texels", "seen", "share"},
             "points" (size, size, 3), "agreement": {"median_deg", "p90_deg", "n"} between the model's normals and
             the mesh's own normals at seen texels (None without normals)}."""
    V = np.asarray(mesh["vertices"], dtype=float)
    F = np.asarray(mesh["faces"], dtype=np.int64)
    UV = np.asarray(mesh["uvs"], dtype=float)
    N = np.asarray(mesh["normals"], dtype=float) if mesh.get("normals") is not None else vertex_normals(V, F)
    TG = np.asarray(mesh["tangents"], dtype=float) if mesh.get("tangents") is not None else tangents(V, F, UV, N)
    img = np.asarray(image)
    if img.ndim != 3 or img.shape[2] < 3:
        raise ValueError(f"image must be (H, W, 3), got {img.shape}")
    imgf = img[..., :3].astype(float) / (255.0 if img.dtype == np.uint8 else 1.0)
    Hi, Wi = imgf.shape[:2]
    w_pic, h_pic = (float(camera.size[0]), float(camera.size[1])) if getattr(camera, "size", None) else (float(Wi), float(Hi))
    tri, bary = sm._raster(UV, F, int(size))
    inside = tri >= 0
    t = tri[inside]
    b = bary[inside]
    Fi = F[t]
    X = np.einsum("ij,ijk->ik", b, V[Fi])
    Nn = np.einsum("ij,ijk->ik", b, N[Fi])
    Nn /= np.maximum(np.linalg.norm(Nn, axis=1, keepdims=True), 1e-12)
    Tt = np.einsum("ij,ijk->ik", b, TG[Fi][:, :, :3])
    Tt -= Nn * (Nn * Tt).sum(axis=1, keepdims=True)
    Tt /= np.maximum(np.linalg.norm(Tt, axis=1, keepdims=True), 1e-12)
    Ww = np.where(TG[Fi][:, :, 3].mean(axis=1) < 0, -1.0, 1.0)
    Bt = np.cross(Nn, Tt) * Ww[:, None]
    R, c = np.asarray(camera.R, dtype=float), np.asarray(camera.c, dtype=float)
    dvec = X - c
    dist = np.linalg.norm(dvec, axis=1)
    u = dvec / dist[:, None]
    facing = -(Nn * u).sum(axis=1)
    q = np.asarray(camera.project(X), dtype=float)
    with np.errstate(invalid="ignore"):
        inpic = np.isfinite(q).all(axis=1) & (q[:, 0] >= 0) & (q[:, 0] < w_pic) & (q[:, 1] >= 0) & (q[:, 1] < h_pic)
    seen = inpic & (facing > FACING_MIN_COS)
    if points is not None:
        P = _points(points)
        row, col, ok = _pix(camera, X, (w_pic, h_pic), P.shape[:2])
        zmap = np.full(len(X), np.nan)
        zmap[ok] = P[row[ok], col[ok], 2]
        edge = np.ones(len(X), bool)
        edge[ok] = _edge_mask(P[..., 2])[row[ok], col[ok]]
        zc = ((X - c) @ R.T)[:, 2]
        with np.errstate(invalid="ignore", divide="ignore"):
            off = np.abs(zmap / zc - 1.0) * dist
        seen &= ok & ~edge & (off < seen_tol)
    elif solids is not None:
        hitt = ss.raycast(solids, np.broadcast_to(c, X.shape), u)["t"]
        seen &= ~(np.isfinite(hitt) & (hitt < dist * (1 - 1e-3) - 0.005))
    S = int(size)
    base = np.zeros((S * S, 3))
    nmap = np.tile(np.array([0.5, 0.5, 1.0]), (S * S, 1))
    if base_normal is not None:
        bn = np.asarray(base_normal, dtype=float).reshape(-1, 3)[:, :3] / 255.0
        if len(bn) != S * S:
            raise ValueError(f"base_normal must be ({S}, {S}, 3), got {np.asarray(base_normal).shape}")
        nmap = bn.copy()
    vals = np.zeros((len(X), 3))
    xs = q[seen, 0] * Wi / w_pic - 0.5
    ys = q[seen, 1] * Hi / h_pic - 0.5
    vals[seen] = sm._bilinear(imgf, xs, ys)
    agreement = None
    if normals is not None:
        Nm = np.asarray(normals, dtype=float)
        Hn, Wn = Nm.shape[:2]
        nc = sm._bilinear(Nm, q[seen, 0] * Wn / w_pic - 0.5, q[seen, 1] * Hn / h_pic - 0.5)
        nc /= np.maximum(np.linalg.norm(nc, axis=1, keepdims=True), 1e-12)
        nw = nc @ R                                        # camera -> world (R maps world -> camera)
        good = np.isfinite(nw).all(axis=1) & (-(nw * u[seen]).sum(axis=1) > 0)   # a normal facing away is noise
        ts = np.column_stack([(nw * Tt[seen]).sum(1), (nw * Bt[seen]).sum(1), (nw * Nn[seen]).sum(1)])
        ts[~good] = [0.0, 0.0, 1.0]
        ts[:, 2] = np.maximum(ts[:, 2], 0.05)
        ts /= np.linalg.norm(ts, axis=1, keepdims=True)
        loc = np.flatnonzero(inside)[np.flatnonzero(seen)]
        nmap[loc] = ts * 0.5 + 0.5
        ang = np.degrees(np.arccos(np.clip((nw[good] * Nn[seen][good]).sum(1), -1, 1)))
        agreement = {"median_deg": round(float(np.median(ang)), 2) if len(ang) else None,
                     "p90_deg": round(float(np.percentile(ang, 90)), 2) if len(ang) else None, "n": int(len(ang))}
    unseen = ~seen
    if fallback is not None and unseen.any():
        from scipy.spatial import cKDTree
        fa = np.asarray(fallback["alpha"]) > 0
        fp = np.asarray(fallback["points"])[fa]
        fc = np.asarray(fallback["base_color"])[fa].astype(float) / 255.0
        ok_ = np.isfinite(fp).all(axis=1)
        tree = cKDTree(fp[ok_])
        Xq = X[unseen] if fallback_map is None else np.asarray(fallback_map(X[unseen]), dtype=float)
        _, idx = tree.query(Xq, k=1)
        vals[unseen] = fc[ok_][idx]
    elif unseen.any():
        vals[unseen] = vals[seen].mean(axis=0) if seen.any() else 0.5
    base[np.flatnonzero(inside)] = vals
    base = (np.clip(base, 0, 1) * 255 + 0.5).astype(np.uint8).reshape(S, S, 3)
    nmap = (np.clip(nmap, 0, 1) * 255 + 0.5).astype(np.uint8).reshape(S, S, 3)
    alpha = inside.reshape(S, S)
    seen_img = np.zeros(S * S, bool)
    seen_img[np.flatnonzero(inside)[seen]] = True
    pts = np.full((S * S, 3), np.nan, dtype=np.float32)
    pts[inside] = X
    grown = sm._dilate([base, nmap], alpha.copy(), ~alpha, max(1, int(round(sm.DILATE_TEXELS * S / sm.ATLAS_REF))))
    return {"base_color": base, "normal": nmap, "alpha": (alpha * 255).astype(np.uint8), "seen": seen_img.reshape(S, S),
            "coverage": {"texels": int(inside.sum()), "seen": int(seen.sum()), "share": round(float(seen.mean()), 4)},
            "points": pts.reshape(S, S, 3), "agreement": agreement, "dilated": int(grown.sum())}


# =============================================================== export through scene_mesh

def _solid_distance(s, P):
    kind = s["type"]
    if kind == "capsule":
        a, b, r = np.asarray(s["a"], float), np.asarray(s["b"], float), float(s["radius"])
        ab = b - a
        L2 = float(ab @ ab)
        t = np.clip(((P - a) @ ab) / L2, 0, 1) if L2 > 0 else np.zeros(len(P))
        return np.linalg.norm(P - (a + t[:, None] * ab), axis=1) - r
    if kind == "ellipsoid":
        rr = np.asarray(s["radii"], float)
        q = ((P - np.asarray(s["centre"], float)) @ np.asarray(s["axes"], float).T) / rr
        return (np.linalg.norm(q, axis=1) - 1.0) * float(rr.min())
    if kind == "box":
        q = np.abs((P - np.asarray(s["centre"], float)) @ np.asarray(s["axes"], float).T) - np.asarray(s["half"], float)
        return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0)
    return np.full(len(P), np.inf)


def nearest_part(V, solids):
    """Index into solids of the solid whose surface is nearest each vertex (signed distance, approximate for
    ellipsoids): which body part a vertex of a remeshed surface belongs to."""
    V = np.asarray(V, dtype=float)
    D = np.stack([_solid_distance(s, V) for s in solids], axis=1)
    return np.argmin(D, axis=1)


def as_mesh(V, F, uvs, solids, normals=None):
    """A scene_mesh-compatible mesh dict of any surface (so scene_mesh.to_glb / to_stl / to_obj write it): normals
    (computed when not given), glTF tangents, a part per vertex (nearest solid; to_glb's rigid skin uses it), the
    solids. One chart and one shell (the whole surface)."""
    V = np.asarray(V, dtype=float)
    F = np.asarray(F, dtype=np.int64)
    UV = np.asarray(uvs, dtype=float)
    N = vertex_normals(V, F) if normals is None else np.asarray(normals, dtype=float)
    part = nearest_part(V, solids)
    parts = [("trunk" if str(s.get("part", "")).endswith("_clavicle") else s.get("part", f"solid_{i}"))
             for i, s in enumerate(solids)]                # a bridge_solids clavicle skins to the trunk
    return {"vertices": V, "faces": F, "uvs": UV, "normals": N, "tangents": tangents(V, F, UV, N), "part": part,
            "parts": parts, "charts": [{"part": "surface", "uv": [0.0, 0.0, 1.0, 1.0]}], "shells": [(0, int(len(F)))],
            "solids": [dict(s) for s in solids], "detail": None}
