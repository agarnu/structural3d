"""scene_bake: what one picture says about a surface's colour, written onto the surface itself; and the seam where
other bakers plug in.

    from structural3d import scene_bake as sb
    out = sb.bake({"vertices": V, "faces": F}, picture, camera)          # the default baker, "vertex_colour"
    out["attributes"]["COLOR_0"]      # (n, 4) uint8 RGBA per vertex: glTF COLOR_0 (scene_mesh.to_glb colours=)
    out["report"]                     # seen / filled shares, what was assumed

    sb.bakers()                       # [{"name", "describe", "network", "attributes"}] the registered bakers
    sb.register("my_baker", fn, describe="...", network=True, attributes=("TEXCOORD_0", ...))   # plug one in

WHY. A welded figure (scene_weld) is one closed surface but has no UV atlas, so a picture cannot be painted into a
texture for it without ComfyUI's UnwrapMesh. It does not need one to carry colour: glTF has a per-vertex colour
attribute (COLOR_0) that every viewer and engine reads. At about 1 cm between vertices, a vertex colour is a
picture sampled at 1 cm, which is what a mannequin can honestly carry. No atlas, no model, no network.

THE VERTEX-COLOUR BAKE (vertex_colours), one picture and the camera that took it (scene_nd camera; scene_project's
build_camera of a scene's camera):
    1. every vertex is projected into the picture (the camera's own projection, any lens it has);
    2. a vertex is SEEN when it is inside the frame, its normal faces the camera by more than `facing_min` (the
       cosine of the angle to the line of sight: grazing vertices sit on the silhouette, where a fitted mannequin
       and the real person disagree most), it is not hidden by the surface itself (a depth buffer of the surface's
       own triangles, at the picture's resolution, tolerance `depth_tol` metres, by default 1.5 median edges),
       it is not within `edge_px` pixels of the surface's own outline in the picture (same reason as facing), and,
       if a `mask` of the figure in the picture is given, the mask is set there;
    3. a seen vertex takes the picture's colour there (bilinear);
    4. an unseen vertex is FILLED (fill="diffuse"): from its seen neighbours over the surface's edges, ring by
       ring, then smoothed with the seen vertices held fixed. A part of the surface with no seen vertex at all
       takes the mean seen colour; with nothing seen, grey. fill="none" leaves them grey with alpha 0.
The report says how many vertices were seen and how many were filled. The filled ones are a guess, not a reading:
the back of a figure seen from the front is the colour of its sides, carried round.

THE SEAM (bake / register / bakers). A baker is `fn(surface, picture, camera, **options) -> {"attributes": {name:
(n, k) array}, "report": dict}` where surface = {"vertices": (n, 3), "faces": (m, 3)} and the names are glTF
vertex attributes. bake() checks what comes back (an attribute per vertex, finite, the declared names), so a
plugged-in baker is held to the same contract as the built-in one. `network=True` marks a baker that calls a
service (e.g. a ComfyUI UV unwrap and normal-map bake with an injected client, queued as
[structural-3d-texture-weld]): the tool door runs only `network=False` bakers ("no model, no network"), and a
harness that wires its own client registers its baker beside this one and calls bake(method=...).

Limits, plainly: one picture, one camera; colour only (no normal map, no lighting removed: the picture's shading
is baked in); the surface is a fitted mannequin, so where the fit is off, its vertices read what is next to the
person in the picture (the facing and outline guards reduce, not remove, that); vertex colours are as fine as the
vertices (about 1 cm at the default weld voxel).
"""

import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    pass

__all__ = ["vertex_colours", "visibility", "depth_buffer", "preview", "bake", "bakers", "register", "unregister",
           "FACING_MIN", "EDGE_PX", "FILLS"]

#: a vertex whose normal is within acos(FACING_MIN) of perpendicular to the line of sight is not read (silhouette)
FACING_MIN = 0.25
#: vertices projecting within this many pixels of the surface's own outline are not read
EDGE_PX = 2
#: how unseen vertices are filled
FILLS = ("diffuse", "none")
#: smoothing rounds after the ring-by-ring fill (seen vertices held fixed)
SMOOTH_ROUNDS = 30
#: the most (triangle, pixel) candidates one depth-buffer batch evaluates (memory guard)
_BATCH = 1 << 22


def _surface(V, F):
    try:
        V = np.asarray(V, dtype=float)
        F = np.asarray(F)
    except (TypeError, ValueError):
        raise ValueError("the surface must be vertices (n, 3) numbers and faces (m, 3) integers") from None
    if V.ndim != 2 or V.shape[1] != 3 or len(V) < 3:
        raise ValueError(f"vertices must be (n, 3) with n >= 3, got shape {V.shape}")
    if F.ndim != 2 or F.shape[1] != 3 or len(F) < 1 or not np.issubdtype(F.dtype, np.integer):
        raise ValueError(f"faces must be (m, 3) integers with m >= 1, got {F.dtype} {F.shape}")
    F = F.astype(np.int64)
    if F.min() < 0 or F.max() >= len(V):
        raise ValueError(f"faces index vertices 0..{len(V) - 1}, got {int(F.min())}..{int(F.max())}")
    if not np.all(np.isfinite(V)):
        raise ValueError("vertices must be finite (no NaN or inf)")
    return V, F


def _normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], n)
    ln = np.linalg.norm(N, axis=1)
    return N / np.where(ln > 0, ln, 1.0)[:, None]


def _picture(img):
    a = np.asarray(img)
    if a.ndim != 3 or a.shape[2] not in (3, 4) or a.shape[0] < 2 or a.shape[1] < 2:
        raise ValueError(f"picture must be an (H, W, 3 or 4) array at least 2 x 2, got shape {a.shape}")
    if a.dtype == np.uint8:
        return a[..., :3].astype(np.float64) / 255.0
    if not np.issubdtype(a.dtype, np.number) or a.dtype == np.bool_:
        raise ValueError(f"picture must be uint8 or float in 0..1, got {a.dtype}")
    a = a[..., :3].astype(np.float64)
    if not np.all(np.isfinite(a)):
        raise ValueError("picture must be finite (no NaN or inf)")
    return a


def _camera(camera):
    if not callable(getattr(camera, "view", None)) or getattr(camera, "R", None) is None or getattr(camera, "c", None) is None:
        raise ValueError(f"camera must be a 3D scene_nd camera (scene_project.build_camera of a scene's camera), "
                         f"got {type(camera).__name__}")
    R, c = np.asarray(camera.R, dtype=float), np.asarray(camera.c, dtype=float)
    if R.shape != (3, 3) or c.shape != (3,):
        raise ValueError(f"camera must be a 3D camera (R 3 x 3, c of 3); got R {R.shape}, c {c.shape}")
    return R, c


def _bilinear(img, x, y):
    """img (H, W, k) at pixel-centre coordinates x, y (x = 0: column 0's centre), clamped."""
    H, W = img.shape[:2]
    x = np.clip(x, 0.0, W - 1.0)
    y = np.clip(y, 0.0, H - 1.0)
    x0 = np.minimum(np.floor(x).astype(np.int64), W - 2)
    y0 = np.minimum(np.floor(y).astype(np.int64), H - 2)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
            + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)


def depth_buffer(px, depth, F, width, height, ids=False):
    """The nearest depth of the triangles at each pixel centre: (height, width) float, inf where no triangle is.

    px (n, 2) the vertices in pixels (x right, y down; pixel (row i, column j) has its centre at (j + 0.5, i + 0.5)),
    depth (n,) their depth along the camera's axis. A triangle with a vertex that did not project (NaN, or depth <= 0)
    is left out. Depth is interpolated linearly in the picture: exact for a pinhole within a triangle's plane up to
    the perspective term, which at 1 cm triangles is far below the tolerance it is compared with.
    ids=True also returns which triangle is nearest at each pixel and its barycentric weights there:
    (z, tri (height, width) int, -1 = none, bary (height, width, 3)) — enough to draw the surface (preview)."""
    px = np.asarray(px, dtype=float)
    depth = np.asarray(depth, dtype=float)
    F = np.asarray(F, dtype=np.int64)
    W, H = int(width), int(height)
    z = np.full(H * W, np.inf)
    X = px[F] - 0.5                                    # pixel centres at integers
    D = depth[F]
    good = np.all(np.isfinite(X), axis=(1, 2)) & np.all(np.isfinite(D), axis=1) & np.all(D > 0, axis=1)
    A, B, C = X[:, 0], X[:, 1], X[:, 2]
    d = (B[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (B[:, 1] - A[:, 1]) * (C[:, 0] - A[:, 0])
    with np.errstate(invalid="ignore"):
        good &= np.abs(d) > 1e-12
    Xs = np.where(good[:, None, None], X, 0.0)
    x0 = np.clip(np.ceil(Xs[..., 0].min(axis=1) - 1e-9), 0, W - 1)
    x1 = np.clip(np.floor(Xs[..., 0].max(axis=1) + 1e-9), -1, W - 1)
    y0 = np.clip(np.ceil(Xs[..., 1].min(axis=1) - 1e-9), 0, H - 1)
    y1 = np.clip(np.floor(Xs[..., 1].max(axis=1) + 1e-9), -1, H - 1)
    x0, x1, y0, y1 = (np.where(good, a, 0).astype(np.int64) for a in (x0, x1, y0, y1))
    nx, ny = np.maximum(x1 - x0 + 1, 0), np.maximum(y1 - y0 + 1, 0)
    cnt = np.where(good, nx * ny, 0)
    todo = np.nonzero(cnt)[0]
    tri = np.full(H * W, -1, dtype=np.int64) if ids else None
    bary = np.zeros((H * W, 3)) if ids else None
    if len(todo) == 0:
        return (z.reshape(H, W), tri.reshape(H, W), bary.reshape(H, W, 3)) if ids else z.reshape(H, W)
    for second in ((False, True) if ids else (False,)):
        _raster_pass(todo, cnt, x0, y0, nx, A, B, C, d, D, W, z, tri, bary, second)
    if ids:
        return z.reshape(H, W), tri.reshape(H, W), bary.reshape(H, W, 3)
    return z.reshape(H, W)


def _raster_pass(ids, cnt, x0, y0, nx, A, B, C, d, D, W, z, tri, bary, second):
    """One pass over every (triangle, pixel) candidate: the first keeps the nearest depth per pixel, the second
    records which triangle gave it."""
    csum = np.cumsum(cnt[ids])
    start = 0
    while start < len(ids):
        base = csum[start - 1] if start else 0
        stop = max(int(np.searchsorted(csum, base + _BATCH, side="right")), start + 1)
        t = ids[start:stop]
        c = cnt[t]
        rep = np.repeat(np.arange(len(t)), c)
        off = np.arange(int(c.sum())) - np.repeat(np.cumsum(c) - c, c)
        tt = t[rep]
        qx = x0[tt] + off % nx[tt]
        qy = y0[tt] + off // nx[tt]
        ax, ay = A[tt, 0], A[tt, 1]
        b1 = ((qx - ax) * (C[tt, 1] - ay) - (qy - ay) * (C[tt, 0] - ax)) / d[tt]
        b2 = ((B[tt, 0] - ax) * (qy - ay) - (B[tt, 1] - ay) * (qx - ax)) / d[tt]
        b0 = 1.0 - b1 - b2
        ok = (b0 >= -1e-9) & (b1 >= -1e-9) & (b2 >= -1e-9)
        zz = b0[ok] * D[tt[ok], 0] + b1[ok] * D[tt[ok], 1] + b2[ok] * D[tt[ok], 2]
        flat = qy[ok] * W + qx[ok]
        if not second:
            np.minimum.at(z, flat, zz)
        else:
            win = zz <= z[flat]
            tri[flat[win]] = tt[ok][win]
            bary[flat[win]] = np.column_stack([b0[ok][win], b1[ok][win], b2[ok][win]])
        start = stop


def _erode(cover, n):
    """cover (H, W) bool shrunk by n pixels (8-neighbourhood)."""
    out = cover.copy()
    H, W = cover.shape
    for _ in range(int(n)):
        cur = out.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                sh = np.zeros_like(cur)
                ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
                xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
                sh[yd, xd] = cur[ys, xs]
                out &= sh
    return out


def visibility(V, F, camera, size, facing_min=FACING_MIN, depth_tol=None, edge_px=EDGE_PX, mask=None):
    """Which vertices the camera sees, and where: {"seen" (n,) bool, "px" (n, 2) in the camera's pixels,
    "facing" (n,) cosine, "in_frame", "facing_ok", "unoccluded", "off_edge", "in_mask" (n,) bool, "depth_tol"}.
    size = (width, height) of the camera's picture in pixels. See the module docstring, step 2."""
    V, F = _surface(V, F)
    R, eye = _camera(camera)
    W, H = int(size[0]), int(size[1])
    if W < 2 or H < 2:
        raise ValueError(f"size must be (width, height) of at least 2 x 2 pixels, got {size!r}")
    if not 0.0 <= float(facing_min) < 1.0:
        raise ValueError(f"facing_min must be from 0 to below 1 (a cosine), got {facing_min!r}")
    if int(edge_px) < 0:
        raise ValueError(f"edge_px must be >= 0, got {edge_px!r}")
    with np.errstate(all="ignore"):
        v = camera.view(V)
    px = np.asarray(v["px"], dtype=float).reshape(-1, 2)
    dep = np.asarray(v["depth"], dtype=float).reshape(-1)
    valid = np.asarray(v["valid"], dtype=bool).reshape(-1) & np.all(np.isfinite(px), axis=1) & np.isfinite(dep) & (dep > 0)
    in_frame = valid & (px[:, 0] >= 0) & (px[:, 0] <= W) & (px[:, 1] >= 0) & (px[:, 1] <= H)
    N = _normals(V, F)
    to_eye = eye[None, :] - V
    dist = np.linalg.norm(to_eye, axis=1)
    facing = np.einsum("ij,ij->i", N, to_eye / np.where(dist > 0, dist, 1.0)[:, None])
    facing_ok = facing > float(facing_min)
    if depth_tol is None:
        e = np.linalg.norm(V[F[:, [1, 2, 0]]] - V[F], axis=2).ravel()
        depth_tol = 1.5 * float(np.median(e))
    depth_tol = float(depth_tol)
    if not depth_tol > 0:
        raise ValueError(f"depth_tol must be > 0 metres, got {depth_tol!r}")
    zb = depth_buffer(np.where(valid[:, None], px, np.nan), np.where(valid, dep, np.nan), F, W, H)
    pxs = np.where(in_frame[:, None], px, 0.0)
    col = np.clip(np.floor(pxs[:, 0]), 0, W - 1).astype(np.int64)
    row = np.clip(np.floor(pxs[:, 1]), 0, H - 1).astype(np.int64)
    unoccluded = in_frame & (dep <= zb[row, col] + depth_tol)
    cover = np.isfinite(zb)
    inner = _erode(cover, edge_px) if edge_px else cover
    off_edge = in_frame & inner[row, col]
    in_mask = np.ones(len(V), dtype=bool)
    if mask is not None:
        m = np.asarray(mask)
        if m.ndim != 2 or m.dtype != np.bool_:
            raise ValueError(f"mask must be an (H, W) bool array (True = the figure), got {m.dtype} {m.shape}")
        Hm, Wm = m.shape
        mc = np.clip((pxs[:, 0] * (Wm / W)).astype(np.int64), 0, Wm - 1)
        mr = np.clip((pxs[:, 1] * (Hm / H)).astype(np.int64), 0, Hm - 1)
        in_mask = in_frame & m[mr, mc]
    seen = in_frame & facing_ok & unoccluded & off_edge & in_mask
    return {"seen": seen, "px": px, "facing": facing, "in_frame": in_frame, "facing_ok": facing_ok,
            "unoccluded": unoccluded, "off_edge": off_edge, "in_mask": in_mask, "depth_tol": depth_tol}


def _adjacency(F, n):
    from scipy.sparse import coo_matrix
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]], F[:, [1, 0]], F[:, [2, 1]], F[:, [0, 2]]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    return A


def _fill(F, colours, known, rounds=SMOOTH_ROUNDS):
    """Fill the unknown vertices from the known over the edges: ring by ring, then `rounds` of smoothing with the
    known held fixed. Returns (colours, reached) where reached marks the vertices a ring got to."""
    n = len(colours)
    A = _adjacency(F, n)
    deg = np.asarray(A.sum(axis=1)).ravel()
    have = known.copy()
    C = np.where(have[:, None], colours, 0.0)
    while True:
        s = A @ (C * have[:, None])
        k = A @ have.astype(float)
        new = (~have) & (k > 0)
        if not new.any():
            break
        C[new] = s[new] / k[new][:, None]
        have |= new
    reached = have & ~known
    free = reached
    if free.any() and rounds:
        safe = np.where(deg > 0, deg, 1.0)
        for _ in range(int(rounds)):
            avg = (A @ C) / safe[:, None]
            C = np.where(free[:, None], avg, C)
    return C, reached


def vertex_colours(V, F, picture, camera, mask=None, fill="diffuse", facing_min=FACING_MIN, depth_tol=None,
                   edge_px=EDGE_PX, size=None, parts=None):
    """The vertex-colour bake (module docstring). Returns {"colours": (n, 4) uint8 RGBA, "seen": (n,) bool,
    "source": (n,) uint8 (0 seen, 1 filled from neighbours, 2 the mean seen colour, 3 grey), "coverage": {
    "vertices", "seen", "seen_share", "filled_share", "by_part" (when `parts`, the per-vertex part names, is given)},
    "filled": {"neighbours", "mean", "grey"}, "why_unseen": counts by the first test each unseen vertex failed}.

    size: (width, height) of the camera's picture in pixels, if it differs from the picture's own (the picture is
    then sampled at the same relative position)."""
    V, F = _surface(V, F)
    img = _picture(picture)
    if fill not in FILLS:
        raise ValueError(f"fill must be one of {', '.join(FILLS)}, got {fill!r}")
    Himg, Wimg = img.shape[:2]
    if size is None:
        csize = getattr(camera, "size", None)
        size = (float(csize[0]), float(csize[1])) if csize is not None else (Wimg, Himg)
    pw, ph = float(size[0]), float(size[1])
    vis = visibility(V, F, camera, (int(round(pw)), int(round(ph))), facing_min=facing_min, depth_tol=depth_tol,
                     edge_px=edge_px, mask=mask)
    seen = vis["seen"]
    px = vis["px"]
    n = len(V)
    col = np.full((n, 3), 0.5)
    sk = np.nonzero(seen)[0]
    if len(sk):
        col[sk] = _bilinear(img, px[sk, 0] * (Wimg / pw) - 0.5, px[sk, 1] * (Himg / ph) - 0.5)
    source = np.full(n, 3, dtype=np.uint8)
    source[seen] = 0
    alpha = np.full(n, 255, dtype=np.uint8)
    filled = {"neighbours": 0, "mean": 0, "grey": 0}
    if fill == "diffuse" and seen.any():
        col, reached = _fill(F, col, seen)
        source[reached] = 1
        filled["neighbours"] = int(reached.sum())
        rest = ~seen & ~reached
        if rest.any():
            col[rest] = col[seen].mean(axis=0)
            source[rest] = 2
            filled["mean"] = int(rest.sum())
    else:
        filled["grey"] = int((~seen).sum())
        if fill == "none":
            alpha[~seen] = 0
    colours = np.zeros((n, 4), dtype=np.uint8)
    colours[:, :3] = np.clip(np.round(col * 255.0), 0, 255).astype(np.uint8)
    colours[:, 3] = alpha
    why = {}
    order = (("out_of_frame", ~vis["in_frame"]), ("facing_away", ~vis["facing_ok"]), ("hidden", ~vis["unoccluded"]),
             ("outline", ~vis["off_edge"]), ("off_mask", ~vis["in_mask"]))
    left = ~seen
    for name, fail in order:
        k = left & fail
        why[name] = int(k.sum())
        left &= ~k
    cov = {"vertices": n, "seen": int(seen.sum()), "seen_share": float(seen.mean()),
           "filled_share": float((source != 0).mean()), "depth_tol_m": round(vis["depth_tol"], 4)}
    if parts is not None:
        parts = np.asarray(parts)
        if parts.shape != (n,):
            raise ValueError(f"parts must name each of the {n} vertices' part, got shape {parts.shape}")
        cov["by_part"] = {str(p): round(float(seen[parts == p].mean()), 3) for p in np.unique(parts)}
    return {"colours": colours, "seen": seen, "source": source, "coverage": cov, "filled": filled, "why_unseen": why}


def preview(V, F, colours, camera, size, background=(255, 255, 255)):
    """The coloured surface drawn through a camera, flat (no lighting): (height, width, 3) uint8, the colours
    interpolated across each triangle; pixels no triangle covers are `background`. For looking at a bake, and for
    the tests' ground truth (a picture drawn from known colours, baked back)."""
    V, F = _surface(V, F)
    colours = np.asarray(colours)
    if colours.ndim != 2 or len(colours) != len(V) or colours.shape[1] not in (3, 4):
        raise ValueError(f"colours must be (n, 3 or 4) for the {len(V)} vertices, got {colours.shape}")
    _camera(camera)
    W, H = int(size[0]), int(size[1])
    with np.errstate(all="ignore"):
        v = camera.view(V)
    px = np.asarray(v["px"], dtype=float).reshape(-1, 2)
    dep = np.asarray(v["depth"], dtype=float).reshape(-1)
    ok = np.asarray(v["valid"], dtype=bool).reshape(-1) & np.isfinite(dep) & (dep > 0)
    _, tri, bary = depth_buffer(np.where(ok[:, None], px, np.nan), np.where(ok, dep, np.nan), F, W, H, ids=True)
    out = np.empty((H, W, 3), dtype=np.float64)
    out[:] = np.asarray(background, dtype=float)
    hit = tri >= 0
    c = colours[:, :3].astype(np.float64)
    fv = F[tri[hit]]
    out[hit] = np.einsum("ki,kij->kj", bary[hit], c[fv])
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------------------------------- the seam

_BAKERS = {}


def register(name, fn, describe="", network=False, attributes=("COLOR_0",)):
    """Plug a baker in: fn(surface, picture, camera, **options) -> {"attributes": {glTF name: (n, k) array},
    "report": dict}. `network`: it calls a service (the tool door never runs those). `attributes`: the glTF vertex
    attribute names it promises; bake() refuses a result carrying others or missing them. Re-registering a name
    replaces it."""
    if not isinstance(name, str) or not name or not name.replace("_", "").isalnum():
        raise ValueError(f"a baker's name is a word of letters, digits and _, got {name!r}")
    if not callable(fn):
        raise ValueError("a baker must be callable: fn(surface, picture, camera, **options)")
    attrs = tuple(attributes)
    if not attrs or not all(isinstance(a, str) and a for a in attrs):
        raise ValueError("attributes: the glTF vertex attribute names the baker returns, e.g. ('COLOR_0',)")
    _BAKERS[name] = {"fn": fn, "describe": str(describe), "network": bool(network), "attributes": attrs}


def unregister(name):
    """Remove a plugged-in baker (the built-in vertex_colour cannot be removed)."""
    if name == "vertex_colour":
        raise ValueError("vertex_colour is built in")
    _BAKERS.pop(name, None)


def bakers(network=None):
    """The registered bakers: [{"name", "describe", "network", "attributes"}], optionally only network=False/True."""
    return [{"name": k, "describe": v["describe"], "network": v["network"], "attributes": list(v["attributes"])}
            for k, v in sorted(_BAKERS.items()) if network is None or v["network"] == bool(network)]


def bake(surface, picture, camera, method="vertex_colour", allow_network=True, **options):
    """Run one registered baker on a surface ({"vertices", "faces"}, extra keys passed through) and check what it
    returns: {"method", "attributes", "report"}. allow_network=False refuses a baker that calls a service."""
    if method not in _BAKERS:
        raise ValueError(f"no baker {method!r}; registered: {', '.join(sorted(_BAKERS)) or 'none'}")
    b = _BAKERS[method]
    if b["network"] and not allow_network:
        raise ValueError(f"the baker {method!r} calls a service and this caller allows none")
    if not isinstance(surface, dict) or "vertices" not in surface or "faces" not in surface:
        raise ValueError("surface must be {'vertices': (n, 3), 'faces': (m, 3), ...}")
    V, F = _surface(surface["vertices"], surface["faces"])
    out = b["fn"](dict(surface, vertices=V, faces=F), picture, camera, **options)
    if not isinstance(out, dict) or not isinstance(out.get("attributes"), dict):
        raise ValueError(f"the baker {method!r} returned no {{'attributes': ...}} dict")
    got = set(out["attributes"])
    if got != set(b["attributes"]):
        raise ValueError(f"the baker {method!r} promised {sorted(b['attributes'])} and returned {sorted(got)}")
    for k, a in out["attributes"].items():
        a = np.asarray(a)
        if a.ndim != 2 or len(a) != len(V) or not np.issubdtype(a.dtype, np.number):
            raise ValueError(f"the baker {method!r}: {k} must be one numeric row per vertex ({len(V)}), got {a.dtype} {a.shape}")
        if np.issubdtype(a.dtype, np.floating) and not np.all(np.isfinite(a)):
            raise ValueError(f"the baker {method!r}: {k} has NaN or inf")
    return {"method": method, "attributes": out["attributes"], "report": out.get("report") or {}}


def _vertex_colour_baker(surface, picture, camera, **options):
    r = vertex_colours(surface["vertices"], surface["faces"], picture, camera, parts=surface.get("parts"), **options)
    return {"attributes": {"COLOR_0": r["colours"]},
            "report": {"coverage": r["coverage"], "filled": r["filled"], "why_unseen": r["why_unseen"],
                       "seen": r["seen"], "source": r["source"]}}


register("vertex_colour", _vertex_colour_baker,
         describe="per-vertex colour (glTF COLOR_0) from one picture and its camera: seen vertices read the picture, "
                  "unseen ones are filled from their neighbours; no atlas, no network",
         network=False, attributes=("COLOR_0",))
