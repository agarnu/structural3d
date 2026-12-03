"""scene_surfaces: the NON-figure part of a picture from its point map. Planes (floor, table and counter tops,
walls, shelf fronts) with their extents, the objects that stand off those planes as oriented boxes, and any one of
those objects as a closed "relief slab" mesh (its seen surface, closed behind at the box's far side).

    from structural3d import scene_surfaces as ssu
    got = ssu.surfaces(points, exclude=person_mask, up=ground_normal)     # points: MoGe's (H, W, 3), camera frame
    [(p["kind"], p["structure"], p["rms_m"]) for p in got["planes"]]     # level | vertical | slanted; structure = reaches the frame
    [(o["id"], o["box"]["size"]) for o in got["objects"]]                # oriented boxes, camera frame
    V, F = ssu.slab(points, got["objects"][0]["mask"])                    # closed mesh, camera frame
    got["label"]                                                          # (H, W) int: plane i, 100 + object j, -1

What generalises from the figure pipeline for free: the camera and field of view
(scene_camera, MoGe's point map: nothing in either is about people), the ground (ground_from_points already
returns the dominant LEVEL surface, which in a waist-up shot is the counter top, not the floor), ComfyUI's mesh
nodes (remesh, unwrap, bake: any closed mesh) and scene_asset.bake_surface (any mesh + camera + picture). What
does not: scene_fit, scene_solid, scene_asset.fuse_seen (they need a rig and its body parts). This module is the
object/surface counterpart of those, at the level a point map can honestly support:
  * planes: sequential RANSAC on the point map with a depth-scaled tolerance, normals agreeing, each plane's
    largest connected piece kept. Seen extent only (a wall behind a person has a hole where the person is).
  * objects: what is left, near enough (not sky / far background), split where depth jumps, kept when big enough.
    A box: the object's points in a frame with `up` as one axis (yaw from PCA), so a box stands on the floor.
  * slab: the seen relief as a grid of triangles (faces across depth jumps dropped), a copy pushed back along
    the lines of sight to the box's far depth, the two joined along every boundary edge: a closed, two-manifold
    surface whose BACK IS FLAT. The unseen side of an object is not recovered; this is a 2.5D prop, not a model.
Limits, plainly: no category (a train and a bench are both "an object"); curved surfaces come out as several
planes or as an object; two touching objects at one depth are one object; MoGe's metric scale is loose on
generated pictures (heights 1.29 to 2.33 m on ten of them), so sizes are relative unless a known size fixes them.
"""

import math

import numpy as np

__all__ = ["surfaces", "planes", "objects", "slab", "PLANE_TOL", "LEVEL_DEG"]

#: a point is on a plane within PLANE_TOL[0] + PLANE_TOL[1] * its depth (m)
PLANE_TOL = (0.01, 0.01)
#: ... and its normal within this many degrees of the plane's
NORMAL_DEG = 20.0
#: a plane normal within this of `up` is level, within this of horizontal is vertical
LEVEL_DEG = 15.0
#: a plane must hold at least this share of the valid (non-excluded) samples, an object OBJECT_MIN_SHARE; smaller
#: pieces are DROPPED (counted in got["dropped"], not described). 1.5 % for objects lost a whole person (1.2 % of a
#: 832 x 1216 frame at 3.8 m) in the synthetic room; 0.5 % keeps it.
MIN_SHARE = 0.015
OBJECT_MIN_SHARE = 0.005
MAX_PLANES = 8
RANSAC_ITERS = 300
#: objects: samples farther than this quantile of depth x FAR_FACTOR are background; a depth jump splits
FAR_QUANTILE, FAR_FACTOR = 0.5, 1.6
JUMP = 0.04          # x depth
STEP = 4             # sample every STEP pixels
NORMAL_WINDOW = 2    # normals from a (2r+1)^2-sample smoothed map


def _box_smooth(P, r):
    """Mean of the finite points in a (2r+1)^2 window (NaN where the window has none)."""
    ok = np.all(np.isfinite(P), axis=-1)
    X = np.where(ok[..., None], P, 0.0)
    c = ok.astype(float)

    def box(A):
        A = np.pad(A, [(r + 1, r)] + [(r + 1, r)] + [(0, 0)] * (A.ndim - 2))
        S = A.cumsum(0).cumsum(1)
        return S[2 * r + 1:, 2 * r + 1:] - S[:-2 * r - 1, 2 * r + 1:] - S[2 * r + 1:, :-2 * r - 1] + S[:-2 * r - 1, :-2 * r - 1]
    n = box(c[..., None])[..., 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = box(X) / n[..., None]
    out[n < 1] = np.nan
    return out


def _normals(P, r=NORMAL_WINDOW):
    """Per-sample normals of the point map, from a box-smoothed copy (window 2r+1 samples) by central differences
    r samples apart: per-pixel depth noise of ~1 % otherwise turns adjacent-sample normals random. Camera
    frame, unit, facing the camera, NaN where undefined."""
    S = _box_smooth(P, r) if r > 0 else P
    k = max(1, r)
    dx = np.full_like(P, np.nan)
    dy = np.full_like(P, np.nan)
    dx[:, k:-k] = S[:, 2 * k:] - S[:, :-2 * k]
    dy[k:-k] = S[2 * k:] - S[:-2 * k]
    P = S
    n = np.cross(dx, dy)
    L = np.linalg.norm(n, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        n = n / L
    # face the camera
    flip = np.sum(n * P, axis=-1) > 0
    n[flip] *= -1
    return n


def _components(mask, link=None):
    """4-connected components of a boolean grid; `link(a, b)` (flat indices) may veto a join."""
    H, W = mask.shape
    lab = -np.ones((H, W), dtype=np.int64)
    parent = np.arange(H * W)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    idx = np.arange(H * W).reshape(H, W)
    pairs = []
    a, b = idx[:, :-1][mask[:, :-1] & mask[:, 1:]], idx[:, 1:][mask[:, :-1] & mask[:, 1:]]
    pairs.append((a, b))
    a, b = idx[:-1][mask[:-1] & mask[1:]], idx[1:][mask[:-1] & mask[1:]]
    pairs.append((a, b))
    for a, b in pairs:
        if link is not None and len(a):
            keep = link(a, b)
            a, b = a[keep], b[keep]
        for x, y in zip(a.tolist(), b.tolist()):
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[ry] = rx
    roots = np.array([find(i) for i in range(H * W)])
    flat = lab.reshape(-1)
    m = mask.reshape(-1)
    uniq, inv = np.unique(roots[m], return_inverse=True)
    flat[m] = inv
    return flat.reshape(H, W), len(uniq)


def _fit_plane(X):
    c = X.mean(axis=0)
    _, _, vt = np.linalg.svd(X - c, full_matrices=False)
    n = vt[2]
    if n @ c > 0:
        n = -n
    return c, n / np.linalg.norm(n)


def planes(P, ok, N=None, up=(0.0, -1.0, 0.0), seed=0, max_planes=MAX_PLANES, min_share=MIN_SHARE):
    """Sequential RANSAC planes over the valid samples `ok` of a (sub-sampled) point map P. -> (planes, label)."""
    rng = np.random.default_rng(seed)
    N = _normals(P) if N is None else N
    up = np.asarray(up, dtype=float)
    up = up / np.linalg.norm(up)
    free = ok & np.all(np.isfinite(N), axis=-1)
    total = int(free.sum())
    label = -np.ones(P.shape[:2], dtype=np.int64)
    out = []
    cos_n = math.cos(math.radians(NORMAL_DEG))
    for k in range(max_planes):
        ys, xs = np.nonzero(free)
        if len(ys) < max(30, min_share * total):
            break
        X = P[ys, xs]
        Nx = N[ys, xs]
        tol = PLANE_TOL[0] + PLANE_TOL[1] * X[:, 2]
        best, best_in = None, None
        for _ in range(RANSAC_ITERS):
            i = rng.integers(len(X))
            c, n = X[i], Nx[i]           # a point and its own normal: one sample is a plane hypothesis
            d = np.abs((X - c) @ n)
            inl = (d < tol) & (np.abs(Nx @ n) > cos_n)
            if best_in is None or inl.sum() > best_in.sum():
                best, best_in = (c, n), inl
        c, n = _fit_plane(X[best_in])
        d = np.abs((X - c) @ n)
        inl = (d < tol) & (np.abs(Nx @ n) > cos_n)
        grid = np.zeros_like(free)
        grid[ys[inl], xs[inl]] = True
        comp, nc = _components(grid)
        if nc == 0:
            break
        sizes = np.bincount(comp[comp >= 0].ravel(), minlength=nc)
        big = int(np.argmax(sizes))
        piece = comp == big
        if piece.sum() < min_share * total:
            free &= ~grid           # too small to keep: do not try these samples again
            continue
        Xp = P[piece]
        c, n = _fit_plane(Xp)
        res = (Xp - c) @ n
        ang_up = math.degrees(math.acos(min(1.0, abs(float(n @ up)))))
        kind = "level" if ang_up <= LEVEL_DEG else "vertical" if ang_up >= 90.0 - LEVEL_DEG else "slanted"
        # extent: the piece in the plane's own 2D frame
        e1 = np.cross(n, up if ang_up > 5 else np.array([1.0, 0.0, 0.0]))
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        uv = np.stack([(Xp - c) @ e1, (Xp - c) @ e2], axis=1)
        lo, hi = uv.min(axis=0), uv.max(axis=0)
        # structure (floor, wall, a counter running out of frame) reaches the picture's border; a plane that
        # does not is the face of an object (a box's top or front) and is handed to objects()
        py, px = np.nonzero(piece)
        Hh, Ww = piece.shape
        mg = 2 * max(1, NORMAL_WINDOW) + 1     # the normals are undefined this close to the edge
        border = bool(py.min() <= mg or px.min() <= mg or py.max() >= Hh - 1 - mg or px.max() >= Ww - 1 - mg)
        out.append({"id": len(out), "kind": kind, "structure": border, "point": c.tolist(), "normal": n.tolist(),
                    "tilt_from_up_deg": round(ang_up, 2), "share": round(float(piece.sum()) / total, 4),
                    "rms_m": round(float(np.sqrt(np.mean(res ** 2))), 4), "extent_m": (hi - lo).round(3).tolist(),
                    "samples": int(piece.sum())})
        label[piece] = len(out) - 1
        free &= ~piece
    return out, label


def objects(P, ok, label, up=(0.0, -1.0, 0.0), min_share=OBJECT_MIN_SHARE, plist=None):
    """What stands off the planes and is not far background, split at depth jumps, as oriented boxes."""
    z = P[..., 2]
    valid = ok & np.isfinite(z)
    if not valid.any():
        return [], label
    far = float(np.quantile(z[valid], FAR_QUANTILE)) * FAR_FACTOR
    face = np.zeros_like(valid)
    near_structure = np.zeros_like(valid)
    for p in plist or []:
        if not p["structure"]:
            face |= label == p["id"]
        else:
            # the seams between structural planes (where the normals are undefined) belong to the structure
            d = np.abs((P - np.asarray(p["point"])) @ np.asarray(p["normal"]))
            with np.errstate(invalid="ignore"):
                near_structure |= d < 2 * (PLANE_TOL[0] + PLANE_TOL[1] * z)
    cand = valid & ((label < 0) | face) & ~(near_structure & ~face) & (z < far)
    zf = z.reshape(-1)

    def link(a, b):
        return np.abs(zf[a] - zf[b]) < JUMP * np.minimum(zf[a], zf[b])
    lab0 = label.copy()
    comp, nc = _components(cand, link)
    total = int(valid.sum())
    up = np.asarray(up, dtype=float)
    up = up / np.linalg.norm(up)
    out = []
    objects.dropped = {"pieces": 0, "samples": 0}
    for j in range(nc):
        m = comp == j
        if m.sum() < min_share * total:
            objects.dropped["pieces"] += 1
            objects.dropped["samples"] += int(m.sum())
            continue
        X = P[m]
        # robust: drop the 2 % tails per axis (flying pixels at silhouettes)
        lo_q, hi_q = np.quantile(X, 0.02, axis=0), np.quantile(X, 0.98, axis=0)
        X = X[np.all((X >= lo_q) & (X <= hi_q), axis=1)]
        if len(X) < 10:
            continue
        # a frame with up as an axis; yaw from PCA of the footprint
        a = np.cross(up, [0.0, 0.0, 1.0])
        if np.linalg.norm(a) < 1e-6:
            a = np.cross(up, [1.0, 0.0, 0.0])
        a /= np.linalg.norm(a)
        b = np.cross(a, up)
        F2 = np.stack([X @ a, X @ b], axis=1)
        F2c = F2 - F2.mean(axis=0)
        w, v = np.linalg.eigh(F2c.T @ F2c)
        ax1 = v[0, 1] * a + v[1, 1] * b
        ax1 /= np.linalg.norm(ax1)
        ax2 = np.cross(up, ax1)
        A = np.stack([ax1, up, ax2])
        Q = X @ A.T
        lo, hi = Q.min(axis=0), Q.max(axis=0)
        centre = ((lo + hi) / 2) @ A
        out.append({"id": len(out), "samples": int(m.sum()), "share": round(float(m.sum()) / total, 4),
                    "box": {"centre": centre.round(4).tolist(), "axes": A.round(6).tolist(),
                            "size": (hi - lo).round(3).tolist()},
                    "depth_m": [round(float(np.quantile(X[:, 2], 0.05)), 3), round(float(np.quantile(X[:, 2], 0.95)), 3)],
                    "mask": m})
        label[m] = 100 + len(out) - 1
        out[-1]["faces"] = sorted({int(p["id"]) for p in (plist or []) if not p["structure"] and bool(np.any(m & (lab0 == p["id"])))})
    return out, label


def surfaces(points, exclude=None, up=None, step=STEP, seed=0):
    """Planes and objects of a point map (camera frame, y down). exclude: (H, W) bool (e.g. the people) or
    None. up: the ground's normal in the camera frame (scene_camera's ground "normal"), default (0, -1, 0)."""
    P = np.asarray(points, dtype=float)
    if P.ndim != 3 or P.shape[2] != 3:
        raise ValueError(f"surfaces: points must be (H, W, 3), got {P.shape}")
    Ps = P[::step, ::step]
    ok = np.all(np.isfinite(Ps), axis=-1) & (Ps[..., 2] > 0)
    if exclude is not None:
        ok &= ~np.asarray(exclude, dtype=bool)[::step, ::step]
    upv = (0.0, -1.0, 0.0) if up is None else up
    pl, label = planes(Ps, ok, up=upv, seed=seed)
    ob, label = objects(Ps, ok, label, up=upv, plist=pl)
    for o in ob:
        o["mask_step"] = step
    return {"planes": pl, "objects": ob, "label": label, "step": step, "up": list(map(float, upv)),
            "valid_samples": int(ok.sum()), "dropped": dict(objects.dropped)}


def _depinch(C):
    """Drop cells until no grid vertex is a pinch (two cells meeting only at that corner)."""
    C = C.copy()
    while True:
        a, b, c, d = C[:-1, :-1], C[:-1, 1:], C[1:, :-1], C[1:, 1:]
        p1 = a & d & ~b & ~c
        p2 = b & c & ~a & ~d
        if not (p1.any() or p2.any()):
            return C
        ys, xs = np.nonzero(p1)
        C[ys + 1, xs + 1] = False
        ys, xs = np.nonzero(p2)
        C[ys + 1, xs] = False


def slab(points, mask, step=1, depth_back=None, jump=JUMP, largest=True):
    """A closed mesh of one object: its seen relief (the point map over `mask`, one quad per grid cell whose four
    corners are in the mask and whose depth range is under `jump` x depth; cells meeting only at a corner thinned
    until none do), a copy pushed back along each line of sight to `depth_back` (default: the object's 98th depth
    percentile + its seen thickness, at least 5 cm), and side walls along every boundary edge: closed and
    two-manifold by construction. largest=True keeps the largest connected piece (noise splits off crumbs).
    mask must be at the resolution of points[::step, ::step]. -> (V (n, 3) camera frame, F (m, 3))."""
    P = np.asarray(points, dtype=float)[::step, ::step]
    m = np.asarray(mask, dtype=bool) & np.all(np.isfinite(P), axis=-1) & (P[..., 2] > 0)
    H, W = m.shape
    z = np.where(m, P[..., 2], np.nan)
    corners = np.stack([z[:-1, :-1], z[:-1, 1:], z[1:, :-1], z[1:, 1:]])
    with np.errstate(invalid="ignore"):
        C = np.all(np.isfinite(corners), axis=0) & (
            (np.nanmax(corners, axis=0) - np.nanmin(corners, axis=0)) < jump * np.nanmin(corners, axis=0))
    C = _depinch(C)
    if largest and C.any():
        comp, nc = _components(C)
        if nc > 1:
            C = comp == int(np.argmax(np.bincount(comp[comp >= 0].ravel())))
    used = np.zeros((H, W), dtype=bool)
    used[:-1, :-1] |= C
    used[:-1, 1:] |= C
    used[1:, :-1] |= C
    used[1:, 1:] |= C
    idx = -np.ones((H, W), dtype=np.int64)
    ys, xs = np.nonzero(used)
    idx[ys, xs] = np.arange(len(ys))
    Vf = P[ys, xs]
    n = len(Vf)
    if n == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    if depth_back is None:
        z0, z1 = np.quantile(Vf[:, 2], [0.02, 0.98])
        depth_back = float(z1 + max(0.05, z1 - z0))
    Vb = Vf * (np.maximum(depth_back, Vf[:, 2] + 0.01) / Vf[:, 2])[:, None]
    cy, cx = np.nonzero(C)
    a, b, c, d = idx[cy, cx], idx[cy, cx + 1], idx[cy + 1, cx], idx[cy + 1, cx + 1]
    Ff = np.concatenate([np.stack([a, c, b], axis=1), np.stack([b, c, d], axis=1)])
    # face the camera (eye at the origin)
    t = Ff[0]
    nn = np.cross(Vf[t[1]] - Vf[t[0]], Vf[t[2]] - Vf[t[0]])
    if nn @ Vf[t[0]] > 0:
        Ff = Ff[:, ::-1]
    Fb = Ff[:, ::-1] + n
    E = np.concatenate([Ff[:, [0, 1]], Ff[:, [1, 2]], Ff[:, [2, 0]]])
    key = np.sort(E, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    bnd = E[cnt[inv.ravel()] == 1]
    a, b = bnd[:, 0], bnd[:, 1]
    S1 = np.stack([b, a, a + n], axis=1)
    S2 = np.stack([b, a + n, b + n], axis=1)
    return np.concatenate([Vf, Vb]), np.concatenate([Ff, Fb, S1, S2])
