"""scene_nd.composite: several viewpoints in one picture.

Two ways of putting more than one camera into a picture, both from the multi-perspective rendering
literature and both built here from scratch on the camera abstraction (camera.py):

Composite: thing by thing (Agrawala, Zorin & Munzner, "Artistic Multiprojection Rendering",
    Eurographics Rendering Workshop 2000). Each GROUP of things is drawn through its own local camera;
    one MASTER camera decides what is in front of what. Their paper also gives the constraints that
    make this usable, and this module implements them as picture-space placements:
      anchor "master"  the fixed-position constraint: the group's anchor point stays where the master
                       puts it on the page, so changing a group's camera changes its perspective
                       and not its place;
      size "master"    the object-size constraint: the group keeps the picture size the master would
                       give it, however near its own camera stands (a per-thing dolly zoom);
      camera "direct"  the direct-orientation constraint: the master turned to look straight at the
                       group, which removes the wide-angle stretch of things far from the centre
                       (what painters do when they draw every sphere round).
    This is how a picture holds "two independent viewpoints": a figure seen from below in a room
    seen from above, each correct in itself.

Regions: area by area (Agarwala et al., "Photographing long scenes with multi-viewpoint
    panoramas", SIGGRAPH 2006: a camera label per pixel). Each camera owns a convex polygon of the
    page and draws the whole scene inside it and nowhere else. The seam is the polygons' edges. This
    is the split view (the four-eyed fish, a joiner photograph): a thing that crosses a seam is
    drawn in two perspectives, and a thing may appear in both regions or in neither.

A Composite answers the same calls as a Camera, with one more argument: the group. Its depth is
always the MASTER's; its Jacobian is the group's own camera's (times the size factor): in a
composite there is one Jacobian per viewpoint, never a blend.
"""

import numpy as np

from . import transform as tf
from .camera import Camera, Chain, polylines

__all__ = ["Composite", "Regions", "direct_camera", "magnification", "in_convex", "clip_polyline_convex"]


def magnification(cam, X):
    """How large a small ball at X is drawn: the geometric mean of the singular values of the
    camera's Jacobian there (picture units per world unit, across the line of sight)."""
    J = np.asarray(cam.jacobian(np.asarray(X, dtype=float)))
    s = np.linalg.svd(J, compute_uv=False)
    k = J.shape[-2]
    return float(np.prod(s[..., :k]) ** (1.0 / k))


def direct_camera(master, at, id=None):
    """The master camera turned, by the smallest turn, to look straight at the world point `at`:
    same eye, same lens, same scale. Needs a single central Camera (a chain or a parallel view has
    no one eye to turn)."""
    if not isinstance(master, Camera) or not master.central:
        raise ValueError('a "direct" camera needs the master to be one central camera (not a chain, not orthographic)')
    Y = master.to_camera(np.asarray(at, dtype=float))
    if np.linalg.norm(Y) == 0:
        raise ValueError("the anchor is at the master's eye: there is no direction to turn to")
    n = master.dim
    Q = tf.rot_between(Y, np.eye(n)[-1])
    return master.with_(R=Q @ master.R, id=id if id is not None else f"{master.id}>direct")


class Composite:
    """master: the camera that orders depth and, for anchored groups, places them.
    groups: {name: {"camera": camera-like | "direct" | None (the master), "at": world point,
                    "anchor": "master" | "none", "size": "own" | "master"}}.
    A group name that was never given (and None) is drawn through the master, as it is."""

    def __init__(self, master, groups=None, id=None):
        self.master = master
        self.id = id
        self._groups = {}
        for name, g in (groups or {}).items():
            self.add(name, **g)

    def add(self, name, camera=None, at=None, anchor="master", size="own"):
        if anchor not in ("master", "none"):
            raise ValueError(f"group {name!r}: anchor must be 'master' or 'none', got {anchor!r}")
        if size not in ("own", "master"):
            raise ValueError(f"group {name!r}: size must be 'own' or 'master', got {size!r}")
        needs_at = anchor == "master" or size == "master" or (isinstance(camera, str) and camera == "direct")
        if needs_at and at is None:
            raise ValueError(f"group {name!r} needs its anchor point `at` (for anchor 'master', size 'master' or a direct camera)")
        at = None if at is None else np.asarray(at, dtype=float)
        if isinstance(camera, str):
            if camera != "direct":
                raise ValueError(f"group {name!r}: camera must be a camera, None or 'direct', got {camera!r}")
            if anchor != "master":
                raise ValueError(f"group {name!r}: a direct camera centres its group, so it needs anchor 'master'")
            cam = direct_camera(self.master, at)
        elif camera is None:
            cam = self.master
        else:
            cam = camera
        if cam.dim != self.master.dim or cam.dim_out != self.master.dim_out:
            raise ValueError(f"group {name!r}: its camera maps {cam.dim}-space to a {cam.dim_out}-dimensional picture, "
                             f"the master {self.master.dim} to {self.master.dim_out}")
        scale, shift = 1.0, np.zeros(self.master.dim_out)
        if cam is not self.master:
            a_local = cam.project(at) if at is not None else None
            if anchor == "master" or size == "master":
                # both constraints are measured AT the anchor point, so both cameras must show it
                a_master = self.master.project(at)
                if not (np.all(np.isfinite(a_master)) and np.all(np.isfinite(a_local))):
                    raise ValueError(f"group {name!r}: its anchor point is not visible to "
                                     f"{'the master' if not np.all(np.isfinite(a_master)) else 'its own camera'}, "
                                     f"so it cannot be {'anchored' if anchor == 'master' else 'sized'} there; "
                                     f"move the camera or give another `at`")
            if size == "master":
                scale = magnification(self.master, at) / magnification(cam, at)
            if anchor == "master":
                shift = a_master - scale * a_local           # q = scale * q_local + shift keeps the anchor
            elif size == "master":
                shift = a_local - scale * a_local            # scale about the group's own anchor image
        self._groups[name] = {"camera": cam, "at": at, "anchor": anchor, "size": size, "scale": float(scale),
                              "shift": shift}

    # ----- facts -----

    @property
    def dim(self):
        return self.master.dim

    @property
    def dim_out(self):
        return self.master.dim_out

    @property
    def size(self):
        return self.master.size

    @property
    def groups(self):
        return list(self._groups)

    def group(self, name):
        """The placement of a group: its camera, picture scale and shift. An unknown name (or None)
        is the master itself."""
        g = self._groups.get(name)
        if g is None:
            return {"camera": self.master, "at": None, "anchor": "none", "size": "own", "scale": 1.0,
                    "shift": np.zeros(self.master.dim_out)}
        return g

    def camera_of(self, name=None):
        return self.group(name)["camera"]

    def label(self, name=None):
        """The id of the camera that draws this group."""
        return self.camera_of(name).id

    def describe(self):
        return {"id": self.id, "master": self.master.id,
                "groups": {k: {"camera": g["camera"].id, "anchor": g["anchor"], "size": g["size"],
                               "scale": g["scale"], "shift": g["shift"].tolist()} for k, g in self._groups.items()}}

    # ----- the map, per group -----

    def project(self, X, group=None):
        g = self.group(group)
        return g["scale"] * g["camera"].project(X) + g["shift"]

    def depth(self, X, group=None):
        """The MASTER's depth, whatever camera draws the group: one camera decides what hides what."""
        return self.master.depth(X)

    def view(self, X, group=None):
        g = self.group(group)
        v = g["camera"].view(X)
        px = g["scale"] * v["px"] + g["shift"]
        inside = v["valid"]
        if self.size is not None:
            with np.errstate(invalid="ignore"):
                inside = v["valid"] & np.all((px >= 0) & (px <= np.asarray(self.size)), axis=-1)
        return {"px": px, "depth": self.master.depth(X), "local_depth": v["depth"], "valid": v["valid"],
                "inside": inside, "camera": g["camera"].id}

    def jacobian(self, X, group=None):
        g = self.group(group)
        return g["scale"] * g["camera"].jacobian(X)

    def vanishing(self, d, group=None):
        g = self.group(group)
        return g["scale"] * g["camera"].vanishing(d) + g["shift"]

    def polylines(self, A, B, group=None, tol=0.25, **kw):
        return polylines(_Placed(self, group), A, B, tol=tol, **kw)

    def order(self, anchors):
        """Names sorted far to near by the master's depth of each anchor point ({name: world point}):
        the painting order. A point the master cannot see sorts first (it is behind everything)."""
        names = list(anchors)
        if not names:
            return []
        d = np.array([float(self.master.depth(np.asarray(anchors[k], dtype=float))) for k in names])
        v = np.array([bool(self.master.view(np.asarray(anchors[k], dtype=float))["valid"]) for k in names])
        key = np.where(v, d, np.inf)
        return [names[i] for i in np.argsort(-key, kind="stable")]


class _Placed:
    """One group of a composite as a camera-like object (what polylines() needs)."""

    def __init__(self, comp, group):
        self.comp, self.group = comp, group
        self.dim, self.dim_out, self.size, self.id = comp.dim, comp.dim_out, comp.size, comp.label(group)

    def view(self, X):
        return self.comp.view(X, self.group)

    def project(self, X):
        return self.comp.project(X, self.group)


# ---------- regions ----------

def in_convex(poly, P):
    """Which of the points P (..., 2) lie inside (or on the edge of) a convex polygon (m, 2)."""
    poly = np.asarray(poly, dtype=float)
    P = np.asarray(P, dtype=float)
    a, b = poly, np.roll(poly, -1, axis=0)
    e = b - a
    cross = e[:, 0] * (P[..., None, 1] - a[:, 1]) - e[:, 1] * (P[..., None, 0] - a[:, 0])
    with np.errstate(invalid="ignore"):
        return np.all(cross >= -1e-9, axis=-1) | np.all(cross <= 1e-9, axis=-1)


def clip_polyline_convex(poly, pts):
    """The parts of an open polyline (m, 2) that lie inside a convex polygon: a list of (k, 2) arrays,
    cut exactly on the polygon's edges."""
    poly = np.asarray(poly, dtype=float)
    pts = np.asarray(pts, dtype=float)
    if len(pts) < 2:
        return []
    a, b = poly, np.roll(poly, -1, axis=0)
    e = b - a
    area2 = float(np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - poly[:, 1] * np.roll(poly[:, 0], -1)))
    nrm = np.stack([e[:, 1], -e[:, 0]], axis=1) * (1.0 if area2 > 0 else -1.0)      # outward normals
    out, cur = [], []
    for p0, p1 in zip(pts[:-1], pts[1:]):
        d = p1 - p0
        t0, t1 = 0.0, 1.0
        ok = True
        for k in range(len(poly)):
            den = float(nrm[k] @ d)
            num = float(nrm[k] @ (p0 - a[k]))
            if abs(den) < 1e-15:
                if num > 1e-9:
                    ok = False
                    break
                continue
            t = -num / den
            if den > 0:
                t1 = min(t1, t)
            else:
                t0 = max(t0, t)
            if t0 > t1:
                ok = False
                break
        if not ok:
            if len(cur) > 1:
                out.append(np.array(cur))
            cur = []
            continue
        q0, q1 = p0 + t0 * d, p0 + t1 * d
        if cur and np.allclose(cur[-1], q0, atol=1e-9):
            cur.append(q1)
        else:
            if len(cur) > 1:
                out.append(np.array(cur))
            cur = [q0, q1]
        if t1 < 1.0:
            if len(cur) > 1:
                out.append(np.array(cur))
            cur = []
    if len(cur) > 1:
        out.append(np.array(cur))
    return out


class Regions:
    """parts: [(camera-like, convex polygon (m, 2) in picture units), ...]. Every camera must make a
    2D picture of the same world. A point is drawn by each camera whose own polygon its image falls
    in: so it may be drawn once, twice or not at all."""

    def __init__(self, parts, id=None, size=None):
        self.parts = []
        for cam, poly in parts:
            poly = np.asarray(poly, dtype=float)
            if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3:
                raise ValueError("a region is a convex polygon of at least 3 [x, y] points")
            if cam.dim_out != 2:
                raise ValueError(f"a region's camera must make a 2D picture; {cam.id!r} makes a {cam.dim_out}-dimensional one")
            self.parts.append((cam, poly))
        if not self.parts:
            raise ValueError("Regions needs at least one (camera, polygon)")
        dims = {cam.dim for cam, _ in self.parts}
        if len(dims) != 1:
            raise ValueError("the cameras of a regions view must all look at the same space")
        self.id = id
        self._size = size

    @property
    def dim(self):
        return self.parts[0][0].dim

    dim_out = 2

    @property
    def size(self):
        if self._size is not None:
            return self._size
        return self.parts[0][0].size

    def describe(self):
        return {"id": self.id, "regions": [{"camera": c.id, "polygon": p.tolist()} for c, p in self.parts]}

    def views(self, X):
        """One view per region: [{"px", "depth", "valid", "inside", "camera", "region"}], where
        `inside` is: the camera shows the point AND its image is in that camera's polygon."""
        out = []
        for k, (cam, poly) in enumerate(self.parts):
            v = cam.view(X)
            inside = v["valid"] & in_convex(poly, v["px"])
            out.append({"px": v["px"], "depth": v["depth"], "valid": v["valid"], "inside": inside,
                        "camera": cam.id, "region": k})
        return out

    def polylines(self, k, A, B, tol=0.25, **kw):
        """The segments A[i] -> B[i] as region k draws them: its camera's curves, cut to its polygon."""
        cam, poly = self.parts[k]
        pieces, info = polylines(cam, A, B, tol=tol, **kw)
        return [[q for p in seg for q in clip_polyline_convex(poly, p)] for seg in pieces], info

    def seam_mask(self, P):
        """For picture points P (..., 2): the index of the region that owns each (the first whose
        polygon holds it), or -1 where no camera draws."""
        P = np.asarray(P, dtype=float)
        label = np.full(P.shape[:-1], -1, dtype=int)
        for k in reversed(range(len(self.parts))):
            label = np.where(in_convex(self.parts[k][1], P), k, label)
        return label
