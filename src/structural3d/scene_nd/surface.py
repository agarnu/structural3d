"""scene_nd.surface: the seam between structure and texture.

A texture lives on a surface in its own coordinates (u, v). A picture lives in pixels. Everything a
texture module needs from the geometry is the map between the two and its local linear part:

    x = view(pose(chart(u, v)))                      texture point -> picture point
    J = d(x, y) / d(u, v)                            the 2 x 2 Jacobian of that map, per point

With f the texture in (u, v) and g the picture, g(x) = f(uv(x)). Locally uv(x) is linear with matrix
J^-1, so a texture frequency w (cycles per (u, v) unit) is seen in the picture at

    w_picture = J^-T w          (cycles per pixel)

which is the Fourier affine theorem applied point by point. Turn the object and J changes, so the
texture's whole transform-domain description moves with it: that is the composition a texture
module needs, and it is the only thing it needs to know about the scene. Going the other way,
rectify() samples a picture at x(u, v) over a (u, v) grid, which is the texture decoded to a flat
plane, ready to be analysed there. The same J says where that is trustworthy:

    det, sv         orientation and the two local stretch factors (sv[0] >= sv[1])
    nyquist         0.5 * sv[1]: the finest texture frequency (cycles per (u, v) unit) the pixel
                    grid can carry at that point in its worst direction; anything finer aliases
    radius_px       how far from the point, in pixels, the linear model puts a texture point within
                    `tol` pixels of where it really is (J changes across a curved lens or a slanted
                    plane; this is the second-order bound). It is a bound on POSITION, measured in
                    the direction the surface is most compressed, so it is conservative for a
                    frequency read off a window: measured with tol = 0.5, a 96-pixel
                    window read the predicted frequency to 0.7 % wherever radius_px was at least
                    a quarter of the window's half-size, and to 3 % at half of that.

surface_map() returns all of it for a set of (u, v) points, through any camera-like view, including
one group of a composite, where the Jacobian is that group's own camera's: one J per viewpoint.

This module builds no texture, analyses none, and knows no texture format. That is a separate module.
"""

import numpy as np

from .camera import Camera

__all__ = ["Chart", "plane_chart", "ellipsoid_chart", "surface_map", "image_frequency", "rectify",
           "uv_of_pixels"]


class Chart:
    """(u, v) -> a point of the shape's own frame, with its derivative.
        point(uv)  (..., 2) -> (..., n)
        deriv(uv)  (..., 2) -> (..., n, 2): columns d point / d u and d point / d v
    `kind` and its parameters let uv_of_pixels() invert the chart exactly ("plane", "ellipsoid")."""

    def __init__(self, point, deriv, id=None, kind=None, **params):
        self.point, self.deriv, self.id, self.kind, self.params = point, deriv, id, kind, params


def plane_chart(origin, eu, ev, id="plane"):
    """The flat chart X = origin + u * eu + v * ev. eu and ev need not be unit or perpendicular:
    their lengths are the texture's scale on the surface."""
    origin = np.asarray(origin, dtype=float)
    eu = np.asarray(eu, dtype=float)
    ev = np.asarray(ev, dtype=float)
    E = np.stack([eu, ev], axis=-1)                     # (n, 2)

    def point(uv):
        uv = np.asarray(uv, dtype=float)
        return origin + uv @ E.T

    def deriv(uv):
        uv = np.asarray(uv, dtype=float)
        return np.broadcast_to(E, uv.shape[:-1] + E.shape).copy()

    return Chart(point, deriv, id=id, kind="plane", origin=origin, eu=eu, ev=ev)


def ellipsoid_chart(radii, centre=None, id="lonlat"):
    """3D: u = longitude about the y axis (0 at +z, growing toward +x), v = latitude (0 on the
    equator, +pi/2 at +y), both in radians. Singular at the two poles."""
    r = np.asarray(radii, dtype=float)
    if r.shape != (3,):
        raise ValueError("the lonlat chart is for a 3D ellipsoid")
    c0 = np.zeros(3) if centre is None else np.asarray(centre, dtype=float)

    def point(uv):
        uv = np.asarray(uv, dtype=float)
        u, v = uv[..., 0], uv[..., 1]
        return c0 + np.stack([r[0] * np.cos(v) * np.sin(u), r[1] * np.sin(v), r[2] * np.cos(v) * np.cos(u)], axis=-1)

    def deriv(uv):
        uv = np.asarray(uv, dtype=float)
        u, v = uv[..., 0], uv[..., 1]
        du = np.stack([r[0] * np.cos(v) * np.cos(u), np.zeros_like(u), -r[2] * np.cos(v) * np.sin(u)], axis=-1)
        dv = np.stack([-r[0] * np.sin(v) * np.sin(u), r[1] * np.cos(v), -r[2] * np.sin(v) * np.cos(u)], axis=-1)
        return np.stack([du, dv], axis=-1)

    return Chart(point, deriv, id=id, kind="ellipsoid", radii=r, centre=c0)


def _view_parts(view, group):
    """(view fn, jacobian fn, depth-carrying) for a camera-like object or one group of a composite."""
    if hasattr(view, "group") and hasattr(view, "master"):        # a Composite
        return (lambda X: view.view(X, group)), (lambda X: view.jacobian(X, group)), view.label(group)
    return view.view, view.jacobian, getattr(view, "id", None)


def surface_map(view, chart, uv, T=None, group=None, tol=0.5, h=None):
    """The picture of a textured surface, point by point.

    view   a Camera, a Chain or a Composite (then `group` says which of its groups the surface is in)
    chart  a Chart: (u, v) -> the shape's own frame
    uv     (..., 2) texture points
    T      the shape's pose, an (n+1) x (n+1) transform (default: none)
    tol    the error, in pixels, the validity radius is computed for

    Returns a dict of arrays over uv's leading shape:
        uv, world (..., n), px (..., 2), depth, valid, inside
        J        (..., 2, 2)  d(px) / d(uv)
        J_inv    (..., 2, 2)  d(uv) / d(px); NaN where J is singular (the surface seen edge-on)
        det      det J: its sign flips where the surface is seen from behind (mirrored texture)
        sv       (..., 2) singular values of J, largest first: picture units per (u, v) unit
        nyquist  0.5 * sv[..., 1]: the finest texture frequency the pixels can carry there
        radius_uv, radius_px   how far the linear model holds to within `tol` pixels
        camera   the id of the camera whose Jacobian this is
    px must be 2-dimensional: the view has to end in a 2D picture."""
    uv = np.asarray(uv, dtype=float)
    if uv.shape[-1] != 2:
        raise ValueError("uv must have shape (..., 2)")
    if view.dim_out != 2:
        raise ValueError(f"surface_map() needs a view that ends in a 2D picture; this one ends in {view.dim_out}D")
    vfn, jfn, cam_id = _view_parts(view, group)
    T = np.eye(view.dim + 1) if T is None else np.asarray(T, dtype=float)
    A, t = T[:-1, :-1], T[:-1, -1]

    def world_of(q):
        return chart.point(q) @ A.T + t

    X = world_of(uv)
    v = vfn(X)
    Jc = jfn(X)                                           # (..., 2, n)
    D = np.einsum("ij,...jk->...ik", A, chart.deriv(uv))  # (..., n, 2): d world / d uv
    J = Jc @ D
    det = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.empty_like(J)
        inv[..., 0, 0], inv[..., 0, 1] = J[..., 1, 1] / det, -J[..., 0, 1] / det
        inv[..., 1, 0], inv[..., 1, 1] = -J[..., 1, 0] / det, J[..., 0, 0] / det
        inv = np.where((np.abs(det) > 0)[..., None, None], inv, np.nan)
    # singular values of a 2 x 2 in closed form (stable, vectorised)
    a2 = (J ** 2).sum(axis=(-1, -2))
    disc = np.sqrt(np.maximum(a2 * a2 - 4.0 * det * det, 0.0))
    s1 = np.sqrt(np.maximum((a2 + disc) / 2.0, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        s2 = np.where(s1 > 0, np.abs(det) / s1, 0.0)
    sv = np.stack([s1, s2], axis=-1)
    # second order: how fast J changes, by central differences of J in u and in v
    if h is None:
        with np.errstate(invalid="ignore", divide="ignore"):
            typical = np.nanmedian(np.where(s1 > 0, 1.0 / s1, np.nan)) if np.any(s1 > 0) else 1.0
        h = float(typical) if np.isfinite(typical) and typical > 0 else 1.0     # about one pixel, in uv units

    def J_at(q):
        Xq = world_of(q)
        return jfn(Xq) @ np.einsum("ij,...jk->...ik", A, chart.deriv(q))

    du, dv = np.array([h, 0.0]), np.array([0.0, h])
    Hu = (J_at(uv + du) - J_at(uv - du)) / (2.0 * h)
    Hv = (J_at(uv + dv) - J_at(uv - dv)) / (2.0 * h)
    with np.errstate(invalid="ignore", divide="ignore"):
        hess = np.sqrt((Hu ** 2).sum(axis=(-1, -2)) + (Hv ** 2).sum(axis=(-1, -2)))
        radius_uv = np.where(hess > 0, np.sqrt(2.0 * tol / hess), np.inf)
        radius_px = radius_uv * s2
    return {"uv": uv, "world": X, "px": v["px"], "depth": v["depth"], "valid": v["valid"], "inside": v["inside"],
            "J": J, "J_inv": inv, "det": det, "sv": sv, "nyquist": 0.5 * s2, "radius_uv": radius_uv,
            "radius_px": radius_px, "camera": cam_id, "tol": tol}


def image_frequency(sm, w_tex):
    """The picture frequency (cycles per pixel, (..., 2)) at which a texture frequency w_tex (cycles
    per (u, v) unit) is seen at each point of a surface map: J^-T w."""
    w = np.asarray(w_tex, dtype=float)
    return np.einsum("...ji,j->...i", sm["J_inv"], w) if w.ndim == 1 else np.einsum("...ji,...j->...i", sm["J_inv"], w)


def rectify(image, view, chart, uv_grid, T=None, group=None, fill=np.nan):
    """A picture decoded to the surface's flat (u, v) plane: `image` (H, W) or (H, W, C), with pixel
    (x, y) at image[y, x], sampled bilinearly at the picture point of every (u, v) of `uv_grid`
    (..., 2). Returns (flat, sm): the samples and the surface map they were taken with (so the
    caller has `inside`, the Jacobian and the Nyquist limit of every sample). A sample whose
    picture point is not in the image is `fill`."""
    image = np.asarray(image, dtype=float)
    sm = surface_map(view, chart, uv_grid, T=T, group=group)
    px = sm["px"]
    Hh, Ww = image.shape[0], image.shape[1]
    x, y = px[..., 0], px[..., 1]
    with np.errstate(invalid="ignore"):
        ok = sm["valid"] & (x >= 0) & (x <= Ww - 1) & (y >= 0) & (y <= Hh - 1)
    xs, ys = np.where(ok, x, 0.0), np.where(ok, y, 0.0)
    x0 = np.clip(np.floor(xs).astype(int), 0, Ww - 2)
    y0 = np.clip(np.floor(ys).astype(int), 0, Hh - 2)
    fx, fy = xs - x0, ys - y0
    if image.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]
    out = (image[y0, x0] * (1 - fx) * (1 - fy) + image[y0, x0 + 1] * fx * (1 - fy)
           + image[y0 + 1, x0] * (1 - fx) * fy + image[y0 + 1, x0 + 1] * fx * fy)
    mask = ok if image.ndim == 2 else ok[..., None]
    return np.where(mask, out, fill), sm


def uv_of_pixels(cam, chart, px, T=None):
    """The inverse map, picture -> texture, for one central or parallel 3D Camera and a plane or
    ellipsoid chart: for each picture point the (u, v) where its line of sight first meets the
    surface, shape (..., 2), NaN where it misses. (A composite or a chain has no single line of
    sight per pixel; use rectify(), which needs only the forward map.)"""
    if not isinstance(cam, Camera) or cam.dim != 3:
        raise ValueError("uv_of_pixels() needs one 3D Camera")
    px = np.asarray(px, dtype=float)
    T = np.eye(4) if T is None else np.asarray(T, dtype=float)
    A, t = T[:-1, :-1], T[:-1, -1]
    Ai = np.linalg.inv(A)
    o, d = cam.unproject(px)
    o_l, d_l = (o - t) @ Ai.T, d @ Ai.T                     # the ray in the shape's own frame
    if chart.kind == "plane":
        p0, eu, ev = chart.params["origin"], chart.params["eu"], chart.params["ev"]
        nrm = np.cross(eu, ev)
        den = d_l @ nrm
        with np.errstate(divide="ignore", invalid="ignore"):
            s = ((p0 - o_l) @ nrm) / den
            hit = o_l + s[..., None] * d_l - p0
            E = np.stack([eu, ev], axis=-1)
            uv = hit @ np.linalg.pinv(E).T
            ok = (np.abs(den) > 1e-15) & (s > 0 if cam.central else np.ones_like(s, dtype=bool))
        return np.where(ok[..., None], uv, np.nan)
    if chart.kind == "ellipsoid":
        r, c0 = chart.params["radii"], chart.params["centre"]
        oo, dd = (o_l - c0) / r, d_l / r
        a = (dd * dd).sum(-1)
        b = 2.0 * (oo * dd).sum(-1)
        c = (oo * oo).sum(-1) - 1.0
        disc = b * b - 4.0 * a * c
        with np.errstate(invalid="ignore", divide="ignore"):
            s = (-b - np.sqrt(disc)) / (2.0 * a)
            P = oo + s[..., None] * dd
            uv = np.stack([np.arctan2(P[..., 0], P[..., 2]), np.arcsin(np.clip(P[..., 1], -1.0, 1.0))], axis=-1)
            ok = (disc >= 0) & ((s > 0) if cam.central else np.ones_like(s, dtype=bool))
        return np.where(ok[..., None], uv, np.nan)
    raise ValueError(f"uv_of_pixels() can invert a plane or an ellipsoid chart, not {chart.kind!r}")
