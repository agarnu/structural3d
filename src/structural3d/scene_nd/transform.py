"""scene_nd.transform: poses in any dimension (homogeneous transforms, rotations, look-at).

Nothing here knows about 3D in particular. A function that exists only for n = 3 says so in its name
or its first line (rot_axis_angle, rot_euler).

Conventions, shared by the whole package:

  points      float arrays whose LAST axis is the coordinate axis: shape (..., n).
  transform   an (n+1) x (n+1) homogeneous matrix T. For an affine T, apply(T, X) = X @ A.T + t with
              A = T[:n, :n] and t = T[:n, n]. A projective T (last row not [0 .. 0 1]) divides by w.
  compose     compose(A, B, C) = A @ B @ C: the RIGHTMOST is applied first, as in matrix notation.
  rotation    an n x n matrix R with R.T @ R = I and det R = +1.
  plane turn  rot_plane(n, i, j, a) turns axis i TOWARD axis j by the angle a:
              R e_i = cos(a) e_i + sin(a) e_j. In N dimensions a rotation turns a PLANE, not "about an
              axis"; only in 3D does a plane have a single axis perpendicular to it.
  angles      radians, except where an argument is named `degrees` or `*_deg`.
  camera rows look_at() returns R whose ROWS are the camera's axes in world coordinates, in the order
              (right, down, extra axes ..., forward). Forward is always the LAST camera axis.
"""

import numpy as np

__all__ = [
    "identity", "translation", "scaling", "linear", "affine", "similarity", "compose", "inverse",
    "apply", "apply_dir", "dim", "is_rotation", "rot_plane", "rot_planes", "rot_exp", "rot_log",
    "rot_angles", "rot_interp", "rot_between", "rot_axis_angle", "rot_euler", "orthonormalize",
    "random_rotation", "cross_nd", "look_at", "frame", "unit",
]


# ---------- small helpers ----------

def _vec(v, name="vector"):
    a = np.asarray(v, dtype=float)
    if a.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} has a non-finite component: {a.tolist()}")
    return a


def unit(v, name="vector"):
    """v scaled to length 1. Raises on a zero vector rather than return NaN."""
    a = np.asarray(v, dtype=float)
    norm = np.linalg.norm(a, axis=-1, keepdims=True)
    if np.any(norm == 0):
        raise ValueError(f"{name} has zero length, so it has no direction")
    return a / norm


# ---------- homogeneous transforms ----------

def identity(n):
    """The do-nothing transform of n-space."""
    return np.eye(int(n) + 1)


def translation(t):
    t = _vec(t, "translation")
    T = np.eye(len(t) + 1)
    T[:-1, -1] = t
    return T


def scaling(s, n=None):
    """Scale about the origin. `s` is one number (uniform; then give n) or one factor per axis."""
    s = np.asarray(s, dtype=float)
    if s.ndim == 0:
        if n is None:
            raise ValueError("a uniform scale needs the dimension n")
        s = np.full(int(n), float(s))
    if s.ndim != 1:
        raise ValueError(f"scale must be a number or one factor per axis, got shape {s.shape}")
    T = np.eye(len(s) + 1)
    T[:-1, :-1] = np.diag(s)
    return T


def linear(M):
    """An n x n matrix (a rotation, a shear, ...) as an (n+1) x (n+1) transform."""
    M = np.asarray(M, dtype=float)
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError(f"expected a square matrix, got shape {M.shape}")
    T = np.eye(M.shape[0] + 1)
    T[:-1, :-1] = M
    return T


def affine(M, t):
    T = linear(M)
    T[:-1, -1] = _vec(t, "translation")
    return T


def similarity(rotate=None, translate=None, scale=None, n=None):
    """Translate . Rotate . Scale as one transform (so the scale acts first, the translation last).
    Any part may be left out; the dimension is read from whichever part is given, or from n."""
    for part, size in ((rotate, lambda a: np.asarray(a).shape[0]), (translate, lambda a: len(np.asarray(a))),
                       (scale, lambda a: len(np.asarray(a)) if np.ndim(a) == 1 else None)):
        if part is not None and n is None:
            n = size(part)
    if n is None:
        raise ValueError("similarity() cannot tell the dimension: give n, a rotation or a translation")
    T = np.eye(n + 1)
    if scale is not None:
        T = scaling(scale, n) @ T
    if rotate is not None:
        R = np.asarray(rotate, dtype=float)
        if R.shape != (n, n):
            raise ValueError(f"rotation must be {n} x {n}, got {R.shape}")
        T = linear(R) @ T
    if translate is not None:
        t = _vec(translate, "translation")
        if len(t) != n:
            raise ValueError(f"translation must have {n} components, got {len(t)}")
        T = translation(t) @ T
    return T


def compose(*transforms):
    """compose(A, B, C) = A @ B @ C. The rightmost is applied first."""
    if not transforms:
        raise ValueError("compose() needs at least one transform")
    out = np.asarray(transforms[0], dtype=float)
    for T in transforms[1:]:
        T = np.asarray(T, dtype=float)
        if T.shape != out.shape:
            raise ValueError(f"cannot compose transforms of shapes {out.shape} and {T.shape}")
        out = out @ T
    return out


def _is_affine(T):
    return bool(np.all(T[-1, :-1] == 0) and T[-1, -1] == 1)


def inverse(T):
    T = np.asarray(T, dtype=float)
    if _is_affine(T):
        A = T[:-1, :-1]
        Ai = np.linalg.inv(A)
        out = np.eye(T.shape[0])
        out[:-1, :-1] = Ai
        out[:-1, -1] = -Ai @ T[:-1, -1]
        return out
    return np.linalg.inv(T)


def dim(T):
    """The dimension n of the space an (n+1) x (n+1) transform acts on."""
    return np.asarray(T).shape[0] - 1


def apply(T, X):
    """The points X (shape (..., n)) moved by T. A projective T divides by w; a point that lands on
    w = 0 comes back as NaN rather than as a huge number."""
    T = np.asarray(T, dtype=float)
    X = np.asarray(X, dtype=float)
    n = T.shape[0] - 1
    if X.shape[-1] != n:
        raise ValueError(f"the transform acts on {n}-space but the points have {X.shape[-1]} coordinates")
    Y = X @ T[:-1, :-1].T + T[:-1, -1]
    if _is_affine(T):
        return Y
    w = X @ T[-1, :-1] + T[-1, -1]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(w[..., None] != 0, Y / w[..., None], np.nan)


def apply_dir(T, V):
    """Directions V moved by the linear part of T only (a direction has no position)."""
    T = np.asarray(T, dtype=float)
    V = np.asarray(V, dtype=float)
    return V @ T[:-1, :-1].T


# ---------- rotations: SO(n) ----------

def is_rotation(R, tol=1e-9):
    R = np.asarray(R, dtype=float)
    if R.ndim != 2 or R.shape[0] != R.shape[1]:
        return False
    n = R.shape[0]
    return bool(np.abs(R.T @ R - np.eye(n)).max() <= tol and abs(np.linalg.det(R) - 1.0) <= tol)


def rot_plane(n, i, j, angle):
    """The rotation of n-space that turns axis i toward axis j by `angle` (radians) and leaves every
    other axis alone: R e_i = cos e_i + sin e_j, R e_j = -sin e_i + cos e_j."""
    n, i, j = int(n), int(i), int(j)
    if not (0 <= i < n and 0 <= j < n) or i == j:
        raise ValueError(f"a plane of {n}-space needs two different axes in 0..{n - 1}, got {i} and {j}")
    c, s = np.cos(angle), np.sin(angle)
    R = np.eye(n)
    R[i, i] = c
    R[j, j] = c
    R[j, i] = s
    R[i, j] = -s
    return R


def rot_planes(n, planes, degrees=True):
    """A sequence of plane turns [(i, j, angle), ...] as one rotation. The FIRST listed is applied
    first: R = R_last @ ... @ R_first."""
    R = np.eye(int(n))
    for p in planes:
        if len(p) != 3:
            raise ValueError(f"a plane turn is (i, j, angle), got {p!r}")
        i, j, a = p
        R = rot_plane(n, i, j, np.deg2rad(a) if degrees else a) @ R
    return R


def _skew_check(S, tol=1e-9):
    S = np.asarray(S, dtype=float)
    if S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise ValueError(f"a rotation generator is a square matrix, got shape {S.shape}")
    if np.abs(S + S.T).max() > tol * (1.0 + np.abs(S).max()):
        raise ValueError("a rotation generator must be skew-symmetric (S.T == -S)")
    return (S - S.T) / 2.0


def rot_exp(S):
    """exp(S) for a skew-symmetric generator S: a rotation of n-space. S[j, i] = a (and S[i, j] = -a)
    alone gives rot_plane(n, i, j, a). numpy only: 1j * S is Hermitian, so its eigen-decomposition
    gives the exponential exactly, with orthonormality at rounding level in any dimension."""
    S = _skew_check(S)
    w, V = np.linalg.eigh(1j * S)
    return np.real((V * np.exp(-1j * w)) @ V.conj().T)


# planes turned by more than this (cos theta <= -0.5, i.e. 120 degrees) are read from sinh(S), where
# the angle near a half turn is well-conditioned (measured: reading them from cosh(S)
# lost six digits at 179.9 degrees); the others from cosh(S)
_OBTUSE = -0.5
# sinh(S) acting on a direction with less than this is rounding noise: that plane is an exact half turn
_HALF_TURN = 1e-13


def rot_log(R):
    """The principal logarithm of a rotation: the skew-symmetric S with rot_exp(S) == R whose plane
    angles all lie in [0, pi]. It is the generator of the SHORTEST turn from the identity to R.

    At an exact half turn a plane can be turned either way round, so there the result is ONE valid
    generator and not the only one. rot_exp(rot_log(R)) == R holds to rounding everywhere; what is
    ill-conditioned next to a half turn is only the SENSE of that plane's turn."""
    R = np.asarray(R, dtype=float)
    if not is_rotation(R, tol=1e-7):
        raise ValueError("rot_log() needs a rotation matrix (orthonormal, det +1)")
    n = R.shape[0]
    C = (R + R.T) / 2.0          # = cosh(S): symmetric, eigenvalues cos(theta), each plane twice
    K = (R - R.T) / 2.0          # = sinh(S): skew, commutes with C
    c, V = np.linalg.eigh(C)     # ascending
    c = np.clip(c, -1.0, 1.0)
    M = V.T @ K @ V              # block diagonal over the eigenvalue clusters of C
    k = int(np.sum(c <= _OBTUSE))
    while 0 < k < n and c[k] - c[k - 1] < 1e-8:      # never cut through a cluster of equal eigenvalues:
        k += 1                                       # its eigenvectors are only defined as a whole
    reg = np.arange(n) >= k
    # acute planes: S = (theta / sin theta) K on each cluster. theta / sin theta is smooth in cos theta,
    # so weighting entry (k, l) by the mean of the two eigenvalues' factors needs no clustering.
    f = np.ones(n)
    far = reg & (c < 1.0 - 1e-8)
    f[far] = np.arccos(c[far]) / np.sqrt((1.0 - c[far]) * (1.0 + c[far]))
    close = reg & ~far
    f[close] = 1.0 + (1.0 - c[close]) / 3.0
    W = (f[:, None] + f[None, :]) / 2.0
    A = np.where(reg[:, None] & reg[None, :], W * M, 0.0)
    if k:
        # obtuse planes, one at a time. Each is spanned by a direction b1 and its partner b2 = the
        # direction sinh(S) sends b1 to, made exactly perpendicular to everything already taken, so
        # the planes are exactly orthogonal whatever the rounding: the generator built from them is
        # an exact sum of plane turns. Its angle is atan2(sin, cos) read off the two matrices.
        if k % 2:
            raise ValueError("rot_log(): an odd number of obtuse axes; the matrix is not a rotation")
        Mp = M[:k, :k]
        Cp = c[:k]
        _, _, Wt = np.linalg.svd(Mp)                 # candidates, strongest-turned first
        cands = [Wt[i] for i in range(k)] + [np.eye(k)[i] for i in range(k)]
        P = np.zeros((k, k))                         # projector onto the planes taken so far
        Ap = np.zeros((k, k))
        taken = 0
        for w in cands:
            if taken == k:
                break
            b1 = w - P @ w
            if np.linalg.norm(b1) < 0.5:
                continue
            b1 = b1 / np.linalg.norm(b1)
            v = Mp @ b1
            v = v - P @ v
            v = v - (v @ b1) * b1
            if np.linalg.norm(v) >= _HALF_TURN:
                b2 = v / np.linalg.norm(v)
            else:                                    # an exact half turn: any partner is right
                b2 = None
                for w2 in cands:
                    u = w2 - P @ w2
                    u = u - (u @ b1) * b1
                    if np.linalg.norm(u) >= 0.5:
                        b2 = u / np.linalg.norm(u)
                        break
                if b2 is None:
                    raise ValueError("rot_log(): could not pair the half-turn axes")
            b2 = b2 - (b2 @ b1) * b1                  # once more: exact orthogonality is the point
            b2 = b2 / np.linalg.norm(b2)
            s = float(b2 @ Mp @ b1)
            cb = float((b1 * b1) @ Cp + (b2 * b2) @ Cp) / 2.0
            th = np.arctan2(abs(s), cb)
            Ap += (1.0 if s >= 0 else -1.0) * th * (np.outer(b2, b1) - np.outer(b1, b2))
            P += np.outer(b1, b1) + np.outer(b2, b2)
            taken += 2
        if taken != k:
            raise ValueError("rot_log(): could not pair the obtuse axes")
        A[:k, :k] = Ap
    S = V @ A @ V.T
    return (S - S.T) / 2.0


def rot_angles(R):
    """The plane angles of a rotation, largest first: n // 2 values in [0, pi]. Their root sum of
    squares is the geodesic distance from the identity."""
    R = np.asarray(R, dtype=float)
    S = rot_log(R)
    w = np.abs(np.linalg.eigvalsh(1j * S))
    w = np.sort(w)[::-1]
    return w[0:2 * (R.shape[0] // 2):2].copy()


def rot_interp(R0, R1, t):
    """The rotation a fraction t of the way along the shortest turn from R0 (t = 0) to R1 (t = 1)."""
    R0 = np.asarray(R0, dtype=float)
    R1 = np.asarray(R1, dtype=float)
    return R0 @ rot_exp(float(t) * rot_log(R0.T @ R1))


def rot_between(a, b):
    """The smallest rotation of n-space that takes direction a to direction b. It turns only the
    plane the two span. For exactly opposite directions that plane is not determined, and one is
    chosen (through the coordinate axis least aligned with a).

    Built from the part of b that is perpendicular to a, taken from b - a (or b + a when they point
    apart), which floating point subtracts exactly: so the result is a rotation to rounding, and
    takes a to b to rounding, however close the two are to parallel or to opposite. The textbook
    form I + K + K^2 / (1 + a.b) divides by a difference of rounding size there (measured:
    a rotation only to 2.6e-5 at 1e-5 radians from opposite)."""
    u = unit(_vec(a, "a"), "a")
    v = unit(_vec(b, "b"), "b")
    if len(u) != len(v):
        raise ValueError("rot_between(): the two directions have different dimensions")
    n = len(u)
    if n < 2:
        raise ValueError("a line cannot be turned")
    uu = float(u @ u)
    c = float(u @ v) / uu
    d = (v - u) if c >= 0 else (v + u)
    p = d - (float(d @ u) / uu) * u                  # b's part perpendicular to a
    s = float(np.linalg.norm(p))
    if s < 1e-300:
        if c >= 0:
            return np.eye(n)
        k = int(np.argmin(np.abs(u)))                # exactly opposite: any plane through a will do
        h = np.zeros(n)
        h[k] = 1.0
        h = unit(h - (float(h @ u) / uu) * u)
        e1 = u / np.sqrt(uu)
        return np.eye(n) - 2.0 * np.outer(e1, e1) - 2.0 * np.outer(h, h)
    e1 = u / np.sqrt(uu)
    e2 = p / s
    e2 = e2 - float(e2 @ e1) * e1
    e2 = e2 / np.linalg.norm(e2)
    r = np.hypot(c, s)
    c, s = c / r, s / r
    return (np.eye(n) + (c - 1.0) * (np.outer(e1, e1) + np.outer(e2, e2))
            + s * (np.outer(e2, e1) - np.outer(e1, e2)))


def rot_axis_angle(axis, angle):
    """3D only: the right-handed rotation by `angle` (radians) about `axis` (Rodrigues)."""
    k = unit(_vec(axis, "axis"), "axis")
    if len(k) != 3:
        raise ValueError("rot_axis_angle() is the 3D form; in n dimensions use rot_plane() or rot_exp()")
    Kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(angle) * Kx + (1.0 - np.cos(angle)) * (Kx @ Kx)


def rot_euler(yaw=0.0, pitch=0.0, roll=0.0, degrees=True):
    """3D only, for a right-handed world with axis 0 = x (right), axis 1 = y (up), axis 2 = z (toward
    the viewer of a front view):
        yaw    turns z toward x: a figure facing +z, yawed +90 degrees, faces +x (its own left turn
               seen from above is counter-clockwise);
        pitch  turns y toward z: the top tips forward, toward +z (a nod);
        roll   turns x toward y: counter-clockwise for a viewer on +z.
    R = yaw @ pitch @ roll, so the roll is applied first. In a world with another up axis, say
    which planes turn with rot_planes() instead."""
    k = np.pi / 180.0 if degrees else 1.0
    return rot_plane(3, 2, 0, yaw * k) @ rot_plane(3, 1, 2, pitch * k) @ rot_plane(3, 0, 1, roll * k)


def orthonormalize(M):
    """The rotation nearest to M (polar decomposition by SVD, determinant forced to +1). For
    cleaning a matrix that should be a rotation and has drifted; not a way to make one from nothing."""
    M = np.asarray(M, dtype=float)
    U, _, Vt = np.linalg.svd(M)
    D = np.eye(M.shape[0])
    D[-1, -1] = np.sign(np.linalg.det(U @ Vt))
    return U @ D @ Vt


def random_rotation(n, rng=None):
    """A rotation of n-space drawn uniformly (Haar): QR of a Gaussian matrix, signs fixed."""
    rng = np.random.default_rng(rng) if not isinstance(rng, np.random.Generator) else rng
    Q, Rr = np.linalg.qr(rng.normal(size=(n, n)))
    Q = Q * np.sign(np.diag(Rr))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


# ---------- the generalized cross product, and look-at ----------

def cross_nd(V):
    """The generalized cross product: n - 1 vectors of n-space (the rows of V) give the one vector
    perpendicular to all of them whose length is the volume they span, oriented so that
    det([V; c]) >= 0. For n = 3 this is the ordinary a x b."""
    V = np.asarray(V, dtype=float)
    if V.ndim != 2 or V.shape[0] != V.shape[1] - 1:
        raise ValueError(f"cross_nd() needs n - 1 vectors of n-space, got shape {V.shape}")
    n = V.shape[1]
    c = np.empty(n)
    for i in range(n):
        minor = np.delete(V, i, axis=1)
        c[i] = (-1.0) ** (n - 1 + i) * (np.linalg.det(minor) if n > 1 else 1.0)
    return c


def look_at(eye, target, up=None, extra=None):
    """(R, c): the pose of a camera at `eye` looking at `target`, in any dimension n >= 2.

    R's ROWS are the camera's axes in world coordinates, ordered (right, down, extra ..., forward),
    so camera coordinates are Y = R @ (X - c) with c = eye; det R = +1.
      up     the world direction that should point UP the picture (default: axis 1, the second).
      extra  for n >= 4, the n - 3 further world directions that fix the remaining camera axes
             (Hollasch's "over" vector in 4D). Defaults are taken from the coordinate axes.
    Raises when the view direction has no length, or when `up` (or a given `extra`) lies along the
    directions already fixed: a camera looking straight along its own up vector has no roll."""
    c = _vec(eye, "eye")
    t = _vec(target, "target")
    n = len(c)
    if len(t) != n:
        raise ValueError(f"eye has {n} coordinates and target has {len(t)}")
    if n < 2:
        raise ValueError("a camera needs at least a 2D world")
    f = t - c
    if np.linalg.norm(f) == 0:
        raise ValueError("eye and target are the same point: the camera has no view direction")
    f = f / np.linalg.norm(f)
    if n == 2:
        return np.array([[f[1], -f[0]], [f[0], f[1]]]), c
    given = []
    up_v = np.eye(n)[1] if up is None else _vec(up, "up")
    given.append(("up", up_v, True))
    for k, e in enumerate(extra or []):
        given.append((f"extra[{k}]", _vec(e, f"extra[{k}]"), True))
    fallbacks = [(f"axis {k}", np.eye(n)[k], False) for k in range(n)]
    basis, mids = [f], []
    for name, h, explicit in given + fallbacks:
        if len(mids) == n - 2:
            break
        if len(h) != n:
            raise ValueError(f"{name} has {len(h)} coordinates in a {n}-dimensional world")
        v = h.astype(float).copy()
        for b in basis:
            v = v - (v @ b) * b
        size = np.linalg.norm(v)
        if size <= 1e-9 * max(1.0, np.linalg.norm(h)):
            if explicit:
                raise ValueError(f"{name} lies along the view direction (or along an axis already fixed), "
                                 f"so it cannot orient the camera; give a different {name.split('[')[0]}")
            continue
        v = v / size
        basis.append(v)
        mids.append(v)
    if len(mids) != n - 2:
        raise ValueError("look_at() could not complete the camera's axes")
    mids[0] = -mids[0]                                  # the first is UP; the camera axis is DOWN
    rest = np.array(mids + [f])
    right = (-1.0) ** (n - 1) * cross_nd(rest)
    R = np.vstack([right[None, :], rest])
    return R, c


def frame(R, c):
    """The world-to-camera transform of a pose (R, c): Y = R @ (X - c)."""
    R = np.asarray(R, dtype=float)
    c = _vec(c, "c")
    T = np.eye(len(c) + 1)
    T[:-1, :-1] = R
    T[:-1, -1] = -R @ c
    return T
