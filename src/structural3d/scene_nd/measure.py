"""scene_nd.measure: plain geometry and statistics of N-dimensional point sets.

This is the analytical side of the package: the same machinery as the cameras (rotations, frames,
parallel projections), used to measure a point set rather than to draw a scene.

Conventions, beyond those of transform.py:

  point set   a float array of shape (m, n): m points of n-space, one per ROW. Functions here take a
              set, not an arbitrary (..., n) stack; reshape with X.reshape(-1, n) first. Every point
              must be finite.
  frame       a k-frame of n-space is a (k, n) array with orthonormal ROWS: a basis of a k-dimensional
              subspace (a "plane"). Its rows are the first k rows of a camera's R, so a frame IS the
              kept part of a parallel camera (see frame_camera).
  sample      covariance and variance use ddof = 1 (divide by m - 1).
  signs       a principal component is defined only up to sign; here its largest-magnitude entry is
              positive (the first such entry on an exact tie), so results are reproducible.
  rank        the numerical rank of a centred set is the number of its singular values above
              s_max * max(m, n) * eps (numpy's matrix_rank rule).
  randomness  a function that draws takes `seed` (an int, or a numpy Generator, which it advances)
              and is deterministic given it.

Nothing is sampled, capped or dropped quietly. A function that cannot do its job on the input it was
given raises ValueError saying what to change; distances() refuses a set larger than its `max_pairs`
rather than subsample it. numpy is required; scipy only by hull(), imported there.
"""

import math

import numpy as np

from .camera import Camera
from .lens import Parallel

__all__ = ["pca", "pca_camera", "frame_camera", "complete_frame", "grand_tour", "principal_angles",
           "hull", "procrustes", "distances", "covariance", "centroid", "bounding_box", "mahalanobis"]

_EPS = np.finfo(float).eps
#: frames are checked orthonormal to this (rows of F @ F.T against the identity)
FRAME_TOL = 1e-8
#: elements of the (rows, p, n) difference buffer distances() works in, per block (8 bytes each)
_BLOCK = 1 << 21
#: pca_camera shrinks its fitted f by this relative amount: with margin = 0 the extreme points land
#: ON the picture's edge, and without it rounding put one 1e-13 px outside (measured)
_FIT_SLACK = 1e-12


# ---------- input checks ----------

def _points(X, name="X", min_points=1, fn="measure"):
    A = np.asarray(X, dtype=float)
    if A.ndim != 2:
        raise ValueError(f"{fn}(): {name} must be an (m, n) array of m points of n-space, got shape {A.shape}; "
                         f"reshape a stack of points with {name}.reshape(-1, n)")
    if A.shape[1] < 1:
        raise ValueError(f"{fn}(): {name} has points with no coordinates (shape {A.shape})")
    if A.shape[0] < min_points:
        raise ValueError(f"{fn}(): needs at least {min_points} points, {name} has {A.shape[0]}")
    if not np.all(np.isfinite(A)):
        bad = int(np.argwhere(~np.all(np.isfinite(A), axis=1))[0, 0])
        raise ValueError(f"{fn}(): {name} has a non-finite coordinate (first in row {bad}); remove or fix those points")
    return A


def _frame(F, name="F", fn="measure"):
    F = np.asarray(F, dtype=float)
    if F.ndim == 1:
        F = F[None, :]
    if F.ndim != 2 or F.shape[0] < 1 or F.shape[0] > F.shape[1]:
        raise ValueError(f"{fn}(): {name} must be a (k, n) frame with 1 <= k <= n, got shape {F.shape}")
    if not np.all(np.isfinite(F)):
        raise ValueError(f"{fn}(): {name} has a non-finite entry")
    err = float(np.abs(F @ F.T - np.eye(F.shape[0])).max())
    if err > FRAME_TOL:
        raise ValueError(f"{fn}(): the rows of {name} are not orthonormal (|F F^T - I| = {err:.3g}); "
                         f"orthonormalize them first, e.g. F = np.linalg.qr(F.T)[0].T")
    return F


def _rank(s, shape):
    """The numerical rank from singular values s (descending) of a matrix of the given shape."""
    if s.size == 0 or s[0] == 0:
        return 0
    return int(np.sum(s > s[0] * max(shape) * _EPS))


def _rng(seed):
    return seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)


def _sign_fix(V):
    """Rows of V with each row's largest-magnitude entry made positive."""
    V = np.array(V, dtype=float)
    if V.size:
        idx = np.argmax(np.abs(V), axis=1)
        sgn = np.where(V[np.arange(V.shape[0]), idx] < 0, -1.0, 1.0)
        V = V * sgn[:, None]
    return V


# ---------- simple statistics ----------

def centroid(X):
    """The mean point of the set X (m, n): shape (n,)."""
    return _points(X, fn="centroid").mean(axis=0)


def covariance(X):
    """The sample covariance (ddof = 1) of the set X (m, n): an (n, n) symmetric matrix. Needs m >= 2."""
    X = _points(X, min_points=2, fn="covariance")
    Xc = X - X.mean(axis=0)
    C = Xc.T @ Xc / (X.shape[0] - 1)
    return (C + C.T) / 2.0


def bounding_box(X):
    """The axis-aligned bounding box of X (m, n): {"min": (n,), "max": (n,), "extent": (n,) = max - min}."""
    X = _points(X, fn="bounding_box")
    lo, hi = X.min(axis=0), X.max(axis=0)
    return {"min": lo, "max": hi, "extent": hi - lo}


def mahalanobis(X, mean=None, cov=None):
    """The Mahalanobis distance of each point of X (m, n) from `mean` under `cov`: shape (m,),
    sqrt((x - mean)^T cov^+ (x - mean)). Defaults: the set's own centroid and covariance.

    cov^+ is the Moore-Penrose pseudo-inverse (eigenvalues at or below max|w| * n * eps count as
    zero), so a rank-deficient covariance (points in a flat) works: the distance is then measured
    within the flat, and a displacement off it counts zero. Against its own mean and covariance,
    the mean squared distance of a set is exactly (m - 1) / m * rank(cov)."""
    X = _points(X, fn="mahalanobis")
    m, n = X.shape
    mu = X.mean(axis=0) if mean is None else np.asarray(mean, dtype=float)
    if mu.shape != (n,) or not np.all(np.isfinite(mu)):
        raise ValueError(f"mahalanobis(): mean must be a finite point of {n}-space, got shape {mu.shape}")
    if cov is None:
        if m < 2:
            raise ValueError("mahalanobis(): one point has no covariance; pass cov explicitly")
        C = covariance(X)
    else:
        C = np.asarray(cov, dtype=float)
        if C.shape != (n, n) or not np.all(np.isfinite(C)):
            raise ValueError(f"mahalanobis(): cov must be a finite {n} x {n} matrix, got shape {C.shape}")
        if np.abs(C - C.T).max() > 1e-10 * max(1.0, np.abs(C).max()):
            raise ValueError("mahalanobis(): cov is not symmetric; pass (cov + cov.T) / 2 if it is a rounding difference")
    w, V = np.linalg.eigh((C + C.T) / 2.0)
    if w.size and w.min() < -1e-10 * max(1.0, np.abs(w).max()):
        raise ValueError(f"mahalanobis(): cov has a negative eigenvalue ({w.min():.3g}); it is not a covariance")
    keep = w > (np.abs(w).max() if w.size else 0.0) * n * _EPS
    Z = (X - mu) @ V[:, keep]
    return np.sqrt(np.sum(Z * Z / w[keep], axis=1))


# ---------- principal components ----------

def pca(X, k=None, center=True):
    """Principal component analysis of the set X (m, n), m >= 2, by SVD of the centred data.

    Returns a dict:
      mean            (n,) the point the components pass through (zeros when center=False)
      components      (k, n) orthonormal rows, by decreasing variance; each row's largest-magnitude
                      entry is positive
      variance        (k,) the variance along each component: the eigenvalues of the sample
                      covariance (ddof = 1). With center=False, of X^T X / (m - 1) instead.
      ratio           (k,) variance / total_variance
      total_variance  the sum of ALL n eigenvalues (the covariance's trace), not only the k kept
      rank            the numerical rank of the centred data
      singular_values (k,) of the centred data
    k defaults to min(m, n), the most the SVD gives; components past `rank` span the remaining
    directions (orthonormal, but with zero variance their choice is arbitrary)."""
    X = _points(X, min_points=2, fn="pca")
    m, n = X.shape
    kmax = min(m, n)
    if k is None:
        k = kmax
    k = int(k)
    if not (1 <= k <= kmax):
        raise ValueError(f"pca(): k must lie in 1..{kmax} (min of {m} points and {n} dimensions), got {k}")
    mu = X.mean(axis=0) if center else np.zeros(n)
    Xc = X - mu
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    total = float(np.sum(s * s)) / (m - 1)
    if total == 0.0:
        raise ValueError("pca(): every point is the same, so there is no variance to analyse")
    var = s[:k] ** 2 / (m - 1)
    return {"mean": mu, "components": _sign_fix(Vt[:k]), "variance": var, "ratio": var / total,
            "total_variance": total, "rank": _rank(s, Xc.shape), "singular_values": s[:k].copy()}


# ---------- frames and parallel cameras ----------

def complete_frame(F):
    """The rotation (n, n), det +1, whose first k rows are the rows of the frame F (k, n), k < n.

    Deterministic: the remaining rows are Householder QR of [F^T | I], i.e. Gram-Schmidt of the
    standard basis e_0, e_1, ... against F in that order. If the determinant comes out -1 the LAST
    row is negated; the rows of F are never changed."""
    F = _frame(F, fn="complete_frame")
    k, n = F.shape
    if k >= n:
        raise ValueError(f"complete_frame(): a {k}-frame of {n}-space leaves no axis to complete; give k < n")
    Q, _ = np.linalg.qr(np.hstack([F.T, np.eye(n)]))
    R = Q.T.copy()                                   # rows; the first k equal F up to sign
    R[:k] = F
    # one more Gram-Schmidt pass of the completion rows against F (QR already did it; this makes
    # the kept rows exactly F and the rest orthogonal to F to rounding)
    for i in range(k, n):
        v = R[i] - (R[:i] @ R[i]) @ R[:i]
        R[i] = v / np.linalg.norm(v)
    if np.linalg.det(R) < 0:
        R[-1] = -R[-1]
    return R


def frame_camera(F, c=None, f=1.0, size=None, center=None, id=None):
    """The parallel Camera (n -> k) whose first k camera axes are the rows of the orthonormal
    k-frame F (k, n), k <= n - 1, completed to a rotation by complete_frame(). Its picture is
    project(X) = f * (X - c) @ F.T + centre, and its depth is the coordinate along R[k], the first
    completing axis. c defaults to the origin; size, center and id are as for Camera."""
    F = _frame(F, fn="frame_camera")
    k, n = F.shape
    if k >= n:
        raise ValueError(f"frame_camera(): a camera keeps at most n - 1 = {n - 1} axes; F has {k} rows")
    return Camera(R=complete_frame(F), c=np.zeros(n) if c is None else c, lens=Parallel(k=k),
                  f=f, size=size, center=center, id=id)


def pca_camera(X, k=2, size=None, margin=0.05, id="pca"):
    """The parallel Camera (n -> k) of the principal-component view of the set X (m, n), n >= k + 1.

    R's first k rows are pca(X)["components"][:k] exactly, so with this camera
        cam.project(X) == f * (X - mean) @ components[:k].T + centre
    Picture y grows DOWN in this library (camera.py), so the SECOND component's positive direction
    is drawn downward: the picture is the y-mirror of a y-up scatter plot of (pc1, pc2).
    R[k] is the next component (k + 1-th) when the set has one, else a completing axis; the rest
    complete the rotation (complete_frame). If that rotation's determinant is -1, the LAST row is
    negated: when n >= k + 2 that is never R[k], so depth == (X - mean) @ components[k]; when
    n == k + 1 the depth axis IS the last row and may be -components[k] (read cam.R[k]).
    c is the mean. Without `size`: f = 1 and centre 0. With size (one extent per picture axis): the
    largest uniform f, and the centre, that put every point inside [margin * size, (1 - margin) *
    size] on each axis, the set's bounding box centred in the picture (f is the exact fit times
    1 - 1e-12, so that rounding never puts an extreme point outside; view(X)["inside"] is all True)."""
    X = _points(X, min_points=2, fn="pca_camera")
    m, n = X.shape
    k = int(k)
    if k < 1 or n < k + 1:
        raise ValueError(f"pca_camera(): a view keeping k = {k} axes needs n >= k + 1 dimensions and k >= 1; "
                         f"the points have n = {n}")
    P = pca(X, k=min(m, n))
    comps = P["components"]
    F = comps[:min(k + 1, comps.shape[0])]
    if F.shape[0] < k:
        raise ValueError(f"pca_camera(): {m} points give only {F.shape[0]} components; need at least {k}")
    R = complete_frame(F) if F.shape[0] < n else _rot_from_rows(F)
    mu = P["mean"]
    if size is None:
        return Camera(R=R, c=mu, lens=Parallel(k=k), f=1.0, center=np.zeros(k), id=id)
    size = np.asarray(size, dtype=float)
    if size.shape != (k,) or not np.all(size > 0) or not np.all(np.isfinite(size)):
        raise ValueError(f"pca_camera(): size must give {k} positive extents (one per picture axis), got {size.tolist()}")
    margin = float(margin)
    if not (0.0 <= margin < 0.5):
        raise ValueError(f"pca_camera(): margin is a fraction of each extent kept free on each side, in [0, 0.5); got {margin}")
    Y = (X - mu) @ R[:k].T
    lo, hi = Y.min(axis=0), Y.max(axis=0)
    span = hi - lo
    room = size * (1.0 - 2.0 * margin)
    live = span > 0
    f = float(np.min(room[live] / span[live])) if live.any() else 1.0
    f *= 1.0 - _FIT_SLACK                            # so rounding cannot put an extreme point outside
    centre = size / 2.0 - f * (lo + hi) / 2.0
    return Camera(R=R, c=mu, lens=Parallel(k=k), f=f, size=tuple(size), center=centre, id=id)


def _rot_from_rows(F):
    """F is already n orthonormal rows: fix det on the last row."""
    R = np.array(F, dtype=float)
    if np.linalg.det(R) < 0:
        R[-1] = -R[-1]
    return R


# ---------- subspaces: principal angles and the grand tour ----------

def _principal(Fa, Fb):
    """(theta, U, Ga, H, Gb) for frames of equal k: Fa = U @ Ga; Ga[i], Gb[i] are the i-th
    principal vectors of the two planes, theta[i] the angle between them (ascending), H[i] the unit
    direction in which Ga[i] turns toward Gb[i] (zero where theta[i] == 0)."""
    U, s, Vt = np.linalg.svd(Fa @ Fb.T)
    Ga = U.T @ Fa
    Gb = Vt @ Fb
    s = np.clip(s, 0.0, 1.0)
    D = Gb - s[:, None] * Ga
    D = D - (D @ Ga.T) @ Ga                      # exactly off plane a
    sin = np.linalg.norm(D, axis=1)
    theta = np.arctan2(sin, s)                   # accurate at both ends, unlike arccos(s)
    ok = sin > 0
    H = np.zeros_like(D)
    H[ok] = D[ok] / sin[ok, None]
    theta = np.where(ok, theta, 0.0)
    return theta, U, Ga, H, Gb


def principal_angles(Fa, Fb):
    """The principal angles (radians, ascending, each in [0, pi/2]) between the subspaces spanned by
    the orthonormal frames Fa (ka, n) and Fb (kb, n): min(ka, kb) values. Their root sum of squares
    is the geodesic distance between two planes of equal dimension on the Grassmannian.
    Computed as atan2(sin, cos) from the SVD of Fa @ Fb.T, so small angles keep full accuracy."""
    Fa = _frame(Fa, "Fa", fn="principal_angles")
    Fb = _frame(Fb, "Fb", fn="principal_angles")
    if Fa.shape[1] != Fb.shape[1]:
        raise ValueError(f"principal_angles(): Fa lives in {Fa.shape[1]}-space and Fb in {Fb.shape[1]}-space")
    if Fa.shape[0] > Fb.shape[0]:
        Fa, Fb = Fb, Fa
    U, s, Vt = np.linalg.svd(Fa @ Fb.T)
    p = Fa.shape[0]
    Ga = U.T @ Fa
    Gb = Vt[:p] @ Fb
    s = np.clip(s[:p], 0.0, 1.0)
    D = Gb - s[:, None] * Ga
    D = D - (D @ Ga.T) @ Ga
    return np.arctan2(np.linalg.norm(D, axis=1), s)


def _random_frame(rng, n, k):
    Q, Rr = np.linalg.qr(rng.normal(size=(n, k)))
    return (Q * np.where(np.diag(Rr) < 0, -1.0, 1.0)).T


def grand_tour(n, k=2, frames=60, seed=0, step=None, legs=False):
    """Asimov's grand tour: (frames, k, n), a sequence of orthonormal k-frames of n-space (1 <= k
    <= n - 1) that moves along geodesics of the Grassmannian between random target planes
    (uniform, i.e. Haar), interpolated as Buja, Cook & Asimov do: from the current frame Fa to the
    target plane of Fb, take the SVD Fa @ Fb^T = U diag(cos theta) V^T; the principal vectors
    Ga = U^T Fa turn, each in its own 2-plane, toward Gb = V^T Fb, and the frame at parameter t is
        F(t) = U @ (cos(t theta) Ga + sin(t theta) H),   F(0) = Fa,  t in [0, 1].
    The leg ARRIVES at the frame F(1) = U V^T Fb (the target plane, in the frame nearest Fa), and
    the next leg starts from exactly that frame: the frame itself, not only its plane, is
    continuous through every target.

    step (radians): the geodesic distance between consecutive frames' planes, measured as the root
    sum of squares of the principal angles between them. Along one leg the principal angles
    between F(t1) and F(t2) are exactly |t2 - t1| * theta, so the leg (length L = |theta|) is
    sampled at t = j * step / L, j = 0 .. ceil(L / step) - 1, and:
      * every consecutive pair inside a leg is exactly `step` apart (to rounding);
      * the pair (last frame of a leg, first frame of the next = the arrival on the target) is
        L - (ceil(L/step) - 1) * step apart: in (0, step], the one shortened step per leg;
      * no pair is ever farther than `step` apart, as planes or as frames (|F_i+1 - F_i|_Frobenius
        <= step too, since each principal vector moves along a great circle by its angle).
    Default step: (pi / 2) * sqrt(min(k, n - k)) / 30, i.e. the longest possible leg in 30 steps.
    A random leg is shorter: measured (4000 frames each, n = 3..10, k = 1..3) a leg
    took 18 to 23 frames on average, so "about 20 frames per leg", at most 30.
    The tour starts at a random frame. A target whose plane coincides with the current one
    (probability zero) has nothing to travel and is drawn again.
    legs=True returns (frames, starts): starts[j] is the index of the frame where leg j begins
    (starts[0] == 0; starts[j], j >= 1, is the arrival on the j-th target)."""
    n, k, frames = int(n), int(k), int(frames)
    if n < 2 or not (1 <= k <= n - 1):
        raise ValueError(f"grand_tour(): needs 1 <= k <= n - 1 (a tour of the only k-plane of k-space goes nowhere); "
                         f"got n = {n}, k = {k}")
    if frames < 1:
        raise ValueError(f"grand_tour(): frames must be at least 1, got {frames}")
    if step is None:
        step = (np.pi / 2.0) * math.sqrt(min(k, n - k)) / 30.0
    step = float(step)
    if not (step > 0 and np.isfinite(step)):
        raise ValueError(f"grand_tour(): step must be a positive number of radians, got {step}")
    rng = _rng(seed)
    out = np.empty((frames, k, n))
    starts = []
    F = _random_frame(rng, n, k)
    i = 0
    while i < frames:
        T = _random_frame(rng, n, k)
        theta, U, Ga, H, _ = _principal(F, T)
        L = float(np.linalg.norm(theta))
        if not L > 0:
            continue
        starts.append(i)
        N = int(math.ceil(L / step))
        for j in range(N):
            if i == frames:
                break
            t = j * step / L
            out[i] = U @ (np.cos(t * theta)[:, None] * Ga + np.sin(t * theta)[:, None] * H)
            i += 1
        E = U @ (np.cos(theta)[:, None] * Ga + np.sin(theta)[:, None] * H)
        u, _, vt = np.linalg.svd(E, full_matrices=False)
        F = u @ vt                                   # the arrival frame, cleaned of rounding drift
    return (out, np.array(starts, dtype=int)) if legs else out


# ---------- convex hull (scipy) ----------

def hull(X, flat=False):
    """The convex hull of X (m, n) by scipy.spatial.ConvexHull (qhull). Returns a dict:
      volume      its n-dimensional content (area for n = 2, volume for n = 3, ...)
      area        its boundary's (n-1)-dimensional content (perimeter for n = 2)
      vertices    indices into X of the hull's vertices
      simplices   (s, dim) indices into X of the boundary facets
      n_vertices  len(vertices)
      dim         the dimension the hull was built in (n, or r with flat=True)
    A set in a lower-dimensional flat (rank r < n of the centred points, which includes m <= n)
    has zero n-content: that raises ValueError naming r. flat=True instead projects the points onto
    their own r-flat (the top r right singular vectors) and reports the r-dimensional content
    within it, adding origin (n,) and basis (r, n) of the flat. r = 1 is a segment: volume its
    length, area 2 (its two end points), done without qhull.
    Needs scipy: raises RuntimeError when it is not installed."""
    try:
        from scipy.spatial import ConvexHull
    except ImportError:
        raise RuntimeError("hull() needs scipy (scipy.spatial.ConvexHull); install scipy to use it. "
                           "Everything else in scene_nd.measure needs numpy only") from None
    X = _points(X, min_points=1, fn="hull")
    m, n = X.shape
    mu = X.mean(axis=0)
    Xc = X - mu
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    r = _rank(s, Xc.shape)
    if r == 0:
        raise ValueError(f"hull(): all {m} points coincide (they span 0 dimensions): there is no hull")
    out_extra = {}
    if r < n:
        if not flat:
            raise ValueError(f"hull(): the {m} points span only {r} dimension(s) of {n}-space, so their "
                             f"{n}-dimensional content is zero and qhull cannot build a hull; project them "
                             f"onto that {r}-dimensional flat first: hull(X, flat=True) does that and reports "
                             f"the {r}-dimensional content within the flat")
        Y = Xc @ Vt[:r].T
        out_extra = {"origin": mu, "basis": Vt[:r].copy()}
    else:
        Y = X
    if r == 1:
        y = Y[:, 0]
        lo, hi = int(np.argmin(y)), int(np.argmax(y))
        return dict({"volume": float(y[hi] - y[lo]), "area": 2.0, "vertices": np.array([lo, hi]),
                     "simplices": np.array([[lo], [hi]]), "n_vertices": 2, "dim": 1}, **out_extra)
    try:
        H = ConvexHull(Y)
    except Exception as exc:                          # scipy.spatial.QhullError
        if type(exc).__name__ != "QhullError":
            raise
        raise ValueError(f"hull(): qhull could not build the hull of these {m} points in {Y.shape[1]} "
                         f"dimensions (nearly degenerate?): {str(exc).splitlines()[0] if str(exc) else exc!r}; "
                         f"try hull(X, flat=True) or remove near-duplicate points") from None
    return dict({"volume": float(H.volume), "area": float(H.area), "vertices": np.array(H.vertices),
                 "simplices": np.array(H.simplices), "n_vertices": int(len(H.vertices)),
                 "dim": int(Y.shape[1])}, **out_extra)


# ---------- Procrustes ----------

def procrustes(A, B, scale=True, reflection=False):
    """The similarity that best maps the point set A onto B (both (m, n), row i of A to row i of B)
    in least squares: Kabsch / Umeyama (1991) by SVD. Returns a dict:
      R          (n, n) orthogonal; det +1 unless reflection=True allows -1
      s          the scale (1.0 when scale=False)
      t          (n,) the translation
      aligned    s * A @ R.T + t, A moved onto B
      rmsd       sqrt(mean over points of |aligned - B|^2)
      disparity  sum |aligned - B|^2 / sum |B - mean(B)|^2: the share of B's spread left unexplained,
                 in [0, 1] with scale=True; equal to scipy.spatial.procrustes's disparity when
                 scale=True and reflection=True (scipy always allows a reflection)
    Where A is rank-deficient R is one of several minimizers. Both sets must have m >= 2 points
    that do not all coincide."""
    A = _points(A, "A", min_points=2, fn="procrustes")
    B = _points(B, "B", min_points=2, fn="procrustes")
    if A.shape != B.shape:
        raise ValueError(f"procrustes(): A and B must pair point for point; shapes {A.shape} and {B.shape}")
    n = A.shape[1]
    ma, mb = A.mean(axis=0), B.mean(axis=0)
    A0, B0 = A - ma, B - mb
    na, nb = float(np.sum(A0 * A0)), float(np.sum(B0 * B0))
    if na == 0 or nb == 0:
        raise ValueError(f"procrustes(): all points of {'A' if na == 0 else 'B'} coincide, so no rotation is defined")
    U, d, Vt = np.linalg.svd(B0.T @ A0)
    S = np.ones(n)
    if not reflection and np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[-1] = -1.0
    R = (U * S) @ Vt
    s = float(np.sum(d * S) / na) if scale else 1.0
    t = mb - s * R @ ma
    aligned = s * A @ R.T + t
    res = float(np.sum((aligned - B) ** 2))
    return {"R": R, "s": s, "t": t, "aligned": aligned, "rmsd": math.sqrt(res / A.shape[0]),
            "disparity": res / nb}


# ---------- pairwise distances ----------

def distances(X, Y=None, max_pairs=25_000_000):
    """Exact pairwise Euclidean distance statistics, numpy only. With Y None: over the m(m-1)/2
    pairs of distinct points of X (m >= 2). With Y: over all m * p pairs (x in X, y in Y). Returns:
      min, max, mean, median   over all those pairs
      nearest                  (m,) each point of X's distance to its nearest neighbour (in X
                               other than itself, or in Y)
      count                    the number of pairs
    Each distance is sqrt(sum of squared coordinate differences), never the |x|^2 + |y|^2 - 2 x.y
    shortcut that loses precision for close points. Work is done in blocks of rows (a difference
    buffer of at most ~16 MB, or one row if a row alone is larger); the exact median needs every
    distance, 8 bytes per pair, which is why the count is capped: more than `max_pairs` pairs is
    REFUSED with a ValueError (never subsampled). Raise max_pairs if the memory is there
    (max_pairs=None removes the limit)."""
    X = _points(X, "X", min_points=1, fn="distances")
    m, n = X.shape
    if Y is None:
        if m < 2:
            raise ValueError("distances(): one point has no pairs; give at least 2 points, or a second set Y")
        Ref = X
        count = m * (m - 1) // 2
    else:
        Ref = _points(Y, "Y", min_points=1, fn="distances")
        if Ref.shape[1] != n:
            raise ValueError(f"distances(): X has {n} coordinates per point and Y has {Ref.shape[1]}")
        count = m * Ref.shape[0]
    if max_pairs is not None and count > max_pairs:
        raise ValueError(f"distances(): {count} pairs is more than max_pairs = {max_pairs}; the exact median "
                         f"keeps every distance ({count * 8 / 1e6:.0f} MB here). Pass max_pairs={count} "
                         f"(or more) if that memory is available, or choose a subset of the points yourself")
    p = Ref.shape[0]
    rows = max(1, _BLOCK // max(1, p * n))
    vals = np.empty(count)
    nearest = np.empty(m)
    pos = 0
    for i0 in range(0, m, rows):
        i1 = min(m, i0 + rows)
        diff = X[i0:i1, None, :] - Ref[None, :, :]
        D = np.sqrt(np.sum(diff * diff, axis=-1))
        if Y is None:
            r = np.arange(i1 - i0)
            upper = np.arange(p)[None, :] > (i0 + r)[:, None]
            v = D[upper]
            D[r, i0 + r] = np.inf
        else:
            v = D.ravel()
        vals[pos:pos + v.size] = v
        pos += v.size
        nearest[i0:i1] = D.min(axis=1)
    return {"min": float(vals.min()), "max": float(vals.max()), "mean": float(vals.mean()),
            "median": float(np.median(vals)), "nearest": nearest, "count": int(count)}
