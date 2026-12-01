"""
ebsd_core.py  --  the crystallography needed to rebuild KAM and GOS from
raw Euler angles.

Version 1.1 (24 Sep 2026). grain_mean_quat made ~3.5x faster: symmetry
variants formed once per grain, medoid distances by dot products. GOS agrees
with the Stage 0-validated v1.0 algorithm to within 1e-13 deg; test 9 in
test_ebsd_core.py keeps v1.0 as a permanent reference.

Nothing here is EBSD-vendor specific. Four operations, in dependency order:

    1. euler_to_quat        orientation angles  ->  quaternion
    2. disorientation_angle smallest angle between two orientations, under
                            the 24 rotational symmetries of a cubic crystal
    3. segment_grains       cut the pixel grid into grains at a misorientation
                            threshold  (connected components)
    4. grain_mean_quat      the average orientation of a grain, done correctly
                            (you cannot average Euler angles)

From those: KAM, GROD, GOS.

Convention note. A quaternion is stored as (w, x, y, z) with w the scalar
part. The rotation angle of a quaternion is 2*arccos(|w|). All angles are
returned in DEGREES. The Euler convention is Bunge ZXZ, which is what
H5OINA stores (in radians).

One reassurance about conventions: the *misorientation angle* between two
orientations is unchanged if you flip the active/passive convention or
invert both orientations, because that only inverts the relative rotation
and a rotation and its inverse have the same angle. So KAM, GROD and GOS
are convention-safe even if you are unsure which way round the vendor
stores things. Absolute orientations (texture components, Schmid factors)
are NOT convention-safe -- those you must check separately.
"""

from __future__ import annotations
import itertools
import numpy as np


# ---------------------------------------------------------------------------
# 1.  Euler angles -> quaternions
# ---------------------------------------------------------------------------

def euler_to_quat(euler_rad: np.ndarray) -> np.ndarray:
    """Bunge (phi1, Phi, phi2) in radians -> unit quaternions (N, 4) as (w,x,y,z).

    The rotation is the composition Rz(phi1) Rx(Phi) Rz(phi2); the closed form
    below is the standard result of multiplying those three quaternions.
    """
    e = np.atleast_2d(np.asarray(euler_rad, dtype=float))
    phi1, Phi, phi2 = e[:, 0], e[:, 1], e[:, 2]
    s, d = 0.5 * (phi1 + phi2), 0.5 * (phi1 - phi2)
    cP, sP = np.cos(0.5 * Phi), np.sin(0.5 * Phi)
    q = np.stack([cP * np.cos(s), sP * np.cos(d), sP * np.sin(d), cP * np.sin(s)], axis=1)
    # Fix the sign so that w >= 0. q and -q are the same rotation; pinning the
    # sign keeps later dot products well behaved.
    return q * np.where(q[:, :1] < 0, -1.0, 1.0)


# ---------------------------------------------------------------------------
# 2.  Cubic symmetry, and the disorientation angle
# ---------------------------------------------------------------------------

def _cubic_symmetry_quats() -> np.ndarray:
    """The 24 proper rotations of a cube, as quaternions.

    Built from first principles rather than copied from a table: the
    rotational symmetries of a cube are exactly the 3x3 signed permutation
    matrices with determinant +1. There are 48 signed permutation matrices
    and half of them have determinant +1.
    """
    mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            M = np.zeros((3, 3))
            for i, j in enumerate(perm):
                M[i, j] = signs[i]
            if np.isclose(np.linalg.det(M), 1.0):
                mats.append(M)
    assert len(mats) == 24, len(mats)
    return np.array([_mat_to_quat(M) for M in mats])


def _mat_to_quat(M: np.ndarray) -> np.ndarray:
    """Rotation matrix -> quaternion (w,x,y,z), numerically stable branch form."""
    t = np.trace(M)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (M[2, 1] - M[1, 2]) / s, (M[0, 2] - M[2, 0]) / s, (M[1, 0] - M[0, 1]) / s
    elif M[0, 0] > M[1, 1] and M[0, 0] > M[2, 2]:
        s = np.sqrt(1.0 + M[0, 0] - M[1, 1] - M[2, 2]) * 2
        w, x, y, z = (M[2, 1] - M[1, 2]) / s, 0.25 * s, (M[0, 1] + M[1, 0]) / s, (M[0, 2] + M[2, 0]) / s
    elif M[1, 1] > M[2, 2]:
        s = np.sqrt(1.0 + M[1, 1] - M[0, 0] - M[2, 2]) * 2
        w, x, y, z = (M[0, 2] - M[2, 0]) / s, (M[0, 1] + M[1, 0]) / s, 0.25 * s, (M[1, 2] + M[2, 1]) / s
    else:
        s = np.sqrt(1.0 + M[2, 2] - M[0, 0] - M[1, 1]) * 2
        w, x, y, z = (M[1, 0] - M[0, 1]) / s, (M[0, 2] + M[2, 0]) / s, (M[1, 2] + M[2, 1]) / s, 0.25 * s
    q = np.array([w, x, y, z])
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


CUBIC = _cubic_symmetry_quats()          # (24, 4)


def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of quaternion arrays, broadcasting on the leading axes."""
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], axis=-1)


def qconj(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    out[..., 1:] *= -1
    return out


def disorientation_angle(qa: np.ndarray, qb: np.ndarray,
                         two_sided: bool = False,
                         chunk: int = 200_000) -> np.ndarray:
    """Smallest angle, in degrees, relating two orientations of a cubic crystal.

    Without symmetry, two identical lattices rotated 90 degrees about [001]
    would read as 90 degrees apart. They are indistinguishable. Applying the
    24 symmetry operators and keeping the smallest angle is what fixes that,
    and it is why this operation costs 24x (or 576x) a plain rotation.

    two_sided=True applies symmetry to both crystals (24 x 24 = 576 candidates),
    the formally correct disorientation. two_sided=False uses 24 and is the
    DEFAULT, because the test suite shows the two agree to 4e-14 degrees over
    18,000 random pairs including arbitrary grain-boundary misorientations.
    Misorientation is the most expensive operation in the whole pipeline, so
    that 24x saving is worth having and costs nothing in accuracy.

    Work is done in chunks of `chunk` pairs. The largest intermediate is
    (chunk, 24, 4) doubles -- about 150 MB at the default -- so memory stays
    flat no matter how many points the map has.
    """
    qa = np.atleast_2d(qa)
    qb = np.atleast_2d(qb)
    n = len(qa)
    out = np.empty(n)

    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        dq = qmul(qconj(qa[s:e]), qb[s:e])                 # (m, 4)

        if two_sided:
            left = qmul(CUBIC[None, :, None, :], dq[:, None, None, :])
            cand = qmul(left, CUBIC[None, None, :, :]).reshape(len(dq), -1, 4)
        else:
            cand = qmul(CUBIC[None, :, :], dq[:, None, :])  # (m, 24, 4)

        # The smallest angle is the candidate with the largest |w|. Compute the
        # angle from that candidate with atan2 rather than arccos: near zero
        # misorientation w -> 1, where arccos has an infinite derivative and
        # loses roughly half the available precision. atan2 stays accurate.
        best = np.argmax(np.abs(cand[..., 0]), axis=1)
        q = cand[np.arange(len(cand)), best]
        out[s:e] = np.degrees(2.0 * np.arctan2(
            np.linalg.norm(q[:, 1:], axis=1), np.abs(q[:, 0])))

    return out


# ---------------------------------------------------------------------------
# 3.  Grain segmentation
# ---------------------------------------------------------------------------

def segment_grains(quats: np.ndarray, shape: tuple[int, int],
                   valid: np.ndarray, threshold_deg: float = 10.0,
                   min_pixels: int = 10) -> np.ndarray:
    """Label grains by cutting the pixel grid where neighbours disagree.

    The idea: put every pixel in a graph, connect it to the pixel on its right
    and the pixel below, then delete any edge where the two orientations differ
    by more than the threshold. What is left connected is a grain.

    Returns an int array of grain labels, -1 for unassigned / too-small grains.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    ny, nx = shape
    idx = np.arange(ny * nx).reshape(ny, nx)

    pairs = []
    for a, b in ((idx[:, :-1].ravel(), idx[:, 1:].ravel()),    # right neighbour
                 (idx[:-1, :].ravel(), idx[1:, :].ravel())):   # lower neighbour
        keep = valid[a] & valid[b]
        a, b = a[keep], b[keep]
        ang = disorientation_angle(quats[a], quats[b], two_sided=False)
        good = ang <= threshold_deg
        pairs.append((a[good], b[good]))

    rows = np.concatenate([p[0] for p in pairs])
    cols = np.concatenate([p[1] for p in pairs])
    g = coo_matrix((np.ones(len(rows), bool), (rows, cols)), shape=(ny * nx, ny * nx))
    n_comp, labels = connected_components(g, directed=False)

    labels = labels.astype(np.int64)
    labels[~valid] = -1
    counts = np.bincount(labels[valid], minlength=n_comp)
    too_small = np.isin(labels, np.flatnonzero(counts < min_pixels))
    labels[too_small] = -1

    # renumber survivors to 0..n-1
    uniq = np.unique(labels[labels >= 0])
    remap = -np.ones(labels.max() + 2, np.int64)
    remap[uniq] = np.arange(len(uniq))
    out = np.where(labels >= 0, remap[labels], -1)
    return out


# ---------------------------------------------------------------------------
# 4.  Grain mean orientation  (the step people get wrong)
# ---------------------------------------------------------------------------

def grain_mean_quat(q: np.ndarray, iters: int = 6) -> np.ndarray:
    """Mean orientation of one grain, computed ROBUSTLY.

    You cannot average Euler angles -- they are not a vector space, and the
    average of 359 and 1 degree is not 180. You also cannot naively average
    quaternions across symmetry variants, because the same physical orientation
    has 24 representations that would cancel out.

    The naive fix -- pick the first pixel as reference, choose each pixel's
    closest symmetry variant, average -- fails badly on real data. If that one
    reference pixel happens to be misindexed, every other pixel has its variant
    chosen against garbage and the mean is meaningless. On a real map this
    inflated GOS by a factor of two. Two bad pixels out of two hundred took a
    grain of true GOS 4.8 degrees to a reported 40 degrees.

    So instead:
      1. seed from the MEDOID of a subsample -- the member with the smallest
         median distance to the others, which a few outliers cannot move;
      2. iterate, re-selecting variants against the running mean rather than
         against a single pixel;
      3. while estimating the CENTRE, ignore points lying absurdly far from it.
         This protects the centre without trimming the distribution: GOS itself
         is still measured over every pixel in the grain.
    """
    n = len(q)
    if n == 1:
        return q[0]

    k = min(n, 64)
    sub = q[np.linspace(0, n - 1, k).astype(int)]
    # All k*k pairwise angles at once. For unit quaternions the symmetry-reduced
    # angle between a and b is 2*acos(max_S |<a.S, b>|), so the 24 variants of
    # the subsample are formed once and every pair costs 24 dot products.
    # (Previously: k separate calls, each repeating the full symmetry search.
    # The medoid only SEEDS the iteration below, so arccos precision near zero
    # is irrelevant here; GOS itself is still measured with disorientation_angle.)
    sub_v = qmul(sub[:, None, :], CUBIC[None, :, :])                  # (k, 24, 4)
    c = np.abs(np.einsum('isq,jq->ijs', sub_v, sub)).max(axis=2)        # (k, k)
    D = np.degrees(2.0 * np.arccos(np.clip(c, -1.0, 1.0)))
    ref = sub[np.median(D, axis=1).argmin()]           # medoid seed

    # The 24 symmetry variants of every pixel do not change between iterations,
    # so compute them ONCE. (Before: recomputed on every one of the 6 passes.)
    # Symmetry acts on the RIGHT for this quaternion convention:
    # q.S is the same physical orientation, S.q is a different one.
    # Using the wrong side silently averages orientations that are not
    # equivalent, which wrecks the grain mean. Verified by checking
    # that disorientation(q, q.S) == 0 while disorientation(q, S.q) != 0.
    cand = np.empty((n, 24, 4))
    for s in range(0, n, 200_000):                     # bound memory
        e = min(s + 200_000, n)
        cand[s:e] = qmul(q[s:e, None, :], CUBIC[None, :, :])
    rows = np.arange(n)

    for _ in range(iters):
        dots = np.einsum('nsk,k->ns', cand, ref)
        pick = np.abs(dots).argmax(axis=1)             # variant closest to the centre
        best = cand[rows, pick] * np.where(dots[rows, pick] < 0, -1.0, 1.0)[:, None]

        # Deviation of each pixel from the current centre. The variant just
        # selected IS the symmetry-reduced one, so the angle follows directly
        # (same candidates and same selection as disorientation_angle, without
        # searching the 24 variants a second time).
        dq = qmul(qconj(best), np.broadcast_to(ref, (n, 4)))
        dev = np.degrees(2.0 * np.arctan2(np.linalg.norm(dq[:, 1:], axis=1), np.abs(dq[:, 0])))
        keep = dev <= max(10.0, 3.0 * np.median(dev))
        if keep.sum() < 3:
            keep = np.ones(n, bool)
        m = best[keep].mean(axis=0)
        ref = m / np.linalg.norm(m)

    return ref


# ---------------------------------------------------------------------------
# KAM, GROD, GOS
# ---------------------------------------------------------------------------

def kam(quats: np.ndarray, shape: tuple[int, int], valid: np.ndarray,
        ceiling_deg: float = 5.0) -> np.ndarray:
    """Kernel average misorientation: mean angle to the 8 surrounding pixels.

    Pairs above `ceiling_deg` are dropped, not clipped. That is what keeps a
    grain boundary running through the kernel from inflating KAM -- the
    boundary pair is excluded rather than contributing its full angle.
    """
    ny, nx = shape
    idx = np.arange(ny * nx).reshape(ny, nx)
    total = np.zeros(ny * nx)
    count = np.zeros(ny * nx, int)

    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        ys = slice(max(0, -dy), ny - max(0, dy))
        xs = slice(max(0, -dx), nx - max(0, dx))
        a = idx[ys, xs].ravel()
        b = idx[ys.start + dy: ys.stop + dy, xs.start + dx: xs.stop + dx].ravel()
        keep = valid[a] & valid[b]
        a, b = a[keep], b[keep]
        ang = disorientation_angle(quats[a], quats[b], two_sided=False)
        use = ang <= ceiling_deg
        a, b, ang = a[use], b[use], ang[use]
        np.add.at(total, a, ang); np.add.at(count, a, 1)
        np.add.at(total, b, ang); np.add.at(count, b, 1)   # symmetric pair

    out = np.full(ny * nx, np.nan)
    ok = count > 0
    out[ok] = total[ok] / count[ok]
    out[~valid] = np.nan
    return out


def grod_and_gos(quats: np.ndarray, labels: np.ndarray):
    """GROD per pixel and GOS per grain.

    GROD  = angle between a pixel and its own grain's mean orientation.
    GOS_g = mean GROD inside grain g.

    Identity worth knowing: the area-weighted mean GOS over a map equals the
    plain pixel mean of GROD, because weighting each grain by its pixel count
    is the same as pooling the pixels.
    """
    n_g = labels.max() + 1
    grod = np.full(len(quats), np.nan)
    gos = np.full(n_g, np.nan)
    order = np.argsort(labels, kind="mergesort")
    sl = labels[order]
    starts = np.searchsorted(sl, np.arange(n_g), side="left")
    stops = np.searchsorted(sl, np.arange(n_g), side="right")

    for g in range(n_g):
        members = order[starts[g]:stops[g]]
        if members.size == 0:
            continue
        qm = grain_mean_quat(quats[members])
        ang = disorientation_angle(quats[members], np.broadcast_to(qm, (members.size, 4)),
                                   two_sided=False)
        grod[members] = ang
        gos[g] = ang.mean()
    return grod, gos
