"""
test_ebsd_core.py  --  prove the crystallography is right before trusting it.

Three kinds of evidence, in increasing strength:
  1. analytic cases where the answer is known by hand
  2. agreement with orix, an independently written community library
  3. recovery of a synthetic microstructure with a planted, known answer
"""
import numpy as np
from ebsd_core import (euler_to_quat, disorientation_angle, CUBIC, qmul,
                       grain_mean_quat, segment_grains, kam, grod_and_gos)

rng = np.random.default_rng(0)
PASS = []


def check(name, ok, detail=""):
    PASS.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{'  ' + detail if detail else ''}")


print("\n1. ANALYTIC CASES")

# identical orientations
e = rng.uniform(0, np.pi, (500, 3)); e[:, 1] /= 2
q = euler_to_quat(e)
check("identical orientations give 0 deg",
      np.allclose(disorientation_angle(q, q), 0, atol=1e-6))

# 90 deg about [001] is a cubic symmetry operation -> must reduce to 0
q90 = np.array([[np.cos(np.pi/4), 0, 0, np.sin(np.pi/4)]])
check("90 deg about [001] reduces to 0 deg under cubic symmetry",
      np.isclose(disorientation_angle(np.array([[1.0, 0, 0, 0]]), q90)[0], 0, atol=1e-6))

# 60 deg about [111] is the Sigma 3 twin -> must survive as 60 deg
ax = np.array([1, 1, 1]) / np.sqrt(3)
t = np.radians(60)
qs3 = np.concatenate([[np.cos(t/2)], np.sin(t/2) * ax])[None, :]
a = disorientation_angle(np.array([[1.0, 0, 0, 0]]), qs3)[0]
check("Sigma3 twin (60 deg about <111>) is preserved", np.isclose(a, 60.0, atol=1e-6),
      f"got {a:.6f} deg")

# maximum possible disorientation for cubic is 62.8 deg
big = disorientation_angle(euler_to_quat(rng.uniform(0, 2*np.pi, (20000, 3))),
                           euler_to_quat(rng.uniform(0, 2*np.pi, (20000, 3))))
check("no disorientation exceeds the cubic maximum of 62.8 deg",
      big.max() <= 62.81, f"observed max {big.max():.3f} deg")

# the 24 operators form a closed group
prod = qmul(CUBIC[:, None, :], CUBIC[None, :, :]).reshape(-1, 4)
# canonical sign: q and -q are the same rotation. Keying on w alone is unstable
# for the 180-degree operators where w == 0, so fall through to the first
# component that is not numerically zero.
def canon(q):
    q = np.round(q, 9) + 0.0
    for k in range(4):
        nz = np.abs(q[:, k]) > 1e-9
        flip = nz & (q[:, k] < 0)
        q[flip] *= -1
        q[nz] = q[nz]
        if nz.all():
            break
    return q
prod = canon(prod)
uniq = np.unique(np.round(prod, 9), axis=0)
check("the 24 symmetry operators form a closed group", len(uniq) == 24,
      f"{len(uniq)} distinct products")


print("\n2. AGREEMENT WITH orix (independent implementation)")
import warnings; warnings.filterwarnings("ignore")
from orix.quaternion import Rotation, Misorientation
from orix.quaternion.symmetry import Oh

def orix_disorientation(ea, eb):
    """orix reference. Two things must be right or the comparison is meaningless:
    the Misorientation must carry (Oh, Oh) -- composing two Orientations yields
    symmetry C1 by default, which silently skips the symmetry reduction -- and
    the composition order must match ours (crystal2lab with ~a*b)."""
    ra = Rotation.from_euler(ea, direction="crystal2lab")
    rb = Rotation.from_euler(eb, direction="crystal2lab")
    return np.degrees(Misorientation(~ra * rb, symmetry=(Oh, Oh)).reduce().angle)

ea = rng.uniform(0, np.pi, (3000, 3)); ea[:, 1] /= 2
eb = ea + rng.normal(0, np.radians(3), ea.shape)      # small, KAM-like differences
ref = orix_disorientation(ea, eb)
mine = disorientation_angle(euler_to_quat(ea), euler_to_quat(eb), two_sided=True)
check("small misorientations match orix", np.allclose(mine, ref, atol=1e-6),
      f"max diff {np.abs(mine-ref).max():.2e} deg")

ea = np.column_stack([rng.uniform(0,2*np.pi,3000), rng.uniform(0,np.pi,3000), rng.uniform(0,2*np.pi,3000)])
eb = np.column_stack([rng.uniform(0,2*np.pi,3000), rng.uniform(0,np.pi,3000), rng.uniform(0,2*np.pi,3000)])
ref = orix_disorientation(ea, eb)
mine = disorientation_angle(euler_to_quat(ea), euler_to_quat(eb), two_sided=True)
check("arbitrary misorientations match orix", np.allclose(mine, ref, atol=1e-6),
      f"max diff {np.abs(mine-ref).max():.2e} deg")


print("\n3. IS ONE-SIDED SYMMETRY (24x) SAFE INSTEAD OF TWO-SIDED (576x)?")
for label, spread in (("small (KAM/GROD regime, <5 deg)", 3.0),
                      ("moderate (<15 deg)", 10.0),
                      ("arbitrary (grain boundaries)", None)):
    ea = rng.uniform(0, 2*np.pi, (4000, 3)); ea[:, 1] /= 2
    eb = (ea + rng.normal(0, np.radians(spread), ea.shape)) if spread else \
         np.column_stack([rng.uniform(0, 2*np.pi, 4000),
                          rng.uniform(0, np.pi, 4000),
                          rng.uniform(0, 2*np.pi, 4000)])
    qa, qb = euler_to_quat(ea), euler_to_quat(eb)
    one = disorientation_angle(qa, qb, two_sided=False)
    two = disorientation_angle(qa, qb, two_sided=True)
    d = np.abs(one - two)
    print(f"  {label:<38} max diff {d.max():8.4f} deg   disagreeing {100*(d>1e-6).mean():5.1f}%")


print("\n4. BRUTE-FORCE GROUND TRUTH FROM ROTATION MATRICES")
# The strongest check: rebuild the answer with a completely different
# representation (3x3 matrices, explicit double loop over all 576 symmetry
# pairs, trace formula for the angle). No quaternions anywhere.
import itertools
def euler_to_mat(e):
    p1,P,p2 = e
    c1,s1,c,s,c2,s2 = np.cos(p1),np.sin(p1),np.cos(P),np.sin(P),np.cos(p2),np.sin(p2)
    return np.array([[ c1*c2 - s1*s2*c,  s1*c2 + c1*s2*c,  s2*s],
                     [-c1*s2 - s1*c2*c, -s1*s2 + c1*c2*c,  c2*s],
                     [ s1*s,            -c1*s,             c   ]])
SYM=[]
for perm in itertools.permutations(range(3)):
    for sg in itertools.product([1,-1],repeat=3):
        M=np.zeros((3,3))
        for i,j in enumerate(perm): M[i,j]=sg[i]
        if np.isclose(np.linalg.det(M),1.0): SYM.append(M)
SYM=np.array(SYM)
def brute(eA,eB):
    dg = euler_to_mat(eA) @ euler_to_mat(eB).T
    return min(np.degrees(np.arccos(np.clip((np.trace(Si@dg@Sj)-1)/2,-1,1)))
               for Si in SYM for Sj in SYM)

ea = np.column_stack([rng.uniform(0,2*np.pi,120), rng.uniform(0,np.pi,120), rng.uniform(0,2*np.pi,120)])
eb = np.column_stack([rng.uniform(0,2*np.pi,120), rng.uniform(0,np.pi,120), rng.uniform(0,2*np.pi,120)])
ref = np.array([brute(a,b) for a,b in zip(ea,eb)])
for lbl, ts in (("two-sided (576)", True), ("one-sided (24)", False)):
    mine = disorientation_angle(euler_to_quat(ea), euler_to_quat(eb), two_sided=ts)
    check(f"matches brute-force matrices, {lbl}", np.allclose(mine, ref, atol=1e-9),
          f"max diff {np.abs(mine-ref).max():.2e} deg")


print("\n5. IS ONE-SIDED SYMMETRY (24x) SAFE INSTEAD OF TWO-SIDED (576x)?")
worst = 0.0
for label, spread in (("small (KAM/GROD regime, <5 deg)", 3.0),
                      ("moderate (<15 deg)", 10.0),
                      ("arbitrary (grain boundaries)", None)):
    ea = np.column_stack([rng.uniform(0,2*np.pi,6000), rng.uniform(0,np.pi,6000), rng.uniform(0,2*np.pi,6000)])
    eb = (ea + rng.normal(0, np.radians(spread), ea.shape)) if spread else \
         np.column_stack([rng.uniform(0,2*np.pi,6000), rng.uniform(0,np.pi,6000), rng.uniform(0,2*np.pi,6000)])
    qa, qb = euler_to_quat(ea), euler_to_quat(eb)
    d = np.abs(disorientation_angle(qa,qb,two_sided=False) - disorientation_angle(qa,qb,two_sided=True))
    worst = max(worst, d.max())
    print(f"  {label:<38} max diff {d.max():.2e} deg")
check("one-sided symmetry is equivalent -> 24x cheaper is safe", worst < 1e-9,
      f"worst {worst:.2e} deg over 18,000 pairs")


print("\n6. GOS RECOVERED FROM A GRAIN WITH AN EXACTLY PLANTED ANSWER")
# Build a grain by rotating a known centre by known angles about random axes.
# Then GROD must come back as those exact angles and GOS as their mean.
qc = euler_to_quat(np.array([[0.7, 0.5, 1.9]]))[0]
n = 4000
axes = rng.normal(size=(n,3)); axes /= np.linalg.norm(axes,axis=1,keepdims=True)
planted = rng.uniform(0.0, 6.0, n)                     # degrees
t = np.radians(planted)/2
qrel = np.column_stack([np.cos(t), np.sin(t)[:,None]*axes])
qpix = qmul(np.broadcast_to(qc,(n,4)), qrel)
qpix *= np.where(qpix[:,:1]<0,-1,1)

qm = grain_mean_quat(qpix)
centre_err = disorientation_angle(qm[None,:], qc[None,:])[0]
# The recovered centre cannot be exact: the pixel axes are random, so the
# sample mean wanders from the true centre by roughly spread/sqrt(n). Test
# against that statistical bound rather than an arbitrary constant.
bound = 3.0 * planted.std() / np.sqrt(n)
check("grain mean orientation recovers the planted centre", centre_err < bound,
      f"off by {centre_err:.4f} deg, 3-sigma sampling bound {bound:.4f} deg")

grod = disorientation_angle(qpix, np.broadcast_to(qm,(n,4)))
check("GROD recovers the planted per-pixel angles",
      np.abs(grod - planted).mean() < 0.05,
      f"mean abs error {np.abs(grod-planted).mean():.4f} deg")
check("GOS recovers the planted mean",
      abs(grod.mean() - planted.mean()) < 0.05,
      f"planted {planted.mean():.4f} deg, recovered {grod.mean():.4f} deg")


print("\n7. SEGMENTATION AND THE AREA-WEIGHTING IDENTITY")
ny, nx = 120, 160
labels_true = np.zeros((ny,nx),int)
labels_true[:, nx//3:2*nx//3] = 1
labels_true[:, 2*nx//3:] = 2
quats = np.zeros((ny*nx,4))
for g in range(3):
    m = labels_true.ravel()==g
    base = np.array([rng.uniform(0,2*np.pi), rng.uniform(0,np.pi/2), rng.uniform(0,2*np.pi)])
    quats[m] = euler_to_quat(base + rng.normal(0, np.radians([0.5,2.0,4.0][g]/1.2), (m.sum(),3)))
valid = np.ones(ny*nx,bool)
lab = segment_grains(quats,(ny,nx),valid,threshold_deg=10.0,min_pixels=10)
check("segmentation recovers 3 grains", lab.max()+1==3, f"found {lab.max()+1}")
check("segmentation assigns >99% of pixels correctly",
      (lab==labels_true.ravel()).mean()>0.99, f"{100*(lab==labels_true.ravel()).mean():.2f}%")
grod2, gos2 = grod_and_gos(quats, lab)
counts = np.bincount(lab[lab>=0], minlength=lab.max()+1)
check("area-weighted mean GOS equals the pixel mean of GROD",
      np.isclose(np.average(gos2,weights=counts), np.nanmean(grod2), atol=1e-9),
      f"{np.average(gos2,weights=counts):.9f} vs {np.nanmean(grod2):.9f}")
k = kam(quats,(ny,nx),valid,ceiling_deg=5.0)
means = [np.nanmean(k[labels_true.ravel()==g]) for g in range(3)]
check("KAM increases with planted deformation", means[0]<means[1]<means[2],
      f"{np.round(means,3)}")

print("\n8. GRAIN MEAN WHEN PIXELS ARE STORED IN SCATTERED SYMMETRY VARIANTS")
# Real EBSD software stores each pixel in whichever symmetry variant the
# indexing happened to return. The grain mean must be invariant to that.
# Getting the symmetry side wrong (S.q instead of q.S) passes every test
# built from a single reference orientation, and fails only here.
qc = euler_to_quat(np.array([[0.7,0.5,1.9]]))[0]
n = 500
ax = rng.normal(size=(n,3)); ax /= np.linalg.norm(ax,axis=1,keepdims=True)
th = np.abs(rng.normal(0, 3.0, n)); t = np.radians(th)/2
qg = qmul(np.broadcast_to(qc,(n,4)), np.column_stack([np.cos(t), np.sin(t)[:,None]*ax]))
qs = qmul(qg, CUBIC[rng.integers(0,24,n)])
qs *= np.where(qs[:,:1] < 0, -1, 1)

check("q.S is a symmetry equivalent (disorientation 0)",
      disorientation_angle(qg, qs).max() < 1e-6,
      f"max {disorientation_angle(qg, qs).max():.2e} deg")
check("S.q is NOT a symmetry equivalent (side matters)",
      disorientation_angle(qg, qmul(CUBIC[rng.integers(1,24,n)], qg)).max() > 1.0)

m = grain_mean_quat(qs)
rec = disorientation_angle(qs, np.broadcast_to(m,(n,4))).mean()
check("GOS is invariant to which variant each pixel is stored in",
      abs(rec - th.mean()) < 0.2, f"true {th.mean():.3f}, recovered {rec:.3f} deg")


print("\n9. OPTIMISED GRAIN MEAN == ORIGINAL VALIDATED ALGORITHM")
# ebsd_core v1.1 computes the grain mean faster (symmetry variants formed once,
# medoid distances by dot products). The ORIGINAL algorithm, validated in
# Stage 0, is kept verbatim below as the reference. The two must agree on hard
# cases: scattered symmetry variants AND misindexed outlier pixels (Error 2).
def _grain_mean_reference(q, iters=6):
    n = len(q)
    if n == 1:
        return q[0]
    k = min(n, 64)
    sub = q[np.linspace(0, n - 1, k).astype(int)]
    D = np.array([disorientation_angle(np.broadcast_to(s, (k, 4)), sub) for s in sub])
    ref = sub[np.median(D, axis=1).argmin()]
    for _ in range(iters):
        cand = qmul(q[:, None, :], CUBIC[None, :, :])
        dots = np.abs(np.einsum('nsk,k->ns', cand, ref))
        best = cand[np.arange(n), dots.argmax(axis=1)]
        best *= np.where(np.einsum('nk,k->n', best, ref)[:, None] < 0, -1.0, 1.0)
        dev = disorientation_angle(q, np.broadcast_to(ref, (n, 4)))
        keep = dev <= max(10.0, 3.0 * np.median(dev))
        if keep.sum() < 3:
            keep = np.ones(n, bool)
        m = best[keep].mean(axis=0)
        ref = m / np.linalg.norm(m)
    return ref

worst = 0.0
for trial in range(40):
    n = int(rng.integers(2, 900))
    qc = euler_to_quat(rng.uniform(0, 2*np.pi, (1, 3)))[0]
    ax = rng.normal(size=(n, 3)); ax /= np.linalg.norm(ax, axis=1, keepdims=True)
    t = np.radians(np.abs(rng.normal(0, rng.uniform(0.5, 6), n))) / 2
    qg = qmul(np.broadcast_to(qc, (n, 4)), np.column_stack([np.cos(t), np.sin(t)[:, None]*ax]))
    bad = rng.random(n) < 0.03                              # misindexed pixels
    qg[bad] = euler_to_quat(rng.uniform(0, 2*np.pi, (bad.sum(), 3)))
    qs = qmul(qg, CUBIC[rng.integers(0, 24, n)]); qs *= np.where(qs[:, :1] < 0, -1, 1)
    a = disorientation_angle(qs, np.broadcast_to(grain_mean_quat(qs), (n, 4))).mean()
    b = disorientation_angle(qs, np.broadcast_to(_grain_mean_reference(qs), (n, 4))).mean()
    worst = max(worst, abs(a - b))
check("optimised grain mean reproduces the original algorithm", worst < 1e-8,
      f"worst GOS difference {worst:.1e} deg over 40 grains with outliers")

print(f"\n{'='*70}\n  {sum(PASS)}/{len(PASS)} checks passed\n{'='*70}")
