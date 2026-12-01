"""Proud trim (executor, plan rows with a part parent): a small part mounted on a panel (a handle, a knob on a drawer / door) keeps
only its Gaussians that stand proud of the parent's local front surface; the Gaussians of the parent's face that the planner's
box also caught go back to the parent.  GT-free 3D reading: local plane of the parent around the child (PCA normal, signed
towards the child), front level = 90th percentile of the parent's height over that plane under each child Gaussian."""
import numpy as np
from scipy.spatial import cKDTree

TRIM = {"eps": 0.006, "r": 0.03, "max_share": 0.25, "min_keep": 8, "min_keep_share": 0.05, "patch": 0.06}


def proud_mask(xyz, vis, child, parent, diag, cfg=None):
    """child, parent: bool masks.  Returns (keep mask (subset of child) or None when the evidence is weak, info dict)."""
    c = dict(TRIM, **(cfg or {}))
    nc, npar = int((child & vis).sum()), int((parent & vis).sum())
    info = {"n": nc}
    if nc < c["min_keep"] or npar < 30 or nc > c["max_share"] * npar:
        info["why"] = "sizes"
        return None, info
    C = xyz[child & vis]
    cen = C.mean(0)
    Pidx = np.where(parent & vis)[0]
    P = xyz[Pidx]
    near = np.linalg.norm(P - cen, axis=1) < c["patch"] * diag + np.linalg.norm(C - cen, axis=1).max()
    if near.sum() < 30:
        info["why"] = "no parent patch"
        return None, info
    Q = P[near]
    w, V = np.linalg.eigh(np.cov((Q - Q.mean(0)).T))
    n = V[:, 0]
    if w[0] > 0.25 * w[1]:                        # the parent is not a face around the child
        info["why"] = "parent patch not planar"
        return None, info
    if (cen - np.median(Q, 0)) @ n < 0:
        n = -n
    u = V[:, 1:]
    t = cKDTree(Q @ u)
    sq = Q @ n
    ci = np.where(child)[0]
    X = xyz[ci]
    nb = t.query_ball_point(X @ u, c["r"] * diag)
    ref = np.array([np.percentile(sq[i], 90) if len(i) > 3 else np.inf for i in nb])
    keep_i = (X @ n) > ref + c["eps"] * diag
    kv = int((keep_i & vis[ci]).sum())
    info.update(kept=kv, normal=np.round(n, 3).tolist())
    if kv < c["min_keep"] or kv < c["min_keep_share"] * nc:
        info["why"] = "too little stands proud"
        return None, info
    keep = np.zeros_like(child)
    keep[ci[keep_i]] = True
    return keep, info
