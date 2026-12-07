"""
Verlet-style candidate list ("skin list") for the windowed harmonic-distance loss.

At a rebuild point x0 return every chord that can be the minimiser anywhere in
the ball |x - x0| <= delta.  Inside the ball the exact loss is the min over that
fixed list: a fixed-shape evaluation (see eval_np / the TF evaluator in
skin_list_bench.py).

Proven list condition (all norms Euclidean, SD_k(x) = a_k |x-p_k|^2/c + h_k,
a_k = 2^h_k):
  * pick ANY single chord j.  For |x-x0| <= delta,
        loss(x) <= SD_j(x) <= Umax := a_j (|x0-p_j| + delta)^2 / c + h_j
    (triangle inequality).  Best j = argmin of that bound (not necessarily the
    winner at x0).
  * for |x-x0| <= delta,  |x-p_k| >= r_k := max(0, |x0-p_k| - delta)
    (this is the exact minimum over the ball, so it is the tightest possible
    per-chord bound; subtracting delta per axis would be strictly weaker).
  * chord k can be a minimiser somewhere in the ball only if
        LB_k := a_k r_k^2 / c + h_k <= Umax.                          (*)
Branch-and-bound relaxations (each is <= the true r_k, so conservative):
  * partial chord over voices S with raw partial squared distance q_S:
        |x0-p_k|^2 >= q_S  =>  r_k >= max(0, sqrt(q_S) - delta)
    and the existing hd bound  D h >= S_j + (D-j) max hd1  (triangle ineq.).
    SD is increasing in both h and r, so LB(h_lb, r_lb) <= LB_k.
  * per axis (1-D):  a_i * max(0, |x0_d - pd1_i| - delta)^2 / c + hd1_i <= Umax.
Curve band: for a *fixed* chord j, both Umax(c) and LB_k(c) are affine in 1/c,
so (*) holding for k's *exclusion* at both ends c_lo, c_hi of a band means it
is excluded for every c in between.  build_list(..., c_band=(c_lo,c_hi)) keeps
k if (*) holds at either end, using one common j for Umax at both ends; the
resulting list is exact for every c in [c_lo, c_hi].
"""
import numpy as np


def _prod_eval(tb, x, c, lists, delta, ub=True):
    """best (min) upper bound over the product of per-axis lists; returns (idx tuple, UB)."""
    D = len(x)
    acc_h = 0.0; acc_d = 0.0
    for d, idx in enumerate(lists):
        shape = [1] * D; shape[d] = len(idx)
        acc_h = acc_h + tb.hd1[idx].reshape(shape)
        acc_d = acc_d + ((x[d] - tb.pd1[idx]) ** 2).reshape(shape)
        for e in range(d + 1, D):
            shape = [1] * D; shape[d] = len(idx); shape[e] = len(lists[e])
            acc_h = acc_h + tb.T[np.ix_(idx, lists[e])].reshape(shape)
    h = acc_h / D
    r = np.sqrt(acc_d) + delta
    u = np.exp2(h) * r * r / c + h
    pos = np.unravel_index(int(np.argmin(u)), u.shape)
    return tuple(int(lists[d][pos[d]]) for d in range(D)), float(u[pos])


def _chord_stats(tb, idx):
    """idx [L, D] -> (h [L], p [L, D])"""
    idx = np.asarray(idx)
    L, D = idx.shape
    S = tb.hd1[idx].sum(1)
    for d in range(D):
        for e in range(d + 1, D):
            S = S + tb.T[idx[:, d], idx[:, e]]
    return S / D, tb.pd1[idx]


def _enumerate(tb, x0, cs, Us, delta):
    """relaxed branch-and-bound; keeps chords whose relaxed LB <= U at ANY (c,U) pair.
    Returns idx [n, D] (original axis order)."""
    D = len(x0)
    a1 = np.exp2(tb.hd1)
    keep1 = []
    for d in range(D):
        r = np.maximum(np.abs(x0[d] - tb.pd1) - delta, 0.0)
        ok = np.zeros(tb.V, bool)
        for c, U in zip(cs, Us):
            ok |= a1 * r * r / c + tb.hd1 <= U
        keep1.append(np.flatnonzero(ok))
    order = np.argsort([len(l) for l in keep1], kind="stable")
    l0 = keep1[order[0]]
    idx = l0[:, None]
    S = tb.hd1[l0]; q = (x0[order[0]] - tb.pd1[l0]) ** 2; mx = tb.hd1[l0]
    for j in range(1, D):
        d = order[j]; l = keep1[d]
        newS = S[:, None] + tb.hd1[l][None, :]
        for e in range(j):
            newS = newS + tb.T[idx[:, e][:, None], l[None, :]]
        newq = q[:, None] + ((x0[d] - tb.pd1[l]) ** 2)[None, :]
        newmx = np.maximum(mx[:, None], tb.hd1[l][None, :])
        hlb = (newS + (D - j - 1) * newmx) / D
        r = np.maximum(np.sqrt(newq) - delta, 0.0)
        base = np.exp2(hlb) * r * r
        ok = np.zeros(newq.shape, bool)
        for c, U in zip(cs, Us):
            ok |= base / c + hlb <= U
        a, b = np.nonzero(ok)
        idx = np.concatenate([idx[a], l[b][:, None]], 1)
        S = newS[a, b]; q = newq[a, b]; mx = newmx[a, b]
    out = np.empty_like(idx)
    for j in range(D):
        out[:, order[j]] = idx[:, j]
    return out


def build_list(tb, x0, c, delta, c_band=None, m=4, stats=None, warm=None):
    """Exact candidate list for the ball |x-x0|<=delta. Returns (idx [L,D] int, p [L,D], h [L]).
    c_band=(c_lo, c_hi): list valid for every curve in the band (c must lie inside)."""
    x0 = np.asarray(x0, float)
    D = len(x0)
    cs = [c] if c_band is None else [float(c_band[0]), float(c_band[1])]
    cmid = c if c_band is None else float(np.sqrt(cs[0] * cs[1]))
    sd1 = np.exp2(tb.hd1)[None, :] * (x0[:, None] - tb.pd1[None, :]) ** 2 / cmid + tb.hd1[None, :]
    if warm is not None and len(warm):
        # warm start (previous list of this voice): any chord is a valid dominator, so take the
        # best upper bound among the previous chords -- tight when the voice has only drifted
        hw, pw = _chord_stats(tb, warm)
        dw = np.linalg.norm(x0[None, :] - pw, axis=1)
        ubw = np.exp2(hw) * (dw + delta) ** 2 / cmid + hw
        kw = int(np.argmin(ubw)); hj = hw[kw:kw + 1]; rj = dw[kw] + delta
    else:
        seed = [np.argpartition(sd1[d], m)[:m] for d in range(D)]
        j, _ = _prod_eval(tb, x0, cmid, seed, delta)
        hj, pj = _chord_stats(tb, np.array([j]))
        rj = np.linalg.norm(x0 - pj[0]) + delta

    def Umax(cc, hj_, rj_):
        return (2.0 ** hj_) * rj_ * rj_ / cc + hj_

    def slack(u):
        return u * (1 + 1e-12) + 1e-12

    Us = [slack(Umax(cc, hj[0], rj)) for cc in cs]
    idx = _enumerate(tb, x0, cs, Us, delta)
    n1 = len(idx)
    h, p = _chord_stats(tb, idx)
    # refine: best single dominator among the enumerated chords (at cmid), then re-filter exactly
    dist = np.linalg.norm(x0[None, :] - p, axis=1)
    ub = np.exp2(h) * (dist + delta) ** 2 / cmid + h
    jb = int(np.argmin(ub))
    Us = [slack(Umax(cc, h[jb], dist[jb] + delta)) for cc in cs]
    r = np.maximum(dist - delta, 0.0)
    ok = np.zeros(len(idx), bool)
    for cc, U in zip(cs, Us):
        ok |= np.exp2(h) * r * r / cc + h <= U
    idx, h, p = idx[ok], h[ok], p[ok]
    if stats is not None:
        stats.append(n1)
    return idx, p, h


def eval_np(p, h, x, c):
    """loss, winner position, analytic gradient from a list (numpy)."""
    d2 = ((x[None, :] - p) ** 2).sum(1)
    a = np.exp2(h)
    sd = a * d2 / c + h
    k = int(np.argmin(sd))
    return float(sd[k]), k, 2 * a[k] * (x - p[k]) / c


def load_tables(pl=(19, 6, 2, 1), hdl=9):
    import harmonic_distance as hd
    from fast import Tables
    vs = hd.vectors.VectorSpace(prime_limits=list(pl), hd_limit=float(hdl), dimensions=1, materialize="none")
    return Tables(vs.vectors.numpy())
