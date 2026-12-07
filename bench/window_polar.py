"""
Does the exact window survive the polar transform? (VectorSpace(polar=True))

In polar spaces the stored pds are T(p) = p * (|p|_inf / |p|_2), which is not
separable per voice, so window.py's 1-D test needs loosening. With
s = |p|_inf/|p|_2 in [1/sqrt(D), 1] and pds >= 0, a chord within distance rho
of the (transformed) query x must have, on every axis,
        x_d - rho <= p_d <= sqrt(D) * (x_d + rho),
with rho_i^2 = c (U - hd1[i]) / 2^hd1[i] for the vector on that axis.
The surviving product is then scored with the true transformed distance.

usage: window_polar.py PRIME_LIMITS HD_LIMIT DIMS [NPOINTS] [check]   (CPU)
"""
import os; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import sys, time, itertools
import numpy as np


def polar(p):
    linf = np.abs(p).max(-1, keepdims=True); l2 = np.sqrt((p ** 2).sum(-1, keepdims=True))
    return p * np.divide(linf, l2, out=np.zeros_like(linf), where=l2 > 0)


def unpolar(y):
    linf = np.abs(y).max(-1, keepdims=True); l2 = np.sqrt((y ** 2).sum(-1, keepdims=True))
    return y * np.divide(l2, linf, out=np.zeros_like(linf), where=linf > 0)


def score(tb, x, c, lists):
    D = len(x)
    grids = np.meshgrid(*lists, indexing="ij")
    idx = np.stack([g.reshape(-1) for g in grids], -1)                    # [n, D]
    h = tb.hd1[idx].sum(-1)
    for d, e in itertools.combinations(range(D), 2):
        h = h + tb.T[idx[:, d], idx[:, e]]
    h = h / D
    sd = np.exp2(h) * ((polar(tb.pd1[idx]) - x) ** 2).sum(-1) / c + h
    b = int(np.argmin(sd))
    return float(sd[b]), tuple(int(i) for i in idx[b]), len(idx)


def window_loss_polar(tb, x, c, m=3, stats=None):
    D = len(x)
    xr = unpolar(x[None])[0]                                              # real-space query
    sd1 = np.exp2(tb.hd1)[None, :] * (xr[:, None] - tb.pd1[None, :]) ** 2 / c + tb.hd1[None, :]
    U, _, n0 = score(tb, x, c, [np.argpartition(sd1[d], m)[:m] for d in range(D)])
    U = U * (1 + 1e-12) + 1e-12
    rho = np.sqrt(np.maximum(c * (U - tb.hd1), 0.0) / np.exp2(tb.hd1))    # [V]
    alive = tb.hd1 <= U
    lists = [np.flatnonzero(alive & (tb.pd1 >= x[d] - rho) & (tb.pd1 <= np.sqrt(D) * (x[d] + rho))) for d in range(D)]
    val, win, n1 = score(tb, x, c, lists)
    if stats is not None: stats.append(n0 + n1)
    return val, win


if __name__ == "__main__":
    import harmonic_distance as hd
    from fast import Tables
    pl = [int(v) for v in sys.argv[1].split(",")]; hdl = float(sys.argv[2]); D = int(sys.argv[3])
    npts = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    vs = hd.vectors.VectorSpace(prime_limits=pl, hd_limit=hdl, dimensions=1, materialize="none")
    tb = Tables(vs.vectors.numpy()); N = tb.V ** D
    print(f"# POLAR prime_limits={pl} hd_limit={hdl} D={D}: V={tb.V} N={N:.4g}")
    xs = polar(np.random.default_rng(0).uniform(0.0, 2.0, size=[npts, D]))
    if "check" in sys.argv:
        from prune import space, surface
        _, pds, hds = space(pl, hdl, D, True)
    for c in (0.005, 0.01):
        stats = []; t = time.perf_counter()
        res = [window_loss_polar(tb, x, c, stats=stats) for x in xs]
        dt = (time.perf_counter() - t) / npts * 1e3; n = np.array(stats)
        msg = f"c={c:<6g} chords evaluated per query: mean {n.mean():.0f}, median {np.median(n):.0f}, p99 {np.percentile(n, 99):.0f}, max {n.max()} (= {n.mean() / N:.2e} of N) | numpy {dt:.3f} ms/query"
        if "check" in sys.argv:
            L, W = surface(pds, hds, xs, c)
            flat = np.array([sum(i * tb.V ** (D - 1 - d) for d, i in enumerate(w)) for _, w in res])
            msg += f" | vs brute force: max |dloss| {np.abs(np.array([r[0] for r in res]) - L).max():.1e}, winner mismatches {int((flat != W).sum())}"
        print(msg)
