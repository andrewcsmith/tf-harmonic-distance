"""
Exact windowed loss: evaluate only the chords that can possibly win.

For a chord k = (i_1..i_D) with aggregate hd h_k and any upper bound
U >= loss(x):   k can win at x only if  2^h_k |x - p_k|^2 / c + h_k <= U.
Because the aggregate hd of a chord is >= the hd of each of its voices
(triangle inequality on hd(v_d - v_e) + hd(v_e) >= hd(v_d)), and
|x - p_k|^2 >= (x_d - p_{i_d})^2, this implies the purely 1-D test

        SD1_i(x_d) = 2^hd1[i] (x_d - pd1[i])^2 / c + hd1[i]  <=  U

for every voice d. So: (1) get U from a handful of real chords (the m best
1-D candidates per axis -> m^D chords), (2) keep, per axis, only the vectors
passing the 1-D test, (3) evaluate the product of those short lists using the
V x V table. Exact -- nothing outside the window can beat U. Needs only
pd1[V], hd1[V], T[V, V]: no perms, no pds, no hds over the V^D space.

numpy reference implementation (Cartesian, one query at a time) to measure
window sizes and verify exactness; a TF port would use dynamic-shape gathers.

usage: window.py PRIME_LIMITS HD_LIMIT DIMS [NPOINTS] [check] [bb]\n  bb: use the branch-and-bound variant (window_loss_bb)
"""
import os; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import sys, time
import numpy as np


def window_loss(tb, x, c, m=3, stats=None):
    D = len(x)
    sd1 = np.exp2(tb.hd1)[None, :] * (x[:, None] - tb.pd1[None, :]) ** 2 / c + tb.hd1[None, :]   # [D, V]

    def evaluate(lists):
        acc_h = 0.0; acc_d = 0.0
        for d, idx in enumerate(lists):
            shape = [1] * D; shape[d] = len(idx)
            acc_h = acc_h + tb.hd1[idx].reshape(shape)
            acc_d = acc_d + ((x[d] - tb.pd1[idx]) ** 2).reshape(shape)
            for e in range(d + 1, D):
                shape = [1] * D; shape[d] = len(idx); shape[e] = len(lists[e])
                acc_h = acc_h + tb.T[np.ix_(idx, lists[e])].reshape(shape)
        h = acc_h / D
        sd = np.exp2(h) * acc_d / c + h
        flat = int(np.argmin(sd))
        pos = np.unravel_index(flat, sd.shape)
        return float(sd[pos]), tuple(int(lists[d][pos[d]]) for d in range(D)), sd.size

    seed = [np.argpartition(sd1[d], m)[:m] for d in range(D)]
    U, win, n0 = evaluate(seed)
    lists = [np.flatnonzero(sd1[d] <= U) for d in range(D)]
    val, win, n1 = evaluate(lists)
    if stats is not None:
        stats.append((n0 + n1, [len(l) for l in lists]))
    return val, win


def window_loss_bb(tb, x, c, m=3, stats=None):
    """
    Branch-and-bound refinement of window_loss for higher dimensions: grow
    chords one voice at a time and drop partial chords as soon as a lower
    bound on their final scaled distance exceeds U. For a partial chord over
    voices 1..j with S_j = sum hd1 + sum pairwise T and running squared
    distance q_j, every completion has
        D * h >= S_j + (D - j) * max_{d<=j} hd1[i_d]      (triangle inequality)
        |x - p|^2 >= q_j
    so SD >= 2^hlb * q_j / c + hlb. Exact, like window_loss.
    """
    D = len(x)
    U, _ = window_loss_seed(tb, x, c, m)
    sd1 = np.exp2(tb.hd1)[None, :] * (x[:, None] - tb.pd1[None, :]) ** 2 / c + tb.hd1[None, :]
    lists = [np.flatnonzero(sd1[d] <= U) for d in range(D)]
    # tighten U once more on the best few per axis before expanding
    top = [l[np.argsort(sd1[d][l])[:6]] for d, l in enumerate(lists)]
    U = min(U, _product_min(tb, x, c, top)[0])
    U = U * (1 + 1e-12) + 1e-12      # the winner's own bound equals U up to summation order
    lists = [l[sd1[d][l] <= U] for d, l in enumerate(lists)]
    order = np.argsort([len(l) for l in lists])          # most selective axes first
    idx = lists[order[0]][:, None]                        # [n, j] vector indices
    S = tb.hd1[idx[:, 0]]; q = (x[order[0]] - tb.pd1[idx[:, 0]]) ** 2; mx = tb.hd1[idx[:, 0]]
    work = len(idx)
    for j in range(1, D):
        d = order[j]; l = lists[d]
        n, k = len(idx), len(l)
        newS = S[:, None] + tb.hd1[l][None, :]
        for e in range(j):
            newS = newS + tb.T[idx[:, e][:, None], l[None, :]]
        newq = q[:, None] + ((x[d] - tb.pd1[l]) ** 2)[None, :]
        newmx = np.maximum(mx[:, None], tb.hd1[l][None, :])
        hlb = (newS + (D - j - 1) * newmx) / D
        ok = np.exp2(hlb) * newq / c + hlb <= U
        work += n * k
        a, b = np.nonzero(ok)
        idx = np.concatenate([idx[a], l[b][:, None]], 1)
        S = newS[a, b]; q = newq[a, b]; mx = newmx[a, b]
    h = S / D
    sd = np.exp2(h) * q / c + h
    best = int(np.argmin(sd))
    win = [0] * D
    for j in range(D):
        win[order[j]] = int(idx[best, j])
    if stats is not None:
        stats.append((work + m ** D + 6 ** D, [len(l) for l in lists]))
    return float(sd[best]), tuple(win)


def _product_min(tb, x, c, lists):
    D = len(x); acc_h = 0.0; acc_d = 0.0
    for d, idx in enumerate(lists):
        shape = [1] * D; shape[d] = len(idx)
        acc_h = acc_h + tb.hd1[idx].reshape(shape)
        acc_d = acc_d + ((x[d] - tb.pd1[idx]) ** 2).reshape(shape)
        for e in range(d + 1, D):
            shape = [1] * D; shape[d] = len(idx); shape[e] = len(lists[e])
            acc_h = acc_h + tb.T[np.ix_(idx, lists[e])].reshape(shape)
    h = acc_h / D
    sd = np.exp2(h) * acc_d / c + h
    return float(sd.min()), sd.size


def window_loss_seed(tb, x, c, m=3):
    sd1 = np.exp2(tb.hd1)[None, :] * (x[:, None] - tb.pd1[None, :]) ** 2 / c + tb.hd1[None, :]
    return _product_min(tb, x, c, [np.argpartition(sd1[d], m)[:m] for d in range(len(x))])


if __name__ == "__main__":
    import harmonic_distance as hd
    from fast import Tables
    pl = [int(v) for v in sys.argv[1].split(",")]; hdl = float(sys.argv[2]); D = int(sys.argv[3])
    npts = int(sys.argv[4]) if len(sys.argv) > 4 else 500
    check = "check" in sys.argv
    if "bb" in sys.argv:
        window_loss = window_loss_bb
    vs = hd.vectors.VectorSpace(prime_limits=pl, hd_limit=hdl, dimensions=1, materialize="none")
    tb = Tables(vs.vectors.numpy())
    N = tb.V ** D
    print(f"# prime_limits={pl} hd_limit={hdl} D={D}: V={tb.V} N={N:.4g}; tables hold {(tb.T.nbytes + tb.pd1.nbytes + tb.hd1.nbytes) / 2**20:.2f} MiB "
          f"vs summaries {N * (D + 1) * 8 / 2**20:.4g} MiB, full {N * (D + 1 + D * vs.n_primes) * 8 / 2**20:.4g} MiB")
    rng = np.random.default_rng(0)
    xs = rng.uniform(0.0, 2.0, size=[npts, D])
    if check:
        from prune import space, surface
        _, pds, hds = space(pl, hdl, D, False)
    for c in (0.001, 0.005, 0.01, 0.05):
        stats = []; t = time.perf_counter()
        res = [window_loss(tb, x, c, stats=stats) for x in xs]
        dt = (time.perf_counter() - t) / npts * 1e3
        n = np.array([s[0] for s in stats])
        msg = (f"c={c:<6g} chords evaluated per query: mean {n.mean():.0f}, median {np.median(n):.0f}, p99 {np.percentile(n, 99):.0f}, max {n.max()} "
               f"(= {n.mean() / N:.2e} of N mean, {n.max() / N:.2e} worst) | numpy {dt:.3f} ms/query")
        if check:
            L, W = surface(pds, hds, xs, c)
            flat = np.array([sum(i * tb.V ** (D - 1 - d) for d, i in enumerate(w)) for _, w in res])
            err = np.abs(np.array([r[0] for r in res]) - L).max()
            msg += f" | vs brute force: max |dloss| {err:.1e}, winner mismatches {int((flat != W).sum())}"
        print(msg)
