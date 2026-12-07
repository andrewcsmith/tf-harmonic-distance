"""
Pruning study: drop every candidate that is not a local minimum of the loss
surface at a small curve c_min, then ask what that does at larger c.

A candidate j = (p_j, h_j) is a local minimum of  min_k SD_k(x)  at curve c
iff no other candidate undercuts it at its own vertex:  min_k SD_k(p_j) >= h_j.
Dominance  2^h_k |p_j - p_k|^2 / c + h_k < h_j  only gets easier as c grows,
so minima(c) is a subset of minima(c_min) for every c >= c_min.

usage: prune.py PRIME_LIMITS HD_LIMIT DIMS [polar]
"""
import sys, json, time
import numpy as np
import tensorflow as tf
for g in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(g, True)
import harmonic_distance as hd
from fast import Tables

F = tf.float64
TOL = 1e-9


def space(prime_limits, hd_limit, D, polar):
    vs = hd.vectors.VectorSpace(prime_limits=prime_limits, hd_limit=hd_limit, dimensions=1, materialize="none")
    tb = Tables(vs.vectors.numpy())
    grids = np.meshgrid(*[tb.pd1] * D, indexing="ij")
    pds = np.stack([g.reshape(-1) for g in grids], -1)
    if polar:
        pds = hd.utilities.transform_to_unit_circle(pds).numpy()
    return tb, pds, tb.hds(D).reshape(-1)


@tf.function(reduce_retracing=True)
def _chunk_loss(pds, hds, x, c):
    d2 = tf.zeros([tf.shape(pds)[0], tf.shape(x)[0]], dtype=F)
    for d in range(pds.shape[1]):
        d2 += tf.square(pds[:, d][:, None] - x[:, d][None, :])
    scaled = tf.exp(hds * np.log(2.0))[:, None] * d2 / c + hds[:, None]
    return tf.reduce_min(scaled, 0), tf.argmin(scaled, 0, output_type=tf.int64)


def surface(pds, hds, x, c, budget=1.5e8):
    """loss + winner index of the candidate set (pds, hds) at points x."""
    B = max(1, int(budget // len(hds)))
    pds_t = tf.constant(pds, shape=pds.shape, dtype=F); hds_t = tf.constant(hds, dtype=F)
    c_t = tf.constant(c, dtype=F)
    vals, idx = [], []
    for s in range(0, len(x), B):
        v, i = _chunk_loss(pds_t, hds_t, tf.constant(x[s:s + B], dtype=F), c_t)
        vals.append(v.numpy()); idx.append(i.numpy())
    return np.concatenate(vals), np.concatenate(idx)


def minima(pds, hds, c):
    """boolean mask over candidates: is a local minimum at curve c."""
    v, _ = surface(pds, hds, pds, c)
    return v >= hds - TOL


if __name__ == "__main__":
    pl = [int(v) for v in sys.argv[1].split(",")]; hdl = float(sys.argv[2]); D = int(sys.argv[3])
    polar = len(sys.argv) > 4 and sys.argv[4] == "polar"
    tb, pds, hds = space(pl, hdl, D, polar)
    N = len(hds)
    print(f"# space prime_limits={pl} hd_limit={hdl} D={D} polar={polar}: V={tb.V} N={N}")
    import os
    cs = [float(v) for v in os.environ.get("PRUNE_CS", "1e-5,1e-4,3e-4,1e-3,3e-3,5e-3,1e-2,3e-2").split(",")]
    full = {}
    t = time.perf_counter()
    for c in cs:
        full[c] = minima(pds, hds, c)
    print(f"# minima scans: {time.perf_counter() - t:.1f}s")
    print("minima_by_c", json.dumps({c: int(m.sum()) for c, m in full.items()}))
    rng = np.random.default_rng(0)
    lo, hi = pds.min(), pds.max()
    xs = rng.uniform(lo, hi, size=[20000, D])
    for cmin in [c for c in (1e-4, 1e-3) if c in cs]:
        keep = full[cmin]
        kp, kh = pds[keep], hds[keep]
        kidx = np.flatnonzero(keep)
        print(f"prune@c_min={cmin}: keep {keep.sum()} / {N} = {keep.mean():.2%}; max kept hd {kh.max():.2f} (space max {hds.max():.2f})")
        for c in [c for c in cs if c >= cmin]:
            pm = np.zeros(N, bool); pm[kidx[minima(kp, kh, c)]] = True
            spurious = int((pm & ~full[c]).sum()); missing = int((full[c] & ~pm).sum())
            lf, wf = surface(pds, hds, xs, c); lp, wp = surface(kp, kh, xs, c)
            diff = lp - lf
            # does the pruned surface's winner differ from the full one?
            changed = kidx[wp] != wf
            print(f"   c={c:<7g} minima full={int(full[c].sum()):6d} pruned={int(pm.sum()):6d} spurious={spurious} missing={missing} | "
                  f"random-point surface: {np.mean(diff > 1e-9):.2%} of points differ, max +{diff.max():.3g}, mean +{diff.mean():.3g}, min {diff.min():.1e}")
