"""
Prototype replacements for the hot paths in harmonic_distance.vectors /
tenney, used by the bench_* scripts. Nothing here is wired into the library.

Key identity. For a chord (v_1..v_D) of base vectors (root 1/1 implicit):

    pds[d]  = pd(v_d)                                    (separable per voice)
    hd_agg  = ( sum_d hd(v_d) + sum_{d<e} hd(v_d - v_e) ) / D

so everything about the V**D permutation space is determined by two small
tables over the V base vectors: pd1[V] and the pairwise table
T[V, V] = hd(v_i - v_j) (whose row for the 1/1 vector is hd(v_i) itself).
"""
import numpy as np
import tensorflow as tf
from harmonic_distance import PRIMES
from harmonic_distance.utilities import get_bases

F = tf.float64


def hd_aggregate_vectorized(aggregates):
    """Drop-in for tenney.hd_aggregate_graph without tf.map_fn / pow / log.
    aggregates: [N, D, P] exponents."""
    D = aggregates.shape[1]
    P = aggregates.shape[-1]
    logp = tf.constant(np.log2(PRIMES[:P]), dtype=F)
    bases = tf.constant(get_bases(D + 1), dtype=F)          # [D, pairs]
    weighted = aggregates * logp                            # [N, D, P]
    pair = tf.einsum("ndp,dk->nkp", weighted, bases)        # [N, pairs, P]
    return tf.reduce_sum(tf.abs(pair), axis=[1, 2]) / D


def pd_aggregate_vectorized(aggregates):
    P = aggregates.shape[-1]
    logp = tf.constant(np.log2(PRIMES[:P]), dtype=F)
    return tf.reduce_sum(aggregates * logp, axis=-1)


class Tables:
    """O(V^2) description of the whole permutation space."""

    def __init__(self, vectors):
        v = np.asarray(vectors, dtype=np.float64)
        logp = np.log2(PRIMES[: v.shape[-1]])
        w = v * logp
        self.V = v.shape[0]
        self.pd1 = w.sum(-1)                                        # [V]
        self.hd1 = np.abs(w).sum(-1)                                # [V]
        self.T = np.abs(w[:, None, :] - w[None, :, :]).sum(-1)      # [V, V]

    def hds(self, D, chunk_rows=None):
        """Dense aggregate-hd tensor of shape [V]*D (numpy, float64)."""
        V = self.V
        acc = np.zeros([V] * D)
        for d in range(D):
            shape = [1] * D; shape[d] = V
            acc = acc + self.hd1.reshape(shape)
            for e in range(d + 1, D):
                shape = [1] * D; shape[d] = V; shape[e] = V
                acc = acc + self.T.reshape(shape)
        return acc / D


def make_factored_loss(tables, D, polar=False, chunk=None, hd_dtype=F):
    """
    Loss + analytic gradient over the full cartesian space with NO stored
    perms and NO stored pds: only the dense hd tensor H ([V]*D, optionally
    float32) or -- when even that is too big -- nothing but the V x V table
    (chunk != None rebuilds H slab-by-slab along the first axis).

    Returns fn(x[B, D], curves[B, 1]) -> (loss[B], grad[B, D]).
    """
    V = tables.V
    pd1 = tf.constant(tables.pd1, dtype=F)
    hd1 = tf.constant(tables.hd1, dtype=F)
    T = tf.constant(tables.T, dtype=F)
    stored = chunk is None
    if stored:
        H_all = tf.constant(tables.hds(D).reshape(-1), dtype=hd_dtype)

    def slab_hd(start, count):
        # aggregate hd for first-axis rows [start, start+count): [count, V, ...]
        idx = tf.range(start, start + count)
        acc = tf.reshape(tf.gather(hd1, idx), [count] + [1] * (D - 1))
        for e in range(1, D):
            shape = [1] * D; shape[e] = V
            acc = acc + tf.reshape(hd1, shape)
            shape = [count] + [1] * (D - 1); shape[e] = V
            acc = acc + tf.reshape(tf.gather(T, idx), shape)
            for f in range(e + 1, D):
                shape = [1] * D; shape[e] = V; shape[f] = V
                acc = acc + tf.reshape(T, shape)
        return tf.reshape(acc / D, [-1])

    def slab_pds(start, count):
        cols = []
        for d in range(D):
            shape = [1] * D
            if d == 0:
                shape[0] = count; col = tf.reshape(pd1[start:start + count], shape)
            else:
                shape[d] = V; col = tf.reshape(pd1, shape)
            cols.append(tf.reshape(tf.broadcast_to(col, [count] + [V] * (D - 1)), [-1]))
        pds = tf.stack(cols, -1)
        if polar:
            linf = tf.reduce_max(tf.abs(pds), -1, keepdims=True)
            l2 = tf.sqrt(tf.reduce_sum(tf.square(pds), -1, keepdims=True))
            pds = pds * tf.math.divide_no_nan(linf, l2)
        return pds

    def dist2(start, count, x, curves):
        # [rows, B] squared distance / c, built separably (no [N, B, D] tensor)
        if polar:
            pds = slab_pds(start, count)
            return tf.reduce_sum(tf.square(pds[:, None, :] - x[None]) / curves[None], -1)
        acc = None
        for d in range(D):
            src = pd1[start:start + count] if d == 0 else pd1
            a = tf.square(src[:, None] - x[None, :, d]) / curves[None, :, 0]   # [n_d, B]
            shape = [1] * D + [a.shape[1]]; shape[d] = a.shape[0] if d else count
            a = tf.reshape(a, shape)
            acc = a if acc is None else acc + a
        return tf.reshape(acc, [-1, x.shape[0]])

    step = V if stored else int(chunk)
    inner = V ** (D - 1)

    @tf.function
    def fn(x, curves):
        B = x.shape[0]
        best = tf.fill([B], tf.constant(np.inf, dtype=F))
        best_idx = tf.zeros([B], dtype=tf.int64)
        for start in range(0, V, step):
            count = min(step, V - start)
            if stored:
                h = tf.cast(H_all[start * inner:(start + count) * inner], F)
            else:
                h = slab_hd(start, count)
            scaled = tf.exp(h * np.log(2.0))[:, None] * dist2(start, count, x, curves) + h[:, None]
            vals = tf.reduce_min(scaled, 0)
            idx = tf.argmin(scaled, 0, output_type=tf.int64) + start * inner
            better = vals < best
            best = tf.where(better, vals, best)
            best_idx = tf.where(better, idx, best_idx)
        # analytic gradient at the winner (envelope theorem)
        digits = tf.stack([(best_idx // V ** p) % V for p in reversed(range(D))], -1)
        wp = tf.gather(pd1, digits)                                   # [B, D]
        if polar:
            linf = tf.reduce_max(tf.abs(wp), -1, keepdims=True)
            l2 = tf.sqrt(tf.reduce_sum(tf.square(wp), -1, keepdims=True))
            wp = wp * tf.math.divide_no_nan(linf, l2)
        wh = tf.reduce_sum(tf.gather(hd1, digits), -1)
        for d in range(D):
            for e in range(d + 1, D):
                wh += tf.gather_nd(T, tf.stack([digits[:, d], digits[:, e]], -1))
        wh = wh / D
        grad = 2.0 * tf.exp(wh * np.log(2.0))[:, None] * (x - wp) / curves
        return best, grad, best_idx

    return fn
