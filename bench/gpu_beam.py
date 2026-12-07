"""
Fixed-shape beam search with an exactness certificate (float64, branch-free TF).

make_beam(tb, D, K, M, order="desc") -> fn(x[B,D], c[B], prev[B,D] int64 or None)
    returns dict(loss[B], win[B,D], cert[B], grad[B,D], U, E, emin)

Certificate: result is the exact global minimum iff U <= min(E, min_d e_d)
(e_d = (K+1)-th smallest 1-D scaled distance on axis d; E = smallest finite
lower bound dropped by the beam cap). Chords pruned only because their LB
exceeds a warm upper bound are NOT counted in E (the warm chord is itself a
candidate, so U <= that bound).
"""
import os
import numpy as np
import tensorflow as tf

F = tf.float64
INF = float("inf")


def chord_sd(idx, x, c, pd1, hd1, T, V):
    """idx [B,D] int -> true scaled distance [B] (original axis order)."""
    D = idx.shape[1]
    h = tf.reduce_sum(tf.gather(hd1, idx), 1)
    for d in range(D):
        for e in range(d + 1, D):
            h += tf.gather(T, idx[:, d] * V + idx[:, e])
    h = h / D
    q = tf.reduce_sum(tf.square(x - tf.gather(pd1, idx)), 1)
    return tf.exp(h * np.log(2.0)) * q / c + h, h


def make_beam(tb, D, K, M, order="desc"):
    V = tb.V
    pd1 = tf.constant(tb.pd1, F); hd1 = tf.constant(tb.hd1, F)
    Tf = tf.constant(tb.T.reshape(-1), F)
    ln2 = np.log(2.0)

    def fn(x, c, prev=None):
        x = tf.convert_to_tensor(x, F); c = tf.convert_to_tensor(c, F)
        B = tf.shape(x)[0]
        cc = c[:, None, None]
        sd1 = tf.exp(hd1 * ln2)[None, None, :] * tf.square(x[:, :, None] - pd1[None, None, :]) / cc + hd1
        negv, kidx = tf.math.top_k(-sd1, K + 1)            # ascending sd1
        e = -negv[:, :, K]                                  # [B,D]
        emin = tf.reduce_min(e, 1)
        kidx = kidx[:, :, :K]                               # [B,D,K]
        if order == "desc":
            perm = tf.argsort(e, axis=1, direction="DESCENDING")
        elif order == "asc":
            perm = tf.argsort(e, axis=1)
        else:
            perm = tf.tile(tf.range(D)[None, :], [B, 1])
        kidx = tf.gather(kidx, perm, batch_dims=1)          # axis-permuted
        xp = tf.gather(x, perm, batch_dims=1)
        pdK = tf.gather(pd1, kidx); hdK = tf.gather(hd1, kidx)
        d2K = tf.square(xp[:, :, None] - pdK)               # [B,D,K]
        mrem = tf.reduce_min(d2K, 2)                        # [B,D]
        # rem[:, j] = sum over axes >= j of min dist^2 (axes not yet chosen when j chosen)
        suff = tf.cumsum(mrem, axis=1, reverse=True, exclusive=True)  # sum over axes > j
        cB = c[:, None]
        # init: axis 0 children
        S = hdK[:, 0, :]; q = d2K[:, 0, :]; mx = S
        idx = kidx[:, 0, :][:, :, None]                    # [B,n,1]
        hlb = (S + (D - 1) * mx) / D
        LB = tf.exp(hlb * ln2) * (q + suff[:, 0:1]) / cB + hlb
        if prev is not None:
            Uw, _ = chord_sd(prev, x, c, pd1, hd1, Tf, V)
            Uw = Uw * (1 + 1e-12) + 1e-12
        else:
            Uw = tf.fill([B], tf.constant(INF, F))
        LB = tf.where(LB <= Uw[:, None], LB, INF)
        Edisc = tf.fill([B], tf.constant(INF, F))
        n = K

        def cut(LB, S, q, mx, idx, n, Edisc):
            keep = min(M, n)
            if n > M:
                nv, ti = tf.math.top_k(-LB, M + 1)
                Edisc = tf.minimum(Edisc, -nv[:, M])          # inf if nothing finite dropped
                ti = ti[:, :M]
                LBn = -nv[:, :M]
            else:
                ti = tf.tile(tf.range(n)[None, :], [B, 1]); LBn = LB
            g = lambda t: tf.gather(t, ti, batch_dims=1)
            return LBn, g(S), g(q), g(mx), g(idx), keep, Edisc

        LB, S, q, mx, idx, n, Edisc = cut(LB, S, q, mx, idx, n, Edisc)
        for j in range(1, D):
            hk = hdK[:, j, :][:, None, :]                  # [B,1,K]
            newS = S[:, :, None] + hk
            for t in range(j):
                newS += tf.reshape(tf.gather(Tf, idx[:, :, t][:, :, None] * V + kidx[:, j, :][:, None, :]), [B, n, K])
            newq = q[:, :, None] + d2K[:, j, :][:, None, :]
            newmx = tf.maximum(mx[:, :, None], hk)
            hlb = (newS + (D - j - 1) * newmx) / D
            lb = tf.exp(hlb * ln2) * (newq + suff[:, j][:, None, None]) / cB[:, :, None] + hlb
            lb = tf.where(tf.math.is_finite(LB)[:, :, None] & (lb <= Uw[:, None, None]), lb, INF)
            m = n * K
            lb = tf.reshape(lb, [B, m])
            newS = tf.reshape(newS, [B, m]); newq = tf.reshape(newq, [B, m]); newmx = tf.reshape(newmx, [B, m])
            par = tf.range(m) // K; chd = tf.range(m) % K
            pidx = tf.gather(idx, tf.tile(par[None, :], [B, 1]), batch_dims=1)      # [B,m,j]
            cidx = tf.gather(kidx[:, j, :], tf.tile(chd[None, :], [B, 1]), batch_dims=1)
            nidx = tf.concat([pidx, cidx[:, :, None]], 2)
            LB, S, q, mx, idx, n, Edisc = cut(lb, newS, newq, newmx, nidx, m, Edisc)
        # final: LB == true SD (rem=0, hlb = S/D) up to rounding
        h = S / D
        sd = tf.where(tf.math.is_finite(LB), tf.exp(h * ln2) * q / cB + h, INF)
        best = tf.argmin(sd, 1, output_type=tf.int32)
        Ub = tf.reduce_min(sd, 1)
        wperm = tf.gather(idx, best[:, None], batch_dims=1)[:, 0, :]     # [B,D] in permuted order
        inv = tf.argsort(perm, axis=1)
        win = tf.gather(wperm, inv, batch_dims=1)
        U = Ub
        if prev is not None:
            Uraw, _ = chord_sd(prev, x, c, pd1, hd1, Tf, V)
            use = Uraw < Ub
            U = tf.where(use, Uraw, Ub)
            win = tf.where(use[:, None], prev, win)
        bound = tf.minimum(Edisc, emin)
        cert = U <= bound
        wl, wh = chord_sd(win, x, c, pd1, hd1, Tf, V)
        pw = tf.gather(pd1, win)
        grad = 2.0 * tf.exp(wh * ln2)[:, None] * (x - pw) / c[:, None]
        return dict(loss=wl, win=win, cert=cert, grad=grad, U=U, E=Edisc, emin=emin)

    return fn


def get_tables(pl=(19, 6, 2, 1), hdl=9):
    import harmonic_distance as hd
    from fast import Tables
    vs = hd.vectors.VectorSpace(prime_limits=list(pl), hd_limit=hdl, dimensions=1, materialize="none")
    return Tables(vs.vectors.numpy())
