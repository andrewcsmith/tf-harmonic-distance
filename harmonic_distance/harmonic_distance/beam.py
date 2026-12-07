"""
Fixed-shape, branch-free TensorFlow "ball list" search with an exactness certificate.

For a point x0, a curve c and a radius delta, return every chord (one vector index per
voice) that can be the minimiser of the scaled distance

    SD_k(x) = 2^h_k |x - y_k|^2 / c + h_k          (y_k = chord position, T(p_k) when polar)

anywhere in the ball |x - x0| <= delta, from the same three tables as WindowedSpace
(pd1[V], hd1[V], pair[V, V]; chord hd h = (sum_d hd1[i_d] + sum_{d<e} pair[i_d, i_e]) / D).
It combines a beam search (keep the K best ratios per voice and the M best partial chords
per stage) with the ball condition of a Verlet "skin list", and needs no data-dependent
shapes, so it traces once and runs under XLA. Nothing here depends on WindowedSpace.

API
---
    search = make_list_search(pd1, hd1, pair, dimensions, *, polar=False, K=32, M=128,
                              L=16, jit_compile=True, order=None, return_bounds=False,
                              buckets=8, sweeps=2)
    idx, valid, certified = search(x, c, delta, warm)

  pd1, hd1 [V], pair [V, V]  numpy float64 tables (WindowedSpace.pd1 / hd1 / T).
  x      [B, D] float64      points (already in transformed coordinates when polar).
  c      [B]    float64      parabola curve per row.
  delta  [B]    float64      ball radius per row (Euclidean, same coordinates as x).
  warm   [B, D] int32        a known chord (e.g. the previous winner; vector index per
                             voice, original axis order); any entry -1/out of range = none.
  idx    [B, L, D] int32     chord vector indices, original axis order.
  valid  [B, L]  bool        which entries are real (the rest are padding, idx = 0).
  certified [B]  bool        see below.

B is dynamic (XLA compiles one program per distinct B); D, K, M, L, the tables and polar
are fixed per search function. `search` wraps a tf.function with input_signature B = None;
`search.raw` is the plain python function for embedding in another graph and
`search.jit_compile` says whether XLA is in use (jit_compile=True falls back to plain
graph mode with a warning if XLA compilation fails on the first direct call). With
return_bounds=True two more outputs are returned: Us [B] (upper bound used) and E [B]
(smallest lower bound of anything discarded); certified == valid_row & (Us <= E).
`order` is the voice order ("e_desc" default, "e_asc", "x_desc", "none"); `buckets` is the
number of s-buckets used when polar; `sweeps` the coordinate-descent sweeps that polish the
initial upper bound.

Contract. When certified[b] is True, the valid entries of idx[b] contain EVERY chord that
can attain the minimum of SD over the ball |x - x[b]| <= delta[b] at curve c[b] (with
delta = 0 the list contains the exact global winner at x, ties included). When False the
list may be incomplete and the caller must fall back to an exact search. The list may
contain extra chords and has no duplicates. If warm is given it is always present, in slot
0. Rows with non-finite x, non-finite or non-positive c, or non-finite or negative delta are
certified=False with all-invalid lists and never affect other rows.

Proof sketch (distances Euclidean, a_k = 2^h_k)
-----------------------------------------------
  * Upper bound. For ANY chord j and |x - x0| <= delta, loss(x) <= SD_j(x) <=
    Umax_j = a_j (|x0 - y_j| + delta)^2 / c + h_j. Us = min over the greedy per-voice
    chord, its coordinate-descent polish, the warm chord and every completed beam chord,
    inflated by (1 + 1e-9) + 1e-9 so rounding can never make it too small.
  * Lower bound. Chord k can be the minimiser somewhere in the ball only if
    LB_k = a_k relu(|x0 - y_k| - delta)^2 / c + h_k <= Us. The list is the completed chords
    with LB <= Us (smallest LB first; the warm chord takes slot 0).
  * Discards, each bounded below by a quantity <= LB of everything it could lead to; E is
    the minimum of them and certified = (Us <= E):
      - ratio i at voice d outside the per-voice top K (ranked by the relaxed 1-D bound
        a_i relu(dt_i - delta)^2/c + hd1_i): any chord using it has LB >= that bound
        >= e_d, the (K+1)-th value (h >= hd1_i by the triangle inequality);
      - partial chords cut by the M cap: any completion has LB >= the partial's LB, so
        E <= the (M+1)-th smallest partial LB;
      - qualifying complete chords beyond the L slots: E <= LB of the first left out (and
        of the (L+1)-th of any single polar bucket row, which is conservative);
      - partial chords with LB > Us0 (initial upper bound) and K-list entries whose 1-D
        bound exceeds Us0 are dropped silently: nothing they lead to can qualify.
  * Partial chords (voices S chosen, F free): D h >= S + F max_{S} hd1 (hd1_f + pair_fm >=
    hd1_m). Cartesian: |x - p|^2 >= q_S + sum over free voices of the minimum over their
    K-list of the squared 1-D distance (voices outside the list are the e_d case), and
    LB uses relu(sqrt(.) - delta).

Polar bounds (polar=True)
-------------------------
The per-axis bound is not valid since y = T(p) = p |p|_inf / |p|_2 = s p with s =
|y|_inf / |y|_2 in [1/sqrt(D), 1] depends on the whole chord. But for a FIXED s-interval
[sa, sb], y_d = s p_d lies in [sa p_d, sb p_d], so |y - x|^2 >= sum_d dist^2(x_d, [sa p_d,
sb p_d]) is separable again and the Cartesian beam applies with that per-voice distance.
  * Every chord with LB <= Us0 has |y - x| <= rho = delta + sqrt(c Us0) (a >= 1), hence
    s(y) lies in [(|x|_inf - rho)_+ / (|x|_2 + rho), (|x|_inf + rho) / (|x|_2 - rho)]
    (clipped to [1/sqrt(D), 1], widened by 1e-9 relative): that window is split into
    `buckets` equal s-intervals and one Cartesian-style beam is run per (row, bucket) in
    parallel (B * buckets rows). A chord qualifies in the bucket containing its own s, where
    its partial bounds are valid, so it is either listed or counted in that row's E;
    certified needs Us <= min over buckets of E. Rows may find the same chord: lists are
    merged and de-duplicated by flat id.
  * A single ratio additionally has |y - x| >= |y| - |x| >= |p_i| - |x| (|y|_2 = |p|_inf >=
    |p_i|), used (max, never added) in the 1-D ranking bound.
  * Complete chords are scored directly from T(p), so there is no cancellation anywhere;
    partial bounds are plain sums of squares of interval distances.
(The earlier cos-theta / quadratic bounds of windowed._rung_polar were also implemented and
tested; they certified far less often at D = 6, see the final report.)

Bounds containing NaN are replaced by 0 (never prunes; counts as a low discard), never by
infinity.
"""
import numpy as np
import tensorflow as tf

F = tf.float64
_INF = float("inf")
_LN2 = float(np.log(2.0))
_SLACK_REL = 1e-9
_SLACK_ABS = 1e-9
_ID_BASE = 1 << 62


def _to_circle(p):
    """T(p) = p |p|_inf / |p|_2 along the last axis (T(0) = 0)."""
    linf = tf.reduce_max(tf.abs(p), -1, keepdims=True)
    l2 = tf.sqrt(tf.reduce_sum(tf.square(p), -1, keepdims=True))
    return p * tf.math.divide_no_nan(linf, l2)


def make_list_search(pd1, hd1, pair, dimensions, *, polar=False, K=32, M=128, L=16,
                     jit_compile=True, order=None, return_bounds=False, buckets=8, sweeps=2):
    pd1 = np.asarray(pd1, np.float64).reshape(-1)
    hd1 = np.asarray(hd1, np.float64).reshape(-1)
    pair = np.asarray(pair, np.float64)
    V = int(pd1.shape[0])
    D = int(dimensions)
    K, M, L = int(K), int(M), int(L)
    if D < 1 or K < 1 or M < 1 or L < 1:
        raise ValueError("dimensions, K, M and L must be >= 1")
    if hd1.shape != (V,) or pair.shape != (V, V):
        raise ValueError("tables must have shapes [V], [V], [V, V]")
    if float(V) ** D >= _ID_BASE:
        raise ValueError("V ** dimensions must fit in int64")
    polar = bool(polar)
    G = max(int(buckets), 1) if polar else 1
    if order is None:
        order = "e_desc"
    if order not in ("e_desc", "e_asc", "x_desc", "none"):
        raise ValueError(f"unknown order {order!r}")
    Ke = min(K, V)
    inv_sqrt_d = 1.0 / np.sqrt(D)

    pd_t = tf.constant(pd1, F)
    hd_t = tf.constant(hd1, F)
    a1_t = tf.constant(np.exp2(hd1), F)
    T_t = tf.constant(pair.reshape(-1), F)
    apd_t = tf.constant(np.abs(pd1), F)
    radix = tf.constant([V ** (D - 1 - d) for d in range(D)], tf.int64)
    inf_like = lambda t: tf.fill(tf.shape(t), tf.constant(_INF, F))

    def e2(h):
        return tf.exp(h * _LN2)

    def nan0(t):
        return tf.where(tf.math.is_nan(t), tf.zeros_like(t), t)

    def nan_inf(t):
        return tf.where(tf.math.is_nan(t), inf_like(t), t)

    def chord_h(idx):
        """Aggregate hd of whole chords idx [..., D] (int32)."""
        hs = tf.reduce_sum(tf.gather(hd_t, idx), -1)
        for d in range(D):
            for e in range(d + 1, D):
                hs += tf.gather(T_t, idx[..., d] * V + idx[..., e])
        return hs / D

    def chord_umax(idx, x, c, delta):
        """Umax_j = a_j (|x - y_j| + delta)^2 / c + h_j for whole chords idx [B, D]."""
        h = chord_h(idx)
        y = tf.gather(pd_t, idx)
        if polar:
            y = _to_circle(y)
        dist = tf.sqrt(tf.reduce_sum(tf.square(x - y), 1))
        return nan_inf(e2(h) * tf.square(dist + delta) / c + h)

    def polish(idx, x, c):
        """Coordinate descent on real chords (best vector per voice given the others)."""
        ar = tf.range(V)
        eye = np.eye(D, dtype=bool)
        for _ in range(int(sweeps)):
            for d in range(D):
                oth = [idx[:, e] for e in range(D) if e != d]
                S_rest = tf.zeros_like(x[:, 0])
                for a, o in enumerate(oth):
                    S_rest += tf.gather(hd_t, o)
                    for o2 in oth[a + 1:]:
                        S_rest += tf.gather(T_t, o * V + o2)
                hC = S_rest[:, None] + hd_t[None, :]
                for o in oth:
                    hC += tf.gather(T_t, o[:, None] * V + ar[None, :])
                hC = hC / D                                               # [B, V]
                p = tf.gather(pd_t, idx)
                cand = tf.where(eye[d][None, None, :], pd_t[None, :, None], p[:, None, :])
                if polar:
                    cand = _to_circle(cand)
                sd = e2(hC) * tf.reduce_sum(tf.square(cand - x[:, None, :]), 2) / c[:, None] + hC
                best = tf.cast(tf.argmin(nan_inf(sd), 1), tf.int32)
                idx = tf.where(eye[d][None, :], best[:, None], idx)
        return idx

    def voice_bounds(x, c, delta, sa, sb):
        """
        Relaxed 1-D bounds for rows (x [R, D], c, delta [R]) and s-interval [sa, sb] [R]
        (y_d = s p_d for s in the interval; sa = sb = 1 is the Cartesian case):
        returns sd1 [R, D, V] (bound on SD of any chord using ratio i at voice d) and the
        per-voice squared distances d2 [R, D, V] that add up over voices.
        """
        xd = x[:, :, None]
        a = sa[:, None, None] * pd_t
        b = sb[:, None, None] * pd_t
        lo = tf.minimum(a, b)
        hi = tf.maximum(a, b)
        dc = tf.maximum(tf.maximum(lo - xd, xd - hi), 0.0)
        dt = dc
        if polar:
            r = tf.sqrt(tf.reduce_sum(tf.square(x), 1))
            dt = tf.maximum(dc, tf.maximum(apd_t - r[:, None, None], 0.0))
        rl = tf.maximum(dt - delta[:, None, None], 0.0)
        sd1 = a1_t * tf.square(rl) / c[:, None, None] + hd_t
        return sd1, tf.square(dc)

    def core(x, c, delta, warm):
        x = tf.convert_to_tensor(x, F)
        c = tf.convert_to_tensor(c, F)
        delta = tf.convert_to_tensor(delta, F)
        warm = tf.cast(warm, tf.int32)
        B = tf.shape(x)[0]
        inf_b = tf.fill([B], tf.constant(_INF, F))

        valid = (tf.reduce_all(tf.math.is_finite(x), 1) & tf.math.is_finite(c) & (c > 0)
                 & tf.math.is_finite(delta) & (delta >= 0))
        x = tf.where(valid[:, None], x, tf.zeros_like(x))
        c = tf.where(valid, c, tf.ones_like(c))
        delta = tf.where(valid, delta, tf.zeros_like(delta))
        wvalid = valid & tf.reduce_all((warm >= 0) & (warm < V), 1)
        warm = tf.where(wvalid[:, None], warm, tf.zeros_like(warm))
        ones_b = tf.ones([B], F)

        # ---- initial upper bound: greedy chord, polished chord, warm chord --------------
        sa0 = ones_b * (inv_sqrt_d if polar else 1.0)
        sd1g, _ = voice_bounds(x, c, delta, sa0, ones_b)
        greedy = tf.cast(tf.argmin(sd1g, 2), tf.int32)                    # [B, D]
        start = tf.where(wvalid[:, None], warm, greedy)
        pol = polish(start, x, c)
        Uinit = tf.minimum(chord_umax(greedy, x, c, delta), chord_umax(pol, x, c, delta))
        Uinit = tf.minimum(Uinit, tf.where(wvalid, chord_umax(warm, x, c, delta), inf_b))
        Us0 = Uinit * (1.0 + _SLACK_REL) + _SLACK_ABS

        # ---- rows: batch rows, times G s-buckets when polar ---------------------------
        if polar:
            # a chord with LB <= Us0 has |T(p) - x| <= rho, and s(T(p)) = |y|_inf/|y|_2
            r = tf.sqrt(tf.reduce_sum(tf.square(x), 1))
            xinf = tf.reduce_max(tf.abs(x), 1)
            rho = (delta + tf.sqrt(c * Us0)) * (1.0 + 1e-9) + 1e-9
            s_lo = tf.maximum(tf.math.divide_no_nan(tf.maximum(xinf - rho, 0.0), r + rho), inv_sqrt_d)
            s_hi = tf.where(r > rho, tf.math.divide_no_nan(xinf + rho, tf.maximum(r - rho, 1e-300)),
                            ones_b)
            s_hi = tf.where(tf.math.is_finite(s_hi), tf.minimum(s_hi, 1.0), ones_b)
            s_lo = tf.minimum(s_lo * (1.0 - 1e-9), s_hi)
            s_hi = tf.minimum(s_hi * (1.0 + 1e-9), 1.0)
            s_lo = tf.minimum(s_lo, s_hi)
            frac = tf.constant(np.linspace(0.0, 1.0, G + 1), F)
            edges = s_lo[:, None] + (s_hi - s_lo)[:, None] * frac[None, :]     # [B, G+1]
            sa = tf.reshape(edges[:, :-1], [-1])
            sb = tf.reshape(edges[:, 1:], [-1])
            rep = lambda t: tf.repeat(t, G, axis=0)
            xr, cr, dr, Ur = rep(x), rep(c), rep(delta), rep(Us0)
        else:
            sa = sb = ones_b
            xr, cr, dr, Ur = x, c, delta, Us0
        R = tf.shape(xr)[0]
        inf_r = tf.fill([R], tf.constant(_INF, F))
        cc = cr[:, None, None]
        dl = dr[:, None, None]

        sd1, _ = voice_bounds(xr, cr, dr, sa, sb)                           # [R, D, V]
        Kt = min(K + 1, V)
        negv, ki = tf.math.top_k(-sd1, Kt)
        sd1K = -negv[:, :, :Ke]
        kidx = ki[:, :, :Ke]
        if V > K:
            e = -negv[:, :, K]
            Edisc = tf.reduce_min(e, 1)                                    # [R]
        else:
            e = tf.fill([R, D], tf.constant(_INF, F))
            Edisc = inf_r

        gb = lambda t, i: tf.gather(t, i, batch_dims=1)
        if order == "e_desc":
            perm = tf.argsort(e, axis=1, direction="DESCENDING")
        elif order == "e_asc":
            perm = tf.argsort(e, axis=1)
        elif order == "x_desc":
            perm = tf.argsort(tf.abs(xr), axis=1, direction="DESCENDING")
        else:
            perm = tf.tile(tf.range(D)[None, :], [R, 1])
        perm = tf.cast(perm, tf.int32)
        kidx = gb(kidx, perm)                                              # [R, D, Ke]
        sd1K = gb(sd1K, perm)
        xp = gb(xr, perm)
        pdK = tf.gather(pd_t, kidx)
        hdK = tf.gather(hd_t, kidx)
        passK = sd1K <= Ur[:, None, None]
        a_ = sa[:, None, None] * pdK
        b_ = sb[:, None, None] * pdK
        xk = xp[:, :, None]
        d2K = tf.square(tf.maximum(tf.maximum(tf.minimum(a_, b_) - xk, xk - tf.maximum(a_, b_)), 0.0))
        dmin = tf.reduce_min(tf.where(passK, d2K, inf_like(d2K)), 2)
        dmin = tf.where(tf.math.is_finite(dmin), dmin, tf.zeros_like(dmin))
        rem = tf.cumsum(dmin, axis=1, reverse=True, exclusive=True)        # [R, D]

        # ---- beam over voices ---------------------------------------------------------
        n = 1
        idx = tf.zeros([R, 1, 0], tf.int32)
        S = tf.zeros([R, 1], F)
        mx = tf.zeros([R, 1], F)
        q = tf.zeros([R, 1], F)
        if polar:
            Q = tf.zeros([R, 1], F)
            Mx = tf.zeros([R, 1], F)
        LBpar = tf.zeros([R, 1], F)
        Urc = Ur[:, None, None]
        for j in range(D):
            hk = hdK[:, j, :][:, None, :]
            pk = pdK[:, j, :][:, None, :]
            ki_j = kidx[:, j, :]
            newS = S[:, :, None] + hk
            for t in range(j):
                newS += tf.gather(T_t, idx[:, :, t][:, :, None] * V + ki_j[:, None, :])
            newmx = tf.maximum(mx[:, :, None], hk)
            hlb = (newS + float(D - j - 1) * newmx) / D
            ea = e2(hlb)
            last = j == D - 1
            nq = q[:, :, None] + d2K[:, j, :][:, None, :]
            if polar:
                nQ = Q[:, :, None] + tf.square(pk)
                nM = tf.maximum(Mx[:, :, None], tf.abs(pk))
            if last and polar:
                # complete chords are scored directly from T(p) = p |p|_inf / |p|_2
                s = tf.math.divide_no_nan(nM, tf.sqrt(nQ))
                d2 = tf.square(pk * s - xp[:, j][:, None, None])
                for t in range(j):
                    pt = tf.gather(pd_t, idx[:, :, t])[:, :, None]
                    d2 += tf.square(pt * s - xp[:, t][:, None, None])
                tot = d2
            elif last:
                tot = nq
            else:
                tot = nq + rem[:, j][:, None, None]
            lbd = tf.square(tf.maximum(tf.sqrt(tot) - dl, 0.0))
            lb = nan0(ea * lbd / cc + hlb)
            ok = (tf.math.is_finite(LBpar)[:, :, None] & passK[:, j, :][:, None, :] & (lb <= Urc))
            lb = tf.where(ok, lb, inf_like(lb))
            m = n * Ke
            lbf = tf.reshape(lb, [R, m])
            if last:
                break
            Sf = tf.reshape(newS, [R, m]); mxf = tf.reshape(newmx, [R, m]); qf = tf.reshape(nq, [R, m])
            if polar:
                Qf = tf.reshape(nQ, [R, m]); Mxf = tf.reshape(nM, [R, m])
            if m > M:
                nv, ti = tf.math.top_k(-lbf, M + 1)
                Edisc = tf.minimum(Edisc, -nv[:, M])
                ti = ti[:, :M]
                LBpar = -nv[:, :M]
                n = M
            else:
                ti = tf.tile(tf.range(m)[None, :], [R, 1])
                LBpar = lbf
                n = m
            par = ti // Ke
            chd = ti % Ke
            idx = tf.concat([gb(idx, par), gb(ki_j, chd)[:, :, None]], 2)
            S = gb(Sf, ti); mx = gb(mxf, ti); q = gb(qf, ti)
            if polar:
                Q = gb(Qf, ti); Mx = gb(Mxf, ti)

        # ---- last stage: upper bound, per-row top lists, merge -----------------------
        h = newS / D
        Um = nan_inf(e2(h) * tf.square(tf.sqrt(tot) + dl) / cc + h)         # [R, n, Ke]
        Umin_r = tf.reduce_min(tf.reshape(Um, [R, m]), 1)
        Umin = tf.minimum(Uinit, tf.reduce_min(tf.reshape(Umin_r, [B, G]), 1))
        Us = Umin * (1.0 + _SLACK_REL) + _SLACK_ABS                         # [B]
        Usr = tf.repeat(Us, G, axis=0) if polar else Us
        key = tf.where(lbf <= Usr[:, None], lbf, inf_like(lbf))
        kk = min(L + 1, m)
        nv, ti = tf.math.top_k(-key, kk)
        keys = -nv
        if kk < L + 1:
            pad = L + 1 - kk
            keys = tf.concat([keys, tf.fill([R, pad], tf.constant(_INF, F))], 1)
            ti = tf.concat([ti, tf.zeros([R, pad], ti.dtype)], 1)
        par = ti // Ke
        chd = ti % Ke
        sel = tf.concat([gb(idx, par), gb(ki_j, chd)[:, :, None]], 2)       # [R, L+1, D] permuted
        inv = tf.cast(tf.argsort(perm, axis=1), tf.int32)
        sel = tf.gather(sel, inv, axis=2, batch_dims=1)                     # original voice order
        # the (L+1)-th qualifying chord of any row bounds everything that row dropped
        Ebk = tf.reduce_min(tf.reshape(keys[:, L], [B, G]), 1)
        Edisc = tf.reduce_min(tf.reshape(Edisc, [B, G]), 1)
        N = G * (L + 1)
        sel = tf.reshape(sel, [B, N, D])
        keys = tf.reshape(keys, [B, N])
        ids = tf.reduce_sum(tf.cast(sel, tf.int64) * radix, 2)              # [B, N]
        fin = tf.math.is_finite(keys)
        wid = tf.reduce_sum(tf.cast(warm, tf.int64) * radix, 1)
        dup = wvalid[:, None] & (ids == wid[:, None]) & fin
        if G > 1:
            same = tf.equal(ids[:, :, None], ids[:, None, :]) & fin[:, None, :]
            earlier = tf.constant(np.tril(np.ones([N, N], bool), -1))       # [i, j]: j < i
            dup |= tf.reduce_any(same & earlier[None], 2)
        key2 = tf.where(dup, tf.fill(tf.shape(keys), tf.constant(_INF, F)), keys)
        o2 = tf.cast(tf.argsort(key2, axis=1), tf.int32)
        nd_idx = gb(sel, o2)
        nd_key = gb(key2, o2)
        sh = tf.cast(wvalid, tf.int32)
        slot = tf.range(L)[None, :]
        src = tf.maximum(slot - sh[:, None], 0)
        is_warm = (sh[:, None] == 1) & (slot == 0)
        cand_idx = gb(nd_idx, src)
        cand_key = gb(nd_key, src)
        out_idx = tf.where(is_warm[:, :, None], warm[:, None, :], cand_idx)
        out_valid = (is_warm | tf.math.is_finite(cand_key)) & valid[:, None]
        EL = gb(nd_key, (L - sh)[:, None])[:, 0]
        E = tf.minimum(tf.minimum(Edisc, Ebk), EL)
        cert = valid & tf.math.is_finite(Us) & (Us <= E)
        out_idx = tf.where(out_valid[:, :, None], out_idx, tf.zeros_like(out_idx))
        if return_bounds:
            return out_idx, out_valid, cert, Us, E
        return out_idx, out_valid, cert

    sig = (tf.TensorSpec([None, D], F), tf.TensorSpec([None], F),
           tf.TensorSpec([None], F), tf.TensorSpec([None, D], tf.int32))

    def build(jit):
        return tf.function(core, input_signature=sig, jit_compile=bool(jit), autograph=False)

    state = {"fn": build(jit_compile), "checked": not jit_compile}
    xla_errors = (tf.errors.UnimplementedError, tf.errors.InvalidArgumentError,
                  tf.errors.InternalError, NotImplementedError)

    def fall_back(exc):
        import warnings
        warnings.warn(f"XLA compilation of the list search failed ({type(exc).__name__}); "
                      "falling back to jit_compile=False")
        state["fn"] = build(False)
        search.jit_compile = False
        state["checked"] = True

    def warmup():
        """Compile the XLA program once, eagerly, on a one-row dummy input, so that a compile failure
        is caught here (and the search falls back to graph mode) rather than surfacing at run time
        inside a larger traced function, where `search` only runs symbolically. Call it from eager
        code, under the device the search will run on. A no-op once checked or without jit."""
        if state["checked"]:
            return
        try:
            state["fn"](tf.zeros([1, D], F), tf.ones([1], F), tf.zeros([1], F), -tf.ones([1, D], tf.int32))
            state["checked"] = True
        except xla_errors as exc:
            fall_back(exc)

    def search(x, c, delta, warm):
        if not state["checked"]:
            try:
                out = state["fn"](x, c, delta, warm)
                state["checked"] = True
                return out
            except xla_errors as exc:                       # XLA not usable here
                fall_back(exc)
        return state["fn"](x, c, delta, warm)

    search.raw = core
    search.warmup = warmup
    search.jit_compile = bool(jit_compile)
    return search
