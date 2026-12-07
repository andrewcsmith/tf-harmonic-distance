import numpy as np
import pytest
import tensorflow as tf

import harmonic_distance as hd
from harmonic_distance.windowed import WindowedSpace


def _tables_chord_sd(ws, x, c, idx):
    D = len(idx)
    S = ws.hd1[idx].sum() + sum(ws.T[idx[d], idx[e]] for d in range(D) for e in range(d + 1, D))
    h = S / D
    return float(2.0 ** h * np.square(x - ws.pd1[idx]).sum() / c + h)


def _grad(space, x, curves=None):
    x = tf.Variable(x)
    with tf.GradientTape() as g:
        y = space.loss(x, curves=curves)
    return y.numpy(), g.gradient(y, x).numpy()


def _points(rng, n, d):
    pts = rng.uniform(-1.0, 3.0, size=[n, d])
    return pts


@pytest.fixture(scope="module")
def ws1(vs_321_1d):
    return WindowedSpace(vs_321_1d.vectors, dimensions=1)


@pytest.fixture(scope="module")
def ws2(vs_321_2d):
    return WindowedSpace(vs_321_2d.vectors, dimensions=2)


def test_tables_match_materialized_space(vs_321_2d, ws2):
    idx = np.stack(np.meshgrid(*[np.arange(ws2.num_vectors)] * 2, indexing="ij"), -1).reshape(-1, 2)
    pds = ws2.pd1[idx]
    hds = (ws2.hd1[idx].sum(-1) + ws2.T[idx[:, 0], idx[:, 1]]) / 2
    np.testing.assert_allclose(pds, vs_321_2d.pds.numpy(), atol=1e-12)
    np.testing.assert_allclose(hds, vs_321_2d.hds.numpy(), atol=1e-12)


def test_provenance_and_enumeration(vs_31_2d):
    ws = WindowedSpace(prime_limits=[3, 1], pd_bounds=(0.0, 4.0), hd_limit=9.0, dimensions=2)
    vs = vs_31_2d
    np.testing.assert_array_equal(ws.vectors.numpy(), vs.vectors.numpy())
    assert (ws.prime_limits, ws.pd_bounds, ws.hd_limit, ws.dimensions, ws.polar) == ([3, 1], (0.0, 4.0), 9.0, 2, False)
    assert ws.num_vectors == vs.num_vectors and ws.n_primes == 2


@pytest.fixture(scope="module")
def ws2p(vs_321_2d_polar):
    return WindowedSpace(vs_321_2d_polar.vectors, dimensions=2, polar=True)


def _polar_np(p):
    linf = np.abs(p).max(-1, keepdims=True)
    l2 = np.sqrt((p ** 2).sum(-1, keepdims=True))
    return p * np.divide(linf, l2, out=np.zeros_like(linf), where=l2 > 0)


def _polar_points(rng, vs, n=60):
    x = rng.uniform(-1.0, 3.0, size=[n, 2])
    x[:5] = 100.0 * rng.standard_normal([5, 2])                  # far out of range
    x[5] = 0.0                                                    # origin
    pds = vs.pds.numpy()
    x[6:26] = pds[rng.integers(0, len(pds), 20)]                  # exactly on candidates
    t = rng.uniform(-1.0, 3.0, size=8)
    x[26:34] = np.stack([t, t], 1)                                # x = y diagonal
    x[34:38] = [[1.0, -1.0], [-1.0, 1.0], [0.0, 1.0], [2.0, 0.0]]  # tied |x| / axes
    return x


def test_polar_flags(vs_321_2d_polar, ws2p):
    assert ws2p.polar
    assert ws2p.winners is not None
    np.testing.assert_allclose(
        _polar_np(ws2p.pd1[np.stack(np.meshgrid(*[np.arange(ws2p.num_vectors)] * 2, indexing="ij"), -1).reshape(-1, 2)]),
        vs_321_2d_polar.pds.numpy(), atol=1e-12)


@pytest.mark.parametrize("curves", [None, 0.01])
def test_polar_loss_and_gradient_match_materialized(curves, vs_321_2d_polar, ws2p):
    x = _polar_points(np.random.default_rng(10), vs_321_2d_polar)
    cv = None if curves is None else tf.fill([len(x), 1], tf.constant(curves, tf.float64))
    exp, expg = _grad(vs_321_2d_polar, x, cv)
    got, gotg = _grad(ws2p, x, cv)
    np.testing.assert_allclose(got, exp, rtol=1e-10, atol=1e-10)
    loss, idx = ws2p.winners(x, cv)
    scaled = (2.0 ** vs_321_2d_polar.hds.numpy())[:, None] * np.square(
        vs_321_2d_polar.pds.numpy()[:, None] - x).sum(-1) / (0.01 if curves else 1.0) + vs_321_2d_polar.hds.numpy()[:, None]
    # at exact ties TF's reduce_min gradient averages the tied winners; elsewhere it must match
    tied_set = scaled <= scaled.min(0) + 1e-12
    unique = tied_set.sum(0) == 1
    assert unique.sum() > 40
    np.testing.assert_allclose(gotg[unique], expg[unique], rtol=1e-8, atol=1e-8)
    # tied rows: our gradient must be the gradient of one of the valid winners
    cc = 0.01 if curves else 1.0
    hds, pds = vs_321_2d_polar.hds.numpy(), vs_321_2d_polar.pds.numpy()
    for b in np.flatnonzero(~unique):
        valid = [2 * 2.0 ** hds[k] * (x[b] - pds[k]) / cc for k in np.flatnonzero(tied_set[:, b])]
        assert any(np.allclose(gotg[b], g, rtol=1e-8, atol=1e-8) for g in valid), b
    # and the winners agree (ties resolve to the lowest flat index like argmin)
    flat = idx[:, 0] * ws2p.num_vectors + idx[:, 1]
    np.testing.assert_allclose(loss, scaled.min(0), rtol=1e-10, atol=1e-10)
    np.testing.assert_array_equal(flat, scaled.argmin(0))


def test_polar_per_voice_curves(vs_321_2d_polar, ws2p):
    rng = np.random.default_rng(11)
    x = _polar_np(rng.uniform(-0.5, 3.0, size=[16, 2]))
    cv = tf.constant(rng.uniform(0.002, 0.05, [16, 1]))
    exp, expg = _grad(vs_321_2d_polar, x, cv)
    got, gotg = _grad(ws2p, x, cv)
    np.testing.assert_allclose(got, exp, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(gotg, expg, rtol=1e-8, atol=1e-8)


def test_polar_winners_perms_and_closest(vs_321_2d_polar, ws2p):
    x = _polar_np(np.random.default_rng(12).uniform(0.0, 2.5, size=[20, 2]))
    loss, idx = ws2p.winners(x, 0.01 * np.ones([20, 1]))
    flat = idx[:, 0] * ws2p.num_vectors + idx[:, 1]
    np.testing.assert_array_equal(ws2p.perms_from_indices(idx), vs_321_2d_polar.perms_at(flat).numpy())
    np.testing.assert_array_equal(ws2p.perms_at(flat).numpy(), vs_321_2d_polar.perms_at(flat).numpy())
    np.testing.assert_array_equal(
        ws2p.closest_from_log(x, 0.01 * np.ones([20, 1])).numpy(), vs_321_2d_polar.perms_at(flat).numpy())


def test_polar_3d_against_brute_force(ws_321_3d_polar):
    ws = ws_321_3d_polar
    V = ws.num_vectors
    idx = np.stack(np.meshgrid(*[np.arange(V)] * 3, indexing="ij"), -1).reshape(-1, 3)
    hds = (ws.hd1[idx].sum(-1) + ws.T[idx[:, 0], idx[:, 1]] + ws.T[idx[:, 0], idx[:, 2]]
           + ws.T[idx[:, 1], idx[:, 2]]) / 3
    pos = _polar_np(ws.pd1[idx])
    rng = np.random.default_rng(13)
    x = rng.uniform(-0.5, 3.0, size=[40, 3])
    x[:3] = 50.0 * rng.standard_normal([3, 3])
    x[3] = 0.0
    x[4] = [1.0, 1.0, 1.0]
    x[5] = [1.0, 1.0, 0.2]
    x[6] = [-0.3, 0.4, 0.4]
    x[7:12] = pos[rng.integers(0, len(pos), 5)]
    cs = rng.uniform(0.002, 0.05, 40)
    loss, win = ws.winners(x, cs[:, None])
    for b in range(len(x)):
        sd = 2.0 ** hds * np.square(pos - x[b]).sum(-1) / cs[b] + hds
        assert abs(sd.min() - loss[b]) < 1e-10
        assert abs(sd[np.ravel_multi_index(tuple(win[b]), (V, V, V))] - sd.min()) < 1e-10
    got, gotg = _grad(ws, x, tf.constant(cs[:, None]))
    np.testing.assert_allclose(got, loss, rtol=1e-12)
    h = hds[[np.ravel_multi_index(tuple(w), (V, V, V)) for w in win]]
    np.testing.assert_allclose(
        gotg, 2 * 2.0 ** h[:, None] * (x - _polar_np(ws.pd1[win])) / cs[:, None], rtol=1e-10, atol=1e-10)


def _dense_polar(ws, D):
    V = ws.num_vectors
    idx = np.stack(np.meshgrid(*[np.arange(V)] * D, indexing="ij"), -1).reshape(-1, D)
    S = ws.hd1[idx].sum(-1)
    for d in range(D):
        for e in range(d + 1, D):
            S = S + ws.T[idx[:, d], idx[:, e]]
    return idx, S / D, _polar_np(ws.pd1[idx])


@pytest.mark.parametrize("D,pl,bounds", [(4, [2, 1], (0.0, 4.0)), (3, [3, 2], (-2.0, 2.0)), (4, [3, 1], (-1.5, 3.0))])
def test_polar_dense_brute_force(D, pl, bounds):
    # includes negative pitches (wide pd_bounds) and x with negative / tied / zero coordinates
    ws = WindowedSpace(prime_limits=pl, pd_bounds=bounds, hd_limit=7.0, dimensions=D, polar=True)
    idx, hds, pos = _dense_polar(ws, D)
    assert len(idx) <= 400_000
    rng = np.random.default_rng(20 + D)
    n = 80
    x = rng.uniform(-2.0, 3.0, size=[n, D])
    x[0] = 0.0
    x[1] = np.full(D, 0.9)
    x[2] = np.full(D, -0.9)
    x[3] = np.r_[1.0, -1.0, np.zeros(D - 2)]
    x[4:10] = pos[rng.integers(0, len(pos), 6)]
    x[10:14] = 40.0 * rng.standard_normal([4, D])
    x[14:20] = x[14:20] * 0.01
    cs = rng.uniform(0.002, 0.05, n)
    loss, win = ws.winners(x, cs[:, None])
    V = ws.num_vectors
    for b in range(n):
        sd = 2.0 ** hds * np.square(pos - x[b]).sum(-1) / cs[b] + hds
        assert abs(sd.min() - loss[b]) < 1e-10 * max(1.0, sd.min())
        assert abs(sd[np.ravel_multi_index(tuple(win[b]), (V,) * D)] - sd.min()) < 1e-10 * max(1.0, sd.min())


def test_polar_dense_2d_large_vector_set(ws_19621_2d_polar):
    # regression: the magnitude bound (|p| - |x|)_+ limits the whole distance, so it must not be
    # added up over free voices (a near-diagonal x with a unit-pitch winner exposed that)
    ws = ws_19621_2d_polar
    idx, hds, pos = _dense_polar(ws, 2)
    rng = np.random.default_rng(30)
    x = np.concatenate([
        [[0.67214672, 0.67758882], [1.0, 1.0], [0.7071, 0.7071]],
        _polar_np(rng.uniform(0.0, 2.0, size=[150, 2])),
        rng.uniform(0.0, 1.1, size=[100, 2]),
    ])
    V = ws.num_vectors
    for c in (0.005, 0.03):
        loss, win = ws.winners(x, c * np.ones([len(x), 1]))
        for b in range(len(x)):
            sd = 2.0 ** hds * np.square(pos - x[b]).sum(-1) / c + hds
            assert abs(sd.min() - loss[b]) < 1e-10 * max(1.0, sd.min())
            assert abs(sd[win[b, 0] * V + win[b, 1]] - sd.min()) < 1e-10 * max(1.0, sd.min())


def test_polar_cache_is_exact_along_trajectories():
    # slowly moving rows are served from the candidate cache; the result must still be the
    # brute-force optimum at every step, across jumps, curve changes and row resets
    ws = WindowedSpace(prime_limits=[3, 2, 1], pd_bounds=(0.0, 4.0), hd_limit=9.0, dimensions=3, polar=True,
                       reuse_lists=False)
    V = ws.num_vectors
    idx = np.stack(np.meshgrid(*[np.arange(V)] * 3, indexing="ij"), -1).reshape(-1, 3)
    hds = (ws.hd1[idx].sum(-1) + ws.T[idx[:, 0], idx[:, 1]] + ws.T[idx[:, 0], idx[:, 2]]
           + ws.T[idx[:, 1], idx[:, 2]]) / 3
    pos = _polar_np(ws.pd1[idx])
    rng = np.random.default_rng(15)
    B = 6
    x = _polar_np(rng.uniform(0.0, 2.5, size=[B, 3]))
    c = np.full([B, 1], 0.005)
    served = 0
    for step in range(70):
        if step == 30:
            x[2] = _polar_np(rng.uniform(0.0, 2.5, size=3))      # one row jumps
        if step == 45:
            c[4, 0] = 0.01                                        # one row changes curve
        if step == 55:
            x = _polar_np(rng.uniform(0.0, 2.5, size=[B, 3]))    # everything jumps
        x = x + 1e-3 * rng.standard_normal(x.shape)
        loss, win = ws.winners(x, c)
        served += int((ws.last_stats < 50).sum())
        for b in range(B):
            sd = 2.0 ** hds * np.square(pos - x[b]).sum(-1) / c[b, 0] + hds
            assert abs(sd.min() - loss[b]) < 1e-10 * max(1.0, sd.min())
            assert abs(sd[np.ravel_multi_index(tuple(win[b]), (V, V, V))] - sd.min()) < 1e-10 * max(1.0, sd.min())
    assert ws._pc["valid"].any() and served > 100              # the cache really was used
    # and with the cache disabled the answers are identical
    ws0 = WindowedSpace(ws.vectors, dimensions=3, polar=True, cache_delta=0, reuse_lists=False)
    x = _polar_np(rng.uniform(0.0, 2.5, size=[B, 3]))
    for step in range(10):
        x = x + 1e-3 * rng.standard_normal(x.shape)
        l1, w1 = ws.winners(x, c)
        l0, w0 = ws0.winners(x, c)
        np.testing.assert_allclose(l1, l0, rtol=1e-12)
        np.testing.assert_array_equal(w1, w0)


def test_polar_d6_smoke_self_consistency():
    ws = WindowedSpace(prime_limits=[19, 6, 2, 1], pd_bounds=(0.0, 4.0), hd_limit=9.0, dimensions=6, polar=True)
    rng = np.random.default_rng(16)
    B, c = 3, 0.005
    x = _polar_np(rng.uniform(0.0, 2.0, size=[B, 6]))
    x[2] = _polar_np(np.full(6, 1.3) + 0.01 * rng.standard_normal(6))          # near the diagonal
    loss, idx = ws.winners(x, c * np.ones([B, 1]))
    pos_of = lambda ix: _polar_np(ws.pd1[ix])

    def sd_of(xb, ix):
        S = ws.hd1[ix].sum(-1)
        for d in range(6):
            for e in range(d + 1, 6):
                S = S + ws.T[ix[..., d], ix[..., e]]
        h = S / 6
        return 2.0 ** h * np.square(pos_of(ix) - xb).sum(-1) / c + h

    sample = rng.integers(0, ws.num_vectors, size=[100_000, 6])
    for b in range(B):
        assert abs(loss[b] - sd_of(x[b], idx[b])) < 1e-9 * max(1.0, loss[b])
        assert sd_of(x[b], sample).min() >= loss[b] - 1e-9
        for d in range(6):                                      # no single-voice swap beats the winner
            alts = np.repeat(idx[b][None], ws.num_vectors, 0)
            alts[:, d] = np.arange(ws.num_vectors)
            assert sd_of(x[b], alts).min() >= loss[b] - 1e-9
    got, g = _grad(ws, x, c * tf.ones([B, 1], tf.float64))
    np.testing.assert_allclose(got, loss, rtol=1e-12)


@pytest.mark.slow
def test_polar_minimizer_matches_materialized(vs_321_2d_polar, ws2p):
    start = np.array([[1.02, 1.49], [1.24, 1.61], [1.33, 1.99], [0.51, 1.0]])
    out = []
    for space in (vs_321_2d_polar, ws2p):
        m = hd.optimize.Minimizer(dimensions=2, batch_size=4, c=0.005, vs=space, max_iters=300)
        m.set_real_log_pitches(start)
        m.minimize()
        out.append((m.log_pitches.numpy(), m.real_log_pitches().numpy(), m.loss().numpy()))
    for a, b in zip(out[0], out[1]):
        np.testing.assert_allclose(b, a, atol=1e-6)


def test_polar_lipschitz_constant_of_inverse():
    # |T^-1(a) - T^-1(b)| <= L |a - b| with L^2 = D((D+1) + sqrt((D-1)(D+3)))/2 (module docstring).
    # Adversarial hill climb on the ratio itself (random restarts, shrinking steps), plus the
    # analytic Jacobian maximum on the diagonal where the constant is attained.
    inv = WindowedSpace._from_unit_circle
    ratio = lambda a, b: np.linalg.norm(inv(a) - inv(b)) / np.linalg.norm(a - b)
    rng = np.random.default_rng(14)
    for D in (2, 3, 6):
        L = np.sqrt(D * ((D + 1) + np.sqrt((D - 1) * (D + 3))) / 2)
        best = 0.0
        for _ in range(12):
            a = rng.standard_normal(D)
            b = a + 1e-2 * rng.standard_normal(D)
            cur, step = ratio(a, b), 1e-2
            for _ in range(250):
                na = a + step * rng.standard_normal(D)
                nb = b + step * rng.standard_normal(D)
                for u, v in ((na, b), (a, nb), (na, nb)):
                    r = ratio(u, v)
                    if r > cur:
                        a, b, cur = u, v, r
                step = max(step * 0.98, 1e-9)
            best = max(best, cur)
        assert best <= L * (1 + 1e-9)
        assert best > 0.4 * L                                    # the search is actually adversarial
        # the supremum itself: a tiny step off the diagonal in the worst direction
        y = np.ones(D)
        q = D - 1.0
        z = np.ones(D); z[0] = 0.0
        eps = 1e-7
        sup = max(ratio(y, y + eps * w) for w in (np.eye(D)[1], -np.eye(D)[1], z, -z))
        assert sup <= L * (1 + 1e-6)


@pytest.mark.parametrize("which", ["1", "2"])
def test_loss_and_gradient_match_materialized(which, vs_321_1d, vs_321_2d, ws1, ws2):
    vs, ws = (vs_321_1d, ws1) if which == "1" else (vs_321_2d, ws2)
    D = ws.dimensions
    rng = np.random.default_rng(0)
    x = _points(rng, 60, D)
    x[:5] = 100.0 * rng.standard_normal([5, D])                # far out of range
    x[5] = 0.0
    pds = vs.pds.numpy()
    x[6:6 + min(20, len(pds))] = pds[rng.integers(0, len(pds), 20)][: len(x[6:26])]   # exactly on candidates
    for curves in (None, 0.01):
        cv = None if curves is None else tf.fill([len(x), 1], tf.constant(curves, tf.float64))
        exp, expg = _grad(vs, x, cv)
        got, gotg = _grad(ws, x, cv)
        np.testing.assert_allclose(got, exp, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(gotg, expg, rtol=1e-8, atol=1e-8)


def test_per_voice_curves(vs_321_2d, ws2):
    rng = np.random.default_rng(1)
    x = _points(rng, 12, 2)
    cv = tf.constant(rng.uniform(0.002, 0.05, [12, 1]))
    exp, expg = _grad(vs_321_2d, x, cv)
    got, gotg = _grad(ws2, x, cv)
    np.testing.assert_allclose(got, exp, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(gotg, expg, rtol=1e-8, atol=1e-8)


def test_winner_matches_brute_force(vs_321_2d, ws2):
    rng = np.random.default_rng(2)
    x = _points(rng, 40, 2)
    loss, idx = ws2.winners(x, 0.01 * np.ones([40, 1]))
    chords = ws2.perms_from_indices(idx)
    assert chords.shape == (40, 2, ws2.n_primes)
    scaled = (2.0 ** vs_321_2d.hds.numpy())[:, None] * np.square(vs_321_2d.pds.numpy()[:, None] - x).sum(-1) / 0.01 \
        + vs_321_2d.hds.numpy()[:, None]
    flat = scaled.argmin(0)
    np.testing.assert_array_equal(idx[:, 0] * ws2.num_vectors + idx[:, 1], flat)
    np.testing.assert_allclose(loss, scaled.min(0), rtol=1e-10)
    np.testing.assert_array_equal(
        ws2.closest_from_log(x, 0.01 * np.ones([40, 1])).numpy(), vs_321_2d.perms_at(flat).numpy())


def test_3d_against_brute_force(ws_321_3d):
    ws = ws_321_3d
    V = ws.num_vectors
    idx = np.stack(np.meshgrid(*[np.arange(V)] * 3, indexing="ij"), -1).reshape(-1, 3)
    hds = (ws.hd1[idx].sum(-1) + ws.T[idx[:, 0], idx[:, 1]] + ws.T[idx[:, 0], idx[:, 2]]
           + ws.T[idx[:, 1], idx[:, 2]]) / 3
    pds = ws.pd1[idx]
    rng = np.random.default_rng(3)
    x = _points(rng, 30, 3)
    cs = rng.uniform(0.002, 0.05, 30)
    loss, win = ws.winners(x, cs[:, None])
    for b in range(30):
        sd = 2.0 ** hds * np.square(pds - x[b]).sum(-1) / cs[b] + hds
        assert abs(sd.min() - loss[b]) < 1e-10
        assert tuple(idx[sd.argmin()]) == tuple(win[b])
    got, gotg = _grad(ws, x, tf.constant(cs[:, None]))
    np.testing.assert_allclose(got, loss, rtol=1e-12)


def test_warm_start_is_only_a_bound(ws2, vs_321_2d):
    # a stale warm start from a far-away batch must not change results
    rng = np.random.default_rng(4)
    a, b = _points(rng, 8, 2), _points(rng, 8, 2)
    ws2.winners(a)
    warm = ws2.winners(b)
    ws2._warm = None
    cold = ws2.winners(b)
    np.testing.assert_allclose(warm[0], cold[0], rtol=1e-12)
    np.testing.assert_array_equal(warm[1], cold[1])


@pytest.mark.slow
def test_minimizer_matches_materialized(vs_321_2d, ws2):
    start = np.log2([[1.02, 1.49], [1.24, 1.61], [1.33, 1.99]])
    out = []
    for space in (vs_321_2d, ws2):
        m = hd.optimize.Minimizer(dimensions=2, batch_size=3, c=0.005, vs=space, max_iters=300)
        m.log_pitches.assign(start)
        m.minimize()
        out.append((m.log_pitches.numpy(), m.loss().numpy()))
    np.testing.assert_allclose(out[1][0], out[0][0], atol=1e-6)
    np.testing.assert_allclose(out[1][1], out[0][1], atol=1e-6)


def test_minimizer_reads_polar_flag(ws2):
    m = hd.optimize.Minimizer(dimensions=2, batch_size=1, vs=ws2)
    m.log_pitches.assign([[0.3, 0.7]])
    assert m.loss().shape == (1,)
    assert not ws2.polar


def test_d6_smoke_self_consistency():
    ws = WindowedSpace(prime_limits=[19, 6, 2, 1], pd_bounds=(0.0, 4.0), hd_limit=9.0, dimensions=6)
    rng = np.random.default_rng(5)
    x = rng.uniform(0.0, 2.0, size=[3, 6])
    c = 0.005
    loss, idx = ws.winners(x, c * np.ones([3, 1]))
    sample = rng.integers(0, ws.num_vectors, size=[100_000, 6])
    S = ws.hd1[sample].sum(-1)
    for d in range(6):
        for e in range(d + 1, 6):
            S = S + ws.T[sample[:, d], sample[:, e]]
    h = S / 6
    for b in range(3):
        assert abs(loss[b] - _tables_chord_sd(ws, x[b], c, idx[b])) < 1e-9
        sd = 2.0 ** h * np.square(ws.pd1[sample] - x[b]).sum(-1) / c + h
        assert sd.min() >= loss[b] - 1e-9
    # perturb-the-winner: no single-voice swap beats it
    for b in range(3):
        for d in range(6):
            for v in range(ws.num_vectors):
                alt = idx[b].copy(); alt[d] = v
                assert _tables_chord_sd(ws, x[b], c, alt) >= loss[b] - 1e-9
    got, g = _grad(ws, x, c * tf.ones([3, 1], tf.float64))
    np.testing.assert_allclose(got, loss, rtol=1e-12)


# ---------------------------------------------------------------------------
# regression tests from the independent review
# ---------------------------------------------------------------------------

_BRUTE = {}


def _brute_table(ws, D, key):
    """(hds, positions) of every chord of a (small) space, cached per key."""
    if key not in _BRUTE:
        V = ws.num_vectors
        idx = np.stack(np.meshgrid(*[np.arange(V)] * D, indexing="ij"), -1).reshape(-1, D)
        S = ws.hd1[idx].sum(-1)
        for d in range(D):
            for e in range(d + 1, D):
                S = S + ws.T[idx[:, d], idx[:, e]]
        pos = ws.pd1[idx]
        if ws.polar:
            pos = _polar_np(pos)
        _BRUTE[key] = (S / D, pos)
    return _BRUTE[key]


@pytest.mark.parametrize("polar", [False, True])
@pytest.mark.parametrize("D,hd_limit", [(2, 9.0), (3, 7.0)])
@pytest.mark.parametrize("c", [0.0048, 1e-4])
def test_on_chord_points_small_curves_match_brute_force(polar, D, hd_limit, c):
    # x exactly on a (high-hd) chord with a small curve: the pruning tolerance is
    # amplified by 2^h / c, so rounding in the bounds must never lose the chord or abort the batch
    ws = WindowedSpace(prime_limits=[5, 3, 2, 1], pd_bounds=(0.0, 4.0), hd_limit=hd_limit, dimensions=D, polar=polar)
    hds, pos = _brute_table(ws, D, (polar, D, hd_limit))
    rng = np.random.default_rng(100 + D)
    n = 400 if D == 2 else 150
    idx = rng.integers(0, ws.num_vectors, size=[n, D])
    x = ws._positions(idx)
    if D == 2 and polar and c == 0.0048:
        x[0] = [0.38817441, 2.64979051]                     # the reviewer's failing row
    loss, win = ws.winners(x, c * np.ones([n, 1]))          # one call: a single bad row used to abort all
    V = ws.num_vectors
    for b in range(n):
        sd = 2.0 ** hds * np.square(pos - x[b]).sum(-1) / c + hds
        m = sd.min()
        assert abs(m - loss[b]) <= 1e-10 * max(1.0, m), (b, m, loss[b])
        assert abs(sd[np.ravel_multi_index(tuple(win[b]), (V,) * D)] - m) <= 1e-10 * max(1.0, m)


@pytest.mark.parametrize("polar", [False, True])
def test_on_chord_points_high_dimension_never_raise(polar):
    ws = WindowedSpace(prime_limits=[19, 6, 2, 1], pd_bounds=(0.0, 4.0), hd_limit=9.0, dimensions=6, polar=polar)
    rng = np.random.default_rng(7)
    idx = rng.integers(0, ws.num_vectors, size=[24, 6])
    x = ws._positions(idx)
    c = 1e-4
    loss, win = ws.winners(x, c * np.ones([24, 1]))
    own = ws._chords_sd(x, np.full([24], c), idx)
    assert np.all(loss <= own * (1 + 1e-9) + 1e-9)          # never worse than the chord the point sits on


def test_search_returns_upper_bound_chord_instead_of_raising(monkeypatch, ws_321_2d_host):
    ws2 = ws_321_2d_host
    # last line of defence: if a rung at cap = U finds nothing (numerical corner), the
    # upper-bound chord is the answer
    rng = np.random.default_rng(9)
    x = _points(rng, 6, 2)
    ref_loss, ref_idx = ws2.winners(x, 0.01 * np.ones([6, 1]))

    def nothing(x_, c_, cap, active, *a, **k):
        B, D = x_.shape
        return np.zeros([B, D], dtype=np.int64), np.zeros([B], dtype=bool), np.zeros([B], dtype=bool), np.zeros([B], dtype=np.int64)

    monkeypatch.setattr(ws2, "_rung", nothing)
    ws2._warm = None
    loss, idx = ws2.winners(x, 0.01 * np.ones([6, 1]))
    assert np.all(np.isfinite(loss)) and np.all(loss >= ref_loss - 1e-9)


def test_per_row_curves_shape_is_validated(vs_321_2d, ws2):
    x = np.array([[0.31, 0.77], [1.13, 0.21]])
    with pytest.raises(ValueError, match="per-dimension"):
        ws2.loss(x, curves=[0.01, 0.05])
    with pytest.raises(ValueError, match="per-dimension"):
        ws2.winners(x, curves=np.array([0.01, 0.05]))
    with pytest.raises(ValueError):
        ws2.loss(x, curves=np.ones([2, 2]))
    with pytest.raises(ValueError):
        ws2.loss(x, curves=np.ones([3, 1]))
    cv = tf.constant([[0.01], [0.05]], tf.float64)
    np.testing.assert_allclose(ws2.loss(x, curves=cv).numpy(), vs_321_2d.loss(tf.constant(x), curves=cv).numpy(), rtol=1e-10)
    for scalar in (0.01, np.float64(0.01), [0.01], [[0.01]], tf.constant(0.01, tf.float64)):
        np.testing.assert_allclose(
            ws2.loss(x, curves=scalar).numpy(), vs_321_2d.loss(tf.constant(x), curves=tf.fill([2, 1], tf.constant(0.01, tf.float64))).numpy(),
            rtol=1e-10)


def test_python_float_curves_are_not_rounded_through_float32(ws2):
    rng = np.random.default_rng(21)
    x = _points(rng, 10, 2)
    via_loss = ws2.loss(x, curves=0.01).numpy()
    via_winners, _ = ws2.winners(x, 0.01)
    np.testing.assert_allclose(via_loss, via_winners, rtol=1e-14, atol=0)
    var = tf.Variable([[0.01]] * 10, dtype=tf.float64)
    np.testing.assert_allclose(ws2.loss(x, curves=var).numpy(), via_winners, rtol=1e-14, atol=0)


@pytest.mark.parametrize("polar", [False, True])
def test_non_finite_rows_are_isolated(polar, vs_321_2d, vs_321_2d_polar, ws2, ws2p):
    ws, vs = (ws2p, vs_321_2d_polar) if polar else (ws2, vs_321_2d)
    rng = np.random.default_rng(22)
    x = rng.uniform(0.0, 2.0, size=[8, 2])
    clean = x.copy()
    x[1] = [np.nan, 0.5]
    x[4] = [0.5, np.inf]
    x[6] = [-np.inf, np.nan]
    good = np.array([0, 2, 3, 5, 7])
    ref_loss, ref_idx = WindowedSpace(vs.vectors, dimensions=2, polar=polar).winners(clean[good], 0.01)
    for _ in range(3):                          # repeated: warm / cache state must not be poisoned
        loss, idx = ws.winners(x, 0.01)
        assert np.isnan(loss[[1, 4, 6]]).all()
        assert (idx[[1, 4, 6]] == -1).all()
        np.testing.assert_allclose(loss[good], ref_loss, rtol=1e-12)
        np.testing.assert_array_equal(idx[good], ref_idx)
    xv = tf.Variable(x)
    with tf.GradientTape() as g:
        y = ws.loss(xv, curves=0.01)
    grad = g.gradient(y, xv).numpy()
    assert np.isnan(y.numpy()[[1, 4, 6]]).all() and np.isnan(grad[[1, 4, 6]]).all()
    assert np.isfinite(grad[good]).all() and np.isfinite(y.numpy()[good]).all()
    exp = tf.Variable(clean)
    with tf.GradientTape() as g:
        e = vs.loss(exp, curves=tf.fill([8, 1], tf.constant(0.01, tf.float64)))
    np.testing.assert_allclose(y.numpy()[good], e.numpy()[good], rtol=1e-10, atol=1e-10)
    # a non-finite row after some clean steps (warm / cache exist), then clean again
    ws.winners(clean, 0.01); ws.winners(clean + 1e-4, 0.01)
    ws.winners(x, 0.01)
    again, _ = ws.winners(clean + 2e-4, 0.01)
    fresh, _ = WindowedSpace(vs.vectors, dimensions=2, polar=polar).winners(clean + 2e-4, 0.01)
    np.testing.assert_allclose(again, fresh, rtol=1e-12)
    # closest_from_log stays defined
    assert ws.closest_from_log(x, 0.01).shape == (8, 2, ws.n_primes)


def test_pd_bounds_none_means_unbounded_like_vector_space():
    ws_none = WindowedSpace(prime_limits=[3, 1], pd_bounds=None, hd_limit=9.0, dimensions=1)
    vs_none = hd.vectors.VectorSpace(prime_limits=[3, 1], pd_bounds=None, dimensions=1, materialize="full")
    ws_def = WindowedSpace(prime_limits=[3, 1], hd_limit=9.0, dimensions=1)
    vs_def = hd.vectors.VectorSpace(prime_limits=[3, 1], dimensions=1, materialize="full")
    assert ws_none.pd_bounds is None and vs_none.pd_bounds is None
    assert ws_none.num_vectors == vs_none.num_vectors != ws_def.num_vectors == vs_def.num_vectors
    np.testing.assert_array_equal(ws_none.vectors.numpy(), vs_none.vectors.numpy())
    assert ws_def.pd_bounds == vs_def.pd_bounds == (0.0, 4.0)


@pytest.mark.parametrize("kwargs", [
    dict(growth=1.0), dict(growth=0.5), dict(growth=float("nan")), dict(growth=float("inf")),
    dict(warm_budget=0), dict(warm_budget=-5), dict(cache_delta=-0.1), dict(cache_delta=float("nan")),
    dict(cache_theta=-1.0), dict(cache_limit=-1), dict(dimensions=0),
])
def test_constructor_arguments_are_validated(kwargs, vs_321_1d):
    kwargs.setdefault("dimensions", 1)
    with pytest.raises(ValueError):
        WindowedSpace(vs_321_1d.vectors, **kwargs)


@pytest.mark.parametrize("polar", [False, True])
def test_unknown_batch_dimension_in_tf_function(polar, vs_321_2d, vs_321_2d_polar, ws2, ws2p):
    ws, vs = (ws2p, vs_321_2d_polar) if polar else (ws2, vs_321_2d)

    @tf.function(input_signature=[tf.TensorSpec([None, 2], tf.float64)])
    def f(x):
        with tf.GradientTape() as g:
            g.watch(x)
            y = ws.loss(x)
        return y, g.gradient(y, x)

    @tf.function(input_signature=[tf.TensorSpec([None, 2], tf.float64), tf.TensorSpec([None, 1], tf.float64)])
    def f_c(x, c):
        return ws.loss(x, curves=c)

    rng = np.random.default_rng(23)
    for B in (3, 7):
        x = tf.constant(_polar_np(rng.uniform(0.0, 2.0, size=[B, 2])) if polar else rng.uniform(0.0, 2.0, size=[B, 2]))
        y, gr = f(x)
        np.testing.assert_allclose(y.numpy(), vs.loss(x).numpy(), rtol=1e-10, atol=1e-10)
        cc = tf.fill([B, 1], tf.constant(0.02, tf.float64))
        np.testing.assert_allclose(f_c(x, cc).numpy(), vs.loss(x, curves=cc).numpy(), rtol=1e-10, atol=1e-10)


def test_perms_at_takes_flat_indices_like_vector_space(vs_321_2d, ws2):
    assert ws2.permutation_count == vs_321_2d.permutation_count == ws2.num_vectors ** 2
    flat = np.array([0, 1, ws2.num_vectors, 5 * ws2.num_vectors + 3, ws2.permutation_count - 1])
    np.testing.assert_array_equal(ws2.perms_at(flat).numpy(), vs_321_2d.perms_at(flat).numpy())
    np.testing.assert_array_equal(ws2.perms_at([int(flat[3])]).numpy(), vs_321_2d.perms_at([int(flat[3])]).numpy())
    np.testing.assert_array_equal(ws2.perms_at(flat.reshape(5, 1)).numpy().shape, (5, 1, 2, ws2.n_primes))
    for bad in ([-1], [ws2.permutation_count]):
        with pytest.raises(ValueError):
            ws2.perms_at(bad)
    # winners can hand back flat indices, consistent with the per-voice form
    rng = np.random.default_rng(24)
    x = _points(rng, 12, 2)
    loss, idx = ws2.winners(x, 0.01)
    loss_f, flat_w = ws2.winners(x, 0.01, return_flat=True)
    np.testing.assert_array_equal(flat_w, idx[:, 0] * ws2.num_vectors + idx[:, 1])
    np.testing.assert_array_equal(ws2.perms_at(flat_w).numpy(), ws2.perms_from_indices(idx))
    np.testing.assert_array_equal(ws2.flat_indices(idx), flat_w)


def test_perms_at_flat_indices_beyond_int64():
    # 2 vectors over 70 dimensions: 2**70 permutations, indices are Python ints
    vectors = np.array([[0.0], [1.0]])
    ws = WindowedSpace(vectors, dimensions=70)
    assert ws.permutation_count == 2 ** 70
    flat = [2 ** 70 - 1, 1, 2 ** 69, 0]
    got = ws.perms_at(flat).numpy()[..., 0]
    for row, f in zip(got, flat):
        assert [int(v) for v in row] == [int(b) for b in format(f, "070b")]
    with pytest.raises(ValueError):
        ws.perms_at([2 ** 70])


def test_exact_ties_resolve_to_lowest_flat_index():
    # vectors +-1 octave and +-1 fifth-ish: x at the origin ties every sign pattern with equal hd
    vectors = np.array([[0, 1], [1, 0], [-1, 0], [0, -1]], dtype=np.float64)    # primes 2, 3
    for D in (1, 2, 3):
        for polar in (False, True):
            ws = WindowedSpace(vectors, dimensions=D, polar=polar, cache_delta=0)
            hds, pos = _brute_table(ws, D, ("tie", D, polar))
            for xv, c in ((np.zeros(D), 0.3), (np.full(D, 1e-15), 0.3)):
                loss, win = ws.winners(xv[None], c)
                sd = 2.0 ** hds * np.square(pos - xv).sum(-1) / c + hds
                tied = np.flatnonzero(sd <= sd.min() * (1 + 1e-13) + 1e-13)
                assert len(tied) > 1 or D == 1
                _, flat = ws.winners(xv[None], c, return_flat=True)
                assert flat[0] == tied.min(), (D, polar, flat, tied)


def test_concurrent_searches_are_serialised(vs_321_2d_polar):
    import threading
    ws = WindowedSpace(vs_321_2d_polar.vectors, dimensions=2, polar=True)
    rng = np.random.default_rng(25)
    base = _polar_np(rng.uniform(0.2, 2.0, size=[4, 2]))
    errors, results = [], {}

    def worker(k):
        r = np.random.default_rng(k)
        try:
            for step in range(25):
                x = base + 2e-3 * step * np.ones_like(base) * (1 + k * 0.1)
                results[(k, step)] = (x, ws.winners(x, 0.005))
        except BaseException as e:   # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors, errors
    ref = WindowedSpace(vs_321_2d_polar.vectors, dimensions=2, polar=True, cache_delta=0)
    for (k, step), (x, (loss, idx)) in results.items():
        rl, ri = ref.winners(x, 0.005)
        np.testing.assert_allclose(loss, rl, rtol=1e-12)
        np.testing.assert_array_equal(idx, ri)


def test_pd1_is_bit_identical_to_vector_space(vs_321_2d, ws2):
    ws = ws2
    from harmonic_distance import tenney
    ref = tenney.pd_aggregate_graph(tf.cast(vs_321_2d.vectors[:, None, :], tf.float64)).numpy()[:, 0]
    np.testing.assert_array_equal(ws.pd1, ref)
    # a voice sitting exactly on a just ratio is an exact fixed point of the loss in both spaces
    on = tf.constant([[ws.pd1[3], ws.pd1[5]]], tf.float64)
    g = tf.Variable(on)
    with tf.GradientTape() as t:
        y = ws.loss(g, curves=0.01)
    assert np.isfinite(y.numpy()).all()


# ---------------------------------------------------------------------------
# list reuse: the in-graph candidate lists must reproduce the exact search
# ---------------------------------------------------------------------------

def _pair(vectors, D, polar, **kw):
    """(list-reusing space, exact reference space without list reuse)."""
    return (WindowedSpace(vectors, dimensions=D, polar=polar, **kw),
            WindowedSpace(vectors, dimensions=D, polar=polar, reuse_lists=False))


def _loss_grad(ws, x, c):
    xv = tf.Variable(x)
    with tf.GradientTape() as g:
        y = ws.loss(xv, curves=c)
    return y.numpy(), g.gradient(y, xv).numpy()


def _assert_same(ws, ref, x, c, where=""):
    la, ga = _loss_grad(ws, x, c)
    lb, gb = _loss_grad(ref, x, c)
    sa = ws.last_indices
    wl, wi = ref.winners(x, c)
    np.testing.assert_allclose(la, lb, rtol=1e-12, atol=1e-12, err_msg=where)
    np.testing.assert_allclose(ga, gb, rtol=1e-11, atol=1e-11, err_msg=where)
    np.testing.assert_array_equal(sa, wi, err_msg=where)


def _space_vectors(D, vs_321_2d, vs_31_3d_none):
    return vs_321_2d.vectors if D == 2 else vs_31_3d_none.vectors


def _point(rng, B, D, polar):
    x = rng.uniform(0.0, 2.2, size=[B, D])
    return _polar_np(x) if polar else x


@pytest.mark.parametrize("polar", [False, True])
@pytest.mark.parametrize("D", [2, 3])
@pytest.mark.parametrize("c", [1e-4, 0.005])
def test_lists_match_exact_along_descents_and_jumps(D, polar, c, vs_321_2d, vs_31_3d_none):
    vecs = _space_vectors(D, vs_321_2d, vs_31_3d_none)
    # small radius and a small capacity so steps cross the ball, rows grow, shrink and overflow
    ws, ref = _pair(vecs, D, polar, list_radius=0.004, list_capacity=6, list_radius_max=0.02)
    rng = np.random.default_rng(100 + D + 7 * polar)
    B = 5
    x = _point(rng, B, D, polar)
    cv = np.full([B, 1], c)
    for step in range(90):
        if step in (30, 60):
            x[rng.integers(B)] = _point(rng, 1, D, polar)[0]            # a random jump of one row
        if step == 75:
            x = _point(rng, B, D, polar)                                 # everything jumps
        # slow drift (stays inside balls), then bigger steps that cross the radius
        x = x + (2e-4 if step < 40 else 3e-3) * rng.standard_normal(x.shape)
        _assert_same(ws, ref, x, cv, where=f"step {step}")
        assert np.all(ws.last_stats >= 1) and np.all(ws.last_stats <= 6)


@pytest.mark.parametrize("polar", [False, True])
def test_lists_curve_changes_and_batch_size_changes(polar, vs_321_2d):
    ws, ref = _pair(vs_321_2d.vectors, 2, polar, list_radius=0.01)
    rng = np.random.default_rng(31)
    x = _point(rng, 4, 2, polar)
    cv = np.full([4, 1], 0.005)
    for step in range(40):
        x = x + 5e-4 * rng.standard_normal(x.shape)
        if step == 10:
            cv[1, 0] = 0.01                                             # one row changes curve
        if step == 20:
            cv = np.full([4, 1], 0.002)                                 # all rows change curve
        if step == 30:
            x = np.vstack([x, _point(rng, 3, 2, polar)])                # batch grows 4 -> 7
            cv = np.full([7, 1], 0.005)
        _assert_same(ws, ref, x, cv, where=f"step {step}")
    x = x[:2]
    cv = cv[:2]
    for step in range(10):                                              # shrinks to 2
        x = x + 5e-4 * rng.standard_normal(x.shape)
        _assert_same(ws, ref, x, cv, where=f"shrunk step {step}")
    _assert_same(ws, ref, x, 0.01)                                      # scalar curve, same rows


@pytest.mark.parametrize("polar", [False, True])
def test_lists_nan_rows_go_and_come_back(polar, vs_321_2d):
    ws, ref = _pair(vs_321_2d.vectors, 2, polar)
    rng = np.random.default_rng(32)
    x = _point(rng, 6, 2, polar)
    cv = np.full([6, 1], 0.005)
    good = np.array([0, 2, 3, 5])
    for step in range(30):
        x = x + 3e-4 * rng.standard_normal(x.shape)
        xb = x.copy()
        if 8 <= step < 14:
            xb[1] = [np.nan, 0.5]
            xb[4] = [0.5, np.inf]
        la, ga = _loss_grad(ws, xb, cv)
        if 8 <= step < 14:
            assert np.isnan(la[[1, 4]]).all() and np.isnan(ga[[1, 4]]).all()
            assert (ws.last_indices[[1, 4]] == -1).all()
            lb, gb = _loss_grad(ref, xb[good], cv[good])
            np.testing.assert_allclose(la[good], lb, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(ga[good], gb, rtol=1e-11, atol=1e-11)
        else:
            _assert_same(ws, ref, xb, cv, where=f"step {step}")
    # a row that went NaN comes back at a different place
    x[1] = _point(rng, 1, 2, polar)[0]
    _assert_same(ws, ref, x, cv)


def test_lists_are_reused_and_rebuilt_only_when_needed(vs_321_2d, ws_321_2d_host):
    ws = WindowedSpace(vs_321_2d.vectors, dimensions=2, list_radius=0.02)
    rng = np.random.default_rng(33)
    x = _point(rng, 3, 2, False)
    ws.loss(x, curves=0.005)                                            # first build: the exact winner only (radius 0)
    assert np.all(ws._state.numpy()[:, slice(*ws._cols["rad"])] == 0.0)
    ws.loss(x + 1e-5, curves=0.005)                                     # leaves the radius-0 ball: full-radius lists
    assert np.all(ws._state.numpy()[:, slice(*ws._cols["rad"])] > 1e-3)
    built = ws._state.numpy().copy()
    ws.loss(x + 1e-4, curves=0.005)                                     # inside the ball: lists untouched
    np.testing.assert_array_equal(ws._state.numpy(), built)
    ws.loss(x + 0.5, curves=0.005)                                      # far outside: rebuilt
    assert not np.array_equal(ws._state.numpy(), built)
    ws.loss(x + 0.5, curves=0.006)                                      # other curve: rebuilt
    cb = ws._state.numpy()[:, slice(*ws._cols["cb"])]
    np.testing.assert_array_equal(cb, 0.006)
    ws.reset_cache()
    assert ws._state.numpy().shape[0] == 0 and ws.last_stats is None
    ref = ws_321_2d_host
    np.testing.assert_allclose(ws.loss(x, curves=0.005).numpy(), ref.loss(x, curves=0.005).numpy(), rtol=1e-12)


@pytest.mark.parametrize("polar", [False, True])
def test_uncertified_builder_rows_still_exact(polar, vs_321_2d):
    ws, ref = _pair(vs_321_2d.vectors, 2, polar, list_radius=0.01)
    calls = []

    def lying_builder(x, c, delta, warm):
        calls.append(1)
        R = tf.shape(x)[0]
        L = ws.list_capacity
        idx = tf.zeros([R, L, 2], tf.int32)                      # garbage lists (all the unison) ...
        valid = tf.concat([tf.ones([R, 1], tf.bool), tf.zeros([R, L - 1], tf.bool)], 1)
        return idx, valid, tf.zeros([R], tf.bool)               # ... and nothing is certified
    ws.set_builder(lying_builder)
    rng = np.random.default_rng(34)
    x = _point(rng, 5, 2, polar)
    cv = np.full([5, 1], 0.005)
    for step in range(25):
        x = x + (3e-4 if step < 12 else 4e-3) * rng.standard_normal(x.shape)
        _assert_same(ws, ref, x, cv, where=f"step {step}")
    assert calls


@pytest.mark.parametrize("polar", [False, True])
def test_certified_exact_builder_is_used(polar, vs_321_2d):
    # a custom builder that delegates to the host builder: certified rows are stored as given
    ws, ref = _pair(vs_321_2d.vectors, 2, polar, list_radius=0.01)
    seen = []

    def delegating(x, c, delta, warm):
        def f(x_, c_, d_, w_):
            idx, valid, used = ws._host_build_np(x_, c_, d_, w_)
            seen.append(float(np.max(d_)))
            return idx, valid, used >= d_ * (1 - 1e-9)
        idx, valid, cert = tf.numpy_function(f, [x, c, delta, warm], [tf.int32, tf.bool, tf.bool])
        idx.set_shape([None, ws.list_capacity, 2]); valid.set_shape([None, ws.list_capacity]); cert.set_shape([None])
        return idx, valid, cert
    ws.set_builder(delegating)
    rng = np.random.default_rng(35)
    x = _point(rng, 4, 2, polar)
    cv = np.full([4, 1], 0.005)
    for step in range(20):
        x = x + 5e-4 * rng.standard_normal(x.shape)
        _assert_same(ws, ref, x, cv, where=f"step {step}")
    assert seen


@pytest.mark.parametrize("polar", [False, True])
def test_lists_unknown_batch_dimension_in_tf_function(polar, vs_321_2d):
    ws, ref = _pair(vs_321_2d.vectors, 2, polar)

    @tf.function(input_signature=[tf.TensorSpec([None, 2], tf.float64), tf.TensorSpec([None, 1], tf.float64)])
    def f(x, c):
        with tf.GradientTape() as g:
            g.watch(x)
            y = ws.loss(x, curves=c)
        return y, g.gradient(y, x)

    rng = np.random.default_rng(36)
    for B in (3, 7, 3, 1, 7):
        x = _point(rng, B, 2, polar)
        for _ in range(3):
            x = x + 1e-3 * rng.standard_normal(x.shape)
            cv = np.full([B, 1], 0.005)
            y, gr = f(tf.constant(x), tf.constant(cv))
            ly, lg = _loss_grad(ref, x, cv)
            np.testing.assert_allclose(y.numpy(), ly, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(gr.numpy(), lg, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("polar", [False, True])
def test_lists_through_minimizer_with_active_mask(polar, vs_321_2d, vs_321_2d_polar):
    vecs = vs_321_2d.vectors
    ws, ref = _pair(vecs, 2, polar, list_radius=0.005)
    start = np.array([[1.02, 1.49], [1.24, 1.61], [1.33, 1.99], [0.51, 1.0]])
    if polar:
        start = _polar_np(np.log2(start))
    else:
        start = np.log2(start)
    out = []
    for space in (ws, ref):
        m = hd.optimize.Minimizer(dimensions=2, batch_size=4, c=0.005, vs=space, max_iters=60,
                                  convergence_threshold=1e-30)
        m.log_pitches.assign(start)
        m.set_active_mask([1, 0, 1, 1])
        m.minimize()
        mid = m.log_pitches.numpy()
        m.set_active_mask([1, 1, 1, 0])           # masks with holes, changed after tracing
        m.set_curves([0.005, 0.006, 0.005, 0.004])  # curve changes mid-run
        m.minimize()
        out.append((mid, m.log_pitches.numpy(), m.loss().numpy()))
    for a, b in zip(out[0], out[1]):
        np.testing.assert_allclose(a, b, atol=1e-9)
    np.testing.assert_array_equal(out[0][0][1], start[1])                 # masked row never moved


def test_lists_thread_safety_of_state_updates(vs_321_2d, ws_321_2d_host):
    import threading
    ws = WindowedSpace(vs_321_2d.vectors, dimensions=2, list_radius=0.003)
    ref = ws_321_2d_host
    base = _point(np.random.default_rng(37), 4, 2, False)
    errors, results = [], {}

    def worker(k):
        try:
            for step in range(30):
                x = base + 1e-3 * step * (1 + 0.1 * k) * np.ones_like(base)
                results[(k, step)] = (x, ws.winners(x, 0.005))
        except BaseException as e:   # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors, errors
    for (k, step), (x, (loss, idx)) in results.items():
        rl, ri = ref.winners(x, 0.005)
        np.testing.assert_allclose(loss, rl, rtol=1e-12)
        np.testing.assert_array_equal(idx, ri)


def test_list_arguments_are_validated(vs_321_1d):
    for kw in (dict(list_capacity=0), dict(list_radius=-1.0), dict(list_radius_max=float("nan")),
               dict(list_radius_min=1.0, list_radius_max=0.5), dict(list_budget=0)):
        with pytest.raises(ValueError):
            WindowedSpace(vs_321_1d.vectors, dimensions=1, **kw)


@pytest.mark.parametrize("polar", [False, True])
def test_lists_with_xla_fusion_and_pinned_device_are_exact(polar, vs_321_2d, ws_321_2d_host, ws_321_2d_polar_host):
    # the GPU configuration (jit_compile'd fast path) must give the same answers; here on the CPU
    ws = WindowedSpace(vs_321_2d.vectors, dimensions=2, polar=polar, jit=True, device="/CPU:0", list_radius=0.004)
    ref = ws_321_2d_polar_host if polar else ws_321_2d_host
    rng = np.random.default_rng(38)
    x = _point(rng, 4, 2, polar)
    cv = np.full([4, 1], 0.005)
    for step in range(25):
        x = x + (3e-4 if step < 15 else 4e-3) * rng.standard_normal(x.shape)
        if step == 20:
            x[0] = [np.nan, 1.0]
        if step == 22:
            x[0] = _point(rng, 1, 2, polar)[0]
        if step == 20:
            la, _ = _loss_grad(ws, x, cv)
            assert np.isnan(la[0])
            continue
        _assert_same(ws, ref, x, cv, where=f"step {step}")


@pytest.mark.parametrize("polar", [False, True])
def test_lists_match_exact_at_d6_along_fast_descents(polar):
    # the realistic configuration: 6 voices, list radius growing and shrinking along fast descents
    kw = dict(prime_limits=[19, 6, 2, 1], pd_bounds=(0.0, 4.0), hd_limit=9.0, dimensions=6, polar=polar)
    ws, ref = WindowedSpace(**kw), WindowedSpace(reuse_lists=False, **kw)
    m = hd.optimize.Minimizer(dimensions=6, batch_size=3, vs=ws, c=0.005, learning_rate=1.0, max_iters=1)
    rng = np.random.default_rng(39)
    x0 = rng.uniform(0.1, 1.9, [3, 6])
    m.set_real_log_pitches(x0) if polar else m.log_pitches.assign(x0)
    cv = np.full([3, 1], 0.005)
    for step in range(60):
        m.opt_minimize()
        _assert_same(ws, ref, m.log_pitches.numpy(), cv, where=f"step {step}")
    assert ws.last_stats.max() <= ws.list_capacity


# ---------------------------------------------------------------------------
# beam.py as the rebuild builder
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("polar", [False, True])
@pytest.mark.parametrize("D", [2, 3])
@pytest.mark.parametrize("caps", [dict(), dict(beam_K=2, beam_M=2)])    # tiny caps: most rows uncertified
def test_beam_builder_matches_exact_along_descents_and_jumps(D, polar, caps, vs_321_2d, vs_31_3d_none):
    vecs = _space_vectors(D, vs_321_2d, vs_31_3d_none)
    ws, ref = _pair(vecs, D, polar, builder="beam", beam_min_rows=1, list_radius=0.004, list_capacity=8, list_radius_max=0.02, **caps)
    assert ws._beam is not None
    rng = np.random.default_rng(200 + D + 7 * polar)
    B = 4
    x = _point(rng, B, D, polar)
    cv = np.full([B, 1], 0.005)
    for step in range(60):
        if step in (20, 40):
            x[rng.integers(B)] = _point(rng, 1, D, polar)[0]
        if step == 50:
            cv = np.full([B + 1, 1], 0.002)                           # curve and batch-size change
            x = np.vstack([x, _point(rng, 1, D, polar)])
        x = x + (2e-4 if step < 25 else 3e-3) * rng.standard_normal(x.shape)
        _assert_same(ws, ref, x, cv, where=f"step {step}")


def test_builder_selection(vs_321_2d, monkeypatch):
    v = vs_321_2d.vectors
    assert WindowedSpace(v, dimensions=2)._beam is None                      # auto = host
    assert WindowedSpace(v, dimensions=2, builder="host")._beam is None
    assert WindowedSpace(v, dimensions=2, builder="beam")._beam is not None
    assert WindowedSpace(v, dimensions=2, polar=True, builder="beam")._beam is not None
    monkeypatch.setattr(tf.config, "list_logical_devices", lambda kind=None: ["gpu"] if kind == "GPU" else [])
    assert WindowedSpace(v, dimensions=2)._beam is None                      # auto stays on the host (measured)
    assert WindowedSpace(v, dimensions=2, polar=True)._beam is None
    assert WindowedSpace(v, dimensions=2, builder="host")._beam is None
    assert WindowedSpace(v, dimensions=2, builder="beam")._beam_device == "/GPU:0"
    fn = lambda *a: None
    assert WindowedSpace(v, dimensions=2, builder=fn)._builder is fn
    with pytest.raises(ValueError):
        WindowedSpace(v, dimensions=2, builder="gpu")


def test_beam_hybrid_uses_host_for_few_warm_rows(vs_321_2d):
    # default beam_min_rows: fresh rows go to the beam, a single warm row to the host; both exact
    ws, ref = _pair(vs_321_2d.vectors, 2, False, builder="beam", list_radius=0.004)
    rng = np.random.default_rng(41)
    x = _point(rng, 6, 2, False)
    cv = np.full([6, 1], 0.005)
    for step in range(40):
        x = x + (2e-4 if step < 20 else 3e-3) * rng.standard_normal(x.shape)
        _assert_same(ws, ref, x, cv, where=f"step {step}")


@pytest.mark.slow
@pytest.mark.parametrize("polar", [False, True])
def test_beam_builder_matches_exact_at_d6(polar):
    kw = dict(prime_limits=[19, 6, 2, 1], pd_bounds=(0.0, 4.0), hd_limit=9.0, dimensions=6, polar=polar)
    ws = WindowedSpace(builder="beam", beam_min_rows=1, **kw)
    ref = WindowedSpace(reuse_lists=False, **kw)
    m = hd.optimize.Minimizer(dimensions=6, batch_size=3, vs=ws, c=0.005, learning_rate=1.0, max_iters=1)
    rng = np.random.default_rng(42)
    x0 = rng.uniform(0.1, 1.9, [3, 6])
    m.set_real_log_pitches(x0) if polar else m.log_pitches.assign(x0)
    cv = np.full([3, 1], 0.005)
    for step in range(25):
        m.opt_minimize()
        x = m.log_pitches.numpy()
        if step == 12:
            x[1] = ws._to_unit_circle(rng.uniform(0.1, 1.9, 6)) if polar else rng.uniform(0.1, 1.9, 6)
            m.log_pitches.assign(x)
        _assert_same(ws, ref, x, cv, where=f"step {step}")


# -- review fixes: reset_cache, input dtypes, device-independent tables, XLA fallback, table build ----

def test_reset_cache_clears_host_search_stats(vs_31_1d):
    ws = WindowedSpace(vs_31_1d.vectors, dimensions=1, reuse_lists=False)
    ws.loss(np.array([[0.3], [1.2]]), curves=0.01)
    assert ws.last_stats is not None and ws.last_indices is not None
    ws.reset_cache()
    assert ws.last_stats is None and ws.last_indices is None


@pytest.mark.parametrize("reuse_lists", [True, False])
def test_other_float_dtypes_are_accepted(reuse_lists, vs_321_2d, ws2, ws_321_2d_host):
    ws = ws2 if reuse_lists else ws_321_2d_host
    x32 = np.random.default_rng(50).uniform(0.0, 2.0, [5, 2]).astype(np.float32)
    x = x32.astype(np.float64)
    exp_loss, exp_idx = ws.winners(x, 0.01)
    for make in (tf.constant, tf.Variable, np.asarray):
        arg = make(x32)
        np.testing.assert_allclose(ws.loss(arg, curves=0.01).numpy(), exp_loss, rtol=1e-12)
        loss, idx = ws.winners(arg, 0.01)
        np.testing.assert_allclose(loss, exp_loss, rtol=1e-12)
        np.testing.assert_array_equal(idx, exp_idx)
        np.testing.assert_array_equal(ws.closest_from_log(arg, 0.01).numpy(), ws.closest_from_log(x, 0.01).numpy())
    # a float32 tensor inside a function gets a gradient back in its own dtype
    v = tf.Variable(x32)
    with tf.GradientTape() as tape:
        y = ws.loss(v, curves=0.01)
    assert tape.gradient(y, v).dtype == tf.float32


@pytest.mark.parametrize("polar", [False, True])
def test_loss_near_chords_matches_vector_space_to_the_tie_tolerance(polar, vs_321_2d, vs_321_2d_polar, ws2, ws2p):
    # With the pitch table computed on a GPU, log2 differs from the CPU's by a few ulp, which 2^h / c
    # amplified to ~1e-12 relative in the loss near a chord (above the 1e-13 tie tolerance): run with
    # HD_TEST_GPU=1 to exercise it. The tables must be bit-identical whatever device is visible.
    vs, ws = (vs_321_2d_polar, ws2p) if polar else (vs_321_2d, ws2)
    pds = vs.pds.numpy()
    rng = np.random.default_rng(51)
    x = pds[rng.integers(0, len(pds), 200)] + rng.normal(0.0, 1e-2, [200, 2])
    cv = tf.fill([200, 1], tf.constant(0.005, tf.float64))
    np.testing.assert_allclose(ws.loss(tf.constant(x), cv).numpy(), vs.loss(tf.constant(x), cv).numpy(),
                               rtol=2e-14, atol=0)


def test_pitch_table_is_built_on_the_cpu(monkeypatch, vs_31_1d):
    from harmonic_distance import tenney
    seen = []
    real = tenney.pd_aggregate_graph

    def spy(vectors):
        seen.append(tf.constant(0.0).device)
        return real(vectors)

    monkeypatch.setattr(tenney, "pd_aggregate_graph", spy)
    WindowedSpace(vs_31_1d.vectors, dimensions=1)
    assert seen and all("CPU" in d.upper() for d in seen), seen


def test_pair_table_is_built_in_row_blocks(monkeypatch, vs_321_2d):
    from harmonic_distance import windowed
    ref = WindowedSpace(vs_321_2d.vectors, dimensions=2)
    monkeypatch.setattr(windowed, "_PAIR_BLOCK_ELEMENTS", 1)          # one row per block
    tiny = WindowedSpace(vs_321_2d.vectors, dimensions=2)
    np.testing.assert_array_equal(tiny.T, ref.T)
    w = vs_321_2d.vectors.numpy() * np.log2(hd.PRIMES[: tiny.n_primes])
    np.testing.assert_allclose(tiny.T, np.abs(w[:, None] - w[None]).sum(-1), rtol=0, atol=0)


def test_too_many_vectors_is_a_clear_error(monkeypatch):
    from harmonic_distance import windowed
    monkeypatch.setattr(windowed, "MAX_VECTORS", 5)
    with pytest.raises(ValueError, match="too many"):
        WindowedSpace(np.arange(6.0)[:, None], dimensions=1)
    WindowedSpace(np.arange(5.0)[:, None], dimensions=1)             # at the limit is fine


@pytest.fixture
def xla_unavailable(monkeypatch):
    """tf.function(jit_compile=True) functions raise UnimplementedError when called, like a failed XLA compile."""
    real = tf.function

    def fake(func=None, **kw):
        if func is None:
            return lambda f: fake(f, **kw)
        fn = real(func, **kw)
        if not kw.get("jit_compile"):
            return fn

        def boom(*a, **k):
            raise tf.errors.UnimplementedError(None, None, "XLA is not available")
        return boom

    monkeypatch.setattr(tf, "function", fake)


def test_xla_failure_of_the_fast_path_falls_back_to_graph_mode(xla_unavailable, vs_321_2d, ws_321_2d_host):
    with pytest.warns(UserWarning, match="falling back"):
        ws = WindowedSpace(vs_321_2d.vectors, dimensions=2, jit=True, device="/CPU:0")
    x = np.random.default_rng(52).uniform(0.0, 2.0, [6, 2])
    np.testing.assert_allclose(ws.loss(x, curves=0.01).numpy(), ws_321_2d_host.loss(x, curves=0.01).numpy(), rtol=1e-12)
    assert ws._fused == ws._fused_impl                                   # plain graph functions


def test_beam_builder_probes_xla_once_when_resolved(monkeypatch, vs_321_2d):
    from harmonic_distance import beam
    calls = []
    real = beam.make_list_search

    def spy(*a, **k):
        search = real(*a, **k)
        warm = search.warmup
        search.warmup = lambda: (calls.append(1), warm())[1]
        return search

    monkeypatch.setattr(beam, "make_list_search", spy)
    ws = WindowedSpace(vs_321_2d.vectors, dimensions=2, builder="beam")
    assert ws._beam is not None and calls == [1]
