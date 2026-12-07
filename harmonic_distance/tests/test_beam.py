import itertools

import numpy as np
import pytest
import tensorflow as tf

from harmonic_distance.beam import make_list_search
from harmonic_distance.windowed import WindowedSpace


class Brute:
    """All V**D chords of a small space, positions and hds, for exhaustive checks."""

    def __init__(self, vectors, D, polar):
        ws = WindowedSpace(vectors, dimensions=D, polar=polar)
        self.ws, self.D, self.polar, self.V = ws, D, polar, ws.num_vectors
        self.all = np.array(list(itertools.product(range(self.V), repeat=D)), dtype=np.int64)
        S = ws.hd1[self.all].sum(1)
        for d in range(D):
            for e in range(d + 1, D):
                S = S + ws.T[self.all[:, d], self.all[:, e]]
        self.H = S / D
        P = ws.pd1[self.all]
        self.P = ws._to_unit_circle(P) if polar else P
        self.radix = np.array([self.V ** (D - 1 - d) for d in range(D)])

    def flat(self, idx):
        return (np.asarray(idx) * self.radix).sum(-1)

    def sd(self, x, c):
        return 2.0 ** self.H * np.square(self.P - x).sum(1) / c + self.H

    def search(self, **kw):
        ws = self.ws
        return make_list_search(ws.pd1, ws.hd1, ws.T, self.D, polar=self.polar, jit_compile=False, **kw)

    def points(self, rng, n):
        x = rng.uniform(-0.5, 2.0, (n, self.D))
        on = self.P[rng.integers(0, len(self.P), n // 4)]
        x[: n // 4] = on                                           # exactly on chords
        x[n // 4: n // 2] = on + 1e-9 * rng.standard_normal(on.shape)   # next to chords
        i = rng.integers(0, len(self.P), (n // 4, 2))               # between two chords (near ties)
        x[n // 2: n // 2 + n // 4] = 0.5 * (self.P[i[:, 0]] + self.P[i[:, 1]])
        return x

    def check(self, fn, rng, x, c, delta, warm=None, nsamples=25):
        """Run fn and verify every certified row; returns (idx, valid, cert)."""
        n = len(x)
        if warm is None:
            warm = -np.ones((n, self.D), np.int32)
        idx, valid, cert = (t.numpy() for t in fn(x, np.full(n, c), np.full(n, delta), warm))
        wrong = 0
        for b in np.flatnonzero(cert):
            listed = set(self.flat(idx[b][valid[b]]).tolist())
            for _ in range(nsamples):
                if delta > 0:
                    u = rng.standard_normal(self.D)
                    u *= delta * rng.uniform() ** (1.0 / self.D) / np.linalg.norm(u)
                else:
                    u = 0.0
                sd = self.sd(x[b] + u, c)
                tied = np.flatnonzero(sd <= sd.min() * (1 + 1e-12) + 1e-12)
                if not all(int(self.flat(self.all[t])) in listed for t in tied):
                    wrong += 1
        assert wrong == 0, f"{wrong} certified-wrong samples (c={c}, delta={delta})"
        return idx, valid, cert


@pytest.fixture(scope="module", params=[(2, False), (3, False), (2, True), (3, True)],
                ids=["2d", "3d", "2d-polar", "3d-polar"])
def brute(request, vs_321_1d):
    D, polar = request.param
    return Brute(vs_321_1d.vectors, D, polar)


@pytest.fixture(scope="module")
def brute_search(brute):
    return brute.search(K=12, M=64, L=8)


@pytest.mark.parametrize("c", [1e-4, 0.005])
@pytest.mark.parametrize("delta", [0.0, 0.02])
def test_certified_lists_contain_every_minimiser(brute, brute_search, c, delta):
    rng = np.random.default_rng(1)
    x = brute.points(rng, 48)
    _, _, cert = brute.check(brute_search, rng, x, c, delta)
    assert cert.any()                       # the check would be vacuous otherwise


@pytest.mark.parametrize("polar", [False, True])
def test_small_caps_flag_instead_of_failing(vs_321_1d, polar):
    brute = Brute(vs_321_1d.vectors, 3, polar)
    rng = np.random.default_rng(2)
    x = brute.points(rng, 48)
    n_cert = {}
    for name, kw in {"tiny": dict(K=2, M=2, L=1), "big": dict(K=16, M=128, L=8)}.items():
        fn = brute.search(**kw)
        for c, delta in [(0.005, 0.0), (0.005, 0.02)]:
            _, _, cert = brute.check(fn, rng, x, c, delta)
            n_cert[name, c, delta] = int(cert.sum())
    assert n_cert["tiny", 0.005, 0.02] < len(x)             # the caps really bite ...
    assert n_cert["big", 0.005, 0.0] > n_cert["tiny", 0.005, 0.0]   # ... and larger caps certify more
    assert n_cert["big", 0.005, 0.0] > 0


@pytest.mark.parametrize("polar", [False, True])
def test_warm_chord_is_listed_first(vs_321_1d, polar):
    brute = Brute(vs_321_1d.vectors, 2, polar)
    fn = brute.search(K=6, M=16, L=4)
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 2, (20, 2))
    warm = rng.integers(0, brute.V, (20, 2)).astype(np.int32)         # arbitrary, mostly poor chords
    warm[::3, :] = -1                                                  # none
    warm[1::7, 1] = -1                                                 # partially missing = none
    idx, valid, cert = brute.check(fn, rng, x, 0.005, 0.01, warm=warm)
    ok = (warm >= 0).all(1)
    assert (idx[ok, 0] == warm[ok]).all() and valid[ok, 0].all()
    # also when the warm chord is the exact winner (dedup: it must not be listed twice)
    win = np.array([brute.all[np.argmin(brute.sd(p, 0.005))] for p in x]).astype(np.int32)
    idx, valid, cert = brute.check(fn, rng, x, 0.005, 0.01, warm=win)
    assert (idx[:, 0] == win).all()
    for b in range(len(x)):
        flat = brute.flat(idx[b][valid[b]])
        assert len(set(flat.tolist())) == len(flat)


@pytest.mark.parametrize("polar", [False, True])
def test_bad_rows_are_isolated(vs_321_1d, polar):
    brute = Brute(vs_321_1d.vectors, 2, polar)
    fn = brute.search(K=8, M=32, L=4)
    rng = np.random.default_rng(4)
    n = 12
    x = rng.uniform(0, 2, (n, 2))
    c = np.full(n, 0.005)
    delta = np.full(n, 0.01)
    warm = -np.ones((n, 2), np.int32)
    ref = [t.numpy() for t in fn(x, c, delta, warm)]
    xb, cb, db = x.copy(), c.copy(), delta.copy()
    xb[1, 0] = np.nan
    xb[3, 1] = np.inf
    cb[5] = 0.0
    cb[6] = -1.0
    cb[7] = np.nan
    db[8] = -0.1
    db[9] = np.nan
    bad = [1, 3, 5, 6, 7, 8, 9]
    out = [t.numpy() for t in fn(xb, cb, db, warm)]
    assert not out[2][bad].any() and not out[1][bad].any()
    good = [b for b in range(n) if b not in bad]
    for r, o in zip(ref, out):
        np.testing.assert_array_equal(r[good], o[good])
    # a bad warm chord (out of range) is ignored, not an error
    w = warm.copy()
    w[0] = [brute.V, 0]
    out = [t.numpy() for t in fn(x, c, delta, w)]
    np.testing.assert_array_equal(out[0][1:], ref[0][1:])


def test_unknown_batch_dimension_in_tf_function(vs_321_1d):
    brute = Brute(vs_321_1d.vectors, 2, False)
    fn = brute.search(K=8, M=32, L=4)

    @tf.function(input_signature=[tf.TensorSpec([None, 2], tf.float64)])
    def go(x):
        n = tf.shape(x)[0]
        idx, valid, cert = fn.raw(x, tf.fill([n], tf.constant(0.005, tf.float64)),
                                  tf.fill([n], tf.constant(0.01, tf.float64)),
                                  -tf.ones([n, 2], tf.int32))
        return idx, valid, cert

    rng = np.random.default_rng(5)
    for n in (1, 3, 17):
        x = rng.uniform(0, 2, (n, 2))
        idx, valid, cert = (t.numpy() for t in go(tf.constant(x)))
        assert idx.shape == (n, 4, 2) and valid.shape == (n, 4) and cert.shape == (n,)
        ref = fn(x, np.full(n, 0.005), np.full(n, 0.01), -np.ones((n, 2), np.int32))
        np.testing.assert_array_equal(idx, ref[0].numpy())
        np.testing.assert_array_equal(cert, ref[2].numpy())
    # the public callable also takes any batch size without retracing errors
    for n in (1, 2, 5):
        out = fn(rng.uniform(0, 2, (n, 2)), np.full(n, 0.005), np.zeros(n), -np.ones((n, 2), np.int32))
        assert out[0].shape == (n, 4, 2)


def test_jit_compile_matches_eager(vs_321_1d):
    brute = Brute(vs_321_1d.vectors, 2, False)
    ws = brute.ws
    eager = brute.search(K=6, M=16, L=4)
    jit = make_list_search(ws.pd1, ws.hd1, ws.T, 2, K=6, M=16, L=4, jit_compile=True)
    rng = np.random.default_rng(6)
    x = rng.uniform(0, 2, (9, 2))
    args = (x, np.full(9, 0.005), np.full(9, 0.01), -np.ones((9, 2), np.int32))
    a, b = eager(*args), jit(*args)
    for u, v in zip(a, b):
        np.testing.assert_array_equal(u.numpy(), v.numpy())


def test_one_dimension(vs_321_1d):
    brute = Brute(vs_321_1d.vectors, 1, False)
    fn = brute.search(K=8, M=8, L=4)
    rng = np.random.default_rng(7)
    x = brute.points(rng, 32)
    for delta in (0.0, 0.02):
        _, _, cert = brute.check(fn, rng, x, 0.005, delta)
        assert cert.mean() > 0.8


def test_xla_compile_failure_is_caught_by_the_eager_probe(monkeypatch, vs_321_2d):
    # inside a traced function the search only runs symbolically, so the failure would surface late:
    # warmup() compiles once eagerly and falls back to graph mode
    ws = WindowedSpace(vs_321_2d.vectors, dimensions=2)
    real = tf.function

    def fake(func=None, **kw):
        fn = real(func, **kw)
        if not kw.get("jit_compile"):
            return fn

        def boom(*a, **k):
            raise tf.errors.UnimplementedError(None, None, "XLA is not available")
        return boom

    monkeypatch.setattr(tf, "function", fake)
    s = make_list_search(ws.pd1, ws.hd1, ws.T, 2, jit_compile=True, K=4, M=8, L=4)
    assert s.jit_compile
    with pytest.warns(UserWarning, match="falling back"):
        s.warmup()
    assert not s.jit_compile
    out = s(tf.constant([[0.5, 1.0]], tf.float64), tf.constant([0.01], tf.float64),
            tf.constant([0.0], tf.float64), tf.constant([[-1, -1]], tf.int32))
    assert out[1].numpy().any()
    s.warmup()                                                            # idempotent


@pytest.mark.parametrize("polar", [False, True])
@pytest.mark.parametrize("KML", [(4, 8, 4), (3, 200, 16)])
def test_certified_rows_hold_every_minimiser_in_the_ball(polar, KML, vs_321_2d, vs_321_2d_polar):
    # Direct check of the certificate: at points sampled inside each certified row's ball (and at its
    # centre) every brute-force minimiser (ties to 1e-13) must be in the row's list. Includes random
    # warm chords, near-origin centres (the polar s-window degenerates there) and radii 0 to 0.1.
    K, M, L = KML
    vs = vs_321_2d_polar if polar else vs_321_2d
    ws = WindowedSpace(vs.vectors, dimensions=2, polar=polar, reuse_lists=False)
    V, D = ws.num_vectors, 2
    pds, hds = vs.pds.numpy(), vs.hds.numpy()
    s = make_list_search(ws.pd1, ws.hd1, ws.T, D, polar=polar, K=K, M=M, L=L, jit_compile=False)
    rng = np.random.default_rng(60)
    radix = V ** np.arange(D - 1, -1, -1)
    certified = 0
    for it in range(8):
        B = 16
        if it % 4 == 0:
            x = rng.uniform(-0.1, 1.1, [B, D])
        elif it % 4 == 1:
            x = pds[rng.integers(0, len(pds), B)] + rng.normal(0, 1e-6, [B, D])
        elif it % 4 == 2:
            k = rng.integers(0, len(pds), [2, B])
            x = 0.5 * (pds[k[0]] + pds[k[1]])
        else:
            x = rng.normal(0, 0.02, [B, D])
        c = rng.choice([0.001, 0.005, 0.02, 0.2], [B])
        delta = rng.choice([0.0, 1e-6, 1e-4, 1e-3, 0.01, 0.03, 0.1], [B])
        warm = rng.integers(0, V, [B, D]).astype(np.int32)
        warm[rng.random(B) < 0.5] = -1
        idx, valid, cert = [t.numpy() for t in s(tf.constant(x), tf.constant(c), tf.constant(delta), tf.constant(warm))]
        flat = (idx.astype(np.int64) * radix).sum(-1)
        for b in np.flatnonzero(cert):
            certified += 1
            u = rng.normal(size=[40, D])
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            r = delta[b] * np.concatenate([np.ones(20), rng.random(20) ** (1 / D)])
            pts = np.concatenate([x[b][None], x[b] + u * r[:, None] * (1 - 1e-12)])
            d2 = sum((pts[:, None, d] - pds[None, :, d]) ** 2 for d in range(D))
            sd = 2.0 ** hds[None] * d2 / c[b] + hds[None]
            mins = set(np.unique(np.nonzero(sd <= sd.min(1, keepdims=True) * (1 + 1e-13))[1]).tolist())
            assert mins <= set(flat[b][valid[b]].tolist()), (b, x[b], c[b], delta[b])
    assert certified > 20
