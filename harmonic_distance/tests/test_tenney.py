import pytest
import tensorflow as tf

devices = tf.config.experimental.get_visible_devices('GPU')
if len(devices) > 0:
    tf.config.experimental.set_memory_growth(devices[0], True)

import harmonic_distance as hd
import numpy as np

FIFTH = np.array([[-1.0, 1.0, 0.0]])
FOURTH = np.array([[2.0, -1.0, 0.0]])
UNISON_FIFTH = np.array([
    [0.0, 0.0, 0.0],
    [-1.0, 1.0, 0.0]
    ])
TRIAD = np.array([
        [-2.0, 0.0, 1.0],
        [-1.0, 1.0, 0.0]
    ])

def test_harmonic_distance():
    exp = np.array([2.584962500721156])
    @tf.function
    def res():
        return hd.hd_graph(FIFTH)
    np.testing.assert_almost_equal(exp, res())

def test_harmonic_distances():
    exp = np.array([4.321928094887363, 2.584962500721156])
    @tf.function
    def res():
        return hd.hd_graph(TRIAD)
    np.testing.assert_almost_equal(exp, res())

def test_hd_root_valence():
    exp = np.array([-1.584962500721156])
    @tf.function
    def res():
        return hd.hd_root_valence(FOURTH)
    np.testing.assert_almost_equal(exp, res())

def test_harmonic_distance_aggregate_1d():
    exp = np.array([2.584962500721156])
    @tf.function
    def res():
        return hd.hd_aggregate_graph(FIFTH[None, :, :])
    np.testing.assert_almost_equal(exp, res())

def test_harmonic_distance_aggregate_2d():
    exp = np.array([2.584962500721156])
    @tf.function
    def res():
        return hd.hd_aggregate_graph(UNISON_FIFTH[None, :, :])
    np.testing.assert_almost_equal(exp, res())

def test_harmonic_distance_aggregate():
    exp = np.array([5.9068906])
    @tf.function
    def res():
        return hd.hd_aggregate_graph(TRIAD[None, :, :])
    np.testing.assert_almost_equal(exp, res())

def test_scaled_hd_graph_off():
    log_pitches = np.array([[7.0]]) / 12.0
    vectors = hd.vectors.space_graph(4, 3)
    # It's one higher because it needs to be scaled
    exp = np.array([2.586866037637317])
    @tf.function
    def res():
        return hd.scaled_hd_graph(log_pitches, vectors, c=0.05)
    np.testing.assert_almost_equal(exp, res())

def test_scaled_hd_graph_2d():
    log_pitches = np.array([[7.0, 10.0]]) / 12.0
    vectors = hd.vectors.space_graph(4, 3)
    exp = np.array([4.1831273])
    @tf.function
    def res():
        return hd.scaled_hd_graph(log_pitches, vectors, c=0.1)
    np.testing.assert_almost_equal(exp, res())

def test_rationalize_within_tolerance():
    # Testing against Tenney's 72-TET pitch class 12
    log_pitches = tf.constant(np.array([[12]]) / 72, dtype=tf.float64)
    # Our tolerance window is a strict 0.5 on either side of the central pitch;
    # about 8 cents
    t = 0.5 / 72.0
    # We expect the value 9/8
    exp = np.array([[-3., 2., 0., 0.]])
    vs = hd.vectors.VectorSpace(prime_limits=[6, 4, 3, 3], hd_limit=11.0, pd_bounds=(0.0, 1.0))
    res = hd.tenney.rationalize_within_tolerance(log_pitches, vs.vectors, t)
    np.testing.assert_array_equal(exp, res)


def _reference_hd_aggregate(chord):
    """Explicit numpy reference: sum of the harmonic distances over all pairs
    of pitches (implicit 1/1 root included), divided by the voice count."""
    chord = np.asarray(chord, dtype=np.float64)
    logp = np.log2(hd.PRIMES[:chord.shape[1]])
    pitches = np.vstack([np.zeros(chord.shape[1]), chord])
    total = 0.0
    for i in range(len(pitches)):
        for j in range(i + 1, len(pitches)):
            total += np.sum(np.abs((pitches[i] - pitches[j]) * logp))
    return total / chord.shape[0]


def test_hd_aggregate_matches_reference_1d(vs_321_1d):
    chords = np.asarray(vs_321_1d.vectors)[:, None, :]
    exp = np.array([_reference_hd_aggregate(c) for c in chords])
    np.testing.assert_allclose(hd.hd_aggregate_graph(chords), exp, atol=1e-12)


def test_hd_aggregate_matches_reference_2d(vs_321_2d):
    chords = np.asarray(vs_321_2d.perms)
    assert chords.shape[1] == 2
    exp = np.array([_reference_hd_aggregate(c) for c in chords])
    np.testing.assert_allclose(hd.hd_aggregate_graph(chords), exp, atol=1e-12)


def test_hd_aggregate_matches_reference_3d(vs_321_1d):
    # Random 3-voice chords drawn from the 1d fixture's vectors.
    rng = np.random.default_rng(0)
    vecs = np.asarray(vs_321_1d.vectors)
    chords = vecs[rng.integers(0, len(vecs), size=(200, 3))]
    exp = np.array([_reference_hd_aggregate(c) for c in chords])
    np.testing.assert_allclose(hd.hd_aggregate_graph(chords), exp, atol=1e-12)


def test_hd_aggregate_input_types_and_tracing(vs_321_2d):
    chords = np.asarray(vs_321_2d.perms)[:50]
    exp = np.array([_reference_hd_aggregate(c) for c in chords])
    np.testing.assert_allclose(hd.hd_aggregate_graph(tf.constant(chords)), exp, atol=1e-12)
    np.testing.assert_allclose(hd.hd_aggregate_graph(tf.Variable(chords)), exp, atol=1e-12)
    traced = tf.function(hd.hd_aggregate_graph)
    np.testing.assert_allclose(traced(chords), exp, atol=1e-12)


def test_pd_aggregate_matches_reference(vs_321_2d):
    chords = np.asarray(vs_321_2d.perms)
    primes = np.asarray(hd.PRIMES[:chords.shape[-1]], dtype=np.float64)
    exp = np.log2(np.prod(primes ** chords, axis=-1))
    np.testing.assert_allclose(hd.tenney.pd_aggregate_graph(chords), exp, atol=1e-12)


def test_pd_aggregate_graph_rows_do_not_depend_on_shape_or_position():
    rng = np.random.default_rng(0)
    base = rng.integers(-4, 5, size=(60, 5)).astype(np.float64)
    table = hd.tenney.pd_aggregate_graph(base[:, None, :]).numpy()[:, 0]
    for _ in range(40):
        n, d = rng.integers(1, 300), rng.integers(1, 4)
        idx = rng.integers(0, 60, size=(n, d))
        np.testing.assert_array_equal(hd.tenney.pd_aggregate_graph(base[idx]).numpy(), table[idx])


def test_pd_aggregate_graph_is_log2_of_the_ratio():
    exps = np.asarray([[[-1.0, 1.0, 0.0], [-2.0, 0.0, 1.0]]])  # 3/2, 5/4
    np.testing.assert_array_equal(
        hd.tenney.pd_aggregate_graph(exps).numpy(), [np.log2([3 / 2, 5 / 4])])
