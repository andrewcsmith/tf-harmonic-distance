import copy
import pytest
import tensorflow as tf

devices = tf.config.experimental.get_visible_devices('GPU')
if len(devices) > 0:
    tf.config.experimental.set_memory_growth(devices[0], True)

import harmonic_distance as hd
import numpy as np

def test_to_ratio_single():
    vector = np.array([[[-1., 1., 0.]]])
    exp = np.array([[[3., 2.]]])
    res = hd.vectors.to_ratio(vector)
    np.testing.assert_array_equal(exp, res)

def test_to_ratio_batch():
    vectors = np.array([[[-1., 1., 0.], [-2., 0., 1.]]])
    exp = np.array([[[3., 2.], [5., 4.]]])
    res = hd.vectors.to_ratio(vectors)
    np.testing.assert_array_equal(exp, res)

def test_to_ratio_2d_2b():
    vectors = np.array([[[-1., 1., 0.], [-2., 0., 1.]], [[2., -1., 0.], [1., 1., -1.]]])
    exp = np.array([[[3., 2.], [5., 4.]], [[4., 3.], [6., 5.]]])
    res = hd.vectors.to_ratio(vectors)
    np.testing.assert_array_equal(exp, res)

def test_closest_from_log_1d(vs_321_1d):
    log_pitches = np.array([[702.]]) / 1200.0
    exp = np.array([[[-1., 1., 0.]]])
    res = hd.vectors.closest_from_log(log_pitches, vs_321_1d.vectors)
    np.testing.assert_array_equal(exp, res)

def test_closest_from_log_1d_2b(vs_321_1d):
    log_pitches = np.array([[702.], [386.]]) / 1200.0
    exp = np.array([[[-1., 1., 0.]], [[-2., 0., 1.]]])
    res = hd.vectors.closest_from_log(log_pitches, vs_321_1d.vectors)
    np.testing.assert_array_equal(exp, res)

def test_closest_from_log_2d(vs_321_1d):
    log_pitches = np.array([[702., 386.]]) / 1200.0
    exp = np.array([[[-1., 1., 0.], [-2., 0., 1.]]])
    res = hd.vectors.closest_from_log(log_pitches, vs_321_1d.vectors)
    np.testing.assert_array_equal(exp, res)

def test_closest_from_log_2d_2b(vs_321_1d):
    log_pitches = np.array([[702., 386.], [498., 315.]]) / 1200.0
    exp = np.array([[[-1., 1., 0.], [-2., 0., 1.]], [[2., -1., 0.], [1., 1., -1.]]])
    res = hd.vectors.closest_from_log(log_pitches, vs_321_1d.vectors)
    np.testing.assert_array_equal(exp, res)

def test_vectorspace_closest_from_log_2d_2b(vs_321_2d):
    log_pitches = np.array([[702., 386.], [498., 315.]]) / 1200.0
    exp = np.array([[[-1., 1., 0.], [-2., 0., 1.]], [[2., -1., 0.], [1., 1., -1.]]])
    res = vs_321_2d.closest_from_log(log_pitches)
    np.testing.assert_array_equal(exp, res)

def test_vectorspace_closest_from_log_1d(vs_321_1d):
    log_pitches = np.array([[702.]]) / 1200.0
    exp = np.array([[[-1., 1., 0.]]])
    res = vs_321_1d.closest_from_log(log_pitches)
    np.testing.assert_array_equal(exp, res)

def test_vectorspace_batched_summaries_match_materialized(vs_31_2d):
    batched = hd.vectors.VectorSpace(
        prime_limits=[3, 1],
        dimensions=2,
        batch_size=7,
        materialize="none",
    )
    pds = []
    hds = []
    for start in range(0, batched.permutation_count, batched.batch_size):
        chunk_pds, chunk_hds = batched.summary_batch(start, batched.batch_size)
        pds.append(chunk_pds)
        hds.append(chunk_hds)
    np.testing.assert_allclose(vs_31_2d.pds, tf.concat(pds, axis=0))
    np.testing.assert_allclose(vs_31_2d.hds, tf.concat(hds, axis=0))

def test_vectorspace_summary_materialization_matches_full(vs_31_2d):
    summaries = hd.vectors.VectorSpace(
        prime_limits=[3, 1],
        dimensions=2,
        batch_size=7,
        materialize="summaries",
    )
    assert summaries.materialized
    assert summaries.materialize_mode == "summaries"
    assert not summaries.has_perms
    assert not hasattr(summaries, "perms")
    np.testing.assert_allclose(vs_31_2d.pds, summaries.pds)
    np.testing.assert_allclose(vs_31_2d.hds, summaries.hds)

def test_vectorspace_summary_materialization_batch_size_is_memory_capped():
    vs = hd.vectors.VectorSpace(
        prime_limits=[3, 2, 1],
        dimensions=3,
        batch_size=1_000_000,
        materialize="none",
    )
    summary_bytes = vs.permutation_count * (vs.dimensions + 1) * np.dtype(np.float64).itemsize
    permutation_row_bytes = vs.dimensions * vs.n_primes * np.dtype(np.float64).itemsize
    expected = summary_bytes // permutation_row_bytes
    assert vs.summary_materialization_batch_size() == expected
    assert vs.summary_materialization_batch_size() < vs.batch_size

def test_vectorspace_batched_closest_from_log_matches_materialized(vs_321_2d, vs_321_2d_batched):
    log_pitches = np.array([[702., 386.], [498., 315.]]) / 1200.0
    np.testing.assert_array_equal(
        vs_321_2d.closest_from_log(log_pitches),
        vs_321_2d_batched.closest_from_log(log_pitches),
    )

def test_vectorspace_auto_can_skip_materialization():
    vs = hd.vectors.VectorSpace(
        prime_limits=[3, 2, 1],
        dimensions=2,
        materialize="auto",
        materialize_limit=1,
    )
    assert not vs.materialized
    assert vs.materialize_mode == "none"
    assert not hasattr(vs, "perms")
    assert vs.permutation_count > 1

def test_vectorspace_summaries_progress_callback():
    calls = []
    vs = hd.vectors.VectorSpace(
        prime_limits=[3, 1],
        dimensions=3,
        batch_size=1_000_000,
        materialize="summaries",
        progress_callback=lambda batch_index, total_batches: calls.append((batch_index, total_batches)),
    )
    expected_total = -(-vs.permutation_count // vs.summary_materialization_batch_size())
    assert calls == [(0, expected_total)] + [(i, expected_total) for i in range(1, expected_total + 1)]
    assert expected_total > 1

def test_vectorspace_full_materialization_is_chunked_and_matches_unchunked(vs_31_2d):
    chunked = hd.vectors.VectorSpace(
        prime_limits=[3, 1],
        dimensions=2,
        batch_size=3,
        materialize="full",
    )
    np.testing.assert_array_equal(vs_31_2d.perms, chunked.perms)
    np.testing.assert_allclose(vs_31_2d.pds, chunked.pds)
    np.testing.assert_allclose(vs_31_2d.hds, chunked.hds)

def test_vectorspace_full_progress_callback():
    calls = []
    vs = hd.vectors.VectorSpace(
        prime_limits=[3, 1],
        dimensions=2,
        batch_size=3,
        materialize="full",
        progress_callback=lambda batch_index, total_batches: calls.append((batch_index, total_batches)),
    )
    expected_total = -(-vs.permutation_count // vs.batch_size)
    assert calls == [(0, expected_total)] + [(i, expected_total) for i in range(1, expected_total + 1)]
    assert expected_total > 1

def test_vectorspace_progress_callback_not_invoked_for_none_mode():
    calls = []
    hd.vectors.VectorSpace(
        prime_limits=[3, 1],
        dimensions=1,
        batch_size=1,
        materialize="none",
        progress_callback=lambda *args: calls.append(args),
    )
    assert calls == []

def test_vectorspace_polar_transforms_pds(vs_321_2d, vs_321_2d_polar):
    np.testing.assert_allclose(
        hd.utilities.transform_to_unit_circle(vs_321_2d.pds), vs_321_2d_polar.pds
    )
    np.testing.assert_allclose(vs_321_2d.hds, vs_321_2d_polar.hds)

def test_vectorspace_polar_summaries_match_full():
    full = hd.vectors.VectorSpace(prime_limits=[3, 1], dimensions=2, materialize="full", polar=True)
    summaries = hd.vectors.VectorSpace(
        prime_limits=[3, 1],
        dimensions=2,
        batch_size=7,
        materialize="summaries",
        polar=True,
    )
    np.testing.assert_allclose(full.pds, summaries.pds)
    np.testing.assert_allclose(full.hds, summaries.hds)

def test_vectorspace_polar_batched_loss_matches_materialized(vs_321_2d_polar, vs_321_2d_polar_batched):
    log_pitches = hd.utilities.transform_to_unit_circle(np.log2([[5/4, 3/2], [4/3, 3/2]]))
    exp = vs_321_2d_polar.loss(log_pitches, curves=(0.001, 0.001))
    res = vs_321_2d_polar_batched.loss(log_pitches, curves=(0.001, 0.001))
    np.testing.assert_allclose(exp, res)

def test_vectorspace_polar_batched_gradient_matches_materialized(vs_321_2d_polar, vs_321_2d_polar_batched):
    log_pitches = tf.Variable(
        hd.utilities.transform_to_unit_circle(np.log2([[5/4 * 1.01, 3/2 * 0.99]]))
    )
    with tf.GradientTape() as tape:
        exp_loss = tf.reduce_sum(vs_321_2d_polar.loss(log_pitches, curves=(0.01, 0.01)))
    exp_grad = tape.gradient(exp_loss, log_pitches)
    with tf.GradientTape() as tape:
        res_loss = tf.reduce_sum(vs_321_2d_polar_batched.loss(log_pitches, curves=(0.01, 0.01)))
    res_grad = tape.gradient(res_loss, log_pitches)
    np.testing.assert_allclose(exp_grad, res_grad)

def test_vectorspace_rejects_boolean_materialize():
    with pytest.raises(ValueError, match="materialize must be"):
        hd.vectors.VectorSpace(prime_limits=[3, 1], dimensions=1, materialize=True)

def test_vectorspace_perms_at_matches_full_perms(vs_321_2d):
    indices = np.array([0, 1, 7, vs_321_2d.permutation_count - 1], dtype=np.int64)
    np.testing.assert_array_equal(
        tf.gather(vs_321_2d.perms, indices),
        vs_321_2d.perms_at(indices),
    )

def test_vectorspace_perms_at_accepts_scalar_and_nested_shapes(vs_321_2d):
    scalar = vs_321_2d.perms_at(3)
    assert scalar.shape == (vs_321_2d.dimensions, vs_321_2d.n_primes)
    np.testing.assert_array_equal(scalar, vs_321_2d.perms[3])
    nested = vs_321_2d.perms_at([[0, 1], [2, 3]])
    np.testing.assert_array_equal(nested[1, 0], vs_321_2d.perms[2])

def test_vectorspace_perms_at_rejects_out_of_range(vs_321_2d):
    with pytest.raises(tf.errors.InvalidArgumentError, match="out of range"):
        vs_321_2d.perms_at([vs_321_2d.permutation_count])
    with pytest.raises(tf.errors.InvalidArgumentError, match="non-negative"):
        vs_321_2d.perms_at([-1])

def test_vectorspace_summaries_closest_from_log_matches_full(vs_321_2d):
    summaries = hd.vectors.VectorSpace(
        prime_limits=[3, 2, 1], dimensions=2, materialize="summaries"
    )
    log_pitches = np.array([[702., 386.], [498., 315.]]) / 1200.0
    np.testing.assert_array_equal(
        vs_321_2d.closest_from_log(log_pitches),
        summaries.closest_from_log(log_pitches),
    )

def test_vectorspace_save_load_roundtrip(tmp_path, vs_321_2d):
    path = tmp_path / "vs_321_2d.npz"
    vs_321_2d.save(path)
    loaded = hd.vectors.VectorSpace.load(path)
    assert loaded.materialize_mode == "summaries"
    assert loaded.materialized
    assert not loaded.has_perms
    assert not hasattr(loaded, "perms")
    assert loaded.dimensions == vs_321_2d.dimensions
    assert loaded.num_vectors == vs_321_2d.num_vectors
    assert loaded.permutation_count == vs_321_2d.permutation_count
    assert loaded.batch_size == vs_321_2d.batch_size
    assert not loaded.polar
    assert loaded.prime_limits == [3, 2, 1]
    assert loaded.pd_bounds == vs_321_2d.pd_bounds
    assert loaded.hd_limit == vs_321_2d.hd_limit
    np.testing.assert_array_equal(vs_321_2d.vectors, loaded.vectors)
    np.testing.assert_array_equal(vs_321_2d.pds, loaded.pds)
    np.testing.assert_array_equal(vs_321_2d.hds, loaded.hds)

def test_vectorspace_loaded_space_matches_loss_and_closest(tmp_path, vs_321_2d):
    path = tmp_path / "vs.npz"
    vs_321_2d.save(path)
    loaded = hd.vectors.VectorSpace.load(path)
    log_pitches = np.array([[702., 386.], [498., 315.]]) / 1200.0
    np.testing.assert_array_equal(
        vs_321_2d.closest_from_log(log_pitches),
        loaded.closest_from_log(log_pitches),
    )
    np.testing.assert_allclose(
        vs_321_2d.loss(log_pitches, curves=(0.01, 0.01)),
        loaded.loss(log_pitches, curves=(0.01, 0.01)),
    )
    np.testing.assert_array_equal(
        vs_321_2d.perms_at([0, 5, 11]), loaded.perms_at([0, 5, 11])
    )

def test_vectorspace_save_load_polar(tmp_path, vs_321_2d_polar):
    path = tmp_path / "vs_polar.npz"
    vs_321_2d_polar.save(path)
    loaded = hd.vectors.VectorSpace.load(path)
    assert loaded.polar
    np.testing.assert_array_equal(vs_321_2d_polar.pds, loaded.pds)
    np.testing.assert_array_equal(vs_321_2d_polar.hds, loaded.hds)

def test_vectorspace_load_can_override_batch_size(tmp_path, vs_31_2d):
    path = tmp_path / "vs.npz"
    vs_31_2d.save(path)
    loaded = hd.vectors.VectorSpace.load(path, batch_size=17)
    assert loaded.batch_size == 17

def test_vectorspace_save_requires_materialized_summaries(tmp_path, vs_321_2d_batched):
    with pytest.raises(ValueError, match="materialize='none'"):
        vs_321_2d_batched.save(tmp_path / "vs.npz")

def test_vectorspace_records_enumeration_provenance(vs_321_2d):
    assert vs_321_2d.prime_limits == [3, 2, 1]
    assert vs_321_2d.pd_bounds == hd.vectors.PD_BOUNDS
    assert vs_321_2d.hd_limit == hd.vectors.HD_LIMIT

def test_vectorspace_provenance_respects_explicit_filters():
    vs = hd.vectors.VectorSpace(
        prime_limits=[3, 1], dimensions=1, pd_bounds=(0.0, 1.0), hd_limit=6.0
    )
    assert vs.prime_limits == [3, 1]
    assert vs.pd_bounds == (0.0, 1.0)
    assert vs.hd_limit == 6.0

def test_vectorspace_load_tolerates_missing_provenance(tmp_path, vs_31_2d):
    path = tmp_path / "vs.npz"
    vs_31_2d.save(path)
    with np.load(path) as data:
        stripped = {
            key: data[key]
            for key in data.files
            if key not in ("prime_limits", "pd_bounds", "hd_limit")
        }
    with open(path, "wb") as handle:
        np.savez_compressed(handle, **stripped)
    loaded = hd.vectors.VectorSpace.load(path)
    assert loaded.prime_limits is None
    assert loaded.pd_bounds is None
    assert loaded.hd_limit is None
    np.testing.assert_array_equal(vs_31_2d.pds, loaded.pds)


def _reference_loss(space, x, curves):
    # The original unchunked formulation, differentiated by plain autodiff.
    distances = hd.utilities.reduce_parabola(space.pds[:, None] - x, axis=-1, curves=curves)
    scaled = ((2.0 ** space.hds)[:, None] * distances) + space.hds[:, None]
    return tf.reduce_min(scaled, axis=0)


def _loss_and_grads(loss_fn, x, curves):
    x = tf.Variable(x)
    c = None if curves is None else tf.Variable(curves, dtype=tf.float64)
    with tf.GradientTape() as tape:
        loss = loss_fn(x, c)
        total = tf.reduce_sum(loss * tf.cast(tf.range(1, loss.shape[0] + 1), tf.float64))
    sources = [x] if c is None else [x, c]
    return loss, tape.gradient(total, sources)


def _chunked(space, rows, batch_count=5):
    clone = copy.copy(space)
    clone.materialized_loss_elements = rows * batch_count * space.dimensions
    return clone


@pytest.mark.parametrize("space_name", ["vs_321_2d", "vs_321_2d_polar"])
@pytest.mark.parametrize("rows", [None, 83, 7])
@pytest.mark.parametrize("curves", [None, (0.01, 0.02), [[0.01], [0.02], [0.03], [0.015], [0.05]]])
def test_materialized_loss_chunking_matches_reference(request, space_name, rows, curves):
    space = request.getfixturevalue(space_name)
    if rows is not None:
        # 83 -> few chunks (unrolled), 7 -> many (while_loop); neither divides N.
        assert space.permutation_count % rows != 0
        space = _chunked(space, rows)
        assert space._materialized_chunk_rows(5) == rows < space.permutation_count
    rng = np.random.default_rng(3)
    x = rng.uniform(-1.0, 1.0, size=(5, 2))
    if curves is not None:
        curves = np.asarray(curves, dtype=np.float64)
    ref_loss, ref_grads = _loss_and_grads(
        lambda xv, cv: _reference_loss(space, xv, cv), x, curves)
    for wrap in (lambda f: f, tf.function):
        loss, grads = _loss_and_grads(wrap(lambda xv, cv: space.loss(xv, curves=cv)), x, curves)
        np.testing.assert_allclose(loss, ref_loss, rtol=1e-12, atol=1e-12)
        for g, r in zip(grads, ref_grads):
            assert np.all(np.isfinite(g))
            np.testing.assert_allclose(g, r, rtol=1e-9, atol=1e-9)


def test_materialized_loss_ties_have_no_nan(vs_321_2d):
    space = _chunked(vs_321_2d, 7)
    x = tf.Variable(np.zeros((5, 2)))
    with tf.GradientTape() as tape:
        total = tf.reduce_sum(space.loss(x, curves=(0.01, 0.01)))
    assert np.all(np.isfinite(tape.gradient(total, x)))


def test_materialized_loss_default_budget_is_single_chunk(vs_321_2d):
    assert vs_321_2d._materialized_chunk_rows(16) == vs_321_2d.permutation_count


# --- per-vector tables, host construction, and the "hds" mode ---------------

def _both(space, start, count):
    got = space.summary_batch(start, count)
    ref = space.summary_batch_from_exponents(start, count)
    return got, ref


@pytest.mark.parametrize("space_name", [
    "vs_321_2d_batched", "vs_321_2d_polar_batched", "vs_321_2d", "vs_321_2d_polar"])
def test_table_summary_batch_matches_exponent_computation(request, space_name):
    space = request.getfixturevalue(space_name)
    n = space.permutation_count
    for start, count in [(0, 100), (n - 100, 300), (n // 2, 512)]:
        (pds, hds), (ref_pds, ref_hds) = _both(space, start, count)
        assert pds.shape[0] == min(count, n - start)
        np.testing.assert_allclose(pds, ref_pds, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(hds, ref_hds, rtol=1e-12, atol=1e-12)


def test_table_summary_batch_three_dimensions(vs_31_3d_none):
    space = vs_31_3d_none
    n = space.permutation_count
    (pds, hds), (ref_pds, ref_hds) = _both(space, n - 50, 200)
    np.testing.assert_allclose(pds, ref_pds, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(hds, ref_hds, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("polar", [False, True])
def test_built_arrays_match_exponent_based_construction(
        polar, vs_321_2d_summaries, vs_321_2d_polar_summaries):
    # The summaries fixtures build in 64-row chunks, so this crosses chunk boundaries.
    space = vs_321_2d_polar_summaries if polar else vs_321_2d_summaries
    perms = hd.cartesian.permutations(space.vectors, times=2)
    ref_pds = hd.tenney.pd_aggregate_graph(perms)
    if polar:
        ref_pds = hd.utilities.transform_to_unit_circle(ref_pds)
    np.testing.assert_array_equal(space.perms_at(tf.range(space.permutation_count, dtype=tf.int64)), perms)
    np.testing.assert_allclose(space.pds, ref_pds, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        space.hds, hd.tenney.hd_aggregate_graph(perms), rtol=1e-12, atol=1e-12)


def test_none_loss_and_gradient_match_full_with_chunk_loop(vs_321_2d, vs_321_2d_batched):
    # batch_size=11 gives many chunks (while_loop) plus a tail.
    batched = copy.copy(vs_321_2d_batched)
    batched.batch_size = 11
    assert batched.permutation_count % 11 != 0
    rng = np.random.default_rng(5)
    x = rng.uniform(-1.0, 1.0, size=(5, 2))
    curves = np.asarray([[0.01], [0.02], [0.03], [0.015], [0.05]])
    ref_loss, ref_grads = _loss_and_grads(lambda xv, cv: _reference_loss(vs_321_2d, xv, cv), x, curves)
    for wrap in (lambda f: f, tf.function):
        loss, grads = _loss_and_grads(wrap(lambda xv, cv: batched.loss(xv, curves=cv)), x, None)
        ref0, refg0 = _loss_and_grads(lambda xv, cv: _reference_loss(vs_321_2d, xv, cv), x, None)
        np.testing.assert_allclose(loss, ref0, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(grads[0], refg0[0], rtol=1e-9, atol=1e-9)
    loss = tf.function(lambda xv: batched.loss(xv, curves=tf.constant(curves)))(tf.constant(x))
    np.testing.assert_allclose(loss, ref_loss, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("polar", [False, True])
def test_hds_mode_matches_summaries(
        polar, vs_321_2d_summaries, vs_321_2d_hds, vs_321_2d_polar_summaries, vs_321_2d_polar_hds):
    summaries, lean = (
        (vs_321_2d_polar_summaries, vs_321_2d_polar_hds) if polar
        else (vs_321_2d_summaries, vs_321_2d_hds))
    assert lean.materialized and lean.materialize_mode == "hds" and not lean.has_perms
    assert not hasattr(lean, "pds") and not hasattr(lean, "perms")
    np.testing.assert_allclose(lean.hds, summaries.hds, rtol=1e-12, atol=1e-12)
    rng = np.random.default_rng(9)
    x = rng.uniform(-1.0, 1.0, size=(5, 2))
    curves = np.asarray([0.01, 0.02])
    for rows in (None, 83, 7):  # single chunk, unrolled, while_loop
        a, b = summaries, lean
        if rows is not None:
            a, b = _chunked(a, rows), _chunked(b, rows)
        ref_loss, ref_grads = _loss_and_grads(lambda xv, cv: a.loss(xv, curves=cv), x, curves)
        for wrap in (lambda f: f, tf.function):
            loss, grads = _loss_and_grads(wrap(lambda xv, cv: b.loss(xv, curves=cv)), x, curves)
            np.testing.assert_allclose(loss, ref_loss, rtol=1e-12, atol=1e-12)
            for g, r in zip(grads, ref_grads):
                np.testing.assert_allclose(g, r, rtol=1e-9, atol=1e-9)
    log_pitches = np.array([[702., 386.], [498., 315.]]) / 1200.0
    np.testing.assert_array_equal(
        lean.closest_from_log(log_pitches), summaries.closest_from_log(log_pitches))
    np.testing.assert_array_equal(lean.perms_at([3, 17]), summaries.perms_at([3, 17]))


def test_hds_progress_callback_and_save(tmp_path, vs_31_3d_summaries):
    calls = []
    lean = hd.vectors.VectorSpace(
        prime_limits=[3, 1], dimensions=3, batch_size=1_000_000, materialize="hds",
        progress_callback=lambda i, n: calls.append((i, n)))
    total = -(-lean.permutation_count // lean.summary_materialization_batch_size())
    assert total > 1
    assert calls == [(0, total)] + [(i, total) for i in range(1, total + 1)]
    path = tmp_path / "lean.npz"
    lean.save(path)
    loaded = hd.vectors.VectorSpace.load(path)
    reference = vs_31_3d_summaries
    np.testing.assert_allclose(loaded.pds, reference.pds, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(loaded.hds, reference.hds, rtol=1e-12, atol=1e-12)


def test_full_progress_callback_sequence_unchanged():
    calls = []
    vs = hd.vectors.VectorSpace(
        prime_limits=[3, 1], dimensions=2, batch_size=7, materialize="full",
        progress_callback=lambda i, n: calls.append((i, n)))
    total = -(-vs.permutation_count // 7)
    assert calls == [(0, total)] + [(i, total) for i in range(1, total + 1)]


# --- review fixes: memory, input handling, curves, empty spaces, bit-exactness

MODE_FIXTURES = ["vs_321_2d", "vs_321_2d_summaries", "vs_321_2d_hds", "vs_321_2d_batched"]


def test_one_dimensional_construction_builds_no_pairwise_table():
    import tracemalloc
    kwargs = dict(prime_limits=[8, 5, 3, 3, 2, 1], hd_limit=16.0, dimensions=1)
    tracemalloc.start()
    try:
        space = hd.vectors.VectorSpace(materialize="full", **kwargs)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    V = space.num_vectors
    assert V > 2000
    # A V x V table would be V*V*8 bytes (47 MiB here), its V*V*P temporary 6x that.
    assert peak < V * V * 8 / 8
    for name, value in vars(space).items():
        size = getattr(value, "size", None)
        if size is None and hasattr(value, "shape"):
            size = int(np.prod(value.shape))
        if name in ("perms", "pds", "hds", "vectors") or size is None:
            continue
        assert size < V * V // 8, name


@pytest.mark.parametrize("space_name", MODE_FIXTURES)
@pytest.mark.parametrize("curves", [None, 0.01, [0.01, 0.02]])
@pytest.mark.parametrize("budget_rows", [None, 7])
def test_loss_accepts_lists_numpy_variables_and_unknown_batch(request, space_name, curves, budget_rows):
    space = request.getfixturevalue(space_name)
    if budget_rows is not None:
        space = _chunked(space, budget_rows)
    x = np.random.default_rng(11).uniform(-1.0, 1.0, size=(5, 2))
    ref = space.loss(tf.constant(x), curves=curves).numpy()
    for value in (x.tolist(), x, tf.Variable(x)):
        np.testing.assert_allclose(space.loss(value, curves=curves), ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(space.loss([[0.5, 0.3]], curves=curves),
                               space.loss(tf.constant([[0.5, 0.3]], tf.float64), curves=curves), rtol=1e-12)

    @tf.function(input_signature=[tf.TensorSpec([None, 2], tf.float64)])
    def loss_and_grad(xv):
        with tf.GradientTape() as tape:
            tape.watch(xv)
            loss = space.loss(xv, curves=curves)
            total = tf.reduce_sum(loss * tf.cast(tf.range(1, tf.shape(loss)[0] + 1), tf.float64))
        return loss, tape.gradient(total, xv)

    loss, grad = loss_and_grad(tf.constant(x))
    np.testing.assert_allclose(loss, ref, rtol=1e-12, atol=1e-12)
    _, ref_grads = _loss_and_grads(
        lambda xv, cv: _reference_loss(request.getfixturevalue("vs_321_2d"), xv, cv),
        x, None if curves is None else np.asarray(curves, dtype=np.float64))
    np.testing.assert_allclose(grad, ref_grads[0], rtol=1e-9, atol=1e-9)
    # Other batch sizes reuse the one trace.
    loss1, _ = loss_and_grad(tf.constant(x[:1]))
    np.testing.assert_allclose(loss1, ref[:1], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("space_name", MODE_FIXTURES)
def test_unknown_batch_with_per_voice_curves(request, space_name):
    space = _chunked(request.getfixturevalue(space_name), 7)
    x = np.random.default_rng(12).uniform(-1.0, 1.0, size=(5, 2))
    curves = np.asarray([[0.01], [0.02], [0.03], [0.015], [0.05]])
    ref = space.loss(x, curves=curves).numpy()
    fn = tf.function(
        lambda xv, cv: space.loss(xv, curves=cv),
        input_signature=[tf.TensorSpec([None, 2], tf.float64), tf.TensorSpec([None, 1], tf.float64)])
    np.testing.assert_allclose(fn(x, curves), ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("space_name", MODE_FIXTURES)
def test_closest_from_log_accepts_lists_and_unknown_batch(request, space_name):
    space = request.getfixturevalue(space_name)
    log_pitches = np.array([[702., 386.], [498., 315.]]) / 1200.0
    ref = space.closest_from_log(tf.constant(log_pitches)).numpy()
    np.testing.assert_array_equal(space.closest_from_log(log_pitches.tolist()), ref)
    np.testing.assert_array_equal(space.closest_from_log(log_pitches), ref)
    fn = tf.function(lambda x: space.closest_from_log(x),
                     input_signature=[tf.TensorSpec([None, 2], tf.float64)])
    np.testing.assert_array_equal(fn(tf.constant(log_pitches)), ref)


@pytest.mark.parametrize("space_name", MODE_FIXTURES)
@pytest.mark.parametrize("curves", [
    0.01, np.float64(0.01), [0.01, 0.02], [[0.01], [0.02], [0.03], [0.015], [0.05]], None])
def test_chunking_does_not_change_the_loss_for_any_curves_type(request, space_name, curves):
    # The element budget is a speed knob: it must never change a result,
    # including for Python-float curves (no float32 rounding of 0.01).
    space = request.getfixturevalue(space_name)
    small = _chunked(space, 7)
    big = _chunked(space, space.permutation_count)
    x = np.random.default_rng(13).uniform(-1.0, 1.0, size=(5, 2))
    a_loss, a_grads = _loss_and_grads(lambda xv, cv: small.loss(xv, curves=curves), x, None)
    b_loss, b_grads = _loss_and_grads(lambda xv, cv: big.loss(xv, curves=curves), x, None)
    np.testing.assert_allclose(a_loss, b_loss, rtol=0, atol=1e-13)
    np.testing.assert_allclose(a_grads[0], b_grads[0], rtol=1e-10, atol=1e-11)


@pytest.mark.parametrize("space_name", MODE_FIXTURES)
@pytest.mark.parametrize("curves", [
    0.01, np.asarray(0.02), np.asarray([0.01, 0.02]),
    np.asarray([[0.01], [0.02], [0.03], [0.015], [0.05]])])
@pytest.mark.parametrize("budget_rows", [None, 7])
def test_curves_gradient_is_the_same_in_every_mode(request, space_name, curves, budget_rows):
    space = request.getfixturevalue(space_name)
    if budget_rows is not None:
        space = _chunked(space, budget_rows)
    x = np.random.default_rng(14).uniform(-1.0, 1.0, size=(5, 2))
    curves = np.asarray(curves, dtype=np.float64)
    ref_loss, ref_grads = _loss_and_grads(
        lambda xv, cv: _reference_loss(request.getfixturevalue("vs_321_2d"), xv, cv), x, curves)
    for wrap in (lambda f: f, tf.function):
        loss, grads = _loss_and_grads(wrap(lambda xv, cv: space.loss(xv, curves=cv)), x, curves)
        np.testing.assert_allclose(loss, ref_loss, rtol=1e-12, atol=1e-12)
        assert grads[1] is not None and grads[1].shape == curves.shape
        for g, r in zip(grads, ref_grads):
            np.testing.assert_allclose(g, r, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("mode", ["none", "summaries", "hds", "full"])
@pytest.mark.parametrize("dimensions", [1, 2])
def test_empty_space_behaves_as_before_in_every_mode(mode, dimensions):
    space = hd.vectors.VectorSpace(
        prime_limits=[3, 1], pd_bounds=(0.01, 0.02), dimensions=dimensions, materialize=mode)
    assert space.num_vectors == 0 and space.permutation_count == 0
    x = tf.Variable(np.full([3, dimensions], 0.3))
    for wrap in (lambda f: f, tf.function):
        @wrap
        def run():
            with tf.GradientTape() as tape:
                loss = space.loss(x, curves=0.01)
            return loss, tape.gradient(loss, x)
        loss, _ = run()
        assert loss.shape == (3,) and np.all(np.isinf(loss.numpy()))
    if mode == "none":
        with tf.GradientTape() as tape:
            loss = space.loss(x)
        np.testing.assert_allclose(  # HEAD: -2 * (0 - x) / c with c = 1
            tape.gradient(loss, x), 2.0 * x.numpy(), rtol=1e-12)


def _pd_reference(space):
    perms = hd.cartesian.permutations(space.vectors, times=space.dimensions)
    return hd.tenney.pd_aggregate_graph(perms).numpy()


def test_built_and_derived_pds_are_bit_identical_to_pd_aggregate_graph(
        vs_321_1d, vs_321_2d, vs_321_2d_summaries, vs_321_2d_hds, vs_321_2d_batched, vs_31_3d_none,
        vs_31_3d_summaries):
    for space in (vs_321_1d, vs_321_2d, vs_321_2d_summaries, vs_321_2d_hds, vs_321_2d_batched,
                  vs_31_3d_none, vs_31_3d_summaries):
        ref = _pd_reference(space)
        n = space.permutation_count
        np.testing.assert_array_equal(space.summary_batch(0, n)[0].numpy(), ref)
        np.testing.assert_array_equal(space.host_pds_hds()[0], ref)
        if space.materialize_mode in ("full", "summaries"):
            np.testing.assert_array_equal(space.pds.numpy(), ref)
        if space.has_perms:
            np.testing.assert_array_equal(
                hd.tenney.pd_aggregate_graph(space.perms).numpy(), ref)
        if space.materialize_mode == "hds":
            np.testing.assert_array_equal(space._candidate_rows(tf.constant(0, tf.int64), n)[0].numpy(), ref)


def test_loaded_space_pds_are_bit_identical(tmp_path, vs_321_2d_hds):
    path = tmp_path / "vs.npz"
    vs_321_2d_hds.save(path)
    loaded = hd.vectors.VectorSpace.load(path)
    np.testing.assert_array_equal(loaded.pds.numpy(), _pd_reference(vs_321_2d_hds))
    np.testing.assert_array_equal(loaded.summary_batch(0, loaded.permutation_count)[0].numpy(),
                                  _pd_reference(vs_321_2d_hds))


def test_host_build_without_pair_table_matches_tabulated_build(monkeypatch, vs_321_2d_summaries):
    monkeypatch.setattr(hd.vectors.VectorSpace, "_PAIR_TABLE_MAX_VECTORS", 0)
    direct = hd.vectors.VectorSpace(
        prime_limits=[3, 2, 1], dimensions=2, materialize="summaries", batch_size=64)
    assert direct._host_pair_table() is None
    np.testing.assert_allclose(direct.hds, vs_321_2d_summaries.hds, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(direct.pds, vs_321_2d_summaries.pds)


# --- review fixes -----------------------------------------------------------

@pytest.mark.parametrize("space_name", [
    "vs_321_2d", "vs_321_2d_summaries", "vs_321_2d_hds", "vs_321_2d_batched"])
def test_loss_on_empty_batch_with_unknown_batch_size(request, space_name):
    space = request.getfixturevalue(space_name)
    fn = tf.function(
        lambda x: space.loss(x, curves=0.01),
        input_signature=[tf.TensorSpec([None, 2], tf.float64)])
    out = fn(tf.zeros([0, 2], tf.float64))
    assert out.shape == (0,)


@pytest.mark.parametrize("space_name", [
    "vs_321_2d", "vs_321_2d_summaries", "vs_321_2d_hds", "vs_321_2d_batched"])
@pytest.mark.parametrize("rows", [None, 83, 7])
def test_nan_row_gives_nan_loss_and_gradient_only_for_that_row(request, space_name, rows):
    space = request.getfixturevalue(space_name)
    if rows is not None:
        space = _chunked(space, rows, batch_count=2)
        if space_name == "vs_321_2d_batched":
            space.batch_size = rows
    x = tf.Variable([[0.58, 0.32], [np.nan, 0.2]], dtype=tf.float64)
    with tf.GradientTape() as tape:
        loss = space.loss(x, curves=0.01)
        total = tf.reduce_sum(loss)
    grad = tape.gradient(total, x).numpy()
    loss = loss.numpy()
    assert np.isfinite(loss[0]) and np.isnan(loss[1])
    assert np.all(np.isfinite(grad[0])) and np.all(np.isnan(grad[1]))


@pytest.mark.parametrize("space_name", ["vs_321_2d", "vs_321_2d_batched"])
def test_rank_one_log_pitches_give_same_shape_on_every_path(request, space_name):
    space = request.getfixturevalue(space_name)
    x = tf.constant([0.58, 0.32], dtype=tf.float64)
    single = space.loss(x, curves=0.01)
    assert single.shape == (1,)
    chunked = _chunked(space, 7, batch_count=1)
    if space_name == "vs_321_2d_batched":
        chunked.batch_size = 7
    out = chunked.loss(x, curves=0.01)
    assert out.shape == (1,)
    np.testing.assert_allclose(out, single, rtol=1e-12)
    with tf.GradientTape() as tape:
        tape.watch(x)
        total = tf.reduce_sum(chunked.loss(x, curves=0.01))
    assert tape.gradient(total, x).shape == (2,)


def test_closest_from_log_does_not_retrace_per_list_value(vs_321_2d_summaries):
    space = copy.copy(vs_321_2d_summaries)
    calls = []
    original = space.perms_at
    space.perms_at = lambda idx: (calls.append(1), original(idx))[1]
    for i in range(5):
        space.closest_from_log([[0.5 + 0.01 * i, 0.3]])
    assert len(calls) == 1
