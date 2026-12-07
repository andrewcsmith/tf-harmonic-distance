import tensorflow as tf
import numpy as np
from . import PRIMES
from . import tenney
from .utilities import log2_graph, E, get_bases, parabolic_scale, reduce_parabola, transform_to_unit_circle
from .cartesian import permutations

# Create default prime limits for ease of use
PRIME_LIMITS = [5, 5, 3, 3, 2, 1]
PD_BOUNDS = (0.0, 4.0)
HD_LIMIT = 9.0
DIMS = 1
BATCH_SIZE = 65536
MATERIALIZE_LIMIT = 1_000_000
MATERIALIZE_MODES = ("auto", "none", "summaries", "hds", "full")
SAVE_FORMAT_VERSION = 1

def pd_graph(vectors):
    """
    Calculate the pitch distance (log2 of ratio) of each vector, provided as a
    row of prime factor exponents.
    """
    prime_slice = PRIMES[:vectors.shape[-1]]
    float_ratio = tf.reduce_prod(tf.pow(tf.constant(prime_slice, dtype=tf.float64), vectors), axis=1)
    return log2_graph(float_ratio)

def space_graph(n_primes, n_degrees, bounds=None, name=None):
    return space_graph_altered_permutations(np.full([n_primes], n_degrees), bounds=bounds, name=name)

def restrict_bounds(vectors, bounds):
    pitch_distances = pd_graph(vectors)
    out_of_bounds_mask = tf.logical_and(tf.less_equal(pitch_distances, bounds[1]), tf.greater_equal(pitch_distances, bounds[0]))
    pitch_distances = tf.boolean_mask(pitch_distances, out_of_bounds_mask)
    return tf.boolean_mask(vectors, out_of_bounds_mask)

def space_graph_altered_permutations(limits, bounds=None, name=None):
    """
    This function is similar to space_graph, except it allows us to specify a
    prime limit for every dimension.
    """
    vectors = tf.meshgrid(*[list(range(-i, i+1)) for i in limits], indexing='ij')
    vectors = tf.stack(vectors, axis=-1)
    vectors = tf.reshape(vectors, (-1, tf.shape(limits)[0]))
    if bounds is not None:  
        return restrict_bounds(tf.cast(vectors, tf.float64), bounds)
    else:
        return tf.cast(vectors, tf.float64)

def scales_graph(log_pitches, vectors, c=0.05, bounds=None, coeff=E):
    """
    Calculate the scale factor (between 0.0 - 1.0) for each of log_pitches, for
    each dimension.
    """
    pitch_distances = tf.expand_dims(pd_graph(vectors), -1)
    tiled_ones = tf.ones_like(pitch_distances) * -1.0
    bases = get_bases(log_pitches.shape[-1] + 1)
    combinatorial_log_pitches = tf.abs(tf.tensordot(log_pitches, bases, 1))
    combos = tf.tensordot(tiled_ones, combinatorial_log_pitches[None, :, :], 1)
    diffs = tf.abs(tf.add(tf.expand_dims(pitch_distances, 1), combos))
    return parabolic_scale(diffs, c, coeff=coeff)

def closest_from_log(log_pitches, vectors):
    log_vectors = pd_graph(vectors)
    mins = tf.argmin(tf.abs(log_vectors[:, None, None] - log_pitches[None, :]), axis=0)
    return tf.gather(vectors, mins, axis=0)

def sorted_from_log(log_pitches, vectors, n_returned=1):
    log_vectors = pd_graph(vectors)
    diffs = tf.abs(log_vectors[:, None, None] - log_pitches[None, :])
    sorted_vectors = tf.argsort(diffs, axis=0)
    return tf.gather(vectors, sorted_vectors[:, :n_returned], axis=0)

def to_ratio(vector):
    primes = PRIMES[:vector.shape[-1]]
    num = np.where(vector > 0, vector, np.zeros_like(primes))
    den = np.where(vector < 0, vector, np.zeros_like(primes))
    return np.stack([
        np.prod(np.power(primes, num), axis=-1),
        np.prod(np.power(primes, np.abs(den)), axis=-1)
    ], -1)

def _as_f64(value):
    """
    float64 tensor from any array-like (Python scalars/lists, numpy, tensors,
    variables) without a float32 detour: Python floats and numpy values are
    converted straight to float64, so 0.01 stays 0.01.
    """
    if isinstance(value, (tf.Tensor, tf.Variable)):
        return tf.cast(value, tf.float64)
    return tf.convert_to_tensor(value, dtype=tf.float64)


def _batch_count(x):
    """Leading dimension of x: a Python int when static, else a scalar tensor."""
    static = x.shape[0]
    return int(static) if static is not None else tf.shape(x)[0]


class VectorSpace(tf.Module):
    def __init__(
            self,
            *args,
            dimensions=DIMS,
            batch_size=BATCH_SIZE,
            materialize="auto",
            materialize_limit=MATERIALIZE_LIMIT,
            polar=False,
            progress_callback=None,
            device=None,
            **kwargs):
        self.dimensions = dimensions
        self.batch_size = int(batch_size)
        self.materialize_limit = int(materialize_limit)
        self.polar = bool(polar)
        self.progress_callback = progress_callback
        # Enumeration provenance, kept so save()/load() can carry it and
        # callers can rebuild a space with adjusted filters. pd_bounds=None
        # means unbounded (get_vectors applies no pitch-distance filter).
        pd_bounds = kwargs.get("pd_bounds", PD_BOUNDS)
        self.prime_limits = list(kwargs.get("prime_limits", PRIME_LIMITS))
        self.pd_bounds = None if pd_bounds is None else tuple(float(b) for b in pd_bounds)
        self.hd_limit = float(kwargs.get("hd_limit", HD_LIMIT))
        self.device = device
        # Enumeration runs entirely on the host: the GPU allocator never
        # returns memory, so anything built there would stay reserved forever.
        with tf.device("CPU:0"):
            host_vectors = self.get_vectors(**kwargs).numpy()
        with self._placement():
            self.vectors = tf.constant(host_vectors, dtype=tf.float64)
        self.num_vectors = int(self.vectors.shape[0])
        self.n_primes = int(self.vectors.shape[-1])
        self._permutation_count = self.num_vectors ** self.dimensions
        self._build_tables(host_vectors)
        self.materialize_mode = self._resolve_materialize_mode(materialize)
        self.materialized = self.materialize_mode != "none"
        self.has_perms = self.materialize_mode == "full"
        if self.materialize_mode == "full":
            self.perms, self.pds, self.hds = self.materialize_full()
        elif self.materialize_mode == "summaries":
            self.pds, self.hds = self.materialize_summaries()
        elif self.materialize_mode == "hds":
            self.hds = self.materialize_hds()

    def _placement(self):
        device = getattr(self, "device", None)
        return tf.device(device) if device is not None else _null_context()

    def _build_tables(self, host_vectors):
        """
        O(V) description of the whole cartesian space. For a chord of base
        vectors (i_1..i_D): pds[d] = pd1[i_d] and
        hd_aggregate = (sum_d hd1[i_d] + sum_{d<e} |w[i_d] - w[i_e]|_1) / D,
        where w = exponents * log2(primes). The pairwise term is evaluated
        from the [V, P] table w on demand, never tabulated as a V x V matrix
        (that would cost O(V^2 P) transient memory and O(V^2) storage, which
        explodes for large 1-D spaces and is never needed).

        pd1 is computed by tenney.pd_aggregate_graph itself (on the host), so
        every derived pitch distance is bit-identical to what that function
        returns for the exponent rows. Host copies feed construction; small
        device constants feed per-step recomputation.
        """
        v = np.asarray(host_vectors, dtype=np.float64)
        with tf.device("CPU:0"):
            pd1 = tenney.pd_aggregate_graph(tf.constant(v[:, None, :]))[:, 0].numpy()
        weighted = v * np.log2(PRIMES[: v.shape[-1]])
        self._pd1_np = pd1
        self._w_np = weighted
        self._hd1_np = np.abs(weighted).sum(-1)
        with self._placement():
            self._pd1 = tf.constant(self._pd1_np, dtype=tf.float64)
            self._w = tf.constant(self._w_np, dtype=tf.float64)
            self._hd1 = tf.constant(self._hd1_np, dtype=tf.float64)

    def _resolve_materialize_mode(self, materialize):
        if isinstance(materialize, bool):
            raise ValueError("materialize must be 'auto', 'none', 'summaries', 'hds', or 'full'")
        if materialize == "auto":
            if self._permutation_count <= self.materialize_limit:
                return "full"
            return "none"
        if materialize not in MATERIALIZE_MODES:
            raise ValueError("materialize must be 'auto', 'none', 'summaries', 'hds', or 'full'")
        return materialize

    @property
    def permutation_count(self):
        return self._permutation_count

    def permutation_indices(self, start, count):
        stop = min(int(start) + int(count), self._permutation_count)
        flat = tf.range(int(start), stop, dtype=tf.int64)
        return self._flat_to_permutation_indices(flat)

    def perms_at(self, flat_indices):
        """
        Materialize only the permutations at the given flat cartesian-product
        indices, decoding each index into its per-dimension vector indices —
        the full perms tensor is never required (or consulted). Accepts any
        shape of indices and returns shape [..., dimensions, n_primes].
        """
        flat = tf.cast(tf.convert_to_tensor(flat_indices), tf.int64)
        tf.debugging.assert_non_negative(
            flat, message="permutation index must be non-negative"
        )
        tf.debugging.assert_less(
            flat,
            tf.constant(self._permutation_count, dtype=tf.int64),
            message="permutation index out of range",
        )
        return tf.gather(self.vectors, self._flat_to_permutation_indices(flat))

    def permutation_batch(self, start, count):
        indices = self.permutation_indices(start, count)
        return tf.gather(self.vectors, indices)

    def summary_batch(self, start, count):
        """(pds, hds) of candidate rows [start, start+count), clipped at the
        end of the space, from the per-vector tables."""
        start = int(start)
        count = min(int(count), self._permutation_count - start)
        return self._summary_rows(tf.constant(start, tf.int64), count)

    def _summary_rows(self, start, count):
        # start may be a tensor (while_loop index); count is static.
        flat = start + tf.range(count, dtype=tf.int64)
        digits = self._flat_to_permutation_indices(flat)
        return self._maybe_polar(tf.gather(self._pd1, digits)), self._hds_from_digits(digits)

    def _hds_from_digits(self, digits):
        D = self.dimensions
        cols = [digits[:, d] for d in range(D)]
        terms = [tf.gather(self._hd1, c) for c in cols]
        if D > 1:
            w = [tf.gather(self._w, c) for c in cols]
            for d in range(D):
                for e in range(d + 1, D):
                    terms.append(tf.reduce_sum(tf.abs(w[d] - w[e]), axis=-1))
        return tf.add_n(terms) / D

    def summary_batch_from_exponents(self, start, count):
        """Reference implementation: recompute from gathered exponent rows."""
        perms = self.permutation_batch(start, count)
        return self._maybe_polar(tenney.pd_aggregate_graph(perms)), tenney.hd_aggregate_graph(perms)

    def _maybe_polar(self, pds):
        # When polar, all pds (and any log_pitches evaluated against them) live
        # in the transformed space where magnitude equals chord span; convert
        # at the boundaries with utilities.transform_{to,from}_unit_circle.
        if self.polar:
            return transform_to_unit_circle(pds)
        return pds

    def full_batch(self, start, count):
        perms = self.permutation_batch(start, count)
        pds = self._maybe_polar(tenney.pd_aggregate_graph(perms))
        hds = tenney.hd_aggregate_graph(perms)
        return perms, pds, hds

    def _host_digits(self, start, count):
        flat = np.arange(start, start + count, dtype=np.int64)
        return np.stack(
            [(flat // self.num_vectors ** p) % self.num_vectors for p in reversed(range(self.dimensions))],
            axis=-1,
        )

    def _host_summaries(self, digits):
        """numpy twin of _summary_rows for a block of digit rows."""
        D = self.dimensions
        pds = self._pd1_np[digits]
        hds = self._hd1_np[digits].sum(-1)
        if D > 1:
            table = self._host_pair_table()
            w = None if table is not None else [self._w_np[digits[:, d]] for d in range(D)]
            for d in range(D):
                for e in range(d + 1, D):
                    if table is not None:
                        hds += table[digits[:, d], digits[:, e]]
                    else:
                        hds += np.abs(w[d] - w[e]).sum(-1)
        if self.polar:
            linf = np.abs(pds).max(-1, keepdims=True)
            l2 = np.sqrt(np.square(pds).sum(-1, keepdims=True))
            with np.errstate(divide="ignore", invalid="ignore"):
                pds = pds * np.where(l2 == 0, 0.0, linf / l2)
        return pds, hds / D

    # Largest V for which host construction tabulates T[i, j] = |w_i - w_j|_1
    # (V^2 float64 = 32 MiB at the limit); beyond it pairs are evaluated from
    # w directly. Host-only, lazy, and never built for D = 1.
    _PAIR_TABLE_MAX_VECTORS = 2048

    def _host_pair_table(self):
        if self.num_vectors > self._PAIR_TABLE_MAX_VECTORS:
            return None
        table = getattr(self, "_pair_table_np", None)
        if table is None:
            w = self._w_np
            table = np.empty([self.num_vectors] * 2)
            for start in range(0, self.num_vectors, 64):  # bounded temporary
                table[start : start + 64] = np.abs(w[start : start + 64, None, :] - w[None, :, :]).sum(-1)
            self._pair_table_np = table
        return table

    def _build_on_host(self, batch_size, want_perms, want_pds):
        """
        Fill host (numpy) arrays chunk by chunk, with the progress_callback
        protocol (0-call first, then one 1-indexed call per chunk). Nothing
        is placed on the accelerator here.
        """
        N = self._permutation_count
        total_batches = -(-N // batch_size)
        if self.progress_callback is not None:
            self.progress_callback(0, total_batches)
        perms = np.empty([N, self.dimensions, self.n_primes]) if want_perms else None
        pds = np.empty([N, self.dimensions]) if want_pds else None
        hds = np.empty([N])
        vectors = self.vectors.numpy()
        for batch_index, start in enumerate(range(0, N, batch_size), start=1):
            count = min(batch_size, N - start)
            digits = self._host_digits(start, count)
            chunk_pds, chunk_hds = self._host_summaries(digits)
            if want_perms:
                perms[start : start + count] = vectors[digits]
            if want_pds:
                pds[start : start + count] = chunk_pds
            hds[start : start + count] = chunk_hds
            if self.progress_callback is not None:
                self.progress_callback(batch_index, total_batches)
        self._pair_table_np = None  # transient construction cache
        return perms, pds, hds

    def _to_device_variable(self, array):
        # Eager Variable from a host array: the device buffer is allocated
        # once at its final size (measured: allocator peak == current), unlike
        # zeros + strided-slice assign per chunk.
        with self._placement():
            return tf.Variable(array, trainable=False, dtype=tf.float64)

    def materialize_full(self):
        perms, pds, hds = self._build_on_host(self.batch_size, True, True)
        return (self._to_device_variable(perms), self._to_device_variable(pds),
                self._to_device_variable(hds))

    def materialize_summaries(self):
        _, pds, hds = self._build_on_host(self.summary_materialization_batch_size(), False, True)
        return self._to_device_variable(pds), self._to_device_variable(hds)

    def materialize_hds(self):
        _, _, hds = self._build_on_host(self.summary_materialization_batch_size(), False, False)
        return self._to_device_variable(hds)

    def host_pds_hds(self):
        """Full pds/hds as numpy, built on the host from the tables (works in
        every mode; used by save() for the hds-only mode)."""
        _, pds, hds = self._build_on_host_quiet()
        return pds, hds

    def _build_on_host_quiet(self):
        callback, self.progress_callback = self.progress_callback, None
        try:
            return self._build_on_host(self.summary_materialization_batch_size(), False, True)
        finally:
            self.progress_callback = callback

    def summary_materialization_batch_size(self):
        # Keep the transient permutation tensor no larger than the final pds+hds
        # summary cache. Concatenation can still briefly duplicate summaries.
        summary_row_bytes = (self.dimensions + 1) * np.dtype(np.float64).itemsize
        permutation_row_bytes = self.dimensions * self.n_primes * np.dtype(np.float64).itemsize
        summary_total_bytes = max(1, self._permutation_count * summary_row_bytes)
        memory_limited_batch_size = max(1, summary_total_bytes // permutation_row_bytes)
        return int(min(self.batch_size, memory_limited_batch_size))

    def save(self, path):
        """
        Serialize the base vectors and the cached pds/hds summaries so load()
        can restore this space without enumerating vectors or recomputing
        summaries. perms are never written: they are fully determined by
        (vectors, dimensions) and recalled by index with perms_at().
        """
        if not self.materialized:
            raise ValueError(
                "cannot save a VectorSpace with materialize='none'; "
                "construct with 'summaries' or 'full' first"
            )
        # hds-only spaces derive pds from the tables on the host (format
        # unchanged: the file loads as a "summaries" space).
        save_pds = self.pds.numpy() if self.materialize_mode != "hds" else self.host_pds_hds()[0]
        # Write through an explicit handle so np.savez_compressed cannot
        # append an implicit .npz suffix, keeping save/load paths symmetric.
        # Provenance sentinels: prime_limits=[] and hd_limit=nan mean unknown
        # (a space loaded from a pre-provenance file); pd_bounds=+-inf means
        # enumerated without pitch-distance bounds.
        with open(path, "wb") as handle:
            np.savez_compressed(
                handle,
                format_version=SAVE_FORMAT_VERSION,
                vectors=self.vectors.numpy(),
                pds=save_pds,
                hds=self.hds.numpy(),
                dimensions=self.dimensions,
                polar=self.polar,
                batch_size=self.batch_size,
                materialize_limit=self.materialize_limit,
                prime_limits=np.asarray(
                    [] if self.prime_limits is None else self.prime_limits, dtype=np.int64
                ),
                pd_bounds=np.asarray(
                    [-np.inf, np.inf] if self.pd_bounds is None else self.pd_bounds,
                    dtype=np.float64,
                ),
                hd_limit=np.float64(np.nan if self.hd_limit is None else self.hd_limit),
            )

    @classmethod
    def load(cls, path, batch_size=None, device=None):
        """
        Restore a VectorSpace written by save(). The result behaves like a
        materialize='summaries' space: pds/hds come straight from disk (in
        polar spaces they are already transformed), the permutation space is
        never constructed, and closest_from_log()/perms_at() decode
        individual permutations from their cartesian index on demand.
        """
        with np.load(path) as data:
            version = int(data["format_version"])
            if version != SAVE_FORMAT_VERSION:
                raise ValueError(
                    f"unsupported VectorSpace save format {version}; "
                    f"expected {SAVE_FORMAT_VERSION}"
                )
            vectors = data["vectors"]
            pds = data["pds"]
            hds = data["hds"]
            dimensions = int(data["dimensions"])
            polar = bool(data["polar"])
            saved_batch_size = int(data["batch_size"])
            materialize_limit = int(data["materialize_limit"])
            # Enumeration provenance; tolerate files saved before it existed.
            saved_prime_limits = (
                data["prime_limits"] if "prime_limits" in data.files else np.asarray([])
            )
            saved_pd_bounds = (
                data["pd_bounds"]
                if "pd_bounds" in data.files
                else np.asarray([np.nan, np.nan])
            )
            saved_hd_limit = float(data["hd_limit"]) if "hd_limit" in data.files else np.nan
        permutation_count = int(vectors.shape[0]) ** dimensions
        if pds.shape != (permutation_count, dimensions):
            raise ValueError(
                f"saved pds shape {pds.shape} does not match "
                f"{vectors.shape[0]} vectors in {dimensions} dimensions"
            )
        if hds.shape != (permutation_count,):
            raise ValueError(
                f"saved hds shape {hds.shape} does not match "
                f"{vectors.shape[0]} vectors in {dimensions} dimensions"
            )
        self = cls.__new__(cls)
        tf.Module.__init__(self)
        self.dimensions = dimensions
        self.batch_size = int(batch_size) if batch_size is not None else saved_batch_size
        self.materialize_limit = materialize_limit
        self.polar = polar
        self.progress_callback = None
        self.prime_limits = (
            [int(limit) for limit in saved_prime_limits] if saved_prime_limits.size else None
        )
        if np.isnan(saved_pd_bounds).any() or np.isinf(saved_pd_bounds).all():
            self.pd_bounds = None
        else:
            self.pd_bounds = tuple(float(bound) for bound in saved_pd_bounds)
        self.hd_limit = None if np.isnan(saved_hd_limit) else float(saved_hd_limit)
        self.device = device
        with self._placement():
            self.vectors = tf.constant(vectors, dtype=tf.float64)
        restored_pds = self._to_device_variable(pds)
        restored_hds = self._to_device_variable(hds)
        self.num_vectors = int(self.vectors.shape[0])
        self.n_primes = int(self.vectors.shape[-1])
        self._permutation_count = permutation_count
        self._build_tables(vectors)
        self.materialize_mode = "summaries"
        self.materialized = True
        self.has_perms = False
        self.pds = restored_pds
        self.hds = restored_hds
        return self

    def closest_from_log(self, log_pitches):
        # Convert before entering the traced function: Python lists are keyed
        # by value in the trace cache, so each distinct list would retrace.
        return self._closest_from_log(_as_f64(log_pitches))

    @tf.function
    def _closest_from_log(self, log_pitches):
        if not self.materialized or self.materialize_mode == "hds":
            return self._closest_from_log_batched(log_pitches)
        diffs = tf.abs(self.pds[:, None] - log_pitches[None, :])
        mins = tf.argmin(tf.reduce_sum(diffs, axis=-1), axis=0)
        if self.has_perms:
            return tf.gather(self.perms, mins, axis=0)
        return self.perms_at(mins)

    def _closest_from_log_batched(self, log_pitches):
        batch_count = _batch_count(log_pitches)

        def chunk(start, count):
            pds, _ = self._summary_rows(start, count)
            diffs = tf.reduce_sum(tf.abs(pds[:, None] - log_pitches[None, :]), axis=-1)
            return (tf.reduce_min(diffs, axis=0),
                    tf.argmin(diffs, axis=0, output_type=tf.int64) + start)

        init = (tf.fill([batch_count], tf.constant(np.inf, dtype=tf.float64)),
                tf.zeros([batch_count], dtype=tf.int64))
        _, best_indices = self._scan_chunks(
            max(1, min(self.batch_size, self._permutation_count)), chunk, init)
        return self.perms_at(best_indices)

    def unique_ratios(self, log_pitches):
        ratios = to_ratio(self.closest_from_log(log_pitches))
        unique = np.log2(np.unique(ratios[:, :, 0] / ratios[:, :, 1]))
        return to_ratio(self.closest_from_log(unique))

    def loss(self, log_pitches, curves=None):
        log_pitches = _as_f64(log_pitches)
        if log_pitches.shape.ndims == 1:
            # A single pitch vector [D] is a batch of one on every path.
            log_pitches = log_pitches[None]
        if self.materialized:
            return self._materialized_loss(log_pitches, curves=curves)
        return self._batched_loss(log_pitches, curves=curves)

    # Element budget for one [rows, B, D] float64 intermediate of the
    # materialized loss (2**22 elements = 32 MiB). Separate from batch_size,
    # which counts candidate rows and ignores the B*D fan-out of the loss.
    # Class attribute so load()-built instances get it; override per instance.
    materialized_loss_elements = 2 ** 22

    def _materialized_chunk_rows(self, batch_count):
        per_row = max(1, int(batch_count) * int(self.dimensions))
        return int(max(1, min(self._permutation_count, int(self.materialized_loss_elements) // per_row)))

    @staticmethod
    def _chunk_winner(pds, hds, x, curves):
        distances = reduce_parabola(pds[:, None] - x, axis=-1, curves=curves)
        scaled = ((2.0 ** hds)[:, None] * distances) + hds[:, None]
        idx = tf.argmin(scaled, axis=0, output_type=tf.int64)
        return tf.reduce_min(scaled, axis=0), tf.gather(pds, idx), tf.gather(hds, idx)

    @staticmethod
    def _merge_winner(best, new):
        # A NaN loss must win so it propagates (as it does through a plain
        # reduce_min); `<` alone would leave the +inf initial value in place.
        better = (new[0] < best[0]) | tf.math.is_nan(new[0])
        merged = [tf.where(better, new[0], best[0])]
        for b, n in zip(best[1:], new[1:]):
            mask = tf.reshape(better, [-1] + [1] * (len(b.shape) - 1))
            merged.append(tf.where(mask, n, b))
        return tuple(merged)

    def _scan_chunks(self, rows, chunk_fn, init):
        """
        Fold chunk_fn(start, count) -> tuple over all candidate rows, in
        chunks of `rows`, keeping the strictly-better entry (first index wins
        ties). A while_loop keeps trace time and graph size independent of
        the chunk count (hundreds for 10M+ candidate spaces); two or fewer
        full chunks are cheaper to just unroll. `start` is an int64 tensor,
        `count` a static int. An empty space has no chunks: returns `init`.

        `rows` may also be an int64 scalar tensor (batch size unknown at
        trace time): the loop then runs on a dynamic chunk size, with
        `count` a tensor too.
        """
        if self._permutation_count == 0:
            return init
        if not isinstance(rows, int):
            total = tf.constant(self._permutation_count, tf.int64)

            def dynamic_step(start, best):
                count = tf.minimum(rows, total - start)
                return start + count, self._merge_winner(best, chunk_fn(start, count))

            _, best = tf.while_loop(
                lambda start, b: start < total, dynamic_step, (tf.constant(0, tf.int64), init))
            return best
        n_full, tail = divmod(self._permutation_count, rows)
        best = init

        def step(i, best):
            return i + 1, self._merge_winner(best, chunk_fn(i * rows, rows))

        if n_full > 2:
            _, best = tf.while_loop(lambda i, b: i < n_full, step, (tf.constant(0, tf.int64), best))
        else:
            for i in range(n_full):
                _, best = step(tf.constant(i, tf.int64), best)
        if tail:
            best = self._merge_winner(best, chunk_fn(tf.constant(n_full * rows, tf.int64), tail))
        return best

    def _candidate_rows(self, start, count):
        """(pds, hds) for candidate rows [start, start+count) in any
        materialized mode. Gathers straight from the variables: reading a
        whole variable as a tensor can copy it (hundreds of MiB at 10M+
        candidates), which would defeat the bounded working set."""
        idx = start + tf.range(tf.cast(count, tf.int64), dtype=tf.int64)
        if self.materialize_mode == "hds":
            pds = self._maybe_polar(tf.gather(self._pd1, self._flat_to_permutation_indices(idx)))
            return pds, tf.gather(self.hds, idx)
        return tf.gather(self.pds, idx), tf.gather(self.hds, idx)

    def _winners(self, x, curves, rows, rows_fn):
        """Min over all candidates: (values, winning pds, winning hds)."""
        batch_count = _batch_count(x)
        init = (tf.fill([batch_count], tf.constant(np.inf, dtype=tf.float64)),
                tf.zeros([batch_count, self.dimensions], dtype=tf.float64),
                tf.zeros([batch_count], dtype=tf.float64))
        return self._scan_chunks(
            rows, lambda start, count: self._chunk_winner(*rows_fn(start, count), x, curves), init)

    @staticmethod
    def _unbroadcast(grad, like):
        """Sum a [B, D] gradient down to the shape of the (broadcast) curves
        tensor `like`; dimensions unknown at trace time are checked at run time."""
        shape = like.shape.as_list()
        lead = 2 - len(shape)
        if lead > 0:
            grad = tf.reduce_sum(grad, axis=list(range(lead)))
        for axis, dim in enumerate(shape):
            if dim == 1:
                grad = tf.reduce_sum(grad, axis=axis, keepdims=True)
            elif dim is None:
                grad = tf.cond(
                    tf.equal(tf.shape(like)[axis], 1),
                    lambda g=grad, a=axis: tf.reduce_sum(g, axis=a, keepdims=True),
                    lambda g=grad: g)
        return grad

    def _chunked_loss(self, x, curves, winners):
        """
        Loss whose forward and backward passes both stream over candidate
        chunks via `winners(x, curves)`. Gradients (identical in every mode):
        dL/dx = -2 * 2^h* * (p* - x) / c and
        dL/dc = -2^h* * (p* - x)^2 / c^2 reduced to the shape of `curves`,
        where (p*, h*) is the winning candidate. pds/hds are constants of the
        space, so no gradient is reported for variables read inside.
        """
        @tf.custom_gradient
        def loss_with_gradient(x, c):
            values, best_pds, best_hds = winners(x, c)

            def grad(dy, variables=None):
                scale = (2.0 ** best_hds)[:, None]
                diff = best_pds - x
                dx = -2.0 * scale * diff / c
                dc = dy[:, None] * (-scale * tf.square(diff) / tf.square(c))
                # A NaN loss row has a NaN gradient (as plain autodiff gives),
                # not the finite one of whichever candidate happened to win.
                nan_row = tf.math.is_nan(values)[:, None]
                nan = tf.constant(np.nan, dtype=tf.float64)
                dx = tf.where(nan_row, nan, dx)
                dc = tf.where(nan_row, nan, dc)
                grads = (dy[:, None] * dx, self._unbroadcast(dc, c))
                if variables is not None:
                    return grads, [None] * len(variables)
                return grads

            return values, grad

        return loss_with_gradient(x, curves)

    def _curves_tensor(self, curves):
        if curves is None:
            return tf.ones([self.dimensions], dtype=tf.float64)
        return _as_f64(curves)

    def _materialized_loss(self, log_pitches, curves=None):
        x = _as_f64(log_pitches)
        static_batch = x.shape[0]
        if static_batch is None:
            # Batch size unknown at trace time: chunk on a dynamic row count
            # (budget / (B * D)) rather than a static one.
            rows = tf.maximum(
                tf.constant(1, tf.int64),
                tf.constant(int(self.materialized_loss_elements), tf.int64)
                // tf.maximum(tf.constant(1, tf.int64), tf.cast(tf.shape(x)[0] * self.dimensions, tf.int64)))
        else:
            rows = self._materialized_chunk_rows(static_batch)
        if isinstance(rows, int) and rows >= self._permutation_count:
            # Fits the budget: plain autodiff is fastest, and the tensors it
            # retains are bounded by the same budget (~2.4x its bytes).
            if self.materialize_mode == "hds":
                pds, hds = self._candidate_rows(tf.constant(0, tf.int64), self._permutation_count)
            else:
                pds, hds = self.pds, self.hds
            c = None if curves is None else _as_f64(curves)
            distances = reduce_parabola(pds[:, None] - x, axis=-1, curves=c)
            scaled = ((2.0 ** hds)[:, None] * distances) + hds[:, None]
            return tf.reduce_min(scaled, axis=0)
        return self._chunked_loss(
            x, self._curves_tensor(curves),
            lambda xv, cv: self._winners(xv, cv, rows, self._candidate_rows))

    def _batched_loss(self, log_pitches, curves=None):
        x = _as_f64(log_pitches)
        rows = max(1, min(self.batch_size, self._permutation_count))
        return self._chunked_loss(
            x, self._curves_tensor(curves),
            lambda xv, cv: self._winners(xv, cv, rows, self._summary_rows))

    def _flat_to_permutation_indices(self, flat):
        indices = []
        for power in reversed(range(self.dimensions)):
            divisor = self.num_vectors ** power
            indices.append((flat // divisor) % self.num_vectors)
        return tf.stack(indices, axis=-1)
    
    def get_vectors(self, prime_limits=PRIME_LIMITS, pd_bounds=PD_BOUNDS, hd_limit=HD_LIMIT, **kwargs):
        vectors = space_graph_altered_permutations(prime_limits, bounds=pd_bounds)
        vectors_hds = tenney.hd_aggregate_graph(tf.cast(vectors[:, None, :], tf.float64))
        return tf.boolean_mask(vectors, vectors_hds < hd_limit)
    
    def get_perms(self, dimensions=DIMS, **kwargs):
        return permutations(self.vectors, times=dimensions)


class _null_context:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False
