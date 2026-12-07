import tensorflow as tf
import itertools
import numpy as np
from . import PRIMES
from .utilities import get_bases, log2_graph, E
from .vectors import scales_graph, pd_graph

def exploded_hd_graph(vecs):
    n_primes = vecs.shape[-1]
    hd = tf.pow(tf.constant(PRIMES[:n_primes], dtype=tf.float64), vecs)
    return log2_graph(hd)
    
def hd_graph(vecs):
    """
    Gets the harmonic distance of each row in a series of vecs
    """
    hds = exploded_hd_graph(vecs)
    return tf.reduce_sum(tf.abs(hds), axis=1)

def hd_root_valence(vecs):
    """
    Returns the "signed" pitch class harmonic root distance. Intuitively, this
    tells us how "powerful" the interval's valence is; more ambiguous intervals
    will give lower absolute values for this.
    """
    return tf.reduce_sum(exploded_hd_graph(vecs)[:, 1:], axis=1)

def hd_aggregate_graph(aggregates):
    """
    Aggregate harmonic distance of each chord in `aggregates` ([N, D, P]
    prime-exponent vectors): the sum of the harmonic distances over every
    pair of pitches (including the implicit 1/1 root), divided by D.

    Fully vectorized. Since log2 of a prime power is just the exponent times
    log2(prime), each pairwise interval's per-prime log distances are a
    linear combination (the combinatorial contour bases) of the voices'
    weighted exponents, and the harmonic distance is the sum of their
    absolute values. No pow/log and no per-row loop.
    """
    aggregates = tf.convert_to_tensor(aggregates, dtype=tf.float64)
    n_voices = aggregates.shape[1]
    n_primes = aggregates.shape[-1]
    log_primes = tf.constant(np.log2(PRIMES[:n_primes]), dtype=tf.float64)
    bases = tf.constant(get_bases(n_voices + 1), dtype=tf.float64)  # [D, pairs]
    weighted = aggregates * log_primes                              # [N, D, P]
    pairs = tf.einsum("ndp,dk->nkp", weighted, bases)               # [N, pairs, P]
    return tf.reduce_sum(tf.abs(pairs), axis=[1, 2]) / n_voices

# CPU transcendental kernels (pow, log) evaluate the tail of an array (length
# mod the SIMD packet width) with a different code path than the body, so the
# last bit of the result depends on where an element sits in the array.
# Padding the rows to a multiple of a generous alignment puts every real
# element on the same path.
_ROW_ALIGNMENT = 64

def pd_aggregate_graph(aggregates):
    """
    log2 pitch distance of each voice in `aggregates` ([N, D, P] exponents ->
    [N, D]). Deliberately log2(prod(primes ** exponents)) rather than
    sum(exponent * log2(prime)): the former is exact for ratios whose product
    is exactly representable, so a voice sitting on log2(p/q) has bit-for-bit
    zero distance to its candidate (and therefore exactly zero gradient).

    The result for a given exponent row does not depend on the shape of
    `aggregates` or the row's position in it (see _ROW_ALIGNMENT), so values
    derived from a per-vector table are bit-identical to values computed over
    whole permutation chunks.
    """
    aggregates = tf.convert_to_tensor(aggregates, dtype=tf.float64)
    n_primes = aggregates.shape[-1]
    primes = tf.constant(PRIMES[:n_primes], dtype=tf.float64)
    rows = tf.reshape(aggregates, [-1, n_primes])
    count = tf.shape(rows)[0]
    padding = (-count) % _ROW_ALIGNMENT
    rows = tf.pad(rows, [[0, padding], [0, 0]])
    ratios = tf.reduce_prod(tf.pow(primes, rows), 1)
    pds = tf.reshape(log2_graph(ratios)[:count], tf.shape(aggregates)[:-1])
    pds.set_shape(aggregates.shape[:-1])
    return pds

def scaled_hd_graph(log_pitches, vectors, c=0.05, coeff=E):
    scales = scales_graph(log_pitches, vectors, c=c, coeff=coeff) + 2.0e-32
    hds = hd_graph(vectors)
    hds = hds + 1.0
    hds = tf.tile(hds[:, None, None], [1, scales.shape[1], scales.shape[2]])
    hds = hds * tf.math.reciprocal(scales)
    hds = tf.reduce_min(hds, axis=0)
    hds = tf.reduce_mean(hds, axis=1)
    hds = hds - 1.0
    return hds

def rationalize_within_tolerance(log_pitches, vectors, t=0.01):
    """
    Strict rationalization within a window of tolerance. Taken from "About
    Changes," and also from the article "Harmonic Series Aggregates" by Tenney.
    """
    log_vectors = pd_graph(vectors)
    diffs = tf.abs(log_vectors - log_pitches)
    out = []
    for d in diffs <= t:
        options = vectors[d]
        options_hds = hd_graph(options)
        winner_idx = tf.argmin(options_hds, axis=0)
        out.append(options[winner_idx])
    return out
