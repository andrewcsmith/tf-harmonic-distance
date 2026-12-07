"""
Memory + speed of the existing VectorSpace materialization modes.
One config per process so allocator peaks and OOMs are isolated.

usage: bench_modes.py PRIME_LIMITS HD_LIMIT DIMS MODE [BATCH] [VS_BATCH]

Set HD_VEC=1 to monkeypatch tenney.hd_aggregate_graph with the vectorized
prototype (fast.hd_aggregate_vectorized) -- needed to measure the memory
behaviour of the existing modes at sizes where tf.map_fn would take hours.
"""
import sys, time, json
import numpy as np
import tensorflow as tf
gpus = tf.config.list_physical_devices("GPU")
for g in gpus:
    tf.config.experimental.set_memory_growth(g, True)
import os
import harmonic_distance as hd
VEC = bool(os.environ.get("HD_VEC"))
if VEC:
    from fast import hd_aggregate_vectorized
    hd.tenney.hd_aggregate_graph = hd_aggregate_vectorized

pl = [int(x) for x in sys.argv[1].split(",")]
hdl = float(sys.argv[2]); D = int(sys.argv[3]); mode = sys.argv[4]
B = int(sys.argv[5]) if len(sys.argv) > 5 else 16
vsb = int(sys.argv[6]) if len(sys.argv) > 6 else 65536
DEV = "GPU:0" if gpus else None
MiB = 2.0 ** 20

def mem():
    if not DEV: return (0.0, 0.0)
    m = tf.config.experimental.get_memory_info(DEV)
    return m["current"] / MiB, m["peak"] / MiB

out = dict(vec=VEC, prime_limits=pl, hd_limit=hdl, D=D, mode=mode, B=B, gpu=bool(gpus))
try:
    t = time.perf_counter()
    vs = hd.vectors.VectorSpace(prime_limits=pl, hd_limit=hdl, dimensions=D, materialize=mode, batch_size=vsb)
    if mode != "none": vs.hds.numpy()
    out["build_s"] = round(time.perf_counter() - t, 2)
    out["V"] = vs.num_vectors; out["N"] = vs.permutation_count
    out["held_MiB"], out["build_peak_MiB"] = [round(x, 1) for x in mem()]
    P = vs.n_primes
    out["theory_MiB"] = dict(
        perms=round(vs.permutation_count * D * P * 8 / MiB, 1),
        pds=round(vs.permutation_count * D * 8 / MiB, 1),
        hds=round(vs.permutation_count * 8 / MiB, 1))

    rng = np.random.default_rng(0)
    x = tf.Variable(rng.uniform(0.1, 1.9, size=[B, D]))
    curves = tf.constant(np.full([B, 1], 0.005))

    @tf.function
    def step():
        with tf.GradientTape() as g:
            l = vs.loss(x, curves=curves)
        return l, g.gradient(l, x)

    if DEV: tf.config.experimental.reset_memory_stats(DEV)
    t = time.perf_counter(); l, gr = step(); l.numpy(); out["trace_s"] = round(time.perf_counter() - t, 2)
    out["step_peak_MiB"] = round(mem()[1], 1)
    n = 0; t = time.perf_counter()
    while time.perf_counter() - t < 3.0 or n < 3:
        l, gr = step(); gr.numpy(); n += 1
    out["step_ms"] = round((time.perf_counter() - t) / n * 1000, 3)
    out["loss_sum"] = float(tf.reduce_sum(l)); out["grad_abs_sum"] = float(tf.reduce_sum(tf.abs(gr)))
except Exception as e:
    out["error"] = type(e).__name__ + ": " + str(e).split("\n")[0][:160]
print(json.dumps(out))
