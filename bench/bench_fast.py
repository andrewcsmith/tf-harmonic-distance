"""
Speed + memory of the table-based ("factored") loss prototype in fast.py.

usage: bench_fast.py PRIME_LIMITS HD_LIMIT DIMS VARIANT [BATCH]
  VARIANT: f64 (dense hd tensor stored as float64), f32 (stored float32),
           tables:<rows> (nothing stored but the V x V table; hd rebuilt in
           slabs of <rows> first-axis rows per step)
"""
import sys, time, json
import numpy as np
import tensorflow as tf
gpus = tf.config.list_physical_devices("GPU")
for g in gpus:
    tf.config.experimental.set_memory_growth(g, True)
import harmonic_distance as hd
from fast import Tables, make_factored_loss

pl = [int(x) for x in sys.argv[1].split(",")]
hdl = float(sys.argv[2]); D = int(sys.argv[3]); variant = sys.argv[4]
B = int(sys.argv[5]) if len(sys.argv) > 5 else 16
DEV = "GPU:0" if gpus else None
MiB = 2.0 ** 20
def mem():
    if not DEV: return (0.0, 0.0)
    m = tf.config.experimental.get_memory_info(DEV)
    return m["current"] / MiB, m["peak"] / MiB

out = dict(prime_limits=pl, hd_limit=hdl, D=D, mode="factored-" + variant, B=B, gpu=bool(gpus))
try:
    t = time.perf_counter()
    vs = hd.vectors.VectorSpace(prime_limits=pl, hd_limit=hdl, dimensions=1, materialize="none")
    tb = Tables(vs.vectors.numpy())
    kw = {}
    if variant == "f32": kw["hd_dtype"] = tf.float32
    if variant.startswith("tables"): kw["chunk"] = int(variant.split(":")[1])
    fn = make_factored_loss(tb, D, **kw)
    out["build_s"] = round(time.perf_counter() - t, 2)
    out["V"] = tb.V; out["N"] = tb.V ** D
    rng = np.random.default_rng(0)
    x = tf.Variable(rng.uniform(0.1, 1.9, size=[B, D]))
    curves = tf.constant(np.full([B, 1], 0.005))
    if DEV: tf.config.experimental.reset_memory_stats(DEV)
    t = time.perf_counter(); l, gr, _ = fn(x, curves); l.numpy(); out["trace_s"] = round(time.perf_counter() - t, 2)
    out["held_MiB"] = round(mem()[0], 1); out["step_peak_MiB"] = round(mem()[1], 1)
    n = 0; t = time.perf_counter()
    while time.perf_counter() - t < 3.0 or n < 3:
        l, gr, _ = fn(x, curves); gr.numpy(); n += 1
    out["step_ms"] = round((time.perf_counter() - t) / n * 1000, 3)
    out["loss_sum"] = float(tf.reduce_sum(l)); out["grad_abs_sum"] = float(tf.reduce_sum(tf.abs(gr)))
except Exception as e:
    out["error"] = type(e).__name__ + ": " + str(e).split("\n")[0][:160]
print(json.dumps(out))
