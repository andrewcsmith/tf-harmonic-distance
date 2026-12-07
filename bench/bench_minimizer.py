"""
Per-iteration cost of Minimizer.minimize() vs one loss+gradient evaluation.
minimize() evaluates loss+gradient twice per iteration (stopping_op, then
opt_minimize). usage: bench_minimizer.py PRIME_LIMITS DIMS [cpu]
"""
import os, sys, time
if "cpu" in sys.argv: os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np, tensorflow as tf
for g in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(g, True)
import harmonic_distance as hd
from fast import hd_aggregate_vectorized
hd.tenney.hd_aggregate_graph = hd_aggregate_vectorized
pl = [int(v) for v in sys.argv[1].split(",")]; D = int(sys.argv[2]); B = 16; ITERS = 300
vs = hd.vectors.VectorSpace(prime_limits=pl, dimensions=D, materialize="summaries")
m = hd.optimize.Minimizer(dimensions=D, batch_size=B, vs=vs, c=0.005, max_iters=ITERS, convergence_threshold=1e-300)
x0 = np.random.default_rng(0).uniform(0.1, 1.9, [B, D])
m.log_pitches.assign(x0); m.minimize()                      # trace
m.log_pitches.assign(x0); t = time.perf_counter(); m.minimize(); m.log_pitches.numpy()
per_iter = (time.perf_counter() - t) / ITERS * 1e3

@tf.function
def one():
    with tf.GradientTape() as g:
        l = m.loss()
    return g.gradient(l, m.log_pitches)
one(); t = time.perf_counter()
for _ in range(ITERS): r = one()
r.numpy(); single = (time.perf_counter() - t) / ITERS * 1e3

@tf.function
def winner_only():
    # envelope-theorem gradient: argmin + gather instead of autodiff through [N, B, D]
    d = vs.pds[:, None] - m.log_pitches
    sc = tf.exp(vs.hds * np.log(2.0))[:, None] * tf.reduce_sum(tf.square(d) / m.curves, -1) + vs.hds[:, None]
    i = tf.argmin(sc, 0)
    wp = tf.gather(vs.pds, i); wh = tf.gather(vs.hds, i)
    return 2.0 * tf.exp(wh * np.log(2.0))[:, None] * (m.log_pitches - wp) / m.curves
g2 = winner_only(); err = float(tf.reduce_max(tf.abs(g2 - r)))
t = time.perf_counter()
for _ in range(ITERS): r2 = winner_only()
r2.numpy(); analytic = (time.perf_counter() - t) / ITERS * 1e3
print(f"{'cpu' if 'cpu' in sys.argv else 'gpu'} prime_limits={pl} D={D} N={vs.permutation_count} B={B}: minimize() {per_iter:.3f} ms/iter | "
      f"one autodiff loss+grad {single:.3f} ms | analytic winner gradient {analytic:.3f} ms (max diff vs autodiff {err:.1e})")
