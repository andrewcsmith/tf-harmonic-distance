"""Timing. usage: gpu_beam_bench.py D K M B device(gpu|cpu) xla(0|1) [warm(0|1)]"""
import os, sys, time
D, K, M, B = map(int, sys.argv[1:5]); dev = sys.argv[5]; xla = sys.argv[6] == "1"; warm = len(sys.argv) > 7 and sys.argv[7] == "1"
import numpy as np, tensorflow as tf
from gpu_beam import make_beam, get_tables
tb = get_tables(); c = 0.005
rng = np.random.default_rng(3)
fn0 = make_beam(tb, D, K, M)
with tf.device("CPU:0" if dev == "cpu" else "GPU:0"):
    f = tf.function(lambda x, cc, p: fn0(x, cc, p) if warm else fn0(x, cc), jit_compile=xla)
    cc = tf.fill([B], tf.constant(c, tf.float64))
    xs = [tf.constant(rng.uniform(0, 2, (B, D))) for _ in range(20)]
    p = tf.zeros([B, D], tf.int64)
    if warm:  # previous winner = cold winner at a nearby point
        r = tf.function(fn0)(xs[0], cc); p = r["win"]; xs = [xs[0] + tf.constant(rng.normal(0, 0.01, (B, D))) for _ in range(20)]
    t0 = time.perf_counter(); r = f(xs[0], cc, p); r["loss"].numpy(); comp = time.perf_counter() - t0
    for i in range(10): f(xs[i], cc, p)["loss"].numpy()
    ts = []
    for i in range(300):
        t = time.perf_counter(); r = f(xs[i % 20], cc, p); r["loss"].numpy(); ts.append((time.perf_counter() - t) * 1e3)
ts = np.array(ts); mem = ""
if dev == "gpu":
    m = tf.config.experimental.get_memory_info("GPU:0"); mem = f" peakGPU {m['peak']/2**20:.0f}MiB"
print(f"D={D} K={K} M={M} B={B} {dev} xla={int(xla)} warm={int(warm)}: mean {ts.mean():.2f} ms p99 {np.percentile(ts,99):.2f} ms (compile {comp:.1f}s){mem} cert {r['cert'].numpy().mean():.2f}", flush=True)
