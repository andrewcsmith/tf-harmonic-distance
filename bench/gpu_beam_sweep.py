"""Pass-rate sweep. usage: gpu_beam_sweep.py D [cpu]; prints cold and warm (descent) cert rates per (K,M)."""
import os, sys
D = int(sys.argv[1])
if "cpu" in sys.argv: os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np, tensorflow as tf
from gpu_beam import make_beam, get_tables
tb = get_tables(); c = 0.005
rng = np.random.default_rng(2)
xs = rng.uniform(0, 2, (600, D))
x0 = rng.uniform(0, 2, (64, D)); STEPS = 200; FRAC = 0.1
grid = [(16,32),(16,64),(32,64),(32,128),(32,256),(48,256)]
for K, M in grid:
    cold = tf.function(make_beam(tb, D, K, M)); warm = tf.function(make_beam(tb, D, K, M))
    cr = cold(xs, np.full(600, c))["cert"].numpy().mean()
    x = tf.constant(x0); cc = tf.fill([64], tf.constant(c, tf.float64)); r = cold(x, cc); rates = []
    for s in range(STEPS):
        h = tf.math.log(1.0)  # placeholder
        x = x - FRAC * (x - tf.gather(tf.constant(tb.pd1), r["win"]))
        r = warm(x, cc, r["win"]); rates.append(r["cert"].numpy().mean())
    rates = np.array(rates)
    print(f"D={D} K={K:3d} M={M:4d} cold {cr:.3f} | warm all {rates.mean():.3f} first20 {rates[:20].mean():.3f} last100 {rates[100:].mean():.3f}", flush=True)
