import os; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import time, numpy as np, tensorflow as tf
import harmonic_distance as hd
from fast import *
for pl, D in (([3, 2, 1], 2), ([3, 2, 1], 3)):
    for polar in (False, True):
        vs = hd.vectors.VectorSpace(prime_limits=pl, dimensions=D, materialize="full", polar=polar)
        t = time.perf_counter(); a = hd.tenney.hd_aggregate_graph(vs.perms).numpy(); t1 = time.perf_counter() - t
        t = time.perf_counter(); b = hd_aggregate_vectorized(vs.perms).numpy(); t2 = time.perf_counter() - t
        tb = Tables(vs.vectors.numpy())
        c = tb.hds(D).reshape(-1)
        pdv = pd_aggregate_vectorized(vs.perms).numpy(); pdo = hd.tenney.pd_aggregate_graph(vs.perms).numpy()
        x = tf.constant(np.random.default_rng(1).uniform(0.05, 1.95, [16, D])); cv = tf.constant(np.full([16, 1], 0.005))
        with tf.GradientTape() as g:
            g.watch(x); l = vs.loss(x, curves=cv)
        gr = g.gradient(l, x)
        res = []
        for kw in (dict(), dict(chunk=7), dict(hd_dtype=tf.float32)):
            l2, g2, idx = make_factored_loss(tb, D, polar=polar, **kw)(x, cv)
            res.append((float(np.abs(l2 - l).max()), float(np.abs(g2 - gr).max())))
        print(pl, D, "polar" if polar else "cart", "N", vs.permutation_count,
              f"map_fn {t1:.2f}s vec {t2:.4f}s | hd err {np.abs(a-b).max():.1e} tbl err {np.abs(a-c).max():.1e} pd err {np.abs(pdv-pdo).max():.1e} | loss/grad err (stored, chunked, f32 hd):", res)
