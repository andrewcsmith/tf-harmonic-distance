"""Exactness + pass-rate check. usage: gpu_beam_check.py D K M [npts]"""
import sys, numpy as np, tensorflow as tf
from gpu_beam import make_beam, get_tables
from window import window_loss_bb
D, K, M = map(int, sys.argv[1:4]); n = int(sys.argv[4]) if len(sys.argv) > 4 else 500
tb = get_tables(); c = 0.005
rng = np.random.default_rng(1); xs = rng.uniform(0, 2, (n, D))
fn = tf.function(make_beam(tb, D, K, M))
r = fn(xs, np.full(n, c)); cert = r["cert"].numpy(); loss = r["loss"].numpy(); win = r["win"].numpy()
if D <= 3:
    from prune import space, surface
    _, pds, hds = space([19,6,2,1], 9, D, False)
    L, W = surface(pds, hds, xs, c)
    flat = (win * np.array([tb.V ** (D-1-d) for d in range(D)])).sum(1)
    bad = cert & ((np.abs(loss-L) > 1e-9) | (flat != W))
    print("brute: cert", cert.mean(), "certified wrong", bad.sum(), "uncert maxerr", np.abs(loss-L)[~cert].max() if (~cert).any() else 0)
orc = [window_loss_bb(tb, x, c) for x in xs]
ol = np.array([o[0] for o in orc]); ow = np.array([o[1] for o in orc])
badl = cert & (np.abs(loss-ol) > 1e-9)
badw = cert & (win != ow).any(1)
print(f"D={D} K={K} M={M}: cert rate {cert.mean():.3f}; certified loss-wrong {badl.sum()}, winner-differs {badw.sum()}; uncert but actually right {((~cert)&(np.abs(loss-ol)<1e-9)).sum()}/{(~cert).sum()}")
