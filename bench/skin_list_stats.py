"""
List length / build time vs delta. usage: skin_list_stats.py D [NPTS]
Points: random in [0,2]^D, and descent-trajectory points (numpy Adadelta, same defaults as
tf.optimizers.Adadelta(1e-2): rho .95, eps 1e-7) sampled every 10 of 300 steps.
Also reports the list growth for a curve band.
"""
import sys, time
import numpy as np
from skin_list import build_list, eval_np, load_tables

D = int(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 100
C = 0.005
DELTAS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
tb = load_tables()
rng = np.random.default_rng(100 + D)


def trajectories(n, steps=300, delta=1e-3):
    pts = []
    for _ in range(n):
        x = rng.uniform(0, 2, D); x0 = None; p = h = None
        ag = np.zeros(D); av = np.zeros(D)
        for s in range(steps):
            if x0 is None or np.linalg.norm(x - x0) > delta:
                x0 = x.copy(); _, p, h = build_list(tb, x0, C, delta)
            _, _, g = eval_np(p, h, x, C)
            ag = .95 * ag + .05 * g * g
            upd = np.sqrt(av + 1e-7) / np.sqrt(ag + 1e-7) * g
            x = x - 1e-2 * upd
            av = .95 * av + .05 * upd * upd
            if s % 10 == 9:
                pts.append(x.copy())
    return np.array(pts)


def measure(xs, band=None):
    out = []
    for delta in DELTAS:
        L = []; t = []
        for x in xs:
            t0 = time.perf_counter(); idx, _, _ = build_list(tb, x, C, delta, c_band=band); t.append(time.perf_counter() - t0)
            L.append(len(idx))
        L = np.array(L); t = np.array(t) * 1e3
        out.append((delta, L.mean(), np.percentile(L, 99), L.max(), t.mean(), np.percentile(t, 99)))
    return out


def show(name, rows):
    print(f"## D={D} {name}")
    print("| delta | L mean | L p99 | L max | build ms mean | build ms p99 |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r[0]:g} | {r[1]:.1f} | {r[2]:.0f} | {r[3]} | {r[4]:.2f} | {r[5]:.2f} |")
    sys.stdout.flush()


show("random points in [0,2]^D", measure(rng.uniform(0, 2, [N, D])))
traj = trajectories(max(4, N // 30))
show(f"descent trajectory points ({len(traj)} pts)", measure(traj))
show("trajectory points, curve band c in [0.7c, 1.4c]", measure(traj[:60], band=(0.7 * C, 1.4 * C)))
