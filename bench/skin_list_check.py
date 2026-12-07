"""
Exactness check of the skin list. usage: skin_list_check.py D N_X0 [band]
D=2,3: brute force over all chords (prune.space/surface); D>=4: window_loss_bb oracle.
'band' also tests the c-band list at random c' inside the band.
"""
import sys, time
import numpy as np
from window import window_loss_bb          # (forces CPU)
from prune import space, surface
from skin_list import build_list, eval_np, load_tables

D = int(sys.argv[1]); NX0 = int(sys.argv[2]); band = "band" in sys.argv; warm = "warm" in sys.argv
C = 0.005
DELTAS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
tb = load_tables()
rng = np.random.default_rng(D)
if D <= 3:
    _, pds, hds = space([19, 6, 2, 1], 9.0, D, False)


def sample(x0, delta, p, n=12):
    pts = [x0]
    for _ in range(n):                         # interior
        v = rng.normal(size=D); v /= np.linalg.norm(v)
        pts.append(x0 + v * delta * rng.uniform() ** (1 / D))
    for _ in range(n):                         # boundary
        v = rng.normal(size=D); v /= np.linalg.norm(v)
        pts.append(x0 + v * delta)
    ks = rng.choice(len(p), size=min(len(p), n), replace=False)
    for k in ks:                               # boundary points toward / away from listed chords
        v = p[k] - x0; nv = np.linalg.norm(v)
        if nv > 0:
            pts.append(x0 + v / nv * min(delta, nv)); pts.append(x0 - v / nv * delta)
    return np.array(pts)


bad = 0; total = 0; wmis = 0; maxerr = 0.0
t0 = time.time()
for kind in ("random", "nearmin"):
    for delta in DELTAS:
        cases = []
        for _ in range(NX0):
            if kind == "random":
                x0 = rng.uniform(0, 2, D)
            else:
                x0 = tb.pd1[rng.integers(0, tb.V, D)] + rng.normal(size=D) * 3e-3
            if band:
                cb = (C * 0.7, C * 1.4); cc = [C, rng.uniform(*cb), cb[0], cb[1]]
                idx, p, h = build_list(tb, x0, C, delta, c_band=cb)
            else:
                cc = [C]
                if warm:
                    xp = x0 + rng.normal(size=D) * delta * 0.5
                    wi, _, _ = build_list(tb, xp, C, delta)
                    idx, p, h = build_list(tb, x0, C, delta, warm=wi)
                else:
                    idx, p, h = build_list(tb, x0, C, delta)
            pts = sample(x0, delta, p)
            for c in cc:
                cases.append((c, pts, idx, p, h))
        # truth
        for c in sorted(set(cc_[0] for cc_ in cases)):
            sub = [cs for cs in cases if cs[0] == c]
            allpts = np.concatenate([s[1] for s in sub])
            if D <= 3:
                L, W = surface(pds, hds, allpts, c)
                Wt = [tuple(np.unravel_index(w, [tb.V] * D)) for w in W]
            else:
                res = [window_loss_bb(tb, x, c) for x in allpts]
                L = np.array([r[0] for r in res]); Wt = [r[1] for r in res]
            pos = 0
            for (_, pts, idx, p, h) in sub:
                for i, x in enumerate(pts):
                    lv, k, _ = eval_np(p, h, x, c)
                    err = abs(lv - L[pos + i]); maxerr = max(maxerr, err)
                    total += 1
                    if err > 1e-9 * max(1, abs(L[pos + i])):
                        bad += 1; print("MISS", D, kind, delta, c, err)
                    elif tuple(int(v) for v in idx[k]) != tuple(int(v) for v in Wt[pos + i]):
                        wmis += 1      # equal loss, different chord (tie) -- counted separately
                pos += len(pts)
    print(f"D={D} {kind}: cumulative points {total}, misses {bad}, winner-tuple mismatches at equal loss {wmis}, max |dloss| {maxerr:.2e} ({time.time()-t0:.0f}s)", flush=True)
print("RESULT", "PASS" if bad == 0 else "FAIL", f"band={band}")
