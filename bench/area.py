"""
How much of the candidate space actually participates in the loss surface?

 1. Area share: at random points, which candidates win, and how does the won
    area distribute over aggregate hd?
 2. Exact work bounds: a candidate k can only win at x if
        2^h_k |x - p_k|^2 / c + h_k <= U     for any upper bound U >= loss(x).
    Two consequences that need no approximation:
      (a) hd cut:      h_k < U           (candidates sorted by hd -> a prefix)
      (b) window cut:  |x - p_k|^2 <= c (U - h_k) / 2^h_k
    Reported with U = loss(x) + 1 (a bound that is loose by one hd unit, e.g.
    the previous iteration's loss, or the loss over a cheap low-hd subset).

usage: area.py PRIME_LIMITS HD_LIMIT DIMS [polar] [NPOINTS]   (CPU)
"""
import os; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import sys, numpy as np
from prune import space, surface

pl = [int(v) for v in sys.argv[1].split(",")]; hdl = float(sys.argv[2]); D = int(sys.argv[3])
polar = "polar" in sys.argv
npts = int(sys.argv[-1]) if sys.argv[-1].isdigit() and len(sys.argv) > 4 else 20000
tb, pds, hds = space(pl, hdl, D, polar)
N = len(hds)
print(f"# space prime_limits={pl} hd_limit={hdl} D={D} polar={polar}: V={tb.V} N={N}, aggregate hd range {hds.min():.2f}..{hds.max():.2f}")
qs = [8, 10, 12, 14, 16, 18]
print("candidates with aggregate hd <= H:", {H: f"{np.mean(hds <= H):.1%}" for H in qs})
rng = np.random.default_rng(0)
xs = rng.uniform(0.0, 2.0, size=[npts, D])   # two octaves: where the server's cents inputs live
for c in (0.001, 0.005, 0.01):
    L, W = surface(pds, hds, xs, c)
    wh = hds[W]
    print(f"c={c}: loss at random points mean {L.mean():.2f} p95 {np.percentile(L, 95):.2f} max {L.max():.2f}; "
          f"distinct winners {len(np.unique(W))} ({len(np.unique(W)) / N:.2%} of N)")
    print("   area won by candidates with hd > H:", {H: f"{np.mean(wh > H):.2%}" for H in qs})
    sub = slice(0, min(npts, 300))
    U = L[sub] + 1.0
    hd_cut = np.array([np.mean(hds < u) for u in U])
    d2 = ((pds[:, None, :] - xs[sub][None]) ** 2).sum(-1) if N * 300 * D < 4e8 else None
    msg = f"   exact work bounds with U=loss+1: hd cut keeps mean {hd_cut.mean():.1%} (max {hd_cut.max():.1%}) of candidates"
    if d2 is not None:
        can = (np.exp2(hds)[:, None] * d2 / c + hds[:, None]) <= U[None]
        cnt = can.sum(0)
        msg += f"; hd+window cut keeps mean {cnt.mean():.1f} candidates (max {cnt.max()}) = {cnt.mean() / N:.4%}"
    print(msg)
