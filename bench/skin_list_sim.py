"""
End-to-end descent simulation with skin lists.
usage: skin_list_sim.py D B [cpu|gpu] [steps] [deltas comma-separated]
Each step: host checks |x - x0| > delta per voice and rebuilds those lists (numpy), then one
tf.function does list loss + winner + analytic gradient + Adadelta apply (in graph).
"""
import os, sys, time
D = int(sys.argv[1]); B = int(sys.argv[2])
dev_arg = sys.argv[3] if len(sys.argv) > 3 else "cpu"
if dev_arg == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 300
DELTAS = [float(v) for v in sys.argv[5].split(",")] if len(sys.argv) > 5 else [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
import numpy as np
import tensorflow as tf
from skin_list import build_list, load_tables

F = tf.float64
C = 0.005
LCAP = 64
tb = load_tables()


def run(delta, seed, steps):
    rng = np.random.default_rng(seed)
    x_var = tf.Variable(rng.uniform(0, 2, [B, D]), dtype=F)
    P = tf.Variable(np.zeros([B, LCAP, D]), dtype=F); A = tf.Variable(np.ones([B, LCAP]), dtype=F)
    H = tf.Variable(np.full([B, LCAP], np.inf), dtype=F)
    c = tf.constant(np.full([B, 1], C), F)
    opt = tf.optimizers.Adadelta(learning_rate=1e-2)

    @tf.function
    def step():
        x = x_var
        d = x[:, None, :] - P
        sd = A * tf.reduce_sum(d * d, -1) / c + H
        k = tf.argmin(sd, 1, output_type=tf.int32)
        loss = tf.reduce_min(sd, 1)
        pk = tf.gather(P, k, batch_dims=1); ak = tf.gather(A, k, batch_dims=1)
        g = 2.0 * ak[:, None] * (x - pk) / c
        opt.apply_gradients([(g, x_var)])
        return loss

    x0 = np.full([B, D], np.nan)
    Pn = np.zeros([B, LCAP, D]); An = np.ones([B, LCAP]); Hn = np.full([B, LCAP], np.inf)
    nre = np.zeros(B, int); lens = []; build_ms = []; step_ms = []; ev_ms = []; maxL = 0; over = 0; cold = []; prev = [None] * B; path = np.zeros(B); xprev = x_var.numpy()
    for s in range(steps + 3):
        t0 = time.perf_counter()
        x = x_var.numpy()
        path += np.linalg.norm(x - xprev, axis=1); xprev = x
        dist = np.linalg.norm(x - x0, axis=1)
        need = np.flatnonzero(~(dist <= delta))          # nan -> rebuild
        tb0 = time.perf_counter()
        for b in need:
            idx, p, h = build_list(tb, x[b], C, delta, warm=prev[b])
            prev[b] = idx
            n = len(h)
            if n > LCAP: over += 1; n = LCAP        # would be unsafe; counted (should stay 0)
            Pn[b] = 0; An[b] = 1; Hn[b] = np.inf
            Pn[b, :n] = p[:n]; An[b, :n] = np.exp2(h[:n]); Hn[b, :n] = h[:n]
            x0[b] = x[b]; nre[b] += 1; lens.append(len(h)); maxL = max(maxL, len(h))
        if len(need):
            P.assign(Pn); A.assign(An); H.assign(Hn)
        tb1 = time.perf_counter()
        step().numpy()
        t1 = time.perf_counter()
        if s == 0: cold.append((tb1 - tb0) * 1e3)
        if s >= 3:     # first 3 iterations include tf.function tracing / optimizer slot creation: excluded from timings
            step_ms.append((t1 - t0) * 1e3); build_ms.append((tb1 - tb0) * 1e3); ev_ms.append((t1 - tb1) * 1e3)
    return nre, np.array(lens), np.array(step_ms), np.array(build_ms), np.array(ev_ms), maxL, over, cold[0], path.mean()


if __name__ == "__main__":
    print(f"# D={D} B={B} dev={dev_arg} steps={steps} c={C} LCAP={LCAP}")
    print("| delta | rebuilds / voice / 100 steps | L mean (at rebuild) | L max | mean build ms / step | mean eval ms / step | mean total ms / step | worst step ms (excl. step 0-2) | p99 step ms | overflow | cold first-step build ms | mean path length (octaves) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for delta in DELTAS:
        r = [run(delta, sd, steps) for sd in (0, 1)]
        nre = np.mean([x[0].mean() for x in r]) / (steps + 3) * 100
        lens = np.concatenate([x[1] for x in r]); st = np.concatenate([x[2] for x in r])
        bm = np.concatenate([x[3] for x in r]); em = np.concatenate([x[4] for x in r])
        print(f"| {delta:g} | {nre:.2f} | {lens.mean():.1f} | {lens.max()} | {bm.mean():.3f} | {em.mean():.3f} | {st.mean():.3f} | {st.max():.2f} | {np.percentile(st, 99):.2f} | {sum(x[6] for x in r)} | {np.mean([x[7] for x in r]):.1f} | {np.mean([x[8] for x in r]):.3f} |", flush=True)
