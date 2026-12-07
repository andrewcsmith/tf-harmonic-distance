"""
Fixed-shape TF evaluator for padded skin lists + timing.
usage: skin_list_bench.py D [cpu|gpu]      (timings: ms per call incl. host->device x and .numpy() sync)
"""
import os, sys, time
if len(sys.argv) > 2 and sys.argv[2] == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
import tensorflow as tf

F = tf.float64


def make_eval(jit):
    @tf.function(jit_compile=jit)
    def ev(x, P, A, H, c):
        """x [B,D]; P [B,L,D] chord pitch coords; A [B,L] = 2^h; H [B,L] = h (padding: A=1, H=+inf);
        c [B,1].  Returns loss [B], winner slot [B], analytic gradient [B,D]."""
        d = x[:, None, :] - P
        sd = A * tf.reduce_sum(d * d, -1) / c + H
        k = tf.argmin(sd, 1, output_type=tf.int32)
        loss = tf.reduce_min(sd, 1)
        pk = tf.gather(P, k, batch_dims=1)
        ak = tf.gather(A, k, batch_dims=1)
        return loss, k, 2.0 * ak[:, None] * (x - pk) / c
    return ev


def pad(lists, Lcap, D):
    """lists: [(p [L,D], h [L])] -> numpy P, A, H padded."""
    B = len(lists)
    P = np.zeros([B, Lcap, D]); A = np.ones([B, Lcap]); H = np.full([B, Lcap], np.inf)
    for b, (p, h) in enumerate(lists):
        n = min(len(h), Lcap)
        P[b, :n] = p[:n]; A[b, :n] = np.exp2(h[:n]); H[b, :n] = h[:n]
    return P, A, H


if __name__ == "__main__":
    D = int(sys.argv[1])
    dev = "/CPU:0" if (len(sys.argv) > 2 and sys.argv[2] == "cpu") else ("/GPU:0" if tf.config.list_physical_devices("GPU") else "/CPU:0")
    print(f"# device {dev}, D={D}")
    rng = np.random.default_rng(0)
    print("| jit | B | Lcap | mean ms | p99 ms |")
    print("|---|---|---|---|---|")
    with tf.device(dev):
        for jit in (False, True):
            ev = make_eval(jit)
            for B in (1, 16, 256):
                for Lcap in (8, 32, 128):
                    lists = [(rng.uniform(0, 2, [int(rng.integers(1, Lcap + 1)), D]), rng.uniform(0, 9, int(rng.integers(1, Lcap + 1)))) for _ in range(B)]
                    lists = [(p[:min(len(p), len(h))], h[:min(len(p), len(h))]) for p, h in lists]
                    Pn, An, Hn = pad(lists, Lcap, D)
                    P, A, H = (tf.constant(v, F) for v in (Pn, An, Hn)); c = tf.fill([B, 1], tf.constant(0.005, F))
                    x = rng.uniform(0, 2, [B, D])
                    for _ in range(20): ev(x, P, A, H, c)[0].numpy()
                    ts = []
                    for _ in range(300):
                        x = rng.uniform(0, 2, [B, D])
                        t = time.perf_counter(); out = ev(x, P, A, H, c); out[2].numpy(); ts.append(time.perf_counter() - t)
                    ts = np.array(ts) * 1e3
                    print(f"| {jit} | {B} | {Lcap} | {ts.mean():.3f} | {np.percentile(ts, 99):.3f} |", flush=True)
