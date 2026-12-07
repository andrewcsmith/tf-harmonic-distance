"""
GPU allocator footprint of constructing and loading a VectorSpace.

usage: bench_build_memory.py PRIME_LIMITS HD_LIMIT DIMS MODE [VS_BATCH]

TensorFlow's BFC allocator never returns memory, so whatever construction
peaks at stays reserved. Success means build_peak_MiB == held_MiB. Prints one
JSON line with the build figures, then saves the space, drops it, loads it in
a fresh allocator-stats window and reports the same figures for load.
(hds-only spaces save by deriving pds on the host.)
"""
import gc, json, os, sys, tempfile, time
import tensorflow as tf
import harmonic_distance as hd

MiB = 2.0 ** 20
DEV = "GPU:0" if tf.config.list_physical_devices("GPU") else None


def stats():
    if not DEV:
        return 0.0, 0.0
    m = tf.config.experimental.get_memory_info(DEV)
    return round(m["current"] / MiB, 1), round(m["peak"] / MiB, 1)


def reset():
    if DEV:
        tf.config.experimental.reset_memory_stats(DEV)


pl = [int(x) for x in sys.argv[1].split(",")]
hdl = float(sys.argv[2]); D = int(sys.argv[3]); mode = sys.argv[4]
kw = {"batch_size": int(sys.argv[5])} if len(sys.argv) > 5 else {}
tf.zeros([1]).numpy()  # initialise the device before the stats window
reset()
out = dict(prime_limits=pl, hd_limit=hdl, D=D, mode=mode, gpu=bool(DEV))
t = time.perf_counter()
vs = hd.vectors.VectorSpace(prime_limits=pl, hd_limit=hdl, dimensions=D, materialize=mode, **kw)
if mode != "none":
    vs.hds.numpy()
held, peak = stats()
out.update(N=vs.permutation_count, build_s=round(time.perf_counter() - t, 2),
           held_MiB=held, build_peak_MiB=peak, residual_MiB=round(peak - held, 1))
print(json.dumps(out), flush=True)

if mode != "none":
    path = os.path.join(tempfile.mkdtemp(), "vs.npz")
    vs.save(path)
    del vs
    gc.collect()
    held0, _ = stats()
    reset()
    t = time.perf_counter()
    loaded = hd.vectors.VectorSpace.load(path)
    loaded.hds.numpy()
    held1, peak1 = stats()
    print(json.dumps(dict(phase="load", mode=mode, build_s=round(time.perf_counter() - t, 2),
                          held_MiB=round(held1 - held0 if held0 else held1, 1),
                          load_peak_MiB=round(peak1 - held0, 1) if held0 else peak1,
                          note="relative to allocator state before load")), flush=True)
    os.remove(path)
