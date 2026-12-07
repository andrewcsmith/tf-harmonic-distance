# VectorSpace efficiency assessment

Assessed 2026-12-06 against `master` at `00c569a`. Sections 1–4 describe the
library as it was then, with prototypes in `bench/`. The recommendations have
since been implemented in the working tree (uncommitted); the section
"Implementation results" directly below records what was built and measured.
Where the original assessment turned out to be wrong, it is marked in place.

## Implementation results

Measured on the same machine (RTX 4070, TensorFlow 2.21, float64) after the
changes. Test suite: 386 passed, 1 skipped (81 before).

### What was built

| Recommendation | Where | Status |
|---|---|---|
| 1. Vectorize `hd_aggregate_graph` | `tenney.py` | Done. Matches the old output to 5e-15. |
| 2. One gradient per iteration | `optimize.py` | Done. N updates cost N+1 evaluations, not 2N. |
| 3. Chunk the materialized loss | `vectors.py` | Done. Budget `materialized_loss_elements = 2**22`. |
| 4. Stop storing what tables determine | `vectors.py` | Done as a new `materialize="hds"` mode and table-based `"none"`; existing modes and the save format are unchanged. |
| 4b. Free GPU memory after building | `vectors.py` | Done. Construction runs on the host; each array is placed on the device once. |
| 5. Table-backed windowed evaluation | new `windowed.py`, `beam.py` | Done, exact, Cartesian and polar, with candidate-list reuse. |
| 6. Local-minimum pruning | — | Not built, as recommended. |

### `VectorSpace` results

| Measure | Before | After |
|---|---|---|
| Build, 15,625 chords (2-D server default) | 47 s | about 1.5 s |
| Build, 11.9 M chords (3-D), summaries | not measured (est. hours) | 1.7 s |
| GPU peak while building 11.9 M summaries | 638 MiB | 361.7 MiB (equal to what is held) |
| GPU held, 11.9 M chords, `"hds"` mode | — | 90.5 MiB (362 MiB as summaries) |
| Loss step peak, 1.95 M chords, 16 voices | 1,848 MiB | 145 MiB |
| Loss step, 11.9 M chords, 16 voices | out of memory | 428 MiB peak, 789 ms |
| `"none"` step, 15,625 chords | 10,150 ms | 2.4 ms |
| `"none"` step, 1.95 M / 11.9 M chords | not runnable in practice | 131 ms / 801 ms |
| `minimize()` iteration, 1.95 M summaries, GPU | 143 ms | 141 ms |

The last row did not improve: the single gradient halved the evaluations, but
the chunked loss costs about 139 ms per evaluation against 71 ms unchunked at
that size. The chunk budget was not tuned; raising it trades memory for speed.

Host RAM is higher during a build (the arrays exist in numpy first). The
`V×V` pair table is not stored by `VectorSpace`; a review found that building
it for 9,395 vectors peaked at 8.7 GiB, and it was removed (600 MiB after).

### Windowed evaluation at 6-D

`WindowedSpace` (`windowed.py`) stores only per-ratio tables (about 0.1 MiB
for 125 ratios) and gives the exact loss, gradient and winner over the 3.8
trillion chords of the 6-D space. It keeps, per voice, the short list of
chords that can win anywhere within a small radius of the current pitches
(`reuse_lists=True`, default); while a voice stays inside its radius the loss
is plain TensorFlow arithmetic over that list with no Python hand-off.

One `Minimizer` step, `prime_limits=[19,6,2,1]`, `hd_limit=9.0`, D=6,
`c = 0.005`, CPU, mean / worst in ms:

| Mode, voices | Steady step | Steps that rebuild a list | First step after a jump |
|---|---|---|---|
| Cartesian, 1 | 0.75 / 3.4 | 3.0 / 3.4 | 5.1 / 6.1 |
| Cartesian, 16 | 0.91 / 8.2 | 3.4 / 8.2 | 14.1 / 15.5 |
| Polar, 1 | 0.77 / 6.9 | 5.6 / 6.9 | 9.0 / 10.5 |
| Polar, 16 | 1.12 / 25.7 | 7.2 / 25.7 | 33.6 / 36.0 |

Without list reuse the 16-voice steady step is 4.6 ms (Cartesian) and 1.3 ms
(polar, which already had a host-side cache). About 4–5% of 16-voice steps
rebuild at least one list at this step length (4e-5); lists hold 1–9 chords.

Against the target of every 6-D step under 10 ms:

- **Met** for steady descent in all four cases on average, and in the worst
  case for everything except polar with 16 voices.
- **Not met** for the first step after a jump with 16 voices (14 ms Cartesian,
  34 ms polar), nor for the worst polar 16-voice rebuild step (about 26 ms).
  Both are the exact host search, which is single-threaded numpy.

Other findings:

- **The fixed-shape GPU search (`beam.py`) helps in one case only.** It is
  exact for every result it certifies, and certifies about 100% of Cartesian
  queries in about 3 ms. Integrated (`builder="beam"`), it brings the
  Cartesian 16-voice first step to about 12 ms, but steady steps get slower
  (2.7 ms against 0.9 ms on CPU) because the optimizer then runs with a GPU
  present. In polar it certifies only 10–25% of cold queries and makes cold
  starts slower (about 73 ms). `builder="auto"` therefore uses the host
  search; the beam stays available as an option. First use costs about 13 s
  of XLA compilation per batch size.
- **The GPU is slower than the CPU for the list arithmetic** (about 3 ms
  against 1 ms for 16 voices), so with a GPU present the lists should be
  pinned with `device="/CPU:0"`.
- **Exactness:** every comparison of the list path against the plain exact
  search matched to 1e-12 (D=2, 3 against brute force paths; D=6 along
  descents with jumps). Exhaustive brute force is impossible at D=6.
- **Remaining route to under 10 ms cold:** the 16 voices are independent, so
  a compiled, multi-core host search (numba or a small extension) should
  bring a cold step to roughly the single-voice time. Not built; it adds a
  dependency or a build step.
- `closest_from_log` on a `WindowedSpace` returns the loss winner, not the
  nearest chord by pitch as `VectorSpace` does.

Two code reviews were run. The first found 19 issues (among them the polar
search raising on points exactly on a chord, and last-bit drift of pitch
distances that moved voices off exact ratios). The second, covering the list
reuse and `beam.py`, found no exactness defect in the windowed loss against
brute force in 2-D and 3-D, and 13 issues at the edges (an empty-batch crash
in the chunked loss, a NaN pitch in a masked-out voice stalling `minimize()`,
an XLA fallback that could not fire). All were fixed. A direct test of the
`beam.py` certificate ran 36,864 rows in 2-D and 3-D with small caps: 27,669
certified, none wrongly. Not checked against brute force: anything at 4-D or
above, and `minimize()` running while another thread calls its setters.

## Headline findings

1. **One function dominates every cost in the library.** `tenney.hd_aggregate_graph`
   uses `tf.map_fn`, i.e. one loop iteration per chord (~1 ms per row). A
   vectorized drop-in gives the same values to 1e-14 and is ~3,400× faster.
   It currently makes construction of the 15,625-chord server space take 47 s
   (1.5 s with the fix), and makes `materialize="none"` take **10 seconds per
   loss evaluation** (2.4 ms with the fix).
2. **What limits GPU RAM is not the stored space but the loss evaluation.** The
   materialized loss builds `[N, batch, D]` temporaries: about 2.4 × N·B·D·8
   bytes on top of what is stored. The default 3-D space (11.9 M chords) builds
   fine in both `"full"` (2.0 GiB) and `"summaries"` (0.36 GiB) but then runs
   out of memory on the first loss step with 16 voices. Only `"none"` runs.
3. **The whole permutation space is redundant.** `perms`, `pds` and `hds` over
   `V**D` chords are all determined by two tables over the `V` base vectors (a
   length-`V` pitch table and a `V×V` pairwise-hd table, 0.4 MiB for the
   default space).
4. **The loss can be evaluated exactly without scanning the space.** A chord
   can only win if each voice passes a 1-D test. Using that, an exact loss
   over the default 4-D space (2.7 billion chords, 100 GiB as summaries)
   evaluates ~3,000 chords per query from 0.4 MiB of tables. Verified
   identical to brute force (same winner, loss within 1e-13) wherever brute
   force is feasible. This is a numpy prototype, not yet a TF implementation.
5. **Pruning non-minima at `c = 0.0001` saves nothing in practice.** It is
   safe (no false minima appeared, the surface did not change), but at that
   threshold 100% of chords survive in every 2-D and 3-D space tested. Even
   at `c = 0.01`, 70% of 2-D chords and 98% of 3-D chords are still their own
   local minimum.

Recommended order of work is at the end.

## Setup and caveats

- GPU: RTX 4070, 12 GiB (about 8.7 GiB free during these runs). TensorFlow 2.21.
- At assessment time the repo's `.venv` referred to in `CLAUDE.md` did not
  exist (it has since been recreated with TensorFlow 2.21, numpy and pytest,
  and `bench/run.sh` now uses it). The original benchmarks used the sibling `../harmonic_distance_osc/.venv`. In that venv
  TensorFlow silently falls back to CPU unless the pip-bundled CUDA libraries
  are put on `LD_LIBRARY_PATH`; `bench/run.sh` does this. The server's own
  `run.sh`/`load.sh` do not, so it may be running on CPU — worth checking.
- That venv has no pytest, so the test suite was not run. Nothing in
  `harmonic_distance/` was modified.
- All timings use batch 16 (the server's `max_batch_size`), `c = 0.005`,
  float64, on GPU unless stated. "Step" means one loss + gradient evaluation.
- Memory figures are TensorFlow's own allocator statistics
  (`tf.config.experimental.get_memory_info`): bytes in use, not `nvidia-smi`.
- Rows marked *patched* monkeypatch `hd_aggregate_graph` with the vectorized
  version, because the existing modes cannot otherwise be measured at scale
  (the 11.9 M-chord space would take hours to build).

Spaces used (`hd_limit = 9`, `pd_bounds = (0, 4)`):

| Label | `prime_limits` | V | N at D=2 | N at D=3 | N at D=4 |
|---|---|---|---|---|---|
| server default | 19,6,2,1 | 125 | 15,625 | 1.95 M | 244 M |
| library default | 5,5,3,3,2,1 | 228 | 51,984 | 11.9 M | 2.7 B |
| small | 4,3,2,1 | 118 | 13,924 | 1.64 M | 194 M |

## 1. Memory: what is held versus what is needed

### What each mode stores

Per chord, in float64: `perms` is `D × n_primes × 8` bytes, `pds` is `D × 8`,
`hds` is `8`. For the library default at D=3 that is 1,628 + 271 + 90 MiB.

Measured (patched build):

| Space | Mode | Held | Peak while building | Peak during one step | Step time |
|---|---|---|---|---|---|
| server default, D=2 | full | 2.1 MiB | 8.4 MiB | 13.8 MiB | 1.0 ms |
| | summaries | 0.5 MiB | 3.2 MiB | 12.5 MiB | 1.0 ms |
| | none | 0 | 0.6 MiB | 6.5 MiB | 2.4 ms |
| library default, D=2 | full | 9.2 MiB | 40 MiB | 45 MiB | 1.9 ms |
| | summaries | 1.2 MiB | 17 MiB | 39 MiB | 1.9 ms |
| | none | 0 | 17 MiB | 32 MiB | 5.4 ms |
| server default, D=3 | full | 316 MiB | 517 MiB | 2,085 MiB | 72 ms |
| | summaries | 79 MiB | 138 MiB | 1,848 MiB | 72 ms |
| | none | 0 | 0.6 MiB | 148 MiB | 205 ms |
| library default, D=3 | full | 2,048 MiB | 3,704 MiB | **out of memory** | — |
| | summaries | 362 MiB | 638 MiB | **out of memory** | — |
| | none | 0 | 17 MiB | 527 MiB | 1,266 ms |

### Findings

**`perms` is pure overhead.** It is 4.5× the size of `pds + hds` at D=3 with
six primes, it is never read by the loss, and `perms_at()` already recovers any
row from its index. `"full"` and `"summaries"` have identical step times. The
only reader is `closest_from_log`, which in `"summaries"` mode already uses
`perms_at`. If `perms` is kept at all, exponents fit in `int8` (8× smaller).

**Building peaks at about 1.8× the final size.** *(Correction: the cause
given here was wrong. The peak came from per-chunk slice assignments and
intermediates on the GPU, not from the zeros initialisation. Building on the
host removed it; see "Implementation results".)* Both materializers create
each variable as `tf.Variable(tf.zeros([...]))`, so the zeros tensor and the
variable coexist briefly. That is consistent with the measured peaks (638 vs
362 MiB, 3,704 vs 2,048 MiB), though I did not isolate it. The per-chunk
intermediates are small by comparison; the existing chunking does its job.

**The loss step is the real memory problem.** `_materialized_loss` computes
`pds[:, None] - log_pitches`, a `[N, B, D]` tensor, then squares and divides
it, and autodiff retains these for the backward pass. Measured working memory
is 2.3–2.5 × N·B·D·8 bytes: 1.4 GiB for 1.6 M chords, 1.8 GiB for 1.95 M, and
a projected ~10 GiB for 11.9 M, which is why that space fails. This scales
with batch size, so 16 voices cost 16× one voice. Stored size is 20× smaller
than this working set at D=3.

**`pds` need not be stored.** Without the polar transform, `pds[k, d]` is just
the pitch of the d-th vector of chord k, so the squared distance is a sum of
per-axis terms that broadcast from `[V, B]` arrays. With the polar transform
it is a cheap function of the same per-axis values. Storing only `hds` cuts
the cache from `(D+1)` columns to one.

**`hds` need not be stored either.** For a chord of vectors v₁…v_D with the
implicit 1/1 root:

    hd_aggregate = ( Σ_d hd(v_d) + Σ_{d<e} hd(v_d − v_e) ) / D

so a `V×V` table `T[i, j] = hd(v_i − v_j)` reproduces every aggregate hd by
lookup. Checked against `hd_aggregate_graph` to 7e-15 (`bench/check_fast.py`).

Measured for the library default at D=3 (11.9 M chords), prototype in
`bench/fast.py`:

| What is stored | Held | Peak during one step | Step time |
|---|---|---|---|
| `"full"` | 2,048 MiB | out of memory | — |
| `"summaries"` | 362 MiB | out of memory | — |
| dense `hds` only, float64 | 128 MiB | 1,711 MiB | 775 ms |
| dense `hds` only, float32 | 64 MiB | 1,775 MiB | 785 ms |
| tables only (`V×V`) | 0.4 MiB | 1,638 MiB | 804 ms |
| `"none"` (patched) | 0 | 527 MiB | 1,266 ms |

Storing `hds` as float32 changes loss values by up to 1.3e-5 and gradients by
under 1e-10 (the positions of minima come from the pitch table, which stays
float64).

The prototype is not faster than `"summaries"` where both run (104 vs 61 ms
at 1.6 M chords): it processes one first-axis slab at a time and I did not
tune it. Its value is that it runs at all at 11.9 M chords, and that
rebuilding `hds` from the table every step costs almost nothing over storing
it (804 vs 775 ms). Section 4 supersedes it for speed.

## 2. Cost of not materializing

### As the code stands

`"none"` is unusable: 10,150 ms per step on the 15,625-chord server space,
against 1.0 ms materialized. Nearly all of that is `tf.map_fn` inside
`hd_aggregate_graph`, called once per chunk per step. The same function costs
47 s at construction for that space in `"full"`/`"summaries"`, and is also
called over the whole prime grid in `get_vectors` (about 30 s for the library
default's 88,935 grid points, before any chords are built).

### With `hd_aggregate_graph` vectorized

`bench/fast.py: hd_aggregate_vectorized` replaces the `map_fn`, `pow` and
`log` with one `einsum` over exponents weighted by log₂(prime). On the 59,319
chords of the `[3,2,1]` 3-D space: 57.2 s → 0.017 s on CPU, max difference
7e-15.

With that one change, `"none"` costs 2.4–2.9× a materialized step:

| Space | summaries | none (patched) | Ratio |
|---|---|---|---|
| server default, D=2 (15,625) | 1.0 ms | 2.4 ms | 2.4× |
| library default, D=2 (51,984) | 1.9 ms | 5.4 ms | 2.8× |
| small, D=3 (1.64 M) | 61 ms | 170 ms | 2.8× |
| server default, D=3 (1.95 M) | 72 ms | 205 ms | 2.9× |
| library default, D=3 (11.9 M) | out of memory | 1,266 ms | — |

`"none"` also uses 4–12× less working memory, because it already processes
candidates in chunks of `batch_size` and uses an analytic gradient. Its
remaining overhead is rebuilding exponent rows by `gather` and re-deriving
pitch and hd from them every step; the table lookup in section 1 removes that.
Its trace time grows with chunk count (33 s for 181 chunks) because the Python
loop over chunks is unrolled into the graph.

### Two further costs in the optimizer loop

**Each iteration evaluates the loss and gradient twice.** `minimize()` calls
`stopping_op()` and then `opt_minimize()`, each with its own gradient tape.
Measured per-iteration time is 2–3× one evaluation:

| | `minimize()` per iteration | One loss + gradient |
|---|---|---|
| server default D=2, GPU | 1.87 ms | 0.59 ms |
| library default D=2, GPU | 3.64 ms | 1.33 ms |
| server default D=3, GPU | 143 ms | 71 ms |
| server default D=2, CPU | 9.5 ms | 5.3 ms |
| library default D=2, CPU | 23.5 ms | 12.4 ms |

Computing the gradient once and using it for both the stopping test and the
update would roughly halve iteration time in every mode.

**Autodiff through the min is avoidable.** The gradient is just
`2 · 2^h* · (x − p*) / c` for the winning candidate, which `_batched_loss`
already uses. Applying the same to the materialized path is 2.2–2.7× faster on
CPU (5.3 → 2.4 ms, 12.4 → 4.6 ms) and matches autodiff to 1e-12. On GPU my
version was slower, not faster (0.95 vs 0.59 ms at 15,625 chords, 150 vs 71 ms
at 1.95 M), so this is a CPU-only win as prototyped. I did not find out why;
the `argmin` it needs in place of `reduce_min` is the likely cause.

## 3. Pruning chords that are never local minima

### The criterion

A candidate j is a local minimum of the surface at curve c exactly when no
other candidate undercuts it at its own pitch: `loss(p_j) ≥ h_j`. Candidate k
undercuts j when `2^h_k · |p_j − p_k|² / c + h_k < h_j`, which only gets easier
as c grows. So the minima at any `c ≥ c_min` are a subset of the minima at
`c_min`, and keeping the minima at `c_min` keeps every minimum for all larger c.

Two things are not guaranteed by that argument, so I tested them
(`bench/prune.py`):

- A dropped candidate could have been the only thing preventing a kept one
  from being a minimum, creating a **false minimum**.
- A dropped candidate can still be the lowest surface somewhere away from its
  own pitch, so dropping it could **change the surface**.

Neither happened. Across every space and every c from 1e-4 to 0.03, the pruned
space had exactly the full space's set of minima (0 spurious, 0 missing), and
at 20,000 random points the pruned and full surfaces were identical except in
one case (a 1-D space pruned at `c_min = 0.001`, evaluated at that same c:
0.01% of points differed).

### How much it removes

Fraction of candidates that are local minima, by c:

| Space | N | c=1e-4 | c=1e-3 | c=0.005 | c=0.01 | c=0.03 |
|---|---|---|---|---|---|---|
| server default, 1-D | 125 | 100% | 94% | 58% | 39% | 17% |
| library default, 1-D | 228 | 100% | 90% | 37% | 21% | 11% |
| server default, 1-D, `hd_limit` 12 | 240 | 98% | 74% | 34% | 23% | 9% |
| server default, 1-D, `hd_limit` 20 | 572 | 88% | 48% | 16% | 10% | 4% |
| library default, 1-D, `hd_limit` 12 | 721 | 94% | 46% | 12% | 7% | 3% |
| server default, 2-D | 15,625 | 100% | 99.2% | 87% | 70% | 28% |
| server default, 2-D, polar | 15,625 | 100% | 98.0% | 81% | 59% | 20% |
| `[3,2,1]`, 3-D | 59,319 | 100% | 99.96% | 99.2% | 97.8% | 88% |

At the suggested `c_min = 0.0001`, nothing is removed from any chord space at
`hd_limit = 9`. Pruning only bites in 1-D with generous `hd_limit`, where the
space is tiny anyway.

The reason is the `2^h` factor. Chords have aggregate hd up to ~18, so their
wells are up to 2¹⁸ times steeper than the unison's. A well that steep is
almost never undercut at its own centre, however small its catchment.

### Those minima exist but occupy almost no area

Share of random points (two octaves per axis) whose winning chord has
aggregate hd above H, at `c = 0.005` (`bench/area.py`):

| Space | hd > 10 | hd > 12 | hd > 14 | hd > 16 | Chords with hd > 12 |
|---|---|---|---|---|---|
| server default, 2-D | 3.2% | 0.41% | 0.04% | 0.01% | 39% |
| server default, 2-D, polar | 2.7% | 0.46% | 0.06% | <0.01% | 39% |
| library default, 2-D | 10.7% | 2.8% | 0.46% | 0.04% | 60% |

Only 7–10% of chords win anywhere among 20,000 random points. So a cut on
**aggregate** hd would remove far more than the local-minimum test: dropping
server-default chords above 12 removes 39% of the space and alters 0.4% of the
plane. Unlike the local-minimum test, this does remove real minima, so it is a
musical decision rather than a free optimization. Note that `hd_limit`
currently applies per vector, which is why chord hd reaches twice the limit.

### Cost of a pruned space

A pruned space loses the implicit cartesian ordering, so it must store an
index per surviving chord for `perms_at`, and it can no longer drop `pds` in
favour of the per-axis table. Finding the minima is a loss evaluation at every
candidate, O(N²): 2 s for 15,625 chords, 15 s for 59,319, impractical beyond a
few million without the windowing below.

**Verdict:** safe, but not worth building as specified. Section 4 gets a far
larger reduction with no change to the surface at all.

## 4. Evaluating only the chords that can win

### The idea

For any upper bound `U ≥ loss(x)`, chord k can win at x only if
`2^h_k · |x − p_k|² / c + h_k ≤ U`. Two facts make this testable one voice at a
time:

- The aggregate hd of a chord is at least the hd of each of its voices
  (triangle inequality: `hd(v_d − v_e) + hd(v_e) ≥ hd(v_d)`).
- The chord's squared distance is at least each voice's squared distance.

So a chord can only win if, for every voice d, the vector on that axis passes
the ordinary **1-D** scaled-distance test against that voice's pitch:

    2^hd(v) · (x_d − pd(v))² / c + hd(v)  ≤  U

The procedure (`bench/window.py`): take the best three vectors per axis by
that 1-D score and evaluate those 3^D chords to get a real `U`; keep per axis
only the vectors passing the test; score the product of those short lists with
the `V×V` table. A branch-and-bound variant grows chords one voice at a time
and discards partial chords whose lower bound already exceeds `U`. Both are
exact: nothing outside the window can beat `U`.

### Results

Chords evaluated per query at `c = 0.005`, random points over two octaves.
Where brute force is feasible the winner matched in every query and the loss
agreed to 1e-13.

| Space | N | Mean evaluated | Worst | Fraction of N | numpy time per query | Checked |
|---|---|---|---|---|---|---|
| server default, D=2 | 15,625 | 17 | 73 | 1.1e-3 | 0.12 ms | 2,000 points |
| library default, D=2 | 51,984 | 25 | 165 | 4.8e-4 | 0.12 ms | 2,000 points |
| server default, D=3 | 1.95 M | 308 | 522 | 1.6e-4 | 0.34 ms | 300 points |
| library default, D=3 | 11.9 M | 434 | 1,915 | 3.7e-5 | 0.35 ms | not feasible |
| library default, D=3, `hd_limit` 12 | 375 M | 11,436 | 168,885 | 3.1e-5 | 0.37 ms | not feasible |
| library default, D=4 | 2.7 B | 3,032 | 26,464 | 1.1e-6 | 0.58 ms | not feasible |

(D=2 rows and the `hd_limit` 12 row use the plain product window; the other
D≥3 rows use branch-and-bound. Without it, D=4 evaluates 4 M chords per query.)

Results barely move with c between 0.001 and 0.05. Storage is the tables
only: 0.12 MiB for the server default, 0.4 MiB for the library default, 4 MiB
at `hd_limit` 12 — against 362 MiB, 11 GiB and 100 GiB of summaries for the
last three rows.

Times are single-threaded numpy, one query at a time, so 16 voices would be
about 16× these figures. For comparison, the existing materialized step for
16 voices is 72 ms on GPU at 1.95 M chords; the window would be about 5 ms on
one CPU core.

### Polar spaces

The transform is not separable per voice, so the 1-D test must be loosened.
Since the rescaling factor lies in [1/√D, 1] and pitches are non-negative, a
candidate within distance ρ of the transformed query must satisfy
`x_d − ρ ≤ p_d ≤ √D · (x_d + ρ)` on each axis (`bench/window_polar.py`). This
is still exact (0 mismatches against brute force) but much looser:

| Space (polar) | N | Mean evaluated | Fraction of N | numpy time per query |
|---|---|---|---|---|
| 19,6,2,2,1 (`twodim.vs`), D=2 | 33,856 | 356 | 1.1e-2 | 0.32 ms |
| server default, D=3 | 1.95 M | 17,899 | 9.2e-3 | 3.0 ms |
| library default, D=3 | 11.9 M | 124,967 | 1.1e-2 | 21 ms |

That is still a 100× reduction and needs no stored space, but the bound is
crude; using the fact that the transformed magnitude equals the largest
coordinate should tighten it considerably. Not attempted.

### What is not done

- It is numpy, not TensorFlow. A port needs dynamic-shape gathers inside
  `tf.function` and a per-voice loop, since each voice has its own window. I
  have not shown that a GPU version beats the CPU one; with a few hundred
  candidates per query, CPU may be the right place for it.
- The gradient is analytic (winner only), as `_batched_loss` already does.
- `closest_from_log` uses a different metric (L1 to nearest pitch) and would
  need its own, simpler, window.
- Worst cases are 10–60× the mean. They occur where no simple chord is near.

## Recommendations, in order

1. **Vectorize `hd_aggregate_graph`.** One function, drop-in, covered by
   existing tests. Removes 97% of construction time and makes `"none"` usable
   (10 s → 2.4 ms per step). Everything else is secondary to this.
2. **Evaluate the gradient once per iteration** in `minimize()`, reusing it
   for the stopping test and the update. Roughly halves iteration time in
   every mode. (The analytic winner gradient helped only on CPU; measure
   before adopting it on GPU.)
3. **Chunk the materialized loss over candidates**, as `"none"` already does.
   Without this, stored size is irrelevant: the 3-D default space cannot take
   one step on a 12 GiB card.
4. **Stop storing what the tables determine.** Drop `perms` (or make it
   `int8`), derive `pds` from the per-axis pitch table, and optionally store
   `hds` as float32: 2,048 → 64 MiB for the 3-D default. Avoid the
   zeros-then-variable double allocation while building.
5. **Add a table-backed windowed mode** (section 4). This is the only option
   that reaches D=4 or larger `hd_limit`, and it makes `save`/`load` of
   summaries unnecessary since nothing large is stored. Tighten the polar
   bound first, since the server runs polar.
6. **Do not build local-minimum pruning.** If a smaller space is wanted, a
   limit on aggregate chord hd is the effective lever, with the understanding
   that it removes real (if tiny) minima.

## Reproducing

Everything is in `bench/`; `./run.sh <script> <args>` wraps the venv and CUDA
path.

| File | What it does |
|---|---|
| `fast.py` | Vectorized hd, the `V×V` tables, and the table-based dense loss |
| `check_fast.py` | Verifies `fast.py` against the library (CPU; slow because it times `map_fn`) |
| `bench_modes.py` | Memory and step time of the existing modes (`HD_VEC=1` applies the patch) |
| `bench_fast.py` | Same measurements for the table-based dense loss |
| `run_all.sh` → `results.jsonl` | The full matrix behind the tables in sections 1 and 2 |
| `bench_minimizer.py` | `minimize()` per-iteration cost and analytic-gradient timing |
| `prune.py` | Local-minimum pruning study (section 3) |
| `area.py` | Share of the surface won by high-hd chords |
| `window.py`, `window_polar.py` | Exact windowed loss, with brute-force check (`check`) and branch-and-bound (`bb`) |
