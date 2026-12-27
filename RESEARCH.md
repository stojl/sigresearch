# Research notes: faster, more robust, more accurate signature kernels on the GPU

Literature search of 2026-12-27, read against the solver on `gpu-signature-kernel` (3a1dad0).
Ideas 1 and 4 were tested the same day, see *Results*; the rest is unmeasured on `sigkern`. Target is GPU float32; float64 is a reference only.

## Conclusion

No published method was found that clearly beats the current approach for accuracy. The closest work
propagates power series tile by tile, which `sigkern` already does. The open ground is float32
behaviour, memory, and long oscillatory paths.

## What the literature says

Unless marked *unchecked*, claims passed a three-vote check against their source. Benchmarks are the
authors' own; no independent replication was found.

- **Series methods.** Cass, Piatti and Pei [1] report about 5e-16 % error on short 2-D Brownian paths,
  against about 7e-6 % for finite differences at refinement 15. The accuracies imply float64. Low order
  is not enough: at length 200, order 2 gives 37.7 % against 0.155 % for finite differences.
- **PowerSig [2]** is the same tile map with solver memory linear in length. It names large increment
  products (rho) as a stability limit. Accuracy matches polysigkernel, the code for [1].
- **pySigLib** is the main baseline. PR #113 [3], merged 2026-12-18, rewrote its CUDA solver: 1.40x to
  4.99x faster forward and 1.40x to 9.16x backward in float32 than its previous version (RTX 4060
  Laptop). It also evaluates linear, scaled linear and RBF static kernels inside the solver for low
  dyadic order and small dimension.
- **Gradients.** pySigLib [4] differentiates the discrete solver in one backward grid pass, which is
  exact for the discretised kernel. It says adjoint-PDE gradients differ significantly for short paths
  or low dyadic order.
- **Memory.** KSig [5] keeps three anti-diagonals of the solution but stores the full static-kernel
  tensor. Its full-rank methods run out of memory near length 1000 on a 40 GB A100. sigkerax [6]
  computes static-kernel values diagonal by diagonal.
- **Truncated or approximate kernels** are a separate track, since they compute a different object.
  Random signature features [7] are linear in length and unbiased for the *truncated* kernel; average
  UEA accuracy was 0.740 against 0.756 for the full-rank kernel.
- **Log-PDE** [8] (*unchecked*) feeds log-signatures of longer intervals into a larger PDE system, for
  higher order in the partition size on rough paths. The discretisation is not proven to keep that
  rate, and the tests are 2-D only.
- **Instability in practice** (*unchecked*). Two application papers report trouble with the Goursat
  solver: overflow on un-normalised data [9], and Inf/NaN when path differences are large, worse with
  the linear static kernel than with RBF [10].

No verified float32 accuracy comparison between libraries was found; see *Results* for ours.

## Ideas to try

All four are our own inferences. 1 and 4 have since been tested, 2 and 3 have not.

1. **Local refinement.** Choose order and subdivision per region from the tail estimate each tile
   already computes. Today they are fixed over a whole pair, so one hard region re-solves everything.
   - Gain: speed, and float32 robustness on hard inputs.
   - Risk: uneven work is harder to schedule on a GPU.
   - Check first: how unevenly the tail estimate is spread over tiles on hard inputs. If it is nearly
     uniform, this is not worth building.
2. **Increment products inside the solver.** Removes the `4 * pairs * L1 * L2` byte array. Not new:
   sigkerax and pySigLib do versions of it.
   - Gain: longer paths fit.
   - Risk: cost grows with path dimension, and reversed and refined solves recompute the products.
3. **Gradients through the tile maps**, checkpointing tile edges.
   - Gain: a missing feature, with memory that can stay well below quadratic.
   - Risk: float32 accuracy of the backward pass is unknown. [4] does this for finite differences only.
4. **Series tiles combined with log-PDE.** Summarise many segments by their log-signature.
   - Gain: much shorter grids for oscillatory paths. The most novel of the four.
   - Risk: it approximates the piecewise-linear kernel, state grows with path dimension (2d+1 at
     degree 2), and we know of no series version of the coupled system.

## Results (2026-12-27, RTX 5080, scripts in `experiments/`)

**Idea 1, local refinement: not worth building.** `local_refinement.py`, length 256, d = 3, 13 inputs
including heavy tails, volatility bursts and single jumps.
- The tail is concentrated, but matched on true truncation error, one order per tile is only 1.5x
  cheaper than the best uniform order with perfect scheduling (at most 3.5x), and 1.13x with 128
  lanes in lockstep. This is a cost model with measured time per tile, not a GPU implementation.
- At tol 1e-6 roundoff is the limit: nearly all pairs go to `ds`, and a first-order model puts 23-84 %
  of tiles in need of it, so local `ds` would not help either. At 1e-4 that share is 0-10 %, untested.
- Side finding: a `tol` run takes 1.4-2.1x the time of the forward and reversed solves at its final
  order. A better first guess of the order could recover part of that more simply.

**Idea 4, series tiles for the degree-2 log-PDE: works, worth continuing.** `log_pde.py` (equations,
check against the tensor algebra), `log_pde.cu` (float32 prototype), `log_pde_speed.py`. Length 2048,
64 pairs, M segments per interval, median relative error against the full piecewise-linear kernel,
speedup over the full solve at order 4:

| input | M=8, d=3: 9x | M=16, d=3: 18x | M=8, d=8: 1.9x | M=16, d=8: 4.3x |
|---|---|---|---|---|
| Brownian, scale 1 | 5e-5 | 8e-5 | 1e-5 | 3e-5 |
| Brownian, scale 3 | 2e-2 | 5e-2 | 8e-3 | 2e-2 |
| fast loops, scale 1 | 2e-6 | 1e-5 | - | - |
| fast loops, scale 3 | 5e-3 | 4e-2 | 2e-3 | 3e-2 |

- Merging segments without areas is 80 to 25000 times less accurate at scale 1 and M=8.
- Limits: poor accuracy at large scale, cost grows with d, no exponent handling (overflows), no error
  estimate. Only synthetic paths, and only d = 3 and 8.
- These limits are for the prototype; the next entry removes the last two.

**Idea 4 as a solver: `sk.log_pde_kernel`** (`sigkern/logpde.py`, `sigkern/csrc/logpde.cu`). Adds exponents,
adaptive resolution, an error estimate and fallback to `sig_kernel`.
- Placing intervals by arc length (blended with 25 % uniform) is 5-20 times more accurate than even
  spacing on heavy tails, bursts and jumps, at equal cost. This is the local refinement that pays off:
  it is decided once per path, so it does not unbalance the GPU.
- Gaps between resolutions are not a safe error estimate. Fast small loops lose the same at every
  resolution, so all agree on a wrong value: with them in the data, 22 % of results accepted at tol 1e-3
  were wrong, with relative errors up to 20.
- The loss at level 3 of the signature is computable exactly from prefix sums. Adding it back cuts the
  error 2-4 times on most scale-1 inputs (it slightly hurts at scale 2 and up), and its norm closes the
  gap above. On inputs not used for tuning (OU, rough noise, chirps, multiscale, lead-lag): 5 of 7013
  accepted results above tol, the worst by 3.1 times.
- Speedup over `sig_kernel` at equal tol, scale 1 and d = 3: 7-15x at length 4096 (64 pairs) and 8-34x at
  16384 (4 pairs) when no pair falls back. Falling back costs about 30 ms at length 4096 even for one
  pair, which cuts it to 1.4-3x. d = 8: 0.9-2.8x and 2.6-10x.
- It does not help on Brownian paths at scale 2 (0.6-1.3x), where many or all pairs fall back. Smooth paths
  at scale 2 still gain 2.4-10x.

**Real data: `log_pde_kernel` only pays off for long paths at small scale.** `experiments/real_data.py`, six UEA
sets (worm motion, ECG, spectra, accelerometer, EEG), length 640 to 17984, d = 2 to 7, random pairs. s is
the median largest distance from the start; one factor per set, like a bandwidth. Speedup at tol 1e-2 / 1e-3
(measured before `sig_kernel` was made faster, so now smaller):

| set | length, d | s = 0.5 | s = 1 | s = 2 |
|---|---|---|---|---|
| EigenWorms | 17984, 6 | 7.1 / 1.3 | 0.6 / 0.7 | 0.6 / 0.7 |
| StandWalkJump | 2500, 4 | 4.4 / 3.1 | 1.3 / 0.8 | 0.7 / 0.8 |
| EthanolConcentration | 1751, 3 | 2.8 / 2.8 | 2.7 / 2.8 | 2.8 / 0.9 |
| Cricket | 1197, 6 | 1.2 / 1.2 | 0.6 / 0.6 | 0.9 / 0.9 |
| SelfRegulationSCP2 | 1152, 7 | 0.6 / 0.5 | 0.3 / 0.3 | 0.4 / 0.4 |
| AtrialFibrillation | 640, 2 | 0.7 / 0.6 | 0.6 / 0.6 | 0.8 / 0.9 |

- Merely standardised channels have s = 3 to 9, where nearly every pair falls back.
- The cause at s = 2 and up is the degree-2 approximation itself: on most sets few pairs are within 1e-2 even at 4
  segments per interval. At s = 1 part of it is the cautious estimate (Cricket at 1e-2: 88 % of pairs are
  good enough at 16 segments, 55 % are accepted at any resolution).
- Accuracy held: no result above tol was left unflagged, for either solver.
- `sig_kernel` did well: it settled pairs where float64 at order 20 on undivided tiles was wrong by a factor
  of 2 or more. References at large scale therefore need `dyadic=1`.

**Compressing one fixed path: plausible, not built.** The proposal is to reduce a fixed `y` once to a small
linear model (balanced truncation) and run every other path through it, at a cost linear in length.
`reduced_model.py` computes the smallest model size that could work, from the singular values of
`K(x*w, y)` over prefixes `x` and suffixes `w`. Median over 4 paths `y` of 256 segments, RMS error:

| input, scale 3 | size for 1 % | size for 0.1 % |
|---|---|---|
| Brownian, d = 3 / d = 8 | 11 / 15 | 20 / 37 |
| fast loops, d = 3 / d = 8 | 9 / 10 | 13 / 17 |

- These are lower bounds, fitted and scored on the same short synthetic paths.
- At scale 6 the RMS is dominated by the largest kernels: at size 30 the median relative error is still
  5-10 % (Brownian) and 8-20 % (loops).
- Time per pair at length 16384, d = 3, extrapolated from shorter runs: full grid 9 ms, idea 4 0.5-1 ms,
  size-30 model 0.12 ms in batches of 16384 but 1.7 ms in batches of 1024 (plain torch loop).
- The CPU prototype of the proposal reports 2-46 s of compression per path. That needs about 200 to 5000
  comparisons to break even with the full grid here, and several thousand or more against idea 4.
- Only worth it for one path against thousands. First step would be faster compression, e.g. building the
  model from GPU kernel values (Ho-Kalman, untested), scored on unseen paths.

**`sig_kernel` against pySigLib 4.3.0** (contains PR #113) on the same six sets, scales 1, 2 and 4, linear
kernel. `benchmarks/real_vs_pysiglib.py`; 64 pairs, but 16 for StandWalkJump and only 2 for EigenWorms.
- Both at order 8 in float32: ours is 1.8-2.0x faster, with a median error usually 10-1000x smaller
  (AtrialFibrillation at scale 4 is the exception, 9e-5 against 5e-5).
- Our `tol` mode against the fastest pySigLib setting that suffices on 99 % of pairs, chosen with hindsight
  (pySigLib has no error estimate; float64 allowed). Of 18 set and scale combinations:

| tol | ours faster, or no pySigLib setting suffices | pySigLib faster |
|---|---|---|
| 1e-2 | 7 (3.4-37x; none suffices in 2) | 11 (1.3-3.6x) |
| 1e-4 | 12 (1.5-21x; none suffices in 3) | 6 (1.4-2.4x, once 10x) |

- The wins come where pySigLib needs float64 or overflows: beyond 2^128 its float32 returns Inf, and at
  EigenWorms scale 4 (|K| up to 2^1226) its float64 fails on one of two pairs as well.
- Ours met `tol` on every pair with a reliable reference and flagged none.
- The weak side is easy input at tol 1e-2: finite differences at order 0-2 or series order 4 already suffice there,
  while `tol` mode always pays for a second, reversed solve.
- Not covered: gradients, non-linear static kernels, other GPUs.

**Gram matrices: `sk.sig_gram`**, with symmetry, bounded memory and overflow-free normalisation. Same comparison
with `--gram`: symmetric 12 x 12 to 24 x 24 matrices, all sets but EigenWorms, scales 1, 2 and 4.
- On these small sets of long series pySigLib's Gram function is 1.5-8x slower than its own pair function
  called on one triangle. The numbers below let it use the faster of the two.
- Both at order 8 in float32: ours is 1.8-2.0x faster (2.9-11x against its Gram function).
- `tol` mode against the best pySigLib setting with hindsight, 15 combinations:

| tol | ours faster, or no pySigLib setting suffices | pySigLib faster |
|---|---|---|
| 1e-2 | 6 (1.2-12x; none suffices in 2) | 9 (1.2-6.6x, once 13x) |
| 1e-4 | 12 (1.1-20x; none suffices in 4) | 3 (1.1-4.5x) |

- Every entry with a reliable reference met `tol`; none was flagged.
- Small `max_bytes` costs speed: 137 ms at 2 GiB, 295 ms at 128 MiB (64 paths of length 513), measured before the
  speedup below.

**Making the solver faster.** Against the previous version on the same sets: pairs 1.06-2.6x faster in `tol` mode,
Gram matrices 0.8-2.4x (often only 1.0-1.2x), except where it now solves entries it used to give up on (Cricket at
scale 2 and 4: 0.6-1.1x, but 3-11 of 64 pairs and 27-31 of 576 entries fewer unsolved). What helped:
- Latency, not arithmetic, limited a wavefront step. Requesting increment products and strip edges 4 steps early cut
  a step from about 2700-2900 to 1700 cycles at order 8. Results are bit-identical.
- Predicting the starting order from step sizes and path extents, and running forward and reversed solves at the
  same time. The predictor was fit on Cricket, AtrialFibrillation, SelfRegulationSCP2, EthanolConcentration and
  synthetic paths; the two sets not used, StandWalkJump and EigenWorms, gained 1.3-2.4x on pairs.
- A sharper truncation estimate (extrapolates to the first dropped term). `calibrate.py`: 23 misses, before 28.
- Double-single at order 16 is about 205 KB of code and apparently overflowed the instruction cache; running one copy
  of the edge code twice made it 1.5-2.2x faster, bit-identical.
- Heavy cancellation inside a tile is cured by dividing tiles, not by higher order: one pair is right to 7 digits
  at order 10 on halved tiles and wrong by orders of magnitude at order 16 on whole ones, both in double-single.

What did not:
- Several tiles per lane between barriers (2 x 1 to 4 x 4): no faster or slower.
- Accepting a single forward solve when its own estimates are far below `tol`, to save the reversed one: unsafe.
  With the truncation estimate at `tol`/10, errors still reached 16x `tol` at order 4 and far more at order 16.

## Suggested order (not yet decided)

1. Make easy input at loose `tol` cheaper with the same guarantee: a check that costs less than a second full solve.
2. Decide whether small-scale long paths matter enough to continue idea 4. Idea 1 is dropped.

## Open questions

- Time against true error of polysigkernel and PowerSig in float32, next to `sigkern` and pySigLib.
- Best float32 treatment of large rho: order, subdivision, rescaling, or another local basis.
- Whether the *untruncated* kernel has a low-rank or random-feature approximation with error control.

## Sources

1. Cass, Piatti, Pei: https://arxiv.org/abs/2502.08470
2. PowerSig: https://arxiv.org/abs/2502.20392
3. pySigLib PR #113: https://github.com/daniil-shmelev/pySigLib/pull/113
4. pySigLib paper (timings are v0.2.0, before PR #113): https://arxiv.org/abs/2509.10613
5. KSig guide: https://arxiv.org/abs/2501.07145
6. sigkerax: https://github.com/crispitagorico/sigkerax
7. Random Fourier Signature Features: https://arxiv.org/abs/2311.12214
8. Lemercier, Lyons, Salvi, log-PDE methods: https://arxiv.org/abs/2404.02926
9. GPU signature-kernel MMD library, FP64 only: https://arxiv.org/abs/2602.10182
10. Application on gridded latitude/longitude data: https://arxiv.org/abs/2510.19110
