# sigkern

Float32 GPU solver for the signature kernel of piecewise-linear paths.

```bash
make -j            # needs nvcc; builds for the local GPU
python -m pytest tests
```
```python
import sigkern as sk
r = sk.sig_kernel(x, y, tol=1e-4)   # x: (pairs, L1, d), y: (pairs, L2, d), CUDA float32
r.value, r.log_abs, r.error         # check r.error: unresolved pairs have error > tol
r = sk.sig_kernel(x, y, order=8)    # one fixed-order solve: faster, weaker error estimate
r = sk.sig_gram(x, y, tol=1e-4)     # Gram matrix, x: (n, L1, d), y: (m, L2, d); omit y for x against itself
r = sk.sig_gram(x, tol=1e-4, normalize=True)   # K(x,y) / sqrt(K(x,x) K(y,y)), finite even if K overflows
```

The Goursat PDE is solved tile by tile with truncated power series on the tile edges; the scheme and
the GPU scheduling are described at the top of `sigkern/csrc/goursat.cu`.

Two precision levels, neither using float64 hardware in the solver:

- `comp` (default): float32 with compensated updates, for nearly the cost of plain float32.
- `ds`: increment products and solve in double-single (two float32, about 48 bits), several times slower.

In `tol` mode each pair is also solved with both paths reversed, at another order and with slightly
perturbed rounding. The exact kernel is unchanged, so the gap estimates the error. Pairs that miss
`tol` in `comp` are re-solved in `ds`, if needed on subdivided tiles. The estimate is statistical, not a bound, and it does not cover
uncertainty in the input paths: they are taken as exact float32 values.

For long paths (thousands of points) and `tol` of 1e-2 to 1e-4 there is a faster approximate solver:

```python
r = sk.log_pde_kernel(x, y, tol=1e-3)   # r.value, r.log_abs, r.error; r.intervals is 0 where the full solver ran
```
It keeps only the increment and Levy area of each interval of many segments (degree-2 log-PDE, see
`sigkern/logpde.py`), doubles the number of intervals until its error estimate meets `tol`, and hands
the remaining pairs to `sig_kernel`. Before `sig_kernel` was last made faster (not remeasured since), it was typically 7-20 times faster on moderate paths of length 4096 to 16384
in 3 dimensions, and up to 1.7 times slower where most pairs need the full solver: paths with large movements,
or higher dimensions at tight `tol`. On real data
it paid off only for long paths scaled so that they stay within a distance of about 0.5 to 1 of their start; see
`RESEARCH.md`. This error estimate is statistical too; motion that is fast compared
with the intervals, such as many small loops, is the hardest case for it. Dimensions above 8 always use
the full solver.

Not implemented: gradients, static kernels other than linear. The increment products take
`4 * pairs * L1 * L2` bytes; `sig_gram` splits its pairs to stay below `max_bytes`, `sig_kernel` does not.

- `benchmarks/speed.py`: time against true error, compared with pySigLib (`pip install "pysiglib[cuda]"`).
- `benchmarks/calibrate.py`: how often the error estimate is wrong.
- `benchmarks/real_vs_pysiglib.py`: comparison on real series, for pairs and (`--gram`) Gram matrices.
- `benchmarks/speed_logpde.py`, `benchmarks/calibrate_logpde.py`: the same for `log_pde_kernel`.
