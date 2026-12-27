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
```

The Goursat PDE is solved tile by tile with truncated power series on the tile edges; the scheme and
the GPU scheduling are described at the top of `sigkern/csrc/goursat.cu`.

Two precision levels, neither using float64 hardware in the solver:

- `comp` (default): float32 with compensated updates, for nearly the cost of plain float32.
- `ds`: increment products and solve in double-single (two float32, about 48 bits), several times slower.

In `tol` mode each pair is also solved with both paths reversed, at another order and with slightly
perturbed rounding. The exact kernel is unchanged, so the gap estimates the error. Pairs that miss
`tol` in `comp` are re-solved in `ds`. The estimate is statistical, not a bound, and it does not cover
uncertainty in the input paths: they are taken as exact float32 values.

Not implemented: gradients, static kernels other than linear, Gram-matrix helper. The increment
products take `4 * pairs * L1 * L2` bytes.

- `benchmarks/speed.py`: time against true error, compared with pySigLib (`pip install "pysiglib[cuda]"`).
- `benchmarks/calibrate.py`: how often the error estimate is wrong.
