"""Time against true error on long paths: log-PDE solver, full sigkern solve, pySigLib. Run alone on the GPU.
usage: speed_logpde.py [pairs] [length] [inputs, comma-separated]"""
import os, sys, time, torch, pysiglib as ps
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R, os.path.join(R, "experiments")]
import sigkern as sk
from log_pde import paths as p1, D
from local_refinement import paths as p2
def ms(f):
    ts = []
    for _ in range(4): torch.cuda.synchronize(); t = time.perf_counter(); r = f(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return sorted(ts[1:])[1] * 1e3, r
B, L = (int(v) for v in (sys.argv[1:3] or (32, 4096)))
only = sys.argv[3].split(",") if len(sys.argv) > 3 else None
print(f"{B} pairs of length {L}; speedup against sig_kernel at the same tol")
for kind, d, s in (("bm", 3, .5), ("bm", 3, 1.), ("bm", 3, 2.), ("bm", 8, 1.), ("smooth", 3, 2.), ("loops", 3, 1.), ("student", 3, 1.), ("burst", 3, 1.), ("jump", 3, 1.)):
    if only and kind not in only: continue
    g = torch.Generator(D).manual_seed(0); f = p1 if kind in ("bm", "smooth", "loops") else p2
    x, y = (torch.nn.functional.pad(f(kind, B, L, d, s, g).cumsum(1), (0, 0, 1, 0)).float() for _ in "ab")
    ref = sk.sig_kernel(x.double(), y.double(), order=20)
    err = lambda r: ((torch.ldexp(r.mantissa, r.exponent - ref.exponent) if hasattr(r, "mantissa") else torch.ldexp(r.double(), -ref.exponent)) / ref.mantissa - 1).abs()
    print(f"{kind} d={d} s={s:g}")
    t, r = ms(lambda: ps.sig_kernel(x, y, dyadic_order=0)); print(f"  pysiglib FD 0        {t:8.2f} ms          max err {err(r).max():.0e}", flush=True)
    for tol in (1e-2, 1e-3, 1e-4):
        t0, r0 = ms(lambda: sk.sig_kernel(x, y, tol=tol)); t, r = ms(lambda: sk.log_pde_kernel(x, y, tol)); e = err(r); used = r.intervals
        print(f"  tol {tol:.0e}  full {t0:8.2f} ms   log-PDE {t:8.2f} ms  {t0/t:5.1f}x   max err {e.max():.0e}  over tol {int((e > tol).sum()):2d}  sent to full {(used == 0).double().mean():4.0%}  intervals {int(used[used > 0].median()) if (used > 0).any() else 0}", flush=True)
