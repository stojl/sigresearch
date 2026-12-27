"""Time against error for the degree-2 log-PDE prototype, chords on a coarser grid, and the full solve.
Float32 on the GPU; the reference is float64 on the full grid. Times include coarsening. Run alone on the GPU."""
import ctypes, os, subprocess, sys, time
import torch
from log_pde import D, logsig2, paths, sk
HERE = os.path.dirname(os.path.abspath(__file__)); BUILD = os.path.join(os.path.dirname(HERE), "build")
VARIANTS = [(o, d) for d in (3, 8) for o in (4, 6, 8)]


def build():
    ps = []
    for o, d in VARIANTS:
        so = f"{BUILD}/logpde_{o}_{d}.so"; src = f"{HERE}/log_pde.cu"
        if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
            ps.append(subprocess.Popen(["nvcc", "-std=c++20", "-O3", "-arch=native", "-shared", "-Xcompiler", "-fPIC", f"-DORD={o}", f"-DDIM={d}", src, "-o", so]))
    assert not any(p.wait() for p in ps)
    return {(o, d): getattr(ctypes.CDLL(f"{BUILD}/logpde_{o}_{d}.so"), f"logpde_{o}_{d}") for o, d in VARIANTS}


def deg2(fn, x, y, M, order, lanes=64):
    a, A = logsig2(x, M); v, V = logsig2(y, M)
    B, R, d = a.shape; C = v.shape[1]
    front = torch.empty(B, C, (order + 1) * (1 + d), device=D); prog = torch.zeros(B * (-(-R // lanes)), dtype=torch.int32, device=D)
    out = torch.empty(B, device=D); p = lambda t: ctypes.c_void_p(t.contiguous().data_ptr())
    a, A, v, V = (t.contiguous() for t in (a, A, v, V))
    err = fn(p(a), p(A), p(v), p(V), B, R, C, lanes, p(front), p(prog), p(out))
    if err: raise RuntimeError(err)
    return out


def ms(f):
    ts = []
    for _ in range(6): torch.cuda.synchronize(); t = time.perf_counter(); r = f(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return sorted(ts[1:])[2] * 1e3, r


if __name__ == "__main__":
    lib = build(); B, L = 64, 2048
    for kind, d, s in (("bm", 3, 1.), ("bm", 3, 3.), ("bm", 8, 1.), ("bm", 8, 3.), ("smooth", 3, 3.), ("loops", 3, 1.), ("loops", 3, 3.), ("loops", 8, 3.)):
        gen = torch.Generator(D).manual_seed(0); xd, yd = paths(kind, B, L, d, s, gen), paths(kind, B, L, d, s, gen)
        ref = sk.solve_increments(xd @ yd.mT, order=20).value; x, y = xd.float(), yd.float()
        rows = [(f"full, order {o}", *ms(lambda: sk.solve_increments(x @ y.mT, order=o).value)) for o in (4, 8)]
        full = min(t for _, t, _ in rows)
        ch = lambda z, M: z.reshape(B, L // M, M, d).sum(2)
        for M in (2, 4, 8): rows.append((f"chords M={M}, order 6", *ms(lambda: sk.solve_increments(ch(x, M) @ ch(y, M).mT, order=6).value)))
        for M in (4, 8, 16, 32):
            best = None
            for o in (4, 6, 8):      # cheapest order whose error is within 20% of order 8's
                t, v = ms(lambda: deg2(lib[o, d], x, y, M, o)); e = (v / ref - 1).abs().median(); best = (best or []) + [(o, t, v, e)]
            o, t, v, _ = next(b for b in best if b[3] <= 1.2 * best[-1][3])
            rows.append((f"degree 2 M={M}, order {o}", t, v))
        print(f"{kind} d={d} s={s:g}   (median |K| {ref.abs().median():.2g})")
        for name, t, v in rows:
            e = (v / ref - 1).abs(); ea = (v - ref).abs()
            print(f"  {name:24}{t:8.2f} ms {full/t:6.1f}x   rel err median {e.median():.0e}  p90 {e.quantile(.9):.0e}", flush=True)
