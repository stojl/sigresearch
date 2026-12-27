"""log_pde_kernel against sig_kernel on long multivariate series from the UEA archive.

usage: real_data.py DATA_DIR NAME...   with DATA_DIR/NAME/NAME.zip from https://timeseriesclassification.com/aeon-toolkit/NAME.zip

Channels are standardised over the dataset. One factor per dataset, like a kernel bandwidth, then sets the
scale s: the median over paths of the largest distance from the starting point. Pairs are random.
"""
import io, os, sys, time, zipfile
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sigkern as sk
D = "cuda"


def load(folder, name, limit=64):
    out = []
    with zipfile.ZipFile(os.path.join(folder, name, name + ".zip")) as z, z.open(name + "_TRAIN.ts") as f:
        for line in io.TextIOWrapper(f, "utf-8", errors="replace"):
            if line[:1] in "#@" or not line.strip():
                continue
            out.append(np.array([[float(v) for v in c.split(",")] for c in line.strip().split(":")[:-1]]).T)
            if len(out) == limit:
                break
    n = min(map(len, out))
    return torch.tensor(np.stack([o[:n] for o in out]), device=D)


def ms(f, reps):
    ts = []
    for _ in range(reps + 1):
        torch.cuda.synchronize(); t = time.perf_counter(); r = f(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return sorted(ts[1:])[reps // 2] * 1e3, r


def prepare(folder, name):
    """Standardised series starting at 0, their size (see above), and random pairs (i, j)."""
    x = load(folder, name)
    assert torch.isfinite(x).all()
    x = (x - x.mean((0, 1))) / x.std((0, 1)).clamp(min=1e-12)
    x = x - x[:, :1]
    n, L, d = x.shape
    g = torch.Generator().manual_seed(0); i, j = (torch.randint(0, n, (6 if L > 10000 else 64,), generator=g).to(D) for _ in "ij")
    return x, x.norm(dim=-1).amax(1).median(), i, torch.where(i == j, (j + 1) % n, j)


if __name__ == "__main__":
    for name in sys.argv[2:]:
        x, size, i, j = prepare(sys.argv[1], name)
        n, L, d = x.shape; B = len(i)
        print(f"{name}: {n} series used, length {L}, d {d}, {B} pairs; standardised data has s = {size:.1f}")
        for s in (.5, 1., 2., 4.):
            z = (x * s / size).float(); X, Y = z[i], z[j]
            qv = z.double().diff(dim=1).square().sum((1, 2)).sqrt().median()
            step = max(1, (3 << 30) // (8 * L * L))
            refs = [sk.sig_kernel(X[k:k + step].double(), Y[k:k + step].double(), order=20, dyadic=int(L < 5000)) for k in range(0, B, step)]
            # subdivided: at large scale even float64 at order 20 is wrong on undivided tiles
            rm, re = (torch.cat([getattr(r, a) for r in refs]) for a in ("mantissa", "exponent"))
            err = lambda r: (torch.ldexp(r.mantissa, r.exponent - re) / rm - 1).abs()
            print(f"  s={s:<4g} sqrt(QV) {qv:.2f}  median |K| {torch.ldexp(rm.abs(), re).median():.2g}")
            for tol in (1e-2, 1e-3, 1e-4):
                t0, r0 = ms(lambda: sk.sig_kernel(X, Y, tol=tol), 1 if L > 10000 else 3); t, r = ms(lambda: sk.log_pde_kernel(X, Y, tol), 3)
                e = err(r); u = r.intervals
                print(f"    tol {tol:.0e}  full {t0:7.1f} ms  log-PDE {t:7.1f} ms {t0 / t:6.1f}x  over tol: {int((e > tol).sum())} (full {int((err(r0) > tol).sum())}, unflagged {int(((e > tol) & (r.error <= tol)).sum())})  max err {e.max():.0e}"
                      f"  to full {(u == 0).double().mean():4.0%}  intervals {int(u[u > 0].median()) if (u > 0).any() else 0}", flush=True)
