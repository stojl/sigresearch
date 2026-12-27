"""Is the adaptive error estimate honest? Compares it with the true float32 error on random pairs."""
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sigkern as sk
torch.manual_seed(1); B = 1000
print("under = estimate below true error; miss = accepted (error<=tol) but true error above tol")
def rel(a, b): return (torch.ldexp(a.mantissa, a.exponent - b.exponent) / b.mantissa - 1).abs()
total = 0
for L in (32, 128):
    for kind in ("indep", "self", "neg"):
        for s in (1, 3, 6):
            mk = lambda: (torch.randn(B, L + 1, 3, device="cuda") * s / L**.5).cumsum(1)
            x = mk(); y = dict(indep=mk(), self=x, neg=-x)[kind]
            g = torch.bmm(x.double().diff(dim=1), y.double().diff(dim=1).mT)
            ref = sk.solve_increments(g, order=20, dyadic=1); chk = sk.solve_increments(g.flip(1, 2), order=20, dyadic=1)
            for tol in (1e-4, 1e-6):
                ok = rel(chk, ref) < 1e-2 * tol       # keep pairs whose reference is itself trustworthy
                r = sk.sig_kernel(x, y, tol=tol); e, est = rel(r, ref)[ok], r.error[ok]; acc = est <= tol
                q = e / est; miss = int((e[acc] > tol).sum()); total += miss
                print(f"L={L:<4}{kind:6}s={s} tol={tol:.0e} ref ok {ok.double().mean()*100:5.1f}% | true/est median {q.median():.0e} max {q.max():.0e}"
                      f" under {100*(q>1).double().mean():4.1f}% | flagged {int((~acc).sum()):4d} miss {miss:3d} worst accepted {e[acc].max() if acc.any() else -1:.0e}"
                      f" | ds used {100*r.ds.double().mean():5.1f}%", flush=True)
print("total misses", total)
