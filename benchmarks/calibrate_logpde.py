"""How the gaps between resolutions of the log-PDE solver relate to its true error. Basis of the estimate in sigkern/logpde.py."""
import os, sys, torch
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R, os.path.join(R, "experiments")]
import sigkern as sk
from sigkern.logpde import _Path, _solve
from log_pde import paths as p1, D
from local_refinement import paths as p2
B, L = 128, 1024


def fast_loops(kind, B, L, d, s, g):
    """A slow line plus loops of 8 segments each, too fast for most resolutions; radius varies between pairs."""
    n = lambda *sh: torch.randn(*sh, device=D, dtype=torch.float64, generator=g)
    ph = 2 * torch.pi * torch.arange(L + 1, device=D, dtype=torch.float64) / 8; rad = .06 * torch.rand(B, 1, 1, device=D, dtype=torch.float64, generator=g)
    x = rad * (ph.cos()[None, :, None] * n(B, 1, d) + ph.sin()[None, :, None] * n(B, 1, d)) + torch.linspace(0, 1, L + 1, device=D, dtype=torch.float64)[None, :, None] * n(B, 1, d) / d ** .5
    return s * x.diff(dim=1)


lev = []; names = []
for kind, d, s in (("bm",3,1.),("bm",3,3.),("bm",8,2.),("smooth",3,2.),("smooth",3,4.),("loops",3,1.),("loops",3,2.),("student",3,1.),("student",3,3.),("burst",3,1.),("burst",3,3.),("jump",3,2.),("jump",8,3.),("fast",3,1.),("fast",3,2.),("fast",8,1.)):
    for pair in ("indep", "self", "neg"):
        g = torch.Generator(D).manual_seed(0); f = fast_loops if kind == "fast" else p1 if kind in ("bm", "smooth", "loops") else p2
        dx = f(kind, B, L, d, s, g); dy = {"indep": lambda: f(kind, B, L, d, s, g), "self": lambda: dx, "neg": lambda: -dx}[pair]()
        ref = sk.solve_increments(dx @ dy.mT, order=20)
        X, Y = (_Path(torch.nn.functional.pad(z.cumsum(1), (0, 0, 1, 0)), d) for z in (dx, dy)); i = torch.arange(B, device=D)
        K = []; Sx, Sy = X.level3(), Y.level3(); dot = lambda p, q: (p * q).sum((1, 2, 3))
        for n in (16, 32, 64, 128, 256):
            (sx, Dx), (sy, Dy) = X.coarsen(i, n, Sx), Y.coarsen(i, n, Sy); m, e, t = _solve(*sx, *sy, 8)
            d3 = dot(Sx, Sy) - dot(Sx - Dx, Sy - Dy); nr = lambda p: dot(p, p).sqrt(); n3 = nr(Dx) * nr(Sy) + nr(Sx) * nr(Dy); z = (36 * nr(Sx) * nr(Sy)) ** (1 / 3)
            K.append((torch.ldexp(m, e - ref.exponent) / ref.mantissa, t.exp2(), d3 / ref.value, ref.value.abs(), n3 / ref.value.abs(), z))
        lev += [(K[j][0], K[j-1][0], K[j-2][0], K[j-1][2], K[j-2][2], *K[j][1:], torch.full((B,), len(names), device=D)) for j in range(2, len(K))]; names.append(kind + str(s))
a, b, c, cb, cc, t, ca, k, n3, z, who = (torch.cat(z) for z in zip(*lev))   # values and level-3 corrections, relative to the reference
sc = k / k.clamp(max=1)                                          # d3 against min(|K|, 1)
gaps = lambda a, b, c: torch.maximum((a - b).abs(), (b - c).abs() / 4) / a.abs()
A, B_, C_ = a + ca, b + cb, c + cc
e0, e1 = (a - 1).abs(), (A - 1).abs()
print("median error plain -> with the level-3 correction, by input")
for n in sorted(set(names)):
    w = torch.tensor([i for i, q in enumerate(names) if q == n], device=D); m = torch.isin(who, w)
    print(f"  {n:10} {e0[m].median():.1e} -> {e1[m].median():.1e}   90%: {e0[m].quantile(.9):.1e} -> {e1[m].quantile(.9):.1e}")
g0, g1 = gaps(a, b, c), gaps(A, B_, C_); d3 = ca.abs() * sc
for tol in (1e-2, 1e-3, 1e-4, 1e-5):
    print(f"tol {tol:.0e}   ideal acceptance {(e0 <= tol).double().mean():.1%} -> {(e1 <= tol).double().mean():.1%}")
    top3 = torch.maximum(2 * g1, d3)
    for name, est, e in (("2g", 2 * g1, e1), ("2g,d3", top3, e1), ("2g,d3,n3", torch.maximum(top3, n3), e1), *((f"2g,d3,{q}n3z/16", torch.maximum(top3, q * n3 * (z / 16).clamp(max=1)), e1) for q in (.3, 1., 3.)),
                         ("2g,d3,n3z/16", torch.maximum(top3, n3 * z / 16), e1), ("2g,n3z/16", torch.maximum(2 * g1, n3 * (z / 16).clamp(max=1)), e1)):
        acc = torch.maximum(est, t) <= tol; bad = acc & (e > tol); top = {}
        for i in who[bad].tolist(): top[names[i]] = top.get(names[i], 0) + 1
        print(f"  {name:18} accepted {acc.double().mean():5.1%}  above tol {bad.sum() / acc.sum().clamp(min=1):6.2%}  worst {e[acc].max() if acc.any() else 0:.0e} ", dict(sorted(top.items(), key=lambda q: -q[1])[:3]))
