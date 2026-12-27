"""Idea 4 of RESEARCH.md: series tiles for the degree-2 log-PDE.

Each interval of M segments is replaced by its increment a and Levy area A (antisymmetric); v, B for the
other path. With S the signatures of the resulting log-linear paths and
    K = <Sx, Sy>,   P_i = <Sx, Sy (x) e_i>,   Q_i = <Sx (x) e_i, Sy>        (2d+1 functions)
the system closes, with constant coefficients on a tile:
    K_st = (a.v + <A,B>) K + (B a).P + (A v).Q,    P_s = a K + A^T Q,    Q_t = v K + B^T P,
    K = 1 on both axes, P = 0 at s = 0, Q = 0 at t = 0.
In double power series each equation is a one-term recurrence on the coefficients.
"""
import math, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sigkern as sk
D = "cuda"


def logsig2(dx, M):
    """dx (B,L,d) -> increments (B,L/M,d) and areas (B,L/M,d,d)."""
    B, L, d = dx.shape
    z = dx.reshape(B, L // M, M, d)
    before = z.cumsum(2) - z
    T = before.mT @ z
    return z.sum(2), .5 * (T - T.mT)


def solve(a, A, v, Bm, N=10):
    """a (B,R,d), A (B,R,d,d); v (B,C,d), Bm (B,C,d,d). Series order N per tile."""
    B, R, d = a.shape; C = v.shape[1]; S = N + 1
    f = torch.tensor([1 / math.factorial(n) for n in range(S)], dtype=a.dtype, device=D)
    kc = torch.zeros(B, C, S, dtype=a.dtype, device=D); kc[..., 0] = 1     # K on the edge s = const, in t
    kr = torch.zeros(B, R, S, dtype=a.dtype, device=D); kr[..., 0] = 1     # K on the edge t = const, in s
    P = torch.zeros(B, C, S, d, dtype=a.dtype, device=D)
    Q = torch.zeros(B, R, S, d, dtype=a.dtype, device=D)
    for t in range(R + C - 1):
        r = torch.arange(max(0, t - C + 1), min(R, t + 1), device=D); c = t - r
        ai, Ai, vi, Bi = a[:, r], A[:, r], v[:, c], Bm[:, c]
        al = (ai * vi).sum(-1) + (Ai * Bi).sum((-1, -2))
        p = (Bi @ ai[..., None]); q = (Ai @ vi[..., None])                 # (..,d,1)
        k0, P0 = kc[:, c], P[:, c]                                         # at s = 0
        k, Qn = kr[:, r], Q[:, r]                                          # n = 0, all m
        ks, Qs = k * f[0], Qn * f[0]                                       # sums over n: edge t = 1
        kt, Pt = [], []                                                    # sums over m: edge s = 1
        for n in range(S):
            Pn = torch.cat([P0[:, :, n:n + 1], (k[..., None] * ai[:, :, None] + Qn @ Ai)[:, :, :-1]], 2)
            kt.append(k @ f); Pt.append((Pn * f[:, None]).sum(2))
            if n == N: break
            nk = al[..., None] * k + (Pn @ p + Qn @ q)[..., 0]
            Qn = k[..., None] * vi[:, :, None] + Pn @ Bi
            k = torch.cat([k0[:, :, n + 1:n + 2], nk[:, :, :-1]], 2)
            ks = ks + k * f[n + 1]; Qs = Qs + Qn * f[n + 1]
        kc[:, c], P[:, c] = torch.stack(kt, 2), torch.stack(Pt, 2)
        kr[:, r], Q[:, r] = ks, Qs
    return kr[:, -1] @ f


def paths(kind, B, L, d, s, gen):
    """Increments (B,L,d). s: size of the slow, large-scale part."""
    n = lambda *sh: torch.randn(*sh, device=D, dtype=torch.float64, generator=gen)
    if kind == "bm": return n(B, L, d) * s / (L * d) ** .5
    t = torch.linspace(0, 1, L + 1, dtype=torch.float64, device=D)
    if kind == "smooth":                                   # a few low harmonics, no fast part
        w = torch.arange(1, 5, device=D); ph = 2 * math.pi * w[:, None] * t
        return (torch.einsum("bdk,kl->bld", n(B, d, 4), ph.sin()) * s / (4 * d) ** .5 / 2).diff(dim=1)
    # fast rotation (64 turns) in random planes on top of a slow path; enclosed area ~ s^2, so it matters
    slow = paths("smooth", B, L, d, s, gen)
    u, w = n(B, d), n(B, d); u /= u.norm(dim=-1, keepdim=True); w /= w.norm(dim=-1, keepdim=True)
    ph = 2 * math.pi * 64 * t; rad = s / (math.pi * 64) ** .5 / 1.5
    return slow + (rad * (ph.cos()[None, :, None] * u[:, None] + ph.sin()[None, :, None] * w[:, None])).diff(dim=1)


def check():
    """Against <S(x), S(y)> of the log-linear paths, computed directly in the tensor algebra to depth 14, d = 2."""
    d, dep = 2, 14; g = torch.Generator().manual_seed(1)
    def sig(a, A):
        S = [torch.ones(1, dtype=torch.float64)] + [torch.zeros(d ** k, dtype=torch.float64) for k in range(1, dep + 1)]
        for ai, Ai in zip(a, A):                            # S <- S exp(a + A), by Taylor steps
            term, out = S, [x.clone() for x in S]
            for j in range(1, dep + 1):
                new = [torch.zeros_like(x) for x in S]
                for k in range(dep + 1):
                    if k >= 1: new[k] = new[k] + torch.outer(term[k - 1], ai).flatten()
                    if k >= 2: new[k] = new[k] + torch.outer(term[k - 2], Ai.flatten()).flatten()
                term = [x / j for x in new]; out = [x + y for x, y in zip(out, term)]
            S = out
        return S
    rnd = lambda n: (.4 * torch.randn(n, d, dtype=torch.float64, generator=g), (lambda z: .3 * (z - z.mT))(torch.randn(n, d, d, dtype=torch.float64, generator=g)))
    (a, A), (v, Bm) = rnd(3), rnd(4)
    ref = sum((x * y).sum() for x, y in zip(sig(a, A), sig(v, Bm))).item()
    noarea = solve(*(z[None].to(D) for z in (a, 0 * A, v, 0 * Bm)), N=14).item()
    print("tensor algebra", ref, " series tiles", [round(solve(*(z[None].to(D) for z in (a, A, v, Bm)), N=N).item(), 12) for N in (4, 8, 14)], " without areas", round(noarea, 6))
    assert abs(solve(*(z[None].to(D) for z in (a, A, v, Bm)), N=14).item() / ref - 1) < 1e-8


if __name__ == "__main__":
    import time
    check()
    B, L = 8, 2048
    print(f"\nmedian relative error against the full piecewise-linear kernel, {L} segments per path, d dims\n  deg1 = same grid, chords only; deg2 = increments and areas\n")
    Ms = (4, 8, 16, 32, 64, 128)
    print(f"{'':32}" + "".join(f"{'M='+str(m):>9}" for m in Ms))
    for kind, d, s in (("bm", 3, 1.), ("bm", 3, 3.), ("bm", 8, 3.), ("smooth", 3, 3.), ("loops", 3, 1.), ("loops", 3, 3.), ("loops", 8, 3.)):
        gen = torch.Generator(D).manual_seed(0); x, y = paths(kind, B, L, d, s, gen), paths(kind, B, L, d, s, gen)
        ref = sk.solve_increments(x @ y.mT, order=20).value
        row = {"deg1": [], "deg2": []}
        for M in Ms:
            a, A = logsig2(x, M); v, V = logsig2(y, M)
            row["deg1"].append(sk.solve_increments(a @ v.mT, order=20).value)
            row["deg2"].append(solve(a, A, v, V, N=12) if M >= 8 else None)
        for k, vals in row.items():
            print(f"{kind+' d='+str(d)+' s='+format(s,'g'):18}{k:6}K~{ref.median():6.2f}" + "".join(f"{'-':>9}" if z is None else f"{(z/ref-1).abs().median():9.1e}" for z in vals), flush=True)
