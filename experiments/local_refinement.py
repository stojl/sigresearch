"""Idea 1 of RESEARCH.md: would choosing the order per tile, instead of per pair, pay off?

A float64 wavefront solver in torch exposes every tile. The order each tile needs is derived from a
high-order solve, the pair is re-solved with those orders to check the error, and the work is priced
with the measured time per tile of the real solver. Truncation only: float64 hides roundoff, which
is reported separately from the real adaptive solver.
"""
import math, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sigkern as sk

ORD = (4, 6, 8, 10, 12, 16)
D = "cuda"
S = 21                                     # coefficients kept by the reference: order 20
F = torch.tensor([1 / math.factorial(n) for n in range(2 * S)], dtype=torch.float64, device=D)
_i = torch.arange(S, device=D)
HANK = F[_i[:, None] + _i[None]].clone(); HANK[:, 0] = 0
TOEP = (_i[:, None] - _i[None]).clamp(min=0)
LOW = (_i[:, None] >= _i[None]).double()


def wavefront(g, order=None):
    """g (B,R,C) float64. order (B,R,C) int or None for order 20.
    Returns K, tails (B,R,C,len(ORD)) absolute, local size (B,R,C), top-right corner values."""
    B, R, C = g.shape
    a = torch.zeros(B, C, S, dtype=torch.float64, device=D); a[..., 0] = 1    # bottom edge of column c
    b = torch.zeros(B, R, S, dtype=torch.float64, device=D); b[..., 0] = 1    # left edge of row r
    tails = torch.zeros(B, R, C, len(ORD), dtype=torch.float64, device=D)
    size = torch.zeros(B, R, C, dtype=torch.float64, device=D); corner = torch.zeros_like(size)
    o = torch.tensor(ORD, device=D)
    for t in range(R + C - 1):
        r = torch.arange(max(0, t - C + 1), min(R, t + 1), device=D); c = t - r
        rho = g[:, r, c]
        pw = rho[..., None] ** _i
        A, L = a[:, c], b[:, r]
        if order is not None:              # this tile only reads and writes coefficients up to its order
            m = (_i <= order[:, r, c][..., None]).double(); A = A * m; L = L * m
        T = (pw * F[:S])[..., TOEP] * LOW
        top = (T @ A[..., None])[..., 0] + pw * (L @ HANK.T)
        rig = (T @ L[..., None])[..., 0] + pw * (A @ HANK.T)
        if order is not None: top = top * m; rig = rig * m
        a[:, c] = top; b[:, r] = rig
        q = (top.abs() + rig.abs()) * F[:S]
        tails[:, r, c] = q[..., o] + q[..., o - 1]
        size[:, r, c] = q.sum(-1); corner[:, r, c] = top @ F[:S]
    return corner[:, -1, -1], tails, size, corner


def paths(kind, B, L, d, s, gen):
    n = lambda *sh: torch.randn(*sh, device=D, dtype=torch.float64, generator=gen)
    x = n(B, L, d)
    if kind == "student":                  # t(2) increments, heavy tails
        x = x / (n(B, L, 2).square().sum(-1, keepdim=True) / 2).sqrt()
    elif kind == "burst":                  # one stretch of 1/16 of the path at 8 times the volatility
        k = torch.randint(0, L - L // 16, (B, 1), device=D, generator=gen); i = torch.arange(L, device=D)
        x = x * (1 + 7 * ((i >= k) & (i < k + L // 16)))[..., None]
    elif kind == "jump":                   # one jump as large as the whole rest of the path
        k = torch.randint(0, L, (B,), device=D, generator=gen); j = n(B, d)
        x[torch.arange(B), k] += j / j.norm(dim=-1, keepdim=True) * (L * d) ** .5
    return x * s / x.square().sum((1, 2), keepdim=True).sqrt()   # same quadratic variation s^2 for all


def tile_cost(L):
    """ns per tile of the real float32 solver, per order."""
    g = torch.randn(256, L, L, device=D) * 1e-3; out = []
    for o in ORD:
        ts = []
        for _ in range(12):
            torch.cuda.synchronize(); t = time.perf_counter(); sk.solve_increments(g, order=o); torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        out.append(sorted(ts)[6] / g.numel() * 1e9)
    return torch.tensor(out + [4 * out[-1]], dtype=torch.float64, device=D)   # last entry: split 2x2 at order 16


def lockstep(cost, lanes):
    """Strips advance one anti-diagonal at a time, so each step costs as much as its most expensive lane."""
    B, R, C = cost.shape; tot = 0
    for r0 in range(0, R, lanes):
        blk = cost[:, r0:r0 + lanes]; h = blk.shape[1]
        sk_ = torch.zeros(B, h, C + h - 1, dtype=cost.dtype, device=D)
        idx = torch.arange(C, device=D)[None] + torch.arange(h, device=D)[:, None]
        sk_.scatter_(2, idx.expand(B, h, C), blk)
        tot = tot + sk_.amax(1).sum(-1) * h * C / (C + h - 1)     # same skew overhead as the uniform solve
    return tot


if __name__ == "__main__":
    B, L, d = 24, 256, 3
    cost = tile_cost(L)
    print("ns/tile by order", {o: round(c, 3) for o, c in zip(ORD, cost.tolist())})
    print("""
Both sides are matched on TRUE truncation error: per pair, the cheapest uniform order with error <= tol, against the
cheapest per-tile assignment (budget swept) with error <= tol. 'split' is a 2x2 subdivision at order 16, modelled as order 20.
  speedup ideal: no scheduling loss.  32 / 128: that many lanes in lockstep, each step costing its most expensive lane.
  ds tiles: share of tiles that would need double-single for the rest to stay below tol (first-order roundoff model).
  real solver: pairs settled in comp, sent to ds, still flagged, subdivided; and median order used.
""")
    print(f"{'input':22}{'tol':>7}{'uniform':>9}{'med tile':>9} |{'ideal':>7}{'32':>6}{'128':>6} | {'ds tiles':>8} | {'comp ok':>8}{'ds':>6}{'flagged':>8}{'split':>6}{'order':>6}")
    o = torch.tensor(ORD + (20,), device=D)
    alls = {}
    for kind, pair, s in (("bm", "indep", 3.), ("bm", "indep", 10.), ("bm", "self", 5.), ("bm", "neg", 5.), ("student", "indep", 5.), ("student", "indep", 15.),
                          ("student", "self", 5.), ("burst", "indep", 10.), ("burst", "self", 5.), ("burst", "neg", 5.), ("jump", "indep", 5.), ("jump", "self", 5.), ("jump", "neg", 5.)):
        gen = torch.Generator(D).manual_seed(0)
        x = paths(kind, B, L, d, s, gen); y = {"indep": lambda: paths(kind, B, L, d, s, gen), "self": lambda: x, "neg": lambda: -x}[pair]()
        g = x @ y.mT
        K, tails, size, _ = wavefront(g)
        Krev = wavefront(g.flip(1, 2))[3].flip(1, 2)      # kernel from each tile to the end: weight of a local error
        weight = Krev.abs() / K.abs()[:, None, None]
        contrib = tails * weight[..., None]
        err = lambda i: (wavefront(g, o[i])[0] / K - 1).abs()
        ue = torch.stack([err(torch.full(g.shape, i, device=D)) for i in range(len(ORD))])          # (orders, B)
        budgets = [10. ** (k / 2) for k in range(-6, 7)]
        def assign(b):
            ok = contrib <= b; return torch.where(ok.any(-1), ok.double().argmax(-1), len(ORD))
        for tol in (1e-4, 1e-6):
            ok = ue <= tol
            uni = torch.where(ok.any(0), ok.double().argmax(0), len(ORD)); c_uni = cost[uni] * L * L
            best = torch.full((3, B), math.inf, dtype=torch.float64, device=D); med = torch.zeros(B, device=D)
            for k in budgets:
                i = assign(k * tol); good = err(i) <= tol; c = cost[i]
                for j, v in enumerate((c.sum((1, 2)), lockstep(c, 32), lockstep(c, 128))):
                    if j == 0: med = torch.where(good & (v < best[0]), i.flatten(1).median(1).values.float(), med)
                    best[j] = torch.where(good, torch.minimum(best[j], v), best[j])
            best = torch.minimum(best, c_uni)             # uniform is itself a valid assignment
            sp = (c_uni / best).log().mean(1).exp().tolist()
            alls.setdefault(tol, []).append(sp)
            # roundoff: each tile rounds by eps * size, weighted by what it is multiplied with later
            w = (size * weight * 2.**-24).square().flatten(1).sort(1).values.cumsum(1)
            dsf = (w > (tol / 3) ** 2).double().mean().item()
            f = lambda v: torch.cat([torch.zeros_like(v[:, :1]), v.cumsum(1)], 1).float()
            r = sk.sig_kernel(f(x), f(y), tol=tol); met = r.error <= tol
            name = lambda v: str((ORD + ("split",))[int(v)])
            print(f"{kind+' '+pair+' s='+format(s,'g'):22}{tol:7.0e}{name(uni.median()):>9}{name(med.median()):>9} |{sp[0]:7.2f}{sp[1]:6.2f}{sp[2]:6.2f} | {dsf:8.1%} |"
                  f"{(met&~r.ds).double().mean():9.0%}{r.ds.double().mean():6.0%}{(~met).double().mean():8.0%}{(r.dyadic>0).double().mean():6.0%}{int(r.order.median()):6d}", flush=True)
    for tol, v in alls.items():
        print(f"geometric mean over inputs, tol {tol:.0e}: ideal {torch.tensor(v).log().mean(0).exp()[0]:.2f}  32 lanes {torch.tensor(v).log().mean(0).exp()[1]:.2f}  128 lanes {torch.tensor(v).log().mean(0).exp()[2]:.2f}")
    print("\nadaptive solver, ms: whole tol run / forward+reversed solve at the final order only (what a perfect first guess would cost)")
    for s in (3., 10.):
        for tol in (1e-4, 1e-6):
            gen = torch.Generator(D).manual_seed(0)
            x, y = (torch.cat([torch.zeros(256, 1, d, device=D), paths("bm", 256, 1024, d, s, gen).cumsum(1).float()], 1) for _ in "ab")
            def ms(f):
                ts = []
                for _ in range(5): torch.cuda.synchronize(); t = time.perf_counter(); r = f(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
                return sorted(ts)[2] * 1e3, r
            t, r = ms(lambda: sk.sig_kernel(x, y, tol=tol))
            tot = 0
            for key in torch.stack([r.order, r.dyadic, r.ds.int()], 1).unique(dim=0).tolist():
                j = ((r.order == key[0]) & (r.dyadic == key[1]) & (r.ds.int() == key[2])).nonzero()[:, 0]
                tot += 2 * ms(lambda: sk.sig_kernel(x[j], y[j], order=key[0], dyadic=key[1], precision="ds" if key[2] else "comp"))[0]
            print(f"  bm s={s:g} tol {tol:.0e}: {t:.0f} / {tot:.0f}   ds {r.ds.double().mean():.0%}")
