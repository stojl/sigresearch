"""GPU signature kernel solver (float32). See sigkern/csrc/goursat.cu for the scheme.

float64 is available at order 20 only, as a slow reference for checking float32 results.
"""
import ctypes
import math
import os
from typing import NamedTuple

import torch

_lib = ctypes.CDLL(os.path.join(os.path.dirname(__file__), "libgoursat.so"))
ORDERS = {torch.float32: (4, 6, 8, 10, 12, 16), torch.float64: (20,)}
MODES = {"plain": 0, "comp": 1, "ds": 2}  # see goursat.cu
EPS = {"plain": -23, "comp": -23, "ds": -45, "double": -52}  # log2 of the working precision
# multiplies the forward/reversed gap in the error estimate; larger for comp, where a chance
# near-agreement would be accepted although the more precise ds solve is available
# order of the reversed solve: a different one, so that the gap also shows truncation error, which on
# a grid equal to its own reversal would otherwise be the same in both
PARTNER = {4: 6, 6: 8, 8: 10, 10: 12, 12: 16, 16: 12}
SAFETY = {"comp": 12.0, "ds": 4.0}


class Result(NamedTuple):
    mantissa: torch.Tensor  # float64; the kernel is mantissa * 2**exponent
    exponent: torch.Tensor
    error: torch.Tensor     # estimated relative error (statistical, not a proven bound)
    order: torch.Tensor     # polynomial order used per pair
    dyadic: torch.Tensor    # tile subdivision used per pair
    ds: torch.Tensor        # True where double-single arithmetic was used

    @property
    def value(self):
        return torch.ldexp(self.mantissa, self.exponent)

    @property
    def log_abs(self):
        return self.mantissa.abs().log() + self.exponent * math.log(2)


def _run(gram, idx, order, dyadic, rev, lanes, mode="plain", lo=None):
    """Solve pairs `idx` at a fixed order. Returns mantissa, exponent, log2 truncation (global
    and per tile), log2 roundoff."""
    n, rows, cols = gram.shape
    dev, m = gram.device, idx.numel()
    name = f"{'float' if gram.dtype == torch.float32 else 'double'}_{order}_{MODES[mode]}"
    lanes = min(lanes, getattr(_lib, "max_lanes_" + name)() // 32 * 32)
    fn = getattr(_lib, "goursat_" + name)
    c = cols << dyadic
    words = (order + 1) * (1 if mode == "plain" else 2)
    step = max(1, min(m, (1 << 30) // (c * (words * gram.element_size() + 4))))  # <= 1 GiB
    front = torch.empty(step * c * words, dtype=gram.dtype, device=dev)
    front_e = torch.empty(step * c, dtype=torch.int32, device=dev)
    mant = torch.empty(n, dtype=torch.float64, device=dev)
    expo = torch.empty(n, dtype=torch.int32, device=dev)
    gap = torch.empty(n, dtype=torch.float64, device=dev)
    strips = -(-(rows << dyadic) // lanes)
    stats = torch.empty(m, 3, dtype=torch.float64, device=dev)
    p = lambda t: ctypes.c_void_p(t.data_ptr())
    for i in range(0, m, step):
        part = idx[i:i + step]; k = part.numel()
        prog = torch.zeros(k * strips, dtype=torch.int32, device=dev)
        st = torch.empty(strips, k, 3, dtype=torch.float32, device=dev)
        err = fn(p(gram), p(gram if lo is None else lo), p(part), part.numel(), rows, cols, dyadic, int(rev), lanes,
                 p(front), p(front_e), p(prog), p(mant), p(expo), p(gap), p(st))
        if err:
            raise RuntimeError(f"CUDA error {err}")
        stats[i:i + step] = st.amax(0).double()
    j = idx.long()
    mant, expo, gap = mant[j], expo[j], gap[j]
    logk = mant.abs().log2() + expo
    trunc = torch.maximum(torch.maximum(stats[:, 0] - logk, stats[:, 1]), (gap / mant.abs()).log2())
    return mant, expo, trunc, stats[:, 1], stats[:, 2] - logk + EPS[mode if gram.dtype == torch.float32 else "double"]


def _products(x, y, idx, low=True):
    """Increment products of float32 paths for pairs `idx`, as hi + lo."""
    rows, cols, d = x.shape[1] - 1, y.shape[1] - 1, x.shape[2]
    hi = torch.empty(idx.numel(), rows, cols, device=x.device)
    lo = torch.empty_like(hi) if low else None
    p = lambda t: ctypes.c_void_p(t.data_ptr())
    err = _lib.increment_products(p(x), p(y), p(idx), idx.numel(), rows, cols, d, p(hi), p(lo) if low else None)
    if err:
        raise RuntimeError(f"CUDA error {err}")
    return hi, lo


def _merge(parts):
    return tuple(torch.cat(t) for t in zip(*parts))


def _adaptive(run, n, tol, plan, mode, dev):
    """Refine pairs along `plan` until they meet tol or only roundoff is left. run(idx, order, dyadic, rev)."""
    eps = EPS[mode]
    idx = torch.arange(n, dtype=torch.int32, device=dev)
    mant = torch.zeros(n, dtype=torch.float64, device=dev)
    expo, used, dy = (torch.zeros(n, dtype=torch.int32, device=dev) for _ in range(3))
    error = torch.full((n,), math.inf, dtype=torch.float64, device=dev)
    for step, (o, d) in enumerate(plan):
        m, e, trunc, local, rnd = run(idx, o, d, False)
        # cheap screen: skip the reversed solve where this order is visibly too low
        go = (torch.exp2(trunc) <= tol) | (local < eps) | (step == len(plan) - 1)
        sub = idx[go]
        if sub.numel():
            mr, er, *_ = run(sub, PARTNER[o], d, True)
            m, e, rnd, trunc, local, j = m[go], e[go], rnd[go], trunc[go], local[go], sub.long()
            mr = torch.ldexp(mr, er - e)
            mean = m if PARTNER[o] < o else 0.5 * (m + mr)
            err = SAFETY[mode] * (m - mr).abs() / mean.abs() + torch.exp2(rnd)
            # truncation visible on a single tile always vetoes
            t = torch.exp2(trunc)
            err = torch.nan_to_num(torch.where(t > tol, torch.maximum(err, t), err), nan=math.inf)
            better = err < error[j]
            k = j[better]
            mant[k], expo[k], error[k] = mean[better], e[better], err[better]
            used[k], dy[k] = o, d
            # stop when met, or when truncation is already below working precision on every tile, so
            # that only roundoff is left and refining cannot help
            keep = torch.ones(n, dtype=torch.bool, device=dev)
            keep[j[(err <= tol) | (local < eps)]] = False
            idx = idx[keep[idx.long()]]
        if not idx.numel():
            break
    return mant, expo, error, used, dy


def solve_increments(gram, *, order=None, dyadic=0, tol=None, precision="comp", lanes=128, max_dyadic=2, products=None, start=0):
    """Signature kernels from increment products gram[p,i,j] = <dx_i, dy_j> on the GPU.

    order: one solve at a fixed order and `precision`. `error` then only reflects local truncation and
        roundoff and can be far too small when the kernel is the result of heavy cancellation.
    tol: adaptive. Each pair is solved forward and, at another order, with both paths reversed, which
        leaves the exact kernel unchanged but not the numerical error; their gap gives `error`. Pairs above `tol` are
        re-solved at higher order, then on subdivided tiles, and finally all of that in double-single.
        Anything still unresolved is returned with `error > tol`.
    precision: "comp" (float32 with compensated updates) or "ds" (double-single, about 48 bits).
    start: lowest order tried in adaptive mode. Only affects speed: raise it when lower ones are known to fail.
    products: callable idx -> (hi, lo) giving more precise products for "ds". Without it `gram` is
        taken as exact, and rounding already present in it is not visible in `error`.
    """
    if not gram.is_cuda or gram.dtype not in ORDERS or gram.dim() != 3 or 0 in gram.shape:
        raise ValueError("gram must be a non-empty (pairs, rows, cols) float32 CUDA tensor")
    if (order is None) == (tol is None):
        raise ValueError("pass exactly one of `order` or `tol`")
    if order is not None and order not in ORDERS[gram.dtype]:
        raise ValueError(f"order must be one of {ORDERS[gram.dtype]}")
    if precision not in ("comp", "ds"):
        raise ValueError("precision must be 'comp' or 'ds'")
    if tol is not None and gram.dtype != torch.float32:
        raise ValueError("adaptive mode is float32 only")
    gram = gram.contiguous()
    (n, rows, cols), dev = gram.shape, gram.device
    if products is None:
        products = lambda idx: (g := gram[idx.long()], torch.zeros_like(g))
    everything = torch.arange(n, dtype=torch.int32, device=dev)
    chunks = lambda idx: idx.split(max(1, (1 << 30) // (8 * rows * cols)))  # hi + lo <= 1 GiB

    def in_ds(idx, f):
        def one(part):
            hi, lo = products(part)
            return f(lambda i, o, d, rev: _run(hi, i, o, d, rev, lanes, "ds", lo), part.numel())
        return _merge([one(part) for part in chunks(idx)])

    with torch.cuda.device(dev):
        if tol is None:
            if gram.dtype == torch.float64:
                m, e, trunc, _, rnd = _run(gram, everything, order, dyadic, False, lanes)
            elif precision == "comp":
                m, e, trunc, _, rnd = _run(gram, everything, order, dyadic, False, lanes, "comp")
            else:
                m, e, trunc, _, rnd = in_ds(everything, lambda run, k: run(
                    torch.arange(k, dtype=torch.int32, device=dev), order, dyadic, False))
            return Result(m, e, torch.exp2(trunc) + torch.exp2(rnd),
                          torch.full_like(everything, order), torch.full_like(everything, dyadic),
                          torch.full_like(everything, precision == "ds", dtype=torch.bool))
        plan = [(o, 0) for o in ORDERS[gram.dtype] if o >= min(start, 16)] + [(16, d) for d in range(1, max_dyadic + 1)]
        ds = torch.zeros(n, dtype=torch.bool, device=dev)
        if precision == "comp":
            out = _adaptive(lambda i, o, d, rev: _run(gram, i, o, d, rev, lanes, "comp"), n, tol, plan, "comp", dev)
            todo = everything[out[2] > tol]
        else:
            out, todo = tuple(torch.zeros(n, dtype=t, device=dev) for t in (torch.float64, torch.int32, torch.float64, torch.int32, torch.int32)), everything
        if todo.numel():
            # pairs that get here cancel heavily, so the lowest orders would only waste solves
            fine = [(o, d) for o, d in plan if o in (8, 12, 16)]      # never empty: plan ends at order 16
            new = in_ds(todo, lambda run, k: _adaptive(run, k, tol, fine, "ds", dev))
            j = todo.long()
            for t, v in zip(out, new):
                t[j] = v
            ds[j] = True
    return Result(*out, ds)


def sig_kernel(x, y, **kw):
    """Signature kernels of paired batches x: (pairs, L1, d), y: (pairs, L2, d)."""
    if x.dim() != 3 or y.dim() != 3 or x.shape[::2] != y.shape[::2] or x.dtype != y.dtype or not (x.is_cuda and x.device == y.device):
        raise ValueError("x and y must be CUDA tensors (pairs, length, d) with equal pairs, d, dtype and device")
    if x.dtype == torch.float32 and x.numel() and y.numel() and min(x.shape[1], y.shape[1]) > 1:
        x, y = x.contiguous(), y.contiguous()
        kw.setdefault("products", lambda idx: _products(x, y, idx))
        with torch.cuda.device(x.device):
            gram, _ = _products(x, y, torch.arange(x.shape[0], dtype=torch.int32, device=x.device), low=False)
        return solve_increments(gram, **kw)
    return solve_increments(torch.bmm(x.diff(dim=1), y.diff(dim=1).mT), **kw)


def sig_gram(x, y=None, *, order=None, tol=None, normalize=False, max_bytes=2 << 30, **kw):
    """Gram matrix of signature kernels: x (n, L1, d) against y (m, L2, d), or against itself if y is None.

    Returns a Result whose fields have shape (n, m). With y=None only one triangle is solved. `order`, `tol` and
    the other options are those of `sig_kernel`; with `tol`, every entry has its own error estimate.
    normalize: return K(x,y) / sqrt(K(x,x) K(y,y)), formed from mantissas and exponents, so that it is
        finite even where the kernels themselves exceed the floating-point range.
    max_bytes: bound on the increment products held at once; sets how many pairs are solved together.
    """
    same = y is None
    y = x if same else y
    if x.dim() != 3 or y.dim() != 3 or 0 in x.shape or 0 in y.shape or x.shape[2] != y.shape[2]:
        raise ValueError("x and y must be non-empty (paths, length, d) with equal d")
    n, m, dev = len(x), len(y), x.device
    if same:
        i, j = torch.triu_indices(n, n, device=dev)
    else:
        i, j = (t.flatten() for t in torch.meshgrid(torch.arange(n, device=dev), torch.arange(m, device=dev), indexing="ij"))
    chunk = min(1 << 20, max(1, max_bytes // (x.element_size() * x.shape[1] * y.shape[1])))
    kw.update(order=order, tol=tol)

    parts, hint = [], {}
    for a, b in zip(i.split(chunk), j.split(chunk)):
        parts.append(sig_kernel(x[a], y[b], **kw, **hint))
        if tol is not None and a.numel() >= 32:
            # Start the next chunk at the order below which few pairs of this one were settled.
            hint = {"start": int(parts[-1].order.kthvalue(max(1, a.numel() // 10)).values)}
    r = Result(*_merge(parts))
    if same:
        def full(v):
            out = torch.empty(n, n, dtype=v.dtype, device=dev)
            out[i, j] = v; out[j, i] = v
            return out
        r = Result(*(full(v) for v in r))
    else:
        r = Result(*(v.view(n, m) for v in r))
    if not normalize:
        return r

    def self_kernels(z):
        k, c = torch.arange(len(z), device=dev), max(1, max_bytes // (z.element_size() * z.shape[1] ** 2))
        return Result(*_merge([sig_kernel(z[a], z[a], **kw) for a in k.split(c)]))
    p = q = Result(*(v.diagonal() for v in r)) if same else None
    if not same:
        p, q = self_kernels(x), self_kernels(y)
    twice = 2 * r.exponent - p.exponent[:, None] - q.exponent
    e = twice.div(2, rounding_mode="floor")
    mant = r.mantissa / (p.mantissa[:, None] * q.mantissa).sqrt() * torch.where(twice % 2 == 1, math.sqrt(2), 1.)
    return r._replace(mantissa=mant, exponent=e, error=r.error + .5 * (p.error[:, None] + q.error))


from .logpde import LogPDEResult, log_pde_kernel  # noqa: E402  (needs the names above)
