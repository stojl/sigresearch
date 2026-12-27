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


def _run_all(gram, tasks, lanes, mode="plain", lo=None):
    """Solve several tasks (idx, order, dyadic, rev), each a set of pairs at one order, at the same time.

    Small batches leave most of the GPU waiting, so tasks run on separate streams. Returns per task: mantissa,
    exponent, log2 truncation (global and per tile), log2 roundoff.
    """
    n, rows, cols = gram.shape
    dev = gram.device
    main = torch.cuda.current_stream(dev)
    p = lambda t: ctypes.c_void_p(t.data_ptr())
    jobs = []
    for idx, order, dyadic, rev in tasks:                   # allocate everything on the main stream first
        m = idx.numel()
        name = f"{'float' if gram.dtype == torch.float32 else 'double'}_{order}_{MODES[mode]}"
        width = min(lanes, getattr(_lib, "max_lanes_" + name)() // 32 * 32)
        c = cols << dyadic
        words = (order + 1) * (1 if mode == "plain" else 2)
        step = max(1, min(m, (1 << 30) // len(tasks) // (c * (words * gram.element_size() + 4))))  # <= 1 GiB in all
        front = torch.empty(step * c * words, dtype=gram.dtype, device=dev)
        front_e = torch.empty(step * c, dtype=torch.int32, device=dev)
        mant, gap = (torch.empty(n, dtype=torch.float64, device=dev) for _ in range(2))
        expo = torch.empty(n, dtype=torch.int32, device=dev)
        strips = -(-(rows << dyadic) // width)
        parts = [(part, torch.zeros(part.numel() * strips, dtype=torch.int32, device=dev),
                  torch.empty(strips, part.numel(), 3, dtype=torch.float32, device=dev)) for part in idx.split(step)]
        jobs.append((idx, name, dyadic, rev, width, front, front_e, mant, expo, gap, parts))
    used = []
    for k, (idx, name, dyadic, rev, width, front, front_e, mant, expo, gap, parts) in enumerate(jobs):
        stream = main if k == len(jobs) - 1 else _stream(dev, k)
        if stream is not main:
            stream.wait_stream(main)
            used.append(stream)
        for part, prog, st in parts:
            err = getattr(_lib, "goursat_" + name)(
                p(gram), p(gram if lo is None else lo), p(part), part.numel(), rows, cols, dyadic, int(rev), width,
                p(front), p(front_e), p(prog), p(mant), p(expo), p(gap), p(st), ctypes.c_void_p(stream.cuda_stream))
            if err:
                torch.cuda.synchronize(dev)                 # other streams may still use the buffers
                raise RuntimeError(f"CUDA error {err}")
    for stream in used:                                      # also makes it safe to free the buffers below
        main.wait_stream(stream)
    out = []
    for idx, name, dyadic, rev, width, front, front_e, mant, expo, gap, parts in jobs:
        stats = torch.cat([st.amax(0) for _, _, st in parts]).double()
        j = idx.long()
        mant, expo, gap = mant[j], expo[j], gap[j]
        logk = mant.abs().log2() + expo
        trunc = torch.maximum(torch.maximum(stats[:, 0] - logk, stats[:, 1]), (gap / mant.abs()).log2())
        out.append((mant, expo, trunc, stats[:, 1], stats[:, 2] - logk + EPS[mode if gram.dtype == torch.float32 else "double"]))
    return out


_streams = {}


def _stream(dev, k):
    if (dev, k) not in _streams:
        _streams[dev, k] = torch.cuda.Stream(dev)
    return _streams[dev, k]


def _run(gram, idx, order, dyadic, rev, lanes, mode="plain", lo=None):
    return _run_all(gram, [(idx, order, dyadic, rev)], lanes, mode, lo)[0]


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


def _predict_order(x, y, tol):
    """Series order that pairs of paths will probably need. Only a starting point: wrong guesses cost time, not
    accuracy. The coefficients on a tile edge grow like powers of (longest step) x (size of the other path)."""
    step = lambda z: z.diff(dim=1).square().sum(-1).amax(1).sqrt()
    size = lambda z: (z.amax(1) - z.amin(1)).norm(dim=-1)
    z = torch.maximum(step(x) * size(y), step(y) * size(x)).double()
    return 5.5 + 1.2 * (z / .8).clamp(min=1e-9).log2() + (-math.log10(max(tol, 1e-16)) - 2)       # fit on real and synthetic paths


def _adaptive(run_all, n, tol, plan, mode, dev, stage):
    """Refine pairs along `plan`, each from its own `stage`, until they meet tol or refining cannot help.

    run_all(tasks) solves tasks (idx, order, dyadic, rev). Also returns the stage each pair should start from in
    a more precise mode.
    """
    eps = EPS[mode]
    idx = torch.arange(n, dtype=torch.int32, device=dev)
    mant = torch.zeros(n, dtype=torch.float64, device=dev)
    expo, used, dy = (torch.zeros(n, dtype=torch.int32, device=dev) for _ in range(3))
    error = torch.full((n,), math.inf, dtype=torch.float64, device=dev)
    stage = stage.clone()
    while idx.numel():
        at = stage[idx.long()]
        groups = [(k, idx[at == k]) for k in at.unique().tolist()]
        # forward and reversed solves at different orders; their gap shows roundoff and truncation
        tasks = [(g, order, d, rev) for k, g in groups for o, d in [plan[k]] for order, rev in ((o, False), (PARTNER[o], True))]
        res = run_all(tasks)
        left = []
        for (k, g), (m, e, trunc, local, rnd), (mr, er, *_) in zip(groups, res[::2], res[1::2]):
            o, d = plan[k]
            j = g.long()
            mr = torch.ldexp(mr, er - e)
            mean = m if PARTNER[o] < o else 0.5 * (m + mr)
            err = SAFETY[mode] * (m - mr).abs() / mean.abs() + torch.exp2(rnd)
            # truncation visible on a single tile always vetoes
            t = torch.exp2(trunc)
            err = torch.nan_to_num(torch.where(t > tol, torch.maximum(err, t), err), nan=math.inf)
            better = err < error[j]
            i = j[better]
            mant[i], expo[i], error[i] = mean[better], e[better], err[better]
            used[i], dy[i] = o, d
            # Next stage, two ahead if far off. When truncation is so small that only roundoff is left, a higher order
            # cannot help: comp hands over to ds, and ds divides the tiles further, which cancels less within a tile.
            exhausted = (local < eps) | ((t < tol / 100) if mode == "comp" else torch.zeros_like(better))
            finer = next((i for i, (_, f) in enumerate(plan) if f > d), len(plan))
            after = (k + 1 + (t > 1e3 * tol).long()).clamp(max=max(k + 1, len(plan) - 1))
            after = torch.where(exhausted, len(plan) if mode == "comp" else finer, after)
            more = (err > tol) & (after < len(plan))
            stage[j[more]] = after[more]
            left.append(g[more])
        idx = torch.cat(left)
    return mant, expo, error, used, dy, stage


def solve_increments(gram, *, order=None, dyadic=0, tol=None, precision="comp", lanes=128, max_dyadic=2, products=None, start=None):
    """Signature kernels from increment products gram[p,i,j] = <dx_i, dy_j> on the GPU.

    order: one solve at a fixed order and `precision`. `error` then only reflects local truncation and
        roundoff and can be far too small when the kernel is the result of heavy cancellation.
    tol: adaptive. Each pair is solved forward and, at another order, with both paths reversed, which
        leaves the exact kernel unchanged but not the numerical error; their gap gives `error`. Pairs above `tol` are
        re-solved at higher order, then on subdivided tiles, and finally all of that in double-single.
        Anything still unresolved is returned with `error > tol`.
    precision: "comp" (float32 with compensated updates) or "ds" (double-single, about 48 bits).
    start: tensor (pairs,), order to try first in adaptive mode (rounded to one available). Only affects speed.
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
            return f(lambda tasks: _run_all(hi, tasks, lanes, "ds", lo), part)
        return _merge([one(part) for part in chunks(idx)])

    with torch.cuda.device(dev):
        if tol is None:
            if gram.dtype == torch.float64:
                m, e, trunc, _, rnd = _run(gram, everything, order, dyadic, False, lanes)
            elif precision == "comp":
                m, e, trunc, _, rnd = _run(gram, everything, order, dyadic, False, lanes, "comp")
            else:
                m, e, trunc, _, rnd = in_ds(everything, lambda run_all, part: run_all(
                    [(torch.arange(part.numel(), dtype=torch.int32, device=dev), order, dyadic, False)])[0])
            return Result(m, e, torch.exp2(trunc) + torch.exp2(rnd),
                          torch.full_like(everything, order), torch.full_like(everything, dyadic),
                          torch.full_like(everything, precision == "ds", dtype=torch.bool))
        plan = [(o, 0) for o in ORDERS[gram.dtype]] + [(16, d) for d in range(1, max_dyadic + 1)]
        # same length, so that a stage of one is a stage of the other
        plan_ds = plan[:5] + [(10, 1)] + plan[6:] if max_dyadic else plan
        orders = torch.tensor([o - 1. for o in ORDERS[gram.dtype][1:]], dtype=torch.float64, device=dev)
        stage = torch.zeros(n, dtype=torch.int64, device=dev) if start is None else torch.bucketize(start.double().contiguous(), orders)
        ds = torch.zeros(n, dtype=torch.bool, device=dev)
        if precision == "comp":
            *out, stage = _adaptive(lambda tasks: _run_all(gram, tasks, lanes, "comp"), n, tol, plan, "comp", dev, stage)
            todo = everything[out[2] > tol]
        else:
            out, todo = [torch.zeros(n, dtype=t, device=dev) for t in (torch.float64, torch.int32, torch.float64, torch.int32, torch.int32)], everything
        if todo.numel():
            new = in_ds(todo, lambda run_all, part: _adaptive(run_all, part.numel(), tol, plan_ds, "ds", dev, stage[part.long()])[:-1])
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
        if kw.get("tol") is not None:
            kw.setdefault("start", _predict_order(x, y, kw["tol"]))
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

    parts = [sig_kernel(x[a], y[b], **kw) for a, b in zip(i.split(chunk), j.split(chunk))]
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
