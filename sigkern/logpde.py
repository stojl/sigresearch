"""Signature kernels of long paths from the degree-2 log-PDE. See csrc/logpde.cu for the equations.

Each path is cut into intervals, and on each interval only its increment and Levy area are kept. That
approximates the kernel of the piecewise-linear path; the error falls as the intervals get shorter.

What the approximation loses from the kernel's level-3 term is known exactly and added back. The error
is estimated from the gaps between successive resolutions and from the size of what was lost at level 3.
The latter is essential: motion too fast for every resolution tried, such as small loops, loses the same
at each of them, so they agree on a wrong value. benchmarks/calibrate_logpde.py measures how often the
estimate is wrong.
"""
import ctypes
import math
from typing import NamedTuple

import torch

from . import _lib, sig_kernel

DIMS = (2, 3, 4, 6, 8)   # compiled path dimensions


class LogPDEResult(NamedTuple):
    mantissa: torch.Tensor   # float64; the kernel is mantissa * 2**exponent
    exponent: torch.Tensor
    error: torch.Tensor      # estimated relative error (statistical, not a bound)
    intervals: torch.Tensor  # intervals of the longer path that were used; 0 where the full solver was

    @property
    def value(self):
        return torch.ldexp(self.mantissa, self.exponent)

    @property
    def log_abs(self):
        return self.mantissa.abs().log() + self.exponent * math.log(2)


def _outer_sum(p, q):
    """sum_k p_k (x) q_k over the last dimension; one factor is a vector, the other a matrix, per k.
    One reduction per vector entry: much faster in float64 than a matrix product of this thin shape."""
    if q.dim() == 3:
        return torch.stack([(p * q[:, None, None, l]).sum(-1) for l in range(q.shape[1])], 3)
    return torch.stack([(p[:, i, None, None] * q).sum(-1) for i in range(p.shape[1])], 1)


class _Path:
    """Prefix sums from which the log-signature of any interval follows by two lookups.
    float64, with the position along the path as the last dimension, where scans are fast."""

    def __init__(self, x, dim):
        h = x.double().diff(dim=1).mT
        h = torch.nn.functional.pad(h, (0, 0, 0, dim - h.shape[1])).contiguous()
        zero = lambda t: torch.nn.functional.pad(t.cumsum(-1), (1, 0))
        self.h = h
        self.X = zero(h)                                                        # (B, d, L+1)
        self.C = zero(self.X[:, :, None, :-1] * h[:, None])                     # (B, d, d, L+1): sum X_k (x) dx_k
        # Intervals get equal shares of this weight. Arc length puts more of them where the path moves
        # more; the constant part keeps enough of them on smooth paths, where even spacing is best.
        w = h.norm(dim=1)
        self.w = .75 * w / w.mean(1, keepdim=True).clamp(min=1e-300) + .25

    def nodes(self, idx, n):
        """Prefix sums at the ends of at most n intervals. Empty intervals are dropped, so a jump that exceeds
        a share gets an interval of its own and the count can come out below n."""
        w = self.w[idx]
        L, d = w.shape[1], self.X.shape[1]
        cum = w.cumsum(1)
        mid = (cum - w / 2) / cum[:, -1:]
        q = torch.arange(1, n, device=w.device, dtype=w.dtype) / n
        cut = torch.searchsorted(mid.contiguous(), q.expand(len(w), -1).contiguous())
        cut = torch.nn.functional.pad(torch.nn.functional.pad(cut, (1, 0)), (0, 1), value=L)
        cut[:, 1:] = torch.where(cut[:, 1:] == cut[:, :-1], L, cut[:, 1:])
        cut = cut.sort(1).values
        e = cut[:, :int((cut < L).sum(1).max()) + 1]
        return (self.X[idx].gather(2, e[:, None].expand(-1, d, -1)),
                self.C[idx].gather(3, e[:, None, None].expand(-1, d, d, -1)))

    def level3(self):
        """Level 3 of the path's signature."""
        h = self.h
        hh = h[:, :, None] * h[:, None]
        S2 = self.C + torch.nn.functional.pad(.5 * hh.cumsum(-1), (1, 0))
        return _outer_sum(S2[..., :-1] + hh / 6, h) + .5 * _outer_sum(self.X[..., :-1], hh)

    def coarsen(self, idx, n, S3):
        """At most n intervals: increments (B,n,d) and areas (B,n,d,d) in float32, and what keeping only those
        loses from level 3 of the signature."""
        X, C = self.nodes(idx, n)
        x, a = X[..., :-1], X.diff(dim=-1)
        T = C.diff(dim=-1) - x[:, :, None] * a[:, None]
        A = .5 * (T - T.transpose(1, 2))
        # the symmetric part of level 2 is x x / 2, the antisymmetric part is that of C
        S2 = .5 * (x[:, :, None] * x[:, None] + (C - C.transpose(1, 2))[..., :-1])
        aa = a[:, :, None] * a[:, None]
        lost = S3[idx] - _outer_sum(S2 + aa / 6 + .5 * A, a) - _outer_sum(x, .5 * aa + A) - .5 * _outer_sum(a, A)
        return (a.permute(0, 2, 1).float().contiguous(), A.permute(0, 3, 1, 2).float().contiguous()), lost


def _solve(a, A, v, B, order, lanes=64):
    """Returns mantissa, exponent, log2 of the estimated relative series truncation."""
    n, R, d = a.shape; C = v.shape[1]; dev = a.device
    lanes = min(lanes, getattr(_lib, f"logpde_lanes_{order}_{d}")() // 32 * 32)
    strips = -(-R // lanes)
    front = torch.empty(n, C, (order + 1) * (1 + d), device=dev)
    front_e, prog = torch.empty(n, C, dtype=torch.int32, device=dev), torch.zeros(strips, n, dtype=torch.int32, device=dev)
    mant, expo = torch.empty(n, device=dev), torch.empty(n, dtype=torch.int32, device=dev)
    st = torch.empty(strips, n, 2, device=dev)
    p = lambda t: ctypes.c_void_p(t.data_ptr())
    err = getattr(_lib, f"logpde_{order}_{d}")(p(a), p(A), p(v), p(B), n, R, C, lanes, p(front), p(front_e), p(prog), p(mant), p(expo), p(st))
    if err:
        raise RuntimeError(f"CUDA error {err}")
    st = st.amax(0).double(); mant = mant.double()
    return mant, expo, torch.maximum(st[:, 0] - mant.abs().log2() - expo, st[:, 1])


def log_pde_kernel(x, y, tol, fallback=True):
    """Kernels of paired long paths x: (pairs, L1, d), y: (pairs, L2, d), CUDA float32, to relative error `tol`.

    Meant for long, moderate paths and tol around 1e-2 to 1e-4. Resolution is doubled until the estimated
    error meets `tol`. Pairs that will not get there cheaply are solved by `sig_kernel(tol=tol)`, or with
    `fallback=False` returned with `error > tol`.
    """
    if x.dim() != 3 or y.dim() != 3 or x.shape[::2] != y.shape[::2] or x.dtype != torch.float32 or y.dtype != torch.float32 \
            or not (x.is_cuda and x.device == y.device) or 0 in x.shape or min(x.shape[1], y.shape[1]) < 2:
        raise ValueError("x and y must be float32 CUDA tensors (pairs, length >= 2, d) with equal pairs, d and device")
    n, dev = len(x), x.device
    mant, error = torch.zeros(n, dtype=torch.float64, device=dev), torch.full((n,), math.inf, dtype=torch.float64, device=dev)
    expo, used = (torch.zeros(n, dtype=torch.int32, device=dev) for _ in range(2))
    with torch.cuda.device(dev):
        if x.shape[2] <= DIMS[-1]:
            dim = next(d for d in DIMS if d >= x.shape[2])
            step = max(1, (1 << 29) // (8 * dim * dim * (x.shape[1] + y.shape[1])))      # prefix sums <= 512 MiB
            for i in range(0, n, step):
                s = slice(i, i + step)
                mant[s], expo[s], error[s], used[s] = _adaptive(x[s], y[s], dim, tol)
        todo = (~(error <= tol)).nonzero()[:, 0]
        if fallback and todo.numel():
            step = max(1, (4 << 30) // (4 * x.shape[1] * y.shape[1]))                    # increment products <= 4 GiB
            for j in todo.split(step):
                r = sig_kernel(x[j], y[j], tol=tol)
                mant[j], expo[j], error[j], used[j] = r.mantissa, r.exponent, r.error, 0
    return LogPDEResult(mant, expo, error, used)


def _adaptive(x, y, dim, tol):
    n, dev = len(x), x.device
    X, Y = _Path(x, dim), _Path(y, dim)
    SX, SY = X.level3(), Y.level3()
    dot = lambda p, q: (p * q).sum((1, 2, 3))
    norm = lambda p: dot(p, p).sqrt()
    nX, nY = norm(SX), norm(SY)
    # level 4 of a kernel is about (length product) / 16 times level 3, and 36 |SX| |SY| is that product cubed
    # for straight lines; 3 is from calibration
    beyond = 3 * ((36 * nX * nY) ** (1 / 3) / 16).clamp(max=1)
    L = max(x.shape[1], y.shape[1]) - 1
    # segments per interval, coarse to fine; beyond the last, the full solver is about as fast
    finest = 4 if dim <= 4 else 8
    levels = [finest << k for k in range(20) if L // (finest << k) >= (8 if k < 3 else 32)][::-1]
    mant, error = torch.zeros(n, dtype=torch.float64, device=dev), torch.full((n,), math.inf, dtype=torch.float64, device=dev)
    expo, used = (torch.zeros(n, dtype=torch.int32, device=dev) for _ in range(2))
    gap = torch.full((n,), math.inf, dtype=torch.float64, device=dev)
    high = torch.zeros(n, dtype=torch.bool, device=dev)          # use series order 8
    last = torch.full((n,), math.inf, dtype=torch.float64, device=dev)       # truncation one level up
    idx = torch.arange(n, device=dev)
    for step, m in enumerate(levels):
        nx, ny = (max(1, -(-(z.shape[1] - 1) // m)) for z in (x, y))
        k, e, trunc = (torch.empty(len(idx), dtype=t, device=dev) for t in (torch.float64, torch.int32, torch.float64))
        (sx, lx), (sy, ly) = X.coarsen(idx, nx, SX), Y.coarsen(idx, ny, SY)
        for order in (4, 8):
            j = (high[idx] == (order == 8)).nonzero()[:, 0]
            if j.numel():
                k[j], e[j], trunc[j] = _solve(*(t[j] for t in sx + sy), order)
        lost = dot(SX[idx], SY[idx]) - dot(SX[idx] - lx, SY[idx] - ly)
        k = k + torch.ldexp(lost, -e)
        g = (k - torch.ldexp(mant[idx], expo[idx] - e)).abs() / k.abs() if step else torch.full_like(k, math.inf)
        est = torch.maximum(torch.maximum(2 * g, gap[idx] / 2), torch.maximum(lost.abs(), torch.ldexp(lost.abs(), -e) / k.abs()))
        rest = beyond[idx] * (norm(lx) * nY[idx] + nX[idx] * norm(ly))         # levels 4 and up, not corrected
        est = torch.maximum(est, torch.ldexp(rest, -e) / k.abs())
        est = torch.nan_to_num(torch.maximum(est, trunc.exp2()), nan=math.inf)
        mant[idx], expo[idx], error[idx], gap[idx], used[idx] = k, e, est, g, max(nx, ny)
        # Shorter intervals normally reduce truncation. Where they do not, as with a jump that already has its
        # own interval, raise the order.
        high[idx] |= ~(trunc.exp2() <= tol) & (trunc > last[idx] - 2)
        last[idx] = trunc
        # give up early on pairs that would miss tol even if each doubling gained a factor 4 (2 is typical for rough paths)
        left = len(levels) - 1 - step
        idx = idx[(est > tol) & ((step < 2) | (est <= tol * 4. ** left))]
        if not idx.numel():
            break
    return mant, expo, error, used
