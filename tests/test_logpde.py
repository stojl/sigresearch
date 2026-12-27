import math, os, sys
import pytest, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sigkern as sk
from sigkern.logpde import _Path, _solve
D = "cuda"


def bm(b, l, d, s, seed=0):
    g = torch.Generator(D).manual_seed(seed)
    return (torch.randn(b, l, d, device=D, generator=g) * s / (l * d) ** .5).cumsum(1)


def rel(a, b):
    return (torch.ldexp(a.mantissa, a.exponent - b.exponent) / b.mantissa - 1).abs()


def tensor_signature(a, A, depth):
    """Signature of the path with log-signature steps a + A, in the tensor algebra."""
    d = a.shape[1]
    S = [torch.ones(1, dtype=torch.float64)] + [torch.zeros(d ** k, dtype=torch.float64) for k in range(1, depth + 1)]
    for ai, Ai in zip(a, A):
        term, out = S, list(S)
        for j in range(1, depth + 1):
            term = [((torch.outer(term[k - 1], ai).flatten() if k >= 1 else 0 * term[k])
                     + (torch.outer(term[k - 2], Ai.flatten()).flatten() if k >= 2 else 0)) / j for k in range(depth + 1)]
            out = [p + q for p, q in zip(out, term)]
        S = out
    return S


@pytest.mark.parametrize("d,depth", [(2, 14), (3, 9)])
def test_equations_against_tensor_algebra(d, depth):
    g = torch.Generator().manual_seed(1); rnd = lambda *s: torch.randn(*s, dtype=torch.float64, generator=g)
    paths = [(.3 * rnd(n, d), (lambda z: .2 * (z - z.mT))(rnd(n, d, d))) for n in (3, 4)]
    ref = sum((p * q).sum() for p, q in zip(*(tensor_signature(*p, depth) for p in paths))).item()
    m, e, t = _solve(*(z[None].float().to(D).contiguous() for p in paths for z in p), 8)
    assert abs(math.ldexp(m.item(), e.item()) / ref - 1) < 1e-5
    without = _solve(*(z[None].float().to(D).contiguous() for a, A in paths for z in (a, 0 * A)), 8)
    assert abs(math.ldexp(without[0].item(), without[1].item()) / ref - 1) > 1e-2      # the areas matter


def test_level3_and_intervals():
    x = bm(2, 41, 3, 3.).double(); P = _Path(x, 3); S3 = P.level3(); i = torch.arange(2, device=D)
    h = P.h.permute(0, 2, 1); ref = torch.zeros(2, 3, 3, 3, device=D, dtype=torch.float64)
    s1, s2 = torch.zeros(2, 3, device=D, dtype=torch.float64), torch.zeros(2, 3, 3, device=D, dtype=torch.float64)
    for v in h.unbind(1):
        vv = v[:, :, None] * v[:, None]
        ref = ref + torch.einsum("bij,bk->bijk", s2 + vv / 6, v) + torch.einsum("bi,bjk->bijk", s1, vv) / 2
        s2 = s2 + s1[:, :, None] * v[:, None] + vv / 2; s1 = s1 + v
    assert (S3 - ref).abs().max() < 1e-12
    (a, A), lost = P.coarsen(i, 4000, S3)                # one interval per segment: nothing is lost
    assert a.shape[1] == 40 and lost.abs().max() < 1e-12 and A.abs().max() < 1e-6
    (a, A), lost = P.coarsen(i, 5, S3)
    assert a.shape[1] <= 5 and torch.allclose(a.sum(1), (x[:, -1] - x[:, 0]).float()) and lost.abs().max() > 1e-4


@pytest.mark.parametrize("order", [4, 8])
@pytest.mark.parametrize("d", [2, 3, 4, 6, 8])
def test_without_areas_equals_scalar_solver_for_any_block_size(order, d):
    a, v = (bm(4, l + 1, d, 1.5, l).diff(dim=1).contiguous() for l in (130, 47)); zero = lambda z: torch.zeros(*z.shape, d, device=D)
    ref = sk.solve_increments(a.double() @ v.double().mT, order=20)
    r = [_solve(a, zero(a), v, zero(v), order, lanes=l) for l in (32, 64, 128)]
    assert all(torch.equal(r[0][0], q[0]) and torch.equal(r[0][1], q[1]) for q in r)
    assert (torch.ldexp(r[0][0], r[0][1] - ref.exponent) / ref.mantissa - 1).abs().max() < (1e-4 if order == 4 else 1e-5)


def test_no_overflow_beyond_float32_range():
    x = bm(4, 2049, 3, 1.) * 14
    a, b = sk.log_pde_kernel(x, x, 1e-1, fallback=False), sk.sig_kernel(x.double(), x.double(), order=20, dyadic=1)
    assert (b.log_abs > 1.2 * math.log(3.4e38)).all()
    assert ((a.log_abs / b.log_abs - 1).abs() < .1).all()


@pytest.mark.parametrize("d,l1,l2", [(1, 1500, 900), (3, 2049, 2049), (3, 700, 3000), (5, 1200, 1300), (8, 1025, 1025), (10, 300, 300), (3, 2, 500), (3, 40, 40)])
def test_meets_tolerance(d, l1, l2):
    x, y = bm(24, l1, d, 1., 1), bm(24, l2, d, 1., 2)
    r, ref = sk.log_pde_kernel(x, y, 1e-3), sk.sig_kernel(x.double(), y.double(), order=20)
    assert (r.error <= 1e-3).all() and rel(r, ref).max() < 1e-3
    assert (r.intervals > 0).any() == (min(l1, l2) > 40 or l2 == 500 and l1 == 2) if d <= 8 else (r.intervals == 0).all()


def test_fast_loops_are_not_accepted_on_agreement_alone():
    """Loops below every resolution tried lose the same at each level, so successive results agree on a wrong value."""
    t = torch.linspace(0, 1, 2049, device=D, dtype=torch.float64); ph = 2 * math.pi * 256 * t
    g = torch.Generator(D).manual_seed(0); u, w, v = (torch.randn(16, 1, 3, device=D, dtype=torch.float64, generator=g) for _ in "uwv")
    x = (.05 * (ph.cos()[None, :, None] * u + ph.sin()[None, :, None] * w) + t[None, :, None] * v).float(); y = x.flip(0) + bm(16, 2049, 3, .5)
    ref = sk.sig_kernel(x.double(), y.double(), order=20)
    for tol in (1e-2, 1e-3, 1e-4):
        r = sk.log_pde_kernel(x, y, tol, fallback=False); ok = r.error <= tol
        assert not ok.any() or rel(r, ref)[ok].max() < 2 * tol


def test_jumps_and_hard_pairs():
    x, y = bm(32, 2049, 3, 1., 3), bm(32, 2049, 3, 1., 4)
    x[:8, 1000:] += 3.; y[8:16, 500:] -= 2.; x[16:24] *= 4
    ref = sk.sig_kernel(x.double(), y.double(), order=20, dyadic=1)
    r = sk.log_pde_kernel(x, y, 1e-3)
    assert (r.error <= 1e-3).all() and rel(r, ref).max() < 2e-3
    assert (r.intervals[24:] > 0).all() and (r.intervals[16:24] == 0).any()
    q = sk.log_pde_kernel(x, y, 1e-3, fallback=False)
    assert (q.error > 1e-3).any() and rel(q, ref)[q.error <= 1e-3].max() < 2e-3


def test_degenerate_paths():
    x = bm(3, 600, 3, 1.); r = sk.log_pde_kernel(torch.zeros_like(x), x, 1e-4)
    assert torch.allclose(r.value, torch.ones_like(r.value), atol=1e-6)
    with pytest.raises(ValueError):
        sk.log_pde_kernel(x.double(), x.double(), 1e-3)
    bad = x.clone(); bad[0, 5] = math.nan
    r = sk.log_pde_kernel(bad, x, 1e-3, fallback=False)
    assert not r.error[0] <= 1e-3 and (r.error[1:] <= 1e-3).all()
