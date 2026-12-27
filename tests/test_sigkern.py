import math, os, sys
import pytest, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sigkern as sk


def bessel(z):
    """sum z^n/(n!)^2 : the kernel of two straight lines whose increments have inner product z."""
    return math.fsum(z**n / math.factorial(n)**2 for n in range(60))


def pairs(b, l1, l2, s, seed=0):
    g = torch.Generator("cuda").manual_seed(seed)
    f = lambda l: torch.randn(b, l, 3, device="cuda", generator=g) * s / l**.5
    return torch.bmm(f(l1), f(l2).mT)


def rel(a, b):
    return (torch.ldexp(a.mantissa, a.exponent - b.exponent) / b.mantissa - 1).abs()


@pytest.mark.parametrize("z", [4., -4., 0., -1.])
@pytest.mark.parametrize("shape", [(1, 1), (7, 3), (300, 40)])
def test_straight_lines(z, shape):
    g = torch.full((2, *shape), z / (shape[0] * shape[1]), device="cuda")
    v = sk.solve_increments(g, order=12).value
    assert torch.allclose(v, torch.full_like(v, bessel(z)), rtol=2e-5, atol=1e-6)


@pytest.mark.parametrize("shape", [(1, 200), (200, 1), (255, 31), (256, 256), (257, 300), (600, 500)])
@pytest.mark.parametrize("lanes", [32, 96, 256])
def test_shapes_and_lanes_match_reference(shape, lanes):
    g = pairs(5, *shape, 1.)
    assert rel(sk.solve_increments(g, order=12, lanes=lanes), sk.solve_increments(g.double(), order=20)).max() < 2e-5


def test_transpose_symmetry_and_subdivision():
    g = pairs(8, 50, 90, 1.); a = sk.solve_increments(g, order=12)
    assert rel(sk.solve_increments(g.mT, order=12), a).max() < 1e-5
    assert rel(sk.solve_increments(g, order=8, dyadic=2), a).max() < 1e-5


def test_no_overflow_beyond_float32_range():
    x = torch.randn(4, 200, 3, device="cuda"); g = torch.bmm(x, x.mT)
    a, b = sk.solve_increments(g, order=16, dyadic=1), sk.solve_increments(g.double(), order=20, dyadic=1)
    assert (b.log_abs > 1.5 * math.log(3.4e38)).all()
    assert rel(a, b).max() < 1e-3


def test_adaptive_meets_tol_or_flags():
    g = torch.cat([pairs(200, 40, 40, s) for s in (.3, 1., 3.)])
    r, ref = sk.solve_increments(g, tol=1e-4), sk.solve_increments(g.double(), order=20, dyadic=1)
    ok = r.error <= 1e-4
    assert ok.double().mean() > .9 and rel(r, ref)[ok].max() < 1e-3
    assert r.order.unique().numel() > 1


def test_unresolvable_pair_is_flagged():
    z = -2000.  # J0(89): sums terms ~1e37 on one tile, hopeless in float32
    r = sk.solve_increments(torch.full((1, 1, 1), z, device="cuda"), tol=1e-4)
    assert r.error.item() > 1e-4


def test_bad_arguments():
    g = torch.zeros(1, 2, 2, device="cuda")
    for bad in (dict(), dict(order=5), dict(order=8, tol=1e-3)):
        with pytest.raises(ValueError):
            sk.solve_increments(g, **bad)
    with pytest.raises(ValueError):
        sk.solve_increments(g.cpu(), order=8)


@pytest.mark.parametrize("b,l,lanes", [(64, 2048, 32), (3000, 300, 64), (2, 9000, 32)])
def test_many_more_strips_than_fit_on_the_gpu(b, l, lanes):
    """Strips wait on earlier strips; thousands queued must neither deadlock nor read stale edges."""
    g = pairs(b, l, l, 1.); a = sk.solve_increments(g, order=8, lanes=lanes)
    for _ in range(3):
        r = sk.solve_increments(g, order=8, lanes=lanes)
        assert torch.equal(r.mantissa, a.mantissa) and torch.equal(r.exponent, a.exponent)
    assert rel(sk.solve_increments(g, order=8), a).max() < 1e-2


def paths(b, l, s):
    g = torch.Generator("cuda").manual_seed(5)
    return (torch.randn(b, l, 3, device="cuda", generator=g) * s / l**.5).cumsum(1)


def test_double_single_resolves_cancellation():
    """x against -x cancels heavily; compare with float64 on the exact products of the float32 paths."""
    x = paths(200, 100, 3.); xd = x.double().diff(dim=1)
    ref = sk.solve_increments(-torch.bmm(xd, xd.mT), order=20)
    plain, ds = (rel(sk.sig_kernel(x, -x, order=16, precision=p), ref) for p in ("comp", "ds"))
    assert ds.max() < 1e-8 and plain.max() > 1e3 * ds.max()


def test_double_single_lines_against_closed_form():
    j0_20 = bessel(-100.)  # from terms of size 1e7, so the double sum is good to 1e-7
    g = torch.full((1, 32, 32), -100 / 1024, device="cuda")
    assert abs(sk.solve_increments(g, order=16, precision="ds").value.item() / j0_20 - 1) < 1e-6


@pytest.mark.parametrize("z", [-100., -200., -400., -900., -2500.])
@pytest.mark.parametrize("n", [1, 32, 100])
def test_symmetric_grids_do_not_fool_the_error_estimate(z, n):
    """The grid equals its own reversal, and for large |z| even 48 bits cannot resolve J0(2 sqrt|z|)."""
    mpmath = pytest.importorskip("mpmath")
    r = sk.solve_increments(torch.full((1, n, n), z / n**2, device="cuda"), tol=1e-4)
    with mpmath.workdps(40):
        rho = mpmath.mpf(float(torch.tensor(z / n**2)))      # the value actually stored in float32
        true = float(abs(mpmath.mpf(r.mantissa.item()) * mpmath.mpf(2)**r.exponent.item()
                         / mpmath.besselj(0, 2 * mpmath.sqrt(-rho * n**2)) - 1))
    assert true < 1e-3 or r.error.item() > 1e-4


def test_adaptive_switches_to_double_single_only_where_needed():
    x = torch.cat([paths(50, 100, .3), paths(50, 100, 4.)]); y = torch.cat([x[:50], -x[50:]])
    xd, yd = x.double().diff(dim=1), y.double().diff(dim=1)
    r = sk.sig_kernel(x, y, tol=1e-5)
    assert not r.ds[:50].any() and r.ds[50:].any()
    assert (r.error <= 1e-5).all()
    assert rel(r, sk.solve_increments(torch.bmm(xd, yd.mT), order=20)).max() < 1e-5


@pytest.mark.parametrize("order", sk.ORDERS[torch.float32])
@pytest.mark.parametrize("precision", ["comp", "ds"])
def test_oversized_blocks_are_clamped(order, precision):
    g = pairs(3, 700, 90, .5)
    a, b = (sk.solve_increments(g, order=order, precision=precision, lanes=l) for l in (1024, 64))
    assert rel(a, b).max() < 1e-4
