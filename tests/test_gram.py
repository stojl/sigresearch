import math, os, sys
import pytest, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sigkern as sk


def paths(n, l, s, seed, d=3):
    g = torch.Generator("cuda").manual_seed(seed)
    return (torch.randn(n, l, d, device="cuda", generator=g) * s / (l * d) ** .5).cumsum(1)


def rel(a, b):
    return (torch.ldexp(a.mantissa, a.exponent - b.exponent) / b.mantissa - 1).abs()


def loop(x, y, **kw):
    rows = [sk.sig_kernel(x[i:i + 1].expand(len(y), -1, -1), y, **kw) for i in range(len(x))]
    return sk.Result(*(torch.stack(v) for v in zip(*rows)))


@pytest.mark.parametrize("max_bytes", [1, 200_000, 2 << 30])      # one pair, a few pairs, everything at once
def test_rectangular_matches_pairs(max_bytes):
    x, y = paths(7, 60, 2., 0), paths(5, 90, 2., 1)
    r, ref = sk.sig_gram(x, y, order=8, max_bytes=max_bytes), loop(x, y, order=8)
    assert r.value.shape == (7, 5) and torch.equal(r.mantissa, ref.mantissa) and torch.equal(r.exponent, ref.exponent)


@pytest.mark.parametrize("max_bytes", [200_000, 2 << 30])
def test_symmetric_gram(max_bytes):
    x = paths(20, 70, 2., 2); r = sk.sig_gram(x, tol=1e-5, max_bytes=max_bytes)
    assert all(torch.equal(v, v.mT) for v in r)
    ref = loop(x.double(), x.double(), order=20)
    assert (r.error <= 1e-5).all() and rel(r, ref).max() < 1e-5
    assert torch.linalg.eigvalsh(r.value).min() > -1e-4 * r.value.diagonal().max()


def test_mixed_difficulty():
    """Easy pairs first, hard ones later, and the reverse."""
    x = torch.cat([paths(16, 80, .3, 3), paths(16, 80, 6., 4)]); ref = sk.sig_gram(x.double(), order=20, dyadic=1)
    for z, t in ((x, ref), (x.flip(0), sk.Result(*(v.flip(0, 1) for v in ref)))):
        r = sk.sig_gram(z, tol=1e-4, max_bytes=40 * 4 * 80 * 80)
        assert (r.error <= 1e-4).all() and rel(r, t).max() < 1e-4


def test_normalized():
    x, y = paths(6, 80, 2., 5), paths(4, 50, 2., 6)
    k, kx, ky = (loop(a.double(), b.double(), order=20).value for a, b in ((x, y), (x, x), (y, y)))
    r = sk.sig_gram(x, y, tol=1e-5, normalize=True)
    assert torch.allclose(r.value, k / (kx.diagonal()[:, None] * ky.diagonal()).sqrt(), rtol=3e-5)
    s = sk.sig_gram(x, tol=1e-5, normalize=True).value
    assert torch.allclose(s.diagonal(), torch.ones_like(s.diagonal()), rtol=1e-12)
    assert torch.allclose(s, kx / (kx.diagonal()[:, None] * kx.diagonal()).sqrt(), rtol=3e-5)


def test_normalized_is_finite_where_kernels_overflow_float64():
    x = paths(4, 400, 1., 7) * 60; raw = sk.sig_gram(x, order=16, dyadic=1)
    assert (raw.log_abs.diagonal() > 1.1 * math.log(sys.float_info.max)).all() and raw.value.isinf().any()
    s = sk.sig_gram(x, order=16, dyadic=1, normalize=True).value
    assert s.isfinite().all() and (s.abs() < 1 + 1e-6).all()


def test_bad_arguments():
    x = paths(3, 20, 1., 8)
    for bad in (lambda: sk.sig_gram(x, x[..., :2], order=8), lambda: sk.sig_gram(x[0], order=8), lambda: sk.sig_gram(x), lambda: sk.sig_gram(x[:0], order=8)):
        with pytest.raises(ValueError):
            bad()


def test_zero_tolerance_flags_everything():
    x = torch.randn(3, 20, 2, device="cuda").cumsum(1) / 10
    r = sk.sig_gram(x, tol=0.)
    assert (r.error > 0).all() and r.value.isfinite().all()
