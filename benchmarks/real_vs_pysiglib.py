"""sig_kernel against pySigLib on real series (see experiments/real_data.py for data and scaling). Run alone on the GPU.

usage: real_vs_pysiglib.py [--gram] DATA_DIR NAME[:count]...
Pairs by default; with --gram the Gram matrix of the first `count` series, all entries judged.
"ok" is the share of pairs with true error <= tol. pySigLib has no error estimate, so its settings are judged with
hindsight: the last line per tolerance picks the fastest one that is ok on at least 99 % of pairs.
"""
import importlib.metadata, os, sys, torch, pysiglib as ps
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R, os.path.join(R, "experiments")]
from real_data import D, ms, prepare, sk
TOLS = (1e-2, 1e-4)


def by_pairs(X, **kw):
    """Gram matrix from pySigLib's pair function on one triangle, which can be faster than its Gram function."""
    i, j = torch.triu_indices(len(X), len(X), device=D); out = X.new_empty(len(X), len(X))
    v = torch.cat([ps.sig_kernel(X[a], X[b], **kw) for a, b in zip(i.split(256), j.split(256))])
    out[i, j] = v; out[j, i] = v
    return out


GRAM = "--gram" in sys.argv
if GRAM: sys.argv.remove("--gram")
print("pysiglib", importlib.metadata.version("pysiglib"), torch.cuda.get_device_name())
for arg in sys.argv[2:]:
    name, _, cap = arg.partition(":")
    x, size, i, j = prepare(sys.argv[1], name)
    if cap: i, j = i[:int(cap)], j[:int(cap)]
    if GRAM: x = x[:int(cap or 24)]
    n, L, d = x.shape; B = n * n if GRAM else len(i); wins = []
    print(f"{name}: length {L}, d {d}, " + (f"{n} x {n} Gram matrix" if GRAM else f"{B} pairs"))
    for s in (1., 2., 4.):
        z = (x * s / size).float(); X, Y = (z, z) if GRAM else (z[i], z[j]); Xd = X.double(); Yd = Xd if GRAM else Y.double()
        ps_k = ps.sig_kernel_gram if GRAM else ps.sig_kernel
        our_k = (lambda a, b, **kw: sk.sig_gram(a, **kw)) if GRAM else sk.sig_kernel
        step = max(1, (3 << 30) // (8 * L * L)); q = []
        for f in (lambda t: t, lambda t: t.flip(1)):      # reversed paths: same kernel, independent errors
            p = [our_k(f(Xd[k:k + step]), f(Yd[k:k + step]), order=20, dyadic=1) for k in range(0, 1 if GRAM else B, step)]
            q.append([torch.cat([getattr(r, a) for r in p]) for a in ("mantissa", "exponent")])
        (rm, re), (qm, qe) = q
        good = (torch.ldexp(qm, qe - re) / rm - 1).abs() < 1e-6
        logk = (rm.abs().log2() + re)[good]
        print(f"  s={s:g}  reference reliable on {int(good.sum())}/{B}; |K| from 2^{logk.min():.0f} to 2^{logk.max():.0f} (float32 ends at 2^128)")
        runs = {}
        def add(label, f):
            try: t, r = ms(f, 2 if L < 5000 and not GRAM else 1)
            except RuntimeError as e: print(f"    {label:22} failed: {str(e).splitlines()[0][:80]}"); torch.cuda.empty_cache(); return
            ours = isinstance(r, sk.Result)
            v = torch.ldexp(r.mantissa, r.exponent - re) if ours else torch.ldexp(r.double(), -re)
            e = torch.nan_to_num((v / rm - 1).abs(), nan=float("inf"))[good]
            ok = [(e <= t_).double().mean().item() for t_ in TOLS]; runs[label] = (t, ok)
            extra = ""
            if ours and "tol" in label:
                tol = float(label.split()[-1]); a = (r.error <= tol)[good]; extra = f"  flagged {int((~a).sum())}, wrong but unflagged {int((a & (e > tol)).sum())}"
            print(f"    {label:22}{t:9.1f} ms   median err {e.median():.0e}  ok at 1e-2 {ok[0]:4.0%}  at 1e-4 {ok[1]:4.0%}{extra}", flush=True)
        for k in (0, 1, 2) + ((3,) if L < 3000 and not GRAM else ()): add(f"ps FD {k}", lambda: ps_k(X, Y, dyadic_order=k))
        for o in (4, 8) if GRAM else (4, 8, 12, 16): add(f"ps poly {o}", lambda: ps_k(X, Y, method="polynomial", order=o))
        for o in (8,) if GRAM else (8, 16): add(f"ps poly {o} f64", lambda: ps_k(Xd, Yd, method="polynomial", order=o))
        if GRAM:
            for o in (4, 8): add(f"ps poly {o} by pairs", lambda: by_pairs(X, method="polynomial", order=o))
            add("ps poly 8 f64 by pairs", lambda: by_pairs(Xd, method="polynomial", order=8))
        add("sigkern order 8", lambda: our_k(X, Y, order=8))
        for tol in TOLS: add(f"sigkern tol {tol:.0e}", lambda: our_k(X, Y, tol=tol))
        for m, tol in enumerate(TOLS):
            c = min(((t, l) for l, (t, ok) in runs.items() if l.startswith("ps") and ok[m] >= .99), default=None)
            t, ok = runs[f"sigkern tol {tol:.0e}"]
            wins.append(f"  s={s:g} tol {tol:.0e}: pySigLib with hindsight " + (f"{c[1]} {c[0]:.1f} ms" if c else "none suffices") + f"; sigkern {t:.1f} ms, ok {ok[m]:.0%}" + (f"; ratio {c[0] / t:.2f}" if c else ""))
    print("  SUMMARY", *wins, sep="\n  ")
