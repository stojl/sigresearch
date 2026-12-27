"""float32 time against true error, sigkern vs pySigLib. Run alone on the GPU."""
import os, sys, time, statistics, importlib.metadata, torch, pysiglib as ps
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sigkern as sk
def ms(f):
    ts, t0 = [], time.time()
    for i in range(16):
        torch.cuda.synchronize(); t = time.perf_counter(); r = f(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
        if i > 4 and time.time() - t0 > .8: break
    return 1e3 * statistics.median(ts[1:]), r
print("pysiglib", importlib.metadata.version("pysiglib"), torch.cuda.get_device_name())
torch.manual_seed(0)
for B, L, s in ((128, 1024, 1.), (128, 1024, 4.), (1024, 256, 1.), (1024, 256, 4.), (1, 4096, 1.), (8, 2048, 1.)):
    x, y = [torch.randn(B, L, 8, device="cuda").cumsum(1) * s / (8 * L)**.5 for _ in "ab"]
    ref = sk.sig_kernel(x.double(), y.double(), order=20)
    def show(name, f):
        t, r = ms(f)
        e = (torch.ldexp(r.mantissa, r.exponent - ref.exponent) if isinstance(r, sk.Result) else torch.ldexp(r.double(), -ref.exponent)) / ref.mantissa - 1
        x = f"  flagged {int((r.error > float(name.split()[-1])).sum())} orders {r.order.unique().tolist()} ds {int(r.ds.sum())}" if name.startswith("sigkern tol") else ""
        print(f"  {name:20}{t:9.2f} ms   max err {e.abs().max():.0e}  median {e.abs().median():.0e}{x}", flush=True)
    print(f"B={B} L={L} scale={s}")
    for d in (0, 2): show(f"pysiglib FD {d}", lambda: ps.sig_kernel(x, y, dyadic_order=d))
    for o in (8, 12): show(f"pysiglib poly {o}", lambda: ps.sig_kernel(x, y, method="polynomial", order=o))
    for o in (8, 12): show(f"sigkern order {o}", lambda: sk.sig_kernel(x, y, order=o))
    show("  same, 256 lanes", lambda: sk.sig_kernel(x, y, order=12, lanes=256))
    show("sigkern ds 12", lambda: sk.sig_kernel(x, y, order=12, precision="ds"))
    show("sigkern tol 1e-4", lambda: sk.sig_kernel(x, y, tol=1e-4))
    show("sigkern tol 1e-6", lambda: sk.sig_kernel(x, y, tol=1e-6))
