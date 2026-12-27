"""How small can a linear model of one fixed path y be, if x -> K(x, y) is to be read off it?

A size-r model gives K(x*w, y) = <right_w, left_x> with r-vectors (x*w: x followed by w), so the matrix over
prefixes x and suffixes w has rank <= r. The truncated SVD is the best rank-r matrix in Frobenius norm, so it bounds from
below the RMS error of ANY such model on these paths, balanced truncation included. Real models can only be worse.
Also times applying a size-r model on the GPU (generic torch loop, not an optimised kernel).
"""
import math, time, torch
from log_pde import D, paths, sk

N, H, L = 160, 128, 256          # prefixes = suffixes, segments per half, segments of y
RANKS = (5, 10, 30, 60, 100)


def hankel(kind, d, s, seed):
    g = torch.Generator(D).manual_seed(seed)
    x, w = (paths(kind, N, H, d, s / 2 ** .5, g) for _ in "ab"); y = paths(kind, 1, L, d, s, g)[0]
    gx, gw = ((z @ y.mT).float() for z in (x, w)); rows = []
    for i in range(0, N, 8):
        n = len(gx[i:i + 8])
        G = torch.cat([gx[i:i + 8, None].expand(n, N, H, L), gw[None].expand(n, N, H, L)], 2).reshape(n * N, 2 * H, L)
        rows.append(sk.solve_increments(G, order=8).value.reshape(n, N))
    return torch.cat(rows)


if __name__ == "__main__":
    print("best possible rank-r model: RMS error / RMS kernel, median over 4 paths y; r(1e-2), r(1e-3): smallest sufficient size")
    print(f"{'':22}" + "".join(f"{'r='+str(r):>9}" for r in RANKS) + f"{'r(1e-2)':>9}{'r(1e-3)':>9}{'median rel err at r=30':>25}")
    for kind, d, s in [(k, d, s) for k in ("bm", "smooth", "loops") for d in (3, 8) for s in (1., 3., 6.)]:
        es, meds = [], []
        for seed in range(4):
            M = hankel(kind, d, s, seed); U, S, V = torch.linalg.svd(M)
            es.append((S.square().flip(0).cumsum(0).flip(0) / S.square().sum()).sqrt())      # es[r]: error at rank r
            meds.append((((U[:, :30] * S[:30]) @ V[:30]) / M - 1).abs().median())
        e = torch.stack(es).median(0).values
        need = lambda t: int((e > t).sum())
        print(f"{kind+' d='+str(d)+' s='+format(s,'g'):22}" + "".join(f"{e[r]:9.0e}" for r in RANKS) + f"{need(1e-2):9d}{need(1e-3):9d}{torch.stack(meds).median():25.0e}", flush=True)
    print(f"(N={N}: needs near {N} mean 'at least this many')\n\napplying the model, 4 Taylor terms per segment, d=3, 512 segments timed; us per pair per 1000 segments")
    for r in (30, 100):
        for B in (1024, 16384):
            A = torch.randn(3, r, r, device=D) / r; dx = torch.randn(512, B, 3, device=D) * .01; z = torch.ones(B, r, device=D)
            def go(z):
                for v in dx:
                    term = z
                    for j in range(1, 5):
                        term = ((term @ A.permute(1, 0, 2).reshape(r, 3 * r)).view(B, 3, r) * v[:, :, None]).sum(1) / j; z = z + term
                return z
            go(z); torch.cuda.synchronize(); t = time.perf_counter(); go(z); torch.cuda.synchronize()
            print(f"  r={r} batch={B}: {(time.perf_counter() - t) / B / .512 * 1e6:.1f}")
