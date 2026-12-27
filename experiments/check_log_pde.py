"""The CUDA prototype against the float64 torch solver on the same coarse problem: isolates kernel bugs and roundoff."""
import torch
from log_pde import D, logsig2, paths, solve, check
from log_pde_speed import build, deg2
check(); lib = build(); worst = 0
for d in (3, 8):
    for L1, L2 in ((1040, 720), (16, 2048), (2048, 16)):
        gen = torch.Generator(D).manual_seed(3); x, y = paths("bm", 16, L1, d, 2., gen), paths("loops", 16, L2, d, 2., gen)
        x = x + paths("loops", 16, L1, d, 1., gen)
        ref = solve(*logsig2(x, 8), *logsig2(y, 8), N=8)
        v = [deg2(lib[8, d], x.float(), y.float(), 8, 8, lanes=l) for l in (32, 64, 128)]
        assert torch.equal(v[0], v[1]) and torch.equal(v[1], v[2]), "depends on lanes"
        e = ((v[0] - ref).abs() / ref.abs().clamp(min=1)).max().item(); worst = max(worst, e)
        print(d, L1, L2, f"max error {e:.1e}   |K| up to {ref.abs().max():.2g}")
assert worst < 1e-4
