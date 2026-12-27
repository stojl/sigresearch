// Increment products <x_{i+1}-x_i, y_{j+1}-y_j> of float32 paths as unevaluated sums hi + lo.
// lo may be null; hi alone is the product correctly rounded in all but rare cases.
#include <cstddef>
struct DS { float h, l; };
__device__ __forceinline__ DS two_sum(float a, float b) { const float s = a + b, t = s - a; return {s, (a - (s - t)) + (b - t)}; }

static __global__ void products(const float* __restrict__ x, const float* __restrict__ y, const int* __restrict__ idx,
                                size_t count, int rows, int cols, int d, float* __restrict__ hi, float* __restrict__ lo) {
    for (size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x; k < count; k += (size_t)gridDim.x * blockDim.x) {
        const size_t cells = (size_t)rows * cols, cell = k % cells;
        const int pair = idx[k / cells];
        const float* p = x + ((size_t)pair * (rows + 1) + cell / cols) * d;
        const float* q = y + ((size_t)pair * (cols + 1) + cell % cols) * d;
        DS s = {0, 0};
        for (int c = 0; c < d; ++c) {
            const DS u = two_sum(p[d + c], -p[c]), v = two_sum(q[d + c], -q[c]);
            const float m = u.h * v.h, e = fmaf(u.l, v.h, fmaf(u.h, v.l, fmaf(u.h, v.h, -m)));
            const DS t = two_sum(s.h, m);
            s.h = t.h; s.l += t.l + e;
        }
        const DS t = two_sum(s.h, s.l);
        hi[k] = t.h;
        if (lo) lo[k] = t.l;
    }
}

extern "C" int increment_products(const float* x, const float* y, const int* idx, int pairs, int rows, int cols, int d,
                                  float* hi, float* lo) {
    const size_t count = (size_t)pairs * rows * cols, blocks = (count + 255) / 256;
    products<<<(int)(blocks < 65536 ? blocks : 65536), 256>>>(x, y, idx, count, rows, cols, d, hi, lo);
    return cudaGetLastError();
}
