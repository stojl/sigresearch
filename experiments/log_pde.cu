// Prototype: series tiles for the degree-2 log-PDE (equations in log_pde.py), plain float32.
// Same strip scheduling as sigkern/csrc/goursat.cu. No exponents: overflows once K leaves float32 range.
#include <cstddef>
#define CAT_(a, b, c) a##b##_##c
#define CAT(a, b, c) CAT_(a, b, c)
constexpr int N = ORD, S = ORD + 1, d = DIM, W = S * (1 + d);   // per edge: K[S], then P or Q[S][d]
constexpr float fact(int n) { double r = 1; for (int i = 2; i <= n; ++i) r /= i; return (float)r; }
__device__ constexpr float IFa[13] = {fact(0), fact(1), fact(2), fact(3), fact(4), fact(5), fact(6), fact(7), fact(8), fact(9), fact(10), fact(11), fact(12)};

// col: edge s = 0 in, s = 1 out (K, P in t).  row: edge t = 0 in, t = 1 out (K, Q in s).
__device__ __forceinline__ void tile(const float* a, const float* A, const float* v, const float* B, float* col, float* row) {
    float al = 0, p[d], q[d];
#pragma unroll
    for (int i = 0; i < d; ++i) {
        al = fmaf(a[i], v[i], al); float x = 0, y = 0;
#pragma unroll
        for (int j = 0; j < d; ++j) { al = fmaf(A[i * d + j], B[i * d + j], al); x = fmaf(B[i * d + j], a[j], x); y = fmaf(A[i * d + j], v[j], y); }
        p[i] = x; q[i] = y;
    }
    float k[S], Q[S][d];
#pragma unroll
    for (int m = 0; m < S; ++m) { k[m] = row[m];
#pragma unroll
        for (int i = 0; i < d; ++i) Q[m][i] = row[S + m * d + i]; }
#pragma unroll
    for (int n = 0; n < S; ++n) {
        float P[d], kin = n < N ? col[n + 1] : 0.f, ks = 0, Ps[d];   // P at the current m; K coefficient entering at m = 0
#pragma unroll
        for (int i = 0; i < d; ++i) { P[i] = col[S + n * d + i]; Ps[i] = 0; }
#pragma unroll
        for (int m = 0; m < S; ++m) {
            const float f = IFa[m], km = k[m]; float nk = al * km, P1[d], Q1[d];
            ks = fmaf(km, f, ks);
#pragma unroll
            for (int i = 0; i < d; ++i) {
                Ps[i] = fmaf(P[i], f, Ps[i]);
                nk = fmaf(p[i], P[i], fmaf(q[i], Q[m][i], nk));
                float x = km * a[i], y = km * v[i];
#pragma unroll
                for (int j = 0; j < d; ++j) { x = fmaf(A[j * d + i], Q[m][j], x); y = fmaf(B[j * d + i], P[j], y); }
                P1[i] = x; Q1[i] = y;
            }
            if (n < N) {
                const float g = IFa[n + 1];
                k[m] = kin; row[m] = fmaf(kin, g, row[m]);
#pragma unroll
                for (int i = 0; i < d; ++i) { Q[m][i] = Q1[i]; row[S + m * d + i] = fmaf(Q1[i], g, row[S + m * d + i]); }
            }
            kin = nk;
#pragma unroll
            for (int i = 0; i < d; ++i) P[i] = P1[i];
        }
        col[n] = ks;
#pragma unroll
        for (int i = 0; i < d; ++i) col[S + n * d + i] = Ps[i];
    }
}

static __global__ void solve(const float* __restrict__ a, const float* __restrict__ A, const float* __restrict__ v, const float* __restrict__ B,
                             int pairs, int R, int C, volatile float* front, volatile int* progress, float* out) {
    extern __shared__ float sh[];                                     // [2][W][lanes]
    const int L = blockDim.x, lane = threadIdx.x, pair = blockIdx.x % pairs, strip = blockIdx.x / pairs;
    const int r0 = strip * L, nr = min(L, R - r0), r = r0 + lane;
    volatile float* fr = front + (size_t)pair * C * W;
    volatile int *done = progress + blockIdx.x, *above = done - pairs;
    int ready = 0;
    float row[W], ai[d], Ai[d * d];
    for (int i = 0; i < W; ++i) row[i] = i == 0;
    if (lane < nr) { for (int i = 0; i < d; ++i) ai[i] = a[((size_t)pair * R + r) * d + i];
                     for (int i = 0; i < d * d; ++i) Ai[i] = A[((size_t)pair * R + r) * d * d + i]; }
    for (int t = 0; t < C + nr - 1; ++t) {
        const int c = t - lane, rd = t & 1;
        if (lane < nr && c >= 0 && c < C) {
            float col[W], vi[d], Bi[d * d];
            if (lane) for (int i = 0; i < W; ++i) col[i] = sh[(rd * W + i) * L + lane];
            else if (!r0) for (int i = 0; i < W; ++i) col[i] = i == 0;
            else { while (ready <= c) ready = *above; __threadfence(); for (int i = 0; i < W; ++i) col[i] = fr[(size_t)c * W + i]; }
#pragma unroll
            for (int i = 0; i < d; ++i) vi[i] = v[((size_t)pair * C + c) * d + i];
#pragma unroll
            for (int i = 0; i < d * d; ++i) Bi[i] = B[((size_t)pair * C + c) * d * d + i];
            tile(ai, Ai, vi, Bi, col, row);
            if (lane + 1 < nr) for (int i = 0; i < W; ++i) sh[((1 - rd) * W + i) * L + lane + 1] = col[i];
            else if (lane + 1 == L) { for (int i = 0; i < W; ++i) fr[(size_t)c * W + i] = col[i];
                                      if (c % 8 == 7 || c == C - 1) { __threadfence(); *done = c + 1; } }
            if (r == R - 1 && c == C - 1) { float s = 0; for (int m = N; m >= 0; --m) s = fmaf(row[m], IFa[m], s); out[pair] = s; }
        }
        __syncthreads();
    }
}

extern "C" int CAT(logpde_, ORD, DIM)(const float* a, const float* A, const float* v, const float* B, int pairs, int R, int C, int lanes,
                                      float* front, int* progress, float* out) {
    cudaFuncAttributes at; cudaFuncGetAttributes(&at, solve);
    const int bytes = lanes * 2 * W * 4;
    if (lanes > at.maxThreadsPerBlock || cudaFuncSetAttribute(solve, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)) return -1;
    solve<<<pairs * ((R + lanes - 1) / lanes), lanes, bytes>>>(a, A, v, B, pairs, R, C, front, progress, out);
    return cudaGetLastError();
}
