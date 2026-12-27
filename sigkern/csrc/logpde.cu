// Batched GPU solver for the degree-2 log-PDE: series tiles over intervals of many path segments.
//
// On interval r, x is replaced by the path with constant log-signature (increment a, Levy area A), and y
// by (v, B) on interval c. With e_i the basis vectors and Sx, Sy the signatures of these paths,
//     K = <Sx, Sy>,  P_i = <Sx, Sy e_i>,  Q_i = <Sx e_i, Sy>
// solve, with s running along x, t along y and constant coefficients on each tile,
//     K_st = (a.v + <A,B>) K + (B a).P + (A v).Q,   P_s = a K + A^T Q,   Q_t = v K + B^T P,
//     K = 1 on both axes, P = 0 at s = 0, Q = 0 at t = 0.
// Double power series turn each equation into a one-term recurrence. Edges store n! times the n-th
// coefficient and share a power-of-two exponent. Edges at constant s carry K and P (as functions of t),
// edges at constant t carry K and Q. The strip scheduling is that of goursat.cu.
// Compiled once per (ORD, DIM).
#include <cfloat>
#include <cmath>
#include <cstddef>
#define CAT_(a, b, c) a##b##_##c
#define CAT(a, b, c) CAT_(a, b, c)
constexpr int N = ORD, S = ORD + 1, d = DIM, W = S * (1 + d);   // words per edge: K[S], then P or Q as [S][d]
constexpr float inv_fact(int n) { double r = 1; for (int i = 2; i <= n; ++i) r /= i; return (float)r; }
static __device__ constexpr float IF[9] = {inv_fact(0), inv_fact(1), inv_fact(2), inv_fact(3), inv_fact(4), inv_fact(5), inv_fact(6), inv_fact(7), inv_fact(8)};
static_assert(ORD <= 8);
#define UNROLL _Pragma("unroll")

// col: K, P at s = 0 on entry, at s = 1 on exit.  row: K, Q at t = 0 on entry, at t = 1 on exit.
__device__ __forceinline__ void tile(const float* a, const float* A, const float* v, const float* B, float* col, float* row) {
    float al = 0, p[d], q[d];
    UNROLL for (int i = 0; i < d; ++i) {
        float x = 0, y = 0;
        al = fmaf(a[i], v[i], al);
        UNROLL for (int j = 0; j < d; ++j) {
            al = fmaf(A[i * d + j], B[i * d + j], al);
            x = fmaf(B[i * d + j], a[j], x); y = fmaf(A[i * d + j], v[j], y);
        }
        p[i] = x; q[i] = y;
    }
    float k[S], Q[S][d];                                         // coefficients at the current n, for all m
    UNROLL for (int m = 0; m < S; ++m) {
        k[m] = row[m];
        UNROLL for (int i = 0; i < d; ++i) Q[m][i] = row[S + m * d + i];
    }
    UNROLL for (int n = 0; n < S; ++n) {
        float P[d], sP[d], sk = 0, kin = n < N ? col[n + 1] : 0.f;   // P at (m, n); kin = K at (m, n + 1)
        UNROLL for (int i = 0; i < d; ++i) { P[i] = col[S + n * d + i]; sP[i] = 0; }
        UNROLL for (int m = 0; m < S; ++m) {
            const float f = IF[m], km = k[m];
            float next = al * km, P1[d], Q1[d];
            sk = fmaf(km, f, sk);
            UNROLL for (int i = 0; i < d; ++i) {
                sP[i] = fmaf(P[i], f, sP[i]);
                next = fmaf(p[i], P[i], fmaf(q[i], Q[m][i], next));
                float x = km * a[i], y = km * v[i];
                UNROLL for (int j = 0; j < d; ++j) { x = fmaf(A[j * d + i], Q[m][j], x); y = fmaf(B[j * d + i], P[j], y); }
                P1[i] = x; Q1[i] = y;
            }
            if (n < N) {
                const float g = IF[n + 1];
                k[m] = kin; row[m] = fmaf(kin, g, row[m]);
                UNROLL for (int i = 0; i < d; ++i) { Q[m][i] = Q1[i]; row[S + m * d + i] = fmaf(Q1[i], g, row[S + m * d + i]); }
            }
            kin = next;
            UNROLL for (int i = 0; i < d; ++i) P[i] = P1[i];
        }
        col[n] = sk;
        UNROLL for (int i = 0; i < d; ++i) col[S + n * d + i] = sP[i];
    }
}

// mant * 2^expo is the kernel. stats[2 * block + {0, 1}]: log2 of the largest estimated discarded term on a
// tile, absolute and relative to the local size of K.
static __global__ void solve(const float* __restrict__ a, const float* __restrict__ A, const float* __restrict__ v, const float* __restrict__ B,
                             int pairs, int R, int C, volatile float* front, volatile int* front_e, volatile int* progress,
                             float* mant, int* expo, float* stats) {
    extern __shared__ char smem[];
    const int L = blockDim.x, lane = threadIdx.x, pair = blockIdx.x % pairs, strip = blockIdx.x / pairs;
    const int r0 = strip * L, nr = min(L, R - r0), r = r0 + lane;
    float* const sh = (float*)smem;                              // [2][W][lanes]
    int* const she = (int*)(sh + 2 * W * L);                     // [2][lanes]
    volatile float* const fr = front + (size_t)pair * C * W;
    volatile int* const fe = front_e + (size_t)pair * C;
    volatile int *const done = progress + blockIdx.x, *const above = done - pairs;
    int ready = 0, re = 0;
    float row[W], ai[d], Ai[d * d], dabs = -1e30f, drel = -1e30f;
    for (int i = 0; i < W; ++i) row[i] = i == 0;
    if (lane < nr) {
        for (int i = 0; i < d; ++i) ai[i] = a[((size_t)pair * R + r) * d + i];
        for (int i = 0; i < d * d; ++i) Ai[i] = A[((size_t)pair * R + r) * d * d + i];
    }
    for (int t = 0; t < C + nr - 1; ++t) {
        const int c = t - lane, rd = t & 1;
        if (lane < nr && c >= 0 && c < C) {
            float col[W], vi[d], Bi[d * d]; int e = 0;
            if (lane) { UNROLL for (int i = 0; i < W; ++i) col[i] = sh[(rd * W + i) * L + lane]; e = she[rd * L + lane]; }
            else if (!r0) { UNROLL for (int i = 0; i < W; ++i) col[i] = i == 0; }
            else {
                while (ready <= c) ready = *above;
                __threadfence();
                UNROLL for (int i = 0; i < W; ++i) col[i] = fr[(size_t)c * W + i];
                e = fe[c];
            }
            if (e != re) {                                       // align both edges to the larger exponent
                const int m = max(e, re);
                const float fc = ldexpf(1.f, max(e - m, -120)), fr_ = ldexpf(1.f, max(re - m, -120));
                UNROLL for (int i = 0; i < W; ++i) { col[i] *= fc; row[i] *= fr_; }
                e = m;
            }
            UNROLL for (int i = 0; i < d; ++i) vi[i] = v[((size_t)pair * C + c) * d + i];
            UNROLL for (int i = 0; i < d * d; ++i) Bi[i] = B[((size_t)pair * C + c) * d * d + i];
            tile(ai, Ai, vi, Bi, col, row);

            float size = 0, terms = 0;
            UNROLL for (int i = 0; i < W; ++i) size = fmaxf(size, fmaxf(fabsf(col[i]), fabsf(row[i])));
            UNROLL for (int n = 0; n < S; ++n) terms = fmaf(fabsf(col[n]) + fabsf(row[n]), IF[n], terms);
            // first dropped term, extrapolated from the last three kept and never above their maximum
            const float u0 = (fabsf(col[N]) + fabsf(row[N])) * IF[N], u1 = (fabsf(col[N - 1]) + fabsf(row[N - 1])) * IF[N - 1],
                        u2 = (fabsf(col[N - 2]) + fabsf(row[N - 2])) * IF[N - 2];
            const float top = fmaxf(u0, u1), tail = top * fminf(1.f, sqrtf(top / (fmaxf(u1, u2) + FLT_MIN)));
            const float lt = log2f(tail + FLT_MIN);
            dabs = fmaxf(dabs, lt + e); drel = fmaxf(drel, lt - log2f(terms + FLT_MIN));
            if (!(size < 1e30f)) dabs = drel = 1e30f;            // overflow within one tile: never trust the result
            if (size > 1048576.f || (size < 1.f / 1048576 && size > 0)) {
                const int sft = -ilogbf(size);
                const float f = ldexpf(1.f, sft);
                UNROLL for (int i = 0; i < W; ++i) { col[i] *= f; row[i] *= f; }
                e -= sft;
            }
            re = e;
            if (lane + 1 < nr) { UNROLL for (int i = 0; i < W; ++i) sh[((1 - rd) * W + i) * L + lane + 1] = col[i]; she[(1 - rd) * L + lane + 1] = e; }
            else if (lane + 1 == L) {
                UNROLL for (int i = 0; i < W; ++i) fr[(size_t)c * W + i] = col[i];
                fe[c] = e;
                if (c % 8 == 7 || c == C - 1) { __threadfence(); *done = c + 1; }
            }
            if (r == R - 1 && c == C - 1) {
                float s = 0;
                for (int m = N; m >= 0; --m) s = fmaf(row[m], IF[m], s);
                mant[pair] = s; expo[pair] = e;
            }
        }
        __syncthreads();
    }
    float* const red = (float*)smem;
    red[lane] = dabs; red[L + lane] = drel;
    __syncthreads();
    if (lane < 2) {
        float m = -1e30f;
        for (int i = 0; i < L; ++i) m = fmaxf(m, red[lane * L + i]);
        stats[2 * (size_t)blockIdx.x + lane] = m;
    }
}

extern "C" int CAT(logpde_, ORD, DIM)(const float* a, const float* A, const float* v, const float* B, int pairs, int R, int C, int lanes,
                                      float* front, int* front_e, int* progress, float* mant, int* expo, float* stats) {
    const int bytes = lanes * 2 * (W * sizeof(float) + sizeof(int));
    if (cudaFuncSetAttribute(solve, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)) return cudaGetLastError();
    solve<<<pairs * ((R + lanes - 1) / lanes), lanes, bytes>>>(a, A, v, B, pairs, R, C, front, front_e, progress, mant, expo, stats);
    return cudaGetLastError();
}
extern "C" int CAT(logpde_lanes_, ORD, DIM)() {
    cudaFuncAttributes at; int dev, smem;
    if (cudaFuncGetAttributes(&at, solve) || cudaGetDevice(&dev) || cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev)) return 0;
    return min(at.maxThreadsPerBlock, smem / (int)(2 * (W * sizeof(float) + sizeof(int))));
}
