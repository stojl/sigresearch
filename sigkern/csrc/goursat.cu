// Batched GPU solver for the signature-kernel Goursat PDE  K_uv = rho K  on piecewise-constant tiles.
//
// Each tile edge stores a_n = n! * (n-th power-series coefficient) for n <= ORD, plus a power-of-two
// exponent. With bottom edge a, left edge b (a_0 = b_0 = corner), the exact tile map is
//   top_n   = sum_{m<=n} a_{n-m} rho^m/m!  +  rho^n sum_{l>=1} b_l/(l+n)!      (Toeplitz + Hankel)
//   right_n = the same with a and b exchanged.
// One block handles one strip of blockDim.x rows of one pair; its lanes are consecutive rows, each one
// column behind the previous. All strips of all pairs are a single launch: a strip follows the one
// above it through a progress counter. Blocks are numbered strip-major, so a block only ever waits on
// lower-numbered ones; like chained-scan algorithms, this relies on blocks being dispatched in order.
//
// MODE 0: plain arithmetic.
// MODE 1: edge coefficients are unevaluated sums hi + lo, their updates plain. Each tile adds a small
//         update to a large coefficient; keeping what that addition rounds off removes an error that
//         otherwise grows with the number of tiles, at a cost per coefficient rather than per term.
// MODE 2: everything, including rho, is hi + lo (double-single), about 48 bits for float.
// Compiled once per (REAL, ORD, MODE).
#include <cstdint>
#include <cmath>
#include <cfloat>
#ifndef ORD
#define ORD 8
#endif
#ifndef REAL
#define REAL float
#endif
#ifndef MODE
#define MODE 0
#endif
#define CAT_(a, b, c, d) a##b##_##c##_##d
#define CAT(a, b, c, d) CAT_(a, b, c, d)
typedef REAL T;
constexpr int S = ORD + 1;          // coefficients per edge
constexpr int W = MODE ? 2 * S : S;  // stored words per edge: hi[S], lo[S]

constexpr double inv_fact(int n) { double r = 1; for (int i = 2; i <= n; ++i) r /= i; return r; }
template <int I> struct IF { static constexpr double d = inv_fact(I); static constexpr T v = (T)inv_fact(I), lo = (T)(inv_fact(I) - (double)v); };

template <int I, int E, class F> __device__ __forceinline__ void unroll(F&& f) {
    if constexpr (I < E) { f.template operator()<I>(); unroll<I + 1, E>(f); }
}
__device__ __forceinline__ T fma_(T a, T b, T c) { if constexpr (sizeof(T) == 4) return fmaf(a, b, c); else return fma(a, b, c); }
__device__ __forceinline__ T abs_(T a) { return a < 0 ? -a : a; }

struct DS { T h, l; };
__device__ __forceinline__ DS two_sum(T a, T b) { const T s = a + b, t = s - a; return {s, (a - (s - t)) + (b - t)}; }
__device__ __forceinline__ DS fast_two_sum(T a, T b) { const T s = a + b; return {s, b - (s - a)}; }
__device__ __forceinline__ DS mul_(DS a, DS b) {            // not renormalised
    const T p = a.h * b.h;
    return {p, fma_(a.l, b.h, fma_(a.h, b.l, fma_(a.h, b.h, -p)))};
}
__device__ __forceinline__ DS mul(DS a, DS b) { const DS p = mul_(a, b); return fast_two_sum(p.h, p.l); }
__device__ __forceinline__ void acc(DS& s, DS a, DS b) {    // s += a * b, renormalised by the caller
    const DS p = mul_(a, b), t = two_sum(s.h, p.h);
    s.h = t.h; s.l += t.l + p.l;
}
template <int I> __device__ __forceinline__ DS inv() { return {IF<I>::v, IF<I>::lo}; }

__device__ __forceinline__ double endpoint(const T* a) {    // double: runs once per pair
    double s = 0;
    unroll<0, S>([&]<int I>() {
        constexpr int n = ORD - I;
        double v = a[n];
        if constexpr (MODE != 0) v += a[S + n];
        s += v * IF<n>::d;
    });
    return s;
}

// out_n for one edge: `same` is the parallel input edge, `opp` the perpendicular one.
__device__ __forceinline__ void edge(const T* same, const T* opp, const T* tay, const T* pw, T* out) {
    unroll<0, S>([&]<int n>() {
        T h = 0;
        unroll<0, ORD>([&]<int I>() { constexpr int l = ORD - I; h = fma_(opp[l], IF<l + n>::v, h); });
        T s = h * pw[n];
        unroll<0, n>([&]<int I>() { constexpr int m = n - I; s = fma_(same[n - m], tay[m], s); });
        if constexpr (MODE == 0) out[n] = s + same[n];
        else {
            const DS t = two_sum(same[n], s), u = fast_two_sum(t.h, t.l + same[S + n]);
            out[n] = u.h; out[S + n] = u.l;
        }
    });
}
__device__ __forceinline__ void edge_ds(const T* same, const T* opp, const DS* tay, const DS* pw, T* out) {
    unroll<0, S>([&]<int n>() {
        DS h = {0, 0};
        unroll<0, ORD>([&]<int I>() { constexpr int l = ORD - I; acc(h, {opp[l], opp[S + l]}, inv<l + n>()); });
        DS s = mul(fast_two_sum(h.h, h.l), pw[n]);
        unroll<0, n>([&]<int I>() { constexpr int m = n - I; acc(s, {same[n - m], same[S + n - m]}, tay[m]); });
        const DS t = two_sum(s.h, same[n]), u = fast_two_sum(t.h, t.l + s.l + same[S + n]);
        out[n] = u.h; out[S + n] = u.l;
    });
}

constexpr int PUBLISH = 8;   // columns between progress updates

// stats[strip * npairs + slot] = {log2 max discarded (absolute), log2 max discarded (relative to local size), log2 max sum of |terms|}
static __global__ void solve(const T* __restrict__ gram, const T* __restrict__ gram_lo, const int* __restrict__ idx, int npairs, int rows, int cols, int dy, int rev,
                      volatile T* front, volatile int* front_e, volatile int* progress,
                      double* __restrict__ mant, int* __restrict__ expo, double* __restrict__ gap,
                      float* __restrict__ stats) {
    extern __shared__ char smem[];
    const int P = blockDim.x, lane = threadIdx.x;
    const int slot = blockIdx.x % npairs, strip = blockIdx.x / npairs, pair = idx[slot];
    const int R = rows << dy, C = cols << dy;
    const T rs = (T)ldexp(1.0, -2 * dy);
    T* const sh = (T*)smem;                                  // [2][W][P], double buffered
    int* const she = (int*)(sh + 2 * W * P);                 // [2][P]
    const T* const g = gram + (size_t)pair * rows * cols;
    const T* const gl = gram_lo + (size_t)pair * rows * cols;
    // volatile: written by one block while another reads, so it must not be served from a stale L1 line
    volatile T* const fr = front + (size_t)slot * C * W;
    volatile int* const fe = front_e + (size_t)slot * C;
    volatile int* const done = progress + blockIdx.x;        // columns this strip has published
    volatile int* const above = done - npairs;
    int ready = 0;
    float dabs = -1e30f, drel = -1e30f, big = 0.f;

    {
        const int r0 = strip * P, nr = min(P, R - r0), row = r0 + lane;
        T b[W]; int be = 0;
        unroll<0, W>([&]<int n>() { b[n] = n == 0; });
        for (int t = 0; t < C + nr - 1; ++t) {
            const int c = t - lane;
            if (lane < nr && c >= 0 && c < C) {
                T a[W]; int ae;
                const int rd = t & 1;
                if (lane == 0) {
                    if (r0 == 0) { unroll<0, W>([&]<int n>() { a[n] = n == 0; }); ae = 0; }
                    else {
                        while (ready <= c) ready = *above;
                        __threadfence();
                        unroll<0, W>([&]<int n>() { a[n] = fr[(size_t)c * W + n]; }); ae = fe[c];
                    }
                } else {
                    unroll<0, W>([&]<int n>() { a[n] = sh[(rd * W + n) * P + lane]; });
                    ae = she[rd * P + lane];
                }
                if (ae != be) {                               // align both edges to the larger exponent
                    const int e = max(ae, be);
                    const T fa = (T)ldexp(1.0f, max(ae - e, -120)), fb = (T)ldexp(1.0f, max(be - e, -120));
                    unroll<0, W>([&]<int n>() { a[n] *= fa; b[n] *= fb; });
                    ae = be = e;
                }
                int gi = row >> dy, gj = c >> dy;
                if (rev) { gi = rows - 1 - gi; gj = cols - 1 - gj; }   // same kernel, both paths reversed
                T rho = g[(size_t)gi * cols + gj] * rs;
                // The products are themselves rounded. Forward and reversed solves share that error, so
                // their gap would not show it: move the reversed ones by about one ulp, random sign.
                unsigned h = (unsigned)row * 0x9E3779B1u ^ (unsigned)c * 0x85EBCA77u;
                h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 13;
                if (MODE == 1 && rev) {
                    const T u = rho * (T)5.9604644775390625e-8;
                    rho += h & 1 ? u : -u;
                }
                T top[W], right[W];
                if constexpr (MODE == 2) {
                    const DS rho2 = {rho, gl[(size_t)gi * cols + gj] * rs};
                    DS pw[S], tay[S];
                    pw[0] = tay[0] = {1, 0};
                    unroll<1, S>([&]<int n>() { pw[n] = mul(pw[n - 1], rho2); tay[n] = mul(pw[n], inv<n>()); });
                    edge_ds(a, b, tay, pw, top);
                    edge_ds(b, a, tay, pw, right);
                    // On a grid equal to its own reversal both solves would round identically. Move the
                    // reversed one's leading coefficients by about its own rounding error, 2^-47.
                    if (rev) {
                        const T u = (T)7.105427357601002e-15;
                        top[S] += (h & 1 ? u : -u) * top[0];     right[S] += (h & 2 ? u : -u) * right[0];
                        top[S + 1] += (h & 4 ? u : -u) * top[1]; right[S + 1] += (h & 8 ? u : -u) * right[1];
                    }
                } else {
                    T pw[S], tay[S];
                    pw[0] = tay[0] = 1;
                    unroll<1, S>([&]<int n>() { pw[n] = pw[n - 1] * rho; tay[n] = pw[n] * IF<n>::v; });
                    edge(a, b, tay, pw, top);
                    edge(b, a, tay, pw, right);
                }

                const T size = max(max(abs_(top[0]), abs_(right[0])), max(abs_(top[1]), abs_(right[1])));
                // size of the terms actually summed (not of their possibly cancelling sum), and of the last two kept
                T terms = 0;
                unroll<0, S>([&]<int n>() { terms = fma_(abs_(top[n]) + abs_(right[n]), IF<n>::v, terms); });
                const T tail = (abs_(top[ORD]) + abs_(right[ORD])) * IF<ORD>::v
                             + (abs_(top[ORD - 1]) + abs_(right[ORD - 1])) * IF<ORD - 1>::v;
                const float ls = log2f((float)terms + FLT_MIN), lt = log2f((float)tail + FLT_MIN);
                drel = max(drel, lt - ls); dabs = max(dabs, lt + ae); big = max(big, ls + ae);
                int sft = 0;
                if (size > (T)1048576) sft = -ilogb((float)size);
                else if (size < (T)(1.0 / 1048576) && ae > -1000000) sft = 20;
                if (sft) {
                    const T f = (T)ldexp(1.0f, sft);
                    unroll<0, W>([&]<int n>() { top[n] *= f; right[n] *= f; });
                    ae -= sft;
                }
                unroll<0, W>([&]<int n>() { b[n] = right[n]; });
                be = ae;
                if (lane + 1 < P) {
                    if (lane + 1 < nr) {
                        unroll<0, W>([&]<int n>() { sh[((1 - rd) * W + n) * P + lane + 1] = top[n]; });
                        she[(1 - rd) * P + lane + 1] = ae;
                    }
                } else {
                    unroll<0, W>([&]<int n>() { fr[(size_t)c * W + n] = top[n]; });
                    fe[c] = ae;
                    if ((c + 1) % PUBLISH == 0 || c == C - 1) { __threadfence(); *done = c + 1; }
                }
                if (row == R - 1 && c == C - 1) { 
                    // the two routes to the corner differ only by truncation and roundoff
                    const double u = endpoint(top), v = endpoint(right);
                    mant[pair] = 0.5 * (u + v); expo[pair] = ae; gap[pair] = 0.5 * fabs(u - v);
                 }
            }
            __syncthreads();
        }
    }
    float* const red = (float*)smem;                         // block-wide max of the three statistics
    red[lane] = dabs; red[P + lane] = drel; red[2 * P + lane] = big;
    __syncthreads();
    if (lane < 3) {
        float m = -1e30f;
        for (int i = 0; i < P; ++i) m = max(m, red[lane * P + i]);
        stats[(size_t)blockIdx.x * 3 + lane] = m;
    }
}

extern "C" int CAT(goursat_, REAL, ORD, MODE)(const T* gram, const T* gram_lo, const int* idx, int npairs, int rows, int cols, int dy, int rev, int lanes,
                                        T* front, int* front_e, int* progress, double* mant, int* expo, double* gap, float* stats) {
    const int bytes = max((int)(lanes * 2 * (W * sizeof(T) + sizeof(int))), (int)(3 * lanes * sizeof(float)));
    if (cudaFuncSetAttribute(solve, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)) return cudaGetLastError();
    const int strips = ((rows << dy) + lanes - 1) / lanes;
    solve<<<npairs * strips, lanes, bytes>>>(gram, gram_lo, idx, npairs, rows, cols, dy, rev, front, front_e, progress, mant, expo, gap, stats);
    return cudaGetLastError();
}

// Largest block size this variant's register and shared-memory use allows on the current device.
extern "C" int CAT(max_lanes_, REAL, ORD, MODE)() {
    cudaFuncAttributes a;
    int dev, smem;
    if (cudaFuncGetAttributes(&a, solve) || cudaGetDevice(&dev)
        || cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev)) return 0;
    return min(a.maxThreadsPerBlock, smem / (int)(2 * (W * sizeof(T) + sizeof(int))));
}
