// SPDX-License-Identifier: Apache-2.0
// Ling-3.2-air: loader + text-only forward on one or two cards. See include/ie/ling32.hpp for the storage design.
#include "ie/ling32.hpp"
#include "ie/ops.hpp"
#include "ie/prefill_gemm.hpp"

#include "ie/safetensors.hpp"

#include "../../third_party/nlohmann/json.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#include <unistd.h>

namespace ie {

using json = nlohmann::json;

namespace {

constexpr int kH = 2560, kNH = 32, kKD = 128, kKC = kNH * kKD;      // hidden, heads, KDA head dim, 4096
constexpr int kQD = 192, kNope = 128, kRope = 64, kVD = 128, kRank = 512;
constexpr int kTopK = 8, kNE = 512, kEI = 768;                      // experts per token, experts, expert width
constexpr int kMaxChunk = 1024;                                      // tokens per forward chunk at most (the scratch is [chunk, .])
constexpr uint64_t kGU = uint64_t(kEI) * kH;                        // one expert matrix, bytes of FP8 codes
constexpr int kScG = (kEI / 128) * (kH / 128);                      // 120 scales per expert matrix
constexpr uint64_t kSlotBytes = 3 * kGU + 3 * uint64_t(kScG) * 4;   // gate | up | down | 3 scale grids (f32)
constexpr int kRecPer = 128, kRecBlocks = kNE / kRecPer;            // pinned host records: 4 allocations of 128 experts per layer

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline float e4m3_host(uint8_t b) {
    const uint32_t e = (b >> 3) & 0xFu, m = b & 7u;
    const float v = e ? std::ldexp(1.0f + float(m) * 0.125f, int(e) - 7) : float(m) * 0x1p-9f;
    return (b & 0x80) ? -v : v;
}

inline uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t  e    = int32_t((x >> 23) & 0xFF) - 127 + 15;
    uint32_t       m    = x & 0x7FFFFFu;
    if (e >= 31) return uint16_t(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return uint16_t(sign);
        m |= 0x800000u;
        const uint32_t shift = uint32_t(14 - e);
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1))) ++h;
        return uint16_t(sign | h);
    }
    uint32_t h = (uint32_t(e) << 10) | (m >> 13);
    const uint32_t rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) ++h;
    return uint16_t(sign | h);
}

inline float bf16_to_f32(uint16_t b) {
    const uint32_t x = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

template <class F>
void parallel_rows(int64_t n, F&& fn) {
    const int nt = int(std::min<int64_t>(16, std::max<int64_t>(1, n / 64)));
    if (nt <= 1) { fn(int64_t(0), n); return; }
    std::vector<std::thread> th;
    for (int i = 0; i < nt; ++i)
        th.emplace_back([&, i] { fn(n * i / nt, n * (i + 1) / nt); });
    for (auto& t : th) t.join();
}

// ---------------------------------------------------------------------------------------------------------
// kernels (in-order queues: every kernel runs after the ones submitted before it)
// ---------------------------------------------------------------------------------------------------------

inline float k_sigmoid(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }

// e4m3fn -> fp32 (no NaN codes in the weights: checked at upload for the dense matrices)
inline float k_e4m3(uint8_t b) {
    const uint32_t e = (uint32_t(b) >> 3) & 0xFu, m = uint32_t(b) & 7u;
    const uint32_t bits = ((e + 120u) << 23) | (m << 20);
    const float    nv   = sycl::bit_cast<float>(bits);
    const float    v    = e ? nv : float(m) * 0x1p-9f;
    return (b & 0x80) ? -v : v;
}

// 4 e4m3 codes -> 4 fp16 = value * 2^-8, exactly (e4m3's exponent field lands in fp16's with bias 15 instead of 7;
// e4m3 subnormals become fp16 subnormals): two words of two halves
inline void k_e4m3x4_h(uint32_t x, uint32_t& lo, uint32_t& hi) {
    lo = ((x & 0x7Fu) << 7) | ((x & 0x80u) << 8) | ((x & 0x7F00u) << 15) | ((x & 0x8000u) << 16);
    const uint32_t y = x >> 16;
    hi = ((y & 0x7Fu) << 7) | ((y & 0x80u) << 8) | ((y & 0x7F00u) << 15) | ((y & 0x8000u) << 16);
}

// sum_{i < 16} e4m3(codes c, i) * 2^-8 * x[i]
inline float k_dot16_e4m3(const sycl::uint4& c, const float* x) {
    float p = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t lo, hi;
        k_e4m3x4_h(c[j], lo, hi);
        const sycl::half2 a = sycl::bit_cast<sycl::half2>(lo), b = sycl::bit_cast<sycl::half2>(hi);
        const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(x + 4 * j);
        p += float(a[0]) * xv[0] + float(a[1]) * xv[1] + float(b[0]) * xv[2] + float(b[1]) * xv[3];
    }
    return p;
}

// Y[t, n] (+)= sum_k W[n, k] * X[t, k];  X rows xs apart, Y rows ys apart. One work-group per (tile of TB tokens,
// row): its 32 lanes take k = lane, lane + 32, .. so every step is one contiguous 32-wide load of the row.
template <class WT>
sycl::event k_gemm(sycl::queue& q, const WT* W, int N, int K, const float* X, int xs, float* Y, int ys, int T,
                   bool acc) {
    constexpr int WG = 32, TB = 4;
    const size_t nt = size_t((T + TB - 1) / TB);
    return q.parallel_for(sycl::nd_range<1>(nt * size_t(N) * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const size_t g   = it.get_group(0);
        const int    tid = int(it.get_local_id(0));
        const int    n   = int(g % size_t(N)), t0 = int(g / size_t(N)) * TB;
        const int    tn  = (T - t0) < TB ? (T - t0) : TB;
        const WT*    w   = W + size_t(n) * size_t(K);
        const float* x0  = X + size_t(t0) * xs;
        if (tn == 1) {
            float a = 0, b = 0;
            int   k = tid;
            for (; k + WG < K; k += 2 * WG) {
                a += float(w[k]) * x0[k];
                b += float(w[k + WG]) * x0[k + WG];
            }
            if (k < K) a += float(w[k]) * x0[k];
            const float s = sycl::reduce_over_group(it.get_group(), a + b, sycl::plus<float>());
            if (tid == 0) {
                float* y = Y + size_t(t0) * ys + n;
                *y = acc ? *y + s : s;
            }
        } else {
            float a[TB] = {0, 0, 0, 0};
            for (int k = tid; k < K; k += WG) {
                const float wv = float(w[k]);
                for (int tt = 0; tt < TB; ++tt)
                    if (tt < tn) a[tt] += wv * x0[size_t(tt) * xs + k];
            }
            for (int tt = 0; tt < tn; ++tt) {
                const float s = sycl::reduce_over_group(it.get_group(), a[tt], sycl::plus<float>());
                if (tid == 0) {
                    float* y = Y + size_t(t0 + tt) * ys + n;
                    *y = acc ? *y + s : s;
                }
            }
        }
    });
}

// ---- prompt chunks on the matrix engines (oneDNN fp16 x fp16 -> fp32): the FP8 matrices are expanded to fp16 into a
// per-card scratch right before their product, the activations rounded to fp16 (the only precision this costs).
// W16[n, k] = e4m3(code[n, k]) * scale[n / 128, k / 128]
sycl::event k_fp8_to_f16(sycl::queue& q, const uint8_t* W, const float* S, int N, int K, sycl::half* O) {
    const size_t n4 = size_t(N) * size_t(K) / 4;
    return q.parallel_for(sycl::range<1>(n4), [=](sycl::id<1> id) {
        const size_t i = id[0] * 4, n = i / size_t(K), k = i % size_t(K);
        const float  s = S[(n / 128) * size_t(K / 128) + k / 128];
        const uint32_t c = reinterpret_cast<const uint32_t*>(W)[id[0]];
        sycl::vec<sycl::half, 4> v(sycl::half(k_e4m3(uint8_t(c)) * s), sycl::half(k_e4m3(uint8_t(c >> 8)) * s),
                                   sycl::half(k_e4m3(uint8_t(c >> 16)) * s), sycl::half(k_e4m3(uint8_t(c >> 24)) * s));
        *reinterpret_cast<sycl::vec<sycl::half, 4>*>(O + i) = v;
    });
}

// O[t, :n] = half(X[t, :n]), X rows xs apart, O dense; rows T..Tp-1 of O are zeroed (the product runs on Tp rows)
sycl::event k_to_f16(sycl::queue& q, const float* X, int xs, sycl::half* O, int n, int T, int Tp) {
    return q.parallel_for(sycl::range<1>(size_t(Tp) * size_t(n)), [=](sycl::id<1> id) {
        const size_t t = id[0] / size_t(n), i = id[0] % size_t(n);
        O[id[0]] = t < size_t(T) ? sycl::half(X[t * size_t(xs) + i]) : sycl::half(0.0f);
    });
}

// A[t, r] = min(silu(G[t, r]), lim) * clamp(G[t, FI + r], +-lim)   (G = [gate | up] product rows, lim <= 0: no clamp)
sycl::event k_swiglu(sycl::queue& q, const float* G, int FI, float* A, int T, float lim) {
    return q.parallel_for(sycl::range<1>(size_t(T) * size_t(FI)), [=](sycl::id<1> id) {
        const size_t t = id[0] / size_t(FI), r = id[0] % size_t(FI);
        float gs = G[t * 2 * size_t(FI) + r], us = G[t * 2 * size_t(FI) + size_t(FI) + r];
        gs = gs * k_sigmoid(gs);
        if (lim > 0.0f) {
            gs = sycl::fmin(gs, lim);
            us = sycl::clamp(us, -lim, lim);
        }
        A[id[0]] = gs * us;
    });
}

// SwiGLU first half, gate and up in one kernel: A[t, r] = min(silu(Wg[r] . x), lim) * clamp(Wu[r] . x, +-lim)
// (W = [gate rows | up rows], lim <= 0: no clamp). One work-group per (t, r).
sycl::event k_ffn_gu(sycl::queue& q, const sycl::half* W, int FI, const float* X, float* A, int T, float lim) {
    constexpr int WG = 32;
    return q.parallel_for(sycl::nd_range<1>(size_t(T) * size_t(FI) * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const size_t g   = it.get_group(0);
        const int    tid = int(it.get_local_id(0));
        const size_t r = g % size_t(FI), t = g / size_t(FI);
        const sycl::half* wg = W + r * kH;
        const sycl::half* wu = W + (size_t(FI) + r) * kH;
        const float*      x  = X + t * kH;
        float a = 0, b = 0;
        for (int k = tid; k < kH; k += WG) {
            a += float(wg[k]) * x[k];
            b += float(wu[k]) * x[k];
        }
        float gs = sycl::reduce_over_group(it.get_group(), a, sycl::plus<float>());
        float us = sycl::reduce_over_group(it.get_group(), b, sycl::plus<float>());
        if (tid == 0) {
            gs = gs * k_sigmoid(gs);
            if (lim > 0.0f) {
                gs = sycl::fmin(gs, lim);
                us = sycl::clamp(us, -lim, lim);
            }
            A[t * size_t(FI) + r] = gs * us;
        }
    });
}

// out[t, :n] = w * x[t, :n] * rsqrt(mean(x^2) + eps); one work-group per token
sycl::event k_rmsnorm(sycl::queue& q, const float* X, int xs, const float* w, float* O, int os, int n, int T,
                      float eps) {
    constexpr int WG = 32;
    return q.parallel_for(sycl::nd_range<1>(size_t(T) * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const float* x = X + it.get_group(0) * size_t(xs);
        float*       o = O + it.get_group(0) * size_t(os);
        const int    tid = int(it.get_local_id(0));
        float a = 0;
        for (int i = tid; i < n; i += WG) a += x[i] * x[i];
        const float r = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), a, sycl::plus<float>()) / float(n) + eps);
        for (int i = tid; i < n; i += WG) o[i] = x[i] * r * w[i];
    });
}

// Depthwise causal conv (kernel 4, w[c][3] multiplies the current token) + SiLU over nc channels (q | k | v stacked);
// tail = the last 3 inputs [3, nc]. Y rows ys apart, O rows nc apart.
sycl::event k_conv_silu(sycl::queue& q, const float* Y, int ys, const float* W, float* tail, float* O, int nc, int T) {
    return q.parallel_for(sycl::range<1>(size_t(nc)), [=](sycl::id<1> id) {
        const size_t c = id[0];
        const float w0 = W[c * 4], w1 = W[c * 4 + 1], w2 = W[c * 4 + 2], w3 = W[c * 4 + 3];
        float a = tail[c], b = tail[size_t(nc) + c], d = tail[2 * size_t(nc) + c];
        for (int t = 0; t < T; ++t) {
            const float cur = Y[size_t(t) * ys + c];
            const float s   = w0 * a + w1 * b + w2 * d + w3 * cur;
            O[size_t(t) * nc + c] = s * k_sigmoid(s);
            a = b; b = d; d = cur;
        }
        tail[c] = a; tail[size_t(nc) + c] = b; tail[2 * size_t(nc) + c] = d;
    });
}

// The KDA core, one work-group per head, lane j = one value dim (and, for the norms, element j of the head):
//   q <- q / sqrt(sum q^2 + 1e-6) * 128^-0.5;  k <- k / sqrt(sum k^2 + 1e-6);
//   decay = exp(lb * sigmoid(exp(A_log[h]) * (f + dt_bias)))   per key dim (lb = -5);
//   S *= decay[key];  v' = sigmoid(beta) * (v - S^T k);  S += k (x) v';  o = S^T q (the updated S);
//   out = o * rsqrt(mean_128(o^2) + eps) * w * sigmoid(g).
// C = [T][q | k | v] (rows 3 * 4096; q, k are normalised in place), P = [T][q k v | f | g | beta(32)] rows ps apart
// (f becomes the decay in place); the state is stored [head][value j][key i].
sycl::event k_kda_core(sycl::queue& q, float* S, float* C, float* P, int ps, const float* A, const float* dt,
                       const float* w, float* O, int T, float lb, float eps) {
    return q.parallel_for(sycl::nd_range<1>(size_t(kNH) * kKD, kKD), [=](sycl::nd_item<1> it) {
        const size_t h = it.get_group(0), j = it.get_local_id(0);
        const auto   grp = it.get_group();
        float* s = S + (h * kKD + j) * kKD;
        const float a = A[h], dtj = dt[h * kKD + j], wj = w[j];
        for (int t = 0; t < T; ++t) {
            float* Q = C + size_t(t) * (3 * kKC) + h * kKD;
            float* K = Q + kKC;
            float* F = P + size_t(t) * size_t(ps) + 3 * kKC + h * kKD;
            const float qj = Q[j], kj = K[j];
            const float sq = sycl::reduce_over_group(grp, qj * qj, sycl::plus<float>());
            const float sk = sycl::reduce_over_group(grp, kj * kj, sycl::plus<float>());
            Q[j] = qj * sycl::rsqrt(sq + 1e-6f) * 0.08838834764831845f;
            K[j] = kj * sycl::rsqrt(sk + 1e-6f);
            F[j] = sycl::exp(lb * k_sigmoid(a * (F[j] + dtj)));
            sycl::group_barrier(grp);
            float pred = 0;
            for (int i = 0; i < kKD; ++i) {
                const float sv = s[i] * F[i];
                s[i] = sv;
                pred += sv * K[i];
            }
            const float beta = k_sigmoid(P[size_t(t) * size_t(ps) + 5 * kKC + h]);
            const float vn = beta * (Q[2 * kKC + j] - pred);
            float out = 0;
            for (int i = 0; i < kKD; ++i) {
                const float sv = s[i] + K[i] * vn;
                s[i] = sv;
                out += sv * Q[i];
            }
            const float so = sycl::reduce_over_group(grp, out * out, sycl::plus<float>());
            const float g  = P[size_t(t) * size_t(ps) + 4 * kKC + h * kKD + j];
            O[(size_t(t) * kNH + h) * kKD + j] = out * sycl::rsqrt(so / float(kKD) + eps) * wj * k_sigmoid(g);
        }
    });
}

// The KDA core in three kernels (k_kda_core's math; the dots summed in another order):
// k_kda_prep, per (t, head): q, k normalised in place, f -> decay in place.
sycl::event k_kda_prep(sycl::queue& q, float* C, float* P, int ps, const float* A, const float* dt, int T, float lb) {
    return q.parallel_for(sycl::nd_range<1>(size_t(T) * kNH * kKD, kKD), [=](sycl::nd_item<1> it) {
        const size_t g = it.get_group(0), j = it.get_local_id(0), t = g / kNH, h = g % kNH;
        float* Q = C + t * (3 * kKC) + h * kKD;
        float* K = Q + kKC;
        float* F = P + t * size_t(ps) + 3 * kKC + h * kKD;
        const float qj = Q[j], kj = K[j];
        const float sq = sycl::reduce_over_group(it.get_group(), qj * qj, sycl::plus<float>());
        const float sk = sycl::reduce_over_group(it.get_group(), kj * kj, sycl::plus<float>());
        Q[j] = qj * sycl::rsqrt(sq + 1e-6f) * 0.08838834764831845f;
        K[j] = kj * sycl::rsqrt(sk + 1e-6f);
        F[j] = sycl::exp(lb * k_sigmoid(A[h] * (F[j] + dt[h * kKD + j])));
    });
}

// k_kda_scan: the recurrence, one sub-group per (head, 4 value columns j); lane l holds key rows {l, 16 + l, ..} of
// each column in registers. Per token: S[:, j] *= decay; v' = beta (v_j - S[:, j] . k); S[:, j] += k v'; O = S[:, j] . q
// (raw, before the norm). The state is [head][value j][key i] as k_kda_core keeps it.
sycl::event k_kda_scan(sycl::queue& q, float* S, const float* C, const float* P, int ps, float* O, int T) {
    constexpr int SG = 16, R = kKD / SG, NC = 4;
    return q.parallel_for(sycl::nd_range<1>(size_t(kNH) * (kKD / NC) * SG, SG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const size_t g = it.get_group(0), h = g / (kKD / NC), j0 = (g % (kKD / NC)) * NC;
        const int    lane = int(it.get_local_id(0));
        auto sg = it.get_sub_group();
        float s[NC][R];
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int r = 0; r < R; ++r) s[c][r] = S[(h * kKD + j0 + c) * kKD + r * SG + lane];
        for (int t = 0; t < T; ++t) {
            const float* Qt = C + size_t(t) * (3 * kKC) + h * kKD;
            const float* Kt = Qt + kKC;
            const float* Vt = Qt + 2 * kKC + j0;
            const float* Ft = P + size_t(t) * size_t(ps) + 3 * kKC + h * kKD;
            const float beta = k_sigmoid(P[size_t(t) * size_t(ps) + 5 * kKC + h]);
            float kr[R], fr[R];
#pragma unroll
            for (int r = 0; r < R; ++r) { kr[r] = Kt[r * SG + lane]; fr[r] = Ft[r * SG + lane]; }
            float d[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float p = 0;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    s[c][r] *= fr[r];
                    p += s[c][r] * kr[r];
                }
                d[c] = beta * (Vt[c] - sycl::reduce_over_group(sg, p, sycl::plus<float>()));
            }
            float o[NC] = {};
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float qr = Qt[r * SG + lane];
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    s[c][r] += kr[r] * d[c];
                    o[c] += s[c][r] * qr;
                }
            }
            float mine = 0;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float v = sycl::reduce_over_group(sg, o[c], sycl::plus<float>());
                if (lane == c) mine = v;
            }
            if (lane < NC) O[(size_t(t) * kNH + h) * kKD + j0 + lane] = mine;
        }
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int r = 0; r < R; ++r) S[(h * kKD + j0 + c) * kKD + r * SG + lane] = s[c][r];
    });
}

// k_kda_onorm, per (t, head): O = O * rsqrt(mean_128(O^2) + eps) * w * sigmoid(g)
sycl::event k_kda_onorm(sycl::queue& q, float* O, const float* P, int ps, const float* w, int T, float eps) {
    return q.parallel_for(sycl::nd_range<1>(size_t(T) * kNH * kKD, kKD), [=](sycl::nd_item<1> it) {
        const size_t g = it.get_group(0), j = it.get_local_id(0), t = g / kNH, h = g % kNH;
        const float  o  = O[g * kKD + j];
        const float  so = sycl::reduce_over_group(it.get_group(), o * o, sycl::plus<float>());
        const float  gt = P[t * size_t(ps) + 4 * kKC + h * kKD + j];
        O[g * kKD + j] = o * sycl::rsqrt(so / float(kKD) + eps) * w[j] * k_sigmoid(gt);
    });
}

// MLA in the absorbed form. The cache holds per position one row LAT[p] = [latent (512, normalised) | rotated k_rope
// (64)] in fp16, shared by the 32 heads (1.15 KB a position; the decompressed per-head keys / values were 33 KB).
// With kv_b_proj = per head [Wk (128 rows) | Wv (128 rows)] x 512:
//   q_nope . k_nope[p] = (Wk^T q_nope) . latent[p]        -> the query becomes QA = [Wk^T q_nope | q_rope] (576)
//   sum_p prob v[p]    = Wv (sum_p prob latent[p])         -> the mix runs on the latent, Wv after it
constexpr int   kLat      = kRank + kRope;                     // 576
constexpr float kMlaScale = 0.07216878364870322f;              // 192^-0.5

// per (t, head): RoPE the query's 64 rope dims in place (adjacent pairs); head 0 writes the cache row of pos0 + t
sycl::event k_mla_lat_store(sycl::queue& q, float* Q, const float* C, const float* ML, sycl::half* LAT,
                            const float* invf, int pos0, int T) {
    return q.parallel_for(sycl::range<2>(size_t(T), size_t(kNH)), [=](sycl::id<2> id) {
        const size_t t = id[0], h = id[1];
        const size_t pos = size_t(pos0) + t;
        float* qr = Q + (t * kNH + h) * kQD + kNope;
        for (int i = 0; i < kRope / 2; ++i) {
            const float ang = float(pos) * invf[i];
            const float c = sycl::cos(ang), s = sycl::sin(ang);
            const float x0 = qr[2 * i], x1 = qr[2 * i + 1];
            qr[2 * i]     = x0 * c - x1 * s;
            qr[2 * i + 1] = x1 * c + x0 * s;
        }
        if (h == 0) {
            sycl::half* row = LAT + pos * kLat;
            for (int i = 0; i < kRank; ++i) row[i] = sycl::half(ML[t * kRank + i]);
            const float* kr = C + t * kLat + kRank;
            for (int i = 0; i < kRope / 2; ++i) {
                const float ang = float(pos) * invf[i];
                const float c = sycl::cos(ang), s = sycl::sin(ang);
                const float x0 = kr[2 * i], x1 = kr[2 * i + 1];
                row[kRank + 2 * i]     = sycl::half(x0 * c - x1 * s);
                row[kRank + 2 * i + 1] = sycl::half(x1 * c + x0 * s);
            }
        }
    });
}

// QA[h * hs + t * ts + c] = c < 512 ? sum_i q_nope[t, h, i] Wk[h][i][c] : q_rope[t, h, c - 512]; rows T..rows-1 zero
template <class OT>
sycl::event k_mla_absorb(sycl::queue& q, const float* Q, const sycl::half* Wkv, OT* QA, int T, int rows, size_t hs, size_t ts) {
    return q.parallel_for(sycl::range<3>(size_t(rows), size_t(kNH), size_t(kLat)), [=](sycl::id<3> id) {
        const size_t t = id[0], h = id[1], c = id[2];
        float a = 0;
        if (t < size_t(T)) {
            const float* qq = Q + (t * kNH + h) * kQD;
            if (c < size_t(kRank)) {
                const sycl::half* w = Wkv + h * (kNope + kVD) * kRank + c;
                float a1 = 0;
                for (int i = 0; i < kNope; i += 2) {
                    a  += qq[i] * float(w[size_t(i) * kRank]);
                    a1 += qq[i + 1] * float(w[size_t(i + 1) * kRank]);
                }
                a += a1;
            } else {
                a = qq[kNope + (c - kRank)];
            }
        }
        QA[h * hs + t * ts + c] = OT(a);
    });
}

// decode rows: SC[t, h, p] = QA[t, h] . LAT[p] * scale for p <= pos0 + t; one 16-lane sub-group per (t, p, head)
sycl::event k_mla_scores_lat(sycl::queue& q, const float* QA, const sycl::half* LAT, float* SC, int sstride, int pos0, int T) {
    const size_t np = size_t(pos0 + T);
    constexpr int SG = 16;
    return q.parallel_for(sycl::nd_range<1>(size_t(T) * np * kNH * SG, SG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const size_t g = it.get_group(0), h = g % kNH, tp = g / kNH, p = tp % np, t = tp / np;
        if (p > size_t(pos0) + t) return;
        const int    lane = int(it.get_local_id(0));
        const float* qa = QA + (t * kNH + h) * kLat;
        const sycl::half* l = LAT + p * kLat;
        float a = 0;
#pragma unroll
        for (int k = 0; k < kLat / (4 * SG); ++k) {
            const int c = k * 4 * SG + lane * 4;
            const sycl::vec<sycl::half, 4> v = *reinterpret_cast<const sycl::vec<sycl::half, 4>*>(l + c);
            const sycl::float4 x = *reinterpret_cast<const sycl::float4*>(qa + c);
            a += x[0] * float(v[0]) + x[1] * float(v[1]) + x[2] * float(v[2]) + x[3] * float(v[3]);
        }
        a = sycl::reduce_over_group(it.get_sub_group(), a, sycl::plus<float>());
        if (lane == 0) SC[(t * kNH + h) * size_t(sstride) + p] = a * kMlaScale;
    });
}

// softmax over p <= pos0 + t, one work-group per (t, head)
sycl::event k_mla_softmax(sycl::queue& q, float* SC, int sstride, int pos0, int T) {
    constexpr int WG = 32;
    return q.parallel_for(sycl::nd_range<1>(size_t(T) * kNH * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const size_t g = it.get_group(0);
        float*       s = SC + g * size_t(sstride);
        const int    n = pos0 + int(g / kNH) + 1, tid = int(it.get_local_id(0));
        float m = -3.0e38f;
        for (int p = tid; p < n; p += WG) m = sycl::fmax(m, s[p]);
        m = sycl::reduce_over_group(it.get_group(), m, sycl::maximum<float>());
        float sum = 0;
        for (int p = tid; p < n; p += WG) { const float e = sycl::exp(s[p] - m); s[p] = e; sum += e; }
        const float r = 1.0f / sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
        for (int p = tid; p < n; p += WG) s[p] *= r;
    });
}

// decode rows: M[(h * mt + t) * 576 + c] = sum_{p <= pos0 + t} prob[t, h, p] * LAT[p][c], c < 512; one 32-lane
// work-group per (t, head, 64 columns), two columns a lane
sycl::event k_mla_mix_lat(sycl::queue& q, const float* SC, int sstride, const sycl::half* LAT, float* M, int mt, int pos0, int T) {
    constexpr int WG = 32, NB = kRank / (2 * WG);
    return q.parallel_for(sycl::nd_range<1>(size_t(T) * kNH * NB * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const size_t g = it.get_group(0), cb = g % NB, th = g / NB, h = th % kNH, t = th / kNH;
        const int    c = int(cb) * 2 * WG + int(it.get_local_id(0)) * 2;
        const float* s = SC + (t * kNH + h) * size_t(sstride);
        const int    n = pos0 + int(t) + 1;
        float a0 = 0, a1 = 0, b0 = 0, b1 = 0;
        int   p = 0;
        for (; p + 2 <= n; p += 2) {
            const sycl::vec<sycl::half, 2> v = *reinterpret_cast<const sycl::vec<sycl::half, 2>*>(LAT + size_t(p) * kLat + c);
            const sycl::vec<sycl::half, 2> w = *reinterpret_cast<const sycl::vec<sycl::half, 2>*>(LAT + size_t(p + 1) * kLat + c);
            const float s0 = s[p], s1 = s[p + 1];
            a0 += s0 * float(v[0]); a1 += s0 * float(v[1]);
            b0 += s1 * float(w[0]); b1 += s1 * float(w[1]);
        }
        if (p < n) {
            const sycl::vec<sycl::half, 2> v = *reinterpret_cast<const sycl::vec<sycl::half, 2>*>(LAT + size_t(p) * kLat + c);
            a0 += s[p] * float(v[0]); a1 += s[p] * float(v[1]);
        }
        M[(h * size_t(mt) + t) * kLat + c]     = a0 + b0;
        M[(h * size_t(mt) + t) * kLat + c + 1] = a1 + b1;
    });
}

// rows r of S [M, npr], row r at position pos_first + r / rpp (rpp 1: one head's rows; 32: the heads stacked):
//   P[r, p] = half(exp((S[r, p] - max) * scale) * 1024) for p <= pos_first + r, else 0;  Ls[r] = sum of the rounded P
// (the 2^10 keeps the small probabilities out of fp16's subnormals; the mix divides by Ls)
sycl::event k_mla_softmax16(sycl::queue& q, const float* S, int npr, sycl::half* P, float* Ls, int pos_first, int M, int rpp) {
    constexpr int WG = 32;
    return q.parallel_for(sycl::nd_range<1>(size_t(M) * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const size_t r = it.get_group(0);
        const int    tid = int(it.get_local_id(0));
        const int    n = sycl::min(pos_first + int(r) / rpp + 1, npr);
        const float* s = S + r * size_t(npr);
        sycl::half*  o = P + r * size_t(npr);
        float m = -3.0e38f;
        for (int p = tid; p < n; p += WG) m = sycl::fmax(m, s[p]);
        m = sycl::reduce_over_group(it.get_group(), m, sycl::maximum<float>());
        float sum = 0;
        for (int p = tid; p < npr; p += WG) {
            const sycl::half e = p < n ? sycl::half(sycl::exp((s[p] - m) * kMlaScale) * 1024.0f) : sycl::half(0.0f);
            o[p] = e;
            sum += float(e);
        }
        sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
        if (tid == 0) Ls[r] = sum;
    });
}

// O[t, h, j] = sigmoid(G[t, h]) / Ls[i / 576] * sum_{c < 512} Wv[h][j][c] * M[i + c], i = h * hs + t * ts  (Ls null: 1)
sycl::event k_mla_out(sycl::queue& q, const float* M, size_t hs, size_t ts, const float* Ls, const sycl::half* Wkv, const float* G,
                      float* O, int T) {
    constexpr int SG = 16;
    return q.parallel_for(sycl::nd_range<1>(size_t(T) * kNH * kVD * SG, SG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const size_t g = it.get_group(0), j = g % kVD, th = g / kVD, h = th % kNH, t = th / kNH;
        const int    lane = int(it.get_local_id(0));
        const sycl::half* w = Wkv + (h * (kNope + kVD) + kNope + j) * kRank;
        const float*      m = M + h * hs + t * ts;
        float a = 0;
#pragma unroll
        for (int k = 0; k < kRank / (4 * SG); ++k) {
            const int c = k * 4 * SG + lane * 4;
            const sycl::vec<sycl::half, 4> v = *reinterpret_cast<const sycl::vec<sycl::half, 4>*>(w + c);
            const sycl::float4 x = *reinterpret_cast<const sycl::float4*>(m + c);
            a += x[0] * float(v[0]) + x[1] * float(v[1]) + x[2] * float(v[2]) + x[3] * float(v[3]);
        }
        a = sycl::reduce_over_group(it.get_sub_group(), a, sycl::plus<float>());
        if (lane == 0) {
            const float l = Ls ? Ls[(h * hs + t * ts) / kLat] : 1.0f;
            O[(t * kNH + h) * kVD + j] = a / l * k_sigmoid(G[t * kNH + h]);
        }
    });
}

// One token: Y[n] (+)= sum_k e4m3(W[n, k]) * S[n / 128, k / 128] * X[k], the weights read as FP8 (1 byte per weight,
// half of the fp16 copy's bytes). One work-group per row; a lane's 4 consecutive steps stay inside one scale block.
// mode 0: bit arithmetic, a lane strides the row by 32; 1: the same through a 256-entry table (lut); 2: a lane loads 4
// consecutive codes as one word (the group reads one 128-wide scale block per step), bit arithmetic.
// 3: a lane loads 16 consecutive codes (16 bytes) and expands them to fp16 by bit operations (k_e4m3x4_h).
sycl::event k_gemv_fp8(sycl::queue& q, const uint8_t* W, const float* S, int N, int K, const float* X, float* Y, bool acc,
                       int mode, const float* lut) {
    constexpr int WG = 32;
    const int KB = K / 128;
    if (mode == 4) {   // mode 3's lanes, 8 rows a work-group (a 32-lane sub-group a row, sub-group sums)
        constexpr int RPW = 8;
        return q.parallel_for(sycl::nd_range<1>(size_t((N + RPW - 1) / RPW) * RPW * WG, RPW * WG),
                              [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            auto         sg  = it.get_sub_group();
            const size_t n   = it.get_group(0) * RPW + sg.get_group_linear_id();
            const int    tid = int(sg.get_local_linear_id());
            if (n >= size_t(N)) return;
            const sycl::uint4* w16 = reinterpret_cast<const sycl::uint4*>(W + n * size_t(K));
            const float*       s   = S + (n / 128) * size_t(KB);
            float a = 0;
            for (int i = tid; i < K / 16; i += WG) a += k_dot16_e4m3(w16[i], X + i * 16) * s[i / 8];
            const float r = sycl::reduce_over_group(sg, a, sycl::plus<float>()) * 256.0f;
            if (tid == 0) Y[n] = acc ? Y[n] + r : r;
        });
    }
    return q.parallel_for(sycl::nd_range<1>(size_t(N) * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const size_t   n   = it.get_group(0);
        const int      tid = int(it.get_local_id(0));
        const uint8_t* w   = W + n * size_t(K);
        const float*   s   = S + (n / 128) * size_t(KB);
        float a = 0;
        if (mode == 3) {   // a lane reads 16 codes (one 16-byte load inside a scale block), expanded by bit operations
            const sycl::uint4* w16 = reinterpret_cast<const sycl::uint4*>(w);   // K a multiple of 16: rows stay aligned
            for (int i = tid; i < K / 16; i += WG) a += k_dot16_e4m3(w16[i], X + i * 16) * s[i / 8];
            a *= 256.0f;
        } else if (mode == 2) {
            const uint32_t* w4 = reinterpret_cast<const uint32_t*>(w);   // K is a multiple of 4: rows stay aligned
            for (int b = 0; b < KB; ++b) {
                const int      k = b * 128 + tid * 4;
                const uint32_t c = w4[b * 32 + tid];
                const float    p = k_e4m3(uint8_t(c)) * X[k] + k_e4m3(uint8_t(c >> 8)) * X[k + 1] +
                                   k_e4m3(uint8_t(c >> 16)) * X[k + 2] + k_e4m3(uint8_t(c >> 24)) * X[k + 3];
                a += p * s[b];
            }
        } else if (mode == 1) {
            for (int b = 0; b < KB; ++b) {
                float p = 0;
                for (int k = b * 128 + tid; k < b * 128 + 128; k += WG) p += lut[w[k]] * X[k];
                a += p * s[b];
            }
        } else {
            for (int b = 0; b < KB; ++b) {
                float p = 0;
                for (int k = b * 128 + tid; k < b * 128 + 128; k += WG) p += k_e4m3(w[k]) * X[k];
                a += p * s[b];
            }
        }
        const float r = sycl::reduce_over_group(it.get_group(), a, sycl::plus<float>());
        if (tid == 0) Y[n] = acc ? Y[n] + r : r;
    });
}

// Several tokens from the FP8 codes: Y[t, n] (+)= sum_k e4m3(W[n, k]) * S[n / 128, k / 128] * X[t, k]. One work-group per
// (tile of 4 tokens, row); a lane loads 4 consecutive codes as one word.
sycl::event k_gemm_fp8(sycl::queue& q, const uint8_t* W, const float* S, int N, int K, const float* X, int xs, float* Y,
                       int ys, int T, bool acc) {
    constexpr int WG = 32, TB = 4;
    const int    KB = K / 128;
    const size_t nt = size_t((T + TB - 1) / TB);
    return q.parallel_for(sycl::nd_range<1>(nt * size_t(N) * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const size_t g   = it.get_group(0);
        const int    tid = int(it.get_local_id(0));
        const size_t n   = g % size_t(N);
        const int    t0  = int(g / size_t(N)) * TB;
        const int    tn  = (T - t0) < TB ? (T - t0) : TB;
        const uint32_t* w4 = reinterpret_cast<const uint32_t*>(W + n * size_t(K));
        const float*    s  = S + (n / 128) * size_t(KB);
        const float*    x0 = X + size_t(t0) * xs;
        float a[TB] = {0, 0, 0, 0};
        for (int b = 0; b < KB; ++b) {
            const int      k  = b * 128 + tid * 4;
            const uint32_t c  = w4[b * 32 + tid];
            const float    sb = s[b];
            const float w0 = k_e4m3(uint8_t(c)) * sb, w1 = k_e4m3(uint8_t(c >> 8)) * sb, w2 = k_e4m3(uint8_t(c >> 16)) * sb,
                        w3 = k_e4m3(uint8_t(c >> 24)) * sb;
            for (int tt = 0; tt < TB; ++tt)
                if (tt < tn) {
                    const float* x = x0 + size_t(tt) * xs + k;
                    a[tt] += w0 * x[0] + w1 * x[1] + w2 * x[2] + w3 * x[3];
                }
        }
        for (int tt = 0; tt < tn; ++tt) {
            const float r = sycl::reduce_over_group(it.get_group(), a[tt], sycl::plus<float>());
            if (tid == 0) {
                float* y = Y + size_t(t0 + tt) * ys + n;
                *y = acc ? *y + r : r;
            }
        }
    });
}

// k_ffn_gu from FP8 codes: W = [gate rows | up rows] [2 FI, hidden], S their block scales [2 FI / 128, hidden / 128].
sycl::event k_ffn_gu_fp8(sycl::queue& q, const uint8_t* W, const float* S, int FI, const float* X, float* A, int T, float lim) {
    constexpr int WG = 32;
    return q.parallel_for(sycl::nd_range<1>(size_t(T) * size_t(FI) * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const size_t g   = it.get_group(0);
        const int    tid = int(it.get_local_id(0));
        const size_t r = g % size_t(FI), t = g / size_t(FI);
        const sycl::uint4* wg16 = reinterpret_cast<const sycl::uint4*>(W + r * kH);   // 16 codes a lane (k_dot16_e4m3)
        const sycl::uint4* wu16 = reinterpret_cast<const sycl::uint4*>(W + (size_t(FI) + r) * kH);
        const float*       sg   = S + (r / 128) * (kH / 128);
        const float*       su   = S + ((size_t(FI) + r) / 128) * (kH / 128);
        const float*       x    = X + t * kH;
        float ag = 0, au = 0;
        for (int i = tid; i < kH / 16; i += WG) {
            ag += k_dot16_e4m3(wg16[i], x + i * 16) * sg[i / 8];
            au += k_dot16_e4m3(wu16[i], x + i * 16) * su[i / 8];
        }
        float gs = sycl::reduce_over_group(it.get_group(), ag, sycl::plus<float>()) * 256.0f;
        float us = sycl::reduce_over_group(it.get_group(), au, sycl::plus<float>()) * 256.0f;
        if (tid == 0) {
            gs = gs * k_sigmoid(gs);
            if (lim > 0.0f) {
                gs = sycl::fmin(gs, lim);
                us = sycl::clamp(us, -lim, lim);
            }
            A[t * size_t(FI) + r] = gs * us;
        }
    });
}

// Routed experts, first half: HB[t, j, r] = w[t, j] * min(silu(gate_r . x), lim) * clamp(up_r . x, +-lim), the
// weights read as FP8 from the layer's slot cache (sel[t, j] = slot). One work-group per (t, j, r); a lane's 4
// consecutive steps stay inside one 128-wide scale block.
sycl::event k_exp_gu(sycl::queue& q, const uint8_t* base, const int32_t* sel, const float* X, float* HB, int T,
                     float lim) {
    const float* selw = reinterpret_cast<const float*>(sel);   // sel = [T][8 slots | 8 weights]
    constexpr int WG = 32;
    return q.parallel_for(sycl::nd_range<1>(size_t(T) * kTopK * kEI * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const size_t g   = it.get_group(0);
        const int    tid = int(it.get_local_id(0));
        const size_t r = g % kEI, tj = g / kEI, t = tj / kTopK, j = tj % kTopK;
        if (selw[t * 16 + 8 + j] == 0.0f) {          // not in this wave (the by-expert prompt pass): nothing to compute
            if (tid == 0) HB[tj * kEI + r] = 0.0f;
            return;
        }
        const uint8_t* sb = base + uint64_t(sel[t * 16 + j]) * kSlotBytes;
        const uint8_t* wg = sb + r * kH;
        const uint8_t* wu = sb + kGU + r * kH;
        const float*   sg = reinterpret_cast<const float*>(sb + 3 * kGU) + (r / 128) * (kH / 128);
        const float*   su = sg + kScG;
        const float*   x  = X + t * kH;
        float ag = 0, au = 0;
        // a lane reads 16 consecutive codes (one 16-byte load inside a scale block), expanded by bit operations
        const sycl::uint4* wg16 = reinterpret_cast<const sycl::uint4*>(wg);
        const sycl::uint4* wu16 = reinterpret_cast<const sycl::uint4*>(wu);
        for (int i = tid; i < kH / 16; i += WG) {
            ag += k_dot16_e4m3(wg16[i], x + i * 16) * sg[i / 8];
            au += k_dot16_e4m3(wu16[i], x + i * 16) * su[i / 8];
        }
        float gs = sycl::reduce_over_group(it.get_group(), ag, sycl::plus<float>()) * 256.0f;
        float us = sycl::reduce_over_group(it.get_group(), au, sycl::plus<float>()) * 256.0f;
        if (tid == 0) {
            gs = gs * k_sigmoid(gs);
            if (lim > 0.0f) {
                gs = sycl::fmin(gs, lim);
                us = sycl::clamp(us, -lim, lim);
            }
            HB[tj * kEI + r] = gs * us * selw[t * 16 + 8 + j];
        }
    });
}

// Routed experts, second half: Y[t, n] += sum_j down_j[n, :] . HB[t, j, :]. One work-group per (t, n).
sycl::event k_exp_down(sycl::queue& q, const uint8_t* base, const int32_t* sel, const float* HB, float* Y, int T) {
    const float* selw = reinterpret_cast<const float*>(sel);
    constexpr int WG = 32;
    return q.parallel_for(sycl::nd_range<1>(size_t(T) * kH * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const size_t g   = it.get_group(0);
        const int    tid = int(it.get_local_id(0));
        const size_t n = g % kH, t = g / kH;
        float tot = 0;
        for (int j = 0; j < kTopK; ++j) {
            if (selw[t * 16 + 8 + j] == 0.0f) continue;
            const uint8_t* sb = base + uint64_t(sel[t * 16 + j]) * kSlotBytes;
            const uint8_t* wd = sb + 2 * kGU + n * kEI;
            const float*   sd = reinterpret_cast<const float*>(sb + 3 * kGU) + 2 * kScG + (n / 128) * (kEI / 128);
            const float*   hb = HB + (t * kTopK + j) * kEI;
            const sycl::uint4* wd16 = reinterpret_cast<const sycl::uint4*>(wd);   // 16 codes a lane, as in k_exp_gu
            for (int i = tid; i < kEI / 16; i += WG) tot += k_dot16_e4m3(wd16[i], hb + i * 16) * sd[i / 8];
        }
        const float s = sycl::reduce_over_group(it.get_group(), tot, sycl::plus<float>()) * 256.0f;
        if (tid == 0) Y[t * kH + n] += s;
    });
}

// ---- routed experts of a prompt chunk on the matrix engines, grouped by expert ---------------------------------------
// The chunk's jobs (token, pick) of one wave sorted by expert: jt[job] = token, jw[job] = routing weight; tiles[3 i ..]
// = (slot, first job, rows <= 32) of one expert. A work-group computes 32 jobs x 64 (gate|up) or 128 (down) outputs:
// per 64-wide K step the rows go to local memory as fp16, the FP8 codes are expanded (times their 128x128 block scale)
// into local memory as fp16, and 16 sub-groups multiply 8 x 16 x 16 tiles (fp32 accumulate). Each expert's weights
// are read once per tile instead of once per job.
namespace lx {
inline void e4m3x4_h(uint32_t x, uint32_t& lo, uint32_t& hi) { k_e4m3x4_h(x, lo, hi); }
namespace mat  = sycl::ext::oneapi::experimental::matrix;
namespace imat = sycl::ext::intel::experimental::matrix;
constexpr int SG = 16, WG = 256, TM = 8, TN = 16, TK = 16, MT = 32, KT = 64;
}  // namespace lx

// HB[job, r] = jw * min(silu(gate_r . x), lim) * clamp(up_r . x, +-lim), x = Xh[jt[job]] (fp16)
sycl::event k_exp_gu_mx(sycl::queue& q, const uint8_t* base, const int32_t* tiles, int ntiles, const int32_t* jt,
                        const float* jw, const sycl::half* Xh, float* HB, float lim) {
    using namespace lx;
    constexpr int NT = 64;
    return q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<sycl::half, 1> Xs(sycl::range<1>(MT * KT), hd);
        sycl::local_accessor<sycl::half, 1> Ws(sycl::range<1>(2 * NT * KT), hd);
        sycl::local_accessor<float, 1>      Gs(sycl::range<1>(MT * NT), hd), Us(sycl::range<1>(MT * NT), hd);
        hd.parallel_for(sycl::nd_range<2>({size_t(ntiles), size_t(kEI / NT) * WG}, {1, size_t(WG)}),
                        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int tix = int(it.get_group(0)), cb = int(it.get_group(1)), lid = int(it.get_local_id(1));
            auto sg = it.get_sub_group();
            const int s = int(sg.get_group_linear_id());
            auto grp = it.get_group();
            const int slot = tiles[3 * tix], r0 = tiles[3 * tix + 1], nr = tiles[3 * tix + 2];
            const uint8_t* sb  = base + uint64_t(slot) * kSlotBytes;
            const float*   scl = reinterpret_cast<const float*>(sb + 3 * kGU);
            const int n0 = cb * NT, mr = s % 4, nc = s / 4;
            const int xr = lid / 8, xc8 = lid % 8;
            const int xtok = xr < nr ? jt[r0 + xr] : -1;
            const int  wr = lid / 2, wk = (lid % 2) * 32;   // 128 weight rows (64 gate | 64 up) x 64 codes
            const bool up = wr >= NT;
            const int  row = n0 + (up ? wr - NT : wr);
            const uint8_t* wrow = sb + (up ? kGU : 0) + uint64_t(row) * kH;
            // the tile's 64 gate (up) rows lie in one 128-row scale block: one scale per 128 of K, applied to the
            // accumulator as a running rescale (acc * s = the true sum; acc *= s_prev / s at a new block)
            const float* sgr = scl + (n0 / 128) * (kH / 128);
            const float* sur = sgr + kScG;
            float pg = 1.0f, pu = 1.0f;
            mat::joint_matrix<sycl::sub_group, float, mat::use::accumulator, TM, TN> ag, au;
            mat::joint_matrix_fill(sg, ag, 0.0f);
            mat::joint_matrix_fill(sg, au, 0.0f);
            for (int k0 = 0; k0 < kH; k0 += KT) {
                if (k0 % 128 == 0) {
                    const float cg = sycl::fmax(sgr[k0 / 128], 1e-20f), cu = sycl::fmax(sur[k0 / 128], 1e-20f);
                    if (k0) {
                        const float rg = pg / cg, ru = pu / cu;
                        imat::joint_matrix_apply(sg, ag, [=](float& v, size_t, size_t) { v *= rg; });
                        imat::joint_matrix_apply(sg, au, [=](float& v, size_t, size_t) { v *= ru; });
                    }
                    pg = cg;
                    pu = cu;
                }
                {
                    sycl::vec<sycl::half, 8> v(sycl::half(0.0f));
                    if (xtok >= 0) v = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(Xh + size_t(xtok) * kH + k0 + xc8 * 8);
                    *reinterpret_cast<sycl::vec<sycl::half, 8>*>(&Xs[xr * KT + xc8 * 8]) = v;
                }
                {
                    const sycl::vec<uint32_t, 8> w = *reinterpret_cast<const sycl::vec<uint32_t, 8>*>(wrow + k0 + wk);
                    sycl::vec<uint32_t, 16> o;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        uint32_t lo, hi;
                        e4m3x4_h(w[i], lo, hi);
                        o[2 * i] = lo;
                        o[2 * i + 1] = hi;
                    }
                    *reinterpret_cast<sycl::vec<uint32_t, 16>*>(&Ws[wr * KT + wk]) = o;
                }
                sycl::group_barrier(grp);
#pragma unroll
                for (int kk = 0; kk < KT; kk += TK) {
                    mat::joint_matrix<sycl::sub_group, sycl::half, mat::use::a, TM, TK, mat::layout::row_major> a;
                    mat::joint_matrix_load(sg, a, Xs.template get_multi_ptr<sycl::access::decorated::no>() + (mr * TM) * KT + kk, KT);
                    mat::joint_matrix<sycl::sub_group, sycl::half, mat::use::b, TK, TN, mat::layout::col_major> bg, bu;
                    mat::joint_matrix_load(sg, bg, Ws.template get_multi_ptr<sycl::access::decorated::no>() + (nc * TN) * KT + kk, KT);
                    mat::joint_matrix_load(sg, bu, Ws.template get_multi_ptr<sycl::access::decorated::no>() + (NT + nc * TN) * KT + kk, KT);
                    mat::joint_matrix_mad(sg, ag, a, bg, ag);
                    mat::joint_matrix_mad(sg, au, a, bu, au);
                }
                sycl::group_barrier(grp);
            }
            imat::joint_matrix_apply(sg, ag, [&](float& v, size_t r, size_t c) { Gs[(mr * TM + r) * NT + nc * TN + c] = v; });
            imat::joint_matrix_apply(sg, au, [&](float& v, size_t r, size_t c) { Us[(mr * TM + r) * NT + nc * TN + c] = v; });
            sycl::group_barrier(grp);
            for (int u = lid; u < MT * NT; u += WG) {
                const int r = u / NT, cc = u % NT;
                if (r >= nr) continue;
                float gs = Gs[u] * (pg * 256.0f), us = Us[u] * (pu * 256.0f);   // the last block's scale, 2^8 of the codes
                gs = gs * k_sigmoid(gs);
                if (lim > 0.0f) {
                    gs = sycl::fmin(gs, lim);
                    us = sycl::clamp(us, -lim, lim);
                }
                HB[size_t(r0 + r) * kEI + n0 + cc] = gs * us * jw[r0 + r];
            }
        });
    });
}

// Yj[job, n] = down_n . HB[job]  (HB rounded to fp16, clamped to its range)
sycl::event k_exp_down_mx(sycl::queue& q, const uint8_t* base, const int32_t* tiles, int ntiles, const float* HB, float* Yj) {
    using namespace lx;
    constexpr int NT = 128;
    return q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<sycl::half, 1> Xs(sycl::range<1>(MT * KT), hd);
        sycl::local_accessor<sycl::half, 1> Ws(sycl::range<1>(NT * KT), hd);
        sycl::local_accessor<float, 1>      Os(sycl::range<1>(MT * NT), hd);
        hd.parallel_for(sycl::nd_range<2>({size_t(ntiles), size_t(kH / NT) * WG}, {1, size_t(WG)}),
                        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int tix = int(it.get_group(0)), cb = int(it.get_group(1)), lid = int(it.get_local_id(1));
            auto sg = it.get_sub_group();
            const int s = int(sg.get_group_linear_id());
            auto grp = it.get_group();
            const int slot = tiles[3 * tix], r0 = tiles[3 * tix + 1], nr = tiles[3 * tix + 2];
            const uint8_t* sb = base + uint64_t(slot) * kSlotBytes;
            const int n0 = cb * NT, mr = s % 4, nc = s / 4;
            const int xr = lid / 8, xc8 = lid % 8;
            const int wr = lid / 2, wk = (lid % 2) * 32;
            const uint8_t* wrow = sb + 2 * kGU + uint64_t(n0 + wr) * kEI;
            const float*   sdr  = reinterpret_cast<const float*>(sb + 3 * kGU) + 2 * kScG + (n0 / 128) * (kEI / 128);   // the tile's 128 rows: one block row
            float pd = 1.0f;
            mat::joint_matrix<sycl::sub_group, float, mat::use::accumulator, TM, TN> a0, a1;
            mat::joint_matrix_fill(sg, a0, 0.0f);
            mat::joint_matrix_fill(sg, a1, 0.0f);
            for (int k0 = 0; k0 < kEI; k0 += KT) {
                if (k0 % 128 == 0) {
                    const float cd = sycl::fmax(sdr[k0 / 128], 1e-20f);
                    if (k0) {
                        const float rd = pd / cd;
                        imat::joint_matrix_apply(sg, a0, [=](float& v, size_t, size_t) { v *= rd; });
                        imat::joint_matrix_apply(sg, a1, [=](float& v, size_t, size_t) { v *= rd; });
                    }
                    pd = cd;
                }
                {
                    sycl::vec<sycl::half, 8> v(sycl::half(0.0f));
                    if (xr < nr) {
                        const float* hp = HB + size_t(r0 + xr) * kEI + k0 + xc8 * 8;
#pragma unroll
                        for (int i = 0; i < 8; ++i) v[i] = sycl::half(sycl::clamp(hp[i], -65504.0f, 65504.0f));
                    }
                    *reinterpret_cast<sycl::vec<sycl::half, 8>*>(&Xs[xr * KT + xc8 * 8]) = v;
                }
                {
                    const sycl::vec<uint32_t, 8> w = *reinterpret_cast<const sycl::vec<uint32_t, 8>*>(wrow + k0 + wk);
                    sycl::vec<uint32_t, 16> o;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        uint32_t lo, hi;
                        e4m3x4_h(w[i], lo, hi);
                        o[2 * i] = lo;
                        o[2 * i + 1] = hi;
                    }
                    *reinterpret_cast<sycl::vec<uint32_t, 16>*>(&Ws[wr * KT + wk]) = o;
                }
                sycl::group_barrier(grp);
#pragma unroll
                for (int kk = 0; kk < KT; kk += TK) {
                    mat::joint_matrix<sycl::sub_group, sycl::half, mat::use::a, TM, TK, mat::layout::row_major> a;
                    mat::joint_matrix_load(sg, a, Xs.template get_multi_ptr<sycl::access::decorated::no>() + (mr * TM) * KT + kk, KT);
                    mat::joint_matrix<sycl::sub_group, sycl::half, mat::use::b, TK, TN, mat::layout::col_major> b0, b1;
                    mat::joint_matrix_load(sg, b0, Ws.template get_multi_ptr<sycl::access::decorated::no>() + (nc * TN) * KT + kk, KT);
                    mat::joint_matrix_load(sg, b1, Ws.template get_multi_ptr<sycl::access::decorated::no>() + ((nc + 4) * TN) * KT + kk, KT);
                    mat::joint_matrix_mad(sg, a0, a, b0, a0);
                    mat::joint_matrix_mad(sg, a1, a, b1, a1);
                }
                sycl::group_barrier(grp);
            }
            imat::joint_matrix_apply(sg, a0, [&](float& v, size_t r, size_t c) { Os[(mr * TM + r) * NT + nc * TN + c] = v; });
            imat::joint_matrix_apply(sg, a1, [&](float& v, size_t r, size_t c) { Os[(mr * TM + r) * NT + (nc + 4) * TN + c] = v; });
            sycl::group_barrier(grp);
            for (int u = lid; u < MT * NT; u += WG) {
                const int r = u / NT, cc = u % NT;
                if (r < nr) Yj[size_t(r0 + r) * kH + n0 + cc] = Os[u] * (pd * 256.0f);
            }
        });
    });
}

// H[t, n] += sum_j Yj[inv[t, j], n] over the token's picks in this wave (inv -1: not in it), j in order
sycl::event k_exp_sum(sycl::queue& q, const float* Yj, const int32_t* inv, float* H, int T) {
    return q.parallel_for(sycl::range<1>(size_t(T) * kH), [=](sycl::id<1> id) {
        const size_t t = id[0] / kH, n = id[0] % kH;
        float s = 0;
#pragma unroll
        for (int j = 0; j < kTopK; ++j) {
            const int32_t i = inv[t * kTopK + j];
            if (i >= 0) s += Yj[size_t(i) * kH + n];
        }
        H[id[0]] += s;
    });
}

sycl::event k_add(sycl::queue& q, float* Y, const float* X, size_t n) {
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) { Y[id[0]] += X[id[0]]; });
}

// ---------------------------------------------------------------------------------------------------------

struct Card {
    sycl::queue        q;
    float*             e4lut = nullptr;   // e4m3 code -> fp32, 256 entries
    std::vector<void*> allocs;
    uint64_t           bytes = 0;
    std::string        err;

    template <class T>
    T* alloc(size_t n, bool zero = false) {
        if (!err.empty()) return nullptr;
        T* p = sycl::malloc_device<T>(n ? n : 1, q);
        if (!p) { err = "device allocation of " + std::to_string(n * sizeof(T)) + " bytes failed"; return nullptr; }
        allocs.push_back(p);
        bytes += n * sizeof(T);
        if (zero) q.fill(p, T(0), n ? n : 1);
        return p;
    }

    // scratch, [T, .]
    float *h = nullptr, *x = nullptr, *p[2] = {}, *pk = nullptr, *cc = nullptr, *o = nullptr;   // pk [T, 5*4096], cc [T, 3*4096]
    float *mc = nullptr, *ml = nullptr, *mg = nullptr;
    // MLA (absorbed): QA [16][32][576] (decode rows), scores S [Srows, ctx_r], the latent mix [32][rows][576], row sums;
    // prompt chunks: QA16 [32][TR][576], P16 [Tb, ctx_r]
    float *qa32 = nullptr, *S = nullptr, *mall = nullptr, *lsum = nullptr;
    sycl::half *qa16 = nullptr, *p16 = nullptr;
    float *r = nullptr, *hb = nullptr, *amax_v = nullptr, *invf = nullptr, *dump = nullptr, *dump_attn = nullptr;
    int32_t* sel = nullptr;
    float*   logits = nullptr;
    int32_t* amax = nullptr;
    // matrix-engine route for prompt chunks (Impl::mx): an FP8 matrix expanded to fp16, the fp16 activations, the
    // fp32 product when it is not written in place
    sycl::half* w16 = nullptr;
    sycl::half* a16 = nullptr;
    float*      tmp = nullptr;
    // grouped experts (k_exp_gu_mx): jobs [jt | jw | inv | tiles], the per-job down products, the group's inputs
    int32_t*    jobs = nullptr;
    float*      yj   = nullptr;
    sycl::half* gx   = nullptr;
};
constexpr int kAmaxBlocks = 1024;

struct ExpertSrc {
    const uint8_t* w[3] = {};   // gate, up, down FP8 codes
    const uint8_t* s[3] = {};   // their scale grids (F32)
};

struct Layer {
    int   card = 0;
    float *S_snap = nullptr, *tail_snap = nullptr;   // KDA: the snapshot of S / tail (allocated at the first snapshot)
    bool  mla = false, moe = false;
    float *in_norm = nullptr, *post_norm = nullptr;
    // KDA
    sycl::half *kqkvfg = nullptr, *ko = nullptr;   // [q | k | v | f | g | beta(32)] rows stacked: one gemm
    // the same projections as FP8 codes + block scales for a single token (k_gemv_fp8): [q | k | v | f | g], o_proj
    uint8_t *kq8 = nullptr, *ko8 = nullptr;
    sycl::half* kb = nullptr;   // beta [32, hidden] (with the FP8 projections)
    float   *kqs = nullptr, *kos = nullptr;
    float *cw = nullptr, *A = nullptr, *dt = nullptr, *onorm = nullptr;   // cw: conv [q | k | v] [3*4096, 4]
    float *S = nullptr, *tail = nullptr;   // tail [3, 3*4096]
    // MLA
    sycl::half *mq = nullptr, *mkva = nullptr, *mkvb = nullptr, *mdense = nullptr;
    float *mnorm = nullptr, *mgate = nullptr;
    sycl::half* lat = nullptr;   // MLA cache [ctx_r][576] fp16 (k_mla_lat_store)
    // dense FFN / shared expert
    sycl::half *fgu = nullptr, *fd = nullptr;   // [gate rows | up rows], down
    uint8_t *fgu8 = nullptr, *fd8 = nullptr;    // the shared expert as FP8 codes + block scales instead
    float   *fgus = nullptr, *fds = nullptr;
    int   f_inter = 0;
    float f_lim = 0, e_lim = 0;
    // MoE
    float*                 router = nullptr;
    std::vector<float>     bias;
    std::vector<ExpertSrc> src;
    uint8_t*               host_rec[kRecBlocks] = {};   // pinned host USM (the card's context): [128][kSlotBytes] each
    bool                   pinned = false;              // every expert of the layer is a record in host_rec
    uint8_t*               slots = nullptr;
    int                    C = 0;
    std::vector<int16_t>   slot_of;     // [n_expert] -> slot or -1
    std::vector<int16_t>   exp_of;      // [C] -> expert or -1
    std::vector<uint64_t>  stamp;       // [C] LRU clock
    std::vector<uint32_t>  need;        // [n_expert] epoch mark
    std::vector<int32_t>   sel_host;    // [T][8 slots | 8 weights (float bits)]: read by a queued copy
};

}  // namespace

// ---------------------------------------------------------------------------------------------------------

std::string ling32_parse_config(const std::string& text, Ling32Config& c) {
    json root;
    try { root = json::parse(text); }
    catch (const std::exception& e) { return std::string("config.json parse error: ") + e.what(); }
    if (root.value("model_type", std::string()) != "bailing_moe_v3_vl") return "config.json is not model_type bailing_moe_v3_vl";
    if (!root.contains("text_config")) return "config.json has no text_config";
    const json& t = root["text_config"];
    auto u = [&](const char* k, uint32_t& v) { if (t.contains(k) && t[k].is_number()) v = t[k].get<uint32_t>(); };
    auto f = [&](const char* k, float& v) { if (t.contains(k) && t[k].is_number()) v = t[k].get<float>(); };
    u("num_hidden_layers", c.n_layer); u("hidden_size", c.hidden); u("num_attention_heads", c.n_head);
    u("vocab_size", c.vocab); u("intermediate_size", c.inter); u("moe_intermediate_size", c.moe_inter);
    u("moe_shared_expert_intermediate_size", c.shared_inter); u("first_k_dense_replace", c.first_dense);
    u("num_experts", c.n_expert); u("num_experts_per_tok", c.top_k); u("n_group", c.n_group);
    u("topk_group", c.topk_group); u("kv_lora_rank", c.kv_rank); u("qk_nope_head_dim", c.nope);
    u("qk_rope_head_dim", c.rope); u("v_head_dim", c.v_dim); u("head_dim", c.kda_dim);
    u("short_conv_kernel_size", c.conv_k); u("layer_group_size", c.layer_group);
    f("rms_norm_eps", c.eps); f("rope_theta", c.rope_theta); f("routed_scaling_factor", c.routed_scale);
    f("kda_lower_bound", c.kda_lower_bound);
    auto lim = [&](const char* k, std::vector<float>& v) {
        v.assign(c.n_layer, 0.0f);
        if (t.contains(k) && t[k].is_array())
            for (size_t i = 0; i < t[k].size() && i < v.size(); ++i) v[i] = t[k][i].get<float>();
    };
    lim("expert_swiglu_limit_list", c.expert_limit);
    lim("share_expert_swiglu_limit_list", c.shared_limit);
    if (t.contains("q_lora_rank") && !t["q_lora_rank"].is_null()) return "q_lora_rank is not supported";
    if (t.value("score_function", std::string("sigmoid")) != "sigmoid") return "score_function must be sigmoid";
    if (c.hidden != kH || c.n_head != kNH || c.kda_dim != kKD || c.nope != kNope || c.rope != kRope ||
        c.v_dim != kVD || c.kv_rank != kRank || c.top_k != kTopK || c.n_expert != kNE || c.moe_inter != kEI ||
        c.shared_inter != kEI || c.conv_k != 4 || c.n_expert % c.n_group != 0)
        return "config.json: a dimension this port has fixed differs (hidden 2560, 32 heads, 512 experts top-8, ...)";
    return {};
}

void ling32_route(const Ling32Config& cfg, const float* logits, const float* bias, int32_t* ids, float* weights) {
    const int NE = int(cfg.n_expert), NG = int(cfg.n_group), GS = NE / NG, TG = int(cfg.topk_group), K = int(cfg.top_k);
    std::vector<float> s(NE), r(NE);
    for (int e = 0; e < NE; ++e) {
        s[e] = 1.0f / (1.0f + std::exp(-logits[e]));
        r[e] = s[e] + bias[e];
    }
    std::vector<std::pair<float, int>> gs(NG);
    for (int g = 0; g < NG; ++g) {
        float m1 = -1e30f, m2 = -1e30f;
        for (int i = 0; i < GS; ++i) {
            const float v = r[g * GS + i];
            if (v > m1) { m2 = m1; m1 = v; } else if (v > m2) m2 = v;
        }
        gs[g] = {m1 + m2, g};
    }
    std::stable_sort(gs.begin(), gs.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<std::pair<float, int>> cand;
    cand.reserve(size_t(TG) * GS);
    for (int gi = 0; gi < TG; ++gi)
        for (int i = 0; i < GS; ++i) cand.push_back({r[gs[gi].second * GS + i], gs[gi].second * GS + i});
    std::partial_sort(cand.begin(), cand.begin() + K, cand.end(), [](const auto& a, const auto& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    float sum = 0;
    for (int j = 0; j < K; ++j) { ids[j] = cand[j].second; sum += s[ids[j]]; }
    for (int j = 0; j < K; ++j) weights[j] = s[ids[j]] / (sum + 1e-20f) * cfg.routed_scale;
}

std::string ling32_render_prompt(const std::string& system, const std::string& user, bool thinking) {
    const char* instr = thinking ? "detailed thinking on" : "detailed thinking off";
    std::string p = "<role>SYSTEM</role>";
    const bool has = system.find("detailed thinking on") != std::string::npos ||
                     system.find("detailed thinking off") != std::string::npos;
    p += system;
    if (!has) {
        if (!system.empty() && system.back() != '\n') p += "\n";
        p += instr;
    }
    p += "<|role_end|><role>HUMAN</role>" + user + "<|role_end|><role>ASSISTANT</role>";
    p += thinking ? "\n<think>" : "\n<think></think>";
    return p;
}

// ---------------------------------------------------------------------------------------------------------

struct Ling32Model::Impl {
    Ling32Config       cfg;
    Options            opt;
    SafetensorsModel   st;
    std::vector<Card>  cards;
    std::vector<Layer> layers;
    const uint8_t*     emb = nullptr;        // BF16 [vocab, hidden] in the mmap
    float*             final_norm = nullptr; // on the last card
    sycl::half*        lm_head = nullptr;
    int                n_past = 0;
    int                snap_pos = -1;
    std::vector<int32_t> wave_exp, wave_pad, wave_pslot, wave_slot;   // the by-expert prompt pass (forward_chunk)
    std::vector<int32_t> mx_widx, mx_cnt, mx_fill, mx_stage;           // grouped experts of a prompt chunk (use_mx)
    std::vector<int32_t> g_id;                                         // the group's routed experts [n, 8] (use_mx)
    std::vector<float>   g_w;                                          // and their weights
    std::vector<int32_t> mx_score, mx_keep, mx_hot;                    // the group pass's wave order (forward_chunk)
    std::string        snapshot();
    int                ctx_r = 0;            // MLA cache rows: the context rounded up to 256
    int                mla_tb = 0;           // MLA prompt rows a block (load)
    static constexpr int kMlaDec = 15;       // MLA rows a block on the decode route
    bool               rewind(int pos);
    uint64_t           clock = 0;
    uint32_t           epoch = 0;
    Ling32Stats        stats;
    std::string        err;
    std::vector<float> h_host, r_host, w_host;
    std::vector<int32_t> id_host, slot_host;
    // IE_LING32_PROF=1: wait after every phase and sum the wall time per phase (slows the run)
    bool               prof = std::getenv("IE_LING32_PROF") != nullptr;
    // The KDA projections and o_proj stay FP8 codes + block scales on the card (k_gemv_fp8 / k_gemm_fp8).
    // IE_LING32_FP8_GEMV=0: dequantised to fp16 instead, as the other dense matrices
    // IE_LING32_E4M3=0|1|2|3: how k_gemv_fp8 reads and decodes the codes (see there; default 3)
    int                e4mode = std::getenv("IE_LING32_E4M3") ? std::atoi(std::getenv("IE_LING32_E4M3")) : 4;
    bool               fp8_gemv = !(std::getenv("IE_LING32_FP8_GEMV") && std::atoi(std::getenv("IE_LING32_FP8_GEMV")) == 0);
    // Prompt chunks of kMxMin+ tokens run their dense products on the matrix engines (oneDNN), the rows rounded up to a
    // multiple of 128 so one primitive per shape serves every chunk length. IE_LING32_MX=0: the SIMT kernels.
    static constexpr int kMxMin = 16;
    bool               mx = !(std::getenv("IE_LING32_MX") && std::atoi(std::getenv("IE_LING32_MX")) == 0);
    // The KDA recurrence as k_kda_prep + k_kda_scan (a sub-group per 4 state columns) + k_kda_onorm.
    // IE_LING32_KDA_SCAN=0: k_kda_core (a work-group per head).
    bool               kda_scan = !(std::getenv("IE_LING32_KDA_SCAN") && std::atoi(std::getenv("IE_LING32_KDA_SCAN")) == 0);
    // Decode rows' MLA with the heads stacked on the matrix engines (oneDNN). IE_LING32_MLA_STACK=0: the SIMT kernels.
    bool               mla_stack = !(std::getenv("IE_LING32_MLA_STACK") && std::atoi(std::getenv("IE_LING32_MLA_STACK")) == 0);
    // IE_LING32_ROUTELOG=file: the routed expert ids, int32 [T, 8] per (chunk, MoE layer) (for cache studies)
    FILE*              route_log = std::getenv("IE_LING32_ROUTELOG") ? std::fopen(std::getenv("IE_LING32_ROUTELOG"), "wb") : nullptr;
    double             pt[10] = {}, pt_last = 0;
    void tick(sycl::queue& q, int k) {
        if (!prof) return;
        q.wait();
        const double t = now_s();
        pt[k] += t - pt_last;
        pt_last = t;
    }
    void prof_print() {
        if (!prof) return;
        static const char* nm[10] = {"embed/hand-over", "kda proj gemm", "kda conv+recur", "kda o_proj", "mla", "ffn shared/dense+router gemm",
                                     "route (host)", "slot upload", "expert kernels", "head"};
        double tot = 0;
        for (double v : pt) tot += v;
        for (int i = 0; i < 10; ++i) std::fprintf(stderr, "ling32 prof: %-30s %8.3f s %5.1f %%\n", nm[i], pt[i], 100 * pt[i] / tot);
        for (double& v : pt) v = 0;
    }

    ~Impl() {
        if (route_log) std::fclose(route_log);
        for (auto& c : cards) {
            try { c.q.wait(); } catch (...) {}
            for (void* p : c.allocs) sycl::free(p, c.q);
        }
    }

    const SafeTensorInfo* find(const std::string& name, const char* dtype, std::vector<int64_t> shape) {
        if (!err.empty()) return nullptr;
        const SafeTensorInfo* t = st.find(name);
        if (!t) { err = "missing tensor " + name; return nullptr; }
        if (t->dtype_str != dtype || t->shape != shape) {
            err = "tensor " + name + ": unexpected dtype/shape (" + t->dtype_str + ")";
            return nullptr;
        }
        return t;
    }

    template <class T>
    void upload(Card& c, T* dst, const std::vector<T>& host) {
        if (!dst || !c.err.empty()) return;
        c.q.memcpy(dst, host.data(), host.size() * sizeof(T)).wait();
    }

    // FP8 [N, K] + scale grid -> fp16, appended to `host`
    void fp8_host(std::vector<uint16_t>& out, const std::string& name, int64_t N, int64_t K) {
        const SafeTensorInfo* w = find(name + ".weight", "F8_E4M3", {N, K});
        const SafeTensorInfo* s = find(name + ".weight_scale_inv", "F32", {(N + 127) / 128, (K + 127) / 128});
        if (!w || !s) return;
        const size_t base = out.size();
        out.resize(base + size_t(N) * size_t(K));
        uint16_t* const host = out.data() + base;
        const int64_t KB = (K + 127) / 128;
        const float*  sc = reinterpret_cast<const float*>(s->data);
        std::atomic<int> bad{0};
        parallel_rows(N, [&](int64_t a, int64_t b) {
            float lut[256];
            for (int i = 0; i < 256; ++i) lut[i] = e4m3_host(uint8_t(i));
            for (int64_t n = a; n < b; ++n) {
                const uint8_t* src = w->data + n * K;
                uint16_t*      dst = host + n * K;
                float          srow[64];
                std::memcpy(srow, sc + (n / 128) * KB, size_t(KB) * 4);
                for (int64_t k = 0; k < K; ++k) {
                    if ((src[k] & 0x7F) == 0x7F) bad.store(1);
                    dst[k] = f32_to_f16(lut[src[k]] * srow[k >> 7]);
                }
            }
        });
        if (bad.load()) err = "tensor " + name + ": NaN code in FP8 weights";
    }

    // An FP8 matrix kept as codes on the card: the dtype / shape of the pair, no NaN code
    void fp8_check(const std::string& name, int64_t N, int64_t K) {
        const SafeTensorInfo* w = find(name + ".weight", "F8_E4M3", {N, K});
        const SafeTensorInfo* s = find(name + ".weight_scale_inv", "F32", {(N + 127) / 128, (K + 127) / 128});
        if (!w || !s) return;
        std::atomic<int> bad{0};
        parallel_rows(N, [&](int64_t a, int64_t b) {
            int f = 0;
            for (const uint8_t *x = w->data + a * K, *e = w->data + b * K; x < e; ++x) f |= ((*x & 0x7F) == 0x7F);
            if (f) bad.store(1);
        });
        if (bad.load()) err = "tensor " + name + ": NaN code in FP8 weights";
    }

    // FP8 matrices [N, K] (N, K multiples of 128), stacked by rows, as codes + stacked scale grids on the card
    void fp8_dev(Card& c, const std::vector<std::string>& names, int64_t N, int64_t K, uint8_t*& codes, float*& scales) {
        for (const auto& n : names) fp8_check(n, N, K);
        if (!err.empty()) return;
        const size_t nb = size_t(N) * size_t(K), ns = size_t(N / 128) * size_t(K / 128);
        codes  = c.alloc<uint8_t>(names.size() * nb);
        scales = c.alloc<float>(names.size() * ns);
        if (!codes || !scales) return;
        for (size_t i = 0; i < names.size(); ++i) {
            c.q.memcpy(codes + i * nb, st.find(names[i] + ".weight")->data, nb);
            c.q.memcpy(scales + i * ns, st.find(names[i] + ".weight_scale_inv")->data, ns * 4);
        }
        c.q.wait();
    }

    // FP8 matrices of the same K, stacked by rows -> fp16 on the card
    sycl::half* fp8_f16(Card& c, const std::vector<std::string>& names, int64_t N, int64_t K) {
        std::vector<uint16_t> host;
        host.reserve(names.size() * size_t(N) * size_t(K));
        for (const auto& n : names) fp8_host(host, n, N, K);
        if (!err.empty()) return nullptr;
        sycl::half* d = c.alloc<sycl::half>(host.size());
        if (d) c.q.memcpy(d, host.data(), host.size() * 2).wait();
        return d;
    }
    sycl::half* fp8_f16(Card& c, const std::string& name, int64_t N, int64_t K) {
        return fp8_f16(c, std::vector<std::string>{name}, N, K);
    }

    // BF16 [N, K] -> fp16 (exact inside fp16's exponent range), appended to `out`
    void bf16_host(std::vector<uint16_t>& out, const std::string& name, int64_t N, int64_t K) {
        const SafeTensorInfo* w = find(name, "BF16", {N, K});
        if (!w) return;
        const size_t base = out.size();
        out.resize(base + size_t(N) * size_t(K));
        uint16_t* const host = out.data() + base;
        const uint16_t* src = reinterpret_cast<const uint16_t*>(w->data);
        parallel_rows(N, [&](int64_t a, int64_t b) {
            for (int64_t i = a * K; i < b * K; ++i) host[size_t(i)] = f32_to_f16(bf16_to_f32(src[i]));
        });
    }
    sycl::half* up16(Card& c, const std::vector<uint16_t>& host) {
        if (!err.empty()) return nullptr;
        sycl::half* d = c.alloc<sycl::half>(host.size());
        if (d) c.q.memcpy(d, host.data(), host.size() * 2).wait();
        return d;
    }
    sycl::half* bf16_f16(Card& c, const std::string& name, int64_t N, int64_t K) {
        std::vector<uint16_t> host;
        bf16_host(host, name, N, K);
        return up16(c, host);
    }

    std::vector<float> host_f32(const std::string& name, std::vector<int64_t> shape, bool bf16) {
        const SafeTensorInfo* w = find(name, bf16 ? "BF16" : "F32", shape);
        if (!w) return {};
        std::vector<float> v(size_t(w->numel()));
        if (bf16) {
            const uint16_t* s = reinterpret_cast<const uint16_t*>(w->data);
            for (size_t i = 0; i < v.size(); ++i) v[i] = bf16_to_f32(s[i]);
        } else {
            std::memcpy(v.data(), w->data, v.size() * 4);
        }
        return v;
    }

    float* dev_f32(Card& c, const std::vector<float>& v) {
        if (v.empty()) return nullptr;
        float* d = c.alloc<float>(v.size());
        upload(c, d, v);
        return d;
    }

    std::string load(const std::string& dir, const Options& o);
    void        reset();
    std::string ensure_slots(Layer& L, int li, const int32_t* ids, int n_tok, int32_t* slots_out,
                             const int32_t* keep = nullptr, int n_keep = 0);   // keep: resident experts not to evict
    std::string forward_chunk(const int32_t* ids, int T, bool want_last, Ling32Dump* dump);
    std::string eval(const int32_t* ids, int n, std::vector<float>* logits, Ling32Dump* dump, int32_t* amax);
};

std::string Ling32Model::Impl::load(const std::string& dir, const Options& o) {
    opt = o;
    opt.gpus  = std::clamp(opt.gpus, 1, 2);
    opt.chunk = std::clamp(opt.chunk, 1, kMaxChunk);
    const double t0 = now_s();
    {
        FILE* f = std::fopen((dir + "/config.json").c_str(), "rb");
        if (!f) return "cannot open " + dir + "/config.json";
        std::string text;
        char        buf[4096];
        size_t      n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, n);
        std::fclose(f);
        if (auto e = ling32_parse_config(text, cfg); !e.empty()) return e;
    }
    if (auto e = st.open(dir); !e.empty()) return "ling32: " + e;

    std::vector<sycl::device> devs, b70;
    for (const auto& p : sycl::platform::get_platforms()) {
        if (p.get_info<sycl::info::platform::name>().find("Level-Zero") == std::string::npos) continue;
        for (const auto& d : p.get_devices(sycl::info::device_type::gpu)) {
            devs.push_back(d);
            if (d.get_info<sycl::info::device::name>().find("B70") != std::string::npos) b70.push_back(d);
        }
    }
    if (!b70.empty()) devs = b70;
    if (devs.empty()) return "ling32: no Level-Zero GPU";
    if (int(devs.size()) < opt.gpus) opt.gpus = int(devs.size());
    cards.resize(size_t(opt.gpus));
    for (int i = 0; i < opt.gpus; ++i) {
        if (!devs[size_t(i)].has(sycl::aspect::fp16)) return "ling32: the GPU has no fp16";
        cards[size_t(i)].q = sycl::queue(devs[size_t(i)], sycl::property::queue::in_order{});   // one context per card
        std::vector<float> lut(256);
        for (int b = 0; b < 256; ++b) lut[size_t(b)] = e4m3_host(uint8_t(b));
        cards[size_t(i)].e4lut = dev_f32(cards[size_t(i)], lut);
    }

    const int NL = int(cfg.n_layer);
    // two cards: the split that balances the MoE layers (their slot caches are what fills the cards)
    const int split = opt.gpus == 2 ? int(cfg.first_dense) + (NL - int(cfg.first_dense)) / 2 : NL;
    layers.resize(size_t(NL));
    const int T = opt.chunk, ctx = opt.ctx;
    const int G = std::max(opt.chunk, opt.group);   // tokens a forward group (eval)
    ctx_r = (ctx + 255) / 256 * 256;

    for (int li = 0; li < NL && err.empty(); ++li) {
        Layer& L = layers[size_t(li)];
        L.card = li < split ? 0 : 1;
        L.mla  = cfg.is_mla(uint32_t(li));
        L.moe  = cfg.is_moe(uint32_t(li));
        Card& c = cards[size_t(L.card)];
        const std::string P = "model.layers." + std::to_string(li) + ".";
        L.in_norm   = dev_f32(c, host_f32(P + "input_layernorm.weight", {kH}, true));
        L.post_norm = dev_f32(c, host_f32(P + "post_attention_layernorm.weight", {kH}, true));
        if (!L.mla) {
            const std::string A = P + "attention.";
            if (!fp8_gemv) {
                std::vector<uint16_t> host;
                host.reserve((size_t(5) * kKC + kNH) * kH);
                for (const char* n : {"q_proj", "k_proj", "v_proj", "f_proj", "g_proj"}) fp8_host(host, A + n, kKC, kH);
                bf16_host(host, A + "b_proj.weight", kNH, kH);
                L.kqkvfg = up16(c, host);
                L.ko = fp8_f16(c, A + "o_proj", kH, kKC);
            } else {
                for (const char* n : {"q_proj", "k_proj", "v_proj", "f_proj", "g_proj"}) fp8_check(A + n, kKC, kH);
                fp8_check(A + "o_proj", kH, kKC);
                L.kb = bf16_f16(c, A + "b_proj.weight", kNH, kH);
            }
            if (fp8_gemv && err.empty()) {
                const size_t qs = size_t(kKC / 128) * (kH / 128);
                L.kq8 = c.alloc<uint8_t>(size_t(5) * kKC * kH);
                L.kqs = c.alloc<float>(5 * qs);
                L.ko8 = c.alloc<uint8_t>(size_t(kH) * kKC);
                L.kos = c.alloc<float>(qs);
                if (L.kq8 && L.kqs && L.ko8 && L.kos) {
                    int i = 0;
                    for (const char* n : {"q_proj", "k_proj", "v_proj", "f_proj", "g_proj", "o_proj"}) {
                        const SafeTensorInfo* w  = st.find(A + n + ".weight");            // dtype / shape checked by fp8_host
                        const SafeTensorInfo* sc = st.find(A + n + ".weight_scale_inv");
                        if (!w || !sc) { err = "missing tensor " + A + n; break; }
                        if (i < 5) {
                            c.q.memcpy(L.kq8 + size_t(i) * kKC * kH, w->data, size_t(kKC) * kH);
                            c.q.memcpy(L.kqs + size_t(i) * qs, sc->data, qs * 4);
                        } else {
                            c.q.memcpy(L.ko8, w->data, size_t(kH) * kKC);
                            c.q.memcpy(L.kos, sc->data, qs * 4);
                        }
                        ++i;
                    }
                    c.q.wait();
                }
            }
            {
                std::vector<float> cw;
                for (const char* n : {"q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"}) {
                    auto v = host_f32(A + n, {kKC, 1, 4}, true);
                    cw.insert(cw.end(), v.begin(), v.end());
                }
                L.cw = dev_f32(c, cw);
            }
            auto a = host_f32(A + "A_log", {kNH}, false);
            for (auto& v : a) v = std::exp(v);
            L.A     = dev_f32(c, a);
            L.dt    = dev_f32(c, host_f32(A + "dt_bias", {kKC}, false));
            L.onorm = dev_f32(c, host_f32(A + "o_norm.weight", {kKD}, true));
            L.S     = c.alloc<float>(size_t(kNH) * kKD * kKD, true);
            L.tail  = c.alloc<float>(size_t(9) * kKC, true);
        } else {
            const std::string A = P + "attention.";
            L.mq     = fp8_f16(c, A + "q_proj", int64_t(kNH) * kQD, kH);
            L.mkva   = fp8_f16(c, A + "kv_a_proj_with_mqa", kRank + kRope, kH);
            L.mkvb   = fp8_f16(c, A + "kv_b_proj", int64_t(kNH) * (kNope + kVD), kRank);
            L.mdense = fp8_f16(c, A + "dense", kH, int64_t(kNH) * kVD);
            L.mnorm  = dev_f32(c, host_f32(A + "kv_a_layernorm.weight", {kRank}, true));
            L.mgate  = dev_f32(c, host_f32(A + "g_proj.weight", {kNH, kH}, true));
            L.lat    = c.alloc<sycl::half>(size_t(ctx_r) * kLat, true);   // zeroed: the prompt products read whole 256-row steps
        }
        const std::string M = P + "mlp.";
        if (!L.moe) {
            L.f_inter = int(cfg.inter);
            L.fgu = fp8_f16(c, {M + "gate_proj", M + "up_proj"}, cfg.inter, kH);
            L.fd = fp8_f16(c, M + "down_proj", kH, cfg.inter);
        } else {
            L.f_inter = kEI;
            L.f_lim   = cfg.shared_limit[size_t(li)];
            L.e_lim   = cfg.expert_limit[size_t(li)];
            if (fp8_gemv) {
                fp8_dev(c, {M + "shared_experts.gate_proj", M + "shared_experts.up_proj"}, kEI, kH, L.fgu8, L.fgus);
                fp8_dev(c, {M + "shared_experts.down_proj"}, kH, kEI, L.fd8, L.fds);
            } else {
                L.fgu = fp8_f16(c, {M + "shared_experts.gate_proj", M + "shared_experts.up_proj"}, kEI, kH);
                L.fd = fp8_f16(c, M + "shared_experts.down_proj", kH, kEI);
            }
            L.router = dev_f32(c, host_f32(M + "gate.weight", {kNE, kH}, true));
            L.bias   = host_f32(M + "gate.expert_bias", {kNE}, false);
            L.src.resize(kNE);
            for (int e = 0; e < kNE && err.empty(); ++e) {
                const std::string E = M + "experts." + std::to_string(e) + ".";
                static const char* nm[3] = {"gate_proj", "up_proj", "down_proj"};
                for (int k = 0; k < 3; ++k) {
                    const int64_t N = k == 2 ? kH : kEI, K = k == 2 ? kEI : kH;
                    const auto* w = find(E + nm[k] + ".weight", "F8_E4M3", {N, K});
                    const auto* s = find(E + nm[k] + ".weight_scale_inv", "F32", {N / 128, K / 128});
                    if (!w || !s) break;
                    L.src[size_t(e)].w[k] = w->data;
                    L.src[size_t(e)].s[k] = s->data;
                }
            }
        }
        if (!c.err.empty()) err = c.err;
        if (opt.verbose && (li % 6 == 5 || li == NL - 1))
            std::fprintf(stderr, "ling32: layer %d loaded (%.1f s)\n", li, now_s() - t0);
    }
    if (!err.empty()) return "ling32: " + err;

    if (const auto* e = find("model.word_embeddings.weight", "BF16", {int64_t(cfg.vocab), kH})) emb = e->data;
    Card& last = cards.back();
    final_norm = dev_f32(last, host_f32("model.norm.weight", {kH}, true));
    lm_head    = bf16_f16(last, "lm_head.weight", cfg.vocab, kH);
    last.logits = last.alloc<float>(cfg.vocab);
    last.amax   = last.alloc<int32_t>(kAmaxBlocks + 4);
    last.amax_v = last.alloc<float>(kAmaxBlocks);
    if (!err.empty()) return "ling32: " + err;

    std::vector<float> invf(kRope / 2);
    for (int i = 0; i < kRope / 2; ++i) invf[size_t(i)] = 1.0f / std::pow(cfg.rope_theta, float(2 * i) / float(kRope));
    for (size_t ci = 0; ci < cards.size(); ++ci) {
        Card& c = cards[ci];
        stats.dense_bytes[ci] = c.bytes;
        const size_t W = std::max<size_t>(cfg.inter, size_t(kNH) * kQD);
        // the matrix-engine route writes its products for the chunk's rows rounded up to 128 (TR rows)
        mx = mx && T >= kMxMin && onednn_available();
        const size_t TR = mx ? (size_t(T) + 127) / 128 * 128 : size_t(T);
        c.h = c.alloc<float>(size_t(G) * kH);   // the hidden rows of a whole group of chunks (forward_chunk)
        c.x = c.alloc<float>(TR * kH);
        for (auto& p : c.p) p = c.alloc<float>(TR * W);
        c.pk = c.alloc<float>(TR * (5 * kKC + kNH));
        c.cc = c.alloc<float>(size_t(T) * 3 * kKC);
        c.o    = c.alloc<float>(size_t(T) * kKC);
        c.mc   = c.alloc<float>(TR * (kRank + kRope));
        c.ml   = c.alloc<float>(size_t(T) * kRank);
        c.mg   = c.alloc<float>(TR * kNH);
        {   // MLA scratch: prompt rows a block of mla_tb (the scores [mla_tb, ctx_r] fp32 within ~256 MiB), decode rows 15 at a time
            mla_tb = int(std::clamp<size_t>((size_t(256) << 20) / (size_t(ctx_r) * 4) / 128 * 128, 128, TR));
            const size_t srows = std::max<size_t>(mx ? size_t(mla_tb) : 0, size_t(kNH) * kMlaDec);
            c.S    = c.alloc<float>(srows * size_t(ctx_r));
            c.qa32 = c.alloc<float>(size_t(kMlaDec) * kNH * kLat);
            c.mall = c.alloc<float>(size_t(kNH) * std::max<size_t>(mx ? TR : 0, kMlaDec) * kLat);
            c.lsum = c.alloc<float>(size_t(kNH) * TR);
            if (mx) {
                c.qa16 = c.alloc<sycl::half>(size_t(kNH) * TR * kLat);
                c.p16  = c.alloc<sycl::half>(size_t(mla_tb) * size_t(ctx_r));
            }
        }
        c.r    = c.alloc<float>(TR * kNE);
        if (mx) {
            // widest expanded matrix: the KDA projections + beta [5*4096 + 32, hidden]; widest activation: the dense
            // FFN's down input [., inter]; widest product not written in place: the dense FFN's [gate | up]
            c.w16 = c.alloc<sycl::half>(size_t(5 * kKC + kNH) * kH);
            c.a16 = c.alloc<sycl::half>(TR * std::max<size_t>({size_t(kH), size_t(kKC), size_t(cfg.inter), size_t(kNH) * kVD}));
            c.tmp = c.alloc<float>(TR * std::max<size_t>(2 * size_t(cfg.inter), size_t(kH)));
            const size_t J = size_t(T) * kTopK;
            c.jobs = c.alloc<int32_t>(2 * J + size_t(G) * kTopK + 3 * (J / 32 + kNE + 8));   // jt, jw [J] | inv [G, 8] | tiles
            c.yj   = c.alloc<float>(J * kH);
            c.gx   = c.alloc<sycl::half>(size_t(G) * kH);   // the group's expert inputs (fp16)
        }
        c.sel  = c.alloc<int32_t>(size_t(T) * 16);
        c.hb   = c.alloc<float>(size_t(T) * kTopK * kEI);
        c.dump = c.alloc<float>(size_t(NL) * kH);
        c.dump_attn = c.alloc<float>(size_t(NL) * kH);
        c.invf = dev_f32(c, invf);
        if (!c.err.empty()) return "ling32: " + c.err;
        stats.other_bytes[ci] = c.bytes - stats.dense_bytes[ci];

        int n_moe = 0;
        for (auto& L : layers) n_moe += (L.card == int(ci) && L.moe);
        if (!n_moe) continue;
        const double budget = opt.vram_gb * 1073741824.0 - double(c.bytes);
        int C = int(std::min<double>(kNE, std::floor(budget / double(n_moe) / double(kSlotBytes))));
        if (C < kTopK) return "ling32: the VRAM budget leaves fewer than 8 expert slots per layer";
        stats.slots_per_layer[ci] = uint32_t(C);
        for (auto& L : layers) {
            if (L.card != int(ci) || !L.moe) continue;
            L.C     = C;
            L.slots = c.alloc<uint8_t>(size_t(C) * kSlotBytes);
            L.slot_of.assign(kNE, -1);
            L.exp_of.assign(size_t(C), -1);
            L.stamp.assign(size_t(C), 0);
            L.need.assign(kNE, 0);
        }
        if (!c.err.empty()) return "ling32: " + c.err;
        stats.slot_bytes[ci] = c.bytes - stats.dense_bytes[ci] - stats.other_bytes[ci];
        c.q.wait();
    }
    // The experts as contiguous records (the slot layout) in pinned host memory: host USM in the layer's card's
    // context, which the runtime copies to the card without staging.
    {
        bool pin = opt.pin_experts;
        if (const char* e = std::getenv("IE_LING32_PIN")) pin = std::atoi(e) != 0;
        int n_moe = 0;
        for (auto& L : layers) n_moe += L.moe;
        const uint64_t need = uint64_t(n_moe) * kNE * kSlotBytes;
        if (pin) {
            unsigned long avail_kb = 0;
            if (FILE* f = std::fopen("/proc/meminfo", "r")) {
                char line[256];
                while (std::fgets(line, sizeof line, f))
                    if (std::sscanf(line, "MemAvailable: %lu kB", &avail_kb) == 1) break;
                std::fclose(f);
            }
            if (uint64_t(avail_kb) * 1024 < need + (30ull << 30)) {
                pin = false;
                if (opt.verbose)
                    std::fprintf(stderr, "ling32: %.0f GiB of host memory available, the experts need %.0f + 30: they stay in the mmapped shards\n",
                                 double(avail_kb) / 1048576.0, double(need) / 1073741824.0);
            }
        }
        if (pin) {
            const double tp = now_s();
            for (auto& L : layers) {
                if (!L.moe) continue;
                Card& c = cards[size_t(L.card)];
                L.pinned = true;
                for (int b = 0; b < kRecBlocks && L.pinned; ++b) {
                    void* p = nullptr;
                    try { p = sycl::malloc_host(size_t(kRecPer) * kSlotBytes, c.q); } catch (...) { p = nullptr; }
                    if (!p) { L.pinned = false; break; }
                    c.allocs.push_back(p);
                    L.host_rec[b] = static_cast<uint8_t*>(p);
                }
                if (!L.pinned) {
                    if (opt.verbose) std::fprintf(stderr, "ling32: no more pinned host memory: the remaining layers' experts stay in the mmapped shards\n");
                    break;
                }
                stats.pin_bytes += uint64_t(kNE) * kSlotBytes;
            }
            std::atomic<int> next{0};
            std::vector<std::thread> th;
            for (int i = 0; i < 16; ++i)
                th.emplace_back([&] {
                    // O_DIRECT through an aligned bounce buffer: the page cache cannot hold the shards beside
                    // the pinned copy, and faulting the mapping in reads the NVMe at under 1 GiB/s
                    const size_t bcap = (size_t(kGU) + 8192) & ~size_t(4095);
                    void*        bounce = nullptr;
                    if (posix_memalign(&bounce, 4096, bcap) != 0) bounce = nullptr;
                    auto rd = [&](uint8_t* d, const uint8_t* src, size_t n) {
                        int fd = -1, dfd = -1;
                        uint64_t off = 0;
                        if (bounce && st.locate(src, fd, dfd, off) && dfd >= 0) {
                            const uint64_t a = off & ~uint64_t(4095);
                            const size_t   len = size_t((off + n + 4095) & ~uint64_t(4095)) - size_t(a);
                            size_t got = 0;
                            while (len <= bcap && got < size_t(off - a) + n) {
                                const ssize_t r = ::pread(dfd, static_cast<uint8_t*>(bounce) + got, len - got, off_t(a + got));
                                if (r <= 0 || (r & 4095)) { if (r > 0) got += size_t(r); break; }
                                got += size_t(r);
                            }
                            if (got >= size_t(off - a) + n) {
                                std::memcpy(d, static_cast<uint8_t*>(bounce) + (off - a), n);
                                return;
                            }
                        }
                        std::memcpy(d, src, n);   // the mapping
                    };
                    for (int j; (j = next.fetch_add(1)) < NL * kNE;) {
                        Layer& L = layers[size_t(j / kNE)];
                        if (!L.pinned) continue;
                        const int   e   = j % kNE;
                        uint8_t*    dst = L.host_rec[e / kRecPer] + uint64_t(e % kRecPer) * kSlotBytes;
                        const auto& x   = L.src[size_t(e)];
                        for (int k = 0; k < 3; ++k) {
                            rd(dst + uint64_t(k) * kGU, x.w[k], kGU);
                            rd(dst + 3 * kGU + uint64_t(k) * kScG * 4, x.s[k], size_t(kScG) * 4);
                        }
                    }
                    std::free(bounce);
                });
            for (auto& t : th) t.join();
            stats.pin_s = now_s() - tp;
            if (opt.verbose)
                std::fprintf(stderr, "ling32: %.1f GiB of experts read into pinned host memory in %.1f s (%.2f GiB/s)\n",
                             double(stats.pin_bytes) / 1073741824.0, stats.pin_s, double(stats.pin_bytes) / 1073741824.0 / stats.pin_s);
        }
    }
    if (opt.verbose) {
        for (size_t ci = 0; ci < cards.size(); ++ci)
            std::fprintf(stderr, "ling32: card %zu: dense %.2f GiB, state+scratch %.2f GiB, %u expert slots/layer (%.2f GiB)\n",
                         ci, stats.dense_bytes[ci] / 1073741824.0, stats.other_bytes[ci] / 1073741824.0,
                         stats.slots_per_layer[ci], stats.slot_bytes[ci] / 1073741824.0);
        std::fprintf(stderr, "ling32: loaded in %.1f s\n", now_s() - t0);
    }
    return {};
}

void Ling32Model::Impl::reset() {
    for (auto& L : layers) {
        if (L.mla) continue;
        auto& q = cards[size_t(L.card)].q;
        q.fill(L.S, 0.0f, size_t(kNH) * kKD * kKD);
        q.fill(L.tail, 0.0f, size_t(9) * kKC);
    }
    for (auto& c : cards) c.q.wait();
    n_past = 0;
    snap_pos = -1;
}

// Makes every expert of ids[n_tok * 8] resident in the layer's slot cache (the caller guarantees the distinct
// count <= C) and writes their slots.
std::string Ling32Model::Impl::ensure_slots(Layer& L, int li, const int32_t* ids, int n_tok, int32_t* slots_out,
                                            const int32_t* keep, int n_keep) {
    (void)li;
    auto& q = cards[size_t(L.card)].q;
    ++epoch;
    for (int i = 0; i < n_tok * kTopK; ++i) L.need[size_t(ids[i])] = epoch;
    for (int i = 0; i < n_keep; ++i) L.need[size_t(keep[i])] = epoch;
    for (int i = 0; i < n_tok * kTopK; ++i) {
        const int e = ids[i];
        int s = L.slot_of[size_t(e)];
        if (s < 0) {
            ++stats.expert_misses;
            uint64_t best = UINT64_MAX;
            for (int k = 0; k < L.C; ++k) {
                const int16_t pe = L.exp_of[size_t(k)];
                if (pe >= 0 && L.need[size_t(pe)] == epoch) continue;
                if (L.stamp[size_t(k)] < best) { best = L.stamp[size_t(k)]; s = k; }
            }
            if (s < 0) return "ling32: no free expert slot";
            if (L.exp_of[size_t(s)] >= 0) L.slot_of[size_t(L.exp_of[size_t(s)])] = -1;
            L.exp_of[size_t(s)] = int16_t(e);
            L.slot_of[size_t(e)] = int16_t(s);
            const double   t0 = now_s();
            uint8_t*       sb = L.slots + uint64_t(s) * kSlotBytes;
            const auto&    x  = L.src[size_t(e)];
            if (L.pinned) {   // one queued copy from host USM (the record has the slot's layout)
                q.memcpy(sb, L.host_rec[e / kRecPer] + uint64_t(e % kRecPer) * kSlotBytes, kSlotBytes);
            } else {
                for (int k = 0; k < 3; ++k) {
                    q.memcpy(sb + uint64_t(k) * kGU, x.w[k], kGU);
                    q.memcpy(sb + 3 * kGU + uint64_t(k) * kScG * 4, x.s[k], size_t(kScG) * 4);
                }
            }
            stats.upload_s += now_s() - t0;
        } else {
            ++stats.expert_hits;
        }
        L.stamp[size_t(s)] = ++clock;
        slots_out[i] = s;
    }
    return {};
}

// A group of n prompt rows, layer by layer: the group's K equal chunks (at most opt.chunk rows) each run a layer's
// attention / dense FFN / router, then (prompt chunks on the matrix route) the layer's routed experts run once for the
// whole group, in waves of the layer's slots -- an expert is uploaded at most once per layer per group, not once per
// chunk. c.h holds the group's hidden rows; a chunk's code sees c.h moved to its first row.
std::string Ling32Model::Impl::forward_chunk(const int32_t* ids, int n, bool want_last, Ling32Dump* dump) {
    const int NL = int(cfg.n_layer);
    const float eps = cfg.eps;
    const int K = (n + opt.chunk - 1) / opt.chunk;
    h_host.resize(size_t(n) * kH);
    for (int t = 0; t < n; ++t) {
        if (ids[t] < 0 || uint32_t(ids[t]) >= cfg.vocab) return "ling32: token id out of range";
        const uint16_t* row = reinterpret_cast<const uint16_t*>(emb) + size_t(ids[t]) * kH;
        for (int i = 0; i < kH; ++i) h_host[size_t(t) * kH + i] = bf16_to_f32(row[i]);
    }
    if (prof) { for (auto& c : cards) c.q.wait(); pt_last = now_s(); }
    cards[0].q.memcpy(cards[0].h, h_host.data(), h_host.size() * 4).wait();
    tick(cards[0].q, 0);
    g_id.resize(size_t(n) * kTopK);
    g_w.resize(size_t(n) * kTopK);

    for (int li = 0; li < NL; ++li) {
        Layer& L = layers[size_t(li)];
        Card&  c = cards[size_t(L.card)];
        auto&  q = c.q;
        if (li > 0 && layers[size_t(li - 1)].card != L.card) {
            Card& pc = cards[size_t(layers[size_t(li - 1)].card)];
            pc.q.memcpy(h_host.data(), pc.h, h_host.size() * 4).wait();
            q.memcpy(c.h, h_host.data(), h_host.size() * 4).wait();
            tick(q, 0);
        }
        float* const Hg = c.h;
        struct HRestore { float*& p; float* v; ~HRestore() { p = v; } } h_restore{c.h, Hg};   // any exit: c.h = the group
        bool deferred = false;   // the layer's routed experts run for the whole group below
        for (int k = 0, off = 0; k < K; off += n / K + (k < n % K), ++k) {
        const int  T = n / K + (k < n % K), pos0 = n_past + off;
        const bool last = want_last && k == K - 1;
        c.h = Hg + size_t(off) * kH;
        k_rmsnorm(q, c.h, kH, L.in_norm, c.x, kH, kH, T, eps);
        // matrix engines for this chunk: fp16 A [TP, K] (rows past T zero) x fp16 W [N, K] -> fp32 Y [TP, N]
        const bool use_mx = c.w16 && T >= kMxMin;
        const int  TP     = (T + 127) / 128 * 128;
        auto mm = [&](const float* X, int xs, int K, const sycl::half* W, int N, float* Y) {
            k_to_f16(q, X, xs, c.a16, K, T, TP);
            gemm_nt_f16_onednn(q, c.a16, W, Y, uint32_t(TP), uint32_t(N), uint32_t(K));
        };
        if (!L.mla) {
            const int PS = 5 * kKC + kNH;
            if (use_mx) {   // [q|k|v|f|g] expanded, beta's 32 rows after them: one product writes the P layout
                const sycl::half* W = L.kqkvfg;
                if (L.kq8) {
                    k_fp8_to_f16(q, L.kq8, L.kqs, 5 * kKC, kH, c.w16);
                    q.memcpy(c.w16 + size_t(5 * kKC) * kH, L.kb, size_t(kNH) * kH * sizeof(sycl::half));
                    W = c.w16;
                }
                mm(c.x, kH, kH, W, PS, c.pk);
            } else if (L.kq8) {   // FP8 codes: half the bytes of fp16; beta (BF16 in the checkpoint) is its own small fp16 matrix
                if (T == 1) k_gemv_fp8(q, L.kq8, L.kqs, 5 * kKC, kH, c.x, c.pk, false, e4mode, c.e4lut);
                else k_gemm_fp8(q, L.kq8, L.kqs, 5 * kKC, kH, c.x, kH, c.pk, PS, T, false);
                k_gemm<sycl::half>(q, L.kb, kNH, kH, c.x, kH, c.pk + 5 * kKC, PS, T, false);
            } else {
                k_gemm<sycl::half>(q, L.kqkvfg, PS, kH, c.x, kH, c.pk, PS, T, false);
            }
            tick(q, 1);
            k_conv_silu(q, c.pk, PS, L.cw, L.tail, c.cc, 3 * kKC, T);
            if (kda_scan) {
                k_kda_prep(q, c.cc, c.pk, PS, L.A, L.dt, T, cfg.kda_lower_bound);
                k_kda_scan(q, L.S, c.cc, c.pk, PS, c.o, T);
                k_kda_onorm(q, c.o, c.pk, PS, L.onorm, T, 1e-6f);
            } else {
                k_kda_core(q, L.S, c.cc, c.pk, PS, L.A, L.dt, L.onorm, c.o, T, cfg.kda_lower_bound, 1e-6f);
            }
            tick(q, 2);
            if (use_mx) {
                const sycl::half* W = L.ko;
                if (L.ko8) { k_fp8_to_f16(q, L.ko8, L.kos, kH, kKC, c.w16); W = c.w16; }
                mm(c.o, kKC, kKC, W, kH, c.tmp);
                k_add(q, c.h, c.tmp, size_t(T) * kH);
            } else if (T == 1 && L.ko8) k_gemv_fp8(q, L.ko8, L.kos, kH, kKC, c.o, c.h, true, e4mode, c.e4lut);
            else if (L.ko8) k_gemm_fp8(q, L.ko8, L.kos, kH, kKC, c.o, kKC, c.h, kH, T, true);
            else k_gemm<sycl::half>(q, L.ko, kH, kKC, c.o, kKC, c.h, kH, T, true);
            tick(q, 3);
        } else {
            if (use_mx) {
                k_to_f16(q, c.x, kH, c.a16, kH, T, TP);   // one fp16 copy of x for both products
                gemm_nt_f16_onednn(q, c.a16, L.mq, c.p[0], uint32_t(TP), uint32_t(kNH * kQD), uint32_t(kH));
                gemm_nt_f16_onednn(q, c.a16, L.mkva, c.mc, uint32_t(TP), uint32_t(kRank + kRope), uint32_t(kH));
            } else {
                k_gemm<sycl::half>(q, L.mq, kNH * kQD, kH, c.x, kH, c.p[0], kNH * kQD, T, false);
                k_gemm<sycl::half>(q, L.mkva, kRank + kRope, kH, c.x, kH, c.mc, kRank + kRope, T, false);
            }
            k_rmsnorm(q, c.mc, kRank + kRope, L.mnorm, c.ml, kRank, kRank, T, eps);
            k_gemm<float>(q, L.mgate, kNH, kH, c.x, kH, c.mg, kNH, T, false);
            k_mla_lat_store(q, c.p[0], c.mc, c.ml, L.lat, c.invf, pos0, T);
            if (use_mx) {   // per head, rows in blocks of mla_tb: S = QA LAT^T, P = exp, M = P LAT (matrix engines)
                k_mla_absorb<sycl::half>(q, c.p[0], L.mkvb, c.qa16, T, TP, size_t(TP) * kLat, kLat);
                for (int h = 0; h < kNH; ++h)
                    for (int t0 = 0; t0 < T; t0 += mla_tb) {
                        const int M   = std::min(mla_tb, TP - t0);
                        const int npr = std::min(ctx_r, (pos0 + std::min(t0 + M, T) + 255) / 256 * 256);
                        const size_t row = size_t(h) * TP + size_t(t0);
                        gemm_attn_qk_onednn(q, c.qa16 + row * kLat, L.lat, c.S, uint32_t(M), uint32_t(npr), uint32_t(kLat));
                        k_mla_softmax16(q, c.S, npr, c.p16, c.lsum + row, pos0 + t0, M, 1);
                        gemm_attn_pv_onednn(q, c.p16, L.lat, c.mall + row * kLat, uint32_t(M), uint32_t(kLat), uint32_t(npr));
                    }
                k_mla_out(q, c.mall, size_t(TP) * kLat, kLat, c.lsum, L.mkvb, c.mg, c.o, T);
            } else if (c.p16 && mla_stack) {   // decode rows, the 32 heads stacked as rows of one product (they share LAT)
                const int tb = std::max(1, mla_tb / kNH);
                for (int t0 = 0; t0 < T; t0 += tb) {
                    const int n = std::min(tb, T - t0), M = n * kNH;
                    const int npr = std::min(ctx_r, (pos0 + t0 + n + 255) / 256 * 256);
                    k_mla_absorb<sycl::half>(q, c.p[0] + size_t(t0) * kNH * kQD, L.mkvb, c.qa16, n, n, kLat, size_t(kNH) * kLat);
                    gemm_attn_qk_onednn(q, c.qa16, L.lat, c.S, uint32_t(M), uint32_t(npr), uint32_t(kLat));
                    k_mla_softmax16(q, c.S, npr, c.p16, c.lsum, pos0 + t0, M, kNH);
                    gemm_attn_pv_onednn(q, c.p16, L.lat, c.mall, uint32_t(M), uint32_t(kLat), uint32_t(npr));
                    k_mla_out(q, c.mall, kLat, size_t(kNH) * kLat, c.lsum, L.mkvb, c.mg + size_t(t0) * kNH, c.o + size_t(t0) * kNH * kVD, n);
                }
            } else {
                for (int t0 = 0; t0 < T; t0 += kMlaDec) {
                    const int n = std::min(kMlaDec, T - t0);
                    k_mla_absorb<float>(q, c.p[0] + size_t(t0) * kNH * kQD, L.mkvb, c.qa32, n, n, kLat, size_t(kNH) * kLat);
                    k_mla_scores_lat(q, c.qa32, L.lat, c.S, ctx_r, pos0 + t0, n);
                    k_mla_softmax(q, c.S, ctx_r, pos0 + t0, n);
                    k_mla_mix_lat(q, c.S, ctx_r, L.lat, c.mall, kMlaDec, pos0 + t0, n);
                    k_mla_out(q, c.mall, size_t(kMlaDec) * kLat, kLat, nullptr, L.mkvb, c.mg + size_t(t0) * kNH, c.o + size_t(t0) * kNH * kVD, n);
                }
            }
            if (use_mx) {
                mm(c.o, kNH * kVD, kNH * kVD, L.mdense, kH, c.tmp);
                k_add(q, c.h, c.tmp, size_t(T) * kH);
            } else {
                k_gemm<sycl::half>(q, L.mdense, kH, kNH * kVD, c.o, kNH * kVD, c.h, kH, T, true);
            }
            tick(q, 4);
        }
        if (dump && last) q.memcpy(c.dump_attn + size_t(li) * kH, c.h + size_t(T - 1) * kH, size_t(kH) * 4);

        k_rmsnorm(q, c.h, kH, L.post_norm, c.x, kH, kH, T, eps);
        const int FI = L.f_inter;
        sycl::event r_ev;
        if (L.moe) {   // the router stays fp32 (strict fp32 on the matrix route too: no TF32)
            if (use_mx) gemm_nt_f32_onednn(q, c.x, L.router, c.r, uint32_t(TP), uint32_t(kNE), uint32_t(kH));
            else k_gemm<float>(q, L.router, kNE, kH, c.x, kH, c.r, kNE, T, false);
            // read back before the shared expert is queued: the host routes while the card runs it
            r_host.resize(size_t(T) * kNE);
            r_ev = q.memcpy(r_host.data(), c.r, r_host.size() * 4);
        }
        if (use_mx) {   // [gate | up] product, SwiGLU, down product
            const sycl::half* Wgu = L.fgu;
            const sycl::half* Wd  = L.fd;
            if (L.fgu8) { k_fp8_to_f16(q, L.fgu8, L.fgus, 2 * FI, kH, c.w16); Wgu = c.w16; }
            mm(c.x, kH, kH, Wgu, 2 * FI, c.tmp);
            k_swiglu(q, c.tmp, FI, c.p[0], T, L.f_lim);
            if (L.fd8) { k_fp8_to_f16(q, L.fd8, L.fds, kH, FI, c.w16); Wd = c.w16; }
            mm(c.p[0], FI, FI, Wd, kH, c.tmp);
            k_add(q, c.h, c.tmp, size_t(T) * kH);
        } else if (L.fgu8) {
            k_ffn_gu_fp8(q, L.fgu8, L.fgus, FI, c.x, c.p[0], T, L.f_lim);
            if (T == 1) k_gemv_fp8(q, L.fd8, L.fds, kH, FI, c.p[0], c.h, true, e4mode, c.e4lut);
            else k_gemm_fp8(q, L.fd8, L.fds, kH, FI, c.p[0], FI, c.h, kH, T, true);
        } else {
            k_ffn_gu(q, L.fgu, FI, c.x, c.p[0], T, L.f_lim);
            k_gemm<sycl::half>(q, L.fd, kH, FI, c.p[0], FI, c.h, kH, T, true);
        }
        tick(q, 5);
        if (L.moe) {
            const double tr = now_s();
            id_host.resize(size_t(T) * kTopK);
            w_host.resize(size_t(T) * kTopK);
            slot_host.resize(size_t(T) * kTopK);
            r_ev.wait();
            for (int t = 0; t < T; ++t)
                ling32_route(cfg, r_host.data() + size_t(t) * kNE, L.bias.data(), id_host.data() + size_t(t) * kTopK,
                             w_host.data() + size_t(t) * kTopK);
            stats.route_s += now_s() - tr;
            if (route_log) std::fwrite(id_host.data(), 4, size_t(T) * kTopK, route_log);
            tick(q, 6);
            if (dump && last) {
                std::memcpy(dump->moe_ids.data() + size_t(li) * kTopK, id_host.data() + size_t(T - 1) * kTopK, kTopK * 4);
                std::memcpy(dump->moe_weights.data() + size_t(li) * kTopK, w_host.data() + size_t(T - 1) * kTopK, kTopK * 4);
            }
            // sub-batches whose distinct experts fit the layer's slots
            L.sel_host.resize(size_t(T) * 16);
            // A long chunk needs more distinct experts than the layer has slots. By token range (below) every range
            // refills the slots, so an expert is uploaded again and again along the prompt; by expert it is uploaded
            // once per layer: the chunk's experts in waves of C (the resident ones first), every row run once per
            // wave with weight 0 on the experts that are not in it (the kernels skip those; Y accumulates).
            if (use_mx) {   // the routed experts run for the whole group after its last chunk (below)
                std::memcpy(g_id.data() + size_t(off) * kTopK, id_host.data(), size_t(T) * kTopK * 4);
                std::memcpy(g_w.data() + size_t(off) * kTopK, w_host.data(), size_t(T) * kTopK * 4);
                k_to_f16(q, c.x, kH, c.gx + size_t(off) * kH, kH, T, T);   // queued before the next chunk rewrites c.x
                deferred = true;
            } else {
            bool by_expert = false;
            if (T > 64) {
                ++epoch;
                wave_exp.clear();
                for (size_t i = 0; i < size_t(T) * kTopK; ++i) {
                    const int32_t e = id_host[i];
                    if (L.need[size_t(e)] != epoch) { L.need[size_t(e)] = epoch; wave_exp.push_back(e); }
                }
                by_expert = int(wave_exp.size()) > L.C;
            }
            if (by_expert) {
                std::stable_partition(wave_exp.begin(), wave_exp.end(), [&](int32_t e) { return L.slot_of[size_t(e)] >= 0; });
                wave_slot.assign(size_t(kNE), -1);
                for (size_t w0 = 0; w0 < wave_exp.size(); w0 += size_t(L.C)) {
                    const size_t ne = std::min(size_t(L.C), wave_exp.size() - w0);
                    wave_pad.assign(wave_exp.begin() + long(w0), wave_exp.begin() + long(w0 + ne));
                    while (wave_pad.size() % kTopK) wave_pad.push_back(wave_pad[0]);
                    wave_pslot.resize(wave_pad.size());
                    ++epoch;
                    if (auto e = ensure_slots(L, li, wave_pad.data(), int(wave_pad.size() / kTopK), wave_pslot.data()); !e.empty()) return e;
                    for (size_t i = 0; i < ne; ++i) wave_slot[size_t(wave_pad[i])] = wave_pslot[i];
                    const float zero = 0.0f;
                    for (size_t i = 0; i < size_t(T) * kTopK; ++i) {
                        const int32_t s = wave_slot[size_t(id_host[i])];
                        const size_t  t = i / kTopK, j = i % kTopK;
                        L.sel_host[t * 16 + j] = s >= 0 ? s : wave_pslot[0];
                        std::memcpy(&L.sel_host[t * 16 + 8 + j], s >= 0 ? &w_host[i] : &zero, 4);
                    }
                    for (size_t i = 0; i < ne; ++i) wave_slot[size_t(wave_pad[i])] = -1;
                    q.memcpy(c.sel, L.sel_host.data(), size_t(T) * 16 * 4).wait();   // sel_host is rewritten by the next wave
                    tick(q, 7);
                    k_exp_gu(q, L.slots, c.sel, c.x, c.hb, T, L.e_lim);
                    k_exp_down(q, L.slots, c.sel, c.hb, c.h, T);
                    tick(q, 8);
                }
            }
            for (int t0 = by_expert ? T : 0; t0 < T;) {
                ++epoch;
                int t1 = t0, distinct = 0;
                for (; t1 < T; ++t1) {
                    int add = 0;
                    for (int j = 0; j < kTopK; ++j) add += (L.need[size_t(id_host[size_t(t1) * kTopK + j])] != epoch);
                    if (distinct + add > L.C) break;
                    for (int j = 0; j < kTopK; ++j) L.need[size_t(id_host[size_t(t1) * kTopK + j])] = epoch;
                    distinct += add;
                }
                const int n = t1 - t0;
                if (auto e = ensure_slots(L, li, id_host.data() + size_t(t0) * kTopK, n, slot_host.data() + size_t(t0) * kTopK);
                    !e.empty())
                    return e;
                for (int t = t0; t < t1; ++t) {
                    std::memcpy(L.sel_host.data() + size_t(t) * 16, slot_host.data() + size_t(t) * kTopK, kTopK * 4);
                    std::memcpy(L.sel_host.data() + size_t(t) * 16 + 8, w_host.data() + size_t(t) * kTopK, kTopK * 4);
                }
                // L.sel_host stays untouched until this layer runs again, and by then its router read-back has
                // waited for everything queued here (in-order queue) -- no wait needed
                q.memcpy(c.sel + size_t(t0) * 16, L.sel_host.data() + size_t(t0) * 16, size_t(n) * 16 * 4);
                tick(q, 7);
                k_exp_gu(q, L.slots, c.sel + size_t(t0) * 16, c.x + size_t(t0) * kH, c.hb, n, L.e_lim);
                k_exp_down(q, L.slots, c.sel + size_t(t0) * 16, c.hb, c.h + size_t(t0) * kH, n);
                tick(q, 8);
                t0 = t1;
            }
            }
        }
        c.h = Hg;
        }   // the group's chunks
        if (deferred) {   // the group's routed experts on the matrix engines, in waves of at most C experts
            // Wave order. The slots keep the last waves' experts, and the decode that follows routes like the prompt's
            // end, so the experts the group's last 1,024 rows use most ("hot", up to C) run last; the cold ones run
            // first, the resident ones among them first (no upload), in waves that leave the resident hot experts in
            // their slots (up to 3/4 of C of them, kept), so ending hot costs no more uploads than the plain order.
            mx_score.assign(size_t(kNE), 0);
            const size_t tail0 = size_t(std::max(0, n - 1024)) * kTopK;
            for (size_t i = 0; i < size_t(n) * kTopK; ++i) mx_score[size_t(g_id[i])] += i >= tail0 ? 4096 : 1;
            wave_exp.clear();
            for (int e = 0; e < kNE; ++e) if (mx_score[size_t(e)]) wave_exp.push_back(e);
            std::stable_sort(wave_exp.begin(), wave_exp.end(), [&](int32_t a, int32_t b) { return mx_score[size_t(a)] > mx_score[size_t(b)]; });
            const size_t nhot = std::min(size_t(L.C), wave_exp.size());
            mx_hot.assign(wave_exp.begin(), wave_exp.begin() + long(nhot));
            mx_keep.clear();
            for (int32_t e : mx_hot) if (L.slot_of[size_t(e)] >= 0 && int(mx_keep.size()) < L.C * 3 / 4) mx_keep.push_back(e);
            wave_exp.erase(wave_exp.begin(), wave_exp.begin() + long(nhot));   // the cold ones
            std::stable_partition(wave_exp.begin(), wave_exp.end(), [&](int32_t e) { return L.slot_of[size_t(e)] >= 0; });
            mx_widx.assign(size_t(kNE), -1);
            auto run_wave = [&](const int32_t* ex, size_t ne, const int32_t* keep, int n_keep) -> std::string {
                wave_pad.assign(ex, ex + ne);
                while (wave_pad.size() % kTopK) wave_pad.push_back(wave_pad[0]);
                wave_pslot.resize(wave_pad.size());
                if (auto e = ensure_slots(L, li, wave_pad.data(), int(wave_pad.size() / kTopK), wave_pslot.data(), keep, n_keep); !e.empty()) return e;
                tick(q, 7);
                for (size_t k = 0; k < ne; ++k) mx_widx[size_t(wave_pad[k])] = int32_t(k);
                // the group's rows in ranges whose picks in this wave fill the job buffers (jcap jobs): an expert's
                // jobs of a whole range share its tiles (fuller tiles than chunk by chunk)
                const size_t jcap = size_t(opt.chunk) * kTopK;
                for (int off = 0; off < n;) {
                    int    T  = 0;
                    size_t nj = 0;
                    for (; off + T < n; ++T) {
                        size_t add = 0;
                        for (int j = 0; j < kTopK; ++j) add += mx_widx[size_t(g_id[size_t(off + T) * kTopK + j])] >= 0;
                        if (nj + add > jcap) break;
                        nj += add;
                    }
                    const int32_t* ids_k = g_id.data() + size_t(off) * kTopK;
                    const float*   w_k   = g_w.data() + size_t(off) * kTopK;
                    const int      off0  = off;
                    off += T;
                    if (!nj) continue;   // none of this range's picks is in the wave
                    // the range's jobs in this wave by expert, token order within an expert; stage = jt [jcap] | jw [jcap] | inv [T, 8] | tiles
                    const size_t J = jcap, JI = size_t(T) * kTopK;
                    mx_cnt.assign(ne + 1, 0);
                    for (size_t i = 0; i < JI; ++i) {
                        const int32_t x = mx_widx[size_t(ids_k[i])];
                        if (x >= 0) ++mx_cnt[size_t(x) + 1];
                    }
                    for (size_t x = 0; x < ne; ++x) mx_cnt[x + 1] += mx_cnt[x];
                    mx_fill.assign(mx_cnt.begin(), mx_cnt.end() - 1);
                    mx_stage.assign(2 * J + JI, -1);
                    for (size_t i = 0; i < JI; ++i) {
                        const int32_t x = mx_widx[size_t(ids_k[i])];
                        if (x < 0) continue;
                        const int32_t jx = mx_fill[size_t(x)]++;
                        mx_stage[size_t(jx)] = int32_t(i / kTopK);
                        std::memcpy(&mx_stage[J + size_t(jx)], &w_k[i], 4);
                        mx_stage[2 * J + i] = jx;
                    }
                    int nt = 0;
                    for (size_t x = 0; x < ne; ++x)
                        for (int32_t r = mx_cnt[x]; r < mx_cnt[x + 1]; r += lx::MT, ++nt) {
                            mx_stage.push_back(wave_pslot[x]);
                            mx_stage.push_back(r);
                            mx_stage.push_back(std::min<int32_t>(lx::MT, mx_cnt[x + 1] - r));
                        }
                    q.memcpy(c.jobs, mx_stage.data(), mx_stage.size() * 4).wait();   // mx_stage is rewritten for the next range
                    const int32_t* tiles = c.jobs + 2 * J + JI;
                    k_exp_gu_mx(q, L.slots, tiles, nt, c.jobs, reinterpret_cast<const float*>(c.jobs + J),
                                c.gx + size_t(off0) * kH, c.hb, L.e_lim);
                    k_exp_down_mx(q, L.slots, tiles, nt, c.hb, c.yj);
                    k_exp_sum(q, c.yj, c.jobs + 2 * J, Hg + size_t(off0) * kH, T);
                }
                for (size_t k = 0; k < ne; ++k) mx_widx[size_t(wave_pad[k])] = -1;
                tick(q, 8);
                return {};
            };
            const size_t wc = size_t(L.C) - mx_keep.size();   // the cold waves' size (>= C / 4)
            for (size_t w0 = 0; w0 < wave_exp.size(); w0 += wc)
                if (auto e = run_wave(wave_exp.data() + w0, std::min(wc, wave_exp.size() - w0), mx_keep.data(), int(mx_keep.size())); !e.empty()) return e;
            if (nhot)
                if (auto e = run_wave(mx_hot.data(), nhot, nullptr, 0); !e.empty()) return e;
        }
        if (dump && want_last) q.memcpy(c.dump + size_t(li) * kH, Hg + size_t(n - 1) * kH, size_t(kH) * 4);
    }
    n_past += n;
    return {};
}

std::string Ling32Model::Impl::eval(const int32_t* ids, int n, std::vector<float>* logits, Ling32Dump* dump,
                                    int32_t* amax) {
    if (n <= 0) return "ling32: empty input";
    if (n_past + n > opt.ctx) return "ling32: the context (" + std::to_string(opt.ctx) + ") is full";
    const int NL = int(cfg.n_layer);
    if (dump) {
        dump->resid.assign(size_t(NL) * kH, 0.0f);
        dump->after_attn.assign(size_t(NL) * kH, 0.0f);
        dump->final_norm.assign(kH, 0.0f);
        dump->moe_ids.assign(size_t(NL) * kTopK, -1);
        dump->moe_weights.assign(size_t(NL) * kTopK, 0.0f);
    }
    if (prof) pt_last = now_s();
    int T = 0;
    for (int i = 0; i < n; i += T) {
        T = std::min(std::max(opt.chunk, opt.group), n - i);   // a group: its chunks run layer by layer
        if (auto e = forward_chunk(ids + i, T, i + T == n, dump); !e.empty()) return e;
    }
    Card& c = cards.back();
    auto& q = c.q;
    if (logits || amax || dump) {
        k_rmsnorm(q, c.h + size_t(T - 1) * kH, kH, final_norm, c.x, kH, kH, 1, cfg.eps);
        k_gemm<sycl::half>(q, lm_head, int(cfg.vocab), kH, c.x, kH, c.logits, int(cfg.vocab), 1, false);
    }
    if (amax) {
        const float* lg = c.logits;
        int32_t*     am = c.amax;
        float*       av = c.amax_v;
        const int    V  = int(cfg.vocab), per = (V + kAmaxBlocks - 1) / kAmaxBlocks;
        q.parallel_for(sycl::range<1>(size_t(kAmaxBlocks)), [=](sycl::id<1> id) {
            const int a = int(id[0]) * per, b = (a + per) < V ? (a + per) : V;
            int   bi = a < V ? a : V - 1;
            float bv = lg[bi];
            for (int i = a + 1; i < b; ++i)
                if (lg[i] > bv) { bv = lg[i]; bi = i; }
            av[id[0]] = bv;
            am[1 + id[0]] = bi;
        });
        q.single_task([=] {
            int   bi = am[1];
            float bv = av[0];
            for (int i = 1; i < kAmaxBlocks; ++i)
                if (av[i] > bv) { bv = av[i]; bi = am[1 + i]; }
            am[0] = bi;
        });
        q.memcpy(amax, c.amax, 4).wait();
    }
    if (logits) {
        logits->resize(cfg.vocab);
        q.memcpy(logits->data(), c.logits, size_t(cfg.vocab) * 4).wait();
    }
    if (prof) { for (auto& cc : cards) cc.q.wait(); pt[9] += now_s() - pt_last; }
    if (dump) {
        dump->logits.resize(cfg.vocab);
        q.memcpy(dump->logits.data(), c.logits, size_t(cfg.vocab) * 4);
        q.memcpy(dump->final_norm.data(), c.x, size_t(kH) * 4).wait();
        for (int li = 0; li < NL; ++li) {
            Card& lc = cards[size_t(layers[size_t(li)].card)];
            lc.q.memcpy(dump->resid.data() + size_t(li) * kH, lc.dump + size_t(li) * kH, size_t(kH) * 4);
            lc.q.memcpy(dump->after_attn.data() + size_t(li) * kH, lc.dump_attn + size_t(li) * kH, size_t(kH) * 4);
        }
        for (auto& cc : cards) cc.q.wait();
    }
    return {};
}

// ---------------------------------------------------------------------------------------------------------

Ling32Model::Ling32Model() : p_(std::make_unique<Impl>()) {}
Ling32Model::~Ling32Model() = default;

std::string Ling32Model::load(const std::string& dir, const Options& opt) {
    try { return p_->load(dir, opt); }
    catch (const std::exception& e) { return std::string("ling32: ") + e.what(); }
}
const Ling32Config& Ling32Model::config() const { return p_->cfg; }
std::string Ling32Model::Impl::snapshot() {
    const size_t ns = size_t(kNH) * kKD * kKD, nt = size_t(9) * kKC;
    for (auto& L : layers) {
        if (L.mla) continue;
        auto& c = cards[size_t(L.card)];
        if (!L.S_snap) { L.S_snap = c.alloc<float>(ns); L.tail_snap = c.alloc<float>(nt); }
        if (!L.S_snap || !L.tail_snap) { snap_pos = -1; return "ling32: " + c.err; }
        c.q.memcpy(L.S_snap, L.S, ns * sizeof(float));
        c.q.memcpy(L.tail_snap, L.tail, nt * sizeof(float));
    }
    for (auto& c : cards) c.q.wait();
    snap_pos = n_past;
    return {};
}

bool Ling32Model::Impl::rewind(int pos) {
    if (pos == n_past) return true;
    if (pos == 0) { reset(); return true; }
    if (pos != snap_pos || pos > n_past) return false;
    const size_t ns = size_t(kNH) * kKD * kKD, nt = size_t(9) * kKC;
    for (auto& L : layers) {
        if (L.mla) continue;                       // the MLA keys / values are per position: the rows past pos are rewritten
        auto& c = cards[size_t(L.card)];
        c.q.memcpy(L.S, L.S_snap, ns * sizeof(float));
        c.q.memcpy(L.tail, L.tail_snap, nt * sizeof(float));
    }
    for (auto& c : cards) c.q.wait();
    n_past = pos;
    return true;
}

void Ling32Model::reset() { p_->reset(); }
void Ling32Model::snapshot() { if (auto e = p_->snapshot(); !e.empty()) std::fprintf(stderr, "%s\n", e.c_str()); }
int  Ling32Model::snapshot_pos() const { return p_->snap_pos; }
bool Ling32Model::rewind(int pos) { return p_->rewind(pos); }
int  Ling32Model::n_past() const { return p_->n_past; }
const Ling32Stats& Ling32Model::stats() const { return p_->stats; }
void Ling32Model::prof_print() { p_->prof_print(); }

std::string Ling32Model::eval(const int32_t* ids, int n, std::vector<float>* logits, Ling32Dump* dump) {
    try { return p_->eval(ids, n, logits, dump, nullptr); }
    catch (const std::exception& e) { return std::string("ling32: ") + e.what(); }
}
std::string Ling32Model::eval_greedy(const int32_t* ids, int n, int32_t& next) {
    try { return p_->eval(ids, n, nullptr, nullptr, &next); }
    catch (const std::exception& e) { return std::string("ling32: ") + e.what(); }
}

}  // namespace ie
