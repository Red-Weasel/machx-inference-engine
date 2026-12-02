// SPDX-License-Identifier: Apache-2.0
// Raon-1 mini on one device, v0 (include/ie/raon1_gpu.hpp). The steps follow raon1_ref.cpp (and through it llama.cpp's
// raon1-mini graph) one for one; the comments name the reference step.
#include "ie/raon1_gpu.hpp"

#include "ie/allocator.hpp"
#include "ie/dequant_ref.hpp"
#include "ie/gguf.hpp"
#include "ie/glm5next.hpp"   // glm5_router_logits / glm5_router_topk (sigmoid + bias selection, normalized unbiased weights)
#include "ie/ops.hpp"
#include "ie/quant_blocks.hpp"
#include "ie/qwen4_bank.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace ie {

namespace {

constexpr int kMaxHc = 8;

// A matrix in its GGUF bytes on the device: N output columns of K inputs, each column col_bytes long; a 3-D bank holds
// E such [K, N] slices one after another.
struct RawW {
    const uint8_t* d = nullptr;
    DType dt = DType::kF32;
    uint32_t K = 0, N = 0;
    uint64_t col_bytes = 0;
};

// y[N] (f16) = A[K] (f16) @ W[K, N], the slice starting at byte `off`.
std::string gemv_raw(sycl::queue& q, const sycl::half* A, const RawW& w, uint64_t off, sycl::half* y) {
    const void* W = w.d + off;
    switch (w.dt) {
        case DType::kQ4_K: gemv_q4_K(q, A, W, y, w.K, w.N); return {};
        case DType::kQ5_K: gemv_q5_K(q, A, W, y, w.K, w.N); return {};
        case DType::kQ6_K:
            // gemv_q6_K stages 16 columns of weights in SLM (16 * K/256 * 210 bytes): 158 KB at K = 12032 (the dense FFN's
            // down), past the B70's work-group SLM (UR OUT_OF_RESOURCES). Wide K goes through the A16 bank kernel instead.
            if (w.K <= 4096) { gemv_q6_K(q, A, W, y, w.K, w.N); return {}; }
            break;
        default: break;
    }
    BankQ kind;
    if (qwen4_bank_kind(w.dt, w.K, kind)) { qwen4_bank_gemv(q, kind, A, W, y, w.K, w.N); return {}; }
    return "raon1 gpu: no raw kernel for " + std::string(type_name(w.dt)) + " with K = " + std::to_string(w.K);
}

float sigm(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }

}  // namespace

struct Raon1Gpu::Impl {
    DeviceAllocator* alloc = nullptr;
    const GgufReader* g = nullptr;
    Raon1Config c;
    uint32_t n_run = 0, max_ctx = 0, pos = 0;
    uint64_t bytes = 0;
    std::vector<void*> owned;

    struct Layer {
        // vectors (f32)
        float *attn_norm = nullptr, *ffn_norm = nullptr;
        float *hc_base[2] = {}, *hc_scale[2] = {}, *hc_fn[2] = {};   // [0] attention, [1] FFN; fn f32 [hm][hc*H]
        // RDA
        RawW wq, wk, wv, wg, wo;
        float *conv[3] = {}, *f_a = nullptr, *f_b = nullptr, *beta = nullptr, *rda = nullptr, *A = nullptr, *dtb = nullptr, *onorm = nullptr;
        float *conv_state = nullptr;   // [3][conv_k - 1][d_inner]
        float *S = nullptr;            // [n_head][128][128]
        // MLA
        RawW q_a, q_b, kv_a, gate;
        float *q_a_norm = nullptr, *kv_a_norm = nullptr, *k_b = nullptr, *v_b = nullptr;   // k_b [nh][R][nope], v_b [nh][dv][R]
        float *cache = nullptr;        // [max_ctx][R + rope]
        // FFN
        RawW up, gt, down;             // dense
        float *gate_inp = nullptr, *probs_b = nullptr, *steer = nullptr;
        RawW gate_e, up_e, down_e, gate_s, up_s, down_s;
    };
    std::vector<Layer> L;
    RawW output;
    float* out_norm = nullptr;

    // scratch
    float *inp = nullptr, *x = nullptr, *branch = nullptr, *post = nullptr, *comb = nullptr;
    sycl::half *x16 = nullptr, *h16 = nullptr, *y16 = nullptr;
    float *q = nullptr, *k = nullptr, *v = nullptr, *g1 = nullptr, *g2 = nullptr, *o = nullptr, *tmp = nullptr, *tmp2 = nullptr;
    float *bt = nullptr, *dl = nullptr, *ql = nullptr, *ol = nullptr, *sc = nullptr, *rl = nullptr, *tw = nullptr, *ye = nullptr;
    int32_t* ti = nullptr;
    uint32_t maxT = 0;

    ~Impl() { free_all(); }
    void free_all() {
        if (!alloc) return;
        alloc->queue().wait();
        for (void* p : owned) alloc->free(p);
        owned.clear();
        bytes = 0;
    }
    template <class T> T* dev(size_t n) {
        void* p = alloc->malloc(n * sizeof(T));
        if (!p) return nullptr;
        owned.push_back(p);
        bytes += n * sizeof(T);
        return static_cast<T*>(p);
    }
    sycl::queue& Q() { return alloc->queue(); }

    // A tensor as f32 on the device (dequantized on the host).
    std::string up_f32(const std::string& name, float*& out) {
        const GgufTensorInfo* t = g->find_tensor(name);
        if (!t) return "raon1 gpu: missing " + name;
        uint64_t n = 1;
        for (uint32_t i = 0; i < t->n_dims; ++i) n *= t->shape[i];
        std::vector<float> h(n);
        switch (t->dtype) {
            case DType::kF32: std::memcpy(h.data(), t->data, n * 4); break;
            case DType::kBF16: for (uint64_t i = 0; i < n; ++i) { uint16_t b; std::memcpy(&b, t->data + 2 * i, 2); const uint32_t u = uint32_t(b) << 16; std::memcpy(&h[i], &u, 4); } break;
            case DType::kF16: for (uint64_t i = 0; i < n; ++i) { uint16_t b; std::memcpy(&b, t->data + 2 * i, 2); h[i] = fp16_to_fp32(b); } break;
            case DType::kQ8_0: ref::dequant_q8_0_buffer(t->data, n, h.data()); break;
            case DType::kQ6_K: ref::dequant_q6_K_buffer(t->data, n, h.data()); break;
            case DType::kQ4_K: ref::dequant_q4_K_buffer(t->data, n, h.data()); break;
            case DType::kQ5_0: ref::dequant_q5_0_buffer(t->data, n, h.data()); break;
            default: return "raon1 gpu: " + name + " is " + std::string(type_name(t->dtype)) + " (no f32 upload)";
        }
        out = dev<float>(n);
        if (!out) return "raon1 gpu: out of device memory at " + name;
        alloc->h2d(out, h.data(), n * 4);
        return {};
    }
    // A matrix kept in its GGUF bytes.
    std::string up_raw(const std::string& name, RawW& w) {
        const GgufTensorInfo* t = g->find_tensor(name);
        if (!t) return "raon1 gpu: missing " + name;
        uint64_t cols = 1;
        for (uint32_t i = 1; i < t->n_dims; ++i) cols *= t->shape[i];
        w.dt = t->dtype;
        w.K = uint32_t(t->shape[0]);
        w.N = uint32_t(t->shape[1]);
        w.col_bytes = t->nbytes / cols;
        uint8_t* d = dev<uint8_t>(t->nbytes);
        if (!d) return "raon1 gpu: out of device memory at " + name;
        alloc->h2d(d, t->data, t->nbytes);
        w.d = d;
        return {};
    }

    std::string load(DeviceAllocator& a, const GgufReader& gg, const Raon1Config& cc, uint32_t ctx, uint32_t n_layers) {
        alloc = &a; g = &gg; c = cc; max_ctx = ctx;
        n_run = n_layers ? std::min(n_layers, c.n_layer) : c.n_layer;
        if (c.hc > uint32_t(kMaxHc)) return "raon1 gpu: more than 8 mHC streams";
        if (c.kda_dim != 128) return "raon1 gpu: the RDA kernels take 128-wide heads only";
        if (!c.expert_norm) return "raon1 gpu: the router kernel always normalizes the expert weights (expert_weights_norm is false)";
        const uint32_t di = c.d_inner(), K1 = c.conv_k - 1;
        L.resize(n_run);
        std::string e;
        auto F = [&](const std::string& n, float*& p) { if (e.empty()) e = up_f32(n, p); };
        auto W = [&](const std::string& n, RawW& w) { if (e.empty()) e = up_raw(n, w); };
        for (uint32_t l = 0; l < n_run && e.empty(); ++l) {
            Layer& y = L[l];
            const std::string b = "blk." + std::to_string(l) + ".";
            F(b + "attn_norm.weight", y.attn_norm); F(b + "ffn_norm.weight", y.ffn_norm);
            const char* site[2] = {"attn", "ffn"};
            for (int s = 0; s < 2; ++s) {
                F(b + "hc_" + site[s] + "_fn.weight", y.hc_fn[s]);
                F(b + "hc_" + site[s] + "_base.weight", y.hc_base[s]);
                F(b + "hc_" + site[s] + "_scale.weight", y.hc_scale[s]);
            }
            if (!c.is_mla[l]) {
                W(b + "attn_q.weight", y.wq); W(b + "attn_k.weight", y.wk); W(b + "attn_v.weight", y.wv);
                W(b + "ssm_g.weight", y.wg); W(b + "attn_output.weight", y.wo);
                F(b + "ssm_conv1d_q.weight", y.conv[0]); F(b + "ssm_conv1d_k.weight", y.conv[1]); F(b + "ssm_conv1d_v.weight", y.conv[2]);
                F(b + "ssm_f_a.weight", y.f_a); F(b + "ssm_f_b.weight", y.f_b); F(b + "ssm_beta.weight", y.beta); F(b + "ssm_rda.weight", y.rda);
                F(b + "ssm_a", y.A); F(b + "ssm_dt.bias", y.dtb); F(b + "ssm_norm.weight", y.onorm);
                if (e.empty()) {
                    y.conv_state = dev<float>(size_t(3) * K1 * di);
                    y.S = dev<float>(size_t(c.n_head) * 128 * 128);
                    if (!y.conv_state || !y.S) e = "raon1 gpu: out of device memory (RDA state)";
                }
            } else {
                W(b + "attn_q_a.weight", y.q_a); W(b + "attn_q_b.weight", y.q_b); W(b + "attn_kv_a_mqa.weight", y.kv_a);
                W(b + "attn_gate.weight", y.gate); W(b + "attn_output.weight", y.wo);
                F(b + "attn_q_a_norm.weight", y.q_a_norm); F(b + "attn_kv_a_norm.weight", y.kv_a_norm);
                F(b + "attn_k_b.weight", y.k_b); F(b + "attn_v_b.weight", y.v_b);
                if (e.empty()) {
                    y.cache = dev<float>(size_t(max_ctx) * (c.kv_rank + c.rope_dims));
                    if (!y.cache) e = "raon1 gpu: out of device memory (MLA cache)";
                }
            }
            if (!c.is_moe(l)) {
                W(b + "ffn_gate.weight", y.gt); W(b + "ffn_up.weight", y.up); W(b + "ffn_down.weight", y.down);
            } else {
                F(b + "ffn_gate_inp.weight", y.gate_inp); F(b + "exp_probs_b.bias", y.probs_b);
                W(b + "ffn_gate_exps.weight", y.gate_e); W(b + "ffn_up_exps.weight", y.up_e); W(b + "ffn_down_exps.weight", y.down_e);
                W(b + "ffn_gate_shexp.weight", y.gate_s); W(b + "ffn_up_shexp.weight", y.up_s); W(b + "ffn_down_shexp.weight", y.down_s);
                if (c.steered(l)) F(b + "ffn_effort_steer.weight", y.steer);
            }
        }
        if (e.empty() && n_run == c.n_layer) { F("output_norm.weight", out_norm); W("output.weight", output); }
        if (!e.empty()) { free_all(); return e; }
        reset();
        return {};
    }

    void reset() {
        pos = 0;
        auto& q = Q();
        const uint32_t di = c.d_inner(), K1 = c.conv_k - 1;
        for (auto& y : L) {
            if (y.conv_state) q.memset(y.conv_state, 0, size_t(3) * K1 * di * 4);
            if (y.S) q.memset(y.S, 0, size_t(c.n_head) * 128 * 128 * 4);
        }
        q.wait();
    }

    std::string ensure_scratch(uint32_t T) {
        if (T <= maxT) return {};
        const uint32_t H = c.hidden, hc = c.hc, di = c.d_inner(), nh = c.n_head, R = c.kv_rank, nk = c.key_mla, dv = c.value_mla;
        const size_t wide = std::max<size_t>({size_t(di), size_t(nh) * nk, size_t(nh) * dv, size_t(c.ffn), size_t(c.kv_rank) + c.rope_dims, size_t(H)});
        maxT = T;
        inp = dev<float>(size_t(T) * hc * H); x = dev<float>(size_t(T) * H); branch = dev<float>(size_t(T) * H);
        post = dev<float>(size_t(T) * hc); comb = dev<float>(size_t(T) * hc * hc);
        x16 = dev<sycl::half>(size_t(T) * wide); h16 = dev<sycl::half>(size_t(T) * wide);
        y16 = dev<sycl::half>(std::max<size_t>(size_t(T) * wide, c.vocab));
        q = dev<float>(size_t(T) * wide); k = dev<float>(size_t(T) * wide); v = dev<float>(size_t(T) * wide);
        g1 = dev<float>(size_t(T) * di); g2 = dev<float>(size_t(T) * di); o = dev<float>(size_t(T) * wide);
        tmp = dev<float>(size_t(T) * wide); tmp2 = dev<float>(size_t(T) * std::max<uint32_t>(c.f_rank, c.hc_mix()));
        bt = dev<float>(size_t(T) * nh); dl = dev<float>(size_t(T) * nh);
        ql = dev<float>(size_t(T) * nh * R); ol = dev<float>(size_t(T) * nh * R); sc = dev<float>(size_t(T) * nh * max_ctx);
        rl = dev<float>(size_t(T) * c.n_expert); tw = dev<float>(size_t(T) * c.top_k); ti = dev<int32_t>(size_t(T) * c.top_k);
        ye = dev<float>(size_t(H));
        if (!ye) return "raon1 gpu: out of device memory (scratch)";
        return {};
    }

    // ---- small kernels ----------------------------------------------------------------------------------------------
    void to16(const float* a, sycl::half* b, size_t n) { Q().parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { b[i] = sycl::half(a[i]); }); }
    void to32(const sycl::half* a, float* b, size_t n) { Q().parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { b[i] = float(a[i]); }); }
    // Y[t][n] = sum_k W[n][k] X[t][k] (W f32 [N][K]); one sub-group per output.
    void matvec(const float* W, const float* X, uint32_t ldx, float* Y, uint32_t ldy, uint32_t N, uint32_t K, uint32_t T) {
        constexpr int SG = 32;
        Q().parallel_for(sycl::nd_range<1>(size_t(T) * N * SG, SG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const size_t gi = it.get_group(0);
            const uint32_t t = uint32_t(gi / N), n = uint32_t(gi % N), l = uint32_t(it.get_local_id(0));
            const float* w = W + size_t(n) * K;
            const float* xx = X + size_t(t) * ldx;
            float s = 0;
            for (uint32_t i = l; i < K; i += SG) s += w[i] * xx[i];
            s = sycl::reduce_over_group(it.get_sub_group(), s, sycl::plus<float>());
            if (l == 0) Y[size_t(t) * ldy + n] = s;
        });
    }
    // X16 rows -> raw GEMV per row -> f32 Y [T][N] (ldy). The slice at byte off (an expert).
    std::string mm(const RawW& w, const sycl::half* X16, uint32_t ldx, float* Y, uint32_t ldy, uint32_t T, uint64_t off = 0) {
        for (uint32_t t = 0; t < T; ++t)
            if (auto e = gemv_raw(Q(), X16 + size_t(t) * ldx, w, off, y16 + size_t(t) * w.N); !e.empty()) return e;
        const uint32_t N = w.N;
        sycl::half* ys = y16;
        Q().parallel_for(sycl::range<2>(T, N), [=](sycl::id<2> i) { Y[i[0] * ldy + i[1]] = float(ys[i[0] * N + i[1]]); });
        return {};
    }
    // Y = rmsnorm(X) * w row by row (n wide, eps), optionally also as f16.
    void rmsnorm(const float* X, uint32_t ldx, const float* w, float* Y, uint32_t ldy, sycl::half* Y16, uint32_t ld16, uint32_t n, uint32_t T, float eps) {
        constexpr int WG = 256;
        Q().parallel_for(sycl::nd_range<1>(size_t(T) * WG, WG), [=](sycl::nd_item<1> it) {
            const uint32_t t = uint32_t(it.get_group(0)), l = uint32_t(it.get_local_id(0));
            const float* xx = X + size_t(t) * ldx;
            float s = 0;
            for (uint32_t i = l; i < n; i += WG) s += xx[i] * xx[i];
            s = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>());
            const float r = 1.0f / sycl::sqrt(s / float(n) + eps);
            for (uint32_t i = l; i < n; i += WG) {
                const float yv = xx[i] * r * (w ? w[i] : 1.0f);
                if (Y) Y[size_t(t) * ldy + i] = yv;
                if (Y16) Y16[size_t(t) * ld16 + i] = sycl::half(yv);
            }
        });
    }
    // build_hc_pre: the selectors from fn . streams / rms, the Helmert-chart combination, x = sum_i pre[i] * stream_i.
    // Three kernels: the mixes and the sum of squares (one work-group per token), the small hc x hc math (one work-item
    // per token: its private arrays would not fit 256 work-items), the mix of the streams.
    void hc_pre(const float* fn, const float* scale, const float* base, uint32_t T) {
        const uint32_t H = c.hidden, hc = c.hc, nm = hc - 1, hm = c.hc_mix();
        const float eps = c.hc_eps, mag = c.hc_magnitude;
        float *I = inp, *X = x, *P = post, *CB = comb, *M = tmp2, *PRE = bt, *SS = dl;   // bt / dl: free outside the RDA step
        matvec(fn, I, hc * H, M, hm, hm, hc * H, T);   // mixes before the 1/rms
        constexpr int WG = 256;
        Q().parallel_for(sycl::nd_range<1>(size_t(T) * WG, WG), [=](sycl::nd_item<1> it) {
            const uint32_t t = uint32_t(it.get_group(0)), l = uint32_t(it.get_local_id(0));
            const float* f = I + size_t(t) * hc * H;
            float s = 0;
            for (uint32_t i = l; i < hc * H; i += WG) s += f[i] * f[i];
            s = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>());
            if (l == 0) SS[t] = s;
        });
        Q().parallel_for(sycl::range<1>(T), [=](sycl::id<1> id) {
            const uint32_t t = uint32_t(id[0]);
            const float r = 1.0f / sycl::sqrt(SS[t] / float(hc * H) + eps);
            const float* m = M + size_t(t) * hm;
            for (uint32_t i = 0; i < hc; ++i) PRE[size_t(t) * hc + i] = sigm(m[i] * r * scale[0] + base[i]);
            for (uint32_t i = 0; i < hc; ++i) P[size_t(t) * hc + i] = mag * sigm(m[hc + i] * r * scale[1] + base[hc + i]);
            auto hel = [=](uint32_t i, uint32_t j) { return (i <= j ? 1.0f : i == j + 1 ? -float(j + 1) : 0.0f) / sycl::sqrt(float((j + 1) * (j + 2))); };
            auto zz = [=](uint32_t j, uint32_t bb) { const uint32_t kk = j + nm * bb; return m[2 * hc + kk] * r * scale[2] + base[2 * hc + kk]; };
            // E[i2 + hc * i] = sum_bb Hm(i2, bb) * sum_j Hm(i, j) Z(j, bb); first pass: the max of -E / chart
            float mx = -INFINITY;
            for (int pass = 0; pass < 2; ++pass) {
                const float rho = sycl::fmax(mx, 0.0f) + 1.0f, gam = sigm(scale[3]);
                for (uint32_t i = 0; i < hc; ++i)
                    for (uint32_t i2 = 0; i2 < hc; ++i2) {
                        float a = 0;
                        for (uint32_t bb = 0; bb < nm; ++bb) {
                            float e1 = 0;
                            for (uint32_t j = 0; j < nm; ++j) e1 += hel(i, j) * zz(j, bb);
                            a += hel(i2, bb) * e1;
                        }
                        const float id2 = (i == i2) ? 1.0f : 0.0f;
                        const float chart = id2 * 0.5f + 0.5f / float(hc);
                        if (pass == 0) mx = sycl::fmax(mx, -a / chart);
                        else CB[size_t(t) * hc * hc + i2 + hc * i] = (a / rho + chart - id2) * gam + id2;
                    }
            }
        });
        Q().parallel_for(sycl::range<2>(T, H), [=](sycl::id<2> id) {
            const size_t t = id[0], hh = id[1];
            float a = 0;
            for (uint32_t i = 0; i < hc; ++i) a += I[(t * hc + i) * H + hh] * PRE[t * hc + i];
            X[t * H + hh] = a;
        });
    }
    // build_hc_post: stream_dst = sum_src stream_src * comb[dst + hc * src] + branch * post[dst]
    void hc_post(uint32_t T) {
        const uint32_t H = c.hidden, hc = c.hc;
        float *I = inp, *B = branch, *P = post, *CB = comb;
        Q().parallel_for(sycl::range<2>(T, H), [=](sycl::id<2> id) {
            const size_t t = id[0], hh = id[1];
            float old[kMaxHc];
            for (uint32_t s = 0; s < hc; ++s) old[s] = I[(t * hc + s) * H + hh];
            for (uint32_t d = 0; d < hc; ++d) {
                float a = 0;
                for (uint32_t s = 0; s < hc; ++s) a += old[s] * CB[t * hc * hc + d + hc * s];
                I[(t * hc + d) * H + hh] = a + B[t * H + hh] * P[t * hc + d];
            }
        });
    }

    // ---- RDA ---------------------------------------------------------------------------------------------------------
    std::string rda(Layer& y, uint32_t T) {
        const uint32_t H = c.hidden, di = c.d_inner(), nh = c.n_head, hd = 128, K1 = c.conv_k - 1, Kc = c.conv_k;
        std::string e;
        float* out3[3] = {q, k, v};
        RawW* w3[3] = {&y.wq, &y.wk, &y.wv};
        for (int z = 0; z < 3 && e.empty(); ++z) {
            e = mm(*w3[z], x16, H, tmp, di, T);
            // causal conv (width 4, the tail of earlier calls in conv_state) + silu
            float *raw = tmp, *cw = y.conv[z], *st = y.conv_state + size_t(z) * K1 * di, *outp = out3[z];
            Q().parallel_for(sycl::range<1>(di), [=](sycl::id<1> id) {
                const uint32_t ch = uint32_t(id[0]);
                float win[8];
                for (uint32_t j = 0; j < K1; ++j) win[j] = st[size_t(j) * di + ch];
                for (uint32_t t = 0; t < T; ++t) {
                    win[K1] = raw[size_t(t) * di + ch];
                    float s = 0;
                    for (uint32_t j = 0; j < Kc; ++j) s += win[j] * cw[size_t(ch) * Kc + j];
                    outp[size_t(t) * di + ch] = s / (1.0f + sycl::exp(-s));
                    for (uint32_t j = 0; j < K1; ++j) win[j] = win[j + 1];
                }
                for (uint32_t j = 0; j < K1; ++j) st[size_t(j) * di + ch] = win[j];
            });
        }
        if (!e.empty()) return e;
        // decay gate: f_b(f_a(x)) -> kda_gate (lower bound) or -softplus
        matvec(y.f_a, x, H, tmp2, c.f_rank, c.f_rank, H, T);
        matvec(y.f_b, tmp2, c.f_rank, tmp, di, di, c.f_rank, T);
        if (c.kda_lower_bound > -INFINITY) {
            kda_gate(Q(), tmp, y.dtb, y.A, g1, T, nh, hd, c.kda_lower_bound);
        } else {
            float *pre = tmp, *G = g1, *dtb = y.dtb, *A = y.A;
            Q().parallel_for(sycl::range<1>(size_t(T) * di), [=](sycl::id<1> id) {
                const size_t i = id[0]; const uint32_t ch = uint32_t(i % di);
                const float xa = (pre[i] + dtb[ch]) * A[ch / hd];
                const float nx = -xa;
                G[i] = -(nx > 20.0f ? nx : sycl::log1p(sycl::exp(nx)));
            });
        }
        // erase gate sigmoid(max(b, -60)), write gate sigmoid(b + delta), v *= write / erase
        matvec(y.beta, x, H, bt, nh, nh, H, T);
        matvec(y.rda, x, H, dl, nh, nh, H, T);
        {
            float *B = bt, *D = dl, *V = v;
            Q().parallel_for(sycl::range<2>(T, nh), [=](sycl::id<2> id) {
                const size_t t = id[0], hh = id[1];
                const float b = B[t * nh + hh];
                const float wr = sigm(b + D[t * nh + hh]), er = sigm(sycl::fmax(b, -60.0f));
                B[t * nh + hh] = er;
                for (uint32_t i = 0; i < hd; ++i) V[(t * nh + hh) * hd + i] *= wr / er;
            });
        }
        kda_l2norm(Q(), q, q, T * nh, hd, 1.0f / std::sqrt(float(hd)), 1e-6f);
        kda_l2norm(Q(), k, k, T * nh, hd, 1.0f, 1e-6f);
        if (auto e2 = mm(y.wg, x16, H, g2, di, T); !e2.empty()) return e2;
        kda_recurrence(Q(), q, k, v, g1, bt, y.S, o, 1, T, nh, hd, hd);
        // RMSNorm per head * ssm_norm, * sigmoid(g2), to f16, the output projection
        {
            float *O = o, *G2 = g2, *w = y.onorm; sycl::half* O16 = h16; const float eps = c.eps;
            Q().parallel_for(sycl::nd_range<1>(size_t(T) * nh * hd, hd), [=](sycl::nd_item<1> it) {
                const size_t row = it.get_group(0); const uint32_t i = uint32_t(it.get_local_id(0));
                const float ov = O[row * hd + i];
                const float s = sycl::reduce_over_group(it.get_group(), ov * ov, sycl::plus<float>());
                const float r = 1.0f / sycl::sqrt(s / float(hd) + eps);
                O16[row * hd + i] = sycl::half(ov * r * w[i] * sigm(G2[row * hd + i]));
            });
        }
        return mm(y.wo, h16, di, branch, H, T);
    }

    // ---- MLA (absorbed, no RoPE) -------------------------------------------------------------------------------------
    std::string mla(Layer& y, uint32_t T) {
        const uint32_t H = c.hidden, nh = c.n_head, R = c.kv_rank, nr = c.rope_dims, nk = c.key_mla, nn = nk - nr, dv = c.value_mla;
        const uint32_t KV = R + nr, QR = c.q_rank, p0 = pos;
        if (p0 + T > max_ctx) return "raon1 gpu: past the context";
        std::string e = mm(y.q_a, x16, H, tmp, QR, T);
        if (!e.empty()) return e;
        rmsnorm(tmp, QR, y.q_a_norm, nullptr, 0, h16, QR, QR, T, c.latent_eps);
        if (!(e = mm(y.q_b, h16, QR, q, nh * nk, T)).empty()) return e;               // q [T][nh][nk]
        if (!(e = mm(y.kv_a, x16, H, tmp, KV, T)).empty()) return e;                  // [T][R + nr]
        rmsnorm(tmp, KV, y.kv_a_norm, tmp, KV, nullptr, 0, R, T, c.latent_eps);      // the latent normed in place
        {
            float *src = tmp, *cache = y.cache;
            Q().parallel_for(sycl::range<2>(T, KV), [=](sycl::id<2> id) { cache[(size_t(p0) + id[0]) * KV + id[1]] = src[id[0] * KV + id[1]]; });
        }
        if (!(e = mm(y.gate, x16, H, k, nh * dv, T)).empty()) return e;               // gate pre-sigmoid [T][nh*dv]
        {   // q_nope -> latent space: ql[t][h][r] = sum_i k_b[h][r][i] q[t][h][i]
            float *Qf = q, *KB = y.k_b, *QL = ql;
            Q().parallel_for(sycl::range<3>(T, nh, R), [=](sycl::id<3> id) {
                const size_t t = id[0], hh = id[1], r = id[2];
                const float* kb = KB + (hh * R + r) * nn;
                const float* qq = Qf + (t * nh + hh) * nk;
                float a = 0;
                for (uint32_t i = 0; i < nn; ++i) a += kb[i] * qq[i];
                QL[(t * nh + hh) * R + r] = a;
            });
        }
        {   // scores over positions 0 .. p0 + t, softmax, mix of the latents
            float *Qf = q, *QL = ql, *cache = y.cache, *S = sc, *OL = ol;
            const uint32_t mc = max_ctx; const float scale = 1.0f / std::sqrt(float(nk));
            constexpr int WG = 256;
            Q().parallel_for(sycl::nd_range<1>(size_t(T) * nh * WG, WG), [=](sycl::nd_item<1> it) {
                const size_t th = it.get_group(0); const uint32_t l = uint32_t(it.get_local_id(0));
                const size_t t = th / nh, hh = th % nh;
                const uint32_t np = p0 + uint32_t(t) + 1;
                const float* qlat = QL + th * R;
                const float* qex = Qf + th * nk + nn;
                float* s = S + th * mc;
                float mx = -INFINITY;
                for (uint32_t u = l; u < np; u += WG) {
                    const float* kk = cache + size_t(u) * KV;
                    float a = 0;
                    for (uint32_t r = 0; r < R; ++r) a += qlat[r] * kk[r];
                    for (uint32_t r = 0; r < nr; ++r) a += qex[r] * kk[R + r];
                    a *= scale;
                    s[u] = a;
                    mx = sycl::fmax(mx, a);
                }
                mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
                float den = 0;
                for (uint32_t u = l; u < np; u += WG) { const float ev = sycl::exp(s[u] - mx); s[u] = ev; den += ev; }
                den = sycl::reduce_over_group(it.get_group(), den, sycl::plus<float>());
                sycl::group_barrier(it.get_group());
                for (uint32_t r = l; r < R; r += WG) {
                    float a = 0;
                    for (uint32_t u = 0; u < np; ++u) a += s[u] * cache[size_t(u) * KV + r];
                    OL[th * R + r] = a / den;
                }
                (void)hh;
            });
        }
        {   // latent -> value per head (v_b), * sigmoid(gate), to f16
            float *OL = ol, *VB = y.v_b, *G = k; sycl::half* O16 = h16;
            Q().parallel_for(sycl::range<3>(T, nh, dv), [=](sycl::id<3> id) {
                const size_t t = id[0], hh = id[1], d = id[2];
                const float* vb = VB + (hh * dv + d) * R;
                const float* ll = OL + (t * nh + hh) * R;
                float a = 0;
                for (uint32_t r = 0; r < R; ++r) a += vb[r] * ll[r];
                const size_t oi = (t * nh + hh) * dv + d;
                O16[oi] = sycl::half(a * sigm(G[oi]));
            });
        }
        return mm(y.wo, h16, nh * dv, branch, H, T);
    }

    // SiTU FFN of T rows of x16: gate / up -> situ -> down, into Y (f32 [T][H]); the matrices' slices at the offsets.
    std::string situ_ffn(const RawW& gw, const RawW& uw, const RawW& dw, const sycl::half* X16, uint32_t T, float* Y,
                         uint64_t go = 0, uint64_t uo = 0, uint64_t dof = 0) {
        const uint32_t F = gw.N, H = c.hidden;
        std::string e = mm(gw, X16, H, q, F, T, go);
        if (e.empty()) e = mm(uw, X16, H, k, F, T, uo);
        if (!e.empty()) return e;
        float *G = q, *U = k; sycl::half* A16 = h16; const float be = c.situ_beta, lb = c.situ_linear_beta;
        Q().parallel_for(sycl::range<1>(size_t(T) * F), [=](sycl::id<1> i) {
            const float gv = G[i], uv = U[i];
            const float act = be * sycl::tanh(gv / be) * sigm(gv);
            A16[i] = sycl::half(act * (lb > 0 ? lb * sycl::tanh(uv / lb) : uv));
        });
        return mm(dw, h16, F, Y, H, T, dof);
    }

    std::string forward(const int32_t* ids, uint32_t T, float alpha, std::vector<float>* logits, std::vector<float>* lout,
                        std::vector<int32_t>* experts) {
        if (T == 0) return "raon1 gpu: no tokens";
        if (pos + T > max_ctx) return "raon1 gpu: past the context";
        if (auto e = ensure_scratch(T); !e.empty()) return e;
        const uint32_t H = c.hidden, hc = c.hc;
        // embedding rows from the mmapped file, every stream = the row
        {
            const GgufTensorInfo* te = g->find_tensor("token_embd.weight");
            if (!te || te->dtype != DType::kQ4_K) return "raon1 gpu: token_embd is not Q4_K";
            const uint64_t rb = te->nbytes / te->shape[1];
            std::vector<float> h(size_t(T) * hc * H), row(H);
            for (uint32_t t = 0; t < T; ++t) {
                if (ids[t] < 0 || uint32_t(ids[t]) >= c.vocab) return "raon1 gpu: token id out of range";
                ref::dequant_q4_K_buffer(te->data + uint64_t(ids[t]) * rb, H, row.data());
                for (uint32_t s = 0; s < hc; ++s) std::memcpy(&h[(size_t(t) * hc + s) * H], row.data(), H * 4);
            }
            alloc->h2d(inp, h.data(), h.size() * 4);
        }
        if (lout) lout->assign(size_t(n_run) * T * hc * H, 0.0f);
        if (experts) experts->assign(size_t(n_run) * T * c.top_k, -1);
        std::vector<int32_t> hid(size_t(T) * c.top_k);
        std::vector<float> hw(size_t(T) * c.top_k);
        for (uint32_t l = 0; l < n_run; ++l) {
            Layer& y = L[l];
            std::string e;
            const std::string at = " (layer " + std::to_string(l) + ")";
            try { hc_pre(y.hc_fn[0], y.hc_scale[0], y.hc_base[0], T); rmsnorm(x, H, y.attn_norm, x, H, x16, H, H, T, c.eps); Q().wait_and_throw(); }
            catch (const sycl::exception& ex) { return std::string("raon1 gpu: hc_pre / attn_norm") + at + ": " + ex.what(); }
            try { e = c.is_mla[l] ? mla(y, T) : rda(y, T); Q().wait_and_throw(); }
            catch (const sycl::exception& ex) { return std::string(c.is_mla[l] ? "raon1 gpu: mla" : "raon1 gpu: rda") + at + ": " + ex.what(); }
            if (!e.empty()) return e;
            try { hc_post(T); hc_pre(y.hc_fn[1], y.hc_scale[1], y.hc_base[1], T); rmsnorm(x, H, y.ffn_norm, x, H, x16, H, H, T, c.eps); Q().wait_and_throw(); }
            catch (const sycl::exception& ex) { return std::string("raon1 gpu: hc_post / hc_pre / ffn_norm") + at + ": " + ex.what(); }
            try {
            if (!c.is_moe(l)) {
                if (!(e = situ_ffn(y.gt, y.up, y.down, x16, T, branch)).empty()) return e;
            } else {
                glm5_router_logits(Q(), x, y.gate_inp, rl, T, H, c.n_expert);
                glm5_router_topk(Q(), rl, y.probs_b, ti, tw, c.n_expert, c.top_k, c.expert_scale, T);
                if (!(e = situ_ffn(y.gate_s, y.up_s, y.down_s, x16, T, branch)).empty()) return e;
                Q().memcpy(hid.data(), ti, hid.size() * 4);
                Q().memcpy(hw.data(), tw, hw.size() * 4);
                Q().wait();
                for (uint32_t t = 0; t < T; ++t)
                    for (uint32_t kk = 0; kk < c.top_k; ++kk) {
                        const uint32_t ex = uint32_t(hid[size_t(t) * c.top_k + kk]);
                        if (ex >= c.n_expert) return "raon1 gpu: router picked an expert out of range";
                        if (experts) (*experts)[(size_t(l) * T + t) * c.top_k + kk] = int32_t(ex);
                        const uint64_t go = uint64_t(ex) * y.gate_e.N * y.gate_e.col_bytes;
                        const uint64_t uo = uint64_t(ex) * y.up_e.N * y.up_e.col_bytes;
                        const uint64_t dof = uint64_t(ex) * y.down_e.N * y.down_e.col_bytes;
                        if (!(e = situ_ffn(y.gate_e, y.up_e, y.down_e, x16 + size_t(t) * H, 1, ye, go, uo, dof)).empty()) return e;
                        float *B = branch + size_t(t) * H, *Yv = ye; const float wv = hw[size_t(t) * c.top_k + kk];
                        Q().parallel_for(sycl::range<1>(H), [=](sycl::id<1> i) { B[i] += wv * Yv[i]; });
                    }
                if (y.steer && alpha != 0.0f) {
                    float *B = branch, *S = y.steer;
                    Q().parallel_for(sycl::range<2>(T, H), [=](sycl::id<2> i) { B[i[0] * H + i[1]] += S[i[1]] * alpha; });
                }
            }
            hc_post(T);
            Q().wait_and_throw();
            } catch (const sycl::exception& ex) { return std::string("raon1 gpu: ffn / hc_post") + at + ": " + ex.what(); }
            if (lout) Q().memcpy(lout->data() + size_t(l) * T * hc * H, inp, size_t(T) * hc * H * 4);
        }
        if (logits && n_run == c.n_layer) {
            // the mean of the streams (last token), the final norm, the head
            float *I = inp + size_t(T - 1) * hc * H, *X = x;
            Q().parallel_for(sycl::range<1>(H), [=](sycl::id<1> i) {
                float a = 0;
                for (uint32_t s = 0; s < hc; ++s) a += I[s * H + i[0]];
                X[i] = a * (1.0f / float(hc));
            });
            rmsnorm(x, H, out_norm, nullptr, 0, x16, H, H, 1, c.eps);
            logits->assign(c.vocab, 0.0f);
            if (auto e = gemv_raw(Q(), x16, output, 0, y16); !e.empty()) return e;
            float* lg = tmp;   // [T][wide] f32 scratch: the vocab goes through it in hidden-sized chunks
            for (uint32_t b0 = 0; b0 < c.vocab; b0 += H) {
                const uint32_t n = std::min<uint32_t>(H, c.vocab - b0);
                to32(y16 + b0, lg, n);
                Q().memcpy(logits->data() + b0, lg, size_t(n) * 4).wait();
            }
        }
        Q().wait();
        pos += T;
        return {};
    }
};

Raon1Gpu::Raon1Gpu() : p_(std::make_unique<Impl>()) {}
Raon1Gpu::~Raon1Gpu() = default;
std::string Raon1Gpu::load(DeviceAllocator& a, const GgufReader& g, const Raon1Config& c, uint32_t max_ctx, uint32_t n_layers) {
    return p_->load(a, g, c, max_ctx, n_layers);
}
void Raon1Gpu::reset() { p_->reset(); }
uint32_t Raon1Gpu::pos() const noexcept { return p_->pos; }
uint64_t Raon1Gpu::device_bytes() const noexcept { return p_->bytes; }
std::string Raon1Gpu::forward(const int32_t* ids, uint32_t T, float alpha, std::vector<float>* logits, std::vector<float>* l_out,
                              std::vector<int32_t>* experts) {
    return p_->forward(ids, T, alpha, logits, l_out, experts);
}

}  // namespace ie
