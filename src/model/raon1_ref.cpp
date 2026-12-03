// SPDX-License-Identifier: Apache-2.0
// Raon-1 mini host reference forward pass (include/ie/raon1_ref.hpp). Host only, float32 throughout.
#include "ie/raon1_ref.hpp"

#include "ie/dequant_ref.hpp"
#include "ie/gguf.hpp"
#include "ie/quant_blocks.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>

namespace ie {

namespace {

float sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float softplusf(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }   // ggml_softplus: log(1 + e^x), x for x > 20
float siluf(float x) { return x * sigmoidf(x); }

// Row r (of ne0 values) of a GGUF tensor, as float. Rows of a 3-D tensor are numbered r + ne1 * e.
struct Mat {
    const GgufTensorInfo* t = nullptr;
    uint64_t cols = 0, rows = 0, row_bytes = 0;
    void row(uint64_t r, float* y) const {
        const uint8_t* p = t->data + r * row_bytes;
        switch (t->dtype) {
            case DType::kF32: std::memcpy(y, p, cols * 4); break;
            case DType::kF16: for (uint64_t i = 0; i < cols; ++i) { uint16_t h; std::memcpy(&h, p + 2 * i, 2); y[i] = fp16_to_fp32(h); } break;
            case DType::kBF16: for (uint64_t i = 0; i < cols; ++i) { uint16_t h; std::memcpy(&h, p + 2 * i, 2); uint32_t u = uint32_t(h) << 16; std::memcpy(&y[i], &u, 4); } break;
            case DType::kQ8_0: for (uint64_t b = 0; b < cols / 32; ++b) ref::dequant_q8_0(reinterpret_cast<const block_q8_0*>(p) + b, y + 32 * b); break;
            case DType::kQ5_0: for (uint64_t b = 0; b < cols / 32; ++b) ref::dequant_q5_0(reinterpret_cast<const block_q5_0*>(p) + b, y + 32 * b); break;
            case DType::kQ4_K: for (uint64_t b = 0; b < cols / 256; ++b) ref::dequant_q4_K(reinterpret_cast<const block_q4_K*>(p) + b, y + 256 * b); break;
            case DType::kQ6_K: for (uint64_t b = 0; b < cols / 256; ++b) ref::dequant_q6_K(reinterpret_cast<const block_q6_K*>(p) + b, y + 256 * b); break;
            default: break;   // rejected in mat()
        }
    }
};

float bf16_round(float x) {   // ggml_compute_fp32_to_bf16, back to float
    uint32_t u; std::memcpy(&u, &x, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return x;
    u = ((u + (0x7fffu + ((u >> 16) & 1u))) >> 16) << 16;
    float y; std::memcpy(&y, &u, 4); return y;
}
float fp16_round(float x) { return fp16_to_fp32(fp32_to_fp16(x)); }
int nearest_int(float f) { float v = f + 12582912.f; int i; std::memcpy(&i, &v, 4); return (i & 0x007fffff) - 0x00400000; }

// What ggml's CPU backend multiplies a weight of type wt with: x rounded to the weight's vec_dot_type (ggml-cpu.c type_traits_cpu).
void ggml_cpu_round(DType wt, const float* x, uint64_t n, float* y) {
    if (wt == DType::kQ4_K || wt == DType::kQ6_K) {   // Q8_K: quantize_row_q8_K_ref, blocks of 256
        for (uint64_t b = 0; b < n; b += 256) {
            float mx = 0, amax = 0;
            for (uint64_t j = b; j < b + 256; ++j) if (std::fabs(x[j]) > amax) { amax = std::fabs(x[j]); mx = x[j]; }
            if (!amax) { for (uint64_t j = b; j < b + 256; ++j) y[j] = 0; continue; }
            const float is = -127.f / mx, d = 1.0f / is;
            for (uint64_t j = b; j < b + 256; ++j) y[j] = float(std::min(127, nearest_int(is * x[j]))) * d;
        }
    } else if (wt == DType::kQ8_0 || wt == DType::kQ5_0) {   // Q8_0: quantize_row_q8_0 (AVX: 127 / amax, round to nearest even)
        for (uint64_t b = 0; b < n; b += 32) {
            float amax = 0;
            for (uint64_t j = b; j < b + 32; ++j) amax = std::max(amax, std::fabs(x[j]));
            const float d = amax / 127.f, id = amax != 0.0f ? 127.f / amax : 0.0f, dh = fp16_round(d);
            for (uint64_t j = b; j < b + 32; ++j) y[j] = std::nearbyint(x[j] * id) * dh;
        }
    } else if (wt == DType::kBF16) {
        for (uint64_t j = 0; j < n; ++j) y[j] = bf16_round(x[j]);
    } else {
        std::memcpy(y, x, n * 4);
    }
}

struct Ctx {
    const GgufReader& g;
    const Raon1Config& c;
    unsigned threads;
    std::string err;
    bool emu = false;

    Mat mat(const std::string& name) {
        Mat m;
        m.t = g.find_tensor(name);
        if (!m.t) { if (err.empty()) err = "raon1 ref: missing " + name; return m; }
        const DType d = m.t->dtype;
        if (d != DType::kF32 && d != DType::kF16 && d != DType::kBF16 && d != DType::kQ8_0 && d != DType::kQ5_0 && d != DType::kQ4_K && d != DType::kQ6_K) {
            if (err.empty()) err = "raon1 ref: " + name + " has type " + std::string(type_name(d)) + " (no host decoder here)";
            m.t = nullptr;
            return m;
        }
        m.cols = m.t->shape[0];
        m.rows = 1;
        for (uint32_t i = 1; i < m.t->n_dims; ++i) m.rows *= m.t->shape[i];
        m.row_bytes = m.t->nbytes / m.rows;
        return m;
    }

    template <class F> void par(uint64_t n, F f) {
        const unsigned nt = unsigned(std::min<uint64_t>(threads, std::max<uint64_t>(1, n / 4)));
        if (nt <= 1) { for (uint64_t i = 0; i < n; ++i) f(i); return; }
        std::atomic<uint64_t> next{0};
        std::vector<std::thread> pool;
        for (unsigned k = 0; k < nt; ++k)
            pool.emplace_back([&] { for (uint64_t i; (i = next.fetch_add(16)) < n;) for (uint64_t j = i; j < std::min(n, i + 16); ++j) f(j); });
        for (auto& th : pool) th.join();
    }

    // Y[t][o] = sum_i W[row0 + o][i] * X[t][i] for o < n_out; X: T rows of ldx, Y: T rows of ldy.
    void mm(const Mat& w, const float* X, uint64_t ldx, float* Y, uint64_t ldy, uint32_t T, uint64_t row0 = 0, uint64_t n_out = 0) {
        if (!w.t) return;
        if (!n_out) n_out = w.rows - row0;
        std::vector<float> xr;
        if (emu) {
            xr.resize(size_t(T) * w.cols);
            for (uint32_t t = 0; t < T; ++t) ggml_cpu_round(w.t->dtype, X + t * ldx, w.cols, &xr[size_t(t) * w.cols]);
            X = xr.data();
            ldx = w.cols;
        }
        par(n_out, [&](uint64_t o) {
            thread_local std::vector<float> r;
            r.resize(w.cols);
            w.row(row0 + o, r.data());
            for (uint32_t t = 0; t < T; ++t) {
                const float* x = X + t * ldx;
                double s = 0;   // a double sum: the reference should not add rounding of its own
                for (uint64_t i = 0; i < w.cols; ++i) s += double(r[i]) * x[i];
                Y[t * ldy + o] = float(s);
            }
        });
    }

    std::vector<float> vec(const std::string& name) {
        Mat m = mat(name);
        std::vector<float> v(m.t ? m.cols * m.rows : 0);
        for (uint64_t r = 0; r < m.rows && m.t; ++r) m.row(r, v.data() + r * m.cols);
        return v;
    }
};

// ggml_rms_norm then * w (w may be empty): x / sqrt(mean(x^2) + eps)
void rms_norm(float* x, uint64_t n, float eps, const float* w) {
    double s = 0;
    for (uint64_t i = 0; i < n; ++i) s += double(x[i]) * x[i];
    const float sc = 1.0f / std::sqrt(float(s / double(n)) + eps);
    for (uint64_t i = 0; i < n; ++i) x[i] = x[i] * sc * (w ? w[i] : 1.0f);
}

float situ(float gate, float up, float beta, float lb) {
    const float act = beta * std::tanh(gate / beta) * sigmoidf(gate);
    return act * (lb > 0 ? lb * std::tanh(up / lb) : up);
}

}  // namespace

std::string raon1_ref_forward(const GgufReader& g, const Raon1Config& c, const std::vector<int32_t>& ids, const Raon1RefOptions& opt,
                              Raon1RefDump& out) {
    const float effort_alpha = opt.effort_alpha;
    if (ids.empty()) return "raon1 ref: no tokens";
    for (int32_t id : ids) if (id < 0 || uint32_t(id) >= c.vocab) return "raon1 ref: token id out of range";
    if (opt.force_experts && opt.force_experts->size() != size_t(c.n_layer) * ids.size() * c.top_k) return "raon1 ref: force_experts has the wrong size";
    Ctx C{g, c, opt.threads ? opt.threads : std::max(1u, std::thread::hardware_concurrency()), {}, opt.ggml_cpu_rounding};
    const uint32_t T = uint32_t(ids.size()), H = c.hidden, hc = c.hc, nm = hc - 1, nh = c.n_head, hd = c.kda_dim, di = c.d_inner();
    out = Raon1RefDump{};
    out.n_tokens = T;
    out.l_out.assign(size_t(c.n_layer) * T * hc * H, 0.0f);
    out.experts.assign(size_t(c.n_layer) * T * c.top_k, -1);

    // mHC constants: the Helmert basis Hm [hc][nm], the identity, the chart base 0.5 I + 0.5 / hc
    std::vector<float> Hm(size_t(hc) * nm), chart(size_t(hc) * hc);
    for (uint32_t i = 0; i < hc; ++i)
        for (uint32_t j = 0; j < nm; ++j)
            Hm[i * nm + j] = (i <= j ? 1.0f : i == j + 1 ? -float(j + 1) : 0.0f) / std::sqrt(float((j + 1) * (j + 2)));
    for (uint32_t a = 0; a < hc; ++a)
        for (uint32_t b = 0; b < hc; ++b) chart[a * hc + b] = (a == b ? 0.5f : 0.0f) + 0.5f / float(hc);

    // the streams: [T][hc][H], every stream = the embedding
    std::vector<float> inp(size_t(T) * hc * H);
    {
        Mat emb = C.mat("token_embd.weight");
        if (!C.err.empty()) return C.err;
        std::vector<float> row(H);
        for (uint32_t t = 0; t < T; ++t) {
            emb.row(uint64_t(ids[t]), row.data());
            for (uint32_t s = 0; s < hc; ++s) std::memcpy(&inp[(size_t(t) * hc + s) * H], row.data(), H * 4);
        }
    }

    std::vector<float> pre(size_t(T) * hc), post(size_t(T) * hc), comb(size_t(T) * hc * hc), x(size_t(T) * H), branch(size_t(T) * H);
    // build_hc_pre: x[t] = sum_i pre[t][i] * inp[t][i], with post and comb for build_hc_post
    auto hc_pre = [&](const std::string& b, const char* site) {
        const std::string p = b + "hc_" + site + "_";
        Mat fn = C.mat(p + "fn.weight");
        const auto scale = C.vec(p + "scale.weight"), base = C.vec(p + "base.weight");
        if (!C.err.empty()) return;
        const uint32_t hm = c.hc_mix();
        std::vector<float> mixes(size_t(T) * hm);
        C.mm(fn, inp.data(), uint64_t(hc) * H, mixes.data(), hm, T);
        for (uint32_t t = 0; t < T; ++t) {
            const float* f = &inp[size_t(t) * hc * H];
            double ss = 0;
            for (uint64_t i = 0; i < uint64_t(hc) * H; ++i) ss += double(f[i]) * f[i];
            const float rms = std::sqrt(float(ss / double(uint64_t(hc) * H)) + c.hc_eps);
            float* m = &mixes[size_t(t) * hm];
            for (uint32_t i = 0; i < hm; ++i) m[i] /= rms;
            for (uint32_t i = 0; i < hc; ++i) pre[t * hc + i] = sigmoidf(m[i] * scale[0] + base[i]);
            for (uint32_t i = 0; i < hc; ++i) post[t * hc + i] = c.hc_magnitude * sigmoidf(m[hc + i] * scale[1] + base[hc + i]);
            // z[j + nm * bb] (ggml ne0 = j); E = Hm Z Hm^T stored row-major E[i][i2] at i2 + hc * i (see raon1-mini.cpp)
            std::vector<float> Z(size_t(nm) * nm), E1(size_t(hc) * nm), E(size_t(hc) * hc);
            for (uint32_t k = 0; k < nm * nm; ++k) Z[k] = m[2 * hc + k] * scale[2] + base[2 * hc + k];
            for (uint32_t i = 0; i < hc; ++i)
                for (uint32_t bb = 0; bb < nm; ++bb) {
                    float s = 0;
                    for (uint32_t j = 0; j < nm; ++j) s += Hm[i * nm + j] * Z[j + nm * bb];
                    E1[i * nm + bb] = s;   // E1(i, bb)
                }
            for (uint32_t i = 0; i < hc; ++i)
                for (uint32_t i2 = 0; i2 < hc; ++i2) {
                    float s = 0;
                    for (uint32_t bb = 0; bb < nm; ++bb) s += Hm[i2 * nm + bb] * E1[i * nm + bb];
                    E[i2 + hc * i] = s;
                }
            float mx = -INFINITY;
            for (uint32_t k = 0; k < hc * hc; ++k) mx = std::max(mx, -E[k] / chart[k]);
            const float rho = std::max(mx, 0.0f) + 1.0f, gamma = sigmoidf(scale[3]);
            for (uint32_t k = 0; k < hc * hc; ++k) {
                const float id = (k % (hc + 1) == 0) ? 1.0f : 0.0f;
                const float phi = E[k] / rho + chart[k];
                comb[size_t(t) * hc * hc + k] = (phi - id) * gamma + id;
            }
            float* xo = &x[size_t(t) * H];
            for (uint32_t h = 0; h < H; ++h) {
                float s = 0;
                for (uint32_t i = 0; i < hc; ++i) s += f[size_t(i) * H + h] * pre[t * hc + i];
                xo[h] = s;
            }
        }
    };
    // build_hc_post: inp'[dst] = sum_src inp[src] * comb[dst + hc * src] + branch * post[dst]
    auto hc_post = [&] {
        std::vector<float> o(size_t(hc) * H);
        for (uint32_t t = 0; t < T; ++t) {
            const float* f = &inp[size_t(t) * hc * H];
            const float* cb = &comb[size_t(t) * hc * hc];
            for (uint32_t dst = 0; dst < hc; ++dst)
                for (uint32_t h = 0; h < H; ++h) {
                    float s = 0;
                    for (uint32_t src = 0; src < hc; ++src) s += f[size_t(src) * H + h] * cb[dst + hc * src];
                    o[size_t(dst) * H + h] = s + branch[size_t(t) * H + h] * post[t * hc + dst];
                }
            std::memcpy(&inp[size_t(t) * hc * H], o.data(), o.size() * 4);
        }
    };

    if (opt.layer_inputs && opt.layer_inputs->size() != size_t(c.n_layer) * T * hc * H) return "raon1 ref: layer_inputs has the wrong size";
    auto resync = [&](uint32_t L) {   // the streams llama.cpp (or whoever) had after layer L
        if (opt.layer_inputs) std::memcpy(inp.data(), opt.layer_inputs->data() + size_t(L) * T * hc * H, inp.size() * 4);
    };
    for (uint32_t L = 0; L < c.n_layer; ++L) {
        const std::string b = "blk." + std::to_string(L) + ".";
        if (L > 0) resync(L - 1);
        // ---- attention ----
        hc_pre(b, "attn");
        const auto attn_norm = C.vec(b + "attn_norm.weight");
        if (!C.err.empty()) return C.err;
        for (uint32_t t = 0; t < T; ++t) rms_norm(&x[size_t(t) * H], H, c.eps, attn_norm.data());
        out.taps["attn_norm-" + std::to_string(L)] = x;
        if (!c.is_mla[L]) {
            std::vector<float> q(size_t(T) * di), k(size_t(T) * di), v(size_t(T) * di), fa(size_t(T) * c.f_rank), g1(size_t(T) * di),
                beta(size_t(T) * nh), dl(size_t(T) * nh), g2(size_t(T) * di), o(size_t(T) * di);
            float* qkv[3] = {q.data(), k.data(), v.data()};
            const char* nm3[3] = {"q", "k", "v"};
            for (int z = 0; z < 3; ++z) {
                std::vector<float> raw(size_t(T) * di);
                C.mm(C.mat(b + "attn_" + nm3[z] + ".weight"), x.data(), H, raw.data(), di, T);
                const auto w = C.vec(b + "ssm_conv1d_" + nm3[z] + ".weight");   // [di][conv_k]
                if (!C.err.empty()) return C.err;
                const uint32_t K = c.conv_k;
                for (uint32_t t = 0; t < T; ++t)
                    for (uint32_t ch = 0; ch < di; ++ch) {
                        float s = 0;   // window: K - 1 earlier tokens (zeros before the prompt) and this one
                        for (uint32_t j = 0; j < K; ++j) {
                            const int64_t tt = int64_t(t) - int64_t(K - 1) + j;
                            s += (tt >= 0 ? raw[size_t(tt) * di + ch] : 0.0f) * w[size_t(ch) * K + j];
                        }
                        qkv[z][size_t(t) * di + ch] = siluf(s);
                    }
                out.taps[std::string("rda_") + nm3[z] + "_conv-" + std::to_string(L)] = std::vector<float>(qkv[z], qkv[z] + size_t(T) * di);
            }
            C.mm(C.mat(b + "ssm_f_a.weight"), x.data(), H, fa.data(), c.f_rank, T);
            C.mm(C.mat(b + "ssm_f_b.weight"), fa.data(), c.f_rank, g1.data(), di, T);
            C.mm(C.mat(b + "ssm_beta.weight"), x.data(), H, beta.data(), nh, T);
            C.mm(C.mat(b + "ssm_rda.weight"), x.data(), H, dl.data(), nh, T);
            C.mm(C.mat(b + "ssm_g.weight"), x.data(), H, g2.data(), di, T);
            const auto dtb = C.vec(b + "ssm_dt.bias"), A = C.vec(b + "ssm_a"), onorm = C.vec(b + "ssm_norm.weight");
            if (!C.err.empty()) return C.err;
            const bool bounded = c.kda_lower_bound > -INFINITY;
            for (uint32_t t = 0; t < T; ++t)
                for (uint32_t h = 0; h < nh; ++h) {
                    for (uint32_t i = 0; i < hd; ++i) {   // decay gate (build_rda_gate)
                        float& gv = g1[size_t(t) * di + h * hd + i];
                        const float xa = (gv + dtb[h * hd + i]) * A[h];
                        gv = bounded ? c.kda_lower_bound * sigmoidf(-xa) : -softplusf(-xa);
                    }
                    const float bb = beta[size_t(t) * nh + h];
                    const float wr = sigmoidf(bb + dl[size_t(t) * nh + h]);
                    const float er = sigmoidf(std::max(bb, -60.0f));
                    beta[size_t(t) * nh + h] = er;
                    for (uint32_t i = 0; i < hd; ++i) v[size_t(t) * di + h * hd + i] *= wr / er;
                    for (float* p : {&q[size_t(t) * di + h * hd], &k[size_t(t) * di + h * hd]}) {   // l2 norm, eps 1e-6
                        double s = 0;
                        for (uint32_t i = 0; i < hd; ++i) s += double(p[i]) * p[i];
                        const float sc = 1.0f / std::max(std::sqrt(float(s)), 1e-6f);
                        for (uint32_t i = 0; i < hd; ++i) p[i] *= sc;
                    }
                }
            out.taps["rda_g1-" + std::to_string(L)] = g1;
            out.taps["rda_beta-" + std::to_string(L)] = beta;
            out.taps["rda_v_scaled-" + std::to_string(L)] = v;
            out.taps["rda_g2-" + std::to_string(L)] = g2;
            // the scan, per head: S[i][j] (key i, value j), from zero
            const float qs = 1.0f / std::sqrt(float(hd));
            C.par(nh, [&](uint64_t h) {
                std::vector<float> S(size_t(hd) * hd, 0.0f), dv(hd);
                for (uint32_t t = 0; t < T; ++t) {
                    const float* qq = &q[size_t(t) * di + h * hd];
                    const float* kk = &k[size_t(t) * di + h * hd];
                    const float* vv = &v[size_t(t) * di + h * hd];
                    const float* gg = &g1[size_t(t) * di + h * hd];
                    const float be = beta[size_t(t) * nh + h];
                    for (uint32_t i = 0; i < hd; ++i) { const float e = std::exp(gg[i]); for (uint32_t j = 0; j < hd; ++j) S[i * hd + j] *= e; }
                    for (uint32_t j = 0; j < hd; ++j) { float s = 0; for (uint32_t i = 0; i < hd; ++i) s += S[i * hd + j] * kk[i]; dv[j] = (vv[j] - s) * be; }
                    for (uint32_t i = 0; i < hd; ++i) for (uint32_t j = 0; j < hd; ++j) S[i * hd + j] += kk[i] * dv[j];
                    float* oo = &o[size_t(t) * di + h * hd];
                    for (uint32_t j = 0; j < hd; ++j) { float s = 0; for (uint32_t i = 0; i < hd; ++i) s += S[i * hd + j] * qq[i]; oo[j] = s * qs; }
                }
            });
            out.taps["rda_scan_out-" + std::to_string(L)] = o;
            for (uint32_t t = 0; t < T; ++t)
                for (uint32_t h = 0; h < nh; ++h) {
                    float* oo = &o[size_t(t) * di + h * hd];
                    rms_norm(oo, hd, c.eps, onorm.data());
                    for (uint32_t i = 0; i < hd; ++i) oo[i] *= sigmoidf(g2[size_t(t) * di + h * hd + i]);
                }
            C.mm(C.mat(b + "attn_output.weight"), o.data(), di, branch.data(), H, T);
            out.taps["rda_out-" + std::to_string(L)] = branch;
        } else {
            const uint32_t nk = c.key_mla, nr = c.rope_dims, nn = nk - nr, R = c.kv_rank, dv = c.value_mla;
            std::vector<float> qa(size_t(T) * c.q_rank), qf(size_t(T) * nh * nk), kv(size_t(T) * (R + nr)), gate(size_t(T) * nh * dv),
                ql(size_t(T) * nh * R), ol(size_t(T) * nh * R), ov(size_t(T) * nh * dv);
            C.mm(C.mat(b + "attn_q_a.weight"), x.data(), H, qa.data(), c.q_rank, T);
            const auto qan = C.vec(b + "attn_q_a_norm.weight"), kvn = C.vec(b + "attn_kv_a_norm.weight");
            if (!C.err.empty()) return C.err;
            for (uint32_t t = 0; t < T; ++t) rms_norm(&qa[size_t(t) * c.q_rank], c.q_rank, c.latent_eps, qan.data());
            out.taps["mla_q_norm-" + std::to_string(L)] = qa;
            C.mm(C.mat(b + "attn_q_b.weight"), qa.data(), c.q_rank, qf.data(), uint64_t(nh) * nk, T);
            C.mm(C.mat(b + "attn_kv_a_mqa.weight"), x.data(), H, kv.data(), R + nr, T);
            for (uint32_t t = 0; t < T; ++t) rms_norm(&kv[size_t(t) * (R + nr)], R, c.latent_eps, kvn.data());
            {
                std::vector<float> lat(size_t(T) * R);
                for (uint32_t t = 0; t < T; ++t) std::memcpy(&lat[size_t(t) * R], &kv[size_t(t) * (R + nr)], R * 4);
                out.taps["mla_kv_norm-" + std::to_string(L)] = lat;
            }
            C.mm(C.mat(b + "attn_gate.weight"), x.data(), H, gate.data(), uint64_t(nh) * dv, T);
            // q_nope -> the latent space per head: ql[t][h][r] = sum_i k_b[h][r][i] * q_nope[t][h][i]
            Mat kb = C.mat(b + "attn_k_b.weight"), vb = C.mat(b + "attn_v_b.weight");
            if (!C.err.empty()) return C.err;
            for (uint32_t h = 0; h < nh; ++h) {
                std::vector<float> qn(size_t(T) * nn), tmp(size_t(T) * R);
                for (uint32_t t = 0; t < T; ++t) std::memcpy(&qn[size_t(t) * nn], &qf[(size_t(t) * nh + h) * nk], nn * 4);
                C.mm(kb, qn.data(), nn, tmp.data(), R, T, uint64_t(h) * R, R);
                for (uint32_t t = 0; t < T; ++t) std::memcpy(&ql[(size_t(t) * nh + h) * R], &tmp[size_t(t) * R], R * 4);
            }
            const float sc = 1.0f / std::sqrt(float(nk));
            if (C.emu)   // flash attention over the f16 cache: k and v (the latent) as fp16; q stays f32 (F16's CPU vec_dot_type is F32)
                for (auto& v2 : kv) v2 = fp16_round(v2);
            C.par(uint64_t(T) * nh, [&](uint64_t th) {
                const uint32_t t = uint32_t(th / nh), h = uint32_t(th % nh);
                const float* qlat = &ql[(size_t(t) * nh + h) * R];
                const float* qex = &qf[(size_t(t) * nh + h) * nk + nn];
                std::vector<double> s(t + 1);
                double mx = -INFINITY;
                for (uint32_t u = 0; u <= t; ++u) {
                    const float* kk = &kv[size_t(u) * (R + nr)];
                    double d = 0;
                    for (uint32_t r = 0; r < R; ++r) d += double(qlat[r]) * kk[r];
                    for (uint32_t r = 0; r < nr; ++r) d += double(qex[r]) * kk[R + r];
                    s[u] = d * sc;
                    mx = std::max(mx, s[u]);
                }
                double den = 0;
                for (uint32_t u = 0; u <= t; ++u) den += (s[u] = std::exp(s[u] - mx));
                float* oo = &ol[(size_t(t) * nh + h) * R];
                for (uint32_t r = 0; r < R; ++r) {
                    double a = 0;
                    for (uint32_t u = 0; u <= t; ++u) a += s[u] * kv[size_t(u) * (R + nr) + r];
                    oo[r] = float(a / den);
                }
            });
            for (uint32_t h = 0; h < nh; ++h) {
                std::vector<float> ll(size_t(T) * R), tmp(size_t(T) * dv);
                for (uint32_t t = 0; t < T; ++t) std::memcpy(&ll[size_t(t) * R], &ol[(size_t(t) * nh + h) * R], R * 4);
                C.mm(vb, ll.data(), R, tmp.data(), dv, T, uint64_t(h) * dv, dv);
                for (uint32_t t = 0; t < T; ++t)
                    for (uint32_t d = 0; d < dv; ++d)
                        ov[(size_t(t) * nh + h) * dv + d] = tmp[size_t(t) * dv + d] * sigmoidf(gate[(size_t(t) * nh + h) * dv + d]);
            }
            out.taps["mla_gated-" + std::to_string(L)] = ov;
            C.mm(C.mat(b + "attn_output.weight"), ov.data(), uint64_t(nh) * dv, branch.data(), H, T);
        }
        if (!C.err.empty()) return C.err;
        hc_post();
        out.taps["hc_attn_out-" + std::to_string(L)] = inp;

        // ---- FFN ----
        hc_pre(b, "ffn");
        const auto ffn_norm = C.vec(b + "ffn_norm.weight");
        if (!C.err.empty()) return C.err;
        for (uint32_t t = 0; t < T; ++t) rms_norm(&x[size_t(t) * H], H, c.eps, ffn_norm.data());
        out.taps["ffn_norm-" + std::to_string(L)] = x;
        auto swi = [&](const std::string& gn, const std::string& un, const std::string& dn, uint64_t F, uint64_t e, const float* X,
                       uint32_t n, float* Y) {   // SiTU FFN of n tokens through (expert e of) the three matrices
            std::vector<float> gg(size_t(n) * F), uu(size_t(n) * F);
            C.mm(C.mat(gn), X, H, gg.data(), F, n, e * F, F);
            C.mm(C.mat(un), X, H, uu.data(), F, n, e * F, F);
            for (size_t i = 0; i < gg.size(); ++i) gg[i] = situ(gg[i], uu[i], c.situ_beta, c.situ_linear_beta);
            C.mm(C.mat(dn), gg.data(), F, Y, H, n, e * H, H);
        };
        if (!c.is_moe(L)) {
            swi(b + "ffn_gate.weight", b + "ffn_up.weight", b + "ffn_down.weight", c.ffn, 0, x.data(), T, branch.data());
        } else {
            std::vector<float> lg(size_t(T) * c.n_expert);
            C.mm(C.mat(b + "ffn_gate_inp.weight"), x.data(), H, lg.data(), c.n_expert, T);
            const auto bias = C.vec(b + "exp_probs_b.bias");
            if (!C.err.empty()) return C.err;
            swi(b + "ffn_gate_shexp.weight", b + "ffn_up_shexp.weight", b + "ffn_down_shexp.weight", uint64_t(c.expert_ffn) * c.n_shared, 0,
                x.data(), T, branch.data());
            std::vector<float> y(H);
            for (uint32_t t = 0; t < T; ++t) {
                std::vector<float> pr(c.n_expert), sel(c.n_expert);
                for (uint32_t e = 0; e < c.n_expert; ++e) { pr[e] = sigmoidf(lg[size_t(t) * c.n_expert + e]); sel[e] = pr[e] + bias[e]; }
                std::vector<uint32_t> idx(c.n_expert);
                for (uint32_t e = 0; e < c.n_expert; ++e) idx[e] = e;
                std::partial_sort(idx.begin(), idx.begin() + c.top_k, idx.end(), [&](uint32_t a, uint32_t bb) { return sel[a] > sel[bb]; });
                if (opt.force_experts)
                    for (uint32_t k2 = 0; k2 < c.top_k; ++k2) {
                        const int32_t e = (*opt.force_experts)[(size_t(L) * T + t) * c.top_k + k2];
                        if (e < 0 || uint32_t(e) >= c.n_expert) return "raon1 ref: a forced expert is out of range";
                        idx[k2] = uint32_t(e);
                    }
                float sum = 0;
                for (uint32_t k2 = 0; k2 < c.top_k; ++k2) sum += pr[idx[k2]];
                for (uint32_t k2 = 0; k2 < c.top_k; ++k2) {
                    const uint32_t e = idx[k2];
                    const float w = (c.expert_norm ? pr[e] / (sum + 1e-20f) : pr[e]) * c.expert_scale;
                    out.experts[(size_t(L) * T + t) * c.top_k + k2] = int32_t(e);
                    swi(b + "ffn_gate_exps.weight", b + "ffn_up_exps.weight", b + "ffn_down_exps.weight", c.expert_ffn, e, &x[size_t(t) * H], 1,
                        y.data());
                    for (uint32_t h = 0; h < H; ++h) branch[size_t(t) * H + h] += w * y[h];
                }
            }
            if (c.steered(L) && effort_alpha != 0.0f) {
                const auto st = C.vec(b + "ffn_effort_steer.weight");
                if (!C.err.empty()) return C.err;
                for (uint32_t t = 0; t < T; ++t)
                    for (uint32_t h = 0; h < H; ++h) branch[size_t(t) * H + h] += st[h] * effort_alpha;
            }
        }
        if (!C.err.empty()) return C.err;
        hc_post();
        std::memcpy(&out.l_out[size_t(L) * T * hc * H], inp.data(), inp.size() * 4);
    }

    // the mean of the streams, the final norm, the head (last token)
    resync(c.n_layer - 1);
    const auto onw = C.vec("output_norm.weight");
    if (!C.err.empty()) return C.err;
    out.result_norm.assign(size_t(T) * H, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        float* r = &out.result_norm[size_t(t) * H];
        for (uint32_t h = 0; h < H; ++h) {
            float s = 0;
            for (uint32_t i = 0; i < hc; ++i) s += inp[(size_t(t) * hc + i) * H + h];
            r[h] = s * (1.0f / float(hc));
        }
        rms_norm(r, H, c.eps, onw.data());
    }
    out.logits.assign(c.vocab, 0.0f);
    C.mm(C.mat("output.weight"), &out.result_norm[size_t(T - 1) * H], H, out.logits.data(), c.vocab, 1);
    return C.err;
}

}  // namespace ie
