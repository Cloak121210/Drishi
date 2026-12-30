#pragma once
#include "model.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace drishi {

inline constexpr float kRmsEps = 1e-6f;

inline float sigmoidf(float x) {
    if (x >= 0.0f) {
        float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    float z = std::exp(x);
    return z / (1.0f + z);
}

inline float siluf(float x) {
    return x * sigmoidf(x);
}

// Persistent O(1) recurrent state across tokens: [L, d]
struct ForwardState {
    std::vector<float> s;

    void reset(uint32_t L, uint32_t d) {
        s.assign(size_t(L) * d, 0.0f);
    }
};

// Reusable per-token cache (Phase 3 BPTT will consume this directly)
struct StepCache {
    uint8_t token = 0;
    uint32_t active_K = 0;

    std::vector<float>    x_in;          // [L, d]
    std::vector<float>    s_prev;        // [L, d]
    std::vector<float>    s_rot;         // [L, d]
    std::vector<float>    s_curr;        // [L, d]
    std::vector<float>    s_tilde;       // [L, d]
    std::vector<float>    rms_s_inv;     // [L]

    std::vector<uint32_t> active_idx;    // [L, active_K]
    std::vector<float>    h_pre;         // [L, active_K, m]
    std::vector<float>    h;             // [L, active_K, m]
    std::vector<float>    acc_scaled;    // [L, d]
    std::vector<float>    gate;          // [L, d]
    std::vector<float>    dx;            // [L, d]
    std::vector<float>    dx_norm;       // [L, d]
    std::vector<float>    rms_dx_inv;    // [L]

    std::vector<float>    x_final;       // [d]
    std::vector<float>    x_final_norm;  // [d]
    float                 rms_final_inv = 0.0f;

    void resize(uint32_t L, uint32_t K, uint32_t d, uint32_t m) {
        active_K = K;
        x_in.resize(size_t(L) * d);
        s_prev.resize(size_t(L) * d);
        s_rot.resize(size_t(L) * d);
        s_curr.resize(size_t(L) * d);
        s_tilde.resize(size_t(L) * d);
        rms_s_inv.resize(L);

        active_idx.resize(size_t(L) * K);
        h_pre.resize(size_t(L) * K * m);
        h.resize(size_t(L) * K * m);
        acc_scaled.resize(size_t(L) * d);
        gate.resize(size_t(L) * d);
        dx.resize(size_t(L) * d);
        dx_norm.resize(size_t(L) * d);
        rms_dx_inv.resize(L);

        x_final.resize(d);
        x_final_norm.resize(d);
    }
};

// Single-token forward pass through Stages A -> D + LM head.
// out_indices (optional): array of size [L * active_K] (row-major).
// out_min_margin (optional): smallest |dot - tau| seen, helps debug bit flips.
inline void forward_step(
    const DrishiModel& model,
    uint8_t token,
    uint32_t active_K,
    ForwardState& state,
    std::vector<float>& logits,
    uint32_t* out_indices = nullptr,
    StepCache* cache = nullptr,
    float* out_min_margin = nullptr
) {
    const DrishiHeader& h = model.hdr;
    const DrishiLayout& lo = model.lo;
    const uint32_t d = h.d;
    const uint32_t L = h.L;
    const uint32_t B = h.B;
    const uint32_t m = h.m;

    if (active_K == 0 || active_K > h.K_max)
        throw std::invalid_argument("active_K must be in [1, K_max]");
    if (state.s.size() != size_t(L) * d)
        throw std::invalid_argument("ForwardState not initialized for model");

    if (cache) {
        cache->resize(L, active_K, d, m);
        cache->token = token;
    }

    logits.resize(h.vocab);

    std::vector<float> x_curr(d);
    const float* e_row = model.emb.data() + size_t(token) * d;
    std::copy(e_row, e_row + d, x_curr.begin());

    std::vector<float> centered(d);
    std::vector<float> s_tilde(d);
    std::vector<float> acc(d);
    std::vector<float> dx(d);

    const float inv_sqrt_K = 1.0f / std::sqrt(float(active_K));
    const uint32_t half_d = d / 2;
    float min_margin = std::numeric_limits<float>::infinity();

    for (uint32_t l = 0; l < L; ++l) {
        const size_t ld = size_t(l) * d;
        if (cache) {
            std::copy(x_curr.begin(), x_curr.end(), cache->x_in.begin() + ld);
        }

        // ---- Stage A: Rotary-Decay State Mixer ----
        float* s_l = state.s.data() + ld;
        if (cache) {
            std::copy(s_l, s_l + d, cache->s_prev.begin() + ld);
        }
        const float* wd = model.w_decay.data() + ld;
        for (uint32_t p = 0; p < half_d; ++p) {
            const uint32_t i0 = 2 * p;
            const uint32_t i1 = i0 + 1;
            const float s0 = s_l[i0];
            const float s1 = s_l[i1];
            const float r0 = s0 * model.rope_cos[p] - s1 * model.rope_sin[p];
            const float r1 = s0 * model.rope_sin[p] + s1 * model.rope_cos[p];
            if (cache) {
                cache->s_rot[ld + i0] = r0;
                cache->s_rot[ld + i1] = r1;
            }
            const float lam0 = sigmoidf(wd[i0]);
            const float lam1 = sigmoidf(wd[i1]);
            s_l[i0] = lam0 * r0 + (1.0f - lam0) * x_curr[i0];
            s_l[i1] = lam1 * r1 + (1.0f - lam1) * x_curr[i1];
        }
        if (cache) {
            std::copy(s_l, s_l + d, cache->s_curr.begin() + ld);
        }

        // ---- Stage B: Centering + Weightless RMSNorm + Fixed SimHash ----
        const float* mu_l = model.mu.data() + ld;
        float sum_sq_s = 0.0f;
        for (uint32_t i = 0; i < d; ++i) {
            float c = s_l[i] - mu_l[i];
            centered[i] = c;
            sum_sq_s += c * c;
        }
        const float inv_rms_s = 1.0f / std::sqrt(sum_sq_s / float(d) + kRmsEps);
        for (uint32_t i = 0; i < d; ++i) {
            s_tilde[i] = centered[i] * inv_rms_s;
        }
        if (cache) {
            cache->rms_s_inv[l] = inv_rms_s;
            std::copy(s_tilde.begin(), s_tilde.end(), cache->s_tilde.begin() + ld);
        }

        // ---- Stage C: Sparse Micro-Block Retrieval & K-Way Intersection ----
        std::fill(acc.begin(), acc.end(), 0.0f);

        for (uint32_t k = 0; k < active_K; ++k) {
            uint32_t idx = 0;
            const size_t tau_base = (size_t(l) * h.K_max + k) * B;
            for (uint32_t b = 0; b < B; ++b) {
                const uint8_t* prow = model.compass_row(l, k, b);
                float dot = 0.0f;
                for (uint32_t byte_i = 0; byte_i < lo.compass_row_bytes; ++byte_i) {
                    const uint8_t packed = prow[byte_i];
                    const size_t base = size_t(byte_i) * 8;
                    for (uint32_t bit = 0; bit < 8; ++bit) {
                        const float val = s_tilde[base + bit];
                        dot += ((packed >> bit) & 1u) ? val : -val;
                    }
                }
                const float th = model.tau[tau_base + b];
                const float margin = std::fabs(dot - th);
                if (margin < min_margin) min_margin = margin;
                if (dot > th) idx |= (1u << b);
            }

            if (out_indices) out_indices[size_t(l) * active_K + k] = idx;
            if (cache) cache->active_idx[size_t(l) * active_K + k] = idx;

            const float* U  = model.block_U(l, k, idx);
            const float* VT = model.block_VT(l, k, idx);
            const size_t h_base = (size_t(l) * active_K + k) * m;

            for (uint32_t r = 0; r < m; ++r) {
                const float* urow = U + size_t(r) * d;
                float pre = 0.0f;
                for (uint32_t i = 0; i < d; ++i) {
                    pre += urow[i] * s_tilde[i];
                }
                const float act = siluf(pre);
                if (cache) {
                    cache->h_pre[h_base + r] = pre;
                    cache->h[h_base + r]     = act;
                }
                const float* vrow = VT + size_t(r) * d;
                for (uint32_t i = 0; i < d; ++i) {
                    acc[i] += act * vrow[i];
                }
            }
        }

        const float* wg = model.w_gate.data() + ld;
        const float* bg = model.b_gate.data() + ld;
        float sum_sq_dx = 0.0f;
        for (uint32_t i = 0; i < d; ++i) {
            const float acc_s = acc[i] * inv_sqrt_K;
            const float g = sigmoidf(wg[i] * s_tilde[i] + bg[i]);
            const float v = siluf(acc_s) * g;
            dx[i] = v;
            sum_sq_dx += v * v;
            if (cache) {
                cache->acc_scaled[ld + i] = acc_s;
                cache->gate[ld + i]       = g;
                cache->dx[ld + i]         = v;
            }
        }

        // ---- Stage D: Anti-Thrashing Residual Chaining ----
        const float inv_rms_dx = 1.0f / std::sqrt(sum_sq_dx / float(d) + kRmsEps);
        const float* gm = model.gamma.data() + ld;
        for (uint32_t i = 0; i < d; ++i) {
            const float dn = dx[i] * inv_rms_dx;
            if (cache) cache->dx_norm[ld + i] = dn;
            x_curr[i] += gm[i] * dn;
        }
        if (cache) cache->rms_dx_inv[l] = inv_rms_dx;
    }

    // ---- Final RMSNorm & LM Head ----
    float sum_sq_f = 0.0f;
    for (uint32_t i = 0; i < d; ++i) sum_sq_f += x_curr[i] * x_curr[i];
    const float inv_rms_f = 1.0f / std::sqrt(sum_sq_f / float(d) + kRmsEps);

    std::vector<float> x_norm(d);
    for (uint32_t i = 0; i < d; ++i) {
        x_norm[i] = (x_curr[i] * inv_rms_f) * model.norm_final_w[i];
    }
    if (cache) {
        std::copy(x_curr.begin(), x_curr.end(), cache->x_final.begin());
        std::copy(x_norm.begin(), x_norm.end(), cache->x_final_norm.begin());
        cache->rms_final_inv = inv_rms_f;
    }

    for (uint32_t v = 0; v < h.vocab; ++v) {
        const float* wv = model.w_head.data() + size_t(v) * d;
        float sum = 0.0f;
        for (uint32_t i = 0; i < d; ++i) sum += wv[i] * x_norm[i];
        logits[v] = sum;
    }

    if (out_min_margin) *out_min_margin = min_margin;
}

} // namespace drishi
