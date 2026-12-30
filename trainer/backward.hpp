#pragma once
#include "forward.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace drishi {

inline float silu_grad(float x) {
    const float s = sigmoidf(x);
    return s * (1.0f + x * (1.0f - s));
}

struct DrishiGrads {
    std::vector<float> emb;
    std::vector<float> w_decay;
    std::vector<float> w_gate;
    std::vector<float> b_gate;
    std::vector<float> gamma;
    std::vector<float> norm_final_w;
    std::vector<float> w_head;

    // Sparse block gradients + O(active) touch tracker for Lazy AdamW
    std::vector<float>    blocks;
    std::vector<uint8_t>  block_touched;
    std::vector<uint32_t> touched_list;

    void allocate(const DrishiHeader& h, const DrishiLayout& lo) {
        emb.assign(size_t(h.vocab) * h.d, 0.0f);
        w_decay.assign(size_t(h.L) * h.d, 0.0f);
        w_gate.assign(size_t(h.L) * h.d, 0.0f);
        b_gate.assign(size_t(h.L) * h.d, 0.0f);
        gamma.assign(size_t(h.L) * h.d, 0.0f);
        norm_final_w.assign(h.d, 0.0f);
        w_head.assign(size_t(h.vocab) * h.d, 0.0f);

        const size_t total_blks = size_t(h.L) * h.K_max * lo.num_blocks;
        blocks.assign(lo.blocks_raw_bytes / sizeof(float), 0.0f);
        block_touched.assign(total_blks, 0);
        touched_list.reserve(1024);
    }

    // Clears only dense arrays + sparse blocks touched in the last step
    void zero_grad(const DrishiLayout& lo) {
        std::fill(emb.begin(), emb.end(), 0.0f);
        std::fill(w_decay.begin(), w_decay.end(), 0.0f);
        std::fill(w_gate.begin(), w_gate.end(), 0.0f);
        std::fill(b_gate.begin(), b_gate.end(), 0.0f);
        std::fill(gamma.begin(), gamma.end(), 0.0f);
        std::fill(norm_final_w.begin(), norm_final_w.end(), 0.0f);
        std::fill(w_head.begin(), w_head.end(), 0.0f);

        for (uint32_t flat_blk : touched_list) {
            float* ptr = blocks.data() + size_t(flat_blk) * lo.block_floats;
            std::fill(ptr, ptr + lo.block_floats, 0.0f);
            block_touched[flat_blk] = 0;
        }
        touched_list.clear();
    }

    float* touch_block(uint32_t flat_blk, const DrishiLayout& lo) {
        if (!block_touched[flat_blk]) {
            block_touched[flat_blk] = 1;
            touched_list.push_back(flat_blk);
        }
        return blocks.data() + size_t(flat_blk) * lo.block_floats;
    }
};

// Reusable scratch buffers for zero-allocation backward pass
struct BackwardScratch {
    std::vector<float> probs;
    std::vector<float> d_xnorm;
    std::vector<float> d_yf;
    std::vector<float> dx_curr;
    std::vector<float> d_dn;
    std::vector<float> d_dx;
    std::vector<float> d_acc;
    std::vector<float> ds_tilde;
    std::vector<float> ds_tot;

    void ensure(uint32_t vocab, uint32_t d) {
        if (probs.size() != vocab) probs.resize(vocab);
        if (d_xnorm.size() != d) {
            d_xnorm.resize(d);
            d_yf.resize(d);
            dx_curr.resize(d);
            d_dn.resize(d);
            d_dx.resize(d);
            d_acc.resize(d);
            ds_tilde.resize(d);
            ds_tot.resize(d);
        }
    }
};

// Cross-entropy forward + backward for a single token step.
// d_state holds dL/d(s_t) on entry and is updated to dL/d(s_{t-1}) on exit.
// Returns unweighted token CE loss -log(p[target]); gradients are scaled by loss_scale.
inline float backward_step(
    const DrishiModel& model,
    const StepCache& cache,
    const std::vector<float>& logits,
    uint8_t target,
    float loss_scale,
    std::vector<float>& d_state,
    DrishiGrads& grads,
    BackwardScratch& sc
) {
    const DrishiHeader& h = model.hdr;
    const DrishiLayout& lo = model.lo;
    const uint32_t d = h.d;
    const uint32_t L = h.L;
    const uint32_t m = h.m;
    const uint32_t K = cache.active_K;
    const uint32_t half_d = d / 2;
    const float inv_sqrt_K = 1.0f / std::sqrt(float(K));

    sc.ensure(h.vocab, d);

    // 1. Softmax + Cross-Entropy loss
    float max_l = logits[0];
    for (uint32_t v = 1; v < h.vocab; ++v) {
        if (logits[v] > max_l) max_l = logits[v];
    }
    float sum_e = 0.0f;
    for (uint32_t v = 0; v < h.vocab; ++v) {
        sc.probs[v] = std::exp(logits[v] - max_l);
        sum_e += sc.probs[v];
    }
    const float inv_sum = 1.0f / sum_e;
    for (uint32_t v = 0; v < h.vocab; ++v) sc.probs[v] *= inv_sum;

    const float p_tgt = std::max(sc.probs[target], 1e-30f);
    const float loss = -std::log(p_tgt);

    // 2. LM Head backward
    std::fill(sc.d_xnorm.begin(), sc.d_xnorm.end(), 0.0f);
    const float* xf_norm = cache.x_final_norm.data();
    for (uint32_t v = 0; v < h.vocab; ++v) {
        const float dl = loss_scale * (sc.probs[v] - (v == target ? 1.0f : 0.0f));
        const float* wv = model.w_head.data() + size_t(v) * d;
        float* gwv = grads.w_head.data() + size_t(v) * d;
        for (uint32_t i = 0; i < d; ++i) {
            gwv[i] += dl * xf_norm[i];
            sc.d_xnorm[i] += dl * wv[i];
        }
    }

    // 3. Final RMSNorm backward
    const float inv_rms_f = cache.rms_final_inv;
    float dot_f = 0.0f;
    for (uint32_t i = 0; i < d; ++i) {
        const float yf = cache.x_final[i] * inv_rms_f;
        grads.norm_final_w[i] += sc.d_xnorm[i] * yf;
        sc.d_yf[i] = sc.d_xnorm[i] * model.norm_final_w[i];
        dot_f += sc.d_yf[i] * yf;
    }
    const float mean_dot_f = dot_f / float(d);
    for (uint32_t i = 0; i < d; ++i) {
        const float yf = cache.x_final[i] * inv_rms_f;
        sc.dx_curr[i] = inv_rms_f * (sc.d_yf[i] - yf * mean_dot_f);
    }

    // 4. Reverse pass through Layers L-1 -> 0
    for (int li = int(L) - 1; li >= 0; --li) {
        const uint32_t l = uint32_t(li);
        const size_t ld = size_t(l) * d;

        // ---- Stage D backward: Residual + weightless RMSNorm ----
        const float* gm = model.gamma.data() + ld;
        float* g_gm = grads.gamma.data() + ld;
        const float* dn = cache.dx_norm.data() + ld;
        const float inv_rms_dx = cache.rms_dx_inv[l];

        float dot_dx = 0.0f;
        for (uint32_t i = 0; i < d; ++i) {
            g_gm[i] += sc.dx_curr[i] * dn[i];
            sc.d_dn[i] = sc.dx_curr[i] * gm[i];
            dot_dx += sc.d_dn[i] * dn[i];
        }
        const float mean_dot_dx = dot_dx / float(d);
        for (uint32_t i = 0; i < d; ++i) {
            sc.d_dx[i] = inv_rms_dx * (sc.d_dn[i] - dn[i] * mean_dot_dx);
        }

        // ---- Stage C backward: Gate + SiLU + 1/sqrt(K) + Sparse Blocks ----
        const float* s_tilde = cache.s_tilde.data() + ld;
        const float* wg = model.w_gate.data() + ld;
        float* g_wg = grads.w_gate.data() + ld;
        float* g_bg = grads.b_gate.data() + ld;

        for (uint32_t i = 0; i < d; ++i) {
            const float g = cache.gate[ld + i];
            const float acc_s = cache.acc_scaled[ld + i];
            const float silu_a = siluf(acc_s);
            const float d_acc_s = sc.d_dx[i] * g * silu_grad(acc_s);
            sc.d_acc[i] = d_acc_s * inv_sqrt_K;

            const float d_g = sc.d_dx[i] * silu_a;
            const float d_g_pre = d_g * g * (1.0f - g);
            g_wg[i] += d_g_pre * s_tilde[i];
            g_bg[i] += d_g_pre;
            sc.ds_tilde[i] = d_g_pre * wg[i];
        }

        const size_t md = size_t(m) * d;
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t idx = cache.active_idx[size_t(l) * K + k];
            const uint32_t flat_blk =
                uint32_t((size_t(l) * h.K_max + k) * lo.num_blocks + idx);

            const float* U  = model.block_U(l, k, idx);
            const float* VT = model.block_VT(l, k, idx);

            float* gblk = grads.touch_block(flat_blk, lo);
            float* gU   = gblk;
            float* gVT  = gblk + md;

            const size_t h_base = (size_t(l) * K + k) * m;
            const float* hp_ptr = cache.h_pre.data() + h_base;
            const float* h_ptr  = cache.h.data() + h_base;

            for (uint32_t r = 0; r < m; ++r) {
                const float* vrow = VT + size_t(r) * d;
                float* gvrow = gVT + size_t(r) * d;
                const float hr = h_ptr[r];

                float d_hr = 0.0f;
                for (uint32_t i = 0; i < d; ++i) {
                    d_hr += sc.d_acc[i] * vrow[i];
                    gvrow[i] += sc.d_acc[i] * hr;
                }

                const float d_hpre = d_hr * silu_grad(hp_ptr[r]);
                const float* urow = U + size_t(r) * d;
                float* gurow = gU + size_t(r) * d;
                for (uint32_t i = 0; i < d; ++i) {
                    gurow[i] += d_hpre * s_tilde[i];
                    sc.ds_tilde[i] += d_hpre * urow[i];
                }
            }
        }

        // ---- Stage B backward: Weightless RMSNorm (mu is frozen EMA stat) ----
        float* ds_l = d_state.data() + ld;
        float dot_s = 0.0f;
        for (uint32_t i = 0; i < d; ++i) dot_s += sc.ds_tilde[i] * s_tilde[i];
        const float mean_dot_s = dot_s / float(d);
        const float inv_rms_s = cache.rms_s_inv[l];
        for (uint32_t i = 0; i < d; ++i) {
            sc.ds_tot[i] = ds_l[i] + inv_rms_s * (sc.ds_tilde[i] - s_tilde[i] * mean_dot_s);
        }

        // ---- Stage A backward: Rotary-Decay State Mixer ----
        const float* wd = model.w_decay.data() + ld;
        float* g_wd = grads.w_decay.data() + ld;
        const float* s_rot_l = cache.s_rot.data() + ld;
        const float* x_in_l  = cache.x_in.data() + ld;

        for (uint32_t p = 0; p < half_d; ++p) {
            const uint32_t i0 = 2 * p;
            const uint32_t i1 = i0 + 1;

            const float lam0 = sigmoidf(wd[i0]);
            const float lam1 = sigmoidf(wd[i1]);

            const float r0 = s_rot_l[i0];
            const float r1 = s_rot_l[i1];

            g_wd[i0] += sc.ds_tot[i0] * (r0 - x_in_l[i0]) * lam0 * (1.0f - lam0);
            g_wd[i1] += sc.ds_tot[i1] * (r1 - x_in_l[i1]) * lam1 * (1.0f - lam1);

            // Accumulate into residual dx_curr to form dL/d(x_in)
            sc.dx_curr[i0] += sc.ds_tot[i0] * (1.0f - lam0);
            sc.dx_curr[i1] += sc.ds_tot[i1] * (1.0f - lam1);

            // Transpose of 2D RoPE rotation: R_theta^T = R_{-theta}
            const float dr0 = sc.ds_tot[i0] * lam0;
            const float dr1 = sc.ds_tot[i1] * lam1;
            const float c = model.rope_cos[p];
            const float s = model.rope_sin[p];
            ds_l[i0] = dr0 * c + dr1 * s;
            ds_l[i1] = -dr0 * s + dr1 * c;
        }
    }

    // 5. Embedding backward
    float* g_emb = grads.emb.data() + size_t(cache.token) * d;
    for (uint32_t i = 0; i < d; ++i) g_emb[i] += sc.dx_curr[i];

    return loss;
}

} // namespace drishi
