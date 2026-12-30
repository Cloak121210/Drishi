#include "backward.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

static float eval_seq_loss(
    const drishi::DrishiModel& model,
    const std::vector<uint8_t>& seq,
    uint32_t K,
    std::vector<uint32_t>* out_idx = nullptr
) {
    const drishi::DrishiHeader& h = model.hdr;
    drishi::ForwardState st;
    st.reset(h.L, h.d);
    std::vector<float> logits;
    const size_t T = seq.size() - 1;
    if (out_idx) out_idx->resize(T * h.L * K);

    float total = 0.0f;
    for (size_t t = 0; t < T; ++t) {
        drishi::forward_step(
            model, seq[t], K, st, logits,
            out_idx ? (out_idx->data() + t * h.L * K) : nullptr,
            nullptr, nullptr
        );
        float max_l = logits[0];
        for (uint32_t v = 1; v < h.vocab; ++v)
            if (logits[v] > max_l) max_l = logits[v];
        float sum_e = 0.0f;
        for (uint32_t v = 0; v < h.vocab; ++v)
            sum_e += std::exp(logits[v] - max_l);
        const uint8_t tgt = seq[t + 1];
        total += -(logits[tgt] - max_l - std::log(sum_e));
    }
    return total / float(T);
}

struct CheckStats {
    size_t checked = 0;
    size_t skipped_flip = 0;
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    bool ok = true;
};

static CheckStats check_vec(
    const char* name,
    drishi::DrishiModel& model,
    std::vector<float>& param,
    const std::vector<float>& grad,
    const std::vector<uint8_t>& seq,
    uint32_t K,
    const std::vector<uint32_t>& base_idx,
    const std::vector<size_t>& indices,
    float eps = 1e-2f
) {
    CheckStats st;
    std::vector<uint32_t> idx_p, idx_m;

    for (size_t i : indices) {
        const float orig = param[i];
        param[i] = orig + eps;
        const float xp = param[i];
        const float lp = eval_seq_loss(model, seq, K, &idx_p);
        param[i] = orig - eps;
        const float xm = param[i];
        const float lm = eval_seq_loss(model, seq, K, &idx_m);
        param[i] = orig;

        // Frozen SimHash is piecewise constant; skip exact hyperplane crossings
        if (idx_p != base_idx || idx_m != base_idx) {
            st.skipped_flip++;
            continue;
        }

        const float num = (lp - lm) / (xp - xm);
        const float ana = grad[i];
        const float abs_err = std::fabs(ana - num);
        const float denom = std::max(std::max(std::fabs(ana), std::fabs(num)), 1e-3f);
        const float rel_err = abs_err / denom;

        st.checked++;
        if (abs_err > st.max_abs) st.max_abs = abs_err;
        if (rel_err > st.max_rel) st.max_rel = rel_err;
    }

    // FP32 finite-diff noise floor at eps=1e-3 is ~2e-4..1e-3
    st.ok = (st.checked > 0) && (st.max_abs < 5e-3f) && (st.max_rel < 2e-2f);
    std::cout << "  " << (st.ok ? "[PASS]" : "[FAIL]") << " " << name
              << " | checked=" << st.checked
              << " flipped=" << st.skipped_flip
              << " | max_abs=" << st.max_abs
              << " | max_rel=" << st.max_rel << "\n";
    return st;
}

static bool run_mode_check(uint32_t K) {
    drishi::DrishiHeader h{};
    h.magic[0] = 'D'; h.magic[1] = 'R'; h.magic[2] = 'S'; h.magic[3] = 'H';
    h.version = 1; h.vocab = 16; h.d = 8; h.L = 2; h.B = 3; h.K_max = 4; h.m = 4;

    drishi::DrishiModel model;
    model.allocate(h);
    model.init_random(424242ULL);

    // Non-zero mu & tau to exercise centering & thresholding paths
    drishi::SplitMix64 rng(777777ULL);
    for (float& v : model.mu)  v = rng.next_normal() * 0.05f;
    for (float& v : model.tau) v = rng.next_normal() * 0.05f;

    // Sequence repeats token 1 to verify embedding grad += accumulation
    const std::vector<uint8_t> seq = {1, 5, 1, 9, 3};
    const size_t T = seq.size() - 1;

    drishi::ForwardState fstate;
    fstate.reset(h.L, h.d);
    std::vector<drishi::StepCache> caches(T);
    std::vector<std::vector<float>> all_logits(T);
    std::vector<uint32_t> base_idx(T * h.L * K);

    float min_margin = std::numeric_limits<float>::infinity();
    float fwd_loss = 0.0f;
    for (size_t t = 0; t < T; ++t) {
        float mg = 0.0f;
        drishi::forward_step(
            model, seq[t], K, fstate, all_logits[t],
            base_idx.data() + t * h.L * K,
            &caches[t], &mg
        );
        if (mg < min_margin) min_margin = mg;
    }

    drishi::DrishiGrads grads;
    grads.allocate(h, model.lo);
    grads.zero_grad(model.lo);
    drishi::BackwardScratch sc;
    std::vector<float> d_state(size_t(h.L) * h.d, 0.0f);

    const float scale = 1.0f / float(T);
    for (int ti = int(T) - 1; ti >= 0; --ti) {
        const size_t t = size_t(ti);
        fwd_loss += drishi::backward_step(
            model, caches[t], all_logits[t], seq[t + 1],
            scale, d_state, grads, sc
        );
    }
    fwd_loss /= float(T);

    const float ref_loss = eval_seq_loss(model, seq, K, nullptr);
    std::cout << "\n=== Gradient Check K=" << K
              << " | loss=" << fwd_loss << " (ref=" << ref_loss << ")"
              << " | min|dot-tau|=" << min_margin
              << " | touched_blks=" << grads.touched_list.size() << " ===\n";

    auto all_idx = [](size_t n) {
        std::vector<size_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = i;
        return v;
    };

    bool ok = true;
    ok &= check_vec("emb         ", model, model.emb, grads.emb, seq, K, base_idx, all_idx(model.emb.size())).ok;
    ok &= check_vec("w_decay     ", model, model.w_decay, grads.w_decay, seq, K, base_idx, all_idx(model.w_decay.size())).ok;
    ok &= check_vec("w_gate      ", model, model.w_gate, grads.w_gate, seq, K, base_idx, all_idx(model.w_gate.size())).ok;
    ok &= check_vec("b_gate      ", model, model.b_gate, grads.b_gate, seq, K, base_idx, all_idx(model.b_gate.size())).ok;
    ok &= check_vec("gamma       ", model, model.gamma, grads.gamma, seq, K, base_idx, all_idx(model.gamma.size())).ok;
    ok &= check_vec("norm_final_w", model, model.norm_final_w, grads.norm_final_w, seq, K, base_idx, all_idx(model.norm_final_w.size())).ok;
    ok &= check_vec("w_head      ", model, model.w_head, grads.w_head, seq, K, base_idx, all_idx(model.w_head.size())).ok;

    std::vector<size_t> sparse_idx;
    for (uint32_t fb : grads.touched_list) {
        const size_t base = size_t(fb) * model.lo.block_floats;
        for (size_t j = 0; j < model.lo.block_floats; ++j)
            sparse_idx.push_back(base + j);
    }
    ok &= check_vec("blocks(U+VT)", model, model.blocks, grads.blocks, seq, K, base_idx, sparse_idx).ok;

    // Verify untouched blocks stay strictly zero
    size_t nonzero_untouched = 0;
    const size_t total_blks = size_t(h.L) * h.K_max * model.lo.num_blocks;
    for (size_t fb = 0; fb < total_blks; ++fb) {
        if (grads.block_touched[fb]) continue;
        const size_t base = fb * model.lo.block_floats;
        for (size_t j = 0; j < model.lo.block_floats; ++j) {
            if (grads.blocks[base + j] != 0.0f) nonzero_untouched++;
        }
    }
    std::cout << "  " << (nonzero_untouched == 0 ? "[PASS]" : "[FAIL]")
              << " untouched_zero | nonzeros=" << nonzero_untouched << "\n";
    ok &= (nonzero_untouched == 0);
    return ok;
}

int main() {
    bool ok = true;
    ok &= run_mode_check(2);
    ok &= run_mode_check(4);
    std::cout << "\nOverall: " << (ok ? "ALL PASSED" : "FAILED") << "\n";
    return ok ? 0 : 1;
}

