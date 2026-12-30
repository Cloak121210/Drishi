
#include "backward.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace drishi {

struct TrainConfig {
    std::string data_path;
    std::string out_path = "checkpoints/drishi_v01.drishi";
    std::string resume_path;

    uint32_t d     = 128;
    uint32_t L     = 4;
    uint32_t B     = 6;
    uint32_t K_max = 4;
    uint32_t m     = 16;

    uint32_t k_lite = 2;       // 0 disables nested Elastic-K (trains K_max only)
    float alpha_lite = 0.5f;   // Weight for k_lite loss when enabled

    uint64_t steps      = 1000;
    uint32_t batch      = 4;
    uint32_t seq_len    = 64;
    float    lr         = 2e-3f;
    float    min_lr_rat = 0.1f;
    float    wd         = 0.01f;
    float    beta1      = 0.9f;
    float    beta2      = 0.95f;
    float    adam_eps   = 1e-8f;
    float    grad_clip  = 1.0f;

    float stats_ema         = 0.02f;
    float stats_freeze_frac = 0.8f;

    uint64_t log_every  = 50;
    uint64_t save_every = 250;
    uint64_t seed       = 12122026ULL;
};

static void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " --data <file> [options]\n"
              << "  --out <path>          Output .drishi path (default checkpoints/drishi_v01.drishi)\n"
              << "  --resume <path>       Resume weights from existing .drishi\n"
              << "  --steps <N>           Optimizer steps (default 1000)\n"
              << "  --batch <N>           Chunks per step (default 4)\n"
              << "  --seq-len <N>         Tokens per chunk (default 64)\n"
              << "  --lr <F>              Peak AdamW learning rate (default 2e-3)\n"
              << "  --wd <F>              Weight decay on matrices/active blocks (default 0.01)\n"
              << "  --k-lite <K>          Nested Lite compass budget; 0=off (default 2)\n"
              << "  --alpha-lite <F>      Loss weight for Lite mode (default 0.5)\n"
              << "  --stats-ema <F>       EMA rate for mu/tau; 0=freeze (default 0.02)\n"
              << "  --log-every <N>       Log interval (default 50)\n"
              << "  --save-every <N>      Checkpoint interval (default 250)\n"
              << "  --d / --L / --B / --K-max / --m   Override v0.1 dims (new model only)\n"
              << "  --seed <U64>          RNG seed (default 12122026)\n";
}

static TrainConfig parse_args(int argc, char** argv) {
    TrainConfig c;
    auto need = [&](int& i, const char* flag) -> const char* {
        if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + flag);
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") { print_usage(argv[0]); std::exit(0); }
        else if (a == "--data") c.data_path = need(i, "--data");
        else if (a == "--out") c.out_path = need(i, "--out");
        else if (a == "--resume") c.resume_path = need(i, "--resume");
        else if (a == "--steps") c.steps = std::stoull(need(i, "--steps"));
        else if (a == "--batch") c.batch = uint32_t(std::stoul(need(i, "--batch")));
        else if (a == "--seq-len") c.seq_len = uint32_t(std::stoul(need(i, "--seq-len")));
        else if (a == "--lr") c.lr = std::stof(need(i, "--lr"));
        else if (a == "--wd") c.wd = std::stof(need(i, "--wd"));
        else if (a == "--k-lite") c.k_lite = uint32_t(std::stoul(need(i, "--k-lite")));
        else if (a == "--alpha-lite") c.alpha_lite = std::stof(need(i, "--alpha-lite"));
        else if (a == "--stats-ema") c.stats_ema = std::stof(need(i, "--stats-ema"));
        else if (a == "--stats-freeze-frac") c.stats_freeze_frac = std::stof(need(i, "--stats-freeze-frac"));
        else if (a == "--log-every") c.log_every = std::stoull(need(i, "--log-every"));
        else if (a == "--save-every") c.save_every = std::stoull(need(i, "--save-every"));
        else if (a == "--d") c.d = uint32_t(std::stoul(need(i, "--d")));
        else if (a == "--L") c.L = uint32_t(std::stoul(need(i, "--L")));
        else if (a == "--B") c.B = uint32_t(std::stoul(need(i, "--B")));
        else if (a == "--K-max") c.K_max = uint32_t(std::stoul(need(i, "--K-max")));
        else if (a == "--m") c.m = uint32_t(std::stoul(need(i, "--m")));
        else if (a == "--seed") c.seed = std::stoull(need(i, "--seed"));
        else throw std::runtime_error("Unknown option: " + a);
    }
    if (c.data_path.empty()) throw std::runtime_error("--data <file> is required");
    if (c.batch == 0 || c.seq_len == 0 || c.steps == 0)
        throw std::runtime_error("--steps, --batch, --seq-len must be > 0");
    return c;
}

static std::vector<uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("Cannot open data file: " + path);
    auto sz = in.tellg();
    if (sz <= 0) throw std::runtime_error("Data file is empty: " + path);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(buf.data()), sz);
    if (!in) throw std::runtime_error("Failed reading data file: " + path);
    return buf;
}

struct LazyAdamW {
    std::vector<float> m_emb, v_emb;
    std::vector<float> m_wd, v_wd;
    std::vector<float> m_wg, v_wg;
    std::vector<float> m_bg, v_bg;
    std::vector<float> m_gm, v_gm;
    std::vector<float> m_nf, v_nf;
    std::vector<float> m_wh, v_wh;

    std::vector<float>    m_blk, v_blk;
    std::vector<uint64_t> blk_last_step;

    void allocate(const DrishiHeader& h, const DrishiLayout& lo) {
        m_emb.assign(size_t(h.vocab) * h.d, 0.0f); v_emb.assign(m_emb.size(), 0.0f);
        m_wd.assign(size_t(h.L) * h.d, 0.0f);      v_wd.assign(m_wd.size(), 0.0f);
        m_wg.assign(size_t(h.L) * h.d, 0.0f);      v_wg.assign(m_wg.size(), 0.0f);
        m_bg.assign(size_t(h.L) * h.d, 0.0f);      v_bg.assign(m_bg.size(), 0.0f);
        m_gm.assign(size_t(h.L) * h.d, 0.0f);      v_gm.assign(m_gm.size(), 0.0f);
        m_nf.assign(h.d, 0.0f);                    v_nf.assign(h.d, 0.0f);
        m_wh.assign(size_t(h.vocab) * h.d, 0.0f);  v_wh.assign(m_wh.size(), 0.0f);

        m_blk.assign(lo.blocks_raw_bytes / sizeof(float), 0.0f);
        v_blk.assign(m_blk.size(), 0.0f);
        blk_last_step.assign(size_t(h.L) * h.K_max * lo.num_blocks, 0);
    }

    static float sq_norm(const std::vector<float>& g) {
        double s = 0.0;
        for (float x : g) s += double(x) * double(x);
        return float(s);
    }

    float clip_grads(DrishiGrads& grads, const DrishiLayout& lo, float max_norm) const {
        double sum_sq = 0.0;
        auto add_v = [&](const std::vector<float>& v) {
            for (float x : v) sum_sq += double(x) * double(x);
        };
        add_v(grads.emb);
        add_v(grads.w_decay);
        add_v(grads.w_gate);
        add_v(grads.b_gate);
        add_v(grads.gamma);
        add_v(grads.norm_final_w);
        add_v(grads.w_head);

        for (uint32_t fb : grads.touched_list) {
            const float* g = grads.blocks.data() + size_t(fb) * lo.block_floats;
            for (size_t j = 0; j < lo.block_floats; ++j)
                sum_sq += double(g[j]) * double(g[j]);
        }

        const float norm = float(std::sqrt(sum_sq));
        if (max_norm > 0.0f && norm > max_norm) {
            const float scale = max_norm / (norm + 1e-6f);
            auto sc_v = [&](std::vector<float>& v) {
                for (float& x : v) x *= scale;
            };
            sc_v(grads.emb);
            sc_v(grads.w_decay);
            sc_v(grads.w_gate);
            sc_v(grads.b_gate);
            sc_v(grads.gamma);
            sc_v(grads.norm_final_w);
            sc_v(grads.w_head);
            for (uint32_t fb : grads.touched_list) {
                float* g = grads.blocks.data() + size_t(fb) * lo.block_floats;
                for (size_t j = 0; j < lo.block_floats; ++j) g[j] *= scale;
            }
        }
        return norm;
    }

    static void update_dense(
        std::vector<float>& p, const std::vector<float>& g,
        std::vector<float>& m, std::vector<float>& v,
        float lr, float wd, float b1, float b2, float eps,
        float inv_bc1, float inv_bc2
    ) {
        const float one_m_b1 = 1.0f - b1;
        const float one_m_b2 = 1.0f - b2;
        const float decay = 1.0f - lr * wd;
        for (size_t i = 0; i < p.size(); ++i) {
            const float gi = g[i];
            const float mi = b1 * m[i] + one_m_b1 * gi;
            const float vi = b2 * v[i] + one_m_b2 * gi * gi;
            m[i] = mi;
            v[i] = vi;
            const float mhat = mi * inv_bc1;
            const float vhat = vi * inv_bc2;
            p[i] = p[i] * decay - lr * mhat / (std::sqrt(vhat) + eps);
        }
    }

    void step(
        DrishiModel& model, const DrishiGrads& grads, uint64_t opt_step,
        float lr, float wd, float b1, float b2, float eps
    ) {
        const float inv_bc1 = float(1.0 / (1.0 - std::pow(double(b1), double(opt_step))));
        const float inv_bc2 = float(1.0 / (1.0 - std::pow(double(b2), double(opt_step))));

        // Weight decay on matrices only (skip 1D norm/decay/bias/gamma vectors)
        update_dense(model.emb,          grads.emb,          m_emb, v_emb, lr, wd,   b1, b2, eps, inv_bc1, inv_bc2);
        update_dense(model.w_head,       grads.w_head,       m_wh,  v_wh,  lr, wd,   b1, b2, eps, inv_bc1, inv_bc2);
        update_dense(model.w_gate,       grads.w_gate,       m_wg,  v_wg,  lr, wd,   b1, b2, eps, inv_bc1, inv_bc2);
        update_dense(model.w_decay,      grads.w_decay,      m_wd,  v_wd,  lr, 0.0f, b1, b2, eps, inv_bc1, inv_bc2);
        update_dense(model.b_gate,       grads.b_gate,       m_bg,  v_bg,  lr, 0.0f, b1, b2, eps, inv_bc1, inv_bc2);
        update_dense(model.gamma,        grads.gamma,        m_gm,  v_gm,  lr, 0.0f, b1, b2, eps, inv_bc1, inv_bc2);
        update_dense(model.norm_final_w, grads.norm_final_w, m_nf,  v_nf,  lr, 0.0f, b1, b2, eps, inv_bc1, inv_bc2);

        // True Lazy AdamW on touched sparse blocks only
        // Decoupled WD applies on active updates only so rare blocks do not shrink away.
        const float one_m_b1 = 1.0f - b1;
        const float one_m_b2 = 1.0f - b2;
        const float decay = 1.0f - lr * wd;
        const size_t bf = model.lo.block_floats;

        for (uint32_t fb : grads.touched_list) {
            const uint64_t gap = opt_step - blk_last_step[fb];
            blk_last_step[fb] = opt_step;
            const float b1g = float(std::pow(double(b1), double(gap)));
            const float b2g = float(std::pow(double(b2), double(gap)));

            const size_t base = size_t(fb) * bf;
            float* p = model.blocks.data() + base;
            const float* g = grads.blocks.data() + base;
            float* m = m_blk.data() + base;
            float* v = v_blk.data() + base;

            for (size_t j = 0; j < bf; ++j) {
                const float gj = g[j];
                const float mj = b1g * m[j] + one_m_b1 * gj;
                const float vj = b2g * v[j] + one_m_b2 * gj * gj;
                m[j] = mj;
                v[j] = vj;
                const float mhat = mj * inv_bc1;
                const float vhat = vj * inv_bc2;
                p[j] = p[j] * decay - lr * mhat / (std::sqrt(vhat) + eps);
            }
        }
    }
};

// Computes dot(P[l,k,b], s_tilde) from cached normalized state for tau median EMA
static float compass_dot(
    const DrishiModel& model, uint32_t l, uint32_t k, uint32_t b, const float* s_tilde
) {
    const uint8_t* prow = model.compass_row(l, k, b);
    float dot = 0.0f;
    for (uint32_t byte_i = 0; byte_i < model.lo.compass_row_bytes; ++byte_i) {
        const uint8_t packed = prow[byte_i];
        const size_t base = size_t(byte_i) * 8;
        for (uint32_t bit = 0; bit < 8; ++bit) {
            const float val = s_tilde[base + bit];
            dot += ((packed >> bit) & 1u) ? val : -val;
        }
    }
    return dot;
}

static void probe_indices(
    const DrishiModel& model, const uint8_t* probe, size_t len, uint32_t K,
    std::vector<uint32_t>& out_idx
) {
    ForwardState st;
    st.reset(model.hdr.L, model.hdr.d);
    std::vector<float> logits;
    out_idx.resize(len * model.hdr.L * K);
    for (size_t t = 0; t < len; ++t) {
        forward_step(model, probe[t], K, st, logits,
                     out_idx.data() + t * model.hdr.L * K, nullptr, nullptr);
    }
}

static float get_lr(uint64_t step, uint64_t total_steps, float peak_lr, float min_lr_rat) {
    const uint64_t warmup = std::max<uint64_t>(1, std::min<uint64_t>(50, total_steps / 10));
    if (step <= warmup) return peak_lr * (float(step) / float(warmup));
    const double progress = double(step - warmup) / double(std::max<uint64_t>(1, total_steps - warmup));
    const double cosine = 0.5 * (1.0 + std::cos(3.14159265358979323846 * std::min(1.0, progress)));
    return peak_lr * float(min_lr_rat + (1.0 - min_lr_rat) * cosine);
}

} // namespace drishi

int main(int argc, char** argv) {
    try {
        using namespace drishi;
        const TrainConfig cfg = parse_args(argc, argv);
        const std::vector<uint8_t> data = read_file_bytes(cfg.data_path);
        if (data.size() < size_t(cfg.seq_len) + 2) {
            throw std::runtime_error("Data file smaller than seq_len + 2 bytes (" +
                                     std::to_string(data.size()) + " B). Lower --seq-len or add text.");
        }

        DrishiModel model;
        if (!cfg.resume_path.empty()) {
            model.load(cfg.resume_path);
            std::cout << "[Train] Resumed " << cfg.resume_path
                      << " at step=" << model.hdr.step << "\n";
        } else {
            DrishiHeader h = default_v01_header();
            h.d = cfg.d; h.L = cfg.L; h.B = cfg.B; h.K_max = cfg.K_max; h.m = cfg.m;
            model.allocate(h);
            model.init_random(cfg.seed);
            std::cout << "[Train] Initialized fresh Drishi v0.1"
                      << " | d=" << h.d << " L=" << h.L << " B=" << h.B
                      << " K_max=" << h.K_max << " m=" << h.m
                      << " | file=" << (model.lo.total_bytes / (1024.0 * 1024.0)) << " MB\n";
        }

        const DrishiHeader& h = model.hdr;
        const DrishiLayout& lo = model.lo;
        const bool use_elastic = (cfg.k_lite > 0 && cfg.k_lite < h.K_max);
        const float a_lite = use_elastic ? cfg.alpha_lite : 0.0f;
        const float a_core = use_elastic ? (1.0f - cfg.alpha_lite) : 1.0f;

        if (use_elastic && (cfg.alpha_lite <= 0.0f || cfg.alpha_lite >= 1.0f))
            throw std::runtime_error("--alpha-lite must be strictly in (0, 1) when elastic mode is on");

        std::cout << "[Train] Data=" << cfg.data_path << " (" << data.size() << " B)"
                  << " | steps=" << cfg.steps << " batch=" << cfg.batch
                  << " seq_len=" << cfg.seq_len << " lr=" << cfg.lr
                  << " | mode=" << (use_elastic ? ("Elastic K=" + std::to_string(cfg.k_lite) + "/" + std::to_string(h.K_max))
                                                : ("Fixed K=" + std::to_string(h.K_max))) << "\n";

        DrishiGrads grads;
        grads.allocate(h, lo);
        LazyAdamW opt;
        opt.allocate(h, lo);
        BackwardScratch sc;
        ForwardState fstate;
        std::vector<float> d_state(size_t(h.L) * h.d, 0.0f);
        std::vector<StepCache> caches(cfg.seq_len);
        std::vector<std::vector<float>> all_logits(cfg.seq_len);

        // Stats accumulators (collected during K_max pass, applied post-step)
        const size_t batch_toks = size_t(cfg.batch) * cfg.seq_len;
        const uint64_t freeze_step = uint64_t(double(cfg.steps) * cfg.stats_freeze_frac);
        std::vector<double> mu_sum(size_t(h.L) * h.d, 0.0);
        std::vector<float> dot_samples;
        dot_samples.resize(size_t(h.L) * h.K_max * h.B * batch_toks);
        std::vector<float> med_buf(batch_toks);

        // Telemetry trackers (reset every log_every steps)
        const size_t total_blks = size_t(h.L) * h.K_max * lo.num_blocks;
        std::vector<uint64_t> hit_counts(total_blks, 0);
        double acc_loss_lite = 0.0, acc_loss_core = 0.0;
        double acc_gnorm = 0.0;
        uint64_t acc_steps = 0, acc_tokens = 0;

        // Probe for routing flip% (address thrashing check)
        const size_t probe_len = std::min<size_t>(32, data.size());
        std::vector<uint32_t> prev_probe_idx, curr_probe_idx;
        probe_indices(model, data.data(), probe_len, h.K_max, prev_probe_idx);

        SplitMix64 sampler(cfg.seed ^ 0xA5A55A5AULL);
        const size_t max_start = data.size() - cfg.seq_len - 1;
        auto t_start = std::chrono::steady_clock::now();

        for (uint64_t opt_step = 1; opt_step <= cfg.steps; ++opt_step) {
            grads.zero_grad(lo);
            const bool update_stats = (cfg.stats_ema > 0.0f && opt_step <= freeze_step);
            if (update_stats) std::fill(mu_sum.begin(), mu_sum.end(), 0.0);

            float step_loss_lite = 0.0f;
            float step_loss_core = 0.0f;
            const float norm_denom = float(cfg.batch * cfg.seq_len);

            for (uint32_t bi = 0; bi < cfg.batch; ++bi) {
                const size_t start = size_t(sampler.next_u64() % (max_start + 1));
                const uint8_t* seq = data.data() + start;

                // Optional Lite pass (K = k_lite)
                if (use_elastic) {
                    fstate.reset(h.L, h.d);
                    for (uint32_t t = 0; t < cfg.seq_len; ++t) {
                        forward_step(model, seq[t], cfg.k_lite, fstate,
                                     all_logits[t], nullptr, &caches[t], nullptr);
                    }
                    std::fill(d_state.begin(), d_state.end(), 0.0f);
                    const float lscale = a_lite / norm_denom;
                    for (int ti = int(cfg.seq_len) - 1; ti >= 0; --ti) {
                        step_loss_lite += backward_step(
                            model, caches[size_t(ti)], all_logits[size_t(ti)],
                            seq[size_t(ti) + 1], lscale, d_state, grads, sc
                        );
                    }
                }

                // Core pass (K = K_max)
                fstate.reset(h.L, h.d);
                for (uint32_t t = 0; t < cfg.seq_len; ++t) {
                    forward_step(model, seq[t], h.K_max, fstate,
                                 all_logits[t], nullptr, &caches[t], nullptr);

                    // Record bucket hits & optional stats samples
                    const size_t sample_col = size_t(bi) * cfg.seq_len + t;
                    for (uint32_t l = 0; l < h.L; ++l) {
                        const size_t ld = size_t(l) * h.d;
                        if (update_stats) {
                            const float* s_c = caches[t].s_curr.data() + ld;
                            for (uint32_t i = 0; i < h.d; ++i) mu_sum[ld + i] += s_c[i];
                        }
                        const float* s_tilde = caches[t].s_tilde.data() + ld;
                        for (uint32_t k = 0; k < h.K_max; ++k) {
                            const uint32_t idx = caches[t].active_idx[size_t(l) * h.K_max + k];
                            const size_t fb = (size_t(l) * h.K_max + k) * lo.num_blocks + idx;
                            hit_counts[fb]++;
                            if (update_stats) {
                                for (uint32_t b = 0; b < h.B; ++b) {
                                    const size_t flat_bit = (size_t(l) * h.K_max + k) * h.B + b;
                                    dot_samples[flat_bit * batch_toks + sample_col] =
                                        compass_dot(model, l, k, b, s_tilde);
                                }
                            }
                        }
                    }
                }

                std::fill(d_state.begin(), d_state.end(), 0.0f);
                const float cscale = a_core / norm_denom;
                for (int ti = int(cfg.seq_len) - 1; ti >= 0; --ti) {
                    step_loss_core += backward_step(
                        model, caches[size_t(ti)], all_logits[size_t(ti)],
                        seq[size_t(ti) + 1], cscale, d_state, grads, sc
                    );
                }
            }

            step_loss_core /= norm_denom;
            if (use_elastic) step_loss_lite /= norm_denom;

            const float gnorm = opt.clip_grads(grads, lo, cfg.grad_clip);
            const float lr = get_lr(opt_step, cfg.steps, cfg.lr, cfg.min_lr_rat);
            opt.step(model, grads, opt_step, lr, cfg.wd, cfg.beta1, cfg.beta2, cfg.adam_eps);
            model.hdr.step++;

            // Post-step EMA updates for mu and chunk-median tau
            if (update_stats) {
                const float a = (opt_step <= 20) ? std::max(cfg.stats_ema, 0.1f) : cfg.stats_ema;
                const float oma = 1.0f - a;
                for (size_t i = 0; i < model.mu.size(); ++i) {
                    const float mean_i = float(mu_sum[i] / double(batch_toks));
                    model.mu[i] = oma * model.mu[i] + a * mean_i;
                }
                const size_t mid = batch_toks / 2;
                const size_t total_bits = size_t(h.L) * h.K_max * h.B;
                for (size_t fb = 0; fb < total_bits; ++fb) {
                    const float* src = dot_samples.data() + fb * batch_toks;
                    std::copy(src, src + batch_toks, med_buf.begin());
                    std::nth_element(med_buf.begin(), med_buf.begin() + mid, med_buf.end());
                    model.tau[fb] = oma * model.tau[fb] + a * med_buf[mid];
                }
            }

            acc_loss_lite += step_loss_lite;
            acc_loss_core += step_loss_core;
            acc_gnorm += gnorm;
            acc_steps++;
            acc_tokens += uint64_t(cfg.batch) * cfg.seq_len;

            if (opt_step == 1 || opt_step % cfg.log_every == 0 || opt_step == cfg.steps) {
                const auto now = std::chrono::steady_clock::now();
                const double sec = std::max(1e-6, std::chrono::duration<double>(now - t_start).count());
                const double tps = double(acc_tokens) / sec;

                size_t active_blks = 0;
                for (uint64_t c : hit_counts) if (c > 0) active_blks++;
                const double util_pct = 100.0 * double(active_blks) / double(total_blks);
                const size_t dead_blks = total_blks - active_blks;

                probe_indices(model, data.data(), probe_len, h.K_max, curr_probe_idx);
                size_t flips = 0;
                for (size_t i = 0; i < curr_probe_idx.size(); ++i)
                    if (curr_probe_idx[i] != prev_probe_idx[i]) flips++;
                const double flip_pct = 100.0 * double(flips) / double(curr_probe_idx.size());
                prev_probe_idx.swap(curr_probe_idx);

                std::cout << std::fixed
                          << "step " << std::setw(5) << opt_step << "/" << cfg.steps
                          << " | lr=" << std::setprecision(2) << std::scientific << lr << std::fixed
                          << " | loss_core=" << std::setprecision(4) << (acc_loss_core / acc_steps);
                if (use_elastic)
                    std::cout << " lite=" << (acc_loss_lite / acc_steps);
                std::cout << " | gnorm=" << std::setprecision(2) << (acc_gnorm / acc_steps)
                          << " | util=" << std::setprecision(1) << util_pct << "% (dead=" << dead_blks << ")"
                          << " | flip=" << flip_pct << "%"
                          << " | " << std::setprecision(0) << tps << " tok/s\n";

                acc_loss_lite = 0.0; acc_loss_core = 0.0; acc_gnorm = 0.0;
                acc_steps = 0; acc_tokens = 0;
                std::fill(hit_counts.begin(), hit_counts.end(), 0);
                t_start = now;
            }

            if (cfg.save_every > 0 && opt_step % cfg.save_every == 0 && opt_step < cfg.steps) {
                model.save(cfg.out_path);
                std::cout << "  -> saved checkpoint: " << cfg.out_path
                          << " (step=" << model.hdr.step << ")\n";
            }
        }

        model.save(cfg.out_path);
        std::cout << "[Train] Done! Saved final model: " << cfg.out_path
                  << " (step=" << model.hdr.step << ")\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[Error] " << e.what() << "\n";
        return 1;
    }
}
