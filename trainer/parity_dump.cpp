#include "forward.hpp"
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    const std::string prompt = (argc > 1) ? argv[1] : "Drishi";
    const std::string model_path = "checkpoints/parity_v01.drishi";
    const std::string ref_path   = "checkpoints/parity_ref.bin";

    drishi::DrishiHeader h = drishi::default_v01_header();
    drishi::DrishiModel model;
    model.allocate(h);
    model.init_random(12122026ULL);

    // Populate non-zero mu & tau so Python offset loading gets tested too
    drishi::SplitMix64 stats_rng(987654321ULL);
    for (float& v : model.mu)  v = stats_rng.next_normal() * 0.05f;
    for (float& v : model.tau) v = stats_rng.next_normal() * 0.10f;

    model.save(model_path);
    std::cout << "[C++] Saved checkpoint: " << model_path
              << " (" << model.lo.total_bytes << " bytes)\n";

    std::ofstream out(ref_path, std::ios::binary);
    if (!out) {
        std::cerr << "Cannot write " << ref_path << "\n";
        return 1;
    }

    const char magic[4] = {'D', 'P', 'A', 'R'};
    const uint32_t seq_len = static_cast<uint32_t>(prompt.size());
    std::vector<uint32_t> modes = {std::min(2u, h.K_max), h.K_max};
    if (modes[0] == modes[1]) modes.resize(1);
    const uint32_t num_modes = static_cast<uint32_t>(modes.size());

    out.write(magic, 4);
    out.write(reinterpret_cast<const char*>(&seq_len), 4);
    out.write(reinterpret_cast<const char*>(&num_modes), 4);
    out.write(prompt.data(), std::streamsize(seq_len));

    drishi::ForwardState state;
    std::vector<float> logits;

    for (uint32_t K : modes) {
        state.reset(h.L, h.d);
        std::vector<uint32_t> all_idx(size_t(seq_len) * h.L * K);
        std::vector<float>    all_logits(size_t(seq_len) * h.vocab);
        float min_margin = std::numeric_limits<float>::infinity();

        for (uint32_t t = 0; t < seq_len; ++t) {
            uint8_t tok = static_cast<uint8_t>(prompt[t]);
            float step_margin = 0.0f;
            drishi::forward_step(
                model, tok, K, state, logits,
                all_idx.data() + size_t(t) * h.L * K,
                nullptr,
                &step_margin
            );
            if (step_margin < min_margin) min_margin = step_margin;
            std::copy(logits.begin(), logits.end(),
                      all_logits.begin() + size_t(t) * h.vocab);
        }

        out.write(reinterpret_cast<const char*>(&K), 4);
        out.write(reinterpret_cast<const char*>(all_idx.data()),
                  std::streamsize(all_idx.size() * sizeof(uint32_t)));
        out.write(reinterpret_cast<const char*>(all_logits.data()),
                  std::streamsize(all_logits.size() * sizeof(float)));
        out.write(reinterpret_cast<const char*>(&min_margin), sizeof(float));

        std::cout << "[C++] Mode K=" << K
                  << " | seq_len=" << seq_len
                  << " | min |dot-tau| margin=" << min_margin
                  << " | last logit[0]=" << all_logits[(seq_len - 1) * h.vocab] << "\n";
    }

    std::cout << "[C++] Saved parity reference: " << ref_path << "\n";
    return 0;
}
