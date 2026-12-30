#pragma once
#include <cstdint>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace drishi {

inline constexpr size_t align64(size_t n) {
    return (n + 63u) & ~size_t(63u);
}

// ============================================================
// 1. Exact 64-byte Binary Header (Single Source of Truth)
// ============================================================
struct DrishiHeader {
    char     magic[4];     // {'D', 'R', 'S', 'H'}
    uint32_t version;      // 1
    uint32_t vocab;        // 256 (byte-level)
    uint32_t d;            // 128 (even & multiple of 8)
    uint32_t L;            // 4 layers
    uint32_t B;            // 6 bits -> 64 blocks/bank
    uint32_t K_max;        // 4 compasses/layer
    uint32_t m;            // 16 neurons/block
    uint32_t dtype;        // 0 = FP32 (1 = INT8, 2 = INT4 reserved)
    uint32_t flags;        // 0
    uint64_t step;         // training step
    uint32_t reserved[4];  // 0
};
static_assert(sizeof(DrishiHeader) == 64, "DrishiHeader must be exactly 64 bytes");

inline DrishiHeader default_v01_header() {
    DrishiHeader h{};
    h.magic[0] = 'D'; h.magic[1] = 'R'; h.magic[2] = 'S'; h.magic[3] = 'H';
    h.version = 1;
    h.vocab   = 256;
    h.d       = 128;
    h.L       = 4;
    h.B       = 6;
    h.K_max   = 4;
    h.m       = 16;
    h.dtype   = 0;
    h.flags   = 0;
    h.step    = 0;
    return h;
}

// ============================================================
// 2. Byte-Offset Layout Calculator (Mirrored in Python)
// ============================================================
struct DrishiLayout {
    size_t num_blocks;
    size_t compass_row_bytes;
    size_t compass_raw_bytes;
    size_t stats_raw_bytes;
    size_t dense_raw_bytes;
    size_t block_floats;      // 2 * m * d (U[m,d] + V_T[m,d])
    size_t blocks_raw_bytes;

    size_t off_compass;
    size_t off_stats;
    size_t off_dense;
    size_t off_blocks;
    size_t total_bytes;

    static DrishiLayout from_header(const DrishiHeader& h) {
        if (h.d % 8 != 0 || h.d == 0)
            throw std::runtime_error("d must be a non-zero multiple of 8");
        if (h.B == 0 || h.B > 20)
            throw std::runtime_error("B must be in [1, 20]");

        DrishiLayout lo{};
        lo.num_blocks        = size_t(1) << h.B;
        lo.compass_row_bytes = h.d / 8;
        lo.compass_raw_bytes = size_t(h.L) * h.K_max * h.B * lo.compass_row_bytes;

        size_t stats_floats  = size_t(h.L) * h.d + size_t(h.L) * h.K_max * h.B;
        lo.stats_raw_bytes   = stats_floats * sizeof(float);

        size_t dense_floats  = size_t(h.vocab) * h.d      // emb
                             + size_t(h.L) * h.d          // w_decay
                             + size_t(h.L) * h.d          // w_gate
                             + size_t(h.L) * h.d          // b_gate
                             + size_t(h.L) * h.d          // gamma
                             + size_t(h.d)                // norm_final_w
                             + size_t(h.vocab) * h.d;     // w_head
        lo.dense_raw_bytes   = dense_floats * sizeof(float);

        lo.block_floats      = 2 * size_t(h.m) * h.d;
        lo.blocks_raw_bytes  = size_t(h.L) * h.K_max * lo.num_blocks
                             * lo.block_floats * sizeof(float);

        lo.off_compass = 64;
        lo.off_stats   = lo.off_compass + align64(lo.compass_raw_bytes);
        lo.off_dense   = lo.off_stats   + align64(lo.stats_raw_bytes);
        lo.off_blocks  = lo.off_dense   + align64(lo.dense_raw_bytes);
        lo.total_bytes = lo.off_blocks  + lo.blocks_raw_bytes;
        return lo;
    }
};

// ============================================================
// 3. Deterministic Cross-Platform PRNG (SplitMix64)
// ============================================================
struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}

    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    // Uniform (0, 1)
    double next_uniform() {
        return ((next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    }

    // Standard Normal N(0, 1) via Box-Muller
    float next_normal() {
        double u1 = next_uniform();
        double u2 = next_uniform();
        return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) *
                                  std::cos(6.28318530717958647692 * u2));
    }
};

// ============================================================
// 4. Main Drishi Model Container
// ============================================================
struct DrishiModel {
    DrishiHeader hdr{};
    DrishiLayout lo{};

    // Section 1: Frozen bit-packed Rademacher compasses (1 => +1, 0 => -1)
    std::vector<uint8_t> compass_bits;  // [L, K_max, B, d/8]

    // Section 2: Running EMA stats
    std::vector<float> mu;              // [L, d]
    std::vector<float> tau;             // [L, K_max, B]

    // Section 3: Dense learnable weights
    std::vector<float> emb;             // [vocab, d]
    std::vector<float> w_decay;         // [L, d]
    std::vector<float> w_gate;          // [L, d]
    std::vector<float> b_gate;          // [L, d]
    std::vector<float> gamma;           // [L, d]
    std::vector<float> norm_final_w;    // [d]
    std::vector<float> w_head;          // [vocab, d]

    // Section 4: Sparse Godown [L, K_max, 2^B, 2*m*d]
    // Each block stores U[m, d] followed immediately by V_T[m, d]
    std::vector<float> blocks;

    // Runtime-only precomputed RoPE step angles [d/2]
    std::vector<float> rope_cos;
    std::vector<float> rope_sin;

    void allocate(const DrishiHeader& h) {
        hdr = h;
        lo  = DrishiLayout::from_header(h);

        compass_bits.assign(lo.compass_raw_bytes, 0);
        mu.assign(size_t(h.L) * h.d, 0.0f);
        tau.assign(size_t(h.L) * h.K_max * h.B, 0.0f);

        emb.assign(size_t(h.vocab) * h.d, 0.0f);
        w_decay.assign(size_t(h.L) * h.d, 0.0f);
        w_gate.assign(size_t(h.L) * h.d, 0.0f);
        b_gate.assign(size_t(h.L) * h.d, 0.0f);
        gamma.assign(size_t(h.L) * h.d, 0.1f);  // Anti-thrashing init
        norm_final_w.assign(h.d, 1.0f);
        w_head.assign(size_t(h.vocab) * h.d, 0.0f);

        blocks.assign(lo.blocks_raw_bytes / sizeof(float), 0.0f);
        init_rope_tables();
    }

    void init_rope_tables() {
        size_t half = hdr.d / 2;
        rope_cos.resize(half);
        rope_sin.resize(half);
        for (size_t p = 0; p < half; ++p) {
            double theta = std::pow(10000.0, -2.0 * double(p) / double(hdr.d));
            rope_cos[p] = static_cast<float>(std::cos(theta));
            rope_sin[p] = static_cast<float>(std::sin(theta));
        }
    }

    // Index helpers
    const uint8_t* compass_row(uint32_t l, uint32_t k, uint32_t b) const {
        size_t idx = ((size_t(l) * hdr.K_max + k) * hdr.B + b) * lo.compass_row_bytes;
        return compass_bits.data() + idx;
    }

    float* block_U(uint32_t l, uint32_t k, uint32_t blk) {
        size_t idx = ((size_t(l) * hdr.K_max + k) * lo.num_blocks + blk) * lo.block_floats;
        return blocks.data() + idx;
    }
    const float* block_U(uint32_t l, uint32_t k, uint32_t blk) const {
        size_t idx = ((size_t(l) * hdr.K_max + k) * lo.num_blocks + blk) * lo.block_floats;
        return blocks.data() + idx;
    }

    float* block_VT(uint32_t l, uint32_t k, uint32_t blk) {
        return block_U(l, k, blk) + size_t(hdr.m) * hdr.d;
    }
    const float* block_VT(uint32_t l, uint32_t k, uint32_t blk) const {
        return block_U(l, k, blk) + size_t(hdr.m) * hdr.d;
    }

    // Initialize weights + QR/Gram-Schmidt orthogonalized Rademacher compasses
    void init_random(uint64_t seed = 12122026ULL) {
        SplitMix64 rng(seed);
        const float std_emb = 1.0f / std::sqrt(float(hdr.d));
        const float std_u   = std::sqrt(2.0f / float(hdr.d));
        const float std_v   = 1.0f / std::sqrt(float(hdr.m * hdr.K_max));

        for (float& v : emb)    v = rng.next_normal() * std_emb;
        for (float& v : w_head) v = rng.next_normal() * std_emb;

        // Multi-timescale decay init: spans lambda ~ 0.12 to 0.98
        for (uint32_t l = 0; l < hdr.L; ++l) {
            for (uint32_t i = 0; i < hdr.d; ++i) {
                float frac = float(i) / float(hdr.d - 1);
                w_decay[size_t(l) * hdr.d + i] = -2.0f + 6.0f * frac;
                w_gate[size_t(l) * hdr.d + i]  = 0.0f;
                b_gate[size_t(l) * hdr.d + i]  = 1.0f;  // sigmoid(1) ~ 0.73 open gate
                gamma[size_t(l) * hdr.d + i]   = 0.1f;
            }
        }

        // Sparse blocks init
        size_t md = size_t(hdr.m) * hdr.d;
        size_t total_blks = size_t(hdr.L) * hdr.K_max * lo.num_blocks;
        for (size_t b = 0; b < total_blks; ++b) {
            float* U  = blocks.data() + b * lo.block_floats;
            float* VT = U + md;
            for (size_t i = 0; i < md; ++i) U[i]  = rng.next_normal() * std_u;
            for (size_t i = 0; i < md; ++i) VT[i] = rng.next_normal() * std_v;
        }

        // Orthogonalized SimHash Compasses (Modified Gram-Schmidt -> Sign Pack)
        std::vector<double> basis(size_t(hdr.B) * hdr.d);
        for (uint32_t l = 0; l < hdr.L; ++l) {
            for (uint32_t k = 0; k < hdr.K_max; ++k) {
                for (uint32_t b = 0; b < hdr.B; ++b) {
                    double* row = basis.data() + size_t(b) * hdr.d;
                    for (uint32_t j = 0; j < hdr.d; ++j)
                        row[j] = double(rng.next_normal());

                    // Orthogonalize against previous rows in this compass
                    for (uint32_t prev = 0; prev < b; ++prev) {
                        const double* prow = basis.data() + size_t(prev) * hdr.d;
                        double dot = 0.0;
                        for (uint32_t j = 0; j < hdr.d; ++j) dot += row[j] * prow[j];
                        for (uint32_t j = 0; j < hdr.d; ++j) row[j] -= dot * prow[j];
                    }
                    double norm = 0.0;
                    for (uint32_t j = 0; j < hdr.d; ++j) norm += row[j] * row[j];
                    norm = std::sqrt(norm + 1e-12);
                    for (uint32_t j = 0; j < hdr.d; ++j) row[j] /= norm;

                    // Bit-pack sign bits: bit=1 => +1, bit=0 => -1
                    size_t row_off = ((size_t(l) * hdr.K_max + k) * hdr.B + b)
                                   * lo.compass_row_bytes;
                    for (uint32_t byte_i = 0; byte_i < lo.compass_row_bytes; ++byte_i) {
                        uint8_t packed = 0;
                        for (uint32_t bit = 0; bit < 8; ++bit) {
                            if (row[byte_i * 8 + bit] >= 0.0)
                                packed |= uint8_t(1u << bit);
                        }
                        compass_bits[row_off + byte_i] = packed;
                    }
                }
            }
        }
    }

    // ========================================================
    // 5. Binary .drishi Save / Load (64-byte aligned)
    // ========================================================
    static void write_pad(std::ofstream& out, size_t raw_bytes) {
        size_t pad = align64(raw_bytes) - raw_bytes;
        if (pad > 0) {
            char zeros[64] = {};
            out.write(zeros, std::streamsize(pad));
        }
    }

    void save(const std::string& path) const {
        std::ofstream out(path, std::ios::binary);
        if (!out) throw std::runtime_error("Cannot open for writing: " + path);

        // 0. Header
        out.write(reinterpret_cast<const char*>(&hdr), sizeof(DrishiHeader));

        // 1. Compasses
        out.write(reinterpret_cast<const char*>(compass_bits.data()),
                  std::streamsize(lo.compass_raw_bytes));
        write_pad(out, lo.compass_raw_bytes);

        // 2. Running stats
        out.write(reinterpret_cast<const char*>(mu.data()),
                  std::streamsize(mu.size() * sizeof(float)));
        out.write(reinterpret_cast<const char*>(tau.data()),
                  std::streamsize(tau.size() * sizeof(float)));
        write_pad(out, lo.stats_raw_bytes);

        // 3. Dense params
        auto write_vec = [&](const std::vector<float>& v) {
            out.write(reinterpret_cast<const char*>(v.data()),
                      std::streamsize(v.size() * sizeof(float)));
        };
        write_vec(emb);
        write_vec(w_decay);
        write_vec(w_gate);
        write_vec(b_gate);
        write_vec(gamma);
        write_vec(norm_final_w);
        write_vec(w_head);
        write_pad(out, lo.dense_raw_bytes);

        // 4. Sparse blocks
        write_vec(blocks);
        if (!out) throw std::runtime_error("Write failed for: " + path);
    }

    void load(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("Cannot open for reading: " + path);

        DrishiHeader h{};
        in.read(reinterpret_cast<char*>(&h), sizeof(DrishiHeader));
        if (std::memcmp(h.magic, "DRSH", 4) != 0 || h.version != 1 || h.dtype != 0)
            throw std::runtime_error("Invalid or unsupported .drishi file");

        allocate(h);

        in.seekg(std::streamoff(lo.off_compass));
        in.read(reinterpret_cast<char*>(compass_bits.data()),
                std::streamsize(lo.compass_raw_bytes));

        in.seekg(std::streamoff(lo.off_stats));
        in.read(reinterpret_cast<char*>(mu.data()),
                std::streamsize(mu.size() * sizeof(float)));
        in.read(reinterpret_cast<char*>(tau.data()),
                std::streamsize(tau.size() * sizeof(float)));

        in.seekg(std::streamoff(lo.off_dense));
        auto read_vec = [&](std::vector<float>& v) {
            in.read(reinterpret_cast<char*>(v.data()),
                    std::streamsize(v.size() * sizeof(float)));
        };
        read_vec(emb);
        read_vec(w_decay);
        read_vec(w_gate);
        read_vec(b_gate);
        read_vec(gamma);
        read_vec(norm_final_w);
        read_vec(w_head);

        in.seekg(std::streamoff(lo.off_blocks));
        read_vec(blocks);
        if (!in) throw std::runtime_error("Read failed / truncated file: " + path);
    }
};

} // namespace drishi
