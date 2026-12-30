// drishi_v4.cpp — Zero-dependency single-file C++20 ARM64 NEON mmap runner for Drishi v0.6 シ
// Supports DRSH v5 (128B header, per-row INT8 heads, tokenizer hash) and read-only legacy DRSH v4 (64B header).
// Build (zero warnings):
//   clang++ -O3 -std=c++20 -march=armv8.2-a+dotprod+fp16 -Wall -Wextra -Werror -Wno-unused-parameter -pthread drishi_v4.cpp -o drishi_v4

#include <arm_neon.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace drishi4 {

static constexpr float kRmsEps = 1e-6f;
static constexpr uint16_t kFlagWoInt8 = 1u << 0;
static constexpr uint16_t kFlagAttnInt8 = 1u << 3;
static constexpr uint32_t kVersionV4 = 4;
static constexpr uint32_t kVersionV5 = 5;
static constexpr uint16_t kHeadInt4Gs = 0;
static constexpr uint16_t kHeadInt8Row = 1;
static constexpr uint16_t kKvFp32 = 0;
static constexpr uint16_t kKvFp16 = 1;
static constexpr uint32_t kMaxLastN = 4096;

inline constexpr size_t align64(size_t n) { return (n + 63u) & ~size_t(63u); }

static std::string format_hex64(uint64_t v) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
    return std::string(buf);
}

static bool parse_hex64(const std::string& s, uint64_t& out) {
    if (s.empty() || s.size() > 16) return false;
    uint64_t val = 0;
    for (unsigned char ch : s) {
        val <<= 4;
        if (ch >= '0' && ch <= '9') val |= uint64_t(ch - '0');
        else if (ch >= 'a' && ch <= 'f') val |= uint64_t(10 + ch - 'a');
        else if (ch >= 'A' && ch <= 'F') val |= uint64_t(10 + ch - 'A');
        else return false;
    }
    out = val;
    return true;
}

template <typename T>
struct AlignedBuf {
    T* ptr = nullptr;
    size_t len = 0;

    AlignedBuf() = default;
    explicit AlignedBuf(size_t n) { alloc(n); }
    ~AlignedBuf() { std::free(ptr); }

    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    AlignedBuf(AlignedBuf&& o) noexcept : ptr(o.ptr), len(o.len) {
        o.ptr = nullptr;
        o.len = 0;
    }
    AlignedBuf& operator=(AlignedBuf&& o) noexcept {
        if (this != &o) {
            std::free(ptr);
            ptr = o.ptr;
            len = o.len;
            o.ptr = nullptr;
            o.len = 0;
        }
        return *this;
    }

    void alloc(size_t n) {
        std::free(ptr);
        ptr = nullptr;
        len = n;
        if (n == 0) return;
        size_t bytes = align64(n * sizeof(T));
        void* p = nullptr;
        if (posix_memalign(&p, 64, bytes) != 0 || !p) {
            std::fprintf(stderr, "Fatal: aligned allocation failed (%zu bytes)\n", bytes);
            std::exit(1);
        }
        ptr = static_cast<T*>(p);
        std::memset(ptr, 0, bytes);
    }

    void zero() {
        if (ptr && len) std::memset(ptr, 0, len * sizeof(T));
    }

    T& operator[](size_t i) { return ptr[i]; }
    const T& operator[](size_t i) const { return ptr[i]; }
    T* data() { return ptr; }
    const T* data() const { return ptr; }
    size_t size() const { return len; }
};

// ============================================================================
// 1. DRSH v5 (128B) & Legacy DRSH v4 (64B) Header & Layout
// ============================================================================
#pragma pack(push, 1)
struct HeaderBase {
    char magic[4];
    uint32_t version;
    uint32_t vocab;
    uint32_t d;
    uint32_t L;
    uint32_t B;
    uint32_t K_max;
    uint32_t m;
    uint32_t d_lite;
    uint16_t n_q;
    uint16_t n_kv;
    uint16_t window;
    uint16_t attn_mask;
    uint16_t n_clusters;
    uint16_t hot_k;
    uint16_t group_size;
    uint16_t flags;
    uint16_t eos_id;
    uint16_t pad_id;
    uint64_t step;
};

struct HeaderV5Ext {
    uint64_t tok_sha256_prefix;
    uint16_t head_full_dtype;
    uint16_t head_lite_dtype;
    uint32_t reserved_u32;
    uint32_t attn_window_slot0;
    uint32_t attn_window_slot1;
    uint16_t kv_dtype;
    uint8_t reserved_tail[38];
};
#pragma pack(pop)
static_assert(sizeof(HeaderBase) == 64, "DRSH base header must be 64 bytes");
static_assert(sizeof(HeaderV5Ext) == 64, "DRSH v5 extension header must be 64 bytes");

struct Header : public HeaderBase {
    uint64_t tok_sha256_prefix = 0;
    uint16_t head_full_dtype = kHeadInt4Gs;
    uint16_t head_lite_dtype = kHeadInt4Gs;
    uint32_t attn_window_slot0 = 0;
    uint32_t attn_window_slot1 = 0;
    uint16_t kv_dtype = kKvFp32;

    size_t header_bytes() const { return (version == kVersionV5) ? 128 : 64; }
    bool head_full_is_int8() const { return head_full_dtype == kHeadInt8Row; }
    bool head_lite_is_int8() const { return head_lite_dtype == kHeadInt8Row; }
    bool kv_is_fp16() const { return kv_dtype == kKvFp16; }
    uint32_t attn_window_for_slot(uint32_t slot) const {
        if (slot == 0 && attn_window_slot0 > 0) return attn_window_slot0;
        if (slot == 1 && attn_window_slot1 > 0) return attn_window_slot1;
        return uint32_t(window);
    }
};

struct Layout {
    uint32_t num_blocks = 0;
    uint32_t n_attn = 0;
    uint32_t head_dim = 0;
    uint32_t kv_dim = 0;
    bool wo_is_int8 = false;
    bool attn_is_int8 = false;

    size_t compass_row_bytes = 0;
    size_t compass_raw_bytes = 0;
    size_t stats_raw_bytes = 0;
    size_t dense_raw_bytes = 0;
    size_t tables_raw_bytes = 0;
    size_t heads_raw_bytes = 0;
    size_t attn_layer_bytes = 0;
    size_t attn_raw_bytes = 0;
    size_t half_block_packed = 0;
    size_t half_block_scales = 0;
    size_t block_bytes = 0;
    size_t blocks_raw_bytes = 0;

    size_t off_compass = 0;
    size_t off_stats = 0;
    size_t off_dense = 0;
    size_t off_tables = 0;
    size_t off_heads = 0;
    size_t off_attn = 0;
    size_t off_blocks = 0;
    size_t total_bytes = 0;

    static void q4_sz(size_t rows, size_t cols, size_t gs, size_t& p, size_t& s) {
        p = rows * (cols / 2);
        s = rows * (cols / gs) * 2;
    }

    static void q8_row_sz(size_t rows, size_t cols, size_t& q, size_t& s) {
        q = rows * cols;
        s = rows * 2;
    }

    static Layout from_header(const Header& h) {
        Layout lo{};
        lo.num_blocks = 1u << h.B;
        lo.head_dim = h.d / h.n_q;
        lo.kv_dim = h.n_kv * lo.head_dim;
        lo.attn_is_int8 = (h.flags & kFlagAttnInt8) != 0;
        lo.wo_is_int8 = (h.flags & (kFlagWoInt8 | kFlagAttnInt8)) != 0;
        lo.n_attn = 0;
        for (uint32_t l = 0; l < h.L; ++l) {
            if ((h.attn_mask >> l) & 1u) ++lo.n_attn;
        }
        size_t gs = h.group_size;

        lo.compass_row_bytes = h.d / 8;
        lo.compass_raw_bytes = size_t(h.L) * h.K_max * h.B * lo.compass_row_bytes;
        lo.stats_raw_bytes = (size_t(h.L) * h.d + size_t(h.L) * h.K_max * h.B) * 4;

        size_t dense_elems = size_t(h.L) * (h.d / 2)
                           + size_t(h.L) * h.d * 3
                           + size_t(lo.n_attn) * h.d * 2
                           + size_t(lo.n_attn) * lo.head_dim * 2
                           + h.d;
        lo.dense_raw_bytes = dense_elems * 2;
        lo.tables_raw_bytes = 2 * (size_t(h.vocab) * 4 + size_t(h.n_clusters + 1) * 4);

        size_t p, s;
        size_t hb = 0;
        if (h.head_full_is_int8()) { q8_row_sz(h.vocab, h.d, p, s); hb += p + s; }
        else { q4_sz(h.vocab, h.d, gs, p, s); hb += p + s; }
        q4_sz(h.n_clusters, h.d, gs, p, s); hb += p + s;
        if (h.head_lite_is_int8()) { q8_row_sz(h.vocab, h.d_lite, p, s); hb += p + s; }
        else { q4_sz(h.vocab, h.d_lite, gs, p, s); hb += p + s; }
        q4_sz(h.n_clusters, h.d_lite, gs, p, s); hb += p + s;
        q4_sz(h.d_lite, h.d, gs, p, s); hb += p + s;
        lo.heads_raw_bytes = hb;

        size_t ab = 0;
        if (lo.attn_is_int8) {
            q8_row_sz(h.d, h.d, p, s); ab += p + s;
            q8_row_sz(lo.kv_dim, h.d, p, s); ab += p + s;
            q8_row_sz(lo.kv_dim, h.d, p, s); ab += p + s;
            q8_row_sz(h.d, h.d, p, s); ab += p + s;
        } else {
            q4_sz(h.d, h.d, gs, p, s); ab += p + s;
            q4_sz(lo.kv_dim, h.d, gs, p, s); ab += p + s;
            q4_sz(lo.kv_dim, h.d, gs, p, s); ab += p + s;
            if (lo.wo_is_int8) { q8_row_sz(h.d, h.d, p, s); ab += p + s; }
            else { q4_sz(h.d, h.d, gs, p, s); ab += p + s; }
        }
        lo.attn_layer_bytes = ab;
        lo.attn_raw_bytes = size_t(lo.n_attn) * ab;

        q4_sz(h.m, h.d, gs, lo.half_block_packed, lo.half_block_scales);
        lo.block_bytes = 2 * (lo.half_block_packed + lo.half_block_scales);
        lo.blocks_raw_bytes = size_t(h.L) * h.K_max * lo.num_blocks * lo.block_bytes;

        lo.off_compass = h.header_bytes();
        lo.off_stats = lo.off_compass + align64(lo.compass_raw_bytes);
        lo.off_dense = lo.off_stats + align64(lo.stats_raw_bytes);
        lo.off_tables = lo.off_dense + align64(lo.dense_raw_bytes);
        lo.off_heads = lo.off_tables + align64(lo.tables_raw_bytes);
        lo.off_attn = lo.off_heads + align64(lo.heads_raw_bytes);
        lo.off_blocks = lo.off_attn + align64(lo.attn_raw_bytes);
        lo.total_bytes = lo.off_blocks + lo.blocks_raw_bytes;
        return lo;
    }
};

// ============================================================================
// 2. Fast FP16 <-> FP32 & ARM64 NEON Kernels
// ============================================================================
inline float fp16_to_f32(uint16_t h) {
    _Float16 f;
    std::memcpy(&f, &h, 2);
    return static_cast<float>(f);
}

inline float fast_sigmoid(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + std::exp(-x));
    float e = std::exp(x);
    return e / (1.0f + e);
}

inline float fast_silu(float x) { return x * fast_sigmoid(x); }

alignas(64) static uint32_t g_nibble_mask[16][4];
static void init_compass_lut() {
    for (uint32_t n = 0; n < 16; ++n) {
        g_nibble_mask[n][0] = (n & 1u) ? 0xFFFFFFFFu : 0u;
        g_nibble_mask[n][1] = (n & 2u) ? 0xFFFFFFFFu : 0u;
        g_nibble_mask[n][2] = (n & 4u) ? 0xFFFFFFFFu : 0u;
        g_nibble_mask[n][3] = (n & 8u) ? 0xFFFFFFFFu : 0u;
    }
}

inline float compass_dot_neon(const uint8_t* packed_bits, const float* x, const float* neg_x, uint32_t d) {
    const uint32_t nbytes = d / 8;
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (uint32_t bi = 0; bi < nbytes; ++bi) {
        uint8_t b = packed_bits[bi];
        const size_t off = size_t(bi) * 8;
        uint32x4_t m0 = vld1q_u32(g_nibble_mask[b & 0x0Fu]);
        uint32x4_t m1 = vld1q_u32(g_nibble_mask[b >> 4]);
        acc0 = vaddq_f32(acc0, vbslq_f32(m0, vld1q_f32(x + off), vld1q_f32(neg_x + off)));
        acc1 = vaddq_f32(acc1, vbslq_f32(m1, vld1q_f32(x + off + 4), vld1q_f32(neg_x + off + 4)));
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
}

inline float dot_q4_f32_row(
    const uint8_t* packed,
    const uint16_t* scales_fp16,
    const float* x,
    uint32_t cols,
    uint32_t gs
) {
    const uint32_t n_groups = cols / gs;
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    const int8x16_t c8 = vdupq_n_s8(8);
    float total = 0.0f;

    for (uint32_t g = 0; g < n_groups; ++g) {
        const uint8_t* pg = packed + size_t(g) * (gs / 2);
        const float* xg = x + size_t(g) * gs;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f);

        for (uint32_t j = 0; j < gs; j += 32) {
            uint8x16_t raw = vld1q_u8(pg + j / 2);
            int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask0f)), c8);
            int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), c8);
            int8x16x2_t z = vzipq_s8(lo, hi);

            int16x8_t s0 = vmovl_s8(vget_low_s8(z.val[0]));
            int16x8_t s1 = vmovl_s8(vget_high_s8(z.val[0]));
            int16x8_t s2 = vmovl_s8(vget_low_s8(z.val[1]));
            int16x8_t s3 = vmovl_s8(vget_high_s8(z.val[1]));

            a0 = vfmaq_f32(a0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),  vld1q_f32(xg + j + 0));
            a1 = vfmaq_f32(a1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vld1q_f32(xg + j + 4));
            a2 = vfmaq_f32(a2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),  vld1q_f32(xg + j + 8));
            a3 = vfmaq_f32(a3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vld1q_f32(xg + j + 12));
            a0 = vfmaq_f32(a0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))),  vld1q_f32(xg + j + 16));
            a1 = vfmaq_f32(a1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))), vld1q_f32(xg + j + 20));
            a2 = vfmaq_f32(a2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))),  vld1q_f32(xg + j + 24));
            a3 = vfmaq_f32(a3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))), vld1q_f32(xg + j + 28));
        }

        float32x4_t sum = vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3));
        total += vaddvq_f32(sum) * fp16_to_f32(scales_fp16[g]);
    }
    return total;
}

inline void axpy_q4_f32_row(
    const uint8_t* packed,
    const uint16_t* scales_fp16,
    float coeff,
    float* acc,
    uint32_t cols,
    uint32_t gs
) {
    const uint32_t n_groups = cols / gs;
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    const int8x16_t c8 = vdupq_n_s8(8);

    for (uint32_t g = 0; g < n_groups; ++g) {
        const float cs = coeff * fp16_to_f32(scales_fp16[g]);
        const uint8_t* pg = packed + size_t(g) * (gs / 2);
        float* ag = acc + size_t(g) * gs;

        for (uint32_t j = 0; j < gs; j += 32) {
            uint8x16_t raw = vld1q_u8(pg + j / 2);
            int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask0f)), c8);
            int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), c8);
            int8x16x2_t z = vzipq_s8(lo, hi);

            int16x8_t s0 = vmovl_s8(vget_low_s8(z.val[0]));
            int16x8_t s1 = vmovl_s8(vget_high_s8(z.val[0]));
            int16x8_t s2 = vmovl_s8(vget_low_s8(z.val[1]));
            int16x8_t s3 = vmovl_s8(vget_high_s8(z.val[1]));

            vst1q_f32(ag + j + 0,  vfmaq_n_f32(vld1q_f32(ag + j + 0),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),  cs));
            vst1q_f32(ag + j + 4,  vfmaq_n_f32(vld1q_f32(ag + j + 4),  vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), cs));
            vst1q_f32(ag + j + 8,  vfmaq_n_f32(vld1q_f32(ag + j + 8),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),  cs));
            vst1q_f32(ag + j + 12, vfmaq_n_f32(vld1q_f32(ag + j + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), cs));
            vst1q_f32(ag + j + 16, vfmaq_n_f32(vld1q_f32(ag + j + 16), vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))),  cs));
            vst1q_f32(ag + j + 20, vfmaq_n_f32(vld1q_f32(ag + j + 20), vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))), cs));
            vst1q_f32(ag + j + 24, vfmaq_n_f32(vld1q_f32(ag + j + 24), vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))),  cs));
            vst1q_f32(ag + j + 28, vfmaq_n_f32(vld1q_f32(ag + j + 28), vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))), cs));
        }
    }
}

// Pre-deinterleaved even/odd INT8 activation buffer for shuffle-free INT4 x Q8 vdotq_s32
struct QuantAct {
    AlignedBuf<int8_t> even;
    AlignedBuf<int8_t> odd;
    AlignedBuf<float> scales;

    void alloc(uint32_t max_cols, uint32_t gs) {
        even.alloc(max_cols / 2);
        odd.alloc(max_cols / 2);
        scales.alloc(max_cols / gs);
    }

    void quantize(const float* x, uint32_t cols, uint32_t gs) {
        const uint32_t ng = cols / gs;
        for (uint32_t g = 0; g < ng; ++g) {
            const float* xg = x + size_t(g) * gs;
            float amax = 0.0f;
            for (uint32_t j = 0; j < gs; ++j) amax = std::max(amax, std::fabs(xg[j]));
            float s = amax / 127.0f;
            scales[g] = s;
            float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
            int8_t* ev = even.data() + size_t(g) * (gs / 2);
            int8_t* od = odd.data() + size_t(g) * (gs / 2);
            for (uint32_t j = 0; j < gs / 2; ++j) {
                int qe = int(std::lrintf(xg[2 * j] * inv));
                int qo = int(std::lrintf(xg[2 * j + 1] * inv));
                ev[j] = static_cast<int8_t>(std::clamp(qe, -127, 127));
                od[j] = static_cast<int8_t>(std::clamp(qo, -127, 127));
            }
        }
    }
};

// Contiguous per-row INT8 activation buffer for zero-unpack INT8 x Q8 vdotq_s32
struct QuantActRow {
    AlignedBuf<int8_t> q;
    float scale = 0.0f;

    void alloc(uint32_t max_cols) { q.alloc(max_cols); }

    void quantize(const float* x, uint32_t cols) {
        float amax = 0.0f;
        for (uint32_t j = 0; j < cols; ++j) amax = std::max(amax, std::fabs(x[j]));
        scale = amax / 127.0f;
        float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        for (uint32_t j = 0; j < cols; ++j) {
            int qi = int(std::lrintf(x[j] * inv));
            q[j] = static_cast<int8_t>(std::clamp(qi, -127, 127));
        }
    }
};

inline float dot_q4_q8_row(
    const uint8_t* packed,
    const uint16_t* scales_fp16,
    const QuantAct& qx,
    uint32_t cols,
    uint32_t gs
) {
    const uint32_t n_groups = cols / gs;
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    const int8x16_t c8 = vdupq_n_s8(8);
    float total = 0.0f;

    for (uint32_t g = 0; g < n_groups; ++g) {
        const uint8_t* pg = packed + size_t(g) * (gs / 2);
        const int8_t* ev = qx.even.data() + size_t(g) * (gs / 2);
        const int8_t* od = qx.odd.data() + size_t(g) * (gs / 2);
        int32x4_t acc = vdupq_n_s32(0);

        for (uint32_t j = 0; j < gs / 2; j += 16) {
            uint8x16_t raw = vld1q_u8(pg + j);
            int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask0f)), c8);
            int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), c8);
            acc = vdotq_s32(acc, lo, vld1q_s8(ev + j));
            acc = vdotq_s32(acc, hi, vld1q_s8(od + j));
        }
        total += static_cast<float>(vaddvq_s32(acc)) * (fp16_to_f32(scales_fp16[g]) * qx.scales[g]);
    }
    return total;
}

// Pure sequential INT8 x INT8 hardware dotprod (zero nibble unpacking, 1 FP16 scale per row!)
inline float dot_q8_q8_row(
    const int8_t* wq,
    uint16_t w_scale_fp16,
    const QuantActRow& qx,
    uint32_t cols
) {
    int32x4_t a0 = vdupq_n_s32(0);
    int32x4_t a1 = vdupq_n_s32(0);
    uint32_t j = 0;
    for (; j + 32 <= cols; j += 32) {
        a0 = vdotq_s32(a0, vld1q_s8(wq + j),      vld1q_s8(qx.q.data() + j));
        a1 = vdotq_s32(a1, vld1q_s8(wq + j + 16), vld1q_s8(qx.q.data() + j + 16));
    }
    for (; j + 16 <= cols; j += 16) {
        a0 = vdotq_s32(a0, vld1q_s8(wq + j), vld1q_s8(qx.q.data() + j));
    }
    return static_cast<float>(vaddvq_s32(vaddq_s32(a0, a1))) * (fp16_to_f32(w_scale_fp16) * qx.scale);
}

inline void dequant_q4_row(const uint8_t* packed, const uint16_t* scales_fp16, float* out, uint32_t cols, uint32_t gs) {
    const uint32_t n_groups = cols / gs;
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    const int8x16_t c8 = vdupq_n_s8(8);
    for (uint32_t g = 0; g < n_groups; ++g) {
        const float sc = fp16_to_f32(scales_fp16[g]);
        const uint8_t* pg = packed + size_t(g) * (gs / 2);
        float* og = out + size_t(g) * gs;
        for (uint32_t j = 0; j < gs; j += 32) {
            uint8x16_t raw = vld1q_u8(pg + j / 2);
            int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask0f)), c8);
            int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), c8);
            int8x16x2_t z = vzipq_s8(lo, hi);
            int16x8_t s0 = vmovl_s8(vget_low_s8(z.val[0]));
            int16x8_t s1 = vmovl_s8(vget_high_s8(z.val[0]));
            int16x8_t s2 = vmovl_s8(vget_low_s8(z.val[1]));
            int16x8_t s3 = vmovl_s8(vget_high_s8(z.val[1]));
            vst1q_f32(og + j + 0,  vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),  sc));
            vst1q_f32(og + j + 4,  vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), sc));
            vst1q_f32(og + j + 8,  vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),  sc));
            vst1q_f32(og + j + 12, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), sc));
            vst1q_f32(og + j + 16, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))),  sc));
            vst1q_f32(og + j + 20, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))), sc));
            vst1q_f32(og + j + 24, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))),  sc));
            vst1q_f32(og + j + 28, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))), sc));
        }
    }
}

inline void dequant_q8_row(const int8_t* q, uint16_t scale_fp16, float* out, uint32_t cols) {
    const float sc = fp16_to_f32(scale_fp16);
    for (uint32_t j = 0; j < cols; j += 16) {
        int8x16_t v = vld1q_s8(q + j);
        int16x8_t lo = vmovl_s8(vget_low_s8(v));
        int16x8_t hi = vmovl_s8(vget_high_s8(v));
        vst1q_f32(out + j + 0,  vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))),  sc));
        vst1q_f32(out + j + 4,  vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), sc));
        vst1q_f32(out + j + 8,  vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))),  sc));
        vst1q_f32(out + j + 12, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), sc));
    }
}

inline float dot_q8_rowwise_f32(const int8_t* q, uint16_t scale_fp16, const float* x, uint32_t cols) {
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    for (uint32_t j = 0; j < cols; j += 16) {
        int8x16_t v = vld1q_s8(q + j);
        int16x8_t lo = vmovl_s8(vget_low_s8(v));
        int16x8_t hi = vmovl_s8(vget_high_s8(v));
        a0 = vfmaq_f32(a0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))),  vld1q_f32(x + j));
        a1 = vfmaq_f32(a1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), vld1q_f32(x + j + 4));
        a0 = vfmaq_f32(a0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))),  vld1q_f32(x + j + 8));
        a1 = vfmaq_f32(a1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), vld1q_f32(x + j + 12));
    }
    return vaddvq_f32(vaddq_f32(a0, a1)) * fp16_to_f32(scale_fp16);
}

inline float dot_f32(const float* a, const float* b, uint32_t n) {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float s = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

// FP16 KV storage with FP32 NEON accumulation (2x smaller KV cache, zero FP16 dot overflow)
inline float dot_f32_f16(const float* q, const float16_t* k, uint32_t n) {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t k0 = vcvt_f32_f16(vld1_f16(k + i));
        float32x4_t k1 = vcvt_f32_f16(vld1_f16(k + i + 4));
        acc0 = vfmaq_f32(acc0, vld1q_f32(q + i), k0);
        acc1 = vfmaq_f32(acc1, vld1q_f32(q + i + 4), k1);
    }
    float s = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) s += q[i] * float(k[i]);
    return s;
}

inline void store_f16_from_f32(float16_t* dst, const float* src, uint32_t n) {
    uint32_t i = 0;
    for (; i + 4 <= n; i += 4) vst1_f16(dst + i, vcvt_f16_f32(vld1q_f32(src + i)));
    for (; i < n; ++i) dst[i] = static_cast<float16_t>(src[i]);
}

inline void axpy_f32_f32(float* op, float pr, const float* v, uint32_t n) {
    uint32_t j = 0;
    for (; j + 8 <= n; j += 8) {
        vst1q_f32(op + j,     vfmaq_n_f32(vld1q_f32(op + j),     vld1q_f32(v + j),     pr));
        vst1q_f32(op + j + 4, vfmaq_n_f32(vld1q_f32(op + j + 4), vld1q_f32(v + j + 4), pr));
    }
    for (; j < n; ++j) op[j] += pr * v[j];
}

inline void axpy_f32_f16(float* op, float pr, const float16_t* v, uint32_t n) {
    uint32_t j = 0;
    for (; j + 8 <= n; j += 8) {
        float32x4_t v0 = vcvt_f32_f16(vld1_f16(v + j));
        float32x4_t v1 = vcvt_f32_f16(vld1_f16(v + j + 4));
        vst1q_f32(op + j,     vfmaq_n_f32(vld1q_f32(op + j),     v0, pr));
        vst1q_f32(op + j + 4, vfmaq_n_f32(vld1q_f32(op + j + 4), v1, pr));
    }
    for (; j < n; ++j) op[j] += pr * float(v[j]);
}

inline void weightless_rmsnorm(const float* x, float* out, uint32_t n) {
    float ss = dot_f32(x, x, n);
    float inv = 1.0f / std::sqrt(ss / float(n) + kRmsEps);
    uint32_t i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(out + i, vmulq_n_f32(vld1q_f32(x + i), inv));
    for (; i < n; ++i) out[i] = x[i] * inv;
}

inline void weighted_rmsnorm(const float* x, const float* w, float* out, uint32_t n) {
    float ss = dot_f32(x, x, n);
    float inv = 1.0f / std::sqrt(ss / float(n) + kRmsEps);
    uint32_t i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(out + i, vmulq_f32(vmulq_n_f32(vld1q_f32(x + i), inv), vld1q_f32(w + i)));
    }
    for (; i < n; ++i) out[i] = (x[i] * inv) * w[i];
}

// ============================================================================
// 3. Persistent Worker Pool
// ============================================================================
using TaskFn = void (*)(void* ctx, int tid, int nthreads);

struct ThreadPool {
    int nthreads = 1;
    std::vector<pthread_t> threads;
    std::atomic<uint64_t> gen{0};
    std::atomic<int> done{0};
    std::atomic<bool> stop{false};
    TaskFn cur_fn = nullptr;
    void* cur_ctx = nullptr;

    struct WorkerArg { ThreadPool* pool; int tid; };
    std::vector<WorkerArg> wargs;

    static void* worker_main(void* arg) {
        auto* wa = static_cast<WorkerArg*>(arg);
        ThreadPool* p = wa->pool;
        uint64_t seen = 0;
        while (true) {
            uint64_t g;
            int spins = 0;
            while ((g = p->gen.load(std::memory_order_acquire)) == seen) {
                if (p->stop.load(std::memory_order_relaxed)) return nullptr;
                if (++spins > 2000) sched_yield();
            }
            seen = g;
            if (p->stop.load(std::memory_order_relaxed)) return nullptr;
            p->cur_fn(p->cur_ctx, wa->tid, p->nthreads);
            p->done.fetch_add(1, std::memory_order_release);
        }
    }

    void init(int nt) {
        shutdown();
        nthreads = std::max(1, nt);
        stop.store(false);
        gen.store(0);
        if (nthreads == 1) return;
        threads.resize(nthreads - 1);
        wargs.resize(nthreads - 1);
        for (int t = 1; t < nthreads; ++t) {
            wargs[t - 1] = {this, t};
            pthread_create(&threads[t - 1], nullptr, worker_main, &wargs[t - 1]);
        }
    }

    void parallel_for(TaskFn fn, void* ctx) {
        if (nthreads <= 1) {
            fn(ctx, 0, 1);
            return;
        }
        cur_fn = fn;
        cur_ctx = ctx;
        done.store(0, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_release);
        fn(ctx, 0, nthreads);
        while (done.load(std::memory_order_acquire) < nthreads - 1) {
        }
    }

    void shutdown() {
        if (threads.empty()) return;
        stop.store(true, std::memory_order_release);
        gen.fetch_add(1, std::memory_order_release);
        for (auto& th : threads) pthread_join(th, nullptr);
        threads.clear();
        wargs.clear();
        nthreads = 1;
    }

    ~ThreadPool() { shutdown(); }
};

// ============================================================================
// 4. Zero-Copy mmap Model Loader
// ============================================================================
struct Q4View {
    const uint8_t* p = nullptr;
    const uint16_t* s = nullptr;
    uint32_t rows = 0;
    uint32_t cols = 0;
};

struct Q8View {
    const int8_t* q = nullptr;
    const uint16_t* s = nullptr;
    uint32_t rows = 0;
    uint32_t cols = 0;
};

struct AttnSlot {
    Q4View wq, wk, wv;
    Q8View wq8, wk8, wv8;
    Q4View wo4;
    Q8View wo8;
};

struct Model {
    int fd = -1;
    uint8_t* mm = nullptr;
    size_t file_size = 0;
    Header hdr{};
    Layout lo{};

    const uint8_t* compass_bits = nullptr;
    const float* mu = nullptr;
    const float* tau = nullptr;

    AlignedBuf<float> lam, one_m_lam, w_gate, b_gate, gamma;
    AlignedBuf<float> gamma_attn, attn_norm_w, q_norm_w, k_norm_w, norm_final_w;
    AlignedBuf<float> mixer_cos, mixer_sin, attn_inv_freq;
    AlignedBuf<float> cent_full_f32, cent_lite_f32, proj_lite_f32;

    std::vector<int> layer_to_attn;
    std::vector<int> attn_layers;

    const uint16_t* full_tok_to_row = nullptr;
    const uint16_t* full_row_to_tok = nullptr;
    const uint32_t* full_offsets = nullptr;
    const uint16_t* lite_tok_to_row = nullptr;
    const uint16_t* lite_row_to_tok = nullptr;
    const uint32_t* lite_offsets = nullptr;

    Q4View w_head_full4, cent_full, w_head_lite4, cent_lite, proj_lite;
    Q8View w_head_full8, w_head_lite8;
    std::vector<AttnSlot> attn;
    const uint8_t* blocks_base = nullptr;

    size_t full_row_bytes = 0, lite_row_bytes = 0;
    size_t cent_full_bytes = 0, cent_lite_bytes = 0, proj_lite_bytes = 0;

    static const uint8_t* take_q4(const uint8_t* ptr, uint32_t rows, uint32_t cols, uint32_t gs, Q4View& v) {
        size_t pb = size_t(rows) * (cols / 2);
        size_t sb = size_t(rows) * (cols / gs) * 2;
        v.p = ptr;
        v.s = reinterpret_cast<const uint16_t*>(ptr + pb);
        v.rows = rows;
        v.cols = cols;
        return ptr + pb + sb;
    }

    static const uint8_t* take_q8(const uint8_t* ptr, uint32_t rows, uint32_t cols, Q8View& v) {
        size_t qb = size_t(rows) * cols;
        size_t sb = size_t(rows) * 2;
        v.q = reinterpret_cast<const int8_t*>(ptr);
        v.s = reinterpret_cast<const uint16_t*>(ptr + qb);
        v.rows = rows;
        v.cols = cols;
        return ptr + qb + sb;
    }

    bool load(const std::string& path) {
        fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) { std::perror("open"); return false; }
        struct stat st{};
        if (fstat(fd, &st) != 0) { std::perror("fstat"); close(fd); fd = -1; return false; }
        file_size = size_t(st.st_size);
        if (file_size < 64) { std::fprintf(stderr, "File too small\n"); return false; }

        void* m = mmap(nullptr, file_size, PROT_READ, MAP_SHARED, fd, 0);
        if (m == MAP_FAILED) { std::perror("mmap"); close(fd); fd = -1; return false; }
        mm = static_cast<uint8_t*>(m);

        HeaderBase base{};
        std::memcpy(&base, mm, 64);
        if (std::memcmp(base.magic, "DRSH", 4) != 0) {
            std::fprintf(stderr, "Invalid DRSH magic\n");
            return false;
        }
        std::memcpy(static_cast<HeaderBase*>(&hdr), &base, 64);
        if (base.version == kVersionV4) {
            hdr.tok_sha256_prefix = 0;
            hdr.head_full_dtype = kHeadInt4Gs;
            hdr.head_lite_dtype = kHeadInt4Gs;
            hdr.attn_window_slot0 = 0;
            hdr.attn_window_slot1 = 0;
            hdr.kv_dtype = kKvFp32;
        } else if (base.version == kVersionV5) {
            if (file_size < 128) {
                std::fprintf(stderr, "Truncated DRSH v5 header\n");
                return false;
            }
            HeaderV5Ext ext{};
            std::memcpy(&ext, mm + 64, 64);
            if (ext.head_full_dtype > kHeadInt8Row || ext.head_lite_dtype > kHeadInt8Row) {
                std::fprintf(stderr, "Unsupported DRSH v5 head dtype (full=%u lite=%u)\n",
                             ext.head_full_dtype, ext.head_lite_dtype);
                return false;
            }
            if (ext.kv_dtype > kKvFp16) {
                std::fprintf(stderr, "Unsupported DRSH v5 kv_dtype=%u\n", ext.kv_dtype);
                return false;
            }
            hdr.tok_sha256_prefix = ext.tok_sha256_prefix;
            hdr.head_full_dtype = ext.head_full_dtype;
            hdr.head_lite_dtype = ext.head_lite_dtype;
            hdr.attn_window_slot0 = ext.attn_window_slot0;
            hdr.attn_window_slot1 = ext.attn_window_slot1;
            hdr.kv_dtype = ext.kv_dtype;
        } else {
            std::fprintf(stderr, "Unsupported DRSH version=%u (supported: 4, 5)\n", base.version);
            return false;
        }

        lo = Layout::from_header(hdr);
        if (file_size != lo.total_bytes) {
            std::fprintf(stderr, "File size mismatch: got %zu expected %zu\n", file_size, lo.total_bytes);
            return false;
        }

        const uint32_t L = hdr.L, d = hdr.d, gs = hdr.group_size, hd = lo.head_dim;
        compass_bits = mm + lo.off_compass;
        mu = reinterpret_cast<const float*>(mm + lo.off_stats);
        tau = reinterpret_cast<const float*>(mm + lo.off_stats + size_t(L) * d * 4);

        const uint16_t* dp = reinterpret_cast<const uint16_t*>(mm + lo.off_dense);
        auto take_f16 = [&](AlignedBuf<float>& buf, size_t n) {
            buf.alloc(n);
            for (size_t i = 0; i < n; ++i) buf[i] = fp16_to_f32(dp[i]);
            dp += n;
        };
        AlignedBuf<float> w_decay;
        take_f16(w_decay, size_t(L) * (d / 2));
        lam.alloc(w_decay.size());
        one_m_lam.alloc(w_decay.size());
        for (size_t i = 0; i < w_decay.size(); ++i) {
            double lv = 1.0 / (1.0 + std::exp(-double(w_decay[i])));
            lam[i] = static_cast<float>(lv);
            one_m_lam[i] = static_cast<float>(1.0 - lv);
        }
        take_f16(w_gate, size_t(L) * d);
        take_f16(b_gate, size_t(L) * d);
        take_f16(gamma, size_t(L) * d);
        take_f16(gamma_attn, size_t(lo.n_attn) * d);
        take_f16(attn_norm_w, size_t(lo.n_attn) * d);
        take_f16(q_norm_w, size_t(lo.n_attn) * hd);
        take_f16(k_norm_w, size_t(lo.n_attn) * hd);
        take_f16(norm_final_w, d);

        mixer_cos.alloc(d / 2);
        mixer_sin.alloc(d / 2);
        for (uint32_t p = 0; p < d / 2; ++p) {
            double th = std::pow(10000.0, -2.0 * double(p) / double(d));
            mixer_cos[p] = static_cast<float>(std::cos(th));
            mixer_sin[p] = static_cast<float>(std::sin(th));
        }
        attn_inv_freq.alloc(hd / 2);
        for (uint32_t p = 0; p < hd / 2; ++p) {
            double th = std::pow(10000.0, -2.0 * double(p) / double(hd));
            attn_inv_freq[p] = static_cast<float>(th);
        }

        layer_to_attn.assign(L, -1);
        for (uint32_t l = 0; l < L; ++l) {
            if ((hdr.attn_mask >> l) & 1u) {
                layer_to_attn[l] = int(attn_layers.size());
                attn_layers.push_back(int(l));
            }
        }

        const uint8_t* tp = mm + lo.off_tables;
        full_tok_to_row = reinterpret_cast<const uint16_t*>(tp); tp += size_t(hdr.vocab) * 2;
        full_row_to_tok = reinterpret_cast<const uint16_t*>(tp); tp += size_t(hdr.vocab) * 2;
        full_offsets    = reinterpret_cast<const uint32_t*>(tp); tp += size_t(hdr.n_clusters + 1) * 4;
        lite_tok_to_row = reinterpret_cast<const uint16_t*>(tp); tp += size_t(hdr.vocab) * 2;
        lite_row_to_tok = reinterpret_cast<const uint16_t*>(tp); tp += size_t(hdr.vocab) * 2;
        lite_offsets    = reinterpret_cast<const uint32_t*>(tp); tp += size_t(hdr.n_clusters + 1) * 4;

        const uint8_t* hp = mm + lo.off_heads;
        if (hdr.head_full_is_int8()) {
            hp = take_q8(hp, hdr.vocab, d, w_head_full8);
            full_row_bytes = size_t(d) + 2;
        } else {
            hp = take_q4(hp, hdr.vocab, d, gs, w_head_full4);
            full_row_bytes = (d / 2) + (d / gs) * 2;
        }
        hp = take_q4(hp, hdr.n_clusters, d, gs, cent_full);

        if (hdr.head_lite_is_int8()) {
            hp = take_q8(hp, hdr.vocab, hdr.d_lite, w_head_lite8);
            lite_row_bytes = size_t(hdr.d_lite) + 2;
        } else {
            hp = take_q4(hp, hdr.vocab, hdr.d_lite, gs, w_head_lite4);
            lite_row_bytes = (hdr.d_lite / 2) + (hdr.d_lite / gs) * 2;
        }
        hp = take_q4(hp, hdr.n_clusters, hdr.d_lite, gs, cent_lite);
        hp = take_q4(hp, hdr.d_lite, d, gs, proj_lite);

        size_t cent_full_rb = (d / 2) + (d / gs) * 2;
        size_t cent_lite_rb = (hdr.d_lite / 2) + (hdr.d_lite / gs) * 2;
        cent_full_bytes = size_t(hdr.n_clusters) * cent_full_rb;
        cent_lite_bytes = size_t(hdr.n_clusters) * cent_lite_rb;
        proj_lite_bytes = size_t(hdr.d_lite) * cent_full_rb;

        cent_full_f32.alloc(size_t(hdr.n_clusters) * d);
        for (uint32_t c = 0; c < hdr.n_clusters; ++c) {
            dequant_q4_row(cent_full.p + size_t(c) * (d / 2), cent_full.s + size_t(c) * (d / gs),
                           cent_full_f32.data() + size_t(c) * d, d, gs);
        }
        cent_lite_f32.alloc(size_t(hdr.n_clusters) * hdr.d_lite);
        for (uint32_t c = 0; c < hdr.n_clusters; ++c) {
            dequant_q4_row(cent_lite.p + size_t(c) * (hdr.d_lite / 2), cent_lite.s + size_t(c) * (hdr.d_lite / gs),
                           cent_lite_f32.data() + size_t(c) * hdr.d_lite, hdr.d_lite, gs);
        }
        proj_lite_f32.alloc(size_t(hdr.d_lite) * d);
        for (uint32_t r = 0; r < hdr.d_lite; ++r) {
            dequant_q4_row(proj_lite.p + size_t(r) * (d / 2), proj_lite.s + size_t(r) * (d / gs),
                           proj_lite_f32.data() + size_t(r) * d, d, gs);
        }

        const uint8_t* ap = mm + lo.off_attn;
        attn.resize(lo.n_attn);
        for (uint32_t i = 0; i < lo.n_attn; ++i) {
            if (lo.attn_is_int8) {
                ap = take_q8(ap, d, d, attn[i].wq8);
                ap = take_q8(ap, lo.kv_dim, d, attn[i].wk8);
                ap = take_q8(ap, lo.kv_dim, d, attn[i].wv8);
                ap = take_q8(ap, d, d, attn[i].wo8);
            } else {
                ap = take_q4(ap, d, d, gs, attn[i].wq);
                ap = take_q4(ap, lo.kv_dim, d, gs, attn[i].wk);
                ap = take_q4(ap, lo.kv_dim, d, gs, attn[i].wv);
                if (lo.wo_is_int8) ap = take_q8(ap, d, d, attn[i].wo8);
                else ap = take_q4(ap, d, d, gs, attn[i].wo4);
            }
        }

        blocks_base = mm + lo.off_blocks;
        return true;
    }

    void prewarm() const {
        if (!mm || !file_size) return;
        (void)madvise(mm, file_size, MADV_WILLNEED);
        volatile uint64_t sink = 0;
        for (size_t off = 0; off < file_size; off += 4096) sink += mm[off];
        (void)sink;
    }

    const uint8_t* compass_row(uint32_t l, uint32_t k, uint32_t b) const {
        return compass_bits + ((size_t(l) * hdr.K_max + k) * hdr.B + b) * lo.compass_row_bytes;
    }

    void block_ptrs(uint32_t l, uint32_t k, uint32_t blk,
                    const uint8_t*& up, const uint16_t*& us,
                    const uint8_t*& vp, const uint16_t*& vs) const {
        size_t flat = (size_t(l) * hdr.K_max + k) * lo.num_blocks + blk;
        const uint8_t* base = blocks_base + flat * lo.block_bytes;
        up = base;
        us = reinterpret_cast<const uint16_t*>(base + lo.half_block_packed);
        const uint8_t* vb = base + lo.half_block_packed + lo.half_block_scales;
        vp = vb;
        vs = reinterpret_cast<const uint16_t*>(vb + lo.half_block_packed);
    }

    ~Model() {
        if (mm && file_size) munmap(mm, file_size);
        if (fd >= 0) close(fd);
    }
};

// ============================================================================
// 5. Inference Engine & Zero-Allocation Transformer Sampler
// ============================================================================
enum class KernelMode { FP32, HYBRID, Q8 };
enum class KvDtype { FP32, FP16 };

static const char* kv_name(KvDtype kd) {
    return (kd == KvDtype::FP16) ? "fp16" : "fp32";
}

static bool parse_kv(const std::string& s, KvDtype& out) {
    if (s == "fp32") { out = KvDtype::FP32; return true; }
    if (s == "fp16") { out = KvDtype::FP16; return true; }
    return false;
}

static const char* kernel_name(KernelMode km) {
    if (km == KernelMode::FP32) return "fp32";
    if (km == KernelMode::HYBRID) return "hybrid";
    return "q8";
}

static bool parse_kernel(const std::string& s, KernelMode& out) {
    if (s == "fp32") { out = KernelMode::FP32; return true; }
    if (s == "hybrid") { out = KernelMode::HYBRID; return true; }
    if (s == "q8") { out = KernelMode::Q8; return true; }
    return false;
}

struct SamplerParams {
    float temp = 0.6f;
    uint32_t top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    float rep_penalty = 1.0f;
    float freq_penalty = 0.0f;
    float pres_penalty = 0.0f;
    uint32_t last_n = 64;
};

struct BwStats {
    uint64_t sparse_bytes = 0;
    uint64_t head_bytes = 0;
    uint64_t attn_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t total() const { return sparse_bytes + head_bytes + attn_bytes + kv_bytes; }
    void add(const BwStats& o) {
        sparse_bytes += o.sparse_bytes;
        head_bytes += o.head_bytes;
        attn_bytes += o.attn_bytes;
        kv_bytes += o.kv_bytes;
    }
};

struct Engine {
    const Model* model = nullptr;
    ThreadPool pool;
    KernelMode kernel = KernelMode::HYBRID;
    KvDtype kv_dtype = KvDtype::FP32;
    int max_threads = 1;

    AlignedBuf<float> state;
    std::vector<uint32_t> attn_windows;
    std::vector<AlignedBuf<float>> k_bufs, v_bufs;
    std::vector<AlignedBuf<float16_t>> k_bufs_f16, v_bufs_f16;
    std::vector<uint32_t> ring_pos, valid_len;
    uint32_t rope_pos = 0;
    bool prev_was_eos = false;

    // Pre-allocated scratch buffers (zero malloc in forward_step / sample)
    AlignedBuf<float> x_curr, s_new, s_centered, s_tilde, neg_s_tilde, dx, dx_norm, xf, x_lite;
    AlignedBuf<float> hn, q_buf, k_buf, v_buf, attn_out, attn_proj, scores_buf, cos_a, sin_a;
    AlignedBuf<float> acc_main;
    std::vector<AlignedBuf<float>> acc_tid;
    std::vector<AlignedBuf<float>> act_tid;
    AlignedBuf<float> c_scores;
    std::vector<uint32_t> c_order;
    AlignedBuf<float> logits;
    AlignedBuf<uint32_t> last_idx;
    QuantAct qx_main;
    QuantActRow qx_row;

    // Sampler pre-allocated buffers & ring buffer
    std::vector<uint32_t> exact_ids;
    std::vector<uint32_t> cand_ids;
    std::vector<uint32_t> top_order;
    std::vector<float> cand_probs;
    std::vector<uint32_t> recent_ring;
    uint32_t ring_head = 0;
    uint32_t ring_count = 0;
    std::vector<uint16_t> seen_counts;
    std::vector<uint32_t> touched;
    uint64_t rng_state = 42;

    void init(const Model& m, int nthreads, KernelMode km, KvDtype kd = KvDtype::FP32) {
        model = &m;
        kernel = km;
        kv_dtype = kd;
        max_threads = std::max(1, nthreads);
        pool.init(max_threads);

        const Header& h = m.hdr;
        const Layout& lo = m.lo;

        state.alloc(size_t(h.L) * h.d);
        attn_windows.resize(lo.n_attn);
        k_bufs.resize(lo.n_attn);
        v_bufs.resize(lo.n_attn);
        k_bufs_f16.resize(lo.n_attn);
        v_bufs_f16.resize(lo.n_attn);
        uint32_t max_w = uint32_t(h.window);
        for (uint32_t i = 0; i < lo.n_attn; ++i) {
            uint32_t wi = h.attn_window_for_slot(i);
            attn_windows[i] = wi;
            if (wi > max_w) max_w = wi;
            k_bufs[i].alloc(size_t(wi) * lo.kv_dim);
            v_bufs[i].alloc(size_t(wi) * lo.kv_dim);
            k_bufs_f16[i].alloc(size_t(wi) * lo.kv_dim);
            v_bufs_f16[i].alloc(size_t(wi) * lo.kv_dim);
        }
        ring_pos.assign(lo.n_attn, 0);
        valid_len.assign(lo.n_attn, 0);

        x_curr.alloc(h.d);
        s_new.alloc(h.d);
        s_centered.alloc(h.d);
        s_tilde.alloc(h.d);
        neg_s_tilde.alloc(h.d);
        dx.alloc(h.d);
        dx_norm.alloc(h.d);
        xf.alloc(h.d);
        x_lite.alloc(h.d_lite);

        hn.alloc(h.d);
        q_buf.alloc(h.d);
        k_buf.alloc(lo.kv_dim);
        v_buf.alloc(lo.kv_dim);
        attn_out.alloc(h.d);
        attn_proj.alloc(h.d);
        scores_buf.alloc(max_w);
        cos_a.alloc(lo.head_dim / 2);
        sin_a.alloc(lo.head_dim / 2);

        acc_main.alloc(h.d);
        acc_tid.resize(max_threads);
        act_tid.resize(max_threads);
        for (int t = 0; t < max_threads; ++t) {
            acc_tid[t].alloc(h.d);
            act_tid[t].alloc(h.m);
        }
        qx_main.alloc(h.d, h.group_size);
        qx_row.alloc(h.d);
        c_scores.alloc(h.n_clusters);
        c_order.resize(h.n_clusters);
        logits.alloc(h.vocab);
        last_idx.alloc(size_t(h.L) * h.K_max);

        exact_ids.resize(h.vocab);
        for (uint32_t v = 0; v < h.vocab; ++v) exact_ids[v] = v;
        cand_ids.reserve(h.vocab);
        top_order.resize(h.vocab);
        cand_probs.resize(h.vocab);
        recent_ring.assign(kMaxLastN, 0);
        seen_counts.assign(h.vocab, 0);
        touched.reserve(kMaxLastN);
        reset();
    }

    void reset() {
        state.zero();
        for (size_t i = 0; i < k_bufs.size(); ++i) {
            k_bufs[i].zero();
            v_bufs[i].zero();
            k_bufs_f16[i].zero();
            v_bufs_f16[i].zero();
            ring_pos[i] = 0;
            valid_len[i] = 0;
        }
        rope_pos = 0;
        prev_was_eos = false;
        ring_head = 0;
        ring_count = 0;
    }

    void push_recent(uint32_t tok) {
        if (tok >= model->hdr.vocab) return;
        recent_ring[ring_head] = tok;
        ring_head = (ring_head + 1u) % kMaxLastN;
        if (ring_count < kMaxLastN) ++ring_count;
    }

    // Backbone uses Q8 ONLY in legacy Q8 mode; FP32 & HYBRID keep backbone strictly FP32!
    bool backbone_q8() const { return kernel == KernelMode::Q8; }
    bool head_q8() const { return kernel == KernelMode::HYBRID || kernel == KernelMode::Q8; }

    void matvec_q4(const Q4View& w, const float* x, float* y) {
        const uint32_t gs = model->hdr.group_size;
        const uint32_t rp = w.cols / 2;
        const uint32_t rs = w.cols / gs;
        if (backbone_q8()) {
            qx_main.quantize(x, w.cols, gs);
            for (uint32_t r = 0; r < w.rows; ++r) {
                y[r] = dot_q4_q8_row(w.p + size_t(r) * rp, w.s + size_t(r) * rs, qx_main, w.cols, gs);
            }
        } else {
            for (uint32_t r = 0; r < w.rows; ++r) {
                y[r] = dot_q4_f32_row(w.p + size_t(r) * rp, w.s + size_t(r) * rs, x, w.cols, gs);
            }
        }
    }

    void local_mqa_step(int slot, uint64_t& kv_bytes_out) {
        const Model& m = *model;
        const Header& h = m.hdr;
        const Layout& lo = m.lo;
        const uint32_t hd = lo.head_dim;
        const uint32_t rep = h.n_q / h.n_kv;
        const AttnSlot& as = m.attn[slot];

        weighted_rmsnorm(x_curr.data(), m.attn_norm_w.data() + size_t(slot) * h.d, hn.data(), h.d);
        if (lo.attn_is_int8) {
            for (uint32_t r = 0; r < h.d; ++r) {
                q_buf[r] = dot_q8_rowwise_f32(as.wq8.q + size_t(r) * h.d, as.wq8.s[r], hn.data(), h.d);
            }
            for (uint32_t r = 0; r < lo.kv_dim; ++r) {
                k_buf[r] = dot_q8_rowwise_f32(as.wk8.q + size_t(r) * h.d, as.wk8.s[r], hn.data(), h.d);
                v_buf[r] = dot_q8_rowwise_f32(as.wv8.q + size_t(r) * h.d, as.wv8.s[r], hn.data(), h.d);
            }
        } else {
            matvec_q4(as.wq, hn.data(), q_buf.data());
            matvec_q4(as.wk, hn.data(), k_buf.data());
            matvec_q4(as.wv, hn.data(), v_buf.data());
        }

        const float* qnw = m.q_norm_w.data() + size_t(slot) * hd;
        const float* knw = m.k_norm_w.data() + size_t(slot) * hd;
        for (uint32_t qh = 0; qh < h.n_q; ++qh) {
            float* qp = q_buf.data() + size_t(qh) * hd;
            weighted_rmsnorm(qp, qnw, qp, hd);
        }
        for (uint32_t kh = 0; kh < h.n_kv; ++kh) {
            float* kp = k_buf.data() + size_t(kh) * hd;
            weighted_rmsnorm(kp, knw, kp, hd);
        }

        for (uint32_t p = 0; p < hd / 2; ++p) {
            float fr = float(rope_pos) * m.attn_inv_freq[p];
            cos_a[p] = std::cos(fr);
            sin_a[p] = std::sin(fr);
        }
        for (uint32_t qh = 0; qh < h.n_q; ++qh) {
            float* qp = q_buf.data() + size_t(qh) * hd;
            for (uint32_t p = 0; p < hd / 2; ++p) {
                float x0 = qp[2 * p], x1 = qp[2 * p + 1];
                qp[2 * p]     = x0 * cos_a[p] - x1 * sin_a[p];
                qp[2 * p + 1] = x0 * sin_a[p] + x1 * cos_a[p];
            }
        }
        for (uint32_t kh = 0; kh < h.n_kv; ++kh) {
            float* kp = k_buf.data() + size_t(kh) * hd;
            for (uint32_t p = 0; p < hd / 2; ++p) {
                float x0 = kp[2 * p], x1 = kp[2 * p + 1];
                kp[2 * p]     = x0 * cos_a[p] - x1 * sin_a[p];
                kp[2 * p + 1] = x0 * sin_a[p] + x1 * cos_a[p];
            }
        }

        const uint32_t w_slot = attn_windows[slot];
        uint32_t rp = ring_pos[slot];
        const bool use_fp16_kv = (kv_dtype == KvDtype::FP16);
        if (use_fp16_kv) {
            store_f16_from_f32(k_bufs_f16[slot].data() + size_t(rp) * lo.kv_dim, k_buf.data(), lo.kv_dim);
            store_f16_from_f32(v_bufs_f16[slot].data() + size_t(rp) * lo.kv_dim, v_buf.data(), lo.kv_dim);
        } else {
            std::memcpy(k_bufs[slot].data() + size_t(rp) * lo.kv_dim, k_buf.data(), size_t(lo.kv_dim) * 4);
            std::memcpy(v_bufs[slot].data() + size_t(rp) * lo.kv_dim, v_buf.data(), size_t(lo.kv_dim) * 4);
        }
        uint32_t nv = std::min(valid_len[slot] + 1, w_slot);
        ring_pos[slot] = (rp + 1) % w_slot;
        valid_len[slot] = nv;

        const float scale = 1.0f / std::sqrt(float(hd));
        attn_out.zero();
        for (uint32_t qh = 0; qh < h.n_q; ++qh) {
            uint32_t kh = qh / rep;
            const float* qp = q_buf.data() + size_t(qh) * hd;
            float max_s = -std::numeric_limits<float>::infinity();
            if (use_fp16_kv) {
                const float16_t* kbase = k_bufs_f16[slot].data() + size_t(kh) * hd;
                for (uint32_t s = 0; s < nv; ++s) {
                    float sc = dot_f32_f16(qp, kbase + size_t(s) * lo.kv_dim, hd) * scale;
                    scores_buf[s] = sc;
                    if (sc > max_s) max_s = sc;
                }
            } else {
                const float* kbase = k_bufs[slot].data() + size_t(kh) * hd;
                for (uint32_t s = 0; s < nv; ++s) {
                    float sc = dot_f32(qp, kbase + size_t(s) * lo.kv_dim, hd) * scale;
                    scores_buf[s] = sc;
                    if (sc > max_s) max_s = sc;
                }
            }
            float sum_e = 0.0f;
            for (uint32_t s = 0; s < nv; ++s) {
                float e = std::exp(scores_buf[s] - max_s);
                scores_buf[s] = e;
                sum_e += e;
            }
            float inv = 1.0f / sum_e;
            float* op = attn_out.data() + size_t(qh) * hd;
            if (use_fp16_kv) {
                const float16_t* vbase = v_bufs_f16[slot].data() + size_t(kh) * hd;
                for (uint32_t s = 0; s < nv; ++s) {
                    axpy_f32_f16(op, scores_buf[s] * inv, vbase + size_t(s) * lo.kv_dim, hd);
                }
            } else {
                const float* vbase = v_bufs[slot].data() + size_t(kh) * hd;
                for (uint32_t s = 0; s < nv; ++s) {
                    axpy_f32_f32(op, scores_buf[s] * inv, vbase + size_t(s) * lo.kv_dim, hd);
                }
            }
        }

        if (lo.wo_is_int8) {
            for (uint32_t r = 0; r < h.d; ++r) {
                attn_proj[r] = dot_q8_rowwise_f32(as.wo8.q + size_t(r) * h.d, as.wo8.s[r], attn_out.data(), h.d);
            }
        } else {
            matvec_q4(as.wo4, attn_out.data(), attn_proj.data());
        }

        const float* ga = m.gamma_attn.data() + size_t(slot) * h.d;
        for (uint32_t i = 0; i < h.d; ++i) x_curr[i] += ga[i] * attn_proj[i];
        kv_bytes_out += uint64_t(nv) * lo.kv_dim * 2u * (use_fp16_kv ? 2u : 4u);
    }

    struct SparseCtx {
        Engine* eng;
        uint32_t l;
        uint32_t active_k;
    };

    static void sparse_worker(void* vctx, int tid, int nthreads) {
        auto* ctx = static_cast<SparseCtx*>(vctx);
        Engine& e = *ctx->eng;
        const Model& m = *e.model;
        const Header& h = m.hdr;
        const uint32_t l = ctx->l;
        const uint32_t d = h.d, mm = h.m, gs = h.group_size;
        const uint32_t rp = d / 2, rs = d / gs;
        const bool use_q8 = e.backbone_q8();

        float* acc = e.acc_tid[tid].data();
        float* act = e.act_tid[tid].data();
        std::memset(acc, 0, size_t(d) * sizeof(float));

        const float* st = e.s_tilde.data();
        const float* nst = e.neg_s_tilde.data();
        const QuantAct& qx = e.qx_main;

        for (uint32_t k = uint32_t(tid); k < ctx->active_k; k += uint32_t(nthreads)) {
            const float* tau_lk = m.tau + (size_t(l) * h.K_max + k) * h.B;
            uint32_t idx = 0;
            for (uint32_t b = 0; b < h.B; ++b) {
                float dot = compass_dot_neon(m.compass_row(l, k, b), st, nst, d);
                if (dot > tau_lk[b]) idx |= (1u << b);
            }
            e.last_idx[size_t(l) * h.K_max + k] = idx;

            const uint8_t* up; const uint16_t* us;
            const uint8_t* vp; const uint16_t* vs;
            m.block_ptrs(l, k, idx, up, us, vp, vs);

            if (use_q8) {
                for (uint32_t r = 0; r < mm; ++r) {
                    act[r] = fast_silu(dot_q4_q8_row(up + size_t(r) * rp, us + size_t(r) * rs, qx, d, gs));
                }
            } else {
                for (uint32_t r = 0; r < mm; ++r) {
                    act[r] = fast_silu(dot_q4_f32_row(up + size_t(r) * rp, us + size_t(r) * rs, st, d, gs));
                }
            }
            for (uint32_t r = 0; r < mm; ++r) {
                axpy_q4_f32_row(vp + size_t(r) * rp, vs + size_t(r) * rs, act[r], acc, d, gs);
            }
        }
    }

    struct HeadSliceCtx {
        Engine* eng;
        bool is_int8;
        const Q4View* w4;
        const Q8View* w8;
        const uint16_t* r2t;
        const float* q;
        const QuantAct* qx4;
        const QuantActRow* qx8;
        uint32_t r0, r1;
    };

    static void head_slice_worker(void* vctx, int tid, int nthreads) {
        auto* ctx = static_cast<HeadSliceCtx*>(vctx);
        Engine& e = *ctx->eng;
        const uint32_t total = ctx->r1 - ctx->r0;
        const uint32_t chunk = (total + uint32_t(nthreads) - 1) / uint32_t(nthreads);
        const uint32_t a = ctx->r0 + uint32_t(tid) * chunk;
        const uint32_t b = std::min(ctx->r1, a + chunk);

        float* out = e.logits.data();
        const uint16_t* r2t = ctx->r2t;
        const bool use_q8 = e.head_q8();

        if (ctx->is_int8) {
            const Q8View& w = *ctx->w8;
            if (use_q8) {
                const QuantActRow& qx = *ctx->qx8;
                for (uint32_t r = a; r < b; ++r) {
                    out[r2t[r]] = dot_q8_q8_row(w.q + size_t(r) * w.cols, w.s[r], qx, w.cols);
                }
            } else {
                const float* q = ctx->q;
                for (uint32_t r = a; r < b; ++r) {
                    out[r2t[r]] = dot_q8_rowwise_f32(w.q + size_t(r) * w.cols, w.s[r], q, w.cols);
                }
            }
        } else {
            const Q4View& w = *ctx->w4;
            const uint32_t gs = e.model->hdr.group_size;
            const uint32_t rp = w.cols / 2, rs = w.cols / gs;
            if (use_q8) {
                const QuantAct& qx = *ctx->qx4;
                for (uint32_t r = a; r < b; ++r) {
                    out[r2t[r]] = dot_q4_q8_row(w.p + size_t(r) * rp, w.s + size_t(r) * rs, qx, w.cols, gs);
                }
            } else {
                const float* q = ctx->q;
                for (uint32_t r = a; r < b; ++r) {
                    out[r2t[r]] = dot_q4_f32_row(w.p + size_t(r) * rp, w.s + size_t(r) * rs, q, w.cols, gs);
                }
            }
        }
    }

    BwStats forward_step(uint32_t token, uint32_t active_k, bool use_lite_head, bool exact_head, uint32_t top_clusters) {
        const Model& m = *model;
        const Header& h = m.hdr;
        const Layout& lo = m.lo;
        const uint32_t d = h.d, gs = h.group_size;
        BwStats bw{};

        if (prev_was_eos) {
            state.zero();
            for (size_t i = 0; i < k_bufs.size(); ++i) {
                k_bufs[i].zero();
                v_bufs[i].zero();
                k_bufs_f16[i].zero();
                v_bufs_f16[i].zero();
                ring_pos[i] = 0;
                valid_len[i] = 0;
            }
            rope_pos = 0;
        }

        // Embedding lookup (weight-tied cluster-reordered full head)
        uint32_t erow = m.full_tok_to_row[token];
        if (h.head_full_is_int8()) {
            dequant_q8_row(m.w_head_full8.q + size_t(erow) * d, m.w_head_full8.s[erow], x_curr.data(), d);
        } else {
            dequant_q4_row(m.w_head_full4.p + size_t(erow) * (d / 2),
                           m.w_head_full4.s + size_t(erow) * (d / gs),
                           x_curr.data(), d, gs);
        }

        const float inv_sqrt_k = 1.0f / std::sqrt(float(active_k));

        for (uint32_t l = 0; l < h.L; ++l) {
            int slot = m.layer_to_attn[l];
            if (slot >= 0) {
                local_mqa_step(slot, bw.kv_bytes);
                bw.attn_bytes += lo.attn_layer_bytes;
            }

            float* sl = state.data() + size_t(l) * d;
            const float* lam_l = m.lam.data() + size_t(l) * (d / 2);
            const float* oml_l = m.one_m_lam.data() + size_t(l) * (d / 2);
            for (uint32_t p = 0; p < d / 2; ++p) {
                float s0 = sl[2 * p], s1 = sl[2 * p + 1];
                float c = m.mixer_cos[p], sn = m.mixer_sin[p];
                float r0 = s0 * c - s1 * sn;
                float r1 = s0 * sn + s1 * c;
                s_new[2 * p]     = lam_l[p] * r0 + oml_l[p] * x_curr[2 * p];
                s_new[2 * p + 1] = lam_l[p] * r1 + oml_l[p] * x_curr[2 * p + 1];
            }
            std::memcpy(sl, s_new.data(), size_t(d) * 4);

            const float* mu_l = m.mu + size_t(l) * d;
            for (uint32_t i = 0; i < d; ++i) s_centered[i] = s_new[i] - mu_l[i];
            weightless_rmsnorm(s_centered.data(), s_tilde.data(), d);
            for (uint32_t i = 0; i < d; ++i) neg_s_tilde[i] = -s_tilde[i];

            if (backbone_q8()) qx_main.quantize(s_tilde.data(), d, gs);

            SparseCtx sctx{this, l, active_k};
            pool.parallel_for(sparse_worker, &sctx);
            bw.sparse_bytes += uint64_t(active_k) * lo.block_bytes;

            std::memcpy(acc_main.data(), acc_tid[0].data(), size_t(d) * 4);
            for (int t = 1; t < pool.nthreads; ++t) {
                const float* at = acc_tid[t].data();
                for (uint32_t i = 0; i < d; i += 4) {
                    vst1q_f32(acc_main.data() + i, vaddq_f32(vld1q_f32(acc_main.data() + i), vld1q_f32(at + i)));
                }
            }

            const float* wg = m.w_gate.data() + size_t(l) * d;
            const float* bg = m.b_gate.data() + size_t(l) * d;
            for (uint32_t i = 0; i < d; ++i) {
                float g = fast_sigmoid(wg[i] * s_tilde[i] + bg[i]);
                dx[i] = fast_silu(acc_main[i] * inv_sqrt_k) * g;
            }

            weightless_rmsnorm(dx.data(), dx_norm.data(), d);
            const float* gm = m.gamma.data() + size_t(l) * d;
            for (uint32_t i = 0; i < d; ++i) x_curr[i] += gm[i] * dx_norm[i];
        }

        weighted_rmsnorm(x_curr.data(), m.norm_final_w.data(), xf.data(), d);

        const float* q = xf.data();
        bool h_is_int8 = h.head_full_is_int8();
        uint32_t h_cols = d;
        const Q4View* hw4 = &m.w_head_full4;
        const Q8View* hw8 = &m.w_head_full8;
        const float* cf = m.cent_full_f32.data();
        const uint16_t* r2t = m.full_row_to_tok;
        const uint32_t* offs = m.full_offsets;
        size_t row_bytes = m.full_row_bytes;
        uint64_t base_bytes = 0;
        size_t cent_bytes = m.cent_full_bytes;

        if (use_lite_head) {
            const uint32_t dl = h.d_lite;
            for (uint32_t r = 0; r < dl; ++r) {
                x_lite[r] = dot_f32(m.proj_lite_f32.data() + size_t(r) * d, xf.data(), d);
            }
            q = x_lite.data();
            h_is_int8 = h.head_lite_is_int8();
            h_cols = dl;
            hw4 = &m.w_head_lite4;
            hw8 = &m.w_head_lite8;
            cf = m.cent_lite_f32.data();
            r2t = m.lite_row_to_tok;
            offs = m.lite_offsets;
            row_bytes = m.lite_row_bytes;
            base_bytes = m.proj_lite_bytes;
            cent_bytes = m.cent_lite_bytes;
        }

        if (head_q8()) {
            if (h_is_int8) qx_row.quantize(q, h_cols);
            else qx_main.quantize(q, h_cols, gs);
        }

        if (exact_head) {
            HeadSliceCtx hctx{this, h_is_int8, hw4, hw8, r2t, q, &qx_main, &qx_row, 0, h.vocab};
            pool.parallel_for(head_slice_worker, &hctx);
            bw.head_bytes = base_bytes + uint64_t(h.vocab) * row_bytes;
        } else {
            const uint32_t C = h.n_clusters;
            const uint32_t tc = std::max(1u, std::min(top_clusters, C));
            for (uint32_t c = 0; c < C; ++c) {
                c_scores[c] = dot_f32(cf + size_t(c) * h_cols, q, h_cols);
                c_order[c] = c;
            }
            if (tc < C) {
                std::nth_element(c_order.begin(), c_order.begin() + tc, c_order.end(),
                                 [&](uint32_t a, uint32_t b) { return c_scores[a] > c_scores[b]; });
            }

            const float neg_inf = -std::numeric_limits<float>::infinity();
            for (uint32_t v = 0; v < h.vocab; ++v) logits[v] = neg_inf;
            cand_ids.clear();
            uint64_t rows_scored = 0;

            if (h.hot_k > 0) {
                HeadSliceCtx hctx{this, h_is_int8, hw4, hw8, r2t, q, &qx_main, &qx_row, 0, h.hot_k};
                pool.parallel_for(head_slice_worker, &hctx);
                rows_scored += h.hot_k;
                for (uint32_t r = 0; r < h.hot_k; ++r) cand_ids.push_back(r2t[r]);
            }
            for (uint32_t ci = 0; ci < tc; ++ci) {
                uint32_t c = c_order[ci];
                uint32_t a = offs[c], b = offs[c + 1];
                if (b <= a) continue;
                HeadSliceCtx hctx{this, h_is_int8, hw4, hw8, r2t, q, &qx_main, &qx_row, a, b};
                pool.parallel_for(head_slice_worker, &hctx);
                rows_scored += (b - a);
                for (uint32_t r = a; r < b; ++r) cand_ids.push_back(r2t[r]);
            }
            bw.head_bytes = base_bytes + cent_bytes + rows_scored * row_bytes;
        }

        rope_pos += 1;
        prev_was_eos = (token == h.eos_id);
        return bw;
    }

    double rand_u01() {
        uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return ((z ^ (z >> 31)) >> 11) * (1.0 / 9007199254740992.0);
    }

    void apply_penalties_ring(const SamplerParams& sp) {
        const bool need_rep = (sp.rep_penalty > 0.0f && sp.rep_penalty != 1.0f);
        const bool need_freq = (sp.freq_penalty != 0.0f);
        const bool need_pres = (sp.pres_penalty != 0.0f);
        if (!need_rep && !need_freq && !need_pres) return;
        const uint32_t eff_n = std::min(ring_count, std::min(sp.last_n, kMaxLastN));
        if (eff_n == 0) return;

        touched.clear();
        for (uint32_t i = 0; i < eff_n; ++i) {
            uint32_t pos = (ring_head + kMaxLastN - 1u - i) % kMaxLastN;
            uint32_t t = recent_ring[pos];
            if (seen_counts[t] == 0) touched.push_back(t);
            if (seen_counts[t] < 65535u) ++seen_counts[t];
        }
        for (uint32_t t : touched) {
            float l = logits[t];
            if (std::isfinite(l)) {
                if (need_rep) l = (l > 0.0f) ? (l / sp.rep_penalty) : (l * sp.rep_penalty);
                if (need_freq) l -= sp.freq_penalty * float(seen_counts[t]);
                if (need_pres) l -= sp.pres_penalty;
                logits[t] = l;
            }
            seen_counts[t] = 0;
        }
    }

    // Zero-allocation Transformer sampler:
    //   1. Opt-in penalties over last_n ring buffer (O(last_n))
    //   2. Greedy fast-path (temp <= 0 -> direct argmax)
    //   3. top_k via std::nth_element (never full 16k sort)
    //   4. temp scaling + softmax -> min_p -> top_p (strict min_keep = 1!)
    //   5. Deterministic SplitMix64 sampling
    uint32_t sample(const SamplerParams& sp, bool exact_head) {
        const uint32_t V = model->hdr.vocab;
        apply_penalties_ring(sp);

        const uint32_t* ids_ptr = exact_head ? exact_ids.data() : cand_ids.data();
        const size_t n = exact_head ? size_t(V) : cand_ids.size();
        if (n == 0) return 0;

        // Single-pass argmax (always finds best_t, enforcing min_keep = 1)
        uint32_t best_t = ids_ptr[0];
        float best_v = logits[best_t];
        for (size_t i = 1; i < n; ++i) {
            uint32_t t = ids_ptr[i];
            float v = logits[t];
            if (v > best_v) { best_v = v; best_t = t; }
        }
        if (sp.temp <= 0.0f || !std::isfinite(best_v)) return best_t;

        const float temp = sp.temp;
        const double inv_t = 1.0 / double(temp);
        const float min_p = std::clamp(sp.min_p, 0.0f, 1.0f);
        const float top_p = std::clamp(sp.top_p, 0.0f, 1.0f);
        const bool use_top_p = (top_p > 0.0f && top_p < 1.0f);

        size_t keep = 0;
        if (sp.top_k > 0 && size_t(sp.top_k) < n) {
            std::memcpy(top_order.data(), ids_ptr, n * sizeof(uint32_t));
            keep = size_t(sp.top_k);
            std::nth_element(top_order.data(), top_order.data() + keep, top_order.data() + n,
                             [&](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });
            std::sort(top_order.data(), top_order.data() + keep,
                      [&](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });
        } else if (min_p > 0.0f) {
            // O(n) logit-space pre-filter for min_p: p_i / p_max >= min_p  <=>  l_i >= max_l + temp * ln(min_p)
            float thr = best_v + temp * std::log(std::max(min_p, 1e-30f));
            for (size_t i = 0; i < n; ++i) {
                uint32_t t = ids_ptr[i];
                if (logits[t] >= thr || t == best_t) top_order[keep++] = t;
            }
            if (keep == 0) { top_order[0] = best_t; keep = 1; }
            if (use_top_p && keep > 1) {
                std::sort(top_order.data(), top_order.data() + keep,
                          [&](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });
            }
        } else if (!use_top_p) {
            // Pure temperature sampling over full vocab: O(V), zero sorting!
            double sum = 0.0;
            for (size_t i = 0; i < n; ++i) {
                float v = logits[ids_ptr[i]];
                double p = std::isfinite(v) ? std::exp((double(v) - double(best_v)) * inv_t) : 0.0;
                cand_probs[i] = float(p);
                sum += p;
            }
            if (sum <= 0.0) return best_t;
            double r = rand_u01() * sum;
            double c = 0.0;
            for (size_t i = 0; i < n; ++i) {
                c += cand_probs[i];
                if (r <= c) return ids_ptr[i];
            }
            return best_t;
        } else {
            // top_p without top_k/min_p: drop < 1e-6 * p_max tail first to avoid 16k std::sort
            double total_sum = 0.0;
            for (size_t i = 0; i < n; ++i) {
                float v = logits[ids_ptr[i]];
                if (std::isfinite(v)) total_sum += std::exp((double(v) - double(best_v)) * inv_t);
            }
            float tail_thr = best_v + temp * std::log(1e-6f);
            double kept_sum = 0.0;
            for (size_t i = 0; i < n; ++i) {
                uint32_t t = ids_ptr[i];
                float v = logits[t];
                if (v >= tail_thr || t == best_t) {
                    top_order[keep++] = t;
                    kept_sum += std::exp((double(v) - double(best_v)) * inv_t);
                }
            }
            if (kept_sum < double(top_p) * total_sum) {
                std::memcpy(top_order.data(), ids_ptr, n * sizeof(uint32_t));
                keep = n;
            }
            if (keep == 0) { top_order[0] = best_t; keep = 1; }
            std::sort(top_order.data(), top_order.data() + keep,
                      [&](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });
        }

        const float max_l = logits[top_order[0]];
        double sum = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            float v = logits[top_order[i]];
            double p = std::isfinite(v) ? std::exp((double(v) - double(max_l)) * inv_t) : 0.0;
            cand_probs[i] = float(p);
            sum += p;
        }
        if (sum <= 0.0) return best_t;

        // Normalize probabilities over kept set
        double inv_s = 1.0 / sum;
        for (size_t i = 0; i < keep; ++i) cand_probs[i] = float(double(cand_probs[i]) * inv_s);

        // Apply min_p relative to p_max (strict min_keep = 1!)
        size_t mp_cut = keep;
        if (min_p > 0.0f) {
            float p_max = cand_probs[0];
            for (size_t i = 1; i < keep; ++i) {
                if (cand_probs[i] > p_max) p_max = cand_probs[i];
            }
            float p_thr = min_p * p_max;
            if (use_top_p || sp.top_k > 0) {
                // top_order is sorted descending -> prefix filter
                mp_cut = 1;
                for (size_t i = 1; i < keep; ++i) {
                    if (cand_probs[i] >= p_thr) mp_cut = i + 1;
                    else break;
                }
            } else {
                // Unsorted min_p-only path: filter in-place preserving best_t
                double mp_sum = 0.0;
                for (size_t i = 0; i < keep; ++i) {
                    if (cand_probs[i] >= p_thr || top_order[i] == best_t) mp_sum += cand_probs[i];
                    else cand_probs[i] = 0.0f;
                }
                if (mp_sum <= 0.0) return best_t;
                double r = rand_u01() * mp_sum;
                double c = 0.0;
                for (size_t i = 0; i < keep; ++i) {
                    c += cand_probs[i];
                    if (cand_probs[i] > 0.0f && r <= c) return top_order[i];
                }
                return best_t;
            }
        }
        mp_cut = std::max<size_t>(1, mp_cut);

        // Renormalize after min_p, then apply top_p (strict min_keep = 1!)
        double mp_sum = 0.0;
        for (size_t i = 0; i < mp_cut; ++i) mp_sum += cand_probs[i];
        if (mp_sum <= 0.0) return best_t;
        double inv_mp = 1.0 / mp_sum;

        size_t cut = mp_cut;
        double cum = 0.0;
        for (size_t i = 0; i < mp_cut; ++i) {
            cand_probs[i] = float(double(cand_probs[i]) * inv_mp);
            cum += cand_probs[i];
            if (use_top_p && cum >= double(top_p)) {
                cut = std::max<size_t>(1, i + 1);
                break;
            }
        }
        cut = std::max<size_t>(1, cut);

        double r = rand_u01() * cum;
        double c = 0.0;
        for (size_t i = 0; i < cut; ++i) {
            c += cand_probs[i];
            if (r <= c) return top_order[i];
        }
        return top_order[cut - 1];
    }
};

// ============================================================================
// 6. Mode Helpers, Parity Gate, Hybrid Compare, Benchmark & Persistent Pipe
// ============================================================================
struct ModeSpec {
    const char* name;
    uint32_t k;
    bool lite_head;
};

static bool parse_mode(const std::string& s, ModeSpec& out) {
    if (s == "lite") { out = {"Lite", 2, true}; return true; }
    if (s == "core") { out = {"Core", 4, false}; return true; }
    if (s == "deep") { out = {"Deep", 8, false}; return true; }
    if (s == "cutie") { out = {"Cutie", 16, false}; return true; }
    return false;
}

static bool parse_float_strict(const std::string& s, float& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    errno = 0;
    float v = std::strtof(s.c_str(), &end);
    if (errno != 0 || end == s.c_str() || *end != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}

static bool parse_u64_strict(const std::string& s, uint64_t& out) {
    if (s.empty() || s[0] == '-') return false;
    char* end = nullptr;
    errno = 0;
    unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (errno != 0 || end == s.c_str() || *end != '\0') return false;
    out = uint64_t(v);
    return true;
}

static void parse_ids_into(const std::string& s, std::vector<uint32_t>& out, uint32_t vocab) {
    out.clear();
    const char* p = s.c_str();
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == ',' || *p == '\r') ++p;
        if (!*p) break;
        char* end = nullptr;
        unsigned long v = std::strtoul(p, &end, 10);
        if (end == p) break;
        if (v < vocab) out.push_back(uint32_t(v));
        p = end;
    }
}

static int run_parity(const Model& m, const std::string& ref_path, int threads, KernelMode km, float tol) {
    std::ifstream in(ref_path, std::ios::binary);
    if (!in) { std::fprintf(stderr, "Cannot open parity file: %s\n", ref_path.c_str()); return 1; }
    char magic[4];
    uint32_t seq_len = 0, num_modes = 0;
    in.read(magic, 4);
    in.read(reinterpret_cast<char*>(&seq_len), 4);
    in.read(reinterpret_cast<char*>(&num_modes), 4);
    if (std::memcmp(magic, "DPR4", 4) != 0) {
        std::fprintf(stderr, "Invalid DPR4 parity file\n");
        return 1;
    }
    std::vector<uint16_t> tokens(seq_len);
    in.read(reinterpret_cast<char*>(tokens.data()), std::streamsize(seq_len) * 2);

    Engine eng;
    eng.init(m, threads, km);
    bool all_ok = true;
    const Header& h = m.hdr;

    for (uint32_t mi = 0; mi < num_modes; ++mi) {
        uint32_t active_k = 0;
        in.read(reinterpret_cast<char*>(&active_k), 4);
        size_t n_idx = size_t(seq_len) * h.L * active_k;
        size_t n_log = size_t(seq_len) * h.vocab;
        std::vector<uint32_t> ref_idx(n_idx);
        std::vector<float> ref_log(n_log);
        in.read(reinterpret_cast<char*>(ref_idx.data()), std::streamsize(n_idx * 4));
        in.read(reinterpret_cast<char*>(ref_log.data()), std::streamsize(n_log * 4));

        eng.reset();
        size_t idx_mis = 0;
        float max_err = 0.0f;
        double sum_err = 0.0;
        bool use_lite = (active_k == 2);
        BwStats bw{};

        for (uint32_t t = 0; t < seq_len; ++t) {
            bw.add(eng.forward_step(tokens[t], active_k, use_lite, true, 4));
            for (uint32_t l = 0; l < h.L; ++l) {
                for (uint32_t k = 0; k < active_k; ++k) {
                    uint32_t ref_v = ref_idx[(size_t(t) * h.L + l) * active_k + k];
                    uint32_t got_v = eng.last_idx[size_t(l) * h.K_max + k];
                    if (got_v != ref_v) ++idx_mis;
                }
            }
            for (uint32_t v = 0; v < h.vocab; ++v) {
                float e = std::fabs(eng.logits[v] - ref_log[size_t(t) * h.vocab + v]);
                if (e > max_err) max_err = e;
                sum_err += e;
            }
        }
        double mean_err = sum_err / double(n_log);
        bool ok = (idx_mis == 0) && (max_err < tol);
        all_ok = all_ok && ok;
        std::printf("[Parity K=%2u %s T=%d] %s | idx_mismatch=%zu/%zu | max_err=%.3e | mean_err=%.3e | exact=%.1f KB/tok\n",
                    active_k, kernel_name(km), threads, ok ? "PASS" : "FAIL",
                    idx_mis, n_idx, max_err, mean_err,
                    double(bw.total()) / std::max<uint32_t>(seq_len, 1) / 1024.0);
    }
    return all_ok ? 0 : 1;
}

struct Seg { uint32_t start, end; };

static std::vector<Seg> parse_segments(const std::string& spec, size_t n_tok) {
    std::vector<Seg> out;
    if (spec.empty()) return out;
    size_t pos = 0;
    while (pos < spec.size()) {
        size_t comma = spec.find(',', pos);
        std::string tok = spec.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        size_t colon = tok.find(':');
        if (colon != std::string::npos) {
            uint32_t a = uint32_t(std::stoul(tok.substr(0, colon)));
            uint32_t b = uint32_t(std::stoul(tok.substr(colon + 1)));
            if (b <= n_tok && b > a + 1) out.push_back({a, b});
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out;
}

static int run_compare_kernels(
    const Model& m, const std::string& val_path, const std::string& seg_spec,
    uint32_t max_tokens, float bpt, int threads
) {
    std::ifstream in(val_path, std::ios::binary | std::ios::ate);
    if (!in) { std::fprintf(stderr, "Cannot open val.bin: %s\n", val_path.c_str()); return 1; }
    size_t fsz = size_t(in.tellg());
    size_t n_tok = fsz / 2;
    in.seekg(0);
    std::vector<uint16_t> val(n_tok);
    in.read(reinterpret_cast<char*>(val.data()), std::streamsize(n_tok * 2));

    auto segs = parse_segments(seg_spec, n_tok);
    if (segs.empty()) segs.push_back({0, uint32_t(std::min<size_t>(n_tok, max_tokens))});

    size_t tot_toks = 0;
    for (const auto& s : segs) tot_toks += (s.end - s.start);
    std::printf("\n=== Drishi v0.6 シ Hybrid vs FP32 Exact-Head Agreement (%zu segs, %zu toks, T=%d) ===\n",
                segs.size(), tot_toks, threads);
    std::printf("%-6s | %9s | %9s | %9s | %8s | %8s | %8s | %6s | %6s\n",
                "Mode", "IdxMis", "MaxErr", "MeanErr", "FP32BPB", "HybBPB", "Delta", "Top1%", "Top5%");
    std::printf("-------------------------------------------------------------------------------------------\n");

    const Header& h = m.hdr;
    Engine eng;
    eng.init(m, threads, KernelMode::FP32);

    // Reusable 15 KB state snapshot so a single ThreadPool runs both full FP32 & HYBRID forward passes
    // with zero competing spin-wait worker pools!
    AlignedBuf<float> snap_state(eng.state.size());
    std::vector<AlignedBuf<float>> snap_k(eng.k_bufs.size()), snap_v(eng.v_bufs.size());
    for (size_t i = 0; i < eng.k_bufs.size(); ++i) {
        snap_k[i].alloc(eng.k_bufs[i].size());
        snap_v[i].alloc(eng.v_bufs[i].size());
    }
    std::vector<uint32_t> snap_rp(eng.ring_pos.size()), snap_vl(eng.valid_len.size());
    AlignedBuf<float> logits_f(h.vocab);
    AlignedBuf<uint32_t> idx_f(eng.last_idx.size());

    auto save_snap = [&]() {
        std::memcpy(snap_state.data(), eng.state.data(), eng.state.size() * 4);
        for (size_t i = 0; i < eng.k_bufs.size(); ++i) {
            std::memcpy(snap_k[i].data(), eng.k_bufs[i].data(), eng.k_bufs[i].size() * 4);
            std::memcpy(snap_v[i].data(), eng.v_bufs[i].data(), eng.v_bufs[i].size() * 4);
        }
        snap_rp = eng.ring_pos;
        snap_vl = eng.valid_len;
    };
    auto load_snap = [&](uint32_t rpos, bool p_eos) {
        std::memcpy(eng.state.data(), snap_state.data(), eng.state.size() * 4);
        for (size_t i = 0; i < eng.k_bufs.size(); ++i) {
            std::memcpy(eng.k_bufs[i].data(), snap_k[i].data(), eng.k_bufs[i].size() * 4);
            std::memcpy(eng.v_bufs[i].data(), snap_v[i].data(), eng.v_bufs[i].size() * 4);
        }
        eng.ring_pos = snap_rp;
        eng.valid_len = snap_vl;
        eng.rope_pos = rpos;
        eng.prev_was_eos = p_eos;
    };

    ModeSpec modes[4] = {{"Lite", 2, true}, {"Core", 4, false}, {"Deep", 8, false}, {"Cutie", 16, false}};
    bool all_zero_mis = true;

    auto insert_top5 = [](float val, uint32_t id, float vals[5], uint32_t ids[5]) {
        if (val <= vals[4]) return;
        int p = 4;
        while (p > 0 && val > vals[p - 1]) {
            vals[p] = vals[p - 1];
            ids[p] = ids[p - 1];
            --p;
        }
        vals[p] = val;
        ids[p] = id;
    };

    for (const auto& ms : modes) {
        if (ms.k > h.K_max) continue;
        size_t idx_mis = 0, idx_tot = 0, n_pred = 0, top1_ok = 0, top5_ok = 0;
        float max_err = 0.0f;
        double sum_err = 0.0, nll_f = 0.0, nll_h = 0.0;

        for (const auto& s : segs) {
            eng.reset();
            for (uint32_t p = s.start; p + 1 < s.end; ++p) {
                uint32_t tok = val[p], tgt = val[p + 1];
                uint32_t rpos0 = eng.rope_pos;
                bool peos0 = eng.prev_was_eos;
                save_snap();

                eng.kernel = KernelMode::FP32;
                eng.forward_step(tok, ms.k, ms.lite_head, true, 4);
                std::memcpy(logits_f.data(), eng.logits.data(), size_t(h.vocab) * 4);
                std::memcpy(idx_f.data(), eng.last_idx.data(), eng.last_idx.size() * 4);

                load_snap(rpos0, peos0);
                eng.kernel = KernelMode::HYBRID;
                eng.forward_step(tok, ms.k, ms.lite_head, true, 4);

                for (uint32_t l = 0; l < h.L; ++l) {
                    for (uint32_t k = 0; k < ms.k; ++k) {
                        size_t off = size_t(l) * h.K_max + k;
                        if (idx_f[off] != eng.last_idx[off]) ++idx_mis;
                        ++idx_tot;
                    }
                }
                float f_v[5] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
                uint32_t f_i[5] = {0, 0, 0, 0, 0};
                float h_v[5] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
                uint32_t h_i[5] = {0, 0, 0, 0, 0};
                for (uint32_t v = 0; v < h.vocab; ++v) {
                    float lf = logits_f[v], lh = eng.logits[v];
                    float e = std::fabs(lh - lf);
                    if (e > max_err) max_err = e;
                    sum_err += e;
                    insert_top5(lf, v, f_v, f_i);
                    insert_top5(lh, v, h_v, h_i);
                }
                if (f_i[0] == h_i[0]) ++top1_ok;
                for (int a = 0; a < 5; ++a) {
                    for (int b = 0; b < 5; ++b) {
                        if (f_i[a] == h_i[b]) { ++top5_ok; break; }
                    }
                }

                double mf = double(f_v[0]), mh = double(h_v[0]);
                double sf = 0.0, sh = 0.0;
                for (uint32_t v = 0; v < h.vocab; ++v) {
                    sf += std::exp(double(logits_f[v]) - mf);
                    sh += std::exp(double(eng.logits[v]) - mh);
                }
                nll_f += -(double(logits_f[tgt]) - (mf + std::log(sf)));
                nll_h += -(double(eng.logits[tgt]) - (mh + std::log(sh)));
                ++n_pred;
            }
        }
        double denom = std::max<size_t>(n_pred, 1) * std::log(2.0) * double(bpt);
        double bf = nll_f / denom, bh = nll_h / denom;
        double mean_err = sum_err / (double(std::max<size_t>(n_pred, 1)) * h.vocab);
        if (idx_mis != 0) all_zero_mis = false;
        std::printf("%-6s | %4zu/%-4zu | %9.3e | %9.3e | %8.4f | %8.4f | %+8.4f | %5.1f%% | %5.1f%%\n",
                    ms.name, idx_mis, idx_tot, max_err, mean_err, bf, bh, bh - bf,
                    100.0 * double(top1_ok) / std::max<size_t>(n_pred, 1),
                    100.0 * double(top5_ok) / (5.0 * std::max<size_t>(n_pred, 1)));
        std::fflush(stdout);
    }
    return all_zero_mis ? 0 : 2;
}

static std::string format_windows(const Model& m) {
    std::string out;
    for (uint32_t i = 0; i < m.lo.n_attn; ++i) {
        if (i > 0) out.push_back(',');
        out += std::to_string(m.hdr.attn_window_for_slot(i));
    }
    return out;
}

static int run_compare_kv(
    const Model& m, const std::string& val_path, const std::string& seg_spec,
    uint32_t max_tokens, float bpt, int threads, KernelMode km
) {
    std::ifstream in(val_path, std::ios::binary | std::ios::ate);
    if (!in) { std::fprintf(stderr, "Cannot open val.bin: %s\n", val_path.c_str()); return 1; }
    size_t n_tok = size_t(in.tellg()) / 2;
    in.seekg(0);
    std::vector<uint16_t> val(n_tok);
    in.read(reinterpret_cast<char*>(val.data()), std::streamsize(n_tok * 2));

    auto segs = parse_segments(seg_spec, n_tok);
    if (segs.empty()) segs.push_back({0, uint32_t(std::min<size_t>(n_tok, max_tokens))});
    size_t tot_toks = 0;
    for (const auto& s : segs) tot_toks += (s.end - s.start);

    std::printf("\n=== Drishi v0.6 シ FP16 KV vs FP32 KV Honesty Gate (windows=%s, kernel=%s, %zu segs, %zu toks, T=%d) ===\n",
                format_windows(m).c_str(), kernel_name(km), segs.size(), tot_toks, threads);
    std::printf("%-6s | %11s | %9s | %9s | %8s | %8s | %8s | %6s | %6s\n",
                "Mode", "IdxMis", "MaxErr", "MeanErr", "FP32BPB", "FP16BPB", "Delta", "Top1%", "Top5%");
    std::printf("---------------------------------------------------------------------------------------------\n");

    const Header& h = m.hdr;
    Engine eng;
    eng.init(m, threads, km, KvDtype::FP32);

    // Run each mode twice on the same single ThreadPool: pass 1 records FP32 KV routing & logits?
    // Compare token-by-token on shared StateSnap so FP16 KV drift never compounds differently when measuring single-step,
    // wait: full-sequence divergence matters! Run full segment in FP32 KV, storing compact per-token (nll, top1, top5, idx)?
    // Even better: run BOTH full sequences independently per segment AND compute per-token max_err on the exact same trajectory
    // by keeping segment-length logits? Max segment length is 1,595 tokens -> 100 MB (too big); instead save state snapshot
    // only on FP32 trajectory AND track cumulative sequence BPB honestly! Wait: running two independent full-segment passes
    // (1. FP32 KV -> record exact segment routing idx[T*L*k] + top1 + top5 + NLL; 2. FP16 KV -> compare exact same trajectory!)
    // measures TRUE cumulative multi-token routing flip% & BPB delta with only < 2 MB scratch!
    ModeSpec modes[4] = {{"Lite", 2, true}, {"Core", 4, false}, {"Deep", 8, false}, {"Cutie", 16, false}};
    bool all_zero_mis = true;
    auto insert_top5 = [](float val_x, uint32_t id, float vals[5], uint32_t ids[5]) {
        if (val_x <= vals[4]) return;
        int p = 4;
        while (p > 0 && val_x > vals[p - 1]) { vals[p] = vals[p - 1]; ids[p] = ids[p - 1]; --p; }
        vals[p] = val_x; ids[p] = id;
    };

    for (const auto& ms : modes) {
        if (ms.k > h.K_max) continue;
        size_t idx_mis = 0, idx_tot = 0, n_pred = 0, top1_ok = 0, top5_ok = 0;
        float max_err = 0.0f;
        double sum_err = 0.0, nll_f32 = 0.0, nll_f16 = 0.0;

        for (const auto& s : segs) {
            const uint32_t seg_p = s.end - s.start - 1;
            std::vector<uint32_t> ref_idx(size_t(seg_p) * h.L * ms.k);
            std::vector<uint32_t> ref_t5(size_t(seg_p) * 5);
            std::vector<float> ref_max(seg_p);

            // Pass 1: FP32 KV full segment
            eng.kv_dtype = KvDtype::FP32;
            eng.reset();
            for (uint32_t ti = 0; ti < seg_p; ++ti) {
                uint32_t tok = val[s.start + ti], tgt = val[s.start + ti + 1];
                eng.forward_step(tok, ms.k, ms.lite_head, true, 4);
                for (uint32_t l = 0; l < h.L; ++l) {
                    for (uint32_t k = 0; k < ms.k; ++k) {
                        ref_idx[(size_t(ti) * h.L + l) * ms.k + k] = eng.last_idx[size_t(l) * h.K_max + k];
                    }
                }
                float fv[5] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
                uint32_t fi[5] = {0, 0, 0, 0, 0};
                for (uint32_t v = 0; v < h.vocab; ++v) insert_top5(eng.logits[v], v, fv, fi);
                for (int j = 0; j < 5; ++j) ref_t5[size_t(ti) * 5 + j] = fi[j];
                ref_max[ti] = fv[0];
                double mf = double(fv[0]), sf = 0.0;
                for (uint32_t v = 0; v < h.vocab; ++v) sf += std::exp(double(eng.logits[v]) - mf);
                nll_f32 += -(double(eng.logits[tgt]) - (mf + std::log(sf)));
            }

            // Pass 2: FP16 KV full segment (cumulative drift included honestly!)
            eng.kv_dtype = KvDtype::FP16;
            eng.reset();
            for (uint32_t ti = 0; ti < seg_p; ++ti) {
                uint32_t tok = val[s.start + ti], tgt = val[s.start + ti + 1];
                eng.forward_step(tok, ms.k, ms.lite_head, true, 4);
                for (uint32_t l = 0; l < h.L; ++l) {
                    for (uint32_t k = 0; k < ms.k; ++k) {
                        uint32_t r = ref_idx[(size_t(ti) * h.L + l) * ms.k + k];
                        if (r != eng.last_idx[size_t(l) * h.K_max + k]) ++idx_mis;
                        ++idx_tot;
                    }
                }
                float hv[5] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
                uint32_t hi[5] = {0, 0, 0, 0, 0};
                for (uint32_t v = 0; v < h.vocab; ++v) insert_top5(eng.logits[v], v, hv, hi);
                if (hi[0] == ref_t5[size_t(ti) * 5]) ++top1_ok;
                for (int a = 0; a < 5; ++a) {
                    for (int b = 0; b < 5; ++b) {
                        if (ref_t5[size_t(ti) * 5 + a] == hi[b]) { ++top5_ok; break; }
                    }
                }
                float e = std::fabs(hv[0] - ref_max[ti]);
                if (e > max_err) max_err = e;
                sum_err += e;
                double mh = double(hv[0]), sh = 0.0;
                for (uint32_t v = 0; v < h.vocab; ++v) sh += std::exp(double(eng.logits[v]) - mh);
                nll_f16 += -(double(eng.logits[tgt]) - (mh + std::log(sh)));
                ++n_pred;
            }
        }
        double denom = std::max<size_t>(n_pred, 1) * std::log(2.0) * double(bpt);
        double b32 = nll_f32 / denom, b16 = nll_f16 / denom;
        double mean_err = sum_err / double(std::max<size_t>(n_pred, 1));
        if (idx_mis != 0) all_zero_mis = false;
        std::printf("%-6s | %5zu/%-5zu | %9.3e | %9.3e | %8.4f | %8.4f | %+8.4f | %5.1f%% | %5.1f%%\n",
                    ms.name, idx_mis, idx_tot, max_err, mean_err, b32, b16, b16 - b32,
                    100.0 * double(top1_ok) / std::max<size_t>(n_pred, 1),
                    100.0 * double(top5_ok) / (5.0 * std::max<size_t>(n_pred, 1)));
        std::fflush(stdout);
    }
    return all_zero_mis ? 0 : 2;
}

static void run_bench_one(
    const Model& m, const ModeSpec& ms, bool exact_head, uint32_t top_c,
    int threads, KernelMode km, KvDtype kd, uint32_t warmup, uint32_t n_toks
) {
    Engine eng;
    eng.init(m, threads, km, kd);
    const uint32_t V = m.hdr.vocab;
    for (uint32_t i = 0; i < warmup; ++i) {
        uint32_t tok = (i * 17u + 3u) % V;
        if (tok == m.hdr.eos_id) tok = 2;
        eng.forward_step(tok, ms.k, ms.lite_head, exact_head, top_c);
    }
    BwStats bw{};
    uint32_t cur = 2;
    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < n_toks; ++i) {
        bw.add(eng.forward_step(cur, ms.k, ms.lite_head, exact_head, top_c));
        cur = (cur * 131u + 7u) % V;
        if (cur == m.hdr.eos_id) cur = 2;
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double ms_tok = (dt * 1000.0) / n_toks;
    double tok_s = n_toks / std::max(dt, 1e-9);
    double kb_tok = double(bw.total()) / n_toks / 1024.0;
    std::printf("%-6s | %-8s | %-6s | %-4s | W=%-7s | pos=%-4u | T=%d | %6.2f ms/tok | %7.1f tok/s | %7.1f KB/tok (sp=%5.1f hd=%6.1f at=%4.1f kv=%5.1f)\n",
                ms.name,
                exact_head ? "exact" : ("tree(" + std::to_string(top_c) + ")").c_str(),
                kernel_name(km),
                kv_name(kd),
                format_windows(m).c_str(),
                warmup,
                threads, ms_tok, tok_s, kb_tok,
                double(bw.sparse_bytes) / n_toks / 1024.0,
                double(bw.head_bytes) / n_toks / 1024.0,
                double(bw.attn_bytes) / n_toks / 1024.0,
                double(bw.kv_bytes) / n_toks / 1024.0);
}

static void print_stats_line(
    const char* prefix, double dt, size_t gen_n, size_t tot_steps, const BwStats& bw
) {
    double ms_tok = (dt * 1000.0) / std::max<size_t>(gen_n, 1);
    double tok_s = double(gen_n) / std::max(dt, 1e-9);
    double d_steps = double(std::max<size_t>(tot_steps, 1)) * 1024.0;
    std::printf("%s %.2f %.1f %.1f %.1f %.1f %.1f %.1f\n",
                prefix, ms_tok, tok_s,
                double(bw.total()) / d_steps,
                double(bw.sparse_bytes) / d_steps,
                double(bw.head_bytes) / d_steps,
                double(bw.attn_bytes) / d_steps,
                double(bw.kv_bytes) / d_steps);
}

} // namespace drishi4

int main(int argc, char** argv) {
    using namespace drishi4;
    if (argc < 2) {
        std::fprintf(stderr,
            "Usage: %s <model.drishi> [--pipe | --bench | --parity <ref.bin> | --compare-kernels <val.bin>]\n"
            "  [--mode lite|core|deep|cutie] [--head exact|tree] [--kernel hybrid|fp32|q8]\n"
            "  [--top-clusters N] [--threads N] [--prompt-ids \"2,...\"] [--tokens N]\n"
            "  [--temp F] [--top-k N] [--top-p F] [--min-p F] [--rep-penalty F]\n"
            "  [--freq-penalty F] [--pres-penalty F] [--last-n N] [--seed U64] [--verify-tok-hash HEX]\n",
            argv[0]);
        return 1;
    }
    init_compass_lut();

    std::string model_path = argv[1];
    std::string parity_path;
    std::string compare_path;
    std::string compare_kv_path;
    std::string compare_segs;
    std::string verify_tok_hex;
    std::string kv_dtype_str;
    float compare_bpt = 4.772f;
    bool do_bench = false, do_pipe = false, do_cold = false;
    std::string mode_str = "cutie", head_str = "exact", kernel_str = "hybrid", prompt_ids_str;
    uint32_t top_c = 4, warmup = 64, prefill_toks = 0, tokens = 96;
    bool has_prefill = false;
    int threads = 4;
    float tol = 1e-4f;
    SamplerParams sp{};
    uint64_t seed = 42;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(1); }
            return argv[++i];
        };
        if (a == "--parity") parity_path = need();
        else if (a == "--compare-kernels") compare_path = need();
        else if (a == "--compare-kv") compare_kv_path = need();
        else if (a == "--segments") compare_segs = need();
        else if (a == "--bpt") compare_bpt = std::stof(need());
        else if (a == "--tol") tol = std::stof(need());
        else if (a == "--bench") do_bench = true;
        else if (a == "--cold") do_cold = true;
        else if (a == "--pipe") do_pipe = true;
        else if (a == "--warmup") warmup = uint32_t(std::stoul(need()));
        else if (a == "--prefill-tokens") { prefill_toks = uint32_t(std::stoul(need())); has_prefill = true; }
        else if (a == "--mode") mode_str = need();
        else if (a == "--head") head_str = need();
        else if (a == "--kernel") kernel_str = need();
        else if (a == "--kv-dtype") kv_dtype_str = need();
        else if (a == "--top-clusters") top_c = std::max(1u, uint32_t(std::stoul(need())));
        else if (a == "--threads") threads = std::max(1, std::stoi(need()));
        else if (a == "--prompt-ids") prompt_ids_str = need();
        else if (a == "--tokens") tokens = std::max(1u, uint32_t(std::stoul(need())));
        else if (a == "--temp") sp.temp = std::stof(need());
        else if (a == "--top-k") sp.top_k = uint32_t(std::stoul(need()));
        else if (a == "--top-p") sp.top_p = std::stof(need());
        else if (a == "--min-p") sp.min_p = std::stof(need());
        else if (a == "--rep-penalty") sp.rep_penalty = std::stof(need());
        else if (a == "--freq-penalty") sp.freq_penalty = std::stof(need());
        else if (a == "--pres-penalty") sp.pres_penalty = std::stof(need());
        else if (a == "--last-n") sp.last_n = uint32_t(std::stoul(need()));
        else if (a == "--seed") seed = std::stoull(need());
        else if (a == "--verify-tok-hash") verify_tok_hex = need();
        else { std::fprintf(stderr, "Unknown arg: %s\n", a.c_str()); return 1; }
    }

    KernelMode km = KernelMode::HYBRID;
    if (!parse_kernel(kernel_str, km)) {
        std::fprintf(stderr, "Invalid --kernel '%s' (expected hybrid|fp32|q8)\n", kernel_str.c_str());
        return 1;
    }
    ModeSpec ms{};
    if (!parse_mode(mode_str, ms)) {
        std::fprintf(stderr, "Invalid --mode '%s' (expected lite|core|deep|cutie)\n", mode_str.c_str());
        return 1;
    }
    bool exact_head = true;
    if (head_str == "exact") exact_head = true;
    else if (head_str == "tree") exact_head = false;
    else {
        std::fprintf(stderr, "Invalid --head '%s' (expected exact|tree)\n", head_str.c_str());
        return 1;
    }
    if (sp.rep_penalty <= 0.0f) {
        std::fprintf(stderr, "Invalid --rep-penalty %.4f (must be > 0)\n", sp.rep_penalty);
        return 1;
    }

    Model model;
    if (!model.load(model_path)) return 1;

    // Header kv_dtype is the recommended default; runtime --kv-dtype overrides cleanly on any binary.
    KvDtype kd = model.hdr.kv_is_fp16() ? KvDtype::FP16 : KvDtype::FP32;
    if (!kv_dtype_str.empty() && !parse_kv(kv_dtype_str, kd)) {
        std::fprintf(stderr, "Invalid --kv-dtype '%s' (expected fp32|fp16)\n", kv_dtype_str.c_str());
        return 1;
    }

    if (!verify_tok_hex.empty() && model.hdr.tok_sha256_prefix != 0) {
        uint64_t expected = 0;
        if (!parse_hex64(verify_tok_hex, expected) || expected != model.hdr.tok_sha256_prefix) {
            std::fprintf(stderr, "Tokenizer hash mismatch: model=%s != given=%s\n",
                         format_hex64(model.hdr.tok_sha256_prefix).c_str(), verify_tok_hex.c_str());
            return 1;
        }
    }

    if (!parity_path.empty()) {
        return run_parity(model, parity_path, threads, km, tol);
    }

    if (!compare_path.empty()) {
        model.prewarm();
        return run_compare_kernels(model, compare_path, compare_segs, tokens, compare_bpt, threads);
    }

    if (!compare_kv_path.empty()) {
        model.prewarm();
        return run_compare_kv(model, compare_kv_path, compare_segs, tokens, compare_bpt, threads, km);
    }

    if (do_bench) {
        if (!do_cold) model.prewarm();
        run_bench_one(model, ms, exact_head, top_c, threads, km, kd, has_prefill ? prefill_toks : warmup, tokens);
        return 0;
    }

    if (do_pipe && !do_cold) {
        model.prewarm();
    }

    Engine eng;
    eng.init(model, threads, km, kd);
    eng.rng_state = seed;

    if (do_pipe) {
        std::string line;
        std::vector<uint32_t> pids;
        std::vector<uint32_t> gen;
        pids.reserve(4096);
        gen.reserve(4096);
        BwStats last_bw{};
        double last_dt = 0.0;
        size_t last_gen_n = 0, last_tot_steps = 0;
        BwStats sess_bw{};
        double sess_dt = 0.0;
        size_t sess_gen_n = 0, sess_tot_steps = 0;
        uint32_t turns = 0;

        std::printf("READY version=v%u tokhash=%s mode=%s head=%s kernel=%s kv=%s windows=%s threads=%d full_head=%s lite_head=%s\n",
                    model.hdr.version,
                    format_hex64(model.hdr.tok_sha256_prefix).c_str(),
                    mode_str.c_str(),
                    exact_head ? "exact" : "tree",
                    kernel_name(eng.kernel),
                    kv_name(eng.kv_dtype),
                    format_windows(model).c_str(),
                    threads,
                    model.hdr.head_full_is_int8() ? "int8" : "int4",
                    model.hdr.head_lite_is_int8() ? "int8" : "int4");
        std::fflush(stdout);

        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line == "QUIT") break;

            if (std::isalpha(static_cast<unsigned char>(line[0]))) {
                size_t sp_pos = line.find(' ');
                std::string cmd = (sp_pos == std::string::npos) ? line : line.substr(0, sp_pos);
                std::string arg = (sp_pos == std::string::npos) ? "" : line.substr(sp_pos + 1);

                if (cmd == "RESET") {
                    eng.reset();
                    std::printf("OK reset\n");
                } else if (cmd == "MODE") {
                    ModeSpec nms{};
                    if (!parse_mode(arg, nms)) std::printf("ERR invalid mode '%s'\n", arg.c_str());
                    else { ms = nms; mode_str = arg; std::printf("OK mode=%s\n", ms.name); }
                } else if (cmd == "HEAD") {
                    if (arg == "exact") { exact_head = true; std::printf("OK head=exact\n"); }
                    else if (arg == "tree") { exact_head = false; std::printf("OK head=tree\n"); }
                    else std::printf("ERR invalid head '%s'\n", arg.c_str());
                } else if (cmd == "KERNEL") {
                    KernelMode nkm{};
                    if (!parse_kernel(arg, nkm)) std::printf("ERR invalid kernel '%s'\n", arg.c_str());
                    else { eng.kernel = nkm; std::printf("OK kernel=%s\n", kernel_name(nkm)); }
                } else if (cmd == "KV") {
                    KvDtype nkd{};
                    if (!parse_kv(arg, nkd)) std::printf("ERR invalid kv '%s'\n", arg.c_str());
                    else { eng.kv_dtype = nkd; eng.reset(); std::printf("OK kv=%s (state reset)\n", kv_name(nkd)); }
                } else if (cmd == "CLUSTERS") {
                    uint64_t v = 0;
                    if (!parse_u64_strict(arg, v) || v < 1) std::printf("ERR invalid clusters\n");
                    else { top_c = uint32_t(std::min<uint64_t>(v, model.hdr.n_clusters)); std::printf("OK clusters=%u\n", top_c); }
                } else if (cmd == "TEMP") {
                    float v = 0.0f;
                    if (!parse_float_strict(arg, v) || v < 0.0f) std::printf("ERR invalid temp\n");
                    else { sp.temp = v; std::printf("OK temp=%.4f\n", sp.temp); }
                } else if (cmd == "TOPK") {
                    uint64_t v = 0;
                    if (!parse_u64_strict(arg, v)) std::printf("ERR invalid topk\n");
                    else { sp.top_k = uint32_t(v); std::printf("OK topk=%u\n", sp.top_k); }
                } else if (cmd == "TOPP") {
                    float v = 0.0f;
                    if (!parse_float_strict(arg, v) || v <= 0.0f || v > 1.0f) std::printf("ERR invalid topp (0,1]\n");
                    else { sp.top_p = v; std::printf("OK topp=%.4f\n", sp.top_p); }
                } else if (cmd == "MINP") {
                    float v = 0.0f;
                    if (!parse_float_strict(arg, v) || v < 0.0f || v > 1.0f) std::printf("ERR invalid minp [0,1]\n");
                    else { sp.min_p = v; std::printf("OK minp=%.4f\n", sp.min_p); }
                } else if (cmd == "REP") {
                    float v = 0.0f;
                    if (!parse_float_strict(arg, v) || v <= 0.0f) std::printf("ERR invalid rep (>0)\n");
                    else { sp.rep_penalty = v; std::printf("OK rep=%.4f\n", sp.rep_penalty); }
                } else if (cmd == "FREQ") {
                    float v = 0.0f;
                    if (!parse_float_strict(arg, v)) std::printf("ERR invalid freq\n");
                    else { sp.freq_penalty = v; std::printf("OK freq=%.4f\n", sp.freq_penalty); }
                } else if (cmd == "PRES") {
                    float v = 0.0f;
                    if (!parse_float_strict(arg, v)) std::printf("ERR invalid pres\n");
                    else { sp.pres_penalty = v; std::printf("OK pres=%.4f\n", sp.pres_penalty); }
                } else if (cmd == "LASTN") {
                    uint64_t v = 0;
                    if (!parse_u64_strict(arg, v) || v > kMaxLastN) std::printf("ERR invalid lastn [0,%u]\n", kMaxLastN);
                    else { sp.last_n = uint32_t(v); std::printf("OK lastn=%u\n", sp.last_n); }
                } else if (cmd == "SEED") {
                    uint64_t v = 0;
                    if (!parse_u64_strict(arg, v)) std::printf("ERR invalid seed\n");
                    else { seed = v; eng.rng_state = v; std::printf("OK seed=%llu\n", static_cast<unsigned long long>(seed)); }
                } else if (cmd == "LEN") {
                    uint64_t v = 0;
                    if (!parse_u64_strict(arg, v) || v < 1) std::printf("ERR invalid len\n");
                    else { tokens = uint32_t(v); std::printf("OK len=%u\n", tokens); }
                } else if (cmd == "TOKHASH") {
                    if (model.hdr.tok_sha256_prefix == 0) {
                        std::printf("OK tokhash=legacy-unset\n");
                    } else {
                        uint64_t given = 0;
                        if (!parse_hex64(arg, given) || given != model.hdr.tok_sha256_prefix) {
                            std::printf("ERR tokhash mismatch model=%s given=%s\n",
                                        format_hex64(model.hdr.tok_sha256_prefix).c_str(), arg.c_str());
                        } else {
                            std::printf("OK tokhash=%s\n", format_hex64(given).c_str());
                        }
                    }
                } else if (cmd == "STATS") {
                    double l_ms = (last_dt * 1000.0) / std::max<size_t>(last_gen_n, 1);
                    double l_tps = double(last_gen_n) / std::max(last_dt, 1e-9);
                    double s_tps = double(sess_gen_n) / std::max(sess_dt, 1e-9);
                    double d_l = double(std::max<size_t>(last_tot_steps, 1)) * 1024.0;
                    double d_s = double(std::max<size_t>(sess_tot_steps, 1)) * 1024.0;
                    std::printf(
                        "OK turns=%u mode=%s head=%s kernel=%s kv=%s windows=%s threads=%d rope_pos=%u "
                        "temp=%.3f topk=%u topp=%.3f minp=%.3f rep=%.3f freq=%.3f pres=%.3f lastn=%u seed=%llu "
                        "last_ms=%.2f last_tps=%.1f last_kb=%.1f sess_gen=%zu sess_tps=%.1f sess_kb=%.1f\n",
                        turns, ms.name, exact_head ? "exact" : "tree", kernel_name(eng.kernel), kv_name(eng.kv_dtype),
                        format_windows(model).c_str(), threads, eng.rope_pos,
                        sp.temp, sp.top_k, sp.top_p, sp.min_p, sp.rep_penalty, sp.freq_penalty, sp.pres_penalty, sp.last_n,
                        static_cast<unsigned long long>(seed),
                        l_ms, l_tps, double(last_bw.total()) / d_l,
                        sess_gen_n, s_tps, double(sess_bw.total()) / d_s);
                } else {
                    std::printf("ERR unknown command '%s'\n", cmd.c_str());
                }
                std::fflush(stdout);
                continue;
            }

            // Prompt token sequence: DO NOT reset eng! Preserves multi-turn state until explicit RESET.
            parse_ids_into(line, pids, model.hdr.vocab);
            if (pids.empty()) {
                std::printf("ERR empty prompt\n");
                std::fflush(stdout);
                continue;
            }
            BwStats bw{};
            for (uint32_t id : pids) {
                bw.add(eng.forward_step(id, ms.k, ms.lite_head, exact_head, top_c));
                eng.push_recent(id);
            }
            gen.clear();
            auto t0 = std::chrono::steady_clock::now();
            for (uint32_t i = 0; i < tokens; ++i) {
                uint32_t nxt = eng.sample(sp, exact_head);
                if (nxt == model.hdr.eos_id) break;
                gen.push_back(nxt);
                eng.push_recent(nxt);
                bw.add(eng.forward_step(nxt, ms.k, ms.lite_head, exact_head, top_c));
            }
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            size_t tot_steps = pids.size() + gen.size();
            ++turns;
            last_bw = bw; last_dt = dt; last_gen_n = gen.size(); last_tot_steps = tot_steps;
            sess_bw.add(bw); sess_dt += dt; sess_gen_n += gen.size(); sess_tot_steps += tot_steps;

            std::printf("GEN");
            for (uint32_t id : gen) std::printf(" %u", id);
            std::printf("\n");
            print_stats_line("STATS", dt, gen.size(), tot_steps, bw);
            std::fflush(stdout);
        }
        return 0;
    }

    // One-shot --prompt-ids generation
    std::vector<uint32_t> pids;
    parse_ids_into(prompt_ids_str, pids, model.hdr.vocab);
    if (pids.empty()) {
        std::fprintf(stderr, "Provide --prompt-ids or --bench/--parity/--compare-kernels/--pipe\n");
        return 1;
    }
    if (!do_cold) model.prewarm();
    BwStats bw{};
    for (uint32_t id : pids) {
        bw.add(eng.forward_step(id, ms.k, ms.lite_head, exact_head, top_c));
        eng.push_recent(id);
    }
    std::vector<uint32_t> gen;
    gen.reserve(tokens);
    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < tokens; ++i) {
        uint32_t nxt = eng.sample(sp, exact_head);
        if (nxt == model.hdr.eos_id) break;
        gen.push_back(nxt);
        eng.push_recent(nxt);
        bw.add(eng.forward_step(nxt, ms.k, ms.lite_head, exact_head, top_c));
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    size_t tot_steps = pids.size() + gen.size();
    std::printf("GEN");
    for (uint32_t id : gen) std::printf(" %u", id);
    std::printf("\nSTATS %.2f ms/tok | %.1f tok/s | %.1f KB/tok (sp=%.1f hd=%.1f at=%.1f kv=%.1f)\n",
                (dt * 1000.0) / std::max<size_t>(gen.size(), 1),
                double(gen.size()) / std::max(dt, 1e-9),
                double(bw.total()) / std::max<size_t>(tot_steps, 1) / 1024.0,
                double(bw.sparse_bytes) / std::max<size_t>(tot_steps, 1) / 1024.0,
                double(bw.head_bytes) / std::max<size_t>(tot_steps, 1) / 1024.0,
                double(bw.attn_bytes) / std::max<size_t>(tot_steps, 1) / 1024.0,
                double(bw.kv_bytes) / std::max<size_t>(tot_steps, 1) / 1024.0);
    return 0;
}
