// Drishiシ v0.9 (GCLM-Compass, A1 310.37M) — Zero-Dependency C++20 ARM64 NEON mmap Runner
// Format: DRSH v6 (256B header, 64B aligned sections)
//   - INT4 gs=64 (FP16 scale) sparse micro-blocks (12,288 blocks, fused NEON dot)
//   - Per-row symmetric INT8 (FP32 scale) MQA attention (Cutie: [1,3,5,7,9,11], Lite: [1,5,9,11])
//   - Zero-duplication nested Matryoshka LM Head (RHT-INT4 gs=64 prefix + per-row INT8 tail)
//   - Per-token 2-bit Lloyd-Max RHT KV-Cache (18 B/tok/layer, W_loc=64 + top-K_fetch=64)
//   - Zero heap allocations inside the decode loop; supports --parity (DPR6), --bench, --prompt-ids, stdin pipe.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define HAS_NEON 1
#else
#define HAS_NEON 0
#endif

static constexpr uint32_t FLAG_ATTN_INT8 = 1u << 0;
static constexpr uint32_t FLAG_HEAD_RHT4_TAIL8 = 1u << 1;
static constexpr uint32_t FLAG_EMB_INT8 = 1u << 2;

static constexpr float LLOYD2_C[4] = {-1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f};
static constexpr float LLOYD2_B[3] = {-0.9815988f, 0.0f, 0.9815988f};

struct __attribute__((packed)) DrshV6Header {
    char magic[4];
    uint32_t version, flags;
    uint32_t vocab, d, L, B, K_max, K_lite, m;
    uint32_t n_q, n_kv, window, w_loc, k_fetch;
    uint32_t cutie_attn_mask, lite_attn_mask;
    uint32_t c_lite, c_cutie, M_lite, M_cutie;
    uint32_t eos_id, pad_id, head_group_size, block_group_size;
    uint32_t head_rht_seed, kv_rht_seed, rsv0, rsv1, rsv2;
    uint64_t tok_sha256_prefix;
    uint64_t off_compass, off_mu_tau, off_mixer;
    uint64_t off_head_prefix, off_head_tail;
    uint64_t off_head_signs, off_kv_signs;
    uint64_t off_attn, off_blocks, total_file_bytes;
    uint8_t reserved_tail[48];
};
static_assert(sizeof(DrshV6Header) == 256, "DRSH v6 header must be 256 bytes");

struct __attribute__((packed)) Dpr6Header {
    char magic[4];
    uint32_t version, n_tokens, vocab, d, L, K_max, K_lite;
};
static_assert(sizeof(Dpr6Header) == 32, "DPR6 header must be 32 bytes");

// Fast FP16 -> FP32 scalar conversion
static inline float fp16_to_f32(uint16_t h) {
#if HAS_NEON
    __fp16 x;
    std::memcpy(&x, &h, 2);
    return static_cast<float>(x);
#else
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (man == 0) out = sign;
        else {
            exp = 1;
            while ((man & 0x400u) == 0) { man <<= 1; --exp; }
            man &= 0x3FFu;
            out = sign | ((exp + 112) << 23) | (man << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (man << 13);
    } else {
        out = sign | ((exp + 112) << 23) | (man << 13);
    }
    float f; std::memcpy(&f, &out, 4); return f;
#endif
}

static inline uint16_t f32_to_fp16(float f) {
#if HAS_NEON
    __fp16 x = static_cast<__fp16>(f);
    uint16_t h; std::memcpy(&h, &x, 2); return h;
#else
    uint32_t u; std::memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 112;
    uint32_t man = (u >> 13) & 0x3FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | man);
#endif
}

// Fast lookup tables:
//   G_I4_LUT: packed byte -> 2 signed float32 offsets (lo - 8, hi - 8)
//   G_BIT_SIGN: packed compass byte -> 8 floats in {-1.0f, +1.0f} (8 KB, L1-resident)
struct FastLuts {
    float lo[256];
    float hi[256];
    alignas(16) float bit_sign[256][8];
    FastLuts() {
        for (int b = 0; b < 256; ++b) {
            lo[b] = float((b & 0x0F) - 8);
            hi[b] = float(((b >> 4) & 0x0F) - 8);
            for (int bit = 0; bit < 8; ++bit) {
                bit_sign[b][bit] = ((b >> bit) & 1) ? 1.0f : -1.0f;
            }
        }
    }
};
static const FastLuts G_I4_LUT;

// Fast NEON axpy for INT4 gs=64 V^T row: dst[0..cols) += alpha * deq(pk, sc)
static inline void axpy_int4_gs64(const uint8_t* pk, const uint16_t* sc, float alpha, float* dst, int cols) {
    const int n_g = cols >> 6;
#if HAS_NEON
    const int8x16_t eight = vdupq_n_s8(8);
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    for (int g = 0; g < n_g; ++g) {
        const float gs_v = fp16_to_f32(sc[g]) * alpha;
        const float32x4_t gv = vdupq_n_f32(gs_v);
        const uint8_t* pg = pk + g * 32;
        float* dg = dst + g * 64;
        for (int j = 0; j < 2; ++j) {
            uint8x16_t b = vld1q_u8(pg + j * 16);
            int8x16_t lo_s = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(b, mask0f)), eight);
            int8x16_t hi_s = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(b, 4)), eight);
            int8x16x2_t zip = vzipq_s8(lo_s, hi_s);
            int16x8_t q0 = vmovl_s8(vget_low_s8(zip.val[0]));
            int16x8_t q1 = vmovl_s8(vget_high_s8(zip.val[0]));
            int16x8_t q2 = vmovl_s8(vget_low_s8(zip.val[1]));
            int16x8_t q3 = vmovl_s8(vget_high_s8(zip.val[1]));
            float* dj = dg + j * 32;
            vst1q_f32(dj +  0, vfmaq_f32(vld1q_f32(dj +  0), vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0))), gv));
            vst1q_f32(dj +  4, vfmaq_f32(vld1q_f32(dj +  4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0))), gv));
            vst1q_f32(dj +  8, vfmaq_f32(vld1q_f32(dj +  8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1))), gv));
            vst1q_f32(dj + 12, vfmaq_f32(vld1q_f32(dj + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1))), gv));
            vst1q_f32(dj + 16, vfmaq_f32(vld1q_f32(dj + 16), vcvtq_f32_s32(vmovl_s16(vget_low_s16(q2))), gv));
            vst1q_f32(dj + 20, vfmaq_f32(vld1q_f32(dj + 20), vcvtq_f32_s32(vmovl_s16(vget_high_s16(q2))), gv));
            vst1q_f32(dj + 24, vfmaq_f32(vld1q_f32(dj + 24), vcvtq_f32_s32(vmovl_s16(vget_low_s16(q3))), gv));
            vst1q_f32(dj + 28, vfmaq_f32(vld1q_f32(dj + 28), vcvtq_f32_s32(vmovl_s16(vget_high_s16(q3))), gv));
        }
    }
#else
    for (int g = 0; g < n_g; ++g) {
        const float gs_v = fp16_to_f32(sc[g]) * alpha;
        const uint8_t* pg = pk + g * 32;
        float* dg = dst + g * 64;
        for (int j = 0; j < 32; ++j) {
            uint8_t bv = pg[j];
            dg[2 * j] += G_I4_LUT.lo[bv] * gs_v;
            dg[2 * j + 1] += G_I4_LUT.hi[bv] * gs_v;
        }
    }
#endif
}

// Fast NEON bit-packed Rademacher compass dot product (zero multiplies!)
static inline float dot_compass_bits(const uint8_t* cr, const float* x, size_t n_bytes) {
#if HAS_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (size_t by = 0; by < n_bytes; ++by) {
        const float* s = G_I4_LUT.bit_sign[cr[by]];
        const float* xp = x + by * 8;
        acc0 = vfmaq_f32(acc0, vld1q_f32(s), vld1q_f32(xp));
        acc1 = vfmaq_f32(acc1, vld1q_f32(s + 4), vld1q_f32(xp + 4));
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
#else
    float dot = 0.0f;
    for (size_t by = 0; by < n_bytes; ++by) {
        const float* s = G_I4_LUT.bit_sign[cr[by]];
        const float* xp = x + by * 8;
        for (int b = 0; b < 8; ++b) dot += s[b] * xp[b];
    }
    return dot;
#endif
}

// Dynamic Q8 activation quantization + hardware ARM64 SDOT (vdotq_s32) helpers for --kernel hybrid
static inline float quantize_act_q8(const float* x, int8_t* q, int n) {
    float mx = 0.0f;
    for (int i = 0; i < n; ++i) { float a = std::fabs(x[i]); if (a > mx) mx = a; }
    float scale = (mx > 1e-8f) ? (mx / 127.0f) : 1.0f;
    float inv = 1.0f / scale;
    for (int i = 0; i < n; ++i) {
        int v = (int)std::lrintf(x[i] * inv);
        q[i] = (int8_t)std::max(-127, std::min(127, v));
    }
    return scale;
}

static inline float dot_int8_q8_sdot(const int8_t* w, float w_scale, const int8_t* xq, float x_scale, int cols) {
#if HAS_NEON && defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    int i = 0;
    for (; i + 31 < cols; i += 32) {
        acc0 = vdotq_s32(acc0, vld1q_s8(w + i), vld1q_s8(xq + i));
        acc1 = vdotq_s32(acc1, vld1q_s8(w + i + 16), vld1q_s8(xq + i + 16));
    }
    for (; i + 15 < cols; i += 16) {
        acc0 = vdotq_s32(acc0, vld1q_s8(w + i), vld1q_s8(xq + i));
    }
    int32_t s = vaddvq_s32(vaddq_s32(acc0, acc1));
    for (; i < cols; ++i) s += int32_t(w[i]) * int32_t(xq[i]);
    return float(s) * (w_scale * x_scale);
#else
    int32_t s = 0;
    for (int i = 0; i < cols; ++i) s += int32_t(w[i]) * int32_t(xq[i]);
    return float(s) * (w_scale * x_scale);
#endif
}

// Per-group (gs=64) Q8-act x INT4-weight SDOT for fast Matryoshka coarse slab (--kernel hybrid)
static inline float dot_int4_gs64_sdot(const uint8_t* pk, const uint16_t* sc, const int8_t* xq, const float* x_sc, int cols) {
    const int n_g = cols >> 6;
    float total = 0.0f;
#if HAS_NEON && defined(__ARM_FEATURE_DOTPROD)
    const int8x16_t eight = vdupq_n_s8(8);
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    for (int g = 0; g < n_g; ++g) {
        const uint8_t* pg = pk + g * 32;
        const int8_t* xg = xq + g * 64;
        int32x4_t acc0 = vdupq_n_s32(0);
        int32x4_t acc1 = vdupq_n_s32(0);
        uint8x16_t b0 = vld1q_u8(pg);
        int8x16x2_t z0 = vzipq_s8(vsubq_s8(vreinterpretq_s8_u8(vandq_u8(b0, mask0f)), eight),
                                  vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)), eight));
        acc0 = vdotq_s32(acc0, z0.val[0], vld1q_s8(xg));
        acc1 = vdotq_s32(acc1, z0.val[1], vld1q_s8(xg + 16));
        uint8x16_t b1 = vld1q_u8(pg + 16);
        int8x16x2_t z1 = vzipq_s8(vsubq_s8(vreinterpretq_s8_u8(vandq_u8(b1, mask0f)), eight),
                                  vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)), eight));
        acc0 = vdotq_s32(acc0, z1.val[0], vld1q_s8(xg + 32));
        acc1 = vdotq_s32(acc1, z1.val[1], vld1q_s8(xg + 48));
        total += float(vaddvq_s32(vaddq_s32(acc0, acc1))) * (fp16_to_f32(sc[g]) * x_sc[g]);
    }
#else
    for (int g = 0; g < n_g; ++g) {
        const uint8_t* pg = pk + g * 32;
        const int8_t* xg = xq + g * 64;
        int32_t s = 0;
        for (int j = 0; j < 32; ++j) {
            uint8_t bv = pg[j];
            s += ((int)(bv & 0x0F) - 8) * (int)xg[2 * j] + ((int)(bv >> 4) - 8) * (int)xg[2 * j + 1];
        }
        total += float(s) * (fp16_to_f32(sc[g]) * x_sc[g]);
    }
#endif
    return total;
}

// Fused INT4 gs=64 dot product (cols multiple of 64)
static inline float dot_int4_gs64(const uint8_t* pk, const uint16_t* sc, const float* x, int cols) {
    const int n_g = cols >> 6;
    float total = 0.0f;
#if HAS_NEON
    for (int g = 0; g < n_g; ++g) {
        const float s = fp16_to_f32(sc[g]);
        const uint8_t* pg = pk + g * 32;
        const float* xg = x + g * 64;
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        const int8x16_t eight = vdupq_n_s8(8);
        const uint8x16_t mask0f = vdupq_n_u8(0x0F);
        for (int j = 0; j < 2; ++j) {
            uint8x16_t b = vld1q_u8(pg + j * 16);
            int8x16_t lo_s = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(b, mask0f)), eight);
            int8x16_t hi_s = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(b, 4)), eight);
            // Interleave even (lo) and odd (hi)
            int8x16x2_t zip = vzipq_s8(lo_s, hi_s);
            int16x8_t q0 = vmovl_s8(vget_low_s8(zip.val[0]));
            int16x8_t q1 = vmovl_s8(vget_high_s8(zip.val[0]));
            int16x8_t q2 = vmovl_s8(vget_low_s8(zip.val[1]));
            int16x8_t q3 = vmovl_s8(vget_high_s8(zip.val[1]));
            const float* xj = xg + j * 32;
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0))), vld1q_f32(xj + 0));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0))), vld1q_f32(xj + 4));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1))), vld1q_f32(xj + 8));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1))), vld1q_f32(xj + 12));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q2))), vld1q_f32(xj + 16));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q2))), vld1q_f32(xj + 20));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q3))), vld1q_f32(xj + 24));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q3))), vld1q_f32(xj + 28));
        }
        total += vaddvq_f32(vaddq_f32(acc0, acc1)) * s;
    }
#else
    for (int g = 0; g < n_g; ++g) {
        const float s = fp16_to_f32(sc[g]);
        const uint8_t* pg = pk + g * 32;
        const float* xg = x + g * 64;
        float acc = 0.0f;
        for (int j = 0; j < 32; ++j) {
            uint8_t b = pg[j];
            acc += G_I4_LUT.lo[b] * xg[2 * j] + G_I4_LUT.hi[b] * xg[2 * j + 1];
        }
        total += acc * s;
    }
#endif
    return total;
}

// Fused INT8 per-row dot product (cols multiple of 16)
static inline float dot_int8_row(const int8_t* w, float scale, const float* x, int cols) {
#if HAS_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 15 < cols; i += 16) {
        int8x16_t wb = vld1q_s8(w + i);
        int16x8_t lo = vmovl_s8(vget_low_s8(wb));
        int16x8_t hi = vmovl_s8(vget_high_s8(wb));
        acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), vld1q_f32(x + i));
        acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), vld1q_f32(x + i + 4));
        acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), vld1q_f32(x + i + 8));
        acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), vld1q_f32(x + i + 12));
    }
    float acc = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < cols; ++i) acc += float(w[i]) * x[i];
    return acc * scale;
#else
    float acc = 0.0f;
    for (int i = 0; i < cols; ++i) acc += float(w[i]) * x[i];
    return acc * scale;
#endif
}

// In-place normalized block-64 FWHT (self-inverse, orthogonal)
static inline void fwht_block64_inplace(float* x, int dim) {
    for (int base = 0; base < dim; base += 64) {
        float* h = x + base;
        for (int step = 1; step < 64; step <<= 1) {
            for (int i = 0; i < 64; i += (step << 1)) {
                for (int j = 0; j < step; ++j) {
                    float a = h[i + j];
                    float b = h[i + j + step];
                    h[i + j] = a + b;
                    h[i + j + step] = a - b;
                }
            }
        }
        for (int i = 0; i < 64; ++i) h[i] *= 0.125f;
    }
}

static inline void rht_block64(const float* src, const float* signs, float* dst, int dim) {
    for (int i = 0; i < dim; ++i) dst[i] = src[i] * signs[i];
    fwht_block64_inplace(dst, dim);
}

static inline void inv_rht_block64(const float* src, const float* signs, float* dst, int dim) {
    std::memcpy(dst, src, (size_t)dim * sizeof(float));
    fwht_block64_inplace(dst, dim);
    for (int i = 0; i < dim; ++i) dst[i] *= signs[i];
}

static inline void rmsnorm_weightless(const float* x, float* out, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / float(n) + 1e-6f);
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv;
}

static inline void rmsnorm_weighted(const float* x, const float* w, float* out, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / float(n) + 1e-6f);
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
}

static inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed ? seed : 12122026ULL) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float next_f01() { return float((next_u64() >> 40) * (1.0 / 16777216.0)); }
};

struct AttnLayerView {
    const float *norm_w, *q_norm_w, *k_norm_w, *gamma_attn;
    const int8_t *wq_q, *wk_q, *wv_q, *wo_q;
    const float *wq_s, *wk_s, *wv_s, *wo_s;
};

struct DrishiV09Model {
    int fd = -1;
    uint8_t* base = nullptr;
    size_t file_size = 0;
    const DrshV6Header* h = nullptr;

    const uint8_t* compass = nullptr;
    const float* mu = nullptr;
    const float* tau = nullptr;
    const float* w_decay = nullptr;
    const float* w_gate = nullptr;
    const float* b_gate = nullptr;
    const float* gamma = nullptr;
    const float* norm_final_w = nullptr;
    const uint8_t* hp_pk = nullptr;
    const uint16_t* hp_sc = nullptr;
    const int8_t* hp_q8 = nullptr;
    const float* hp_s8 = nullptr;
    bool head_prefix_int8 = false;
    const int8_t* ht_q = nullptr;
    const float* ht_sc = nullptr;
    const float* head_signs = nullptr;
    const float* kv_signs = nullptr;
    const uint8_t* blocks_base = nullptr;

    std::vector<int> cutie_layers;
    std::vector<int> layer_to_slot;
    std::vector<AttnLayerView> attn;
    size_t bank_pk_bytes = 0, bank_sc_bytes = 0, bank_stride = 0;
    size_t blk_pk_bytes = 0, blk_sc_bytes = 0;

    bool load(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) { std::perror("open"); return false; }
        struct stat st{};
        if (::fstat(fd, &st) != 0) { std::perror("fstat"); return false; }
        file_size = (size_t)st.st_size;
        void* p = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) { std::perror("mmap"); return false; }
        base = static_cast<uint8_t*>(p);
        h = reinterpret_cast<const DrshV6Header*>(base);
        if (std::memcmp(h->magic, "DRSH", 4) != 0 || h->version != 6) {
            std::fprintf(stderr, "Invalid DRSH v6 binary (ver=%u)\n", h->version);
            return false;
        }
        bool ok_rht4 = (h->flags & (FLAG_ATTN_INT8 | FLAG_HEAD_RHT4_TAIL8)) == (FLAG_ATTN_INT8 | FLAG_HEAD_RHT4_TAIL8);
        bool ok_i8e  = (h->flags & (FLAG_ATTN_INT8 | FLAG_EMB_INT8)) == (FLAG_ATTN_INT8 | FLAG_EMB_INT8);
        if (!ok_rht4 && !ok_i8e) {
            std::fprintf(stderr, "Unsupported DRSH v6 flags=0x%x\n", h->flags);
            return false;
        }
        head_prefix_int8 = (h->flags & FLAG_EMB_INT8) != 0;
        if (h->total_file_bytes != file_size) {
            std::fprintf(stderr, "File size mismatch: hdr=%llu actual=%zu\n", (unsigned long long)h->total_file_bytes, file_size);
            return false;
        }
        const int V = (int)h->vocab, d = (int)h->d, L = (int)h->L, B = (int)h->B;
        const int m = (int)h->m, hd = d / (int)h->n_q;
        const int kv_dim = (int)h->n_kv * hd;
        const int c_cutie = (int)h->c_cutie;

        compass = base + h->off_compass;
        mu = reinterpret_cast<const float*>(base + h->off_mu_tau);
        tau = mu + (size_t)L * d;
        w_decay = reinterpret_cast<const float*>(base + h->off_mixer);
        w_gate = w_decay + (size_t)L * (d / 2);
        b_gate = w_gate + (size_t)L * d;
        gamma = b_gate + (size_t)L * d;
        norm_final_w = gamma + (size_t)L * d;

        if (head_prefix_int8) {
            hp_q8 = reinterpret_cast<const int8_t*>(base + h->off_head_prefix);
            hp_s8 = reinterpret_cast<const float*>(hp_q8 + (size_t)V * c_cutie);
        } else {
            hp_pk = base + h->off_head_prefix;
            hp_sc = reinterpret_cast<const uint16_t*>(hp_pk + (size_t)V * (c_cutie / 2));
        }
        ht_q = reinterpret_cast<const int8_t*>(base + h->off_head_tail);
        ht_sc = reinterpret_cast<const float*>(ht_q + (size_t)V * (d - c_cutie));
        head_signs = reinterpret_cast<const float*>(base + h->off_head_signs);
        kv_signs = reinterpret_cast<const float*>(base + h->off_kv_signs);

        layer_to_slot.assign(L, -1);
        for (int l = 0; l < L; ++l) {
            if ((h->cutie_attn_mask >> l) & 1u) {
                layer_to_slot[l] = (int)cutie_layers.size();
                cutie_layers.push_back(l);
            }
        }
        const uint8_t* ptr = base + h->off_attn;
        for (size_t i = 0; i < cutie_layers.size(); ++i) {
            AttnLayerView av{};
            av.norm_w = reinterpret_cast<const float*>(ptr); ptr += (size_t)d * 4;
            av.q_norm_w = reinterpret_cast<const float*>(ptr); ptr += (size_t)hd * 4;
            av.k_norm_w = reinterpret_cast<const float*>(ptr); ptr += (size_t)hd * 4;
            av.gamma_attn = reinterpret_cast<const float*>(ptr); ptr += (size_t)d * 4;
            av.wq_q = reinterpret_cast<const int8_t*>(ptr); ptr += (size_t)d * d;
            av.wq_s = reinterpret_cast<const float*>(ptr); ptr += (size_t)d * 4;
            av.wk_q = reinterpret_cast<const int8_t*>(ptr); ptr += (size_t)kv_dim * d;
            av.wk_s = reinterpret_cast<const float*>(ptr); ptr += (size_t)kv_dim * 4;
            av.wv_q = reinterpret_cast<const int8_t*>(ptr); ptr += (size_t)kv_dim * d;
            av.wv_s = reinterpret_cast<const float*>(ptr); ptr += (size_t)kv_dim * 4;
            av.wo_q = reinterpret_cast<const int8_t*>(ptr); ptr += (size_t)d * d;
            av.wo_s = reinterpret_cast<const float*>(ptr); ptr += (size_t)d * 4;
            attn.push_back(av);
        }

        blocks_base = base + h->off_blocks;
        const size_t n_blk = 1ULL << B;
        blk_pk_bytes = (size_t)(2 * m) * (d / 2);
        blk_sc_bytes = (size_t)(2 * m) * (d / 64) * 2;
        bank_pk_bytes = n_blk * blk_pk_bytes;
        bank_sc_bytes = n_blk * blk_sc_bytes;
        bank_stride = bank_pk_bytes + bank_sc_bytes;
        return true;
    }

    ~DrishiV09Model() {
        if (base && file_size) ::munmap(base, file_size);
        if (fd >= 0) ::close(fd);
    }

    void prewarm() const {
        if (!base || !file_size) return;
        volatile uint64_t sink = 0;
        for (size_t i = 0; i < file_size; i += 4096) sink += base[i];
        (void)sink;
    }

    inline void get_emb_row(int tok, float* out, float* tmp_rht) const {
        const int d = (int)h->d, cc = (int)h->c_cutie, gs = (int)h->head_group_size;
        if (head_prefix_int8) {
            const int8_t* pq = hp_q8 + (size_t)tok * cc;
            float ps = hp_s8[tok];
            for (int i = 0; i < cc; ++i) out[i] = float(pq[i]) * ps;
        } else {
            const int ng = cc / gs;
            const uint8_t* pk = hp_pk + (size_t)tok * (cc / 2);
            const uint16_t* sc = hp_sc + (size_t)tok * ng;
            for (int g = 0; g < ng; ++g) {
                float s = fp16_to_f32(sc[g]);
                for (int j = 0; j < gs / 2; ++j) {
                    uint8_t b = pk[g * (gs / 2) + j];
                    tmp_rht[g * gs + 2 * j] = G_I4_LUT.lo[b] * s;
                    tmp_rht[g * gs + 2 * j + 1] = G_I4_LUT.hi[b] * s;
                }
            }
            inv_rht_block64(tmp_rht, head_signs, out, cc);
        }
        const int8_t* tq = ht_q + (size_t)tok * (d - cc);
        float ts = ht_sc[tok];
        for (int i = 0; i < d - cc; ++i) out[cc + i] = float(tq[i]) * ts;
    }

    inline void block_ptrs(int l, int k, int idx, const uint8_t*& pk, const uint16_t*& sc) const {
        const size_t bank_off = (size_t)(l * (int)h->K_max + k) * bank_stride;
        pk = blocks_base + bank_off + (size_t)idx * blk_pk_bytes;
        sc = reinterpret_cast<const uint16_t*>(blocks_base + bank_off + bank_pk_bytes + (size_t)idx * blk_sc_bytes);
    }
};

// Zero-syscall persistent spin-barrier worker pool (big-core friendly on Android ARM64)
struct SpinPool {
    int n_threads = 1;
    std::vector<std::thread> workers;
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> epoch{0};
    std::atomic<int> done{0};
    std::function<void(int)> fn;

    explicit SpinPool(int nt) : n_threads(std::max(1, std::min(nt, 4))) {
        if (n_threads <= 1) return;
        workers.reserve(n_threads - 1);
        for (int t = 1; t < n_threads; ++t) {
            workers.emplace_back([this, t]() {
                uint64_t seen = 0;
                while (!stop.load(std::memory_order_acquire)) {
                    uint64_t e = epoch.load(std::memory_order_acquire);
                    if (e != seen) {
                        seen = e;
                        fn(t);
                        done.fetch_add(1, std::memory_order_release);
                    } else {
#if HAS_NEON
                        __asm__ __volatile__("yield" ::: "memory");
#endif
                    }
                }
            });
        }
    }

    ~SpinPool() {
        if (workers.empty()) return;
        stop.store(true, std::memory_order_release);
        for (auto& w : workers) if (w.joinable()) w.join();
    }

    template <class F>
    inline void run(F&& task) {
        if (n_threads <= 1) { task(0); return; }
        fn = std::ref(task);
        done.store(0, std::memory_order_release);
        epoch.fetch_add(1, std::memory_order_release);
        task(0);
        const int wait_for = n_threads - 1;
        while (done.load(std::memory_order_acquire) < wait_for) {
#if HAS_NEON
            __asm__ __volatile__("yield" ::: "memory");
#endif
        }
    }
};

struct RuntimeEngine {
    const DrishiV09Model& m;
    int max_ctx = 2048;
    int rope_pos = 0;
    int kv_len = 0;
    bool use_rht_kv = false;
    bool use_hybrid_head = false;
    int n_threads = 1;
    std::unique_ptr<SpinPool> pool;
    std::vector<int8_t> head_xq_p, head_xq_t;
    std::vector<float> head_xs_p;

    std::vector<float> states;       // [L * d]
    std::vector<float> mcos, msin;   // [d/2]
    std::vector<float> inv_freq;     // [hd/2]
    // Per-slot KV caches (exact FP16 K,V for fast inference + optional FP32 K,V for strict DPR6 parity)
    std::vector<std::vector<uint16_t>> k_fp16, v_fp16; // [max_ctx * hd]
    std::vector<std::vector<float>> k_fp32, v_fp32;    // [max_ctx * hd]
    std::vector<std::vector<uint8_t>> k_rht2;          // [max_ctx * (hd/4)]
    std::vector<std::vector<uint16_t>> k_norm16;       // [max_ctx]
    bool use_fp32_kv = false;

    // Pre-allocated decode scratch (zero heap alloc inside step!)
    std::vector<float> x, h_buf, q, k, v, ao, st, acc, dx, tmp_rht, tmp_d, pre_m, logits;
    std::vector<float> q_rot, sc_buf, pr_buf, pool_buf;
    std::vector<int> cand_idx;
    std::vector<std::pair<float, int>> sort_buf;
    std::vector<int> last_routing; // [L * K_max]
    std::vector<uint8_t> fetch_flag;

    uint64_t bytes_read_sparse = 0;
    uint64_t bytes_read_attn = 0;
    uint64_t bytes_read_head = 0;
    uint64_t bytes_read_kv = 0;

    explicit RuntimeEngine(const DrishiV09Model& model, int max_context = 2048) : m(model), max_ctx(max_context) {
        const auto& H = *m.h;
        const int d = (int)H.d, L = (int)H.L, hd = d / (int)H.n_q, n_q = (int)H.n_q, mm = (int)H.m;
        const int V = (int)H.vocab;
        states.assign((size_t)L * d, 0.0f);
        mcos.resize(d / 2); msin.resize(d / 2);
        for (int p = 0; p < d / 2; ++p) {
            double th = std::pow(10000.0, -2.0 * double(p) / double(d));
            mcos[p] = (float)std::cos(th);
            msin[p] = (float)std::sin(th);
        }
        inv_freq.resize(hd / 2);
        for (int p = 0; p < hd / 2; ++p) {
            inv_freq[p] = (float)std::pow(10000.0, -2.0 * double(p) / double(hd));
        }
        const size_t n_slots = m.attn.size();
        k_fp16.resize(n_slots); v_fp16.resize(n_slots);
        k_fp32.resize(n_slots); v_fp32.resize(n_slots);
        k_rht2.resize(n_slots); k_norm16.resize(n_slots);
        for (size_t s = 0; s < n_slots; ++s) {
            k_fp16[s].assign((size_t)max_ctx * hd, 0);
            v_fp16[s].assign((size_t)max_ctx * hd, 0);
            k_fp32[s].assign((size_t)max_ctx * hd, 0.0f);
            v_fp32[s].assign((size_t)max_ctx * hd, 0.0f);
            k_rht2[s].assign((size_t)max_ctx * (hd / 4), 0);
            k_norm16[s].assign((size_t)max_ctx, 0);
        }
        x.resize(d); h_buf.resize(d); q.resize(n_q * hd); k.resize(hd); v.resize(hd); ao.resize(d);
        st.resize(d); acc.resize(d); dx.resize(d); tmp_rht.resize(d); tmp_d.resize(d);
        pre_m.resize(mm); logits.resize(V);
        q_rot.resize(n_q * hd); sc_buf.resize(max_ctx); pr_buf.resize(max_ctx); pool_buf.resize(max_ctx);
        cand_idx.resize(V); sort_buf.resize(std::max(V, max_ctx));
        last_routing.assign((size_t)L * H.K_max, 0);
        fetch_flag.assign(max_ctx, 0);
        head_xq_p.resize(H.c_cutie);
        head_xq_t.resize(d - H.c_cutie);
        head_xs_p.resize(H.c_cutie / 64);
    }

    void set_threads(int nt) {
        n_threads = std::max(1, std::min(nt, 4));
        if (n_threads > 1) pool = std::make_unique<SpinPool>(n_threads);
        else pool.reset();
    }

    void reset_state() {
        std::fill(states.begin(), states.end(), 0.0f);
        rope_pos = 0;
        kv_len = 0;
    }

    void reset_stats() { bytes_read_sparse = bytes_read_attn = bytes_read_head = bytes_read_kv = 0; }

    void encode_rht2_kv(size_t slot, int pos, const float* k_vec) {
        const int hd = (int)m.h->d / (int)m.h->n_q;
        float ss = 0.0f;
        for (int i = 0; i < hd; ++i) ss += k_vec[i] * k_vec[i];
        float nm = std::sqrt(ss);
        if (nm < 1e-8f) nm = 1e-8f;
        k_norm16[slot][pos] = f32_to_fp16(nm);
        float inv_nm = 1.0f / nm;
        for (int i = 0; i < hd; ++i) tmp_rht[i] = k_vec[i] * inv_nm * m.kv_signs[i];
        fwht_block64_inplace(tmp_rht.data(), hd);
        const float sc = std::sqrt(float(hd));
        uint8_t* dst = k_rht2[slot].data() + (size_t)pos * (hd / 4);
        for (int i = 0; i < hd / 4; ++i) {
            uint8_t b = 0;
            for (int c = 0; c < 4; ++c) {
                float z = tmp_rht[4 * i + c] * sc;
                uint8_t code = (z > LLOYD2_B[0]) + (z > LLOYD2_B[1]) + (z > LLOYD2_B[2]);
                b |= (code << (2 * c));
            }
            dst[i] = b;
        }
    }

    void forward_token(int tok, bool is_cutie, bool exact_head, int shortlist_m_override, bool reset_after_prev_eos, int prev_tok) {
        const auto& H = *m.h;
        const int d = (int)H.d, L = (int)H.L, B = (int)H.B, mm = (int)H.m, V = (int)H.vocab;
        const int n_q = (int)H.n_q, hd = d / n_q, cc = (int)H.c_cutie, cl = (int)H.c_lite;
        const int ak = is_cutie ? (int)H.K_max : (int)H.K_lite;
        const uint32_t amask = is_cutie ? H.cutie_attn_mask : H.lite_attn_mask;
        const float inv_sqrt_k = 1.0f / std::sqrt(float(ak));
        const float a_scale = 1.0f / std::sqrt(float(hd));

        if (reset_after_prev_eos && prev_tok == (int)H.eos_id) reset_state();

        m.get_emb_row(tok, x.data(), tmp_rht.data());

        for (int l = 0; l < L; ++l) {
            // Optional MQA attention layer
            if (((amask >> l) & 1u) && m.layer_to_slot[l] >= 0) {
                const size_t slot = (size_t)m.layer_to_slot[l];
                const AttnLayerView& av = m.attn[slot];
                rmsnorm_weighted(x.data(), av.norm_w, h_buf.data(), d);

                if (pool) {
                    const int nt = pool->n_threads;
                    const int chunk = (d + nt - 1) / nt;
                    pool->run([&](int tid) {
                        int r0 = tid * chunk, r1 = std::min(d, r0 + chunk);
                        for (int r = r0; r < r1; ++r)
                            q[r] = dot_int8_row(av.wq_q + (size_t)r * d, av.wq_s[r], h_buf.data(), d);
                    });
                } else {
                    for (int r = 0; r < d; ++r) q[r] = dot_int8_row(av.wq_q + (size_t)r * d, av.wq_s[r], h_buf.data(), d);
                }
                for (int r = 0; r < hd; ++r) k[r] = dot_int8_row(av.wk_q + (size_t)r * d, av.wk_s[r], h_buf.data(), d);
                for (int r = 0; r < hd; ++r) v[r] = dot_int8_row(av.wv_q + (size_t)r * d, av.wv_s[r], h_buf.data(), d);
                bytes_read_attn += (uint64_t)(2ULL * d * d + 2ULL * hd * d) + (uint64_t)(2 * d + 2 * hd) * 4;

                for (int qh = 0; qh < n_q; ++qh) rmsnorm_weighted(q.data() + qh * hd, av.q_norm_w, q.data() + qh * hd, hd);
                rmsnorm_weighted(k.data(), av.k_norm_w, k.data(), hd);

                for (int p = 0; p < hd / 2; ++p) {
                    float fr = float(rope_pos) * inv_freq[p];
                    float cs = std::cos(fr), sn = std::sin(fr);
                    float k0 = k[2 * p], k1 = k[2 * p + 1];
                    k[2 * p] = k0 * cs - k1 * sn;
                    k[2 * p + 1] = k0 * sn + k1 * cs;
                    for (int qh = 0; qh < n_q; ++qh) {
                        float* qp = q.data() + qh * hd;
                        float q0 = qp[2 * p], q1 = qp[2 * p + 1];
                        qp[2 * p] = q0 * cs - q1 * sn;
                        qp[2 * p + 1] = q0 * sn + q1 * cs;
                    }
                }

                // Append to KV cache (drop oldest slot if full)
                int pos = kv_len;
                if (pos >= max_ctx) {
                    std::memmove(k_fp16[slot].data(), k_fp16[slot].data() + hd, (size_t)(max_ctx - 1) * hd * 2);
                    std::memmove(v_fp16[slot].data(), v_fp16[slot].data() + hd, (size_t)(max_ctx - 1) * hd * 2);
                    if (use_fp32_kv) {
                        std::memmove(k_fp32[slot].data(), k_fp32[slot].data() + hd, (size_t)(max_ctx - 1) * hd * 4);
                        std::memmove(v_fp32[slot].data(), v_fp32[slot].data() + hd, (size_t)(max_ctx - 1) * hd * 4);
                    }
                    std::memmove(k_rht2[slot].data(), k_rht2[slot].data() + (hd / 4), (size_t)(max_ctx - 1) * (hd / 4));
                    std::memmove(k_norm16[slot].data(), k_norm16[slot].data() + 1, (size_t)(max_ctx - 1) * 2);
                    pos = max_ctx - 1;
                }
                const int cur_len = pos + 1;
                if (use_fp32_kv) {
                    std::memcpy(k_fp32[slot].data() + (size_t)pos * hd, k.data(), (size_t)hd * 4);
                    std::memcpy(v_fp32[slot].data() + (size_t)pos * hd, v.data(), (size_t)hd * 4);
                } else {
                    uint16_t* kdst = k_fp16[slot].data() + (size_t)pos * hd;
                    uint16_t* vdst = v_fp16[slot].data() + (size_t)pos * hd;
                    for (int i = 0; i < hd; ++i) {
                        kdst[i] = f32_to_fp16(k[i]);
                        vdst[i] = f32_to_fp16(v[i]);
                    }
                }
                if (use_rht_kv) encode_rht2_kv(slot, pos, k.data());

                // Choose attended positions: dense OR (W_loc + top-K_fetch from 2-bit RHT sketch)
                const int w_loc = (int)H.w_loc, k_fetch = (int)H.k_fetch;
                const bool need_sparse_kv = use_rht_kv && (cur_len > w_loc + k_fetch);
                if (need_sparse_kv) {
                    const int n_rem = cur_len - w_loc;
                    bytes_read_kv += (uint64_t)n_rem * ((hd / 4) + 2);
                    for (int qh = 0; qh < n_q; ++qh) {
                        rht_block64(q.data() + qh * hd, m.kv_signs, q_rot.data() + qh * hd, hd);
                    }
                    const float inv_sqrt_hd = 1.0f / std::sqrt(float(hd));
                    for (int j = 0; j < n_rem; ++j) {
                        const uint8_t* pk = k_rht2[slot].data() + (size_t)j * (hd / 4);
                        const float nm = fp16_to_f32(k_norm16[slot][j]) * inv_sqrt_hd;
                        float best_q = -1e30f;
                        for (int qh = 0; qh < n_q; ++qh) {
                            const float* qr = q_rot.data() + qh * hd;
                            float dot = 0.0f;
                            for (int bi = 0; bi < hd / 4; ++bi) {
                                uint8_t b = pk[bi];
                                dot += qr[4 * bi + 0] * LLOYD2_C[b & 3]
                                     + qr[4 * bi + 1] * LLOYD2_C[(b >> 2) & 3]
                                     + qr[4 * bi + 2] * LLOYD2_C[(b >> 4) & 3]
                                     + qr[4 * bi + 3] * LLOYD2_C[(b >> 6) & 3];
                            }
                            if (dot > best_q) best_q = dot;
                        }
                        sort_buf[j] = {best_q * nm, j};
                    }
                    std::partial_sort(sort_buf.begin(), sort_buf.begin() + k_fetch, sort_buf.begin() + n_rem,
                                      [](const auto& a, const auto& b) { return a.first > b.first; });
                    std::fill(fetch_flag.begin(), fetch_flag.begin() + cur_len, 0);
                    for (int j = n_rem; j < cur_len; ++j) fetch_flag[j] = 1;
                    for (int i = 0; i < k_fetch; ++i) fetch_flag[sort_buf[i].second] = 1;
                    bytes_read_kv += (uint64_t)(w_loc + k_fetch) * (2 * hd * 2);
                } else {
                    bytes_read_kv += (uint64_t)cur_len * (2 * hd * 2);
                }

                // Exact K,V attention on selected slots (FP32 for DPR6 parity, FP16 for fast inference)
                for (int qh = 0; qh < n_q; ++qh) {
                    const float* qp = q.data() + qh * hd;
                    float mx = -1e30f;
                    for (int j = 0; j < cur_len; ++j) {
                        if (need_sparse_kv && !fetch_flag[j]) { sc_buf[j] = -1e30f; continue; }
                        float dot = 0.0f;
                        if (use_fp32_kv) {
                            const float* kj = k_fp32[slot].data() + (size_t)j * hd;
                            for (int i = 0; i < hd; ++i) dot += qp[i] * kj[i];
                        } else {
                            const uint16_t* kj = k_fp16[slot].data() + (size_t)j * hd;
                            for (int i = 0; i < hd; ++i) dot += qp[i] * fp16_to_f32(kj[i]);
                        }
                        float s = dot * a_scale;
                        sc_buf[j] = s;
                        if (s > mx) mx = s;
                    }
                    float sm = 0.0f;
                    for (int j = 0; j < cur_len; ++j) {
                        if (need_sparse_kv && !fetch_flag[j]) { pr_buf[j] = 0.0f; continue; }
                        float e = std::exp(sc_buf[j] - mx);
                        pr_buf[j] = e;
                        sm += e;
                    }
                    float inv_sm = 1.0f / sm;
                    float* op = ao.data() + qh * hd;
                    std::fill(op, op + hd, 0.0f);
                    for (int j = 0; j < cur_len; ++j) {
                        float pj = pr_buf[j] * inv_sm;
                        if (pj == 0.0f) continue;
                        if (use_fp32_kv) {
                            const float* vj = v_fp32[slot].data() + (size_t)j * hd;
                            for (int i = 0; i < hd; ++i) op[i] += pj * vj[i];
                        } else {
                            const uint16_t* vj = v_fp16[slot].data() + (size_t)j * hd;
                            for (int i = 0; i < hd; ++i) op[i] += pj * fp16_to_f32(vj[i]);
                        }
                    }
                }
                if (pool) {
                    const int nt = pool->n_threads;
                    const int chunk = (d + nt - 1) / nt;
                    pool->run([&](int tid) {
                        int r0 = tid * chunk, r1 = std::min(d, r0 + chunk);
                        for (int r = r0; r < r1; ++r)
                            x[r] += av.gamma_attn[r] * dot_int8_row(av.wo_q + (size_t)r * d, av.wo_s[r], ao.data(), d);
                    });
                } else {
                    for (int r = 0; r < d; ++r) {
                        x[r] += av.gamma_attn[r] * dot_int8_row(av.wo_q + (size_t)r * d, av.wo_s[r], ao.data(), d);
                    }
                }
            }

            // Stage A: Rotary-Decay state mixer (all L=12 layers)
            float* sl = states.data() + (size_t)l * d;
            const float* wd = m.w_decay + (size_t)l * (d / 2);
            for (int p = 0; p < d / 2; ++p) {
                float lam = 1.0f / (1.0f + std::exp(-wd[p]));
                float s0 = sl[2 * p], s1 = sl[2 * p + 1];
                float r0 = s0 * mcos[p] - s1 * msin[p];
                float r1 = s0 * msin[p] + s1 * mcos[p];
                sl[2 * p] = lam * r0 + (1.0f - lam) * x[2 * p];
                sl[2 * p + 1] = lam * r1 + (1.0f - lam) * x[2 * p + 1];
            }

            // Stage B: Centering + weightless RMSNorm
            const float* mul = m.mu + (size_t)l * d;
            for (int i = 0; i < d; ++i) tmp_d[i] = sl[i] - mul[i];
            rmsnorm_weightless(tmp_d.data(), st.data(), d);

            // Stage C: Bit-packed Rademacher SimHash compasses + INT4 micro-blocks
            std::fill(acc.begin(), acc.end(), 0.0f);
            const size_t c_row_bytes = (size_t)d / 8;
            const size_t c_bank_bytes = (size_t)B * c_row_bytes;
            for (int ki = 0; ki < ak; ++ki) {
                const uint8_t* cb = m.compass + ((size_t)l * H.K_max + ki) * c_bank_bytes;
                const float* tk = m.tau + ((size_t)l * H.K_max + ki) * B;
                int idx = 0;
                for (int bi = 0; bi < B; ++bi) {
                    const uint8_t* cr = cb + (size_t)bi * c_row_bytes;
                    float dot = dot_compass_bits(cr, st.data(), c_row_bytes);
                    if (dot > tk[bi]) idx |= (1 << bi);
                }
                last_routing[(size_t)l * H.K_max + ki] = idx;

                const uint8_t* bpk = nullptr;
                const uint16_t* bsc = nullptr;
                m.block_ptrs(l, ki, idx, bpk, bsc);
                bytes_read_sparse += (uint64_t)(m.blk_pk_bytes + m.blk_sc_bytes);
                const size_t r_pk = (size_t)d / 2;
                const size_t r_sc = (size_t)d / 64;
                for (int r = 0; r < mm; ++r) {
                    pre_m[r] = silu_f32(dot_int4_gs64(bpk + (size_t)r * r_pk, bsc + (size_t)r * r_sc, st.data(), d));
                }
                // Fused NEON V^T accumulation (V^T rows start at row m)
                const uint8_t* vt_pk = bpk + (size_t)mm * r_pk;
                const uint16_t* vt_sc = bsc + (size_t)mm * r_sc;
                for (int r = 0; r < mm; ++r) {
                    axpy_int4_gs64(vt_pk + (size_t)r * r_pk, vt_sc + (size_t)r * r_sc, pre_m[r], acc.data(), d);
                }
            }

            // Stage D: Gating + Anti-Thrashing residual chaining
            const float* wg = m.w_gate + (size_t)l * d;
            const float* bg = m.b_gate + (size_t)l * d;
            const float* gm = m.gamma + (size_t)l * d;
            for (int i = 0; i < d; ++i) {
                float gv = 1.0f / (1.0f + std::exp(-(wg[i] * st[i] + bg[i])));
                dx[i] = silu_f32(acc[i] * inv_sqrt_k) * gv;
            }
            rmsnorm_weightless(dx.data(), tmp_d.data(), d);
            for (int i = 0; i < d; ++i) x[i] += gm[i] * tmp_d[i];
        }

        // Advance KV length after all layers read same cur_len
        if (kv_len < max_ctx) ++kv_len;
        ++rope_pos;

        // Final RMSNorm
        rmsnorm_weighted(x.data(), m.norm_final_w, tmp_d.data(), d);
        const int ng_full = cc / 64;
        const int tail_d = d - cc;
        float tail_xs = 1.0f;
        float pref_xs_i8 = 1.0f;
        if (m.head_prefix_int8) {
            if (use_hybrid_head) {
                pref_xs_i8 = quantize_act_q8(tmp_d.data(), head_xq_p.data(), cc);
                tail_xs = quantize_act_q8(tmp_d.data() + cc, head_xq_t.data(), tail_d);
            }
        } else {
            // Apply RHT once to prefix [0..c_cutie] -> <RHT(x), RHT(w)> == <x, w> (no unpack!)
            rht_block64(tmp_d.data(), m.head_signs, tmp_rht.data(), cc);
            if (use_hybrid_head) {
                for (int g = 0; g < ng_full; ++g)
                    head_xs_p[g] = quantize_act_q8(tmp_rht.data() + g * 64, head_xq_p.data() + g * 64, 64);
                tail_xs = quantize_act_q8(tmp_d.data() + cc, head_xq_t.data(), tail_d);
            }
        }
        auto score_prefix = [&](int vi, int c_use) -> float {
            if (m.head_prefix_int8) {
                return use_hybrid_head
                    ? dot_int8_q8_sdot(m.hp_q8 + (size_t)vi * cc, m.hp_s8[vi], head_xq_p.data(), pref_xs_i8, c_use)
                    : dot_int8_row(m.hp_q8 + (size_t)vi * cc, m.hp_s8[vi], tmp_d.data(), c_use);
            }
            return use_hybrid_head
                ? dot_int4_gs64_sdot(m.hp_pk + (size_t)vi * (cc / 2), m.hp_sc + (size_t)vi * ng_full, head_xq_p.data(), head_xs_p.data(), c_use)
                : dot_int4_gs64(m.hp_pk + (size_t)vi * (cc / 2), m.hp_sc + (size_t)vi * ng_full, tmp_rht.data(), c_use);
        };
        auto score_head_range = [&](int v0, int v1, int c_use, float g_c, bool write_logits) {
            for (int vi = v0; vi < v1; ++vi) {
                float s_p = score_prefix(vi, c_use);
                if (write_logits) {
                    float s_t = use_hybrid_head
                        ? dot_int8_q8_sdot(m.ht_q + (size_t)vi * tail_d, m.ht_sc[vi], head_xq_t.data(), tail_xs, tail_d)
                        : dot_int8_row(m.ht_q + (size_t)vi * tail_d, m.ht_sc[vi], tmp_d.data() + cc, tail_d);
                    logits[vi] = s_p + s_t;
                } else {
                    sort_buf[vi] = {s_p * g_c, vi};
                }
            }
        };
        if (exact_head) {
            if (pool) {
                const int nt = pool->n_threads;
                const int chunk = (V + nt - 1) / nt;
                pool->run([&](int tid) {
                    int v0 = tid * chunk, v1 = std::min(V, v0 + chunk);
                    if (v0 < v1) score_head_range(v0, v1, cc, 1.0f, true);
                });
            } else {
                score_head_range(0, V, cc, 1.0f, true);
            }
            uint64_t p_row_b = m.head_prefix_int8 ? (uint64_t)(cc + 4) : (uint64_t)((cc / 2) + ng_full * 2);
            bytes_read_head += (uint64_t)V * (p_row_b + tail_d + 4);
        } else {
            const int c_use = is_cutie ? cc : cl;
            const int ng_use = c_use / 64;
            const int M = (shortlist_m_override > 0) ? std::min(shortlist_m_override, V) : (is_cutie ? (int)H.M_cutie : (int)H.M_lite);
            const float g_c = std::sqrt(float(d) / float(c_use));
            std::fill(logits.begin(), logits.end(), -1e30f);
            if (pool) {
                const int nt = pool->n_threads;
                const int chunk = (V + nt - 1) / nt;
                pool->run([&](int tid) {
                    int v0 = tid * chunk, v1 = std::min(V, v0 + chunk);
                    if (v0 < v1) score_head_range(v0, v1, c_use, g_c, false);
                });
            } else {
                score_head_range(0, V, c_use, g_c, false);
            }
            std::partial_sort(sort_buf.begin(), sort_buf.begin() + M, sort_buf.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            bytes_read_head += (uint64_t)V * (m.head_prefix_int8 ? (uint64_t)(c_use + 4) : (uint64_t)((c_use / 2) + ng_use * 2));
            const int rem_p = cc - c_use;
            const int rem_ng = rem_p / 64;
            for (int i = 0; i < M; ++i) {
                int vi = sort_buf[i].second;
                float s_p = sort_buf[i].first / g_c;
                if (rem_p > 0) {
                    if (m.head_prefix_int8) {
                        s_p += use_hybrid_head
                            ? dot_int8_q8_sdot(m.hp_q8 + (size_t)vi * cc + c_use, m.hp_s8[vi], head_xq_p.data() + c_use, pref_xs_i8, rem_p)
                            : dot_int8_row(m.hp_q8 + (size_t)vi * cc + c_use, m.hp_s8[vi], tmp_d.data() + c_use, rem_p);
                    } else {
                        s_p += use_hybrid_head
                            ? dot_int4_gs64_sdot(m.hp_pk + (size_t)vi * (cc / 2) + (c_use / 2), m.hp_sc + (size_t)vi * ng_full + ng_use, head_xq_p.data() + c_use, head_xs_p.data() + ng_use, rem_p)
                            : dot_int4_gs64(m.hp_pk + (size_t)vi * (cc / 2) + (c_use / 2), m.hp_sc + (size_t)vi * ng_full + ng_use, tmp_rht.data() + c_use, rem_p);
                    }
                }
                float s_t = use_hybrid_head
                    ? dot_int8_q8_sdot(m.ht_q + (size_t)vi * tail_d, m.ht_sc[vi], head_xq_t.data(), tail_xs, tail_d)
                    : dot_int8_row(m.ht_q + (size_t)vi * tail_d, m.ht_sc[vi], tmp_d.data() + cc, tail_d);
                logits[vi] = s_p + s_t;
            }
            uint64_t rem_b = m.head_prefix_int8 ? (uint64_t)rem_p : (uint64_t)((rem_p / 2) + rem_ng * 2);
            bytes_read_head += (uint64_t)M * (rem_b + tail_d + 4);
        }
    }
};

static int sample_token(
    std::vector<float>& logits, const std::vector<int>& hist,
    float temp, int top_k, float top_p, float rep_pen, SplitMix64& rng
) {
    const int V = (int)logits.size();
    if (rep_pen > 1.0f && !hist.empty()) {
        int start = std::max(0, (int)hist.size() - 64);
        for (int i = start; i < (int)hist.size(); ++i) {
            int t = hist[i];
            if (t >= 0 && t < V && logits[t] > -1e20f) {
                logits[t] = (logits[t] > 0.0f) ? (logits[t] / rep_pen) : (logits[t] * rep_pen);
            }
        }
    }
    if (temp <= 1e-5f) {
        int best = 0; float bv = logits[0];
        for (int i = 1; i < V; ++i) if (logits[i] > bv) { bv = logits[i]; best = i; }
        return best;
    }
    std::vector<std::pair<float, int>> cand;
    cand.reserve(std::min(V, std::max(top_k, 64)));
    for (int i = 0; i < V; ++i) if (logits[i] > -1e20f) cand.push_back({logits[i], i});
    if (cand.empty()) return 0;
    int kk = (top_k > 0) ? std::min(top_k, (int)cand.size()) : (int)cand.size();
    std::partial_sort(cand.begin(), cand.begin() + kk, cand.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    cand.resize(kk);
    float mx = cand[0].first, sm = 0.0f;
    for (auto& p : cand) { p.first = std::exp((p.first - mx) / temp); sm += p.first; }
    for (auto& p : cand) p.first /= sm;
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f; size_t keep = 1;
        for (size_t i = 0; i < cand.size(); ++i) {
            cum += cand[i].first;
            keep = i + 1;
            if (cum >= top_p) break;
        }
        cand.resize(keep);
        sm = 0.0f; for (auto& p : cand) sm += p.first;
        for (auto& p : cand) p.first /= sm;
    }
    float u = rng.next_f01(), cum = 0.0f;
    for (auto& p : cand) { cum += p.first; if (u <= cum) return p.second; }
    return cand[0].second;
}

static bool run_parity(const DrishiV09Model& model, const std::string& ppath, bool use_hybrid_head) {
    FILE* fp = std::fopen(ppath.c_str(), "rb");
    if (!fp) { std::perror("fopen parity"); return false; }
    Dpr6Header ph{};
    if (std::fread(&ph, sizeof(ph), 1, fp) != 1 || std::memcmp(ph.magic, "DPR6", 4) != 0) {
        std::fprintf(stderr, "Invalid DPR6 parity file\n"); std::fclose(fp); return false;
    }
    std::vector<int32_t> toks(ph.n_tokens);
    if (std::fread(toks.data(), 4, ph.n_tokens, fp) != ph.n_tokens) { std::fclose(fp); return false; }

    bool all_ok = true;
    for (int ti = 0; ti < 2; ++ti) {
        const bool is_cutie = (ti == 0);
        const int ak = is_cutie ? (int)ph.K_max : (int)ph.K_lite;
        std::vector<int32_t> ref_idx((size_t)ph.n_tokens * ph.L * ak);
        std::vector<float> ref_log((size_t)ph.n_tokens * ph.vocab);
        if (std::fread(ref_idx.data(), 4, ref_idx.size(), fp) != ref_idx.size() ||
            std::fread(ref_log.data(), 4, ref_log.size(), fp) != ref_log.size()) {
            std::fclose(fp); return false;
        }
        RuntimeEngine eng(model, (int)ph.n_tokens + 16);
        eng.use_rht_kv = false;
        eng.use_fp32_kv = true;
        eng.use_hybrid_head = use_hybrid_head;
        int idx_mismatch = 0;
        float max_err = 0.0f;
        for (uint32_t t = 0; t < ph.n_tokens; ++t) {
            int prev = (t > 0) ? toks[t - 1] : -1;
            eng.forward_token(toks[t], is_cutie, true, 0, true, prev);
            for (uint32_t l = 0; l < ph.L; ++l) {
                for (int ki = 0; ki < ak; ++ki) {
                    int got = eng.last_routing[(size_t)l * ph.K_max + ki];
                    int exp = ref_idx[((size_t)t * ph.L + l) * ak + ki];
                    if (got != exp) ++idx_mismatch;
                }
            }
            for (uint32_t v = 0; v < ph.vocab; ++v) {
                float e = std::fabs(eng.logits[v] - ref_log[(size_t)t * ph.vocab + v]);
                if (e > max_err) max_err = e;
            }
        }
        bool ok = (idx_mismatch == 0 && (use_hybrid_head ? max_err < 0.25f : max_err < 1e-4f));
        if (!ok) all_ok = false;
        std::printf("[PARITY %s %s] idx_mismatch=%d max_err=%.3e -> %s\n",
                    is_cutie ? "CUTIE" : "LITE ", use_hybrid_head ? "HYB" : "F32", idx_mismatch, max_err, ok ? "PASS" : "FAIL");
    }
    std::fclose(fp);
    return all_ok;
}

int main(int argc, char** argv) {
    std::string model_path, parity_path, prompt_ids_str, mode = "cutie", head = "matryoshka", kv_mode = "rht2", kernel = "hybrid";
    bool do_bench = false, prewarm = true;
    int bench_toks = 256, warmup = 32, max_new = 64, shortlist_m = 0, top_k = 40, threads = 1;
    float temp = 0.0f, top_p = 0.9f, rep_pen = 1.0f;
    uint64_t seed = 12122026ULL;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--parity" && i + 1 < argc) parity_path = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--head" && i + 1 < argc) head = argv[++i];
        else if (a == "--exact-head") head = "exact";
        else if (a == "--kv-mode" && i + 1 < argc) kv_mode = argv[++i];
        else if (a == "--kernel" && i + 1 < argc) kernel = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::max(1, std::atoi(argv[++i]));
        else if (a == "--shortlist-m" && i + 1 < argc) shortlist_m = std::atoi(argv[++i]);
        else if (a == "--bench") do_bench = true;
        else if (a == "--tokens" && i + 1 < argc) bench_toks = std::atoi(argv[++i]);
        else if (a == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
        else if (a == "--prompt-ids" && i + 1 < argc) prompt_ids_str = argv[++i];
        else if (a == "--max-new" && i + 1 < argc) max_new = std::atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = (float)std::atof(argv[++i]);
        else if (a == "--top-k" && i + 1 < argc) top_k = std::atoi(argv[++i]);
        else if (a == "--top-p" && i + 1 < argc) top_p = (float)std::atof(argv[++i]);
        else if (a == "--rep-penalty" && i + 1 < argc) rep_pen = (float)std::atof(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = (uint64_t)std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--no-prewarm") prewarm = false;
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: drishi_v09 --model drishi_v09_stage1.drishi [--parity p.bin | --bench | --prompt-ids ...]\n");
        return 1;
    }
    DrishiV09Model model;
    if (!model.load(model_path)) return 2;
    std::printf("Drishiシ v0.9 (DRSH v6) | V=%u d=%u L=%u K=%u/%u m=%u | tokhash=%016llx | size=%.2f MB\n",
                model.h->vocab, model.h->d, model.h->L, model.h->K_max, model.h->K_lite, model.h->m,
                (unsigned long long)model.h->tok_sha256_prefix, double(model.file_size) / 1e6);

    if (!parity_path.empty()) {
        bool ok_f32 = run_parity(model, parity_path, false);
        bool ok_hyb = run_parity(model, parity_path, true);
        return (ok_f32 && ok_hyb) ? 0 : 3;
    }

    if (prewarm) model.prewarm();

    if (do_bench) {
        const bool is_cutie = (mode == "cutie");
        const bool exact_h = (head == "exact");
        RuntimeEngine eng(model, warmup + bench_toks + 64);
        eng.use_rht_kv = (kv_mode == "rht2");
        eng.use_hybrid_head = (kernel == "hybrid");
        eng.set_threads(threads);
        int prev = -1;
        for (int i = 0; i < warmup; ++i) {
            int tok = 10 + (i * 17) % (int)(model.h->vocab - 16);
            eng.forward_token(tok, is_cutie, exact_h, shortlist_m, false, prev);
            prev = tok;
        }
        eng.reset_stats();
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < bench_toks; ++i) {
            int tok = 20 + (i * 31) % (int)(model.h->vocab - 16);
            eng.forward_token(tok, is_cutie, exact_h, shortlist_m, false, prev);
            prev = tok;
        }
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double ms_tok = ms / bench_toks;
        double tps = 1000.0 / ms_tok;
        double sp_kb = double(eng.bytes_read_sparse) / (1024.0 * bench_toks);
        double at_kb = double(eng.bytes_read_attn) / (1024.0 * bench_toks);
        double hd_kb = double(eng.bytes_read_head) / (1024.0 * bench_toks);
        double kv_kb = double(eng.bytes_read_kv) / (1024.0 * bench_toks);
        std::printf("[BENCH] mode=%s head=%s kv=%s kern=%s T=%d | %.2f ms/tok | %.1f tok/s | read=%.1f KiB/tok (sp=%.1f at=%.1f hd=%.1f kv=%.1f)\n",
                    mode.c_str(), head.c_str(), kv_mode.c_str(), kernel.c_str(), threads, ms_tok, tps,
                    sp_kb + at_kb + hd_kb + kv_kb, sp_kb, at_kb, hd_kb, kv_kb);
        return 0;
    }

    if (!prompt_ids_str.empty()) {
        std::vector<int> prompt;
        std::stringstream ss(prompt_ids_str);
        std::string item;
        while (std::getline(ss, item, ',')) if (!item.empty()) prompt.push_back(std::atoi(item.c_str()));
        const bool is_cutie = (mode == "cutie");
        const bool exact_h = (head == "exact");
        RuntimeEngine eng(model, (int)prompt.size() + max_new + 64);
        eng.use_rht_kv = (kv_mode == "rht2");
        eng.use_hybrid_head = (kernel == "hybrid");
        eng.set_threads(threads);
        SplitMix64 rng(seed);
        int prev = -1;
        for (int t : prompt) { eng.forward_token(t, is_cutie, exact_h, shortlist_m, true, prev); prev = t; }
        std::vector<int> hist = prompt;
        for (int step = 0; step < max_new; ++step) {
            int nxt = sample_token(eng.logits, hist, temp, top_k, top_p, rep_pen, rng);
            if (step > 0) std::printf(",");
            std::printf("%d", nxt);
            std::fflush(stdout);
            if (nxt == (int)model.h->eos_id) break;
            hist.push_back(nxt);
            eng.forward_token(nxt, is_cutie, exact_h, shortlist_m, true, prev);
            prev = nxt;
        }
        std::printf("\n");
        return 0;
    }
    return 0;
}
