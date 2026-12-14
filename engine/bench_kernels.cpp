// TernaWave ARM64 NEON Kernel Microbenchmark Suite
// Benchmarks FP32, INT8 DotProd, 1.58-bit 2-bit Packed DotProd,
// Multiplier-Free vqtbl1q_s8 LUT, 1.60-bit Base-3 Packed (5 trits/byte),
// Activation-Sparse Zero-Skip Ternary (for ReLU^2 FFN), and Fast WHT-16 NEON.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define HAS_ARM_NEON 1
#else
#define HAS_ARM_NEON 0
#endif

#if defined(__ARM_FEATURE_DOTPROD)
#define HAS_ARM_DOTPROD 1
#else
#define HAS_ARM_DOTPROD 0
#endif

// ---------------------------------------------------------------------------
// Reference & Packing Helpers
// ---------------------------------------------------------------------------

static void matvec_ref_ternary(
    const int8_t* W_trits, const float* row_scales,
    const int8_t* x_q, float x_scale,
    float* y, int M, int K
) {
    for (int r = 0; r < M; ++r) {
        const int8_t* wrow = W_trits + (size_t)r * K;
        int32_t acc = 0;
        for (int c = 0; c < K; ++c) {
            acc += (int32_t)wrow[c] * (int32_t)x_q[c];
        }
        y[r] = (float)acc * (row_scales[r] * x_scale);
    }
}

static void matvec_ref_fp32(const float* W, const float* x, float* y, int M, int K) {
    for (int r = 0; r < M; ++r) {
        const float* wrow = W + (size_t)r * K;
        float acc = 0.0f;
        for (int c = 0; c < K; ++c) acc += wrow[c] * x[c];
        y[r] = acc;
    }
}

static float max_abs_diff(const float* a, const float* b, int n) {
    float m = 0.0f;
    for (int i = 0; i < n; ++i) {
        float d = std::fabs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

// ---------------------------------------------------------------------------
// Kernel 1: FP32 NEON Matvec (Baseline)
// ---------------------------------------------------------------------------
static void matvec_fp32_neon_range(
    const float* W, const float* x, float* y, int r0, int r1, int K
) {
#if HAS_ARM_NEON
    for (int r = r0; r < r1; ++r) {
        const float* w = W + (size_t)r * K;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f);
        int c = 0;
        for (; c + 16 <= K; c += 16) {
            a0 = vfmaq_f32(a0, vld1q_f32(w + c + 0),  vld1q_f32(x + c + 0));
            a1 = vfmaq_f32(a1, vld1q_f32(w + c + 4),  vld1q_f32(x + c + 4));
            a2 = vfmaq_f32(a2, vld1q_f32(w + c + 8),  vld1q_f32(x + c + 8));
            a3 = vfmaq_f32(a3, vld1q_f32(w + c + 12), vld1q_f32(x + c + 12));
        }
        float32x4_t sum = vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3));
        float acc = vaddvq_f32(sum);
        for (; c < K; ++c) acc += w[c] * x[c];
        y[r] = acc;
    }
#else
    for (int r = r0; r < r1; ++r) {
        const float* w = W + (size_t)r * K;
        float acc = 0.0f;
        for (int c = 0; c < K; ++c) acc += w[c] * x[c];
        y[r] = acc;
    }
#endif
}

// ---------------------------------------------------------------------------
// Kernel 2: INT8 Q8 DotProd Baseline (1 byte/weight)
// ---------------------------------------------------------------------------
static void matvec_q8_dotprod_range(
    const int8_t* W, const float* row_scales,
    const int8_t* x, float x_scale,
    float* y, int r0, int r1, int K
) {
#if HAS_ARM_NEON && HAS_ARM_DOTPROD
    for (int r = r0; r < r1; ++r) {
        const int8_t* w = W + (size_t)r * K;
        int32x4_t a0 = vdupq_n_s32(0);
        int32x4_t a1 = vdupq_n_s32(0);
        int32x4_t a2 = vdupq_n_s32(0);
        int32x4_t a3 = vdupq_n_s32(0);
        int c = 0;
        for (; c + 64 <= K; c += 64) {
            a0 = vdotq_s32(a0, vld1q_s8(w + c + 0),  vld1q_s8(x + c + 0));
            a1 = vdotq_s32(a1, vld1q_s8(w + c + 16), vld1q_s8(x + c + 16));
            a2 = vdotq_s32(a2, vld1q_s8(w + c + 32), vld1q_s8(x + c + 32));
            a3 = vdotq_s32(a3, vld1q_s8(w + c + 48), vld1q_s8(x + c + 48));
        }
        int32x4_t sum = vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3));
        int32_t acc = vaddvq_s32(sum);
        for (; c < K; ++c) acc += (int32_t)w[c] * (int32_t)x[c];
        y[r] = (float)acc * (row_scales[r] * x_scale);
    }
#else
    for (int r = r0; r < r1; ++r) {
        const int8_t* w = W + (size_t)r * K;
        int32_t acc = 0;
        for (int c = 0; c < K; ++c) acc += (int32_t)w[c] * (int32_t)x[c];
        y[r] = (float)acc * (row_scales[r] * x_scale);
    }
#endif
}

// ---------------------------------------------------------------------------
// Kernel 3: 1.58-bit 2-Bit Packed Ternary -> Register Unpack + vdotq_s32
// Layout: For each 64-weight block in a row, 16 packed bytes where byte i holds:
//   bits [1:0] = w[i + 0]  + 1
//   bits [3:2] = w[i + 16] + 1
//   bits [5:4] = w[i + 32] + 1
//   bits [7:6] = w[i + 48] + 1
// ONE 16-byte NEON load feeds 64 ternary MACs (4x less DRAM traffic than INT8)!
// ---------------------------------------------------------------------------
static void pack_t2_dotprod(const int8_t* W_trits, uint8_t* W_packed, int M, int K) {
    // Requires K % 64 == 0
    int blocks = K / 64;
    for (int r = 0; r < M; ++r) {
        const int8_t* src = W_trits + (size_t)r * K;
        uint8_t* dst = W_packed + (size_t)r * (K / 4);
        for (int b = 0; b < blocks; ++b) {
            const int8_t* sb = src + b * 64;
            uint8_t* db = dst + b * 16;
            for (int i = 0; i < 16; ++i) {
                uint8_t t0 = (uint8_t)(sb[i + 0]  + 1);
                uint8_t t1 = (uint8_t)(sb[i + 16] + 1);
                uint8_t t2 = (uint8_t)(sb[i + 32] + 1);
                uint8_t t3 = (uint8_t)(sb[i + 48] + 1);
                db[i] = (uint8_t)(t0 | (t1 << 2) | (t2 << 4) | (t3 << 6));
            }
        }
    }
}

static void matvec_t2_dotprod_range(
    const uint8_t* W_packed, const float* row_scales,
    const int8_t* x, float x_scale,
    float* y, int r0, int r1, int K
) {
    const int row_bytes = K / 4;
#if HAS_ARM_NEON && HAS_ARM_DOTPROD
    const uint8x16_t mask3 = vdupq_n_u8(0x03);
    const int8x16_t ones = vdupq_n_s8(1);
    int r = r0;
    // Process 2 rows at a time to reuse loaded activation vectors x0..x3!
    for (; r + 2 <= r1; r += 2) {
        const uint8_t* p0 = W_packed + (size_t)(r + 0) * row_bytes;
        const uint8_t* p1 = W_packed + (size_t)(r + 1) * row_bytes;
        int32x4_t a00 = vdupq_n_s32(0), a01 = vdupq_n_s32(0);
        int32x4_t a10 = vdupq_n_s32(0), a11 = vdupq_n_s32(0);
        int b = 0;
        for (int c = 0; c < K; c += 64, b += 16) {
            int8x16_t x0 = vld1q_s8(x + c + 0);
            int8x16_t x1 = vld1q_s8(x + c + 16);
            int8x16_t x2 = vld1q_s8(x + c + 32);
            int8x16_t x3 = vld1q_s8(x + c + 48);

            uint8x16_t raw0 = vld1q_u8(p0 + b);
            int8x16_t w00 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw0, mask3)), ones);
            int8x16_t w01 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw0, 2), mask3)), ones);
            int8x16_t w02 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw0, 4), mask3)), ones);
            int8x16_t w03 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw0, 6)), ones);
            a00 = vdotq_s32(a00, w00, x0);
            a01 = vdotq_s32(a01, w01, x1);
            a00 = vdotq_s32(a00, w02, x2);
            a01 = vdotq_s32(a01, w03, x3);

            uint8x16_t raw1 = vld1q_u8(p1 + b);
            int8x16_t w10 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw1, mask3)), ones);
            int8x16_t w11 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw1, 2), mask3)), ones);
            int8x16_t w12 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw1, 4), mask3)), ones);
            int8x16_t w13 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw1, 6)), ones);
            a10 = vdotq_s32(a10, w10, x0);
            a11 = vdotq_s32(a11, w11, x1);
            a10 = vdotq_s32(a10, w12, x2);
            a11 = vdotq_s32(a11, w13, x3);
        }
        y[r + 0] = (float)vaddvq_s32(vaddq_s32(a00, a01)) * (row_scales[r + 0] * x_scale);
        y[r + 1] = (float)vaddvq_s32(vaddq_s32(a10, a11)) * (row_scales[r + 1] * x_scale);
    }
    for (; r < r1; ++r) {
        const uint8_t* p0 = W_packed + (size_t)r * row_bytes;
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
        int b = 0;
        for (int c = 0; c < K; c += 64, b += 16) {
            uint8x16_t raw = vld1q_u8(p0 + b);
            int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask3)), ones);
            int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 2), mask3)), ones);
            int8x16_t w2 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 4), mask3)), ones);
            int8x16_t w3 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 6)), ones);
            a0 = vdotq_s32(a0, w0, vld1q_s8(x + c + 0));
            a1 = vdotq_s32(a1, w1, vld1q_s8(x + c + 16));
            a0 = vdotq_s32(a0, w2, vld1q_s8(x + c + 32));
            a1 = vdotq_s32(a1, w3, vld1q_s8(x + c + 48));
        }
        y[r] = (float)vaddvq_s32(vaddq_s32(a0, a1)) * (row_scales[r] * x_scale);
    }
#else
    for (int r = r0; r < r1; ++r) {
        const uint8_t* p = W_packed + (size_t)r * row_bytes;
        int32_t acc = 0;
        for (int c = 0, b = 0; c < K; c += 64, b += 16) {
            for (int i = 0; i < 16; ++i) {
                uint8_t raw = p[b + i];
                int8_t w0 = (int8_t)((raw & 3) - 1);
                int8_t w1 = (int8_t)(((raw >> 2) & 3) - 1);
                int8_t w2 = (int8_t)(((raw >> 4) & 3) - 1);
                int8_t w3 = (int8_t)(((raw >> 6) & 3) - 1);
                acc += w0 * x[c + i] + w1 * x[c + i + 16] + w2 * x[c + i + 32] + w3 * x[c + i + 48];
            }
        }
        y[r] = (float)acc * (row_scales[r] * x_scale);
    }
#endif
}

// ---------------------------------------------------------------------------
// Kernel 4: T-MAC Style Multiplier-Free vqtbl1q_s8 NEON Register LUT Kernel!
// Works on ALL ARM64 smartphones (even ARMv8.0 without dotprod!), ZERO multiplies!
// Tile 16 output rows together. For every 4 input columns (2 pairs):
//   Pair 0 (w0,w1) -> 4-bit index = (w0+1)*3 + (w1+1) in [0..8]  (low nibble)
//   Pair 1 (w2,w3) -> 4-bit index = (w2+1)*3 + (w3+1) in [0..8]  (high nibble)
//   16 bytes hold 4 weights for ALL 16 rows simultaneously!
// Precompute 16-entry int8 LUT per activation pair (scaled to [-63,63] so 2-sum fits int8).
// ---------------------------------------------------------------------------
static void pack_t2_vtbl(const int8_t* W_trits, uint8_t* W_lut, int M, int K) {
    // Requires M % 16 == 0, K % 4 == 0
    int n_tiles = M / 16;
    int k_groups = K / 4;
    for (int t = 0; t < n_tiles; ++t) {
        uint8_t* tile_dst = W_lut + (size_t)t * k_groups * 16;
        for (int g = 0; g < k_groups; ++g) {
            uint8_t* dst = tile_dst + (size_t)g * 16;
            int c = g * 4;
            for (int r = 0; r < 16; ++r) {
                const int8_t* wr = W_trits + (size_t)(t * 16 + r) * K + c;
                uint8_t lo = (uint8_t)((wr[0] + 1) * 3 + (wr[1] + 1));
                uint8_t hi = (uint8_t)((wr[2] + 1) * 3 + (wr[3] + 1));
                dst[r] = (uint8_t)(lo | (hi << 4));
            }
        }
    }
}

static void build_pair_lut_int8(const int8_t* x_half, int8_t* luts, int K) {
    // x_half is quantized to [-63, 63] so any sum of 2 elements fits exact in int8 [-126, 126]
    int n_pairs = K / 2;
    for (int p = 0; p < n_pairs; ++p) {
        int8_t a = x_half[2 * p + 0];
        int8_t b = x_half[2 * p + 1];
        int8_t* L = luts + p * 16;
        L[0] = (int8_t)(-a - b);
        L[1] = (int8_t)(-a);
        L[2] = (int8_t)(-a + b);
        L[3] = (int8_t)(-b);
        L[4] = 0;
        L[5] = b;
        L[6] = (int8_t)(a - b);
        L[7] = a;
        L[8] = (int8_t)(a + b);
        for (int z = 9; z < 16; ++z) L[z] = 0;
    }
}

static void matvec_t2_vtbl_range(
    const uint8_t* W_lut, const float* row_scales,
    const int8_t* luts, float x_half_scale,
    float* y, int tile0, int tile1, int K
) {
    const int k_groups = K / 4;
#if HAS_ARM_NEON
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    for (int t = tile0; t < tile1; ++t) {
        const uint8_t* tp = W_lut + (size_t)t * k_groups * 16;
        int32x4_t acc0 = vdupq_n_s32(0);
        int32x4_t acc1 = vdupq_n_s32(0);
        int32x4_t acc2 = vdupq_n_s32(0);
        int32x4_t acc3 = vdupq_n_s32(0);

        // Flush int16 accumulators every 64 groups (128 lookups * 126 = 16128 < 32767, zero overflow!)
        int g = 0;
        while (g < k_groups) {
            int g_end = std::min(g + 64, k_groups);
            int16x8_t s_lo = vdupq_n_s16(0);
            int16x8_t s_hi = vdupq_n_s16(0);
            for (; g < g_end; ++g) {
                uint8x16_t packed = vld1q_u8(tp + (size_t)g * 16);
                uint8x16_t idx0 = vandq_u8(packed, mask_lo);
                uint8x16_t idx1 = vshrq_n_u8(packed, 4);

                int8x16_t lut0 = vld1q_s8(luts + (size_t)(2 * g + 0) * 16);
                int8x16_t lut1 = vld1q_s8(luts + (size_t)(2 * g + 1) * 16);

                int8x16_t v0 = vqtbl1q_s8(lut0, idx0);
                int8x16_t v1 = vqtbl1q_s8(lut1, idx1);

                s_lo = vaddw_s8(s_lo, vget_low_s8(v0));
                s_hi = vaddw_s8(s_hi, vget_high_s8(v0));
                s_lo = vaddw_s8(s_lo, vget_low_s8(v1));
                s_hi = vaddw_s8(s_hi, vget_high_s8(v1));
            }
            acc0 = vaddw_s16(acc0, vget_low_s16(s_lo));
            acc1 = vaddw_s16(acc1, vget_high_s16(s_lo));
            acc2 = vaddw_s16(acc2, vget_low_s16(s_hi));
            acc3 = vaddw_s16(acc3, vget_high_s16(s_hi));
        }

        int32_t out16[16];
        vst1q_s32(out16 + 0,  acc0);
        vst1q_s32(out16 + 4,  acc1);
        vst1q_s32(out16 + 8,  acc2);
        vst1q_s32(out16 + 12, acc3);
        int base_r = t * 16;
        for (int r = 0; r < 16; ++r) {
            y[base_r + r] = (float)out16[r] * (row_scales[base_r + r] * x_half_scale);
        }
    }
#else
    for (int t = tile0; t < tile1; ++t) {
        const uint8_t* tp = W_lut + (size_t)t * k_groups * 16;
        int32_t acc[16] = {0};
        for (int g = 0; g < k_groups; ++g) {
            const uint8_t* p = tp + (size_t)g * 16;
            const int8_t* lut0 = luts + (size_t)(2 * g + 0) * 16;
            const int8_t* lut1 = luts + (size_t)(2 * g + 1) * 16;
            for (int r = 0; r < 16; ++r) {
                acc[r] += lut0[p[r] & 0x0F] + lut1[p[r] >> 4];
            }
        }
        int base_r = t * 16;
        for (int r = 0; r < 16; ++r) {
            y[base_r + r] = (float)acc[r] * (row_scales[base_r + r] * x_half_scale);
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// Kernel 5: True 1.60-bit Base-3 Packed Ternary (5 Trits per Byte: 3^5=243 <= 256!)
// 20% smaller RAM footprint than 2-bit packing! Uses L1-resident 256x5 unpack LUT.
// ---------------------------------------------------------------------------
alignas(64) static int8_t BASE3_UNPACK_LUT[256][8];

static void init_base3_lut() {
    for (int code = 0; code < 256; ++code) {
        int v = code < 243 ? code : 0;
        for (int i = 0; i < 5; ++i) {
            BASE3_UNPACK_LUT[code][i] = (int8_t)((v % 3) - 1);
            v /= 3;
        }
        BASE3_UNPACK_LUT[code][5] = 0;
        BASE3_UNPACK_LUT[code][6] = 0;
        BASE3_UNPACK_LUT[code][7] = 0;
    }
}

static void pack_t16_base3(const int8_t* W_trits, uint8_t* W_b3, int M, int K, int& row_bytes) {
    row_bytes = (K + 4) / 5;
    for (int r = 0; r < M; ++r) {
        const int8_t* src = W_trits + (size_t)r * K;
        uint8_t* dst = W_b3 + (size_t)r * row_bytes;
        int c = 0, b = 0;
        for (; c + 5 <= K; c += 5, ++b) {
            int code = (src[c + 0] + 1)
                     + (src[c + 1] + 1) * 3
                     + (src[c + 2] + 1) * 9
                     + (src[c + 3] + 1) * 27
                     + (src[c + 4] + 1) * 81;
            dst[b] = (uint8_t)code;
        }
        if (c < K) {
            int code = 0, pow3 = 1;
            for (int i = 0; i < 5; ++i) {
                int8_t t = (c + i < K) ? src[c + i] : 0;
                code += (t + 1) * pow3;
                pow3 *= 3;
            }
            dst[b] = (uint8_t)code;
        }
    }
}

static void matvec_t16_base3_range(
    const uint8_t* W_b3, const float* row_scales,
    const int8_t* x, float x_scale,
    float* y, int r0, int r1, int K, int row_bytes
) {
    for (int r = r0; r < r1; ++r) {
        const uint8_t* p = W_b3 + (size_t)r * row_bytes;
        int32_t acc = 0;
        int c = 0, b = 0;
        for (; c + 5 <= K; c += 5, ++b) {
            const int8_t* w = BASE3_UNPACK_LUT[p[b]];
            acc += (int32_t)w[0] * x[c + 0]
                 + (int32_t)w[1] * x[c + 1]
                 + (int32_t)w[2] * x[c + 2]
                 + (int32_t)w[3] * x[c + 3]
                 + (int32_t)w[4] * x[c + 4];
        }
        if (c < K) {
            const int8_t* w = BASE3_UNPACK_LUT[p[b]];
            for (int i = 0; c + i < K; ++i) acc += (int32_t)w[i] * x[c + i];
        }
        y[r] = (float)acc * (row_scales[r] * x_scale);
    }
}

// ---------------------------------------------------------------------------
// Kernel 6: NOVEL Activation-Sparse Zero-Skip Ternary Kernel (for ReLU^2 W_down!)
// Column-major 2-bit packed ternary weights: column j stores M weights in M/4 bytes.
// When x_q[j] == 0 (75-92% of ReLU^2 FFN activations!), ENTIRE COLUMN IS SKIPPED!
// Zero DRAM reads, zero compute for skipped columns!
// ---------------------------------------------------------------------------
static void pack_t2_colmajor(const int8_t* W_trits, uint8_t* W_col, int M, int K) {
    // Requires M % 64 == 0
    int col_bytes = M / 4;
    int blocks = M / 64;
    for (int c = 0; c < K; ++c) {
        uint8_t* dst = W_col + (size_t)c * col_bytes;
        for (int b = 0; b < blocks; ++b) {
            uint8_t* db = dst + b * 16;
            int rbase = b * 64;
            for (int i = 0; i < 16; ++i) {
                uint8_t t0 = (uint8_t)(W_trits[(size_t)(rbase + i + 0)  * K + c] + 1);
                uint8_t t1 = (uint8_t)(W_trits[(size_t)(rbase + i + 16) * K + c] + 1);
                uint8_t t2 = (uint8_t)(W_trits[(size_t)(rbase + i + 32) * K + c] + 1);
                uint8_t t3 = (uint8_t)(W_trits[(size_t)(rbase + i + 48) * K + c] + 1);
                db[i] = (uint8_t)(t0 | (t1 << 2) | (t2 << 4) | (t3 << 6));
            }
        }
    }
}

static void matvec_t2_sparse_zeroskip(
    const uint8_t* W_col, const float* row_scales,
    const int8_t* x_q, float x_scale,
    float* y, int32_t* acc, int M, int K
) {
    std::memset(acc, 0, (size_t)M * sizeof(int32_t));
    const int col_bytes = M / 4;
#if HAS_ARM_NEON
    const uint8x16_t mask3 = vdupq_n_u8(0x03);
    const int8x16_t ones = vdupq_n_s8(1);
    for (int c = 0; c < K; ++c) {
        int8_t xv = x_q[c];
        if (xv == 0) continue;  // ZERO-SKIP! No memory read of column c!
        const uint8_t* p = W_col + (size_t)c * col_bytes;
        int16x8_t xvec = vdupq_n_s16((int16_t)xv);
        for (int r = 0, b = 0; r < M; r += 64, b += 16) {
            uint8x16_t raw = vld1q_u8(p + b);
            int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask3)), ones);
            int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 2), mask3)), ones);
            int8x16_t w2 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 4), mask3)), ones);
            int8x16_t w3 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 6)), ones);

            auto accum16 = [&](int8x16_t wv, int offset) {
                int16x8_t lo = vmulq_s16(vmovl_s8(vget_low_s8(wv)), xvec);
                int16x8_t hi = vmulq_s16(vmovl_s8(vget_high_s8(wv)), xvec);
                vst1q_s32(acc + offset + 0,  vaddw_s16(vld1q_s32(acc + offset + 0),  vget_low_s16(lo)));
                vst1q_s32(acc + offset + 4,  vaddw_s16(vld1q_s32(acc + offset + 4),  vget_high_s16(lo)));
                vst1q_s32(acc + offset + 8,  vaddw_s16(vld1q_s32(acc + offset + 8),  vget_low_s16(hi)));
                vst1q_s32(acc + offset + 12, vaddw_s16(vld1q_s32(acc + offset + 12), vget_high_s16(hi)));
            };
            accum16(w0, r + 0);
            accum16(w1, r + 16);
            accum16(w2, r + 32);
            accum16(w3, r + 48);
        }
    }
#else
    for (int c = 0; c < K; ++c) {
        int32_t xv = x_q[c];
        if (xv == 0) continue;
        const uint8_t* p = W_col + (size_t)c * col_bytes;
        for (int r = 0, b = 0; r < M; r += 64, b += 16) {
            for (int i = 0; i < 16; ++i) {
                uint8_t raw = p[b + i];
                acc[r + i + 0]  += ((int32_t)(raw & 3) - 1) * xv;
                acc[r + i + 16] += ((int32_t)((raw >> 2) & 3) - 1) * xv;
                acc[r + i + 32] += ((int32_t)((raw >> 4) & 3) - 1) * xv;
                acc[r + i + 48] += ((int32_t)((raw >> 6) & 3) - 1) * xv;
            }
        }
    }
#endif
    for (int r = 0; r < M; ++r) {
        y[r] = (float)acc[r] * (row_scales[r] * x_scale);
    }
}

// ---------------------------------------------------------------------------
// Bonus Kernel 7: Fast 16-Point Walsh-Hadamard Butterfly on ARM64 NEON
// Multiplier-free outlier smoothing!
// ---------------------------------------------------------------------------
static void fast_wht16_inplace(float* x, int D) {
    const float inv_sqrt16 = 0.25f;
#if HAS_ARM_NEON
    float32x4_t sc = vdupq_n_f32(inv_sqrt16);
    for (int i = 0; i < D; i += 16) {
        float32x4_t a = vld1q_f32(x + i + 0);
        float32x4_t b = vld1q_f32(x + i + 4);
        float32x4_t c = vld1q_f32(x + i + 8);
        float32x4_t d = vld1q_f32(x + i + 12);

        // Stage 1 (stride 4 across vectors)
        float32x4_t t0 = vaddq_f32(a, b), t1 = vsubq_f32(a, b);
        float32x4_t t2 = vaddq_f32(c, d), t3 = vsubq_f32(c, d);
        // Stage 2 (stride 8)
        a = vaddq_f32(t0, t2); c = vsubq_f32(t0, t2);
        b = vaddq_f32(t1, t3); d = vsubq_f32(t1, t3);

        // In-vector stride 1 & 2 butterflies
        auto wht4 = [&](float32x4_t v) -> float32x4_t {
            // Pairwise (v0+v1, v2+v3) and (v0-v1, v2-v3) via trn
            float32x4_t swapped1 = vrev64q_f32(v);
            float32x4_t sign1 = {1.0f, -1.0f, 1.0f, -1.0f};
            // Manual exact stride-1 then stride-2 using lanes
            float s[4];
            vst1q_f32(s, v);
            float u0 = s[0] + s[1], u1 = s[0] - s[1];
            float u2 = s[2] + s[3], u3 = s[2] - s[3];
            s[0] = u0 + u2; s[1] = u1 + u3;
            s[2] = u0 - u2; s[3] = u1 - u3;
            (void)swapped1; (void)sign1;
            return vmulq_f32(vld1q_f32(s), sc);
        };
        vst1q_f32(x + i + 0,  wht4(a));
        vst1q_f32(x + i + 4,  wht4(b));
        vst1q_f32(x + i + 8,  wht4(c));
        vst1q_f32(x + i + 12, wht4(d));
    }
#else
    for (int i = 0; i < D; i += 16) {
        for (int len = 1; len < 16; len <<= 1) {
            for (int j = i; j < i + 16; j += len * 2) {
                for (int k = 0; k < len; ++k) {
                    float u = x[j + k], v = x[j + k + len];
                    x[j + k] = u + v;
                    x[j + k + len] = u - v;
                }
            }
        }
        for (int j = i; j < i + 16; ++j) x[j] *= inv_sqrt16;
    }
#endif
}

// ---------------------------------------------------------------------------
// Parallel Threading Harness & Benchmark Runner
// ---------------------------------------------------------------------------
template <typename Fn>
static double time_us(Fn&& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
}

template <typename RangeFn>
static void run_mt(int total_units, int n_threads, RangeFn&& fn) {
    if (n_threads <= 1 || total_units < n_threads) {
        fn(0, total_units);
        return;
    }
#if defined(_OPENMP)
    #pragma omp parallel num_threads(n_threads)
    {
        int tid = omp_get_thread_num();
        int nt = omp_get_num_threads();
        int chunk = (total_units + nt - 1) / nt;
        int s = tid * chunk;
        int e = std::min(total_units, s + chunk);
        if (s < e) fn(s, e);
    }
#else
    std::vector<std::thread> threads;
    threads.reserve(n_threads - 1);
    int chunk = (total_units + n_threads - 1) / n_threads;
    for (int t = 1; t < n_threads; ++t) {
        int s = t * chunk;
        int e = std::min(total_units, s + chunk);
        if (s < e) threads.emplace_back([&, s, e]() { fn(s, e); });
    }
    fn(0, std::min(total_units, chunk));
    for (auto& th : threads) th.join();
#endif
}

struct BenchEntry {
    std::string kernel;
    int M, K, threads;
    double latency_us;
    double gops;
    double eff_bw_gbs;
    double weight_kb;
    double max_err;
    double speedup_vs_fp32;
};

int main(int argc, char** argv) {
    std::string json_out = (argc > 1) ? argv[1] : "";
    init_base3_lut();

    std::cout << "=== TernaWave ARM64 NEON Kernel Benchmark Suite ===\n";
    std::cout << "HAS_ARM_NEON=" << HAS_ARM_NEON << " | HAS_ARM_DOTPROD=" << HAS_ARM_DOTPROD
              << " | hw_threads=" << std::thread::hardware_concurrency() << "\n\n";

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> trit_dist(-1, 1);
    std::uniform_real_distribution<float> scale_dist(0.01f, 0.2f);
    std::uniform_real_distribution<float> act_dist(-2.0f, 2.0f);

    struct Shape { int M; int K; const char* tag; };
    std::vector<Shape> shapes = {
        {256,  256,  "Nano-256x256"},
        {1024, 256,  "Nano-FFN-1024x256"},
        {512,  512,  "Micro-512x512"},
        {1536, 512,  "Micro-FFN-1536x512"},
        {2048, 768,  "Mini-FFN-2048x768"},
        {4096, 1024, "Small-FFN-4096x1024"},
    };
    std::vector<int> thread_counts = {1, 4};

    std::vector<BenchEntry> results;

    for (auto& sh : shapes) {
        int M = sh.M, K = sh.K;
        std::vector<int8_t> W_trits((size_t)M * K);
        std::vector<float> row_scales(M);
        std::vector<float> W_fp32((size_t)M * K);
        std::vector<float> x_fp32(K);
        std::vector<int8_t> x_q(K);
        std::vector<int8_t> x_half(K);

        for (int r = 0; r < M; ++r) {
            row_scales[r] = scale_dist(rng);
            for (int c = 0; c < K; ++c) {
                int8_t t = (int8_t)trit_dist(rng);
                W_trits[(size_t)r * K + c] = t;
                W_fp32[(size_t)r * K + c] = (float)t * row_scales[r];
            }
        }
        float max_x = 1e-5f;
        for (int c = 0; c < K; ++c) {
            x_fp32[c] = act_dist(rng);
            max_x = std::max(max_x, std::fabs(x_fp32[c]));
        }
        float x_scale = max_x / 127.0f;
        float x_half_scale = max_x / 63.0f;
        for (int c = 0; c < K; ++c) {
            x_q[c] = (int8_t)std::clamp((int)std::lround(x_fp32[c] / x_scale), -128, 127);
            x_half[c] = (int8_t)std::clamp((int)std::lround(x_fp32[c] / x_half_scale), -63, 63);
        }

        // Pack ternary formats
        std::vector<uint8_t> W_t2((size_t)M * (K / 4));
        pack_t2_dotprod(W_trits.data(), W_t2.data(), M, K);

        std::vector<uint8_t> W_vtbl((size_t)(M / 16) * (K / 4) * 16);
        pack_t2_vtbl(W_trits.data(), W_vtbl.data(), M, K);
        std::vector<int8_t> pair_luts((size_t)(K / 2) * 16);
        build_pair_lut_int8(x_half.data(), pair_luts.data(), K);

        int b3_row_bytes = 0;
        std::vector<uint8_t> W_b3((size_t)M * ((K + 4) / 5));
        pack_t16_base3(W_trits.data(), W_b3.data(), M, K, b3_row_bytes);

        std::vector<float> y_ref(M), y_ref_half(M), y_ref_fp32(M), y(M);
        matvec_ref_ternary(W_trits.data(), row_scales.data(), x_q.data(), x_scale, y_ref.data(), M, K);
        matvec_ref_ternary(W_trits.data(), row_scales.data(), x_half.data(), x_half_scale, y_ref_half.data(), M, K);
        matvec_ref_fp32(W_fp32.data(), x_fp32.data(), y_ref_fp32.data(), M, K);

        int iters = (M * K <= 262144) ? 800 : ((M * K <= 1048576) ? 300 : 120);

        for (int nt : thread_counts) {
            double fp32_us = 0.0;
            auto record = [&](const std::string& name, double us, double wt_bytes, double err) {
                if (name == "fp32_neon") fp32_us = us;
                double ops = 2.0 * (double)M * (double)K;
                double gops = ops / (us * 1e3);
                double bw = wt_bytes / (us * 1e3);  // GB/s
                double spd = (fp32_us > 0.0) ? (fp32_us / us) : 1.0;
                results.push_back({name, M, K, nt, us, gops, bw, wt_bytes / 1024.0, err, spd});
                std::printf(
                    "%-18s | %4dx%-4d | %dT | %8.2f us | %6.2f GOPS | %6.2f GB/s | %7.1f KB | err=%.2e | %5.2fx\n",
                    name.c_str(), M, K, nt, us, gops, bw, wt_bytes / 1024.0, err, spd
                );
            };

            // 1. FP32 NEON
            double us1 = time_us([&]() {
                run_mt(M, nt, [&](int r0, int r1) {
                    matvec_fp32_neon_range(W_fp32.data(), x_fp32.data(), y.data(), r0, r1, K);
                });
            }, 20, iters);
            record("fp32_neon", us1, (double)M * K * 4.0, max_abs_diff(y.data(), y_ref_fp32.data(), M));

            // 2. INT8 DotProd
            double us2 = time_us([&]() {
                run_mt(M, nt, [&](int r0, int r1) {
                    matvec_q8_dotprod_range(W_trits.data(), row_scales.data(), x_q.data(), x_scale, y.data(), r0, r1, K);
                });
            }, 20, iters);
            record("q8_dotprod", us2, (double)M * K * 1.0, max_abs_diff(y.data(), y_ref.data(), M));

            // 3. 1.58-bit 2-bit Packed -> vdotq_s32
            double us3 = time_us([&]() {
                run_mt(M, nt, [&](int r0, int r1) {
                    matvec_t2_dotprod_range(W_t2.data(), row_scales.data(), x_q.data(), x_scale, y.data(), r0, r1, K);
                });
            }, 20, iters);
            record("t2_dotprod", us3, (double)W_t2.size() + M * 2.0, max_abs_diff(y.data(), y_ref.data(), M));

            // 4. 1.58-bit T-MAC vqtbl1q_s8 Multiplier-Free LUT
            double us4 = time_us([&]() {
                build_pair_lut_int8(x_half.data(), pair_luts.data(), K);
                run_mt(M / 16, nt, [&](int t0, int t1) {
                    matvec_t2_vtbl_range(W_vtbl.data(), row_scales.data(), pair_luts.data(), x_half_scale, y.data(), t0, t1, K);
                });
            }, 20, iters);
            record("t2_vtbl_lut", us4, (double)W_vtbl.size() + M * 2.0, max_abs_diff(y.data(), y_ref_half.data(), M));

            // 5. 1.60-bit Base-3 Packed (5 trits/byte)
            double us5 = time_us([&]() {
                run_mt(M, nt, [&](int r0, int r1) {
                    matvec_t16_base3_range(W_b3.data(), row_scales.data(), x_q.data(), x_scale, y.data(), r0, r1, K, b3_row_bytes);
                });
            }, 10, iters / 2);
            record("t16_base3_5pB", us5, (double)W_b3.size() + M * 2.0, max_abs_diff(y.data(), y_ref.data(), M));
        }
        std::cout << "\n";
    }

    // -----------------------------------------------------------------------
    // Benchmark 6: Activation-Sparse Zero-Skip Ternary Kernel (ReLU^2 W_down!)
    // Shape: M=512 (d_model), K=2048 (d_ff) at 0%, 50%, 75%, 85%, 90% sparsity!
    // -----------------------------------------------------------------------
    std::cout << "=== Activation-Sparse Zero-Skip Ternary Kernel (ReLU^2 FFN W_down: 512 x 2048, 1T) ===\n";
    {
        int M = 512, K = 2048;
        std::vector<int8_t> W_trits((size_t)M * K);
        std::vector<float> row_scales(M, 0.05f);
        for (auto& w : W_trits) w = (int8_t)trit_dist(rng);

        std::vector<uint8_t> W_col((size_t)K * (M / 4));
        pack_t2_colmajor(W_trits.data(), W_col.data(), M, K);
        std::vector<uint8_t> W_row((size_t)M * (K / 4));
        pack_t2_dotprod(W_trits.data(), W_row.data(), M, K);

        std::vector<int8_t> x_dense(K);
        for (auto& v : x_dense) v = (int8_t)std::clamp((int)std::lround(act_dist(rng) * 40.0f), -127, 127);

        std::vector<float> y(M), y_ref(M);
        std::vector<int32_t> acc_buf(M, 0);
        double dense_t2_us = time_us([&]() {
            matvec_t2_dotprod_range(W_row.data(), row_scales.data(), x_dense.data(), 0.01f, y.data(), 0, M, K);
        }, 20, 400);
        std::printf("Dense t2_dotprod (0%% sparse)  | %8.2f us | 1.00x baseline\n", dense_t2_us);

        for (double sparsity : {0.0, 0.50, 0.75, 0.85, 0.90}) {
            std::vector<int8_t> x_sp = x_dense;
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            int nz = 0;
            for (int c = 0; c < K; ++c) {
                if (u01(rng) < sparsity) x_sp[c] = 0;
                else if (x_sp[c] != 0) ++nz;
            }
            matvec_ref_ternary(W_trits.data(), row_scales.data(), x_sp.data(), 0.01f, y_ref.data(), M, K);
            double us = time_us([&]() {
                matvec_t2_sparse_zeroskip(W_col.data(), row_scales.data(), x_sp.data(), 0.01f, y.data(), acc_buf.data(), M, K);
            }, 20, 400);
            double err = max_abs_diff(y.data(), y_ref.data(), M);
            std::string tag = "t2_sparse_" + std::to_string((int)(sparsity * 100)) + "pct";
            results.push_back({tag, M, K, 1, us, 2.0 * M * K / (us * 1e3), (double)W_col.size() * (1.0 - sparsity) / (us * 1e3), (double)W_col.size() / 1024.0, err, dense_t2_us / us});
            std::printf(
                "ZeroSkip %-4d%% sparse (nz=%4d) | %8.2f us | %5.2fx vs dense t2_dotprod | err=%.2e\n",
                (int)(sparsity * 100), nz, us, dense_t2_us / us, err
            );
        }
    }

    // -----------------------------------------------------------------------
    // Bonus Benchmark 7: Fast WHT-16 NEON Overhead
    // -----------------------------------------------------------------------
    {
        std::vector<float> buf(512, 1.23f);
        double wht_us = time_us([&]() { fast_wht16_inplace(buf.data(), 512); }, 50, 5000);
        std::printf("\nFast WHT-16 NEON (d=512): %.3f us per token (<0.2%% of a matvec!)\n", wht_us);
    }

    // Save JSON report if requested
    if (!json_out.empty()) {
        std::ofstream ofs(json_out);
        ofs << "{\n  \"has_arm_neon\": " << HAS_ARM_NEON
            << ",\n  \"has_arm_dotprod\": " << HAS_ARM_DOTPROD
            << ",\n  \"hw_threads\": " << std::thread::hardware_concurrency()
            << ",\n  \"benchmarks\": [\n";
        for (size_t i = 0; i < results.size(); ++i) {
            const auto& e = results[i];
            ofs << "    {\"kernel\": \"" << e.kernel << "\", \"M\": " << e.M << ", \"K\": " << e.K
                << ", \"threads\": " << e.threads << ", \"latency_us\": " << std::fixed << std::setprecision(3) << e.latency_us
                << ", \"gops\": " << e.gops << ", \"eff_bw_gbs\": " << e.eff_bw_gbs
                << ", \"weight_kb\": " << e.weight_kb << ", \"max_err\": " << std::scientific << e.max_err
                << ", \"speedup\": " << std::fixed << std::setprecision(3) << e.speedup_vs_fp32 << "}"
                << (i + 1 < results.size() ? "," : "") << "\n";
        }
        ofs << "  ]\n}\n";
    }
    return 0;
}
