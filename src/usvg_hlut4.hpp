// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 WHT128-HLUT4 (4.125 bpw, 16-centroid Lloyd-Max codebook per 128-weight group,
// zero padding on Unlimited-SVG 1280 = 10x128 & 896 = 7x128 dimensions) + BFP8_b helpers.
#pragma once

#include "usvg_config.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace usvg {

// Exact 16-level unit-variance Gaussian Lloyd-Max codebook (same optimal levels as ERNIE-5.5 WHT128-HLUT4)
inline constexpr std::array<float, 16> kHlut4Levels = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f,
    -0.9423f, -0.6568f, -0.3880f, -0.1284f,
     0.1284f,  0.3880f,  0.6568f,  0.9423f,
     1.2562f,  1.6180f,  2.0690f,  2.7326f
};

// In-place unit-norm 128-point Walsh-Hadamard transform (FWHT * 1/sqrt(128))
inline void wht128_inplace(float* x) noexcept {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + len];
                x[i + j]       = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f; // 1 / sqrt(128)
    for (int i = 0; i < 128; ++i) x[i] *= kInvSqrt128;
}

// 4.125 bpw packed WHT128-HLUT4 block for 128 weights:
//   64 B nibbles (2 x 4-bit indices/byte) + 2 B FP16 RMS scale = 66 B per 128 weights = 4.125 bpw!
struct alignas(2) Hlut4Block128 {
    uint8_t  nibbles[64];
    uint16_t scale_f16;
};
static_assert(sizeof(Hlut4Block128) == 66, "Hlut4Block128 must be 66 B (4.125 bpw)");

struct Hlut4Matrix {
    int rows = 0;
    int cols = 0; // exact multiple of 128
    std::vector<Hlut4Block128> blocks; // [rows * (cols / 128)]
    double mean_sqnr_db = 0.0;
};

// Quantize a [rows, cols] BF16 matrix into WHT128-HLUT4 (rows x cols/128 blocks of 66 B).
inline Hlut4Matrix quantize_bf16_to_hlut4(const uint16_t* w_bf16, int rows, int cols) {
    Hlut4Matrix m;
    m.rows = rows;
    m.cols = cols;
    const int nblk_c = cols / 128;
    m.blocks.resize(size_t(rows) * size_t(nblk_c));

    double sig_pow = 0.0, err_pow = 0.0;
    #pragma omp parallel for reduction(+:sig_pow,err_pow) schedule(static)
    for (int r = 0; r < rows; ++r) {
        const uint16_t* wrow = w_bf16 + size_t(r) * size_t(cols);
        for (int cb = 0; cb < nblk_c; ++cb) {
            float v[128];
            for (int k = 0; k < 128; ++k) v[k] = bf16_to_f32(wrow[size_t(cb * 128 + k)]);
            wht128_inplace(v);

            // RMS scale over the 128 Hadamard-rotated coefficients
            double ss = 0.0;
            for (int k = 0; k < 128; ++k) ss += double(v[k]) * double(v[k]);
            const float rms = std::sqrt(float(ss / 128.0));
            const float scale = (rms > 1e-8f) ? rms : 1e-8f;
            const uint16_t sc16 = f32_to_fp16_rne(scale);
            const float sc_q = fp16_to_f32(sc16);
            const float inv_sc = (sc_q > 1e-8f) ? (1.0f / sc_q) : 0.0f;

            auto& blk = m.blocks[size_t(r) * size_t(nblk_c) + size_t(cb)];
            blk.scale_f16 = sc16;
            for (int k = 0; k < 128; k += 2) {
                auto quant1 = [&](float x) -> uint8_t {
                    const float nx = x * inv_sc;
                    int best = 0;
                    float bd = std::fabs(nx - kHlut4Levels[0]);
                    for (int c = 1; c < 16; ++c) {
                        const float d = std::fabs(nx - kHlut4Levels[size_t(c)]);
                        if (d < bd) { bd = d; best = c; }
                    }
                    const float rec = kHlut4Levels[size_t(best)] * sc_q;
                    const double df = double(x) - double(rec);
                    sig_pow += double(x) * double(x);
                    err_pow += df * df;
                    return uint8_t(best);
                };
                const uint8_t q0 = quant1(v[k]);
                const uint8_t q1 = quant1(v[k + 1]);
                blk.nibbles[k >> 1] = uint8_t(q0 | (q1 << 4));
            }
        }
    }
    m.mean_sqnr_db = (err_pow > 0.0 && sig_pow > 0.0) ? (10.0 * std::log10(sig_pow / err_pow)) : 99.0;
    return m;
}

// Reference CPU GEMV y = W_hlut4 * x (rotates x by WHT128 once, then inner-products against HLUT4 blocks!)
inline void hlut4_gemv_cpu(const Hlut4Matrix& w, const float* x, float* y) {
    const int nblk_c = w.cols / 128;
    std::vector<float> xrot(size_t(w.cols));
    std::memcpy(xrot.data(), x, size_t(w.cols) * sizeof(float));
    for (int cb = 0; cb < nblk_c; ++cb) wht128_inplace(xrot.data() + size_t(cb * 128));
    for (int r = 0; r < w.rows; ++r) {
        float acc = 0.0f;
        for (int cb = 0; cb < nblk_c; ++cb) {
            const auto& blk = w.blocks[size_t(r) * size_t(nblk_c) + size_t(cb)];
            const float sc = fp16_to_f32(blk.scale_f16);
            const float* xp = xrot.data() + size_t(cb * 128);
            float dot = 0.0f;
            for (int k = 0; k < 64; ++k) {
                const uint8_t b = blk.nibbles[k];
                dot += kHlut4Levels[b & 0x0Fu] * xp[2 * k] +
                       kHlut4Levels[b >> 4]    * xp[2 * k + 1];
            }
            acc += dot * sc;
        }
        y[r] = acc;
    }
}

} // namespace usvg
