// SPDX-License-Identifier: Apache-2.0
// Verified baidu/Unlimited-SVG (3.34B total / ~0.5B active MoE) exact model geometry & numeric helpers.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace usvg {

struct ModelConfig {
    // Vision: SAM ViT-B + 16x Conv2d downsampler + CLIP-L/14 + MlpProjector
    static constexpr int kImageSize            = 2048;
    static constexpr int kSamPatchSize         = 16;
    static constexpr int kSamGrid              = kImageSize / kSamPatchSize; // 128
    static constexpr int kSamBaseGrid          = 64;   // stored pos_embed [1, 64, 64, 768]
    static constexpr int kSamDim               = 768;
    static constexpr int kSamDepth             = 12;
    static constexpr int kSamHeads             = 12;
    static constexpr int kSamHeadDim           = 64;
    static constexpr int kSamMlpDim            = 3072;
    static constexpr int kSamWindowSize        = 14;
    static constexpr int kSamNeckDim           = 256;
    static constexpr int kSamNet2Dim           = 512;
    static constexpr int kSamNet3Dim           = 1024;
    static constexpr float kSamNormEps         = 1e-6f;

    static constexpr int kClipGrid             = 32;   // 128 / 4
    static constexpr int kClipBaseGrid         = 16;   // stored position_embedding [257, 1024]
    static constexpr int kClipTokens           = kClipGrid * kClipGrid;      // 1024
    static constexpr int kClipSeqLen           = kClipTokens + 1;            // 1025 (CLS + 1024)
    static constexpr int kClipDim              = 1024;
    static constexpr int kClipDepth            = 24;
    static constexpr int kClipHeads            = 16;
    static constexpr int kClipHeadDim          = 64;
    static constexpr int kClipMlpDim           = 4096;
    static constexpr float kClipNormEps        = 1e-5f;

    static constexpr int kProjectorIn          = 2048; // [CLIP 1024, SAM 1024]
    static constexpr int kImageTokens          = kClipGrid * (kClipGrid + 1) + 1; // 32*33 + 1 = 1057

    // Language Decoder: 12L DeepSeek-V2 non-MLA MHA + Sparse MoE
    static constexpr int kNumLayers            = 12;
    static constexpr int kFirstDenseLayers     = 1;
    static constexpr int kHiddenSize           = 1280;
    static constexpr int kDenseInter           = 6848;
    static constexpr int kMoeInter             = 896;
    static constexpr int kNumSharedExperts     = 2;
    static constexpr int kSharedInter          = kMoeInter * kNumSharedExperts; // 1792
    static constexpr int kNumRoutedExperts     = 64;
    static constexpr int kTopK                 = 6;
    static constexpr int kNumHeads             = 10;
    static constexpr int kNumKvHeads           = 10;
    static constexpr int kHeadDim              = 128;
    static constexpr int kVocabSize            = 129280;
    static constexpr int kMaxPos               = 32768;
    static constexpr int kDefaultMaxNewTokens  = 30000;
    static constexpr float kRmsNormEps         = 1e-6f;
    static constexpr float kRopeTheta          = 10000.0f;
    static constexpr float kRoutedScale        = 1.0f;
    static constexpr bool  kNormTopkProb       = false;

    static constexpr int32_t kBosId            = 0;
    static constexpr int32_t kEosId            = 1;
    static constexpr int32_t kPadId            = 2;
    static constexpr int32_t kImageTokenId     = 128815;

    // 32x32 Blackhole Tensix tile alignment checks (0 wasted lanes)
    static_assert(kHiddenSize % 32 == 0, "hidden_size must align to 32");
    static_assert(kDenseInter % 32 == 0, "intermediate_size must align to 32");
    static_assert(kMoeInter % 32 == 0, "moe_intermediate_size must align to 32");
    static_assert(kSharedInter % 32 == 0, "shared_experts intermediate must align to 32");
    static_assert(kHeadDim % 32 == 0, "head_dim must align to 32");
    static_assert((kNumHeads / 2) * kHeadDim % 32 == 0, "TP2 Q/KV heads must align to 32");
    static_assert((kVocabSize / 2) % 32 == 0, "TP2 vocab must align to 32");
    static_assert(kHiddenSize % 128 == 0 && kMoeInter % 128 == 0, "WHT128 exact alignment");

    static constexpr bool is_sam_global_layer(int l) noexcept {
        return l == 2 || l == 5 || l == 8 || l == 11;
    }
};

// Bit-exact BF16 <-> FP32 conversion (RNE rounding on f32 -> bf16)
inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u); // NaN
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rb  = 0x7FFFu + lsb;
    return uint16_t((u + rb) >> 16);
}

inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t s = uint32_t(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {
            e = 1;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            u = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_fp16_rne(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t mag  = u & 0x7FFFFFFFu;
    if (mag >= 0x47800000u) {
        if (mag > 0x7F800000u) return uint16_t(sign | 0x7E00u);
        return uint16_t(sign | 0x7C00u);
    }
    if (mag < 0x38800000u) {
        if (mag < 0x33000000u) return uint16_t(sign);
        const int exp = int(mag >> 23) - 127;
        const uint32_t mant = (mag & 0x007FFFFFu) | 0x00800000u;
        const int shift = 14 - exp;
        const uint32_t lsb = (mant >> shift) & 1u;
        const uint32_t rb = (1u << (shift - 1)) - 1u + lsb;
        return uint16_t(sign | ((mant + rb) >> shift));
    }
    const uint32_t exp = ((mag >> 23) - 112u) << 10;
    const uint32_t mant = mag & 0x007FFFFFu;
    const uint32_t lsb = (mant >> 13) & 1u;
    const uint32_t res = exp + ((mant + 0x0FFFu + lsb) >> 13);
    return uint16_t(sign | res);
}

} // namespace usvg
