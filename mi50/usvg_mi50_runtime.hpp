// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 / gfx906 HIP MI50 Runtime for baidu/Unlimited-SVG (3.34B total / ~0.5B active MoE).
// Targets 0000:05:00.0 by explicit PCI bus ID, enforces safe co-resident VRAM budget alongside :8052,
// supports lossless BF16 + WHT128-HLUT4 (v_dot2_f32_f16), M=1 & lossless M=8 SVG speculative decode.
#pragma once

#include "usvg_config.hpp"
#include "usvg_hlut4.hpp"
#include "usvg_image.hpp"
#include "usvg_safetensors.hpp"
#include "usvg_spec_draft.hpp"
#include "usvg_svg_eval.hpp"
#include "usvg_tokenizer.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace usvg {
namespace mi50 {

enum class PrecisionMode {
    kBF16 = 0,
    kHlut4 = 1
};

struct GenOptions {
    int max_new_tokens = 4096;
    float temperature = 0.0f;       // 0.0 = greedy; 0.0-0.3 CAD/diagram; 0.5-0.8 natural scene
    float top_p = 0.95f;
    float repetition_penalty = 1.0f; // > 1.0 or loop-breaker when temperature > 0
    bool enable_spec_m8 = true;     // lossless M=8 SVG-grammar + suffix speculative verify
    bool stop_on_close_svg = true;  // stop cleanly when </svg> closes
    uint64_t seed = 42;
    std::string prompt = "<image> SVG:";
};

struct GenResult {
    std::string raw_text;
    std::string svg_text;
    std::vector<int32_t> generated_ids;
    double preprocess_ms = 0.0;
    double vision_ms = 0.0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    int prompt_tokens = 0;
    int generated_tokens = 0;
    double decode_tok_s = 0.0;
    SpecDraftStats spec_stats{};
    SvgStructuralStats svg_stats{};
    std::string backend_tag;
};

struct Mi50Status {
    int hip_device_id = -1;
    std::string pci_bus_id;
    std::string device_name;
    size_t vram_total_bytes = 0;
    size_t vram_free_before_bytes = 0;
    size_t vram_allocated_bytes = 0;
    bool co_resident_mode = true;
    int gpu_kv_cap = 0;
    PrecisionMode precision = PrecisionMode::kBF16;
};

class UsvgMi50Runtime {
public:
    UsvgMi50Runtime();
    ~UsvgMi50Runtime();
    UsvgMi50Runtime(const UsvgMi50Runtime&) = delete;
    UsvgMi50Runtime& operator=(const UsvgMi50Runtime&) = delete;

    // Initialize on explicit PCI bus ID (default "0000:05:00.0"), map safetensors + tokenizer.
    void init(const std::string& weights_dir,
              PrecisionMode prec = PrecisionMode::kBF16,
              const std::string& target_pci_bus = "0000:05:00.0");

    // Switch precision mode (builds WHT128-HLUT4 expert bank in DDR4 on first switch to kHlut4).
    void set_precision(PrecisionMode prec);
    PrecisionMode precision() const noexcept;

    const Mi50Status& status() const noexcept;
    const UsvgTokenizer& tokenizer() const noexcept;
    const SafeTensorsFile& weights() const noexcept;

    // Reset KV cache to seq_len = 0.
    void reset_kv() noexcept;
    int seq_len() const noexcept;

    // Run DeepEncoder (2048x2048 CHW BF16 -> [1057, 1280] BF16 on host).
    // Also returns elapsed ms in *vision_ms_out if non-null.
    std::vector<uint16_t> encode_vision_chw(const std::vector<uint16_t>& chw_bf16,
                                            double* vision_ms_out = nullptr);

    // Run full preprocess + DeepEncoder on an RgbImage -> [1057, 1280] BF16 on host.
    std::vector<uint16_t> encode_vision_image(const RgbImage& raw_img,
                                              double* preprocess_ms_out = nullptr,
                                              double* vision_ms_out = nullptr);

    // Prefill prompt tokens (with vision_1057 spliced into image_mask==1 positions).
    // Returns FP32 logits [129280] for the final prompt token.
    std::vector<float> prefill(const PromptEncoding& penc,
                               const std::vector<uint16_t>& vision_1057,
                               double* prefill_ms_out = nullptr);

    // Batched decode step (M = 1..8) advancing KV from seq_len by M tokens.
    // Writes argmax_ids[M] and optionally full FP32 logits [M * 129280].
    void decode_batch(const int32_t* token_ids, int M,
                      std::vector<int32_t>& argmax_ids,
                      std::vector<float>* logits_out = nullptr);

    // Roll back KV length after speculative draft rejection.
    void truncate_kv(int new_seq_len) noexcept;

    // End-to-end image-to-SVG generation with optional streaming token callback.
    GenResult generate_svg(const RgbImage& raw_img,
                           const GenOptions& opts = GenOptions{},
                           const std::function<void(const std::string&)>& on_piece = nullptr);

    // Single-layer GPU forward hooks for Gate-0 unit parity verification (Suites 03 & 04):
    // Returns final hidden [M, 1280] after decoder layer `layer_idx` given input hidden [M, 1280] at pos `pos_start`.
    std::vector<float> debug_run_decoder_layer(int layer_idx, const std::vector<uint16_t>& h_in_bf16,
                                               int M, int pos_start);

    // CPU FP32 reference implementations for Gate-0 Suites 03 & 04 (ground truth comparison):
    std::vector<float> cpu_ref_decoder_layer(int layer_idx, const std::vector<uint16_t>& h_in_bf16,
                                             int M, int pos_start,
                                             const std::vector<float>& k_hist_f32,
                                             const std::vector<float>& v_hist_f32) const;

    // CPU FP32 reference for SAM PatchEmbed + pos_embed + block 0 + CLIP block 0 + projector check:
    std::vector<float> cpu_ref_sam_patch_pos(const std::vector<uint16_t>& chw_bf16, int num_patches_check) const;
    std::vector<float> cpu_ref_projector_1057(const std::vector<uint16_t>& clip_1025_bf16,
                                              const std::vector<uint16_t>& sam_chw_bf16) const;

    // Export GPU intermediate SAM patch+pos & projector test helper for Suite 03:
    std::vector<float> debug_run_sam_patch_pos(const std::vector<uint16_t>& chw_bf16, int num_patches_check);
    std::vector<float> debug_run_projector_1057(const std::vector<uint16_t>& clip_1025_bf16,
                                                const std::vector<uint16_t>& sam_chw_bf16);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace mi50
} // namespace usvg
