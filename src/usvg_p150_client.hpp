// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 POSIX SHM Client for 2x Blackhole P150A (1x2 TP2 FABRIC_1D L1 SRAM)
// supporting standalone --backend p150 (0 GPU VRAM) and --backend hybrid (MI50 vision + P150A decoder).
#pragma once

#include "usvg_config.hpp"
#include "usvg_image.hpp"
#include "usvg_mi50_runtime.hpp"
#include "usvg_safetensors.hpp"
#include "usvg_spec_draft.hpp"
#include "usvg_svg_eval.hpp"
#include "usvg_tokenizer.hpp"
#include "../p150/usvg_p150_shm.hpp"

#include <chrono>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace usvg {

struct P150Telemetry {
    uint32_t num_cards = 0;
    uint32_t cores_per_card = 0;
    uint32_t fabric_active = 0;
    uint32_t trace_enabled = 0;
    uint32_t spine_l1_pinned = 0;
    uint32_t hot_routed_l1_count = 0;
    uint64_t l1_bytes_per_card = 0;
    uint64_t l1_bytes_per_core = 0;
    uint64_t l1_bank_limit_per_core = 0;
    uint64_t gddr6_bytes_per_card = 0;
};

class UsvgP150Client {
public:
    bool attach(const std::string& weights_dir, const std::string& shm_name = "/usvg_p150_ipc") {
        if (!shm_.attach_client(shm_name)) return false;
        if (!shm_.call_blocking(USVG_P150_OP_PING)) { shm_.close(); return false; }
        st_.open(resolve_safetensors_path(weights_dir));
        tok_.load(weights_dir + "/tokenizer.json");
        auto* c = shm_.ptr;
        tele_.num_cards              = c->num_cards;
        tele_.cores_per_card         = c->cores_per_card;
        tele_.fabric_active          = c->fabric_active;
        tele_.trace_enabled          = c->trace_enabled;
        tele_.spine_l1_pinned        = c->spine_l1_pinned;
        tele_.hot_routed_l1_count    = c->hot_routed_l1_count;
        tele_.l1_bytes_per_card      = c->l1_bytes_per_card;
        tele_.l1_bytes_per_core      = c->l1_bytes_per_core;
        tele_.l1_bank_limit_per_core = c->l1_bank_limit_per_core;
        tele_.gddr6_bytes_per_card   = c->gddr6_bytes_per_card;
        attached_ = true;
        return true;
    }

    bool attached() const noexcept { return attached_; }
    const P150Telemetry& telemetry() const noexcept { return tele_; }
    const UsvgTokenizer& tokenizer() const noexcept { return tok_; }

    void reset_kv() {
        if (!shm_.call_blocking(USVG_P150_OP_RESET_KV)) throw std::runtime_error("P150 RESET_KV failed");
        seq_len_ = 0;
    }

    void truncate_kv(int n) {
        shm_.ptr->pos_start = uint32_t(n);
        if (!shm_.call_blocking(USVG_P150_OP_TRUNCATE_KV)) throw std::runtime_error("P150 TRUNCATE_KV failed");
        seq_len_ = n;
    }

    int seq_len() const noexcept { return seq_len_; }

    std::vector<uint16_t> encode_vision_chw(const std::vector<uint16_t>& chw_bf16, double* ms_out = nullptr) {
        auto t0 = std::chrono::steady_clock::now();
        std::memcpy(shm_.ptr->vision_chw_bf16, chw_bf16.data(), USVG_P150_IMG_ELEMS * 2u);
        if (!shm_.call_blocking(USVG_P150_OP_ENCODE_VISION)) throw std::runtime_error("P150 ENCODE_VISION failed");
        std::vector<uint16_t> out(size_t(ModelConfig::kImageTokens) * ModelConfig::kHiddenSize);
        std::memcpy(out.data(), shm_.ptr->hidden_bf16, out.size() * 2u);
        if (ms_out) *ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return out;
    }

    int32_t prefill(const PromptEncoding& penc, const std::vector<uint16_t>& vis_1057,
                    double* ms_out = nullptr, std::vector<float>* logits_out = nullptr) {
        auto t0 = std::chrono::steady_clock::now();
        const int M = int(penc.input_ids.size());
        const uint16_t* emb = st_.at("model.embed_tokens.weight").as_bf16();
        int vi = 0;
        for (int i = 0; i < M; ++i) {
            uint16_t* dst = shm_.ptr->hidden_bf16 + size_t(i) * ModelConfig::kHiddenSize;
            if (penc.image_mask[size_t(i)]) {
                std::memcpy(dst, vis_1057.data() + size_t(vi++) * ModelConfig::kHiddenSize, ModelConfig::kHiddenSize * 2u);
            } else {
                const int32_t tid = std::max(0, std::min(ModelConfig::kVocabSize - 1, penc.input_ids[size_t(i)]));
                std::memcpy(dst, emb + size_t(tid) * ModelConfig::kHiddenSize, ModelConfig::kHiddenSize * 2u);
            }
        }
        shm_.ptr->M = uint32_t(M);
        const uint32_t fl = logits_out ? USVG_P150_FLAG_RETURN_LOGITS : 0u;
        if (!shm_.call_blocking(USVG_P150_OP_PREFILL, fl)) throw std::runtime_error("P150 PREFILL failed");
        seq_len_ = M;
        if (logits_out) {
            logits_out->assign(shm_.ptr->logits_f32, shm_.ptr->logits_f32 + ModelConfig::kVocabSize);
        }
        if (ms_out) *ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return shm_.ptr->out_argmax_ids[0];
    }

    void decode_batch(const int32_t* token_ids, int M, std::vector<int32_t>& argmax_ids,
                      std::vector<float>* logits_out = nullptr) {
        shm_.ptr->M = uint32_t(M);
        for (int i = 0; i < M; ++i) shm_.ptr->token_ids[i] = token_ids[i];
        const uint32_t fl = logits_out ? USVG_P150_FLAG_RETURN_LOGITS : 0u;
        if (!shm_.call_blocking(USVG_P150_OP_DECODE_BATCH, fl)) throw std::runtime_error("P150 DECODE_BATCH failed");
        seq_len_ += M;
        argmax_ids.assign(shm_.ptr->out_argmax_ids, shm_.ptr->out_argmax_ids + M);
        if (logits_out) {
            logits_out->assign(shm_.ptr->logits_f32, shm_.ptr->logits_f32 + size_t(M) * ModelConfig::kVocabSize);
        }
    }

    // End-to-end generation reusing pre-computed vision embeddings (avoids duplicate DeepEncoder runs between M=1 & M=8)
    mi50::GenResult generate_svg_from_vision(const std::vector<uint16_t>& vis_1057,
                                             double preprocess_ms, double vision_ms,
                                             const mi50::GenOptions& opts,
                                             const std::string& backend_tag,
                                             const std::function<void(const std::string&)>& on_piece = nullptr) {
        mi50::GenResult res;
        res.backend_tag = backend_tag;
        res.preprocess_ms = preprocess_ms;
        res.vision_ms = vision_ms;

        auto sample_from_logits = [&](const float* logits, float temp, float top_p, uint64_t& rng_state) -> int32_t {
            const int V = ModelConfig::kVocabSize;
            if (temp <= 1e-4f) {
                int32_t bi = 0; float bv = -1e38f;
                for (int v = 0; v < V; ++v) if (logits[v] > bv) { bv = logits[v]; bi = v; }
                return bi;
            }
            const float inv_t = 1.0f / temp;
            float mx = -1e38f;
            for (int v = 0; v < V; ++v) if (logits[v] > mx) mx = logits[v];
            std::vector<std::pair<float, int32_t>> top;
            top.reserve(256);
            for (int v = 0; v < V; ++v) {
                const float z = (logits[v] - mx) * inv_t;
                if (z > -12.0f) top.push_back({std::exp(z), v});
            }
            std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            double sm = 0.0;
            for (const auto& p : top) sm += p.first;
            double cum = 0.0;
            size_t cut = top.size();
            for (size_t i = 0; i < top.size(); ++i) {
                cum += top[i].first / sm;
                if (cum >= double(top_p)) { cut = i + 1; break; }
            }
            double sm2 = 0.0;
            for (size_t i = 0; i < cut; ++i) sm2 += top[i].first;
            rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
            const double u = double((rng_state >> 11) & ((1ULL << 53) - 1ULL)) / double(1ULL << 53) * sm2;
            double acc = 0.0;
            for (size_t i = 0; i < cut; ++i) {
                acc += top[i].first;
                if (acc >= u) return top[i].second;
            }
            return top.empty() ? 0 : top[0].second;
        };

        const auto penc = tok_.build_svg_prompt(opts.prompt, ModelConfig::kClipGrid);
        res.prompt_tokens = int(penc.input_ids.size());
        uint64_t rng = (opts.seed ? opts.seed : 42ULL) ^ 0x9E3779B97F4A7C15ULL;
        const bool do_sample = (opts.temperature > 1e-4f);
        std::vector<float> logits_buf;
        int32_t first_tok = prefill(penc, vis_1057, &res.prefill_ms, do_sample ? &logits_buf : nullptr);
        if (do_sample) first_tok = sample_from_logits(logits_buf.data(), opts.temperature, opts.top_p, rng);

        SvgSpecDrafter drafter;
        const bool use_spec = opts.enable_spec_m8 && !do_sample;
        if (use_spec) drafter.init_grammar(tok_);

        auto t_dec0 = std::chrono::steady_clock::now();
        auto emit_tok = [&](int32_t tid) -> bool {
            if (tok_.is_eos(tid)) return true;
            res.generated_ids.push_back(tid);
            if (use_spec) drafter.observe(tid);
            const std::string piece = tok_.decode_token(tid, true);
            res.raw_text += piece;
            if (on_piece && !piece.empty()) on_piece(piece);
            if (opts.stop_on_close_svg && res.raw_text.size() >= 6u &&
                res.raw_text.rfind("</svg>") != std::string::npos) return true;
            return false;
        };

        if (!emit_tok(first_tok)) {
            int32_t pending = first_tok;
            std::vector<int32_t> argmax_buf;
            while (int(res.generated_ids.size()) < opts.max_new_tokens &&
                   seq_len_ + 1 < ModelConfig::kMaxPos) {
                if (use_spec) {
                    const int rem = std::min(opts.max_new_tokens - int(res.generated_ids.size()) - 1,
                                             ModelConfig::kMaxPos - seq_len_ - 2);
                    const int max_k = std::max(0, std::min(SvgSpecDrafter::kMaxDraft, rem));
                    auto draft = drafter.propose(max_k);
                    int32_t batch[8];
                    batch[0] = pending;
                    const int K = int(draft.size());
                    for (int i = 0; i < K; ++i) batch[i + 1] = draft[size_t(i)];
                    const int kv_before = seq_len_;
                    decode_batch(batch, 1 + K, argmax_buf, nullptr);
                    int acc = 0;
                    bool stopped = false;
                    for (int i = 0; i < K; ++i) {
                        if (argmax_buf[size_t(i)] == draft[size_t(i)]) {
                            ++acc;
                            if (emit_tok(draft[size_t(i)])) { stopped = true; break; }
                        } else break;
                    }
                    drafter.record_verify(K, acc);
                    truncate_kv(kv_before + 1 + acc);
                    if (stopped) break;
                    const int32_t bonus = argmax_buf[size_t(acc)];
                    if (emit_tok(bonus)) break;
                    pending = bonus;
                } else {
                    decode_batch(&pending, 1, argmax_buf, do_sample ? &logits_buf : nullptr);
                    const int32_t nxt = do_sample
                        ? sample_from_logits(logits_buf.data(), opts.temperature, opts.top_p, rng)
                        : argmax_buf[0];
                    if (emit_tok(nxt)) break;
                    pending = nxt;
                }
            }
        }

        res.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
        res.generated_tokens = int(res.generated_ids.size());
        res.decode_tok_s = (res.decode_ms > 0.0) ? (1000.0 * res.generated_tokens / res.decode_ms) : 0.0;
        res.spec_stats = drafter.stats();
        res.svg_text = extract_svg_fragment(res.raw_text);
        res.svg_stats = validate_svg(res.raw_text);
        return res;
    }

    // End-to-end generation on 2x Blackhole P150A (standalone vision or hybrid MI50 vision -> P150A decoder!)
    mi50::GenResult generate_svg(const RgbImage& raw_img,
                                 const mi50::GenOptions& opts,
                                 mi50::UsvgMi50Runtime* hybrid_vision_mi50 = nullptr,
                                 const std::function<void(const std::string&)>& on_piece = nullptr) {
        auto tp0 = std::chrono::steady_clock::now();
        const RgbImage canvas = preprocess_to_canvas(raw_img, ModelConfig::kImageSize, 127u);
        const auto chw = normalize_chw_bf16(canvas);
        const double prep_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        double vis_ms = 0.0;
        std::vector<uint16_t> vis_1057 = (hybrid_vision_mi50 != nullptr)
            ? hybrid_vision_mi50->encode_vision_chw(chw, &vis_ms)
            : encode_vision_chw(chw, &vis_ms);
        return generate_svg_from_vision(vis_1057, prep_ms, vis_ms, opts,
                                        hybrid_vision_mi50 ? "hybrid-mi50-p150a-l1" : "p150a-l1-sram", on_piece);
    }

private:
    UsvgP150ShmMapping shm_;
    SafeTensorsFile st_;
    UsvgTokenizer tok_;
    P150Telemetry tele_{};
    bool attached_ = false;
    int seq_len_ = 0;
};

} // namespace usvg
