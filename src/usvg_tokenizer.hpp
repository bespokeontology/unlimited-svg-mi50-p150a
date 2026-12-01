// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Exact ByteLevel BPE + Added-Token Trie + 3-Stage PCRE2-8 Pre-Tokenizer
// for baidu/Unlimited-SVG (129,280 vocab, 1,057-token 2048x2048 vision splice).
#pragma once

#include "usvg_config.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace usvg {

struct PromptEncoding {
    std::vector<int32_t> input_ids;
    std::vector<uint8_t> image_mask; // 1 for the 1,057 <image> vision slots, 0 for text/BOS
    int vision_offset = -1;
    int vision_count  = 0;
};

class UsvgTokenizer {
public:
    UsvgTokenizer();
    ~UsvgTokenizer();
    UsvgTokenizer(const UsvgTokenizer&) = delete;
    UsvgTokenizer& operator=(const UsvgTokenizer&) = delete;

    void load(const std::string& tokenizer_json_path);
    bool loaded() const noexcept;
    int vocab_size() const noexcept;

    // Exact HF tokenizers encode (add_bos=false matches modeling_unlimitedsvg.py text_encode(..., bos=False))
    std::vector<int32_t> encode(const std::string& text, bool add_bos = false, bool allow_special = true) const;

    // Exact modeling_unlimitedsvg.py prompt splice for crop_mode=False, image_size=2048 -> 1,057 vision tokens
    PromptEncoding build_svg_prompt(const std::string& prompt = "<image> SVG:",
                                    int num_queries = ModelConfig::kClipGrid) const;

    std::string decode(const std::vector<int32_t>& ids, bool skip_special = true) const;
    std::string decode_token(int32_t id, bool skip_special = true) const;
    bool is_special(int32_t id) const noexcept;
    bool is_eos(int32_t id) const noexcept { return id == ModelConfig::kEosId; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace usvg
