// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Exact ByteLevel BPE + Added-Token Trie + 3-Stage PCRE2-8 Pre-Tokenizer
// for baidu/Unlimited-SVG (matches tokenizer.json byte-for-byte).

#include "usvg_tokenizer.hpp"
#include "usvg_json.hpp"

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace usvg {

namespace {

struct ByteLevelTables {
    std::array<std::string, 256> byte_to_u8;
    std::unordered_map<uint32_t, uint8_t> cp_to_byte;

    ByteLevelTables() {
        std::vector<int> bs;
        for (int b = 33; b <= 126; ++b) bs.push_back(b);
        for (int b = 161; b <= 172; ++b) bs.push_back(b);
        for (int b = 174; b <= 255; ++b) bs.push_back(b);
        std::vector<int> cs = bs;
        std::array<bool, 256> seen{};
        for (int b : bs) seen[size_t(b)] = true;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (!seen[size_t(b)]) {
                bs.push_back(b);
                cs.push_back(256 + n);
                ++n;
            }
        }
        for (size_t i = 0; i < bs.size(); ++i) {
            const uint32_t cp = uint32_t(cs[i]);
            std::string u8;
            if (cp <= 0x7Fu) {
                u8.push_back(char(cp));
            } else {
                u8.push_back(char(0xC0u | (cp >> 6)));
                u8.push_back(char(0x80u | (cp & 0x3Fu)));
            }
            byte_to_u8[size_t(bs[i])] = u8;
            cp_to_byte[cp] = uint8_t(bs[i]);
        }
    }
};

const ByteLevelTables& byte_tables() {
    static const ByteLevelTables tbl;
    return tbl;
}

std::string bytes_to_bytelevel(const std::string& raw) {
    const auto& tbl = byte_tables();
    std::string out;
    out.reserve(raw.size() * 2u);
    for (unsigned char c : raw) out += tbl.byte_to_u8[c];
    return out;
}

std::string bytelevel_to_bytes(const std::string& bl) {
    const auto& tbl = byte_tables();
    std::string out;
    out.reserve(bl.size());
    size_t i = 0;
    while (i < bl.size()) {
        const unsigned char c0 = static_cast<unsigned char>(bl[i]);
        uint32_t cp = 0;
        size_t step = 1;
        if (c0 < 0x80u) {
            cp = c0;
        } else if ((c0 & 0xE0u) == 0xC0u && i + 1 < bl.size()) {
            cp = ((uint32_t(c0 & 0x1Fu) << 6) | uint32_t(static_cast<unsigned char>(bl[i + 1]) & 0x3Fu));
            step = 2;
        } else if ((c0 & 0xF0u) == 0xE0u && i + 2 < bl.size()) {
            cp = ((uint32_t(c0 & 0x0Fu) << 12) |
                  (uint32_t(static_cast<unsigned char>(bl[i + 1]) & 0x3Fu) << 6) |
                  uint32_t(static_cast<unsigned char>(bl[i + 2]) & 0x3Fu));
            step = 3;
        } else if ((c0 & 0xF8u) == 0xF0u && i + 3 < bl.size()) {
            cp = ((uint32_t(c0 & 0x07u) << 18) |
                  (uint32_t(static_cast<unsigned char>(bl[i + 1]) & 0x3Fu) << 12) |
                  (uint32_t(static_cast<unsigned char>(bl[i + 2]) & 0x3Fu) << 6) |
                  uint32_t(static_cast<unsigned char>(bl[i + 3]) & 0x3Fu));
            step = 4;
        } else {
            out.push_back(char(c0));
            ++i;
            continue;
        }
        auto it = tbl.cp_to_byte.find(cp);
        if (it != tbl.cp_to_byte.end()) out.push_back(char(it->second));
        else out.append(bl, i, step);
        i += step;
    }
    return out;
}

std::vector<std::string> split_utf8_chars(const std::string& s) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        size_t n = 1;
        if ((c & 0xE0u) == 0xC0u) n = 2;
        else if ((c & 0xF0u) == 0xE0u) n = 3;
        else if ((c & 0xF8u) == 0xF0u) n = 4;
        if (i + n > s.size()) n = s.size() - i;
        out.emplace_back(s, i, n);
        i += n;
    }
    return out;
}

pcre2_code* compile_pcre2(const std::string& pattern) {
    int errcode = 0;
    PCRE2_SIZE erroff = 0;
    pcre2_code* re = pcre2_compile(
        reinterpret_cast<PCRE2_SPTR>(pattern.c_str()),
        pattern.size(),
        PCRE2_UTF | PCRE2_UCP,
        &errcode, &erroff, nullptr);
    if (!re) {
        PCRE2_UCHAR msg[256];
        pcre2_get_error_message(errcode, msg, sizeof(msg));
        throw std::runtime_error("PCRE2 compile failed for pattern [" + pattern + "]: " +
                                 reinterpret_cast<const char*>(msg));
    }
    (void)pcre2_jit_compile(re, PCRE2_JIT_COMPLETE);
    return re;
}

void split_isolated_piece(pcre2_code* re, const std::string& piece, std::vector<std::string>& out) {
    if (piece.empty()) return;
    pcre2_match_data* md = pcre2_match_data_create_from_pattern(re, nullptr);
    size_t pos = 0;
    while (pos < piece.size()) {
        const int rc = pcre2_match(
            re, reinterpret_cast<PCRE2_SPTR>(piece.data()), piece.size(), pos, 0, md, nullptr);
        if (rc < 0) {
            out.emplace_back(piece, pos, piece.size() - pos);
            break;
        }
        const PCRE2_SIZE* ov = pcre2_get_ovector_pointer(md);
        const size_t s = ov[0], e = ov[1];
        if (s > pos) out.emplace_back(piece, pos, s - pos);
        if (e > s) {
            out.emplace_back(piece, s, e - s);
            pos = e;
        } else {
            // Zero-width match safeguard
            out.emplace_back(piece, pos, 1);
            ++pos;
        }
    }
    pcre2_match_data_free(md);
}

struct TrieNode {
    std::vector<std::pair<uint8_t, int>> next;
    int32_t tok_id = -1;
    bool is_special = false;
    int find_child(uint8_t c) const noexcept {
        for (const auto& kv : next) if (kv.first == c) return kv.second;
        return -1;
    }
};

} // namespace

struct UsvgTokenizer::Impl {
    bool is_loaded = false;
    int max_id = 0;
    std::unordered_map<std::string, int32_t> vocab;
    std::vector<std::string> id_to_token;
    std::vector<uint8_t> id_is_added;
    std::vector<uint8_t> id_is_special;
    std::unordered_map<std::string, int> merge_rank;
    std::vector<pcre2_code*> pretok_regexes;
    std::vector<TrieNode> added_trie;

    ~Impl() {
        for (auto* re : pretok_regexes) if (re) pcre2_code_free(re);
    }

    void insert_added(const std::string& content, int32_t id, bool special) {
        if (content.empty()) return;
        if (added_trie.empty()) added_trie.emplace_back();
        int cur = 0;
        for (unsigned char c : content) {
            int nxt = added_trie[size_t(cur)].find_child(c);
            if (nxt < 0) {
                nxt = int(added_trie.size());
                added_trie[size_t(cur)].next.emplace_back(c, nxt);
                added_trie.emplace_back();
            }
            cur = nxt;
        }
        added_trie[size_t(cur)].tok_id = id;
        added_trie[size_t(cur)].is_special = special;
    }

    std::vector<int32_t> bpe_encode_word(const std::string& bl_word) const {
        auto it_full = vocab.find(bl_word);
        if (it_full != vocab.end()) return {it_full->second};

        std::vector<std::string> syms = split_utf8_chars(bl_word);
        if (syms.size() <= 1) {
            if (!syms.empty()) {
                auto it = vocab.find(syms[0]);
                if (it != vocab.end()) return {it->second};
            }
            return {};
        }

        while (syms.size() > 1) {
            int best_rank = std::numeric_limits<int>::max();
            size_t best_idx = std::string::npos;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                std::string key;
                key.reserve(syms[i].size() + 1u + syms[i + 1].size());
                key += syms[i];
                key.push_back('\x01');
                key += syms[i + 1];
                auto it = merge_rank.find(key);
                if (it != merge_rank.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = i;
                }
            }
            if (best_idx == std::string::npos) break;
            const std::string a = syms[best_idx];
            const std::string b = syms[best_idx + 1];
            const std::string ab = a + b;
            std::vector<std::string> next;
            next.reserve(syms.size());
            size_t i = 0;
            while (i < syms.size()) {
                if (i + 1 < syms.size() && syms[i] == a && syms[i + 1] == b) {
                    next.push_back(ab);
                    i += 2;
                } else {
                    next.push_back(std::move(syms[i]));
                    ++i;
                }
            }
            syms = std::move(next);
        }

        std::vector<int32_t> ids;
        ids.reserve(syms.size());
        for (const auto& s : syms) {
            auto it = vocab.find(s);
            if (it != vocab.end()) ids.push_back(it->second);
        }
        return ids;
    }

    void encode_plain_span(const std::string& span, std::vector<int32_t>& out) const {
        if (span.empty()) return;
        std::vector<std::string> cur = {span};
        for (pcre2_code* re : pretok_regexes) {
            std::vector<std::string> nxt;
            nxt.reserve(cur.size() * 2u);
            for (const auto& p : cur) split_isolated_piece(re, p, nxt);
            cur = std::move(nxt);
        }
        for (const auto& piece : cur) {
            if (piece.empty()) continue;
            const std::string bl = bytes_to_bytelevel(piece);
            auto ids = bpe_encode_word(bl);
            out.insert(out.end(), ids.begin(), ids.end());
        }
    }
};

UsvgTokenizer::UsvgTokenizer() : impl_(std::make_unique<Impl>()) {}
UsvgTokenizer::~UsvgTokenizer() = default;

bool UsvgTokenizer::loaded() const noexcept { return impl_ && impl_->is_loaded; }
int UsvgTokenizer::vocab_size() const noexcept { return impl_ ? impl_->max_id + 1 : 0; }

void UsvgTokenizer::load(const std::string& tokenizer_json_path) {
    std::ifstream ifs(tokenizer_json_path, std::ios::binary);
    if (!ifs) throw std::runtime_error("UsvgTokenizer: cannot open " + tokenizer_json_path);
    std::ostringstream ss;
    ss << ifs.rdbuf();
    const std::string raw = ss.str();
    const JsonValue root = JsonParser::parse(raw.data(), raw.size());

    auto impl = std::make_unique<Impl>();
    impl->added_trie.emplace_back();

    // 1. Load base BPE vocab
    const auto& model = root.at("model");
    const auto& vocab_obj = model.at("vocab").obj_val;
    impl->vocab.reserve(vocab_obj.size() * 2u);
    int max_id = 0;
    for (const auto& kv : vocab_obj) {
        const int32_t id = int32_t(kv.second.as_int());
        impl->vocab.emplace(kv.first, id);
        if (id > max_id) max_id = id;
    }

    // 2. Load added_tokens (special + non-special literal tokens)
    if (root.has("added_tokens") && root.at("added_tokens").is_array()) {
        for (const auto& at : root.at("added_tokens").arr_val) {
            const int32_t id = int32_t(at.at("id").as_int());
            if (id > max_id) max_id = id;
        }
    }
    impl->max_id = max_id;
    impl->id_to_token.resize(size_t(max_id + 1));
    impl->id_is_added.assign(size_t(max_id + 1), 0u);
    impl->id_is_special.assign(size_t(max_id + 1), 0u);

    for (const auto& kv : vocab_obj) {
        const int32_t id = int32_t(kv.second.as_int());
        if (id >= 0 && size_t(id) < impl->id_to_token.size()) impl->id_to_token[size_t(id)] = kv.first;
    }
    if (root.has("added_tokens") && root.at("added_tokens").is_array()) {
        for (const auto& at : root.at("added_tokens").arr_val) {
            const int32_t id = int32_t(at.at("id").as_int());
            const std::string content = at.at("content").as_string();
            const bool sp = at.has("special") && at.at("special").as_bool();
            if (id >= 0 && size_t(id) < impl->id_to_token.size()) {
                impl->id_to_token[size_t(id)] = content;
                impl->id_is_added[size_t(id)] = 1u;
                impl->id_is_special[size_t(id)] = sp ? 1u : 0u;
            }
            impl->insert_added(content, id, sp);
        }
    }

    // 3. Load merges (supports both ["a","b"] arrays and "a b" strings)
    const auto& merges = model.at("merges").arr_val;
    impl->merge_rank.reserve(merges.size() * 2u);
    for (size_t i = 0; i < merges.size(); ++i) {
        std::string a, b;
        if (merges[i].is_array() && merges[i].arr_val.size() == 2) {
            a = merges[i].arr_val[0].as_string();
            b = merges[i].arr_val[1].as_string();
        } else if (merges[i].is_string()) {
            const std::string& ms = merges[i].s_val;
            const size_t sp = ms.find(' ');
            if (sp == std::string::npos) continue;
            a = ms.substr(0, sp);
            b = ms.substr(sp + 1);
        } else {
            continue;
        }
        std::string key;
        key.reserve(a.size() + 1u + b.size());
        key += a;
        key.push_back('\x01');
        key += b;
        impl->merge_rank.emplace(std::move(key), int(i));
    }

    // 4. Compile Split regex stages from pre_tokenizer
    if (root.has("pre_tokenizer") && root.at("pre_tokenizer").is_object()) {
        const auto& pt = root.at("pre_tokenizer");
        if (pt.has("pretokenizers") && pt.at("pretokenizers").is_array()) {
            for (const auto& sub : pt.at("pretokenizers").arr_val) {
                if (sub.has("type") && sub.at("type").as_string() == "Split" &&
                    sub.has("pattern") && sub.at("pattern").has("Regex")) {
                    impl->pretok_regexes.push_back(compile_pcre2(sub.at("pattern").at("Regex").as_string()));
                }
            }
        }
    }

    impl->is_loaded = true;
    impl_ = std::move(impl);
}

std::vector<int32_t> UsvgTokenizer::encode(const std::string& text, bool add_bos, bool allow_special) const {
    if (!loaded()) throw std::runtime_error("UsvgTokenizer::encode: not loaded");
    std::vector<int32_t> out;
    if (add_bos) out.push_back(ModelConfig::kBosId);

    size_t pos = 0;
    size_t plain_start = 0;
    while (pos < text.size()) {
        // Check longest added_token match starting at pos
        int cur = 0;
        int32_t best_id = -1;
        size_t best_len = 0;
        for (size_t j = pos; j < text.size(); ++j) {
            const int nxt = impl_->added_trie[size_t(cur)].find_child(static_cast<uint8_t>(text[j]));
            if (nxt < 0) break;
            cur = nxt;
            if (impl_->added_trie[size_t(cur)].tok_id >= 0) {
                if (allow_special || !impl_->added_trie[size_t(cur)].is_special) {
                    best_id = impl_->added_trie[size_t(cur)].tok_id;
                    best_len = j - pos + 1u;
                }
            }
        }
        if (best_id >= 0) {
            if (pos > plain_start) impl_->encode_plain_span(text.substr(plain_start, pos - plain_start), out);
            out.push_back(best_id);
            pos += best_len;
            plain_start = pos;
        } else {
            ++pos;
        }
    }
    if (plain_start < text.size()) impl_->encode_plain_span(text.substr(plain_start), out);
    return out;
}

PromptEncoding UsvgTokenizer::build_svg_prompt(const std::string& prompt, int num_queries) const {
    // Exact match to modeling_unlimitedsvg.py:760-886 (sft_format='plain', crop_mode=False)
    PromptEncoding pe;
    const std::string tag = "<image>";
    const size_t pos = prompt.find(tag);
    const std::string before = (pos != std::string::npos) ? prompt.substr(0, pos) : "";
    const std::string after  = (pos != std::string::npos) ? prompt.substr(pos + tag.size()) : prompt;

    pe.input_ids.push_back(ModelConfig::kBosId);
    pe.image_mask.push_back(0u);

    if (!before.empty()) {
        const auto pre_ids = encode(before, false, true);
        pe.input_ids.insert(pe.input_ids.end(), pre_ids.begin(), pre_ids.end());
        pe.image_mask.insert(pe.image_mask.end(), pre_ids.size(), 0u);
    }

    const int n_vis = num_queries * (num_queries + 1) + 1; // 32 * 33 + 1 = 1057
    pe.vision_offset = int(pe.input_ids.size());
    pe.vision_count = n_vis;
    pe.input_ids.insert(pe.input_ids.end(), size_t(n_vis), ModelConfig::kImageTokenId);
    pe.image_mask.insert(pe.image_mask.end(), size_t(n_vis), 1u);

    if (!after.empty()) {
        const auto post_ids = encode(after, false, true);
        pe.input_ids.insert(pe.input_ids.end(), post_ids.begin(), post_ids.end());
        pe.image_mask.insert(pe.image_mask.end(), post_ids.size(), 0u);
    }
    return pe;
}

bool UsvgTokenizer::is_special(int32_t id) const noexcept {
    if (!loaded() || id < 0 || size_t(id) >= impl_->id_is_special.size()) return false;
    return impl_->id_is_special[size_t(id)] != 0u;
}

std::string UsvgTokenizer::decode_token(int32_t id, bool skip_special) const {
    if (!loaded() || id < 0 || size_t(id) >= impl_->id_to_token.size()) return {};
    if (skip_special && impl_->id_is_special[size_t(id)]) return {};
    const std::string& raw = impl_->id_to_token[size_t(id)];
    if (impl_->id_is_added[size_t(id)]) return raw;
    return bytelevel_to_bytes(raw);
}

std::string UsvgTokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    out.reserve(ids.size() * 4u);
    for (int32_t id : ids) out += decode_token(id, skip_special);
    return out;
}

} // namespace usvg
