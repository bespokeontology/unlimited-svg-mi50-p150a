// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Zero-Dependency JSON Parser & Compact Serializer for Unlimited-SVG.
#pragma once

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace usvg {

struct JsonValue {
    enum class Type { Null, Bool, Int, Double, String, Array, Object };
    Type type = Type::Null;
    bool b_val = false;
    int64_t i_val = 0;
    double d_val = 0.0;
    std::string s_val;
    std::vector<JsonValue> arr_val;
    std::map<std::string, JsonValue> obj_val;

    JsonValue() = default;
    JsonValue(bool v) : type(Type::Bool), b_val(v) {}
    JsonValue(int64_t v) : type(Type::Int), i_val(v), d_val(double(v)) {}
    JsonValue(double v) : type(Type::Double), i_val(int64_t(v)), d_val(v) {}
    JsonValue(const char* v) : type(Type::String), s_val(v ? v : "") {}
    JsonValue(std::string v) : type(Type::String), s_val(std::move(v)) {}

    static JsonValue make_null() { return JsonValue{}; }
    static JsonValue make_bool(bool v) { return JsonValue(v); }
    static JsonValue make_int(int64_t v) { return JsonValue(v); }
    static JsonValue make_double(double v) { return JsonValue(v); }
    static JsonValue make_string(std::string v) { return JsonValue(std::move(v)); }
    static JsonValue make_array() { JsonValue j; j.type = Type::Array; return j; }
    static JsonValue make_object() { JsonValue j; j.type = Type::Object; return j; }
    static JsonValue array() { return make_array(); }
    static JsonValue object() { return make_object(); }

    bool is_null()   const noexcept { return type == Type::Null; }
    bool is_bool()   const noexcept { return type == Type::Bool; }
    bool is_int()    const noexcept { return type == Type::Int; }
    bool is_number() const noexcept { return type == Type::Int || type == Type::Double; }
    bool is_string() const noexcept { return type == Type::String; }
    bool is_array()  const noexcept { return type == Type::Array; }
    bool is_object() const noexcept { return type == Type::Object; }

    bool as_bool(bool d = false) const noexcept { return is_bool() ? b_val : d; }
    int64_t as_int(int64_t d = 0) const noexcept {
        if (type == Type::Int) return i_val;
        if (type == Type::Double) return int64_t(d_val);
        return d;
    }
    double as_double(double d = 0.0) const noexcept {
        if (type == Type::Double) return d_val;
        if (type == Type::Int) return double(i_val);
        return d;
    }
    double as_number(double d = 0.0) const noexcept { return as_double(d); }
    const std::string& as_string() const {
        if (!is_string()) throw std::runtime_error("JsonValue: not a string");
        return s_val;
    }

    bool has(const std::string& k) const noexcept {
        return is_object() && obj_val.find(k) != obj_val.end();
    }
    const JsonValue& at(const std::string& k) const {
        auto it = obj_val.find(k);
        if (!is_object() || it == obj_val.end()) throw std::runtime_error("JsonValue: missing key " + k);
        return it->second;
    }
    const JsonValue& get(const std::string& k) const { return at(k); }
    JsonValue& operator[](const std::string& k) {
        if (type != Type::Object) { type = Type::Object; obj_val.clear(); }
        return obj_val[k];
    }
    void set(const std::string& k, JsonValue v) {
        type = Type::Object;
        obj_val[k] = std::move(v);
    }

    static void append_escaped(std::string& out, const std::string& s) {
        out.push_back('"');
        for (unsigned char c : s) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20u) {
                        char b[8];
                        std::snprintf(b, sizeof(b), "\\u%04x", unsigned(c));
                        out += b;
                    } else {
                        out.push_back(char(c));
                    }
            }
        }
        out.push_back('"');
    }

    void dump_to(std::string& out, int indent = -1, int level = 0) const {
        switch (type) {
            case Type::Null:   out += "null"; break;
            case Type::Bool:   out += (b_val ? "true" : "false"); break;
            case Type::Int:    out += std::to_string(i_val); break;
            case Type::Double: {
                if (!std::isfinite(d_val)) { out += "0.0"; break; }
                char b[64];
                std::snprintf(b, sizeof(b), "%.10g", d_val);
                out += b;
                break;
            }
            case Type::String: append_escaped(out, s_val); break;
            case Type::Array: {
                out.push_back('[');
                for (size_t i = 0; i < arr_val.size(); ++i) {
                    if (i > 0) out.push_back(',');
                    if (indent >= 0) { out.push_back('\n'); out.append(size_t((level + 1) * indent), ' '); }
                    arr_val[i].dump_to(out, indent, level + 1);
                }
                if (indent >= 0 && !arr_val.empty()) { out.push_back('\n'); out.append(size_t(level * indent), ' '); }
                out.push_back(']');
                break;
            }
            case Type::Object: {
                out.push_back('{');
                size_t idx = 0;
                for (const auto& kv : obj_val) {
                    if (idx++ > 0) out.push_back(',');
                    if (indent >= 0) { out.push_back('\n'); out.append(size_t((level + 1) * indent), ' '); }
                    append_escaped(out, kv.first);
                    out += (indent >= 0) ? ": " : ":";
                    kv.second.dump_to(out, indent, level + 1);
                }
                if (indent >= 0 && !obj_val.empty()) { out.push_back('\n'); out.append(size_t(level * indent), ' '); }
                out.push_back('}');
                break;
            }
        }
    }

    std::string dumps_compact() const { std::string s; dump_to(s, -1, 0); return s; }
    std::string dumps_pretty(int indent = 2) const { std::string s; dump_to(s, indent, 0); return s; }
};

inline std::string json_stringify(const JsonValue& v, bool pretty = false) {
    return pretty ? v.dumps_pretty(2) : v.dumps_compact();
}

class JsonParser {
public:
    static constexpr int kMaxDepth = 256;

    static JsonValue parse(const char* data, size_t len) {
        JsonParser p(data, len);
        p.skip_ws();
        JsonValue v = p.parse_value(0);
        p.skip_ws();
        if (p.pos_ != p.len_) throw std::runtime_error("JSON trailing characters");
        return v;
    }
    static JsonValue parse(const std::string& s) { return parse(s.data(), s.size()); }
    static bool try_parse(const std::string& s, JsonValue& out) noexcept {
        try { out = parse(s); return true; } catch (...) { return false; }
    }

private:
    const char* data_;
    size_t len_;
    size_t pos_ = 0;

    JsonParser(const char* d, size_t n) : data_(d), len_(n) {}

    void skip_ws() noexcept {
        while (pos_ < len_) {
            const unsigned char c = static_cast<unsigned char>(data_[pos_]);
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos_;
            else break;
        }
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(char(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(char(0xC0u | (cp >> 6)));
            out.push_back(char(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(char(0xE0u | (cp >> 12)));
            out.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(char(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(char(0xF0u | (cp >> 18)));
            out.push_back(char(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(char(0x80u | (cp & 0x3Fu)));
        }
    }

    uint32_t parse_hex4() {
        if (pos_ + 4 > len_) throw std::runtime_error("JSON truncated \\uXXXX");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = data_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
            else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
            else throw std::runtime_error("JSON bad hex escape");
        }
        return v;
    }

    std::string parse_string() {
        if (pos_ >= len_ || data_[pos_] != '"') throw std::runtime_error("JSON expected '\"'");
        ++pos_;
        std::string out;
        while (pos_ < len_) {
            const char c = data_[pos_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos_ >= len_) throw std::runtime_error("JSON truncated escape");
                const char e = data_[pos_++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800u && cp <= 0xDBFFu && pos_ + 2 <= len_ &&
                            data_[pos_] == '\\' && data_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            const uint32_t lo = parse_hex4();
                            if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("JSON unterminated string");
    }

    JsonValue parse_number() {
        const size_t start = pos_;
        if (pos_ < len_ && data_[pos_] == '-') ++pos_;
        while (pos_ < len_ && std::isdigit(static_cast<unsigned char>(data_[pos_]))) ++pos_;
        bool is_flt = false;
        if (pos_ < len_ && data_[pos_] == '.') {
            is_flt = true;
            ++pos_;
            while (pos_ < len_ && std::isdigit(static_cast<unsigned char>(data_[pos_]))) ++pos_;
        }
        if (pos_ < len_ && (data_[pos_] == 'e' || data_[pos_] == 'E')) {
            is_flt = true;
            ++pos_;
            if (pos_ < len_ && (data_[pos_] == '+' || data_[pos_] == '-')) ++pos_;
            while (pos_ < len_ && std::isdigit(static_cast<unsigned char>(data_[pos_]))) ++pos_;
        }
        const std::string tok(data_ + start, pos_ - start);
        if (is_flt) return JsonValue::make_double(std::strtod(tok.c_str(), nullptr));
        return JsonValue::make_int(std::strtoll(tok.c_str(), nullptr, 10));
    }

    JsonValue parse_value(int depth) {
        if (depth > kMaxDepth) throw std::runtime_error("JSON max depth exceeded");
        skip_ws();
        if (pos_ >= len_) throw std::runtime_error("JSON unexpected EOF");
        const char c = data_[pos_];
        if (c == '"') return JsonValue::make_string(parse_string());
        if (c == '{') {
            ++pos_;
            JsonValue obj = JsonValue::make_object();
            skip_ws();
            if (pos_ < len_ && data_[pos_] == '}') { ++pos_; return obj; }
            while (true) {
                skip_ws();
                std::string k = parse_string();
                skip_ws();
                if (pos_ >= len_ || data_[pos_] != ':') throw std::runtime_error("JSON expected ':'");
                ++pos_;
                JsonValue v = parse_value(depth + 1);
                obj.obj_val.emplace(std::move(k), std::move(v));
                skip_ws();
                if (pos_ < len_ && data_[pos_] == ',') { ++pos_; continue; }
                if (pos_ < len_ && data_[pos_] == '}') { ++pos_; break; }
                throw std::runtime_error("JSON expected ',' or '}'");
            }
            return obj;
        }
        if (c == '[') {
            ++pos_;
            JsonValue arr = JsonValue::make_array();
            skip_ws();
            if (pos_ < len_ && data_[pos_] == ']') { ++pos_; return arr; }
            while (true) {
                arr.arr_val.push_back(parse_value(depth + 1));
                skip_ws();
                if (pos_ < len_ && data_[pos_] == ',') { ++pos_; continue; }
                if (pos_ < len_ && data_[pos_] == ']') { ++pos_; break; }
                throw std::runtime_error("JSON expected ',' or ']'");
            }
            return arr;
        }
        if (c == 't' && pos_ + 4 <= len_ && std::memcmp(data_ + pos_, "true", 4) == 0) {
            pos_ += 4;
            return JsonValue::make_bool(true);
        }
        if (c == 'f' && pos_ + 5 <= len_ && std::memcmp(data_ + pos_, "false", 5) == 0) {
            pos_ += 5;
            return JsonValue::make_bool(false);
        }
        if (c == 'n' && pos_ + 4 <= len_ && std::memcmp(data_ + pos_, "null", 4) == 0) {
            pos_ += 4;
            return JsonValue::make_null();
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parse_number();
        throw std::runtime_error("JSON unexpected char");
    }
};

} // namespace usvg
