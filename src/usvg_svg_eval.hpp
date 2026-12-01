// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 SVG XML validator, XSS/external-href sanitizer, software SVG rasterizer
// (viewBox, transforms, paths M/L/H/V/C/S/Q/T/A/Z, shapes, linear/radial gradients, 2x2 AA),
// and exact RGB PSNR / windowed SSIM evaluator.
#pragma once

#include "usvg_image.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace usvg {

struct SvgStructuralStats {
    bool has_svg_root = false;
    bool xml_well_formed = false;
    int g_layer_count = 0;
    int g_id_count = 0;
    int path_count = 0;
    int rect_count = 0;
    int circle_count = 0;
    int ellipse_count = 0;
    int polygon_count = 0;
    int polyline_count = 0;
    int line_count = 0;
    int gradient_count = 0;
    int total_elements = 0;
    size_t svg_bytes = 0;
    float viewbox_x = 0.0f;
    float viewbox_y = 0.0f;
    float viewbox_w = 0.0f;
    float viewbox_h = 0.0f;
    std::string error_msg;
};

struct ImageQualityMetrics {
    double mse = 0.0;
    double psnr_db = 0.0;
    double ssim = 0.0;
};

namespace svg_detail {

inline std::string to_lower_ascii(const std::string& s) {
    std::string out = s;
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    }
    return out;
}

inline std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

struct XmlAttr {
    std::string name;
    std::string value;
};

struct XmlToken {
    enum Kind { kOpen, kClose, kSelfClose } kind = kOpen;
    std::string tag;
    std::vector<XmlAttr> attrs;
};

inline bool get_attr(const std::vector<XmlAttr>& attrs, const char* key, std::string& out) {
    for (const auto& a : attrs) {
        if (a.name == key) { out = a.value; return true; }
    }
    return false;
}

inline std::unordered_map<std::string, std::string> parse_style_attr(const std::string& style) {
    std::unordered_map<std::string, std::string> kv;
    size_t i = 0;
    while (i < style.size()) {
        size_t semi = style.find(';', i);
        if (semi == std::string::npos) semi = style.size();
        const std::string item = style.substr(i, semi - i);
        const size_t col = item.find(':');
        if (col != std::string::npos) {
            std::string k = to_lower_ascii(trim_ws(item.substr(0, col)));
            std::string v = trim_ws(item.substr(col + 1));
            if (!k.empty()) kv[std::move(k)] = std::move(v);
        }
        i = semi + 1;
    }
    return kv;
}

inline bool tokenize_svg_xml(const std::string& svg, std::vector<XmlToken>& out_tokens, std::string& err) {
    out_tokens.clear();
    size_t i = 0;
    const size_t n = svg.size();
    while (i < n) {
        const size_t lt = svg.find('<', i);
        if (lt == std::string::npos) break;
        i = lt + 1;
        if (i >= n) { err = "truncated '<'"; return false; }

        // Comments <!-- ... -->
        if (i + 2 < n && svg[i] == '!' && svg[i + 1] == '-' && svg[i + 2] == '-') {
            const size_t end = svg.find("-->", i + 3);
            if (end == std::string::npos) { err = "unclosed comment"; return false; }
            i = end + 3;
            continue;
        }
        // CDATA <![CDATA[ ... ]]>
        if (i + 8 <= n && svg.compare(i, 8, "![CDATA[") == 0) {
            const size_t end = svg.find("]]>", i + 8);
            if (end == std::string::npos) { err = "unclosed CDATA"; return false; }
            i = end + 3;
            continue;
        }
        // Processing instruction <? ... ?> or <!DOCTYPE ...>
        if (svg[i] == '?') {
            const size_t end = svg.find("?>", i + 1);
            if (end == std::string::npos) { err = "unclosed PI"; return false; }
            i = end + 2;
            continue;
        }
        if (svg[i] == '!') {
            const size_t end = svg.find('>', i + 1);
            if (end == std::string::npos) { err = "unclosed declaration"; return false; }
            i = end + 1;
            continue;
        }

        XmlToken tok;
        if (svg[i] == '/') {
            tok.kind = XmlToken::kClose;
            ++i;
            while (i < n && std::isspace(static_cast<unsigned char>(svg[i]))) ++i;
            const size_t t0 = i;
            while (i < n && !std::isspace(static_cast<unsigned char>(svg[i])) && svg[i] != '>') ++i;
            tok.tag = svg.substr(t0, i - t0);
            while (i < n && std::isspace(static_cast<unsigned char>(svg[i]))) ++i;
            if (i >= n || svg[i] != '>') { err = "malformed closing tag </" + tok.tag; return false; }
            ++i;
            out_tokens.push_back(std::move(tok));
            continue;
        }

        // Opening or self-closing tag
        const size_t t0 = i;
        while (i < n && !std::isspace(static_cast<unsigned char>(svg[i])) && svg[i] != '>' && svg[i] != '/') ++i;
        tok.tag = svg.substr(t0, i - t0);
        if (tok.tag.empty()) { err = "empty tag name"; return false; }

        while (i < n) {
            while (i < n && std::isspace(static_cast<unsigned char>(svg[i]))) ++i;
            if (i >= n) { err = "unclosed tag <" + tok.tag; return false; }
            if (svg[i] == '>') { tok.kind = XmlToken::kOpen; ++i; break; }
            if (svg[i] == '/' && i + 1 < n && svg[i + 1] == '>') {
                tok.kind = XmlToken::kSelfClose;
                i += 2;
                break;
            }
            // Attribute name
            const size_t a0 = i;
            while (i < n && !std::isspace(static_cast<unsigned char>(svg[i])) && svg[i] != '=' && svg[i] != '>' && svg[i] != '/') ++i;
            std::string aname = svg.substr(a0, i - a0);
            while (i < n && std::isspace(static_cast<unsigned char>(svg[i]))) ++i;
            std::string aval;
            if (i < n && svg[i] == '=') {
                ++i;
                while (i < n && std::isspace(static_cast<unsigned char>(svg[i]))) ++i;
                if (i < n && (svg[i] == '"' || svg[i] == '\'')) {
                    const char q = svg[i++];
                    const size_t v0 = i;
                    while (i < n && svg[i] != q) ++i;
                    if (i >= n) { err = "unclosed quote in attr " + aname; return false; }
                    aval = svg.substr(v0, i - v0);
                    ++i;
                } else {
                    const size_t v0 = i;
                    while (i < n && !std::isspace(static_cast<unsigned char>(svg[i])) && svg[i] != '>') ++i;
                    aval = svg.substr(v0, i - v0);
                }
            }
            if (!aname.empty()) tok.attrs.push_back({std::move(aname), std::move(aval)});
        }
        out_tokens.push_back(std::move(tok));
    }
    return true;
}

// Parse floats from SVG coordinate / viewBox strings
inline std::vector<float> parse_number_list(const std::string& s) {
    std::vector<float> vals;
    const char* p = s.c_str();
    const char* end = p + s.size();
    while (p < end) {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ',')) ++p;
        if (p >= end) break;
        char* next = nullptr;
        const float v = std::strtof(p, &next);
        if (next == p) { ++p; continue; }
        vals.push_back(v);
        p = next;
    }
    return vals;
}

inline float parse_float_attr(const std::string& s, float def_val) {
    if (s.empty()) return def_val;
    char* next = nullptr;
    const float v = std::strtof(s.c_str(), &next);
    return (next != s.c_str()) ? v : def_val;
}

struct Rgba {
    float r = 0.0f, g = 0.0f, b = 0.0f, a = 1.0f;
};

struct GradStop {
    float offset = 0.0f;
    Rgba color{0, 0, 0, 1};
};

struct SvgGradient {
    bool is_radial = false;
    bool user_space = false; // userSpaceOnUse vs objectBoundingBox
    float x1 = 0.0f, y1 = 0.0f, x2 = 1.0f, y2 = 0.0f;
    float cx = 0.5f, cy = 0.5f, r = 0.5f;
    std::vector<GradStop> stops;
};

struct Paint {
    enum Kind { kNone, kSolid, kGradient } kind = kSolid;
    Rgba color{0.0f, 0.0f, 0.0f, 1.0f};
    std::string grad_id;
};

inline bool parse_color(const std::string& raw, Rgba& out) {
    std::string s = to_lower_ascii(trim_ws(raw));
    if (s.empty() || s == "none" || s == "transparent") {
        out = {0, 0, 0, 0};
        return false;
    }
    if (s[0] == '#') {
        auto hex1 = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
            return 0;
        };
        if (s.size() == 4) {
            out.r = float(hex1(s[1]) * 17) / 255.0f;
            out.g = float(hex1(s[2]) * 17) / 255.0f;
            out.b = float(hex1(s[3]) * 17) / 255.0f;
            out.a = 1.0f;
            return true;
        }
        if (s.size() >= 7) {
            out.r = float(hex1(s[1]) * 16 + hex1(s[2])) / 255.0f;
            out.g = float(hex1(s[3]) * 16 + hex1(s[4])) / 255.0f;
            out.b = float(hex1(s[5]) * 16 + hex1(s[6])) / 255.0f;
            out.a = (s.size() >= 9) ? (float(hex1(s[7]) * 16 + hex1(s[8])) / 255.0f) : 1.0f;
            return true;
        }
    }
    if (s.rfind("rgb(", 0) == 0 || s.rfind("rgba(", 0) == 0) {
        const size_t lp = s.find('(');
        const size_t rp = s.find(')');
        if (lp != std::string::npos && rp != std::string::npos && rp > lp) {
            const auto nums = parse_number_list(s.substr(lp + 1, rp - lp - 1));
            if (nums.size() >= 3) {
                out.r = std::max(0.0f, std::min(1.0f, nums[0] / 255.0f));
                out.g = std::max(0.0f, std::min(1.0f, nums[1] / 255.0f));
                out.b = std::max(0.0f, std::min(1.0f, nums[2] / 255.0f));
                out.a = (nums.size() >= 4) ? std::max(0.0f, std::min(1.0f, nums[3])) : 1.0f;
                return true;
            }
        }
    }
    static const std::unordered_map<std::string, uint32_t> kNamed = {
        {"black", 0x000000}, {"white", 0xFFFFFF}, {"red", 0xFF0000}, {"green", 0x008000},
        {"lime", 0x00FF00}, {"blue", 0x0000FF}, {"yellow", 0xFFFF00}, {"cyan", 0x00FFFF},
        {"aqua", 0x00FFFF}, {"magenta", 0xFF00FF}, {"fuchsia", 0xFF00FF}, {"silver", 0xC0C0C0},
        {"gray", 0x808080}, {"grey", 0x808080}, {"maroon", 0x800000}, {"olive", 0x808000},
        {"purple", 0x800080}, {"teal", 0x008080}, {"navy", 0x000080}, {"orange", 0xFFA500},
        {"gold", 0xFFD700}, {"pink", 0xFFC0CB}, {"brown", 0xA52A2A}, {"indigo", 0x4B0082},
        {"violet", 0xEE82EE}, {"coral", 0xFF7F50}, {"crimson", 0xDC143C}, {"darkgray", 0xA9A9A9},
        {"lightgray", 0xD3D3D3}, {"skyblue", 0x87CEEB}, {"steelblue", 0x4682B4}, {"beige", 0xF5F5DC}
    };
    auto it = kNamed.find(s);
    if (it != kNamed.end()) {
        const uint32_t c = it->second;
        out.r = float((c >> 16) & 0xFFu) / 255.0f;
        out.g = float((c >> 8) & 0xFFu) / 255.0f;
        out.b = float(c & 0xFFu) / 255.0f;
        out.a = 1.0f;
        return true;
    }
    return false;
}

inline Paint parse_paint(const std::string& raw) {
    Paint p;
    const std::string s = trim_ws(raw);
    const std::string lo = to_lower_ascii(s);
    if (lo.empty() || lo == "none" || lo == "transparent") {
        p.kind = Paint::kNone;
        return p;
    }
    if (lo.rfind("url(", 0) == 0) {
        const size_t hash = s.find('#');
        const size_t rp = s.find(')');
        if (hash != std::string::npos && rp != std::string::npos && rp > hash + 1) {
            p.kind = Paint::kGradient;
            p.grad_id = trim_ws(s.substr(hash + 1, rp - hash - 1));
            while (!p.grad_id.empty() && (p.grad_id.back() == '\'' || p.grad_id.back() == '"')) p.grad_id.pop_back();
            return p;
        }
    }
    if (parse_color(s, p.color)) {
        p.kind = Paint::kSolid;
    } else {
        p.kind = Paint::kNone;
    }
    return p;
}

// 2D affine matrix [a c e; b d f; 0 0 1]
struct Mat2D {
    float a = 1.0f, b = 0.0f, c = 0.0f, d = 1.0f, e = 0.0f, f = 0.0f;
    std::pair<float, float> apply(float x, float y) const noexcept {
        return {a * x + c * y + e, b * x + d * y + f};
    }
    static Mat2D mul(const Mat2D& m1, const Mat2D& m2) noexcept {
        return {
            m1.a * m2.a + m1.c * m2.b,
            m1.b * m2.a + m1.d * m2.b,
            m1.a * m2.c + m1.c * m2.d,
            m1.b * m2.c + m1.d * m2.d,
            m1.a * m2.e + m1.c * m2.f + m1.e,
            m1.b * m2.e + m1.d * m2.f + m1.f
        };
    }
};

inline Mat2D parse_transform(const std::string& tf) {
    Mat2D cur;
    size_t i = 0;
    while (i < tf.size()) {
        while (i < tf.size() && !std::isalpha(static_cast<unsigned char>(tf[i]))) ++i;
        if (i >= tf.size()) break;
        const size_t n0 = i;
        while (i < tf.size() && std::isalpha(static_cast<unsigned char>(tf[i]))) ++i;
        const std::string fn = to_lower_ascii(tf.substr(n0, i - n0));
        const size_t lp = tf.find('(', i);
        const size_t rp = (lp != std::string::npos) ? tf.find(')', lp + 1) : std::string::npos;
        if (lp == std::string::npos || rp == std::string::npos) break;
        const auto args = parse_number_list(tf.substr(lp + 1, rp - lp - 1));
        i = rp + 1;
        Mat2D m;
        if (fn == "translate" && !args.empty()) {
            m.e = args[0];
            m.f = (args.size() >= 2) ? args[1] : 0.0f;
        } else if (fn == "scale" && !args.empty()) {
            m.a = args[0];
            m.d = (args.size() >= 2) ? args[1] : args[0];
        } else if (fn == "rotate" && !args.empty()) {
            const float rad = args[0] * 3.14159265358979323846f / 180.0f;
            const float cs = std::cos(rad), sn = std::sin(rad);
            m = {cs, sn, -sn, cs, 0.0f, 0.0f};
            if (args.size() >= 3) {
                Mat2D t1{1, 0, 0, 1, args[1], args[2]};
                Mat2D t2{1, 0, 0, 1, -args[1], -args[2]};
                m = Mat2D::mul(Mat2D::mul(t1, m), t2);
            }
        } else if (fn == "matrix" && args.size() >= 6) {
            m = {args[0], args[1], args[2], args[3], args[4], args[5]};
        } else if (fn == "skewx" && !args.empty()) {
            m.c = std::tan(args[0] * 3.14159265358979323846f / 180.0f);
        } else if (fn == "skewy" && !args.empty()) {
            m.b = std::tan(args[0] * 3.14159265358979323846f / 180.0f);
        }
        cur = Mat2D::mul(cur, m);
    }
    return cur;
}

struct Pt { float x, y; };
struct SubPath {
    std::vector<Pt> pts;
    bool closed = false;
};

inline void flatten_cubic(float x0, float y0, float x1, float y1, float x2, float y2, float x3, float y3,
                          std::vector<Pt>& out, int depth = 0) {
    const float dx = x3 - x0, dy = y3 - y0;
    const float d2 = std::fabs((x1 - x3) * dy - (y1 - y3) * dx);
    const float d3 = std::fabs((x2 - x3) * dy - (y2 - y3) * dx);
    const float len2 = dx * dx + dy * dy;
    if (depth >= 7 || (d2 + d3) * (d2 + d3) <= 0.25f * std::max(1.0f, len2)) {
        out.push_back({x3, y3});
        return;
    }
    const float x01 = 0.5f * (x0 + x1), y01 = 0.5f * (y0 + y1);
    const float x12 = 0.5f * (x1 + x2), y12 = 0.5f * (y1 + y2);
    const float x23 = 0.5f * (x2 + x3), y23 = 0.5f * (y2 + y3);
    const float x012 = 0.5f * (x01 + x12), y012 = 0.5f * (y01 + y12);
    const float x123 = 0.5f * (x12 + x23), y123 = 0.5f * (y12 + y23);
    const float x0123 = 0.5f * (x012 + x123), y0123 = 0.5f * (y012 + y123);
    flatten_cubic(x0, y0, x01, y01, x012, y012, x0123, y0123, out, depth + 1);
    flatten_cubic(x0123, y0123, x123, y123, x23, y23, x3, y3, out, depth + 1);
}

inline void flatten_arc(float x1, float y1, float rx, float ry, float x_rot_deg,
                        int large_arc, int sweep, float x2, float y2, std::vector<Pt>& out) {
    if (std::fabs(x1 - x2) < 1e-6f && std::fabs(y1 - y2) < 1e-6f) return;
    rx = std::fabs(rx); ry = std::fabs(ry);
    if (rx < 1e-5f || ry < 1e-5f) { out.push_back({x2, y2}); return; }
    const float phi = x_rot_deg * 3.14159265358979323846f / 180.0f;
    const float cp = std::cos(phi), sp = std::sin(phi);
    const float dx2 = 0.5f * (x1 - x2), dy2 = 0.5f * (y1 - y2);
    const float x1p = cp * dx2 + sp * dy2;
    const float y1p = -sp * dx2 + cp * dy2;
    float rx2 = rx * rx, ry2 = ry * ry;
    const float x1p2 = x1p * x1p, y1p2 = y1p * y1p;
    const float lam = x1p2 / rx2 + y1p2 / ry2;
    if (lam > 1.0f) {
        const float s = std::sqrt(lam);
        rx *= s; ry *= s; rx2 = rx * rx; ry2 = ry * ry;
    }
    const float num = std::max(0.0f, rx2 * ry2 - rx2 * y1p2 - ry2 * x1p2);
    const float den = std::max(1e-9f, rx2 * y1p2 + ry2 * x1p2);
    float coef = std::sqrt(num / den);
    if (large_arc == sweep) coef = -coef;
    const float cxp = coef * (rx * y1p / ry);
    const float cyp = coef * (-ry * x1p / rx);
    const float cx = cp * cxp - sp * cyp + 0.5f * (x1 + x2);
    const float cy = sp * cxp + cp * cyp + 0.5f * (y1 + y2);
    auto vec_ang = [](float ux, float uy, float vx, float vy) -> float {
        const float dot = ux * vx + uy * vy;
        const float len = std::max(1e-9f, std::sqrt((ux * ux + uy * uy) * (vx * vx + vy * vy)));
        float a = std::acos(std::max(-1.0f, std::min(1.0f, dot / len)));
        if (ux * vy - uy * vx < 0.0f) a = -a;
        return a;
    };
    const float ux = (x1p - cxp) / rx, uy = (y1p - cyp) / ry;
    const float vx = (-x1p - cxp) / rx, vy = (-y1p - cyp) / ry;
    const float t1 = vec_ang(1.0f, 0.0f, ux, uy);
    float dt = vec_ang(ux, uy, vx, vy);
    const float two_pi = 6.28318530717958647692f;
    if (!sweep && dt > 0.0f) dt -= two_pi;
    else if (sweep && dt < 0.0f) dt += two_pi;
    const int segs = std::max(4, std::min(48, int(std::ceil(std::fabs(dt) / 0.2f))));
    for (int s = 1; s <= segs; ++s) {
        const float ang = t1 + dt * (float(s) / float(segs));
        const float ca = std::cos(ang), sa = std::sin(ang);
        out.push_back({cx + cp * rx * ca - sp * ry * sa, cy + sp * rx * ca + cp * ry * sa});
    }
}

// Parse full SVG path `d="..."` string into flattened polylines
inline std::vector<SubPath> parse_svg_path_d(const std::string& d) {
    std::vector<SubPath> paths;
    const char* p = d.c_str();
    const char* end = p + d.size();
    auto skip_sep = [&]() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ',')) ++p;
    };
    auto has_num = [&]() -> bool {
        skip_sep();
        if (p >= end) return false;
        return (*p >= '0' && *p <= '9') || *p == '+' || *p == '-' || *p == '.';
    };
    auto read_num = [&]() -> float {
        skip_sep();
        char* nxt = nullptr;
        const float v = std::strtof(p, &nxt);
        p = (nxt != p) ? nxt : (p + 1);
        return v;
    };
    auto read_flag = [&]() -> int {
        skip_sep();
        if (p < end && (*p == '0' || *p == '1')) return (*p++ == '1') ? 1 : 0;
        return int(read_num()) != 0 ? 1 : 0;
    };

    char cmd = 0;
    float cx = 0.0f, cy = 0.0f, sx = 0.0f, sy = 0.0f;
    float last_ctrl_x = 0.0f, last_ctrl_y = 0.0f;
    char prev_cmd = 0;
    SubPath cur;

    auto flush_cur = [&]() {
        if (!cur.pts.empty()) {
            paths.push_back(std::move(cur));
            cur = SubPath{};
        }
    };

    while (p < end) {
        skip_sep();
        if (p >= end) break;
        if (std::isalpha(static_cast<unsigned char>(*p))) {
            cmd = *p++;
        } else if (cmd == 0) {
            ++p;
            continue;
        }

        if (cmd == 'Z' || cmd == 'z') {
            if (!cur.pts.empty()) {
                cur.closed = true;
                cx = sx; cy = sy;
                flush_cur();
            }
            prev_cmd = cmd;
            cmd = 0;
            continue;
        }

        bool first_pair = true;
        while (has_num()) {
            const bool rel = (cmd >= 'a' && cmd <= 'z');
            const char uc = rel ? char(cmd - 'a' + 'A') : cmd;
            if (uc == 'M') {
                const float nx = read_num() + (rel ? cx : 0.0f);
                const float ny = read_num() + (rel ? cy : 0.0f);
                if (first_pair) {
                    flush_cur();
                    sx = nx; sy = ny;
                    cur.pts.push_back({nx, ny});
                    first_pair = false;
                } else {
                    cur.pts.push_back({nx, ny});
                }
                cx = nx; cy = ny;
            } else if (uc == 'L') {
                const float nx = read_num() + (rel ? cx : 0.0f);
                const float ny = read_num() + (rel ? cy : 0.0f);
                if (cur.pts.empty()) { cur.pts.push_back({cx, cy}); sx = cx; sy = cy; }
                cur.pts.push_back({nx, ny});
                cx = nx; cy = ny;
            } else if (uc == 'H') {
                const float nx = read_num() + (rel ? cx : 0.0f);
                if (cur.pts.empty()) { cur.pts.push_back({cx, cy}); sx = cx; sy = cy; }
                cur.pts.push_back({nx, cy});
                cx = nx;
            } else if (uc == 'V') {
                const float ny = read_num() + (rel ? cy : 0.0f);
                if (cur.pts.empty()) { cur.pts.push_back({cx, cy}); sx = cx; sy = cy; }
                cur.pts.push_back({cx, ny});
                cy = ny;
            } else if (uc == 'C') {
                const float x1 = read_num() + (rel ? cx : 0.0f);
                const float y1 = read_num() + (rel ? cy : 0.0f);
                const float x2 = read_num() + (rel ? cx : 0.0f);
                const float y2 = read_num() + (rel ? cy : 0.0f);
                const float x3 = read_num() + (rel ? cx : 0.0f);
                const float y3 = read_num() + (rel ? cy : 0.0f);
                if (cur.pts.empty()) { cur.pts.push_back({cx, cy}); sx = cx; sy = cy; }
                flatten_cubic(cx, cy, x1, y1, x2, y2, x3, y3, cur.pts);
                last_ctrl_x = x2; last_ctrl_y = y2;
                cx = x3; cy = y3;
            } else if (uc == 'S') {
                const bool had_c = (prev_cmd == 'C' || prev_cmd == 'c' || prev_cmd == 'S' || prev_cmd == 's');
                const float x1 = had_c ? (2.0f * cx - last_ctrl_x) : cx;
                const float y1 = had_c ? (2.0f * cy - last_ctrl_y) : cy;
                const float x2 = read_num() + (rel ? cx : 0.0f);
                const float y2 = read_num() + (rel ? cy : 0.0f);
                const float x3 = read_num() + (rel ? cx : 0.0f);
                const float y3 = read_num() + (rel ? cy : 0.0f);
                if (cur.pts.empty()) { cur.pts.push_back({cx, cy}); sx = cx; sy = cy; }
                flatten_cubic(cx, cy, x1, y1, x2, y2, x3, y3, cur.pts);
                last_ctrl_x = x2; last_ctrl_y = y2;
                cx = x3; cy = y3;
            } else if (uc == 'Q') {
                const float qx = read_num() + (rel ? cx : 0.0f);
                const float qy = read_num() + (rel ? cy : 0.0f);
                const float x3 = read_num() + (rel ? cx : 0.0f);
                const float y3 = read_num() + (rel ? cy : 0.0f);
                if (cur.pts.empty()) { cur.pts.push_back({cx, cy}); sx = cx; sy = cy; }
                flatten_cubic(cx, cy, cx + 2.0f / 3.0f * (qx - cx), cy + 2.0f / 3.0f * (qy - cy),
                              x3 + 2.0f / 3.0f * (qx - x3), y3 + 2.0f / 3.0f * (qy - y3), x3, y3, cur.pts);
                last_ctrl_x = qx; last_ctrl_y = qy;
                cx = x3; cy = y3;
            } else if (uc == 'T') {
                const bool had_q = (prev_cmd == 'Q' || prev_cmd == 'q' || prev_cmd == 'T' || prev_cmd == 't');
                const float qx = had_q ? (2.0f * cx - last_ctrl_x) : cx;
                const float qy = had_q ? (2.0f * cy - last_ctrl_y) : cy;
                const float x3 = read_num() + (rel ? cx : 0.0f);
                const float y3 = read_num() + (rel ? cy : 0.0f);
                if (cur.pts.empty()) { cur.pts.push_back({cx, cy}); sx = cx; sy = cy; }
                flatten_cubic(cx, cy, cx + 2.0f / 3.0f * (qx - cx), cy + 2.0f / 3.0f * (qy - cy),
                              x3 + 2.0f / 3.0f * (qx - x3), y3 + 2.0f / 3.0f * (qy - y3), x3, y3, cur.pts);
                last_ctrl_x = qx; last_ctrl_y = qy;
                cx = x3; cy = y3;
            } else if (uc == 'A') {
                const float rx = read_num();
                const float ry = read_num();
                const float rot = read_num();
                const int la = read_flag();
                const int sw = read_flag();
                const float x2 = read_num() + (rel ? cx : 0.0f);
                const float y2 = read_num() + (rel ? cy : 0.0f);
                if (cur.pts.empty()) { cur.pts.push_back({cx, cy}); sx = cx; sy = cy; }
                flatten_arc(cx, cy, rx, ry, rot, la, sw, x2, y2, cur.pts);
                cx = x2; cy = y2;
            } else {
                break;
            }
            prev_cmd = cmd;
        }
    }
    flush_cur();
    return paths;
}

inline Rgba eval_gradient(const SvgGradient& g, float x, float y, float minx, float miny, float bw, float bh) {
    if (g.stops.empty()) return {0, 0, 0, 1};
    float t = 0.0f;
    if (!g.is_radial) {
        const float x1 = g.user_space ? g.x1 : (minx + g.x1 * bw);
        const float y1 = g.user_space ? g.y1 : (miny + g.y1 * bh);
        const float x2 = g.user_space ? g.x2 : (minx + g.x2 * bw);
        const float y2 = g.user_space ? g.y2 : (miny + g.y2 * bh);
        const float dx = x2 - x1, dy = y2 - y1;
        const float d2 = dx * dx + dy * dy;
        t = (d2 > 1e-8f) ? ((x - x1) * dx + (y - y1) * dy) / d2 : 0.0f;
    } else {
        const float cx = g.user_space ? g.cx : (minx + g.cx * bw);
        const float cy = g.user_space ? g.cy : (miny + g.cy * bh);
        const float r  = g.user_space ? g.r  : (g.r * std::max(bw, bh));
        const float dist = std::sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy));
        t = (r > 1e-8f) ? (dist / r) : 1.0f;
    }
    t = std::max(0.0f, std::min(1.0f, t));
    if (t <= g.stops.front().offset) return g.stops.front().color;
    if (t >= g.stops.back().offset) return g.stops.back().color;
    for (size_t i = 0; i + 1 < g.stops.size(); ++i) {
        const auto& a = g.stops[i];
        const auto& b = g.stops[i + 1];
        if (t >= a.offset && t <= b.offset) {
            const float span = std::max(1e-6f, b.offset - a.offset);
            const float u = (t - a.offset) / span;
            return {
                a.color.r + (b.color.r - a.color.r) * u,
                a.color.g + (b.color.g - a.color.g) * u,
                a.color.b + (b.color.b - a.color.b) * u,
                a.color.a + (b.color.a - a.color.a) * u
            };
        }
    }
    return g.stops.back().color;
}

struct DrawState {
    Mat2D xform;
    Paint fill{Paint::kSolid, {0, 0, 0, 1}, ""};
    Paint stroke{Paint::kNone, {0, 0, 0, 1}, ""};
    float stroke_width = 1.0f;
    float opacity = 1.0f;
    float fill_opacity = 1.0f;
    float stroke_opacity = 1.0f;
    bool evenodd = false;
};

struct Edge {
    float x0, y0, x1, y1;
    int dir;
};

inline void raster_fill_subpaths(std::vector<float>& fb, int W, int H,
                                 const std::vector<SubPath>& subpaths,
                                 const Paint& paint, float eff_opacity, bool evenodd,
                                 const std::unordered_map<std::string, SvgGradient>& grads,
                                 float inv_scale_x, float inv_scale_y, float vb_x, float vb_y) {
    if (paint.kind == Paint::kNone || eff_opacity <= 1e-4f) return;
    std::vector<Edge> edges;
    float miny_s = float(H), maxy_s = 0.0f;
    float bminx = 1e9f, bminy = 1e9f, bmaxx = -1e9f, bmaxy = -1e9f;
    for (const auto& sp : subpaths) {
        if (sp.pts.size() < 2) continue;
        const size_t n = sp.pts.size();
        for (size_t i = 0; i < n; ++i) {
            const Pt& a = sp.pts[i];
            const Pt& b = sp.pts[(i + 1) % n];
            bminx = std::min(bminx, a.x); bmaxx = std::max(bmaxx, a.x);
            bminy = std::min(bminy, a.y); bmaxy = std::max(bmaxy, a.y);
            if (std::fabs(a.y - b.y) < 1e-5f) continue;
            if (a.y < b.y) {
                edges.push_back({a.x, a.y, b.x, b.y, 1});
                miny_s = std::min(miny_s, a.y);
                maxy_s = std::max(maxy_s, b.y);
            } else {
                edges.push_back({b.x, b.y, a.x, a.y, -1});
                miny_s = std::min(miny_s, b.y);
                maxy_s = std::max(maxy_s, a.y);
            }
        }
    }
    if (edges.empty()) return;
    const SvgGradient* grad_ptr = nullptr;
    if (paint.kind == Paint::kGradient) {
        auto it = grads.find(paint.grad_id);
        if (it != grads.end()) grad_ptr = &it->second;
        else return; // Skip unimplemented <pattern>/external url(#id) instead of filling solid black
    }
    const float vb_minx = vb_x + bminx * inv_scale_x;
    const float vb_miny = vb_y + bminy * inv_scale_y;
    const float vb_bw = std::max(1e-4f, (bmaxx - bminx) * inv_scale_x);
    const float vb_bh = std::max(1e-4f, (bmaxy - bminy) * inv_scale_y);

    const int y0 = std::max(0, int(std::floor(miny_s)));
    const int y1 = std::min(H - 1, int(std::ceil(maxy_s)));
    std::vector<std::pair<float, int>> xs;
    xs.reserve(64);

    for (int y = y0; y <= y1; ++y) {
        const float sy = float(y) + 0.5f;
        xs.clear();
        for (const auto& e : edges) {
            if (sy >= e.y0 && sy < e.y1) {
                const float x = e.x0 + (sy - e.y0) * (e.x1 - e.x0) / (e.y1 - e.y0);
                xs.push_back({x, e.dir});
            }
        }
        if (xs.size() < 2) continue;
        std::sort(xs.begin(), xs.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        int wind = 0;
        for (size_t i = 0; i + 1 < xs.size(); ++i) {
            wind += xs[i].second;
            const bool inside = evenodd ? ((wind & 1) != 0) : (wind != 0);
            if (!inside) continue;
            const int x_start = std::max(0, int(std::ceil(xs[i].first - 0.5f)));
            const int x_end   = std::min(W - 1, int(std::floor(xs[i + 1].first - 0.5f)));
            for (int x = x_start; x <= x_end; ++x) {
                Rgba col = paint.color;
                if (grad_ptr != nullptr) {
                    const float vx = vb_x + (float(x) + 0.5f) * inv_scale_x;
                    const float vy = vb_y + sy * inv_scale_y;
                    col = eval_gradient(*grad_ptr, vx, vy, vb_minx, vb_miny, vb_bw, vb_bh);
                }
                const float a = std::max(0.0f, std::min(1.0f, col.a * eff_opacity));
                float* dst = fb.data() + (size_t(y) * size_t(W) + size_t(x)) * 3u;
                dst[0] = dst[0] * (1.0f - a) + col.r * a;
                dst[1] = dst[1] * (1.0f - a) + col.g * a;
                dst[2] = dst[2] * (1.0f - a) + col.b * a;
            }
        }
    }
}

inline void raster_stroke_subpaths(std::vector<float>& fb, int W, int H,
                                   const std::vector<SubPath>& subpaths,
                                   const Paint& stroke, float stroke_w, float eff_opacity,
                                   const std::unordered_map<std::string, SvgGradient>& grads,
                                   float inv_scale_x, float inv_scale_y, float vb_x, float vb_y) {
    if (stroke.kind == Paint::kNone || eff_opacity <= 1e-4f || stroke_w <= 1e-4f) return;
    const float hw = std::max(0.5f, 0.5f * stroke_w);
    std::vector<SubPath> quads;
    for (const auto& sp : subpaths) {
        if (sp.pts.size() < 2) continue;
        const size_t segs = sp.closed ? sp.pts.size() : (sp.pts.size() - 1);
        for (size_t i = 0; i < segs; ++i) {
            const Pt& a = sp.pts[i];
            const Pt& b = sp.pts[(i + 1) % sp.pts.size()];
            const float dx = b.x - a.x, dy = b.y - a.y;
            const float len = std::sqrt(dx * dx + dy * dy);
            if (len < 1e-4f) continue;
            const float nx = -dy / len * hw, ny = dx / len * hw;
            SubPath q;
            q.closed = true;
            q.pts = {{a.x + nx, a.y + ny}, {b.x + nx, b.y + ny}, {b.x - nx, b.y - ny}, {a.x - nx, a.y - ny}};
            quads.push_back(std::move(q));
        }
    }
    if (!quads.empty()) {
        raster_fill_subpaths(fb, W, H, quads, stroke, eff_opacity, false, grads, inv_scale_x, inv_scale_y, vb_x, vb_y);
    }
}

} // namespace svg_detail

// Extract the first `<svg ...>...</svg>` span (or from `<svg` to end if truncated).
inline std::string extract_svg_fragment(const std::string& raw) {
    const size_t s = raw.find("<svg");
    if (s == std::string::npos) return {};
    const size_t e = raw.rfind("</svg>");
    if (e != std::string::npos && e > s) return raw.substr(s, e - s + 6u);
    return raw.substr(s);
}

// Strict structural XML validator & element counter for Unlimited-SVG outputs.
inline SvgStructuralStats validate_svg(const std::string& raw) {
    SvgStructuralStats st;
    const std::string svg = extract_svg_fragment(raw);
    if (svg.empty()) {
        st.error_msg = "missing <svg root";
        return st;
    }
    st.svg_bytes = svg.size();
    std::vector<svg_detail::XmlToken> toks;
    if (!svg_detail::tokenize_svg_xml(svg, toks, st.error_msg)) return st;

    std::vector<std::string> stack;
    for (const auto& t : toks) {
        if (t.kind == svg_detail::XmlToken::kOpen || t.kind == svg_detail::XmlToken::kSelfClose) {
            ++st.total_elements;
            if (t.tag == "svg") {
                st.has_svg_root = true;
                std::string vb;
                if (svg_detail::get_attr(t.attrs, "viewBox", vb)) {
                    const auto nums = svg_detail::parse_number_list(vb);
                    if (nums.size() >= 4) {
                        st.viewbox_x = nums[0]; st.viewbox_y = nums[1];
                        st.viewbox_w = nums[2]; st.viewbox_h = nums[3];
                    }
                }
                if (st.viewbox_w <= 0.0f) {
                    std::string ws, hs;
                    if (svg_detail::get_attr(t.attrs, "width", ws)) st.viewbox_w = svg_detail::parse_float_attr(ws, 0.0f);
                    if (svg_detail::get_attr(t.attrs, "height", hs)) st.viewbox_h = svg_detail::parse_float_attr(hs, 0.0f);
                }
            } else if (t.tag == "g") {
                ++st.g_layer_count;
                std::string gid;
                if (svg_detail::get_attr(t.attrs, "id", gid) && !gid.empty()) ++st.g_id_count;
            } else if (t.tag == "path") {
                ++st.path_count;
            } else if (t.tag == "rect") {
                ++st.rect_count;
            } else if (t.tag == "circle") {
                ++st.circle_count;
            } else if (t.tag == "ellipse") {
                ++st.ellipse_count;
            } else if (t.tag == "polygon") {
                ++st.polygon_count;
            } else if (t.tag == "polyline") {
                ++st.polyline_count;
            } else if (t.tag == "line") {
                ++st.line_count;
            } else if (t.tag == "linearGradient" || t.tag == "radialGradient") {
                ++st.gradient_count;
            }
            if (t.kind == svg_detail::XmlToken::kOpen) stack.push_back(t.tag);
        } else {
            if (stack.empty() || stack.back() != t.tag) {
                st.error_msg = "mismatched closing tag </" + t.tag + ">";
                return st;
            }
            stack.pop_back();
        }
    }
    if (!st.has_svg_root) {
        st.error_msg = "no <svg> root";
        return st;
    }
    if (!stack.empty()) {
        st.error_msg = "unclosed tag <" + stack.back() + ">";
        return st;
    }
    st.xml_well_formed = true;
    return st;
}

// Strict browser-preview sanitizer: removes script/foreignObject/event handlers/javascript:/external hrefs.
inline std::string sanitize_svg_for_preview(const std::string& raw) {
    const std::string svg = extract_svg_fragment(raw);
    if (svg.empty()) return {};
    std::vector<svg_detail::XmlToken> toks;
    std::string err;
    if (!svg_detail::tokenize_svg_xml(svg, toks, err)) return {};

    static const std::unordered_map<std::string, bool> kBlockedTags = {
        {"script", true}, {"foreignobject", true}, {"iframe", true}, {"object", true},
        {"embed", true}, {"applet", true}, {"audio", true}, {"video", true}
    };

    std::string out;
    out.reserve(svg.size());
    int skip_depth = 0;
    for (const auto& t : toks) {
        const std::string lo_tag = svg_detail::to_lower_ascii(t.tag);
        if (skip_depth > 0) {
            if (t.kind == svg_detail::XmlToken::kOpen) ++skip_depth;
            else if (t.kind == svg_detail::XmlToken::kClose) --skip_depth;
            continue;
        }
        if (kBlockedTags.count(lo_tag)) {
            if (t.kind == svg_detail::XmlToken::kOpen) skip_depth = 1;
            continue;
        }
        if (t.kind == svg_detail::XmlToken::kClose) {
            out += "</" + t.tag + ">";
            continue;
        }
        out += "<" + t.tag;
        for (const auto& a : t.attrs) {
            const std::string lk = svg_detail::to_lower_ascii(a.name);
            const std::string lv = svg_detail::to_lower_ascii(svg_detail::trim_ws(a.value));
            // Block all event handlers on*
            if (lk.size() >= 2 && lk[0] == 'o' && lk[1] == 'n') continue;
            // Block dangerous URI schemes
            if (lv.find("javascript:") != std::string::npos ||
                lv.find("vbscript:") != std::string::npos ||
                lv.find("data:text/html") != std::string::npos) continue;
            // Block external href / xlink:href (allow internal #id)
            if (lk == "href" || lk == "xlink:href" || lk == "src") {
                if (!lv.empty() && lv[0] != '#') continue;
            }
            // Block external url(http...) inside style/fill/etc. (allow url(#id))
            if (lv.find("url(") != std::string::npos &&
                (lv.find("http://") != std::string::npos || lv.find("https://") != std::string::npos)) {
                continue;
            }
            out += " " + a.name + "=\"";
            for (char ch : a.value) {
                if (ch == '"') out += "&quot;";
                else if (ch == '<') out += "&lt;";
                else if (ch == '>') out += "&gt;";
                else out.push_back(ch);
            }
            out.push_back('"');
        }
        out += (t.kind == svg_detail::XmlToken::kSelfClose) ? "/>" : ">";
    }
    return out;
}

// Pure-C++17 2x2-supersampled software SVG rasterizer onto solid white RGB(255,255,255).
inline RgbImage rasterize_svg(const std::string& raw, int out_w = 512, int out_h = 512) {
    RgbImage img;
    img.width = out_w;
    img.height = out_h;
    img.channels = 3;
    img.data.assign(size_t(out_w) * size_t(out_h) * 3u, 255u);

    const std::string svg = extract_svg_fragment(raw);
    if (svg.empty()) return img;
    std::vector<svg_detail::XmlToken> toks;
    std::string err;
    if (!svg_detail::tokenize_svg_xml(svg, toks, err)) return img;

    // Determine viewBox
    float vb_x = 0.0f, vb_y = 0.0f, vb_w = float(out_w), vb_h = float(out_h);
    for (const auto& t : toks) {
        if (t.tag == "svg" && t.kind != svg_detail::XmlToken::kClose) {
            std::string vb;
            if (svg_detail::get_attr(t.attrs, "viewBox", vb)) {
                const auto nums = svg_detail::parse_number_list(vb);
                if (nums.size() >= 4 && nums[2] > 0.0f && nums[3] > 0.0f) {
                    vb_x = nums[0]; vb_y = nums[1]; vb_w = nums[2]; vb_h = nums[3];
                }
            } else {
                std::string ws, hs;
                if (svg_detail::get_attr(t.attrs, "width", ws)) vb_w = std::max(1.0f, svg_detail::parse_float_attr(ws, vb_w));
                if (svg_detail::get_attr(t.attrs, "height", hs)) vb_h = std::max(1.0f, svg_detail::parse_float_attr(hs, vb_h));
            }
            break;
        }
    }

    // Pass 1: collect <linearGradient> and <radialGradient> definitions
    std::unordered_map<std::string, svg_detail::SvgGradient> grads;
    std::string active_grad_id;
    for (const auto& t : toks) {
        if ((t.tag == "linearGradient" || t.tag == "radialGradient") && t.kind != svg_detail::XmlToken::kClose) {
            std::string id;
            if (svg_detail::get_attr(t.attrs, "id", id) && !id.empty()) {
                svg_detail::SvgGradient g;
                g.is_radial = (t.tag == "radialGradient");
                std::string units;
                if (svg_detail::get_attr(t.attrs, "gradientUnits", units) && units == "userSpaceOnUse") g.user_space = true;
                auto parse_coord = [&](const char* key, float def) -> float {
                    std::string v;
                    if (!svg_detail::get_attr(t.attrs, key, v) || v.empty()) return def;
                    float f = svg_detail::parse_float_attr(v, def);
                    if (v.find('%') != std::string::npos) f *= 0.01f;
                    return f;
                };
                if (!g.is_radial) {
                    g.x1 = parse_coord("x1", 0.0f); g.y1 = parse_coord("y1", 0.0f);
                    g.x2 = parse_coord("x2", g.user_space ? vb_w : 1.0f); g.y2 = parse_coord("y2", 0.0f);
                } else {
                    g.cx = parse_coord("cx", g.user_space ? 0.5f * vb_w : 0.5f);
                    g.cy = parse_coord("cy", g.user_space ? 0.5f * vb_h : 0.5f);
                    g.r  = parse_coord("r",  g.user_space ? 0.5f * std::max(vb_w, vb_h) : 0.5f);
                }
                grads[id] = g;
                if (t.kind == svg_detail::XmlToken::kOpen) active_grad_id = id;
            }
        } else if (t.tag == "stop" && !active_grad_id.empty()) {
            svg_detail::GradStop st;
            std::string off_s, col_s, op_s, style_s;
            if (svg_detail::get_attr(t.attrs, "offset", off_s)) {
                st.offset = svg_detail::parse_float_attr(off_s, 0.0f);
                if (off_s.find('%') != std::string::npos) st.offset *= 0.01f;
            }
            if (svg_detail::get_attr(t.attrs, "style", style_s)) {
                const auto kv = svg_detail::parse_style_attr(style_s);
                if (kv.count("stop-color")) col_s = kv.at("stop-color");
                if (kv.count("stop-opacity")) op_s = kv.at("stop-opacity");
            }
            svg_detail::get_attr(t.attrs, "stop-color", col_s);
            svg_detail::get_attr(t.attrs, "stop-opacity", op_s);
            svg_detail::parse_color(col_s, st.color);
            if (!op_s.empty()) st.color.a = svg_detail::parse_float_attr(op_s, 1.0f);
            grads[active_grad_id].stops.push_back(st);
        } else if ((t.tag == "linearGradient" || t.tag == "radialGradient") && t.kind == svg_detail::XmlToken::kClose) {
            active_grad_id.clear();
        }
    }

    // Pass 1b: collect reusable <defs> / <g id="..."> / shape definitions for <use href="#id" x="..." y="..."/>
    std::unordered_map<std::string, std::vector<svg_detail::XmlToken>> def_elems;
    {
        int d_depth = 0;
        for (size_t ti = 0; ti < toks.size(); ++ti) {
            const auto& t = toks[ti];
            if (t.tag == "defs") {
                if (t.kind == svg_detail::XmlToken::kOpen) ++d_depth;
                else if (t.kind == svg_detail::XmlToken::kClose && d_depth > 0) --d_depth;
                continue;
            }
            if (d_depth > 0 && t.kind != svg_detail::XmlToken::kClose &&
                t.tag != "linearGradient" && t.tag != "radialGradient" && t.tag != "stop" && t.tag != "pattern") {
                std::string id;
                if (svg_detail::get_attr(t.attrs, "id", id) && !id.empty()) {
                    std::vector<svg_detail::XmlToken> sub;
                    sub.push_back(t);
                    if (t.kind == svg_detail::XmlToken::kOpen) {
                        int sub_d = 1;
                        for (size_t tj = ti + 1; tj < toks.size() && sub_d > 0; ++tj) {
                            sub.push_back(toks[tj]);
                            if (toks[tj].kind == svg_detail::XmlToken::kOpen) ++sub_d;
                            else if (toks[tj].kind == svg_detail::XmlToken::kClose) --sub_d;
                        }
                    }
                    def_elems[id] = std::move(sub);
                }
            }
        }
    }

    // Expand <use href="#id" x="..." y="..."/> inline (non-recursive up to 1 level) before rasterization
    std::vector<svg_detail::XmlToken> expanded_toks;
    expanded_toks.reserve(toks.size());
    {
        int d_depth = 0;
        for (const auto& t : toks) {
            if (t.tag == "defs" || t.tag == "clipPath" || t.tag == "mask") {
                if (t.kind == svg_detail::XmlToken::kOpen) ++d_depth;
                else if (t.kind == svg_detail::XmlToken::kClose && d_depth > 0) --d_depth;
                expanded_toks.push_back(t);
                continue;
            }
            if (d_depth == 0 && t.tag == "use" && t.kind != svg_detail::XmlToken::kClose) {
                std::string href;
                if (!svg_detail::get_attr(t.attrs, "href", href)) svg_detail::get_attr(t.attrs, "xlink:href", href);
                if (!href.empty() && href[0] == '#') {
                    auto it = def_elems.find(href.substr(1));
                    if (it != def_elems.end()) {
                        float ux = 0.0f, uy = 0.0f;
                        std::string vx, vy, vtf;
                        if (svg_detail::get_attr(t.attrs, "x", vx)) ux = svg_detail::parse_float_attr(vx, 0.0f);
                        if (svg_detail::get_attr(t.attrs, "y", vy)) uy = svg_detail::parse_float_attr(vy, 0.0f);
                        svg_detail::XmlToken g_open;
                        g_open.kind = svg_detail::XmlToken::kOpen;
                        g_open.tag = "g";
                        g_open.attrs = t.attrs;
                        std::string tf_add = "translate(" + std::to_string(ux) + "," + std::to_string(uy) + ")";
                        if (svg_detail::get_attr(t.attrs, "transform", vtf)) tf_add = vtf + " " + tf_add;
                        g_open.attrs.push_back({"transform", tf_add});
                        expanded_toks.push_back(std::move(g_open));
                        for (const auto& st_tok : it->second) expanded_toks.push_back(st_tok);
                        svg_detail::XmlToken g_close;
                        g_close.kind = svg_detail::XmlToken::kClose;
                        g_close.tag = "g";
                        expanded_toks.push_back(std::move(g_close));
                        continue;
                    }
                }
            }
            expanded_toks.push_back(t);
        }
    }

    // 2x2 supersampled float RGB framebuffer initialized to white
    const int ssW = out_w * 2, ssH = out_h * 2;
    std::vector<float> fb(size_t(ssW) * size_t(ssH) * 3u, 1.0f);

    const float scale = std::min(float(ssW) / vb_w, float(ssH) / vb_h);
    const float ox = 0.5f * (float(ssW) - vb_w * scale);
    const float oy = 0.5f * (float(ssH) - vb_h * scale);
    svg_detail::Mat2D root_xf{scale, 0.0f, 0.0f, scale, ox - vb_x * scale, oy - vb_y * scale};
    const float inv_sx = 1.0f / std::max(1e-6f, scale);
    const float inv_sy = inv_sx;

    std::vector<svg_detail::DrawState> st_stack;
    svg_detail::DrawState root_st;
    root_st.xform = root_xf;
    st_stack.push_back(root_st);

    int defs_depth = 0;
    for (const auto& t : expanded_toks) {
        if (t.tag == "defs" || t.tag == "clipPath" || t.tag == "mask") {
            if (t.kind == svg_detail::XmlToken::kOpen) ++defs_depth;
            else if (t.kind == svg_detail::XmlToken::kClose && defs_depth > 0) --defs_depth;
            continue;
        }
        if (defs_depth > 0) continue;

        if (t.kind == svg_detail::XmlToken::kClose) {
            if (st_stack.size() > 1) st_stack.pop_back();
            continue;
        }

        svg_detail::DrawState st = st_stack.back();
        std::string style_s;
        if (svg_detail::get_attr(t.attrs, "style", style_s)) {
            const auto kv = svg_detail::parse_style_attr(style_s);
            if (kv.count("fill")) st.fill = svg_detail::parse_paint(kv.at("fill"));
            if (kv.count("stroke")) st.stroke = svg_detail::parse_paint(kv.at("stroke"));
            if (kv.count("stroke-width")) st.stroke_width = svg_detail::parse_float_attr(kv.at("stroke-width"), st.stroke_width);
            if (kv.count("opacity")) st.opacity *= svg_detail::parse_float_attr(kv.at("opacity"), 1.0f);
            if (kv.count("fill-opacity")) st.fill_opacity = svg_detail::parse_float_attr(kv.at("fill-opacity"), st.fill_opacity);
            if (kv.count("stroke-opacity")) st.stroke_opacity = svg_detail::parse_float_attr(kv.at("stroke-opacity"), st.stroke_opacity);
            if (kv.count("fill-rule")) st.evenodd = (kv.at("fill-rule") == "evenodd");
        }
        std::string v;
        if (svg_detail::get_attr(t.attrs, "transform", v)) st.xform = svg_detail::Mat2D::mul(st.xform, svg_detail::parse_transform(v));
        if (svg_detail::get_attr(t.attrs, "fill", v)) st.fill = svg_detail::parse_paint(v);
        if (svg_detail::get_attr(t.attrs, "stroke", v)) st.stroke = svg_detail::parse_paint(v);
        if (svg_detail::get_attr(t.attrs, "stroke-width", v)) st.stroke_width = svg_detail::parse_float_attr(v, st.stroke_width);
        if (svg_detail::get_attr(t.attrs, "opacity", v)) st.opacity *= svg_detail::parse_float_attr(v, 1.0f);
        if (svg_detail::get_attr(t.attrs, "fill-opacity", v)) st.fill_opacity = svg_detail::parse_float_attr(v, st.fill_opacity);
        if (svg_detail::get_attr(t.attrs, "stroke-opacity", v)) st.stroke_opacity = svg_detail::parse_float_attr(v, st.stroke_opacity);
        if (svg_detail::get_attr(t.attrs, "fill-rule", v)) st.evenodd = (v == "evenodd");

        std::vector<svg_detail::SubPath> shapes;
        if (t.tag == "path") {
            if (svg_detail::get_attr(t.attrs, "d", v)) shapes = svg_detail::parse_svg_path_d(v);
        } else if (t.tag == "rect") {
            float rx = 0, ry = 0, rw = 0, rh = 0;
            if (svg_detail::get_attr(t.attrs, "x", v)) rx = svg_detail::parse_float_attr(v, 0.0f);
            if (svg_detail::get_attr(t.attrs, "y", v)) ry = svg_detail::parse_float_attr(v, 0.0f);
            if (svg_detail::get_attr(t.attrs, "width", v)) rw = svg_detail::parse_float_attr(v, 0.0f);
            if (svg_detail::get_attr(t.attrs, "height", v)) rh = svg_detail::parse_float_attr(v, 0.0f);
            if (rw > 0.0f && rh > 0.0f) {
                svg_detail::SubPath sp;
                sp.closed = true;
                sp.pts = {{rx, ry}, {rx + rw, ry}, {rx + rw, ry + rh}, {rx, ry + rh}};
                shapes.push_back(std::move(sp));
            }
        } else if (t.tag == "circle" || t.tag == "ellipse") {
            float cx = 0, cy = 0, rx = 0, ry = 0;
            if (svg_detail::get_attr(t.attrs, "cx", v)) cx = svg_detail::parse_float_attr(v, 0.0f);
            if (svg_detail::get_attr(t.attrs, "cy", v)) cy = svg_detail::parse_float_attr(v, 0.0f);
            if (t.tag == "circle") {
                if (svg_detail::get_attr(t.attrs, "r", v)) rx = ry = svg_detail::parse_float_attr(v, 0.0f);
            } else {
                if (svg_detail::get_attr(t.attrs, "rx", v)) rx = svg_detail::parse_float_attr(v, 0.0f);
                if (svg_detail::get_attr(t.attrs, "ry", v)) ry = svg_detail::parse_float_attr(v, 0.0f);
            }
            if (rx > 0.0f && ry > 0.0f) {
                svg_detail::SubPath sp;
                sp.closed = true;
                constexpr int N = 48;
                sp.pts.reserve(N);
                for (int k = 0; k < N; ++k) {
                    const float a = float(k) * (6.28318530717958647692f / float(N));
                    sp.pts.push_back({cx + rx * std::cos(a), cy + ry * std::sin(a)});
                }
                shapes.push_back(std::move(sp));
            }
        } else if (t.tag == "polygon" || t.tag == "polyline") {
            if (svg_detail::get_attr(t.attrs, "points", v)) {
                const auto nums = svg_detail::parse_number_list(v);
                if (nums.size() >= 4) {
                    svg_detail::SubPath sp;
                    sp.closed = (t.tag == "polygon");
                    for (size_t k = 0; k + 1 < nums.size(); k += 2) sp.pts.push_back({nums[k], nums[k + 1]});
                    shapes.push_back(std::move(sp));
                }
            }
        } else if (t.tag == "line") {
            float x1 = 0, y1 = 0, x2 = 0, y2 = 0;
            if (svg_detail::get_attr(t.attrs, "x1", v)) x1 = svg_detail::parse_float_attr(v, 0.0f);
            if (svg_detail::get_attr(t.attrs, "y1", v)) y1 = svg_detail::parse_float_attr(v, 0.0f);
            if (svg_detail::get_attr(t.attrs, "x2", v)) x2 = svg_detail::parse_float_attr(v, 0.0f);
            if (svg_detail::get_attr(t.attrs, "y2", v)) y2 = svg_detail::parse_float_attr(v, 0.0f);
            svg_detail::SubPath sp;
            sp.closed = false;
            sp.pts = {{x1, y1}, {x2, y2}};
            shapes.push_back(std::move(sp));
        }

        if (!shapes.empty()) {
            for (auto& sp : shapes) {
                for (auto& pt : sp.pts) {
                    auto tr = st.xform.apply(pt.x, pt.y);
                    pt.x = tr.first;
                    pt.y = tr.second;
                }
            }
            const float avg_scale = std::sqrt(std::fabs(st.xform.a * st.xform.d - st.xform.b * st.xform.c));
            svg_detail::raster_fill_subpaths(fb, ssW, ssH, shapes, st.fill, st.opacity * st.fill_opacity,
                                             st.evenodd, grads, inv_sx, inv_sy, vb_x - ox * inv_sx, vb_y - oy * inv_sy);
            svg_detail::raster_stroke_subpaths(fb, ssW, ssH, shapes, st.stroke, st.stroke_width * avg_scale,
                                               st.opacity * st.stroke_opacity, grads, inv_sx, inv_sy,
                                               vb_x - ox * inv_sx, vb_y - oy * inv_sy);
        }

        if (t.kind == svg_detail::XmlToken::kOpen) st_stack.push_back(st);
    }

    // 2x2 box downsample to RGB uint8
    auto to_u8 = [](float f) -> uint8_t {
        const int v = int(std::lround(std::max(0.0f, std::min(1.0f, f)) * 255.0f));
        return uint8_t(v);
    };
    for (int y = 0; y < out_h; ++y) {
        for (int x = 0; x < out_w; ++x) {
            float rgb[3] = {0.0f, 0.0f, 0.0f};
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    const float* s = fb.data() + (size_t(y * 2 + dy) * size_t(ssW) + size_t(x * 2 + dx)) * 3u;
                    rgb[0] += s[0]; rgb[1] += s[1]; rgb[2] += s[2];
                }
            }
            uint8_t* dst = img.data.data() + (size_t(y) * size_t(out_w) + size_t(x)) * 3u;
            dst[0] = to_u8(0.25f * rgb[0]);
            dst[1] = to_u8(0.25f * rgb[1]);
            dst[2] = to_u8(0.25f * rgb[2]);
        }
    }
    return img;
}

// Compute exact RGB PSNR (dB) and 8x8 windowed SSIM between two same-size RGB images.
inline ImageQualityMetrics compute_psnr_ssim(const RgbImage& a, const RgbImage& b) {
    ImageQualityMetrics m;
    if (a.width <= 0 || a.height <= 0 || a.width != b.width || a.height != b.height) return m;
    const RgbImage ar = (a.channels == 3) ? a : flatten_alpha(a);
    const RgbImage br = (b.channels == 3) ? b : flatten_alpha(b);
    const int W = ar.width, H = ar.height;
    const size_t n = size_t(W) * size_t(H) * 3u;

    double sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = double(ar.data[i]) - double(br.data[i]);
        sq += d * d;
    }
    m.mse = sq / double(n);
    m.psnr_db = (m.mse > 1e-12) ? (10.0 * std::log10((255.0 * 255.0) / m.mse)) : 99.0;

    // 8x8 non-overlapping block SSIM averaged across RGB channels (standard C1, C2)
    constexpr double kC1 = (0.01 * 255.0) * (0.01 * 255.0);
    constexpr double kC2 = (0.03 * 255.0) * (0.03 * 255.0);
    const int bw = std::max(1, W / 8);
    const int bh = std::max(1, H / 8);
    double ssim_sum = 0.0;
    int ssim_cnt = 0;
    for (int by = 0; by < bh; ++by) {
        for (int bx = 0; bx < bw; ++bx) {
            const int y0 = by * 8, y1 = std::min(H, y0 + 8);
            const int x0 = bx * 8, x1 = std::min(W, x0 + 8);
            const double cnt = double((y1 - y0) * (x1 - x0));
            for (int c = 0; c < 3; ++c) {
                double sx = 0.0, sy = 0.0, sxx = 0.0, syy = 0.0, sxy = 0.0;
                for (int y = y0; y < y1; ++y) {
                    const uint8_t* ra = ar.data.data() + size_t(y) * size_t(W) * 3u;
                    const uint8_t* rb = br.data.data() + size_t(y) * size_t(W) * 3u;
                    for (int x = x0; x < x1; ++x) {
                        const double vx = double(ra[size_t(x) * 3u + size_t(c)]);
                        const double vy = double(rb[size_t(x) * 3u + size_t(c)]);
                        sx += vx; sy += vy; sxx += vx * vx; syy += vy * vy; sxy += vx * vy;
                    }
                }
                const double ux = sx / cnt, uy = sy / cnt;
                const double vx2 = std::max(0.0, sxx / cnt - ux * ux);
                const double vy2 = std::max(0.0, syy / cnt - uy * uy);
                const double cov = sxy / cnt - ux * uy;
                const double num = (2.0 * ux * uy + kC1) * (2.0 * cov + kC2);
                const double den = (ux * ux + uy * uy + kC1) * (vx2 + vy2 + kC2);
                ssim_sum += num / den;
                ++ssim_cnt;
            }
        }
    }
    m.ssim = (ssim_cnt > 0) ? (ssim_sum / double(ssim_cnt)) : 0.0;
    return m;
}

} // namespace usvg
