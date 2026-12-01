// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Image Decoder (PNG via zlib, PPM, BMP, optional runtime libjpeg.so.8),
// EXIF orientation transpose, alpha-on-white flattening, Pillow-exact bicubic ImageOps.pad
// to 2048x2048 RGB(127,127,127), CHW BF16 normalization, and IHDR/IDAT/IEND-only PNG writer.
#pragma once

#include "usvg_config.hpp"

#include <dlfcn.h>
#include <zlib.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace usvg {

struct RgbImage {
    int width = 0;
    int height = 0;
    int channels = 3; // 3=RGB, 4=RGBA
    std::vector<uint8_t> data;
    int exif_orientation = 1; // 1..8
};

namespace detail {

inline uint16_t rd_be16(const uint8_t* p) noexcept {
    return uint16_t((uint16_t(p[0]) << 8) | uint16_t(p[1]));
}
inline uint32_t rd_be32(const uint8_t* p) noexcept {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}
inline uint16_t rd_le16(const uint8_t* p) noexcept {
    return uint16_t(uint16_t(p[0]) | (uint16_t(p[1]) << 8));
}
inline uint32_t rd_le32(const uint8_t* p) noexcept {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

inline int parse_tiff_exif_orientation(const uint8_t* tiff, size_t len) noexcept {
    if (len < 8) return 1;
    bool le = false;
    if (tiff[0] == 'I' && tiff[1] == 'I') le = true;
    else if (tiff[0] == 'M' && tiff[1] == 'M') le = false;
    else return 1;
    auto u16 = [&](size_t off) -> uint16_t { return le ? rd_le16(tiff + off) : rd_be16(tiff + off); };
    auto u32 = [&](size_t off) -> uint32_t { return le ? rd_le32(tiff + off) : rd_be32(tiff + off); };
    if (u16(2) != 42u) return 1;
    const uint32_t ifd0 = u32(4);
    if (ifd0 + 2u > len) return 1;
    const uint16_t n = u16(ifd0);
    for (uint16_t i = 0; i < n; ++i) {
        const size_t e = size_t(ifd0) + 2u + size_t(i) * 12u;
        if (e + 12u > len) break;
        if (u16(e) == 0x0112u) { // Orientation tag
            const uint16_t val = u16(e + 8u);
            if (val >= 1u && val <= 8u) return int(val);
        }
    }
    return 1;
}

inline int parse_jpeg_exif_orientation(const uint8_t* buf, size_t len) noexcept {
    if (len < 4 || buf[0] != 0xFFu || buf[1] != 0xD8u) return 1;
    size_t pos = 2;
    while (pos + 4 <= len) {
        if (buf[pos] != 0xFFu) break;
        while (pos < len && buf[pos] == 0xFFu) ++pos;
        if (pos >= len) break;
        const uint8_t marker = buf[pos++];
        if (marker == 0xD9u || marker == 0xDAu) break;
        if (pos + 2 > len) break;
        const uint16_t seglen = rd_be16(buf + pos);
        if (seglen < 2u || pos + seglen > len) break;
        if (marker == 0xE1u && seglen >= 8u && std::memcmp(buf + pos + 2, "Exif\0\0", 6) == 0) {
            return parse_tiff_exif_orientation(buf + pos + 8, seglen - 8u);
        }
        pos += seglen;
    }
    return 1;
}

inline uint8_t paeth_pred(uint8_t a, uint8_t b, uint8_t c) noexcept {
    const int p = int(a) + int(b) - int(c);
    const int pa = std::abs(p - int(a));
    const int pb = std::abs(p - int(b));
    const int pc = std::abs(p - int(c));
    if (pa <= pb && pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
}

inline void unfilter_scanlines(uint8_t* out, const uint8_t* raw, int h, size_t row_bytes, size_t bpp) {
    for (int y = 0; y < h; ++y) {
        const uint8_t ftype = raw[size_t(y) * (row_bytes + 1u)];
        const uint8_t* src  = raw + size_t(y) * (row_bytes + 1u) + 1u;
        uint8_t* dst        = out + size_t(y) * row_bytes;
        const uint8_t* prev = (y > 0) ? (out + size_t(y - 1) * row_bytes) : nullptr;
        for (size_t i = 0; i < row_bytes; ++i) {
            const uint8_t a = (i >= bpp) ? dst[i - bpp] : 0u;
            const uint8_t b = prev ? prev[i] : 0u;
            const uint8_t c = (prev && i >= bpp) ? prev[i - bpp] : 0u;
            uint8_t v = src[i];
            if (ftype == 1) v = uint8_t(v + a);
            else if (ftype == 2) v = uint8_t(v + b);
            else if (ftype == 3) v = uint8_t(v + ((int(a) + int(b)) >> 1));
            else if (ftype == 4) v = uint8_t(v + paeth_pred(a, b, c));
            dst[i] = v;
        }
    }
}

inline bool inflate_zlib(const std::vector<uint8_t>& zbuf, std::vector<uint8_t>& out, size_t expected_hint) {
    z_stream zs{};
    if (inflateInit(&zs) != Z_OK) return false;
    zs.next_in = const_cast<Bytef*>(zbuf.data());
    zs.avail_in = uInt(zbuf.size());
    out.resize(std::max<size_t>(expected_hint, 65536u));
    size_t total = 0;
    int ret = Z_OK;
    while (ret != Z_STREAM_END) {
        if (total == out.size()) out.resize(out.size() * 2u);
        zs.next_out = out.data() + total;
        zs.avail_out = uInt(std::min<size_t>(out.size() - total, 1u << 28));
        ret = inflate(&zs, Z_NO_FLUSH);
        total = zs.total_out;
        if (ret != Z_OK && ret != Z_STREAM_END) {
            inflateEnd(&zs);
            return false;
        }
    }
    inflateEnd(&zs);
    out.resize(total);
    return true;
}

inline RgbImage decode_png_mem(const uint8_t* buf, size_t len) {
    static const uint8_t kSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (len < 33 || std::memcmp(buf, kSig, 8) != 0) throw std::runtime_error("decode_png: bad signature");
    int w = 0, h = 0, bit_depth = 0, color_type = 0, interlace = 0;
    std::vector<uint8_t> idat, plte, trns;
    int exif_ori = 1;
    size_t pos = 8;
    while (pos + 12 <= len) {
        const uint32_t clen = rd_be32(buf + pos);
        const char* ctype = reinterpret_cast<const char*>(buf + pos + 4);
        if (pos + 12u + size_t(clen) > len) break;
        const uint8_t* cdata = buf + pos + 8;
        if (std::memcmp(ctype, "IHDR", 4) == 0 && clen >= 13) {
            w = int(rd_be32(cdata + 0));
            h = int(rd_be32(cdata + 4));
            bit_depth = cdata[8];
            color_type = cdata[9];
            interlace = cdata[12];
        } else if (std::memcmp(ctype, "PLTE", 4) == 0) {
            plte.assign(cdata, cdata + clen);
        } else if (std::memcmp(ctype, "tRNS", 4) == 0) {
            trns.assign(cdata, cdata + clen);
        } else if (std::memcmp(ctype, "IDAT", 4) == 0) {
            idat.insert(idat.end(), cdata, cdata + clen);
        } else if (std::memcmp(ctype, "eXIf", 4) == 0) {
            exif_ori = parse_tiff_exif_orientation(cdata, clen);
        } else if (std::memcmp(ctype, "IEND", 4) == 0) {
            break;
        }
        pos += 12u + size_t(clen);
    }
    if (w <= 0 || h <= 0 || w > 32768 || h > 32768 || idat.empty()) {
        throw std::runtime_error("decode_png: invalid IHDR or missing IDAT");
    }
    int spp = 0;
    if (color_type == 0) spp = 1;
    else if (color_type == 2) spp = 3;
    else if (color_type == 3) spp = 1;
    else if (color_type == 4) spp = 2;
    else if (color_type == 6) spp = 4;
    else throw std::runtime_error("decode_png: unsupported color_type");
    if (bit_depth != 8 && bit_depth != 16 && !(color_type == 3 && (bit_depth == 1 || bit_depth == 2 || bit_depth == 4))) {
        throw std::runtime_error("decode_png: unsupported bit_depth");
    }

    const size_t bits_per_px = size_t(spp * bit_depth);
    const size_t bpp = std::max<size_t>(1u, (bits_per_px + 7u) / 8u);
    const size_t full_row_b = (size_t(w) * bits_per_px + 7u) / 8u;
    std::vector<uint8_t> raw;
    if (!inflate_zlib(idat, raw, size_t(h) * (full_row_b + 1u))) {
        throw std::runtime_error("decode_png: zlib inflate failed");
    }

    const bool has_alpha = (color_type == 4 || color_type == 6 || !trns.empty());
    RgbImage img;
    img.width = w;
    img.height = h;
    img.channels = has_alpha ? 4 : 3;
    img.exif_orientation = exif_ori;
    img.data.assign(size_t(w) * size_t(h) * size_t(img.channels), 255u);

    auto store_pixel = [&](int x, int y, const uint8_t* row, int rx) {
        uint8_t r = 0, g = 0, b = 0, a = 255;
        if (color_type == 3) {
            uint8_t idx = 0;
            if (bit_depth == 8) idx = row[rx];
            else {
                const int ppb = 8 / bit_depth;
                const uint8_t byte = row[rx / ppb];
                const int sh = (ppb - 1 - (rx % ppb)) * bit_depth;
                idx = uint8_t((byte >> sh) & ((1u << bit_depth) - 1u));
            }
            if (size_t(idx) * 3u + 2u < plte.size()) {
                r = plte[size_t(idx) * 3u + 0u];
                g = plte[size_t(idx) * 3u + 1u];
                b = plte[size_t(idx) * 3u + 2u];
            }
            if (idx < trns.size()) a = trns[idx];
        } else if (bit_depth == 8) {
            const uint8_t* p = row + size_t(rx) * size_t(spp);
            if (color_type == 0) {
                r = g = b = p[0];
                if (trns.size() >= 2 && p[0] == trns[1]) a = 0;
            } else if (color_type == 2) {
                r = p[0]; g = p[1]; b = p[2];
                if (trns.size() >= 6 && r == trns[1] && g == trns[3] && b == trns[5]) a = 0;
            } else if (color_type == 4) {
                r = g = b = p[0]; a = p[1];
            } else {
                r = p[0]; g = p[1]; b = p[2]; a = p[3];
            }
        } else { // 16-bit -> 8-bit MSB
            const uint8_t* p = row + size_t(rx) * size_t(spp) * 2u;
            if (color_type == 0) {
                r = g = b = p[0];
                if (trns.size() >= 2 && p[0] == trns[0] && p[1] == trns[1]) a = 0;
            } else if (color_type == 2) {
                r = p[0]; g = p[2]; b = p[4];
                if (trns.size() >= 6 && p[0] == trns[0] && p[1] == trns[1] &&
                    p[2] == trns[2] && p[3] == trns[3] && p[4] == trns[4] && p[5] == trns[5]) a = 0;
            } else if (color_type == 4) {
                r = g = b = p[0]; a = p[2];
            } else {
                r = p[0]; g = p[2]; b = p[4]; a = p[6];
            }
        }
        uint8_t* dst = img.data.data() + (size_t(y) * size_t(w) + size_t(x)) * size_t(img.channels);
        dst[0] = r; dst[1] = g; dst[2] = b;
        if (img.channels == 4) dst[3] = a;
    };

    if (interlace == 0) {
        if (raw.size() < size_t(h) * (full_row_b + 1u)) throw std::runtime_error("decode_png: truncated IDAT");
        std::vector<uint8_t> unf(size_t(h) * full_row_b);
        unfilter_scanlines(unf.data(), raw.data(), h, full_row_b, bpp);
        for (int y = 0; y < h; ++y) {
            const uint8_t* row = unf.data() + size_t(y) * full_row_b;
            for (int x = 0; x < w; ++x) store_pixel(x, y, row, x);
        }
    } else if (interlace == 1) {
        static constexpr int kX0[7] = {0, 4, 0, 2, 0, 1, 0};
        static constexpr int kY0[7] = {0, 0, 4, 0, 2, 0, 1};
        static constexpr int kDX[7] = {8, 8, 4, 4, 2, 2, 1};
        static constexpr int kDY[7] = {8, 8, 8, 4, 4, 2, 2};
        size_t off = 0;
        for (int p = 0; p < 7; ++p) {
            const int pw = (w - kX0[p] + kDX[p] - 1) / kDX[p];
            const int ph = (h - kY0[p] + kDY[p] - 1) / kDY[p];
            if (pw <= 0 || ph <= 0) continue;
            const size_t prb = (size_t(pw) * bits_per_px + 7u) / 8u;
            const size_t need = size_t(ph) * (prb + 1u);
            if (off + need > raw.size()) throw std::runtime_error("decode_png: truncated Adam7 pass");
            std::vector<uint8_t> unf(size_t(ph) * prb);
            unfilter_scanlines(unf.data(), raw.data() + off, ph, prb, bpp);
            off += need;
            for (int py = 0; py < ph; ++py) {
                const uint8_t* row = unf.data() + size_t(py) * prb;
                const int y = kY0[p] + py * kDY[p];
                for (int px = 0; px < pw; ++px) {
                    store_pixel(kX0[p] + px * kDX[p], y, row, px);
                }
            }
        }
    } else {
        throw std::runtime_error("decode_png: unknown interlace method");
    }
    return img;
}

inline RgbImage decode_ppm_mem(const uint8_t* buf, size_t len) {
    size_t pos = 0;
    auto next_tok = [&]() -> std::string {
        while (pos < len) {
            if (buf[pos] == '#') { while (pos < len && buf[pos] != '\n') ++pos; }
            else if (buf[pos] <= ' ') ++pos;
            else break;
        }
        const size_t s = pos;
        while (pos < len && buf[pos] > ' ' && buf[pos] != '#') ++pos;
        return std::string(reinterpret_cast<const char*>(buf + s), pos - s);
    };
    const std::string magic = next_tok();
    if (magic != "P6") throw std::runtime_error("decode_ppm: expected P6");
    const int w = std::stoi(next_tok());
    const int h = std::stoi(next_tok());
    const int maxv = std::stoi(next_tok());
    if (pos < len && buf[pos] <= ' ') ++pos;
    if (w <= 0 || h <= 0 || maxv != 255 || pos + size_t(w) * size_t(h) * 3u > len) {
        throw std::runtime_error("decode_ppm: bad header/size");
    }
    RgbImage img;
    img.width = w; img.height = h; img.channels = 3;
    img.data.assign(buf + pos, buf + pos + size_t(w) * size_t(h) * 3u);
    return img;
}

// Runtime dlopen fallback for JPEG using system libjpeg.so.8 (zero compile-time jpeglib.h dependency).
inline RgbImage decode_jpeg_mem(const uint8_t* buf, size_t len) {
    // Minimal ABI-stable libjpeg-turbo v80 structs
    struct JpegErrMgr {
        void (*error_exit)(void*);
        void (*emit_message)(void*, int);
        void (*output_message)(void*);
        void (*format_message)(void*, char*);
        void (*reset_error_mgr)(void*);
        int msg_code;
        char msg_parm[80];
        int trace_level;
        long num_warnings;
        const char* const* jpeg_message_table;
        int last_jpeg_message;
        const char* const* addon_message_table;
        int first_addon_message;
        int last_addon_message;
    };
    static void* handle = ::dlopen("libjpeg.so.8", RTLD_LAZY);
    if (!handle) throw std::runtime_error("decode_jpeg: libjpeg.so.8 unavailable");
    using fn_std_err   = JpegErrMgr* (*)(JpegErrMgr*);
    using fn_create    = void (*)(void*, int, size_t);
    using fn_mem_src   = void (*)(void*, const unsigned char*, unsigned long);
    using fn_read_hdr  = int (*)(void*, int);
    using fn_start_dec = int (*)(void*);
    using fn_read_scan = unsigned int (*)(void*, unsigned char**, unsigned int);
    using fn_finish    = int (*)(void*);
    using fn_destroy   = void (*)(void*);
    auto p_std_err   = reinterpret_cast<fn_std_err>(::dlsym(handle, "jpeg_std_error"));
    auto p_create    = reinterpret_cast<fn_create>(::dlsym(handle, "jpeg_CreateDecompress"));
    auto p_mem_src   = reinterpret_cast<fn_mem_src>(::dlsym(handle, "jpeg_mem_src"));
    auto p_read_hdr  = reinterpret_cast<fn_read_hdr>(::dlsym(handle, "jpeg_read_header"));
    auto p_start_dec = reinterpret_cast<fn_start_dec>(::dlsym(handle, "jpeg_start_decompress"));
    auto p_read_scan = reinterpret_cast<fn_read_scan>(::dlsym(handle, "jpeg_read_scanlines"));
    auto p_finish    = reinterpret_cast<fn_finish>(::dlsym(handle, "jpeg_finish_decompress"));
    auto p_destroy   = reinterpret_cast<fn_destroy>(::dlsym(handle, "jpeg_destroy_decompress"));
    if (!p_std_err || !p_create || !p_mem_src || !p_read_hdr || !p_start_dec || !p_read_scan || !p_finish || !p_destroy) {
        throw std::runtime_error("decode_jpeg: missing libjpeg symbols");
    }
    // jpeg_decompress_struct in libjpeg-turbo 2.1 (v80) on x86_64 is 656 bytes; allocate 1024 B safely.
    // Rather than hardcoding field offsets inside jpeg_decompress_struct, parse SOF0/SOF2 dimensions directly!
    int sof_w = 0, sof_h = 0, sof_c = 3;
    {
        size_t pos = 2;
        while (pos + 9 <= len) {
            if (buf[pos] != 0xFFu) break;
            while (pos < len && buf[pos] == 0xFFu) ++pos;
            if (pos >= len) break;
            const uint8_t m = buf[pos++];
            if (m == 0xD9u || m == 0xDAu) break;
            if (pos + 2 > len) break;
            const uint16_t sl = rd_be16(buf + pos);
            if (sl < 2u || pos + sl > len) break;
            if ((m >= 0xC0u && m <= 0xC3u) || (m >= 0xC5u && m <= 0xC7u) || (m >= 0xC9u && m <= 0xCBu)) {
                sof_h = int(rd_be16(buf + pos + 3));
                sof_w = int(rd_be16(buf + pos + 5));
                sof_c = int(buf[pos + 7]);
                break;
            }
            pos += sl;
        }
    }
    if (sof_w <= 0 || sof_h <= 0) throw std::runtime_error("decode_jpeg: failed to parse SOF dimensions");
    alignas(16) uint8_t cinfo[1024]{};
    JpegErrMgr jerr{};
    *reinterpret_cast<JpegErrMgr**>(cinfo) = p_std_err(&jerr);
    // sizeof(jpeg_decompress_struct) in libjpeg.so.8 (turbo 80) on x86_64 = 656
    p_create(cinfo, 80, 656);
    p_mem_src(cinfo, buf, static_cast<unsigned long>(len));
    p_read_hdr(cinfo, 1);
    p_start_dec(cinfo);
    const int out_c = (sof_c == 1) ? 1 : 3;
    std::vector<uint8_t> tmp(size_t(sof_w) * size_t(sof_h) * size_t(out_c));
    for (int y = 0; y < sof_h; ++y) {
        unsigned char* rowp = tmp.data() + size_t(y) * size_t(sof_w) * size_t(out_c);
        p_read_scan(cinfo, &rowp, 1);
    }
    p_finish(cinfo);
    p_destroy(cinfo);
    RgbImage img;
    img.width = sof_w; img.height = sof_h; img.channels = 3;
    img.exif_orientation = parse_jpeg_exif_orientation(buf, len);
    if (out_c == 3) {
        img.data = std::move(tmp);
    } else {
        img.data.resize(size_t(sof_w) * size_t(sof_h) * 3u);
        for (size_t i = 0; i < size_t(sof_w) * size_t(sof_h); ++i) {
            img.data[i * 3 + 0] = img.data[i * 3 + 1] = img.data[i * 3 + 2] = tmp[i];
        }
    }
    return img;
}

inline double keys_cubic(double x) noexcept {
    // Pillow's exact bicubic filter (a = -0.5)
    x = std::fabs(x);
    if (x < 1.0) return ((1.5 * x - 2.5) * x) * x + 1.0;
    if (x < 2.0) return (((-0.5 * x + 2.5) * x - 4.0) * x) + 2.0;
    return 0.0;
}

} // namespace detail

inline RgbImage decode_image_bytes(const uint8_t* data, size_t len) {
    if (len >= 8 && data[0] == 137 && data[1] == 80 && data[2] == 78 && data[3] == 71) {
        return detail::decode_png_mem(data, len);
    }
    if (len >= 2 && data[0] == 'P' && data[1] == '6') {
        return detail::decode_ppm_mem(data, len);
    }
    if (len >= 2 && data[0] == 0xFFu && data[1] == 0xD8u) {
        return detail::decode_jpeg_mem(data, len);
    }
    throw std::runtime_error("decode_image_bytes: unsupported format (expected PNG/PPM/JPEG)");
}

inline RgbImage load_image_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("load_image_file: cannot open " + path);
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    return decode_image_bytes(bytes.data(), bytes.size());
}

// Exact PIL ImageOps.exif_transpose (orientations 1..8)
inline RgbImage exif_transpose(const RgbImage& src) {
    const int o = src.exif_orientation;
    if (o <= 1 || o > 8) return src;
    const bool swap_wh = (o >= 5);
    RgbImage dst;
    dst.width = swap_wh ? src.height : src.width;
    dst.height = swap_wh ? src.width : src.height;
    dst.channels = src.channels;
    dst.exif_orientation = 1;
    dst.data.resize(size_t(dst.width) * size_t(dst.height) * size_t(dst.channels));
    for (int y = 0; y < src.height; ++y) {
        for (int x = 0; x < src.width; ++x) {
            int dx = x, dy = y;
            switch (o) {
                case 2: dx = src.width - 1 - x; dy = y; break;
                case 3: dx = src.width - 1 - x; dy = src.height - 1 - y; break;
                case 4: dx = x; dy = src.height - 1 - y; break;
                case 5: dx = y; dy = x; break;
                case 6: dx = src.height - 1 - y; dy = x; break;
                case 7: dx = src.height - 1 - y; dy = src.width - 1 - x; break;
                case 8: dx = y; dy = src.width - 1 - x; break;
                default: break;
            }
            std::memcpy(dst.data.data() + (size_t(dy) * size_t(dst.width) + size_t(dx)) * size_t(dst.channels),
                        src.data.data() + (size_t(y) * size_t(src.width) + size_t(x)) * size_t(src.channels),
                        size_t(src.channels));
        }
    }
    return dst;
}

// Exact upstream flatten_alpha: composite alpha onto solid white RGB(255, 255, 255)
inline RgbImage flatten_alpha(const RgbImage& src) {
    if (src.channels == 3) return src;
    RgbImage dst;
    dst.width = src.width; dst.height = src.height; dst.channels = 3; dst.exif_orientation = 1;
    dst.data.resize(size_t(src.width) * size_t(src.height) * 3u);
    const size_t n = size_t(src.width) * size_t(src.height);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t r = src.data[i * 4 + 0];
        const uint32_t g = src.data[i * 4 + 1];
        const uint32_t b = src.data[i * 4 + 2];
        const uint32_t a = src.data[i * 4 + 3];
        const uint32_t inv = 255u - a;
        // Pillow Image.paste(rgba, mask=A) formula: (fg * a + bg * (255 - a) + 127) / 255
        dst.data[i * 3 + 0] = uint8_t((r * a + 255u * inv + 127u) / 255u);
        dst.data[i * 3 + 1] = uint8_t((g * a + 255u * inv + 127u) / 255u);
        dst.data[i * 3 + 2] = uint8_t((b * a + 255u * inv + 127u) / 255u);
    }
    return dst;
}

// Pillow-exact separable bicubic resize (Keys cubic a=-0.5, anti-aliased support = 2*max(1, scale))
inline RgbImage resize_bicubic_pil(const RgbImage& src, int dst_w, int dst_h) {
    if (src.channels != 3) throw std::runtime_error("resize_bicubic_pil: requires 3-channel RGB");
    if (src.width == dst_w && src.height == dst_h) return src;

    struct CoeffRow { int xmin = 0; std::vector<float> w; };
    auto build_coeffs = [](int in_n, int out_n) -> std::vector<CoeffRow> {
        std::vector<CoeffRow> rows(static_cast<size_t>(out_n));
        const double scale = double(in_n) / double(out_n);
        const double filterscale = std::max(1.0, scale);
        const double support = 2.0 * filterscale;
        const double inv_fs = 1.0 / filterscale;
        for (int o = 0; o < out_n; ++o) {
            const double center = (double(o) + 0.5) * scale;
            int xmin = std::max(0, int(std::floor(center - support + 0.5)));
            int xmax = std::min(in_n, int(std::floor(center + support + 0.5)));
            if (xmax <= xmin) { xmin = std::min(in_n - 1, std::max(0, int(center))); xmax = xmin + 1; }
            CoeffRow cr;
            cr.xmin = xmin;
            cr.w.resize(size_t(xmax - xmin));
            double sum = 0.0;
            for (int i = xmin; i < xmax; ++i) {
                const double v = detail::keys_cubic((double(i) + 0.5 - center) * inv_fs);
                cr.w[size_t(i - xmin)] = float(v);
                sum += v;
            }
            if (sum != 0.0) {
                const float inv_s = float(1.0 / sum);
                for (float& v : cr.w) v *= inv_s;
            }
            rows[size_t(o)] = std::move(cr);
        }
        return rows;
    };

    const auto xcoeffs = build_coeffs(src.width, dst_w);
    const auto ycoeffs = build_coeffs(src.height, dst_h);

    // Horizontal pass into float32 intermediate [src.height, dst_w, 3]
    std::vector<float> tmp(size_t(src.height) * size_t(dst_w) * 3u);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < src.height; ++y) {
        const uint8_t* srow = src.data.data() + size_t(y) * size_t(src.width) * 3u;
        float* drow = tmp.data() + size_t(y) * size_t(dst_w) * 3u;
        for (int x = 0; x < dst_w; ++x) {
            const auto& c = xcoeffs[size_t(x)];
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (size_t k = 0; k < c.w.size(); ++k) {
                const uint8_t* px = srow + size_t(c.xmin + int(k)) * 3u;
                const float w = c.w[k];
                r += w * float(px[0]);
                g += w * float(px[1]);
                b += w * float(px[2]);
            }
            drow[size_t(x) * 3u + 0u] = r;
            drow[size_t(x) * 3u + 1u] = g;
            drow[size_t(x) * 3u + 2u] = b;
        }
    }

    // Vertical pass into uint8 [dst_h, dst_w, 3]
    RgbImage dst;
    dst.width = dst_w; dst.height = dst_h; dst.channels = 3; dst.exif_orientation = 1;
    dst.data.resize(size_t(dst_h) * size_t(dst_w) * 3u);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < dst_h; ++y) {
        const auto& c = ycoeffs[size_t(y)];
        uint8_t* drow = dst.data.data() + size_t(y) * size_t(dst_w) * 3u;
        for (int x = 0; x < dst_w; ++x) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (size_t k = 0; k < c.w.size(); ++k) {
                const float* px = tmp.data() + (size_t(c.xmin + int(k)) * size_t(dst_w) + size_t(x)) * 3u;
                const float w = c.w[k];
                r += w * px[0];
                g += w * px[1];
                b += w * px[2];
            }
            auto clip8 = [](float v) -> uint8_t {
                const int iv = int(std::lround(v));
                return uint8_t(iv < 0 ? 0 : (iv > 255 ? 255 : iv));
            };
            drow[size_t(x) * 3u + 0u] = clip8(r);
            drow[size_t(x) * 3u + 1u] = clip8(g);
            drow[size_t(x) * 3u + 2u] = clip8(b);
        }
    }
    return dst;
}

// Exact upstream ImageOps.pad(flatten_alpha(exif_transpose(img)), (target, target), BICUBIC, (127,127,127))
inline RgbImage preprocess_to_canvas(const RgbImage& raw_img, int target = ModelConfig::kImageSize,
                                     uint8_t pad_rgb = 127u) {
    const RgbImage rgb = flatten_alpha(exif_transpose(raw_img));
    const double rw = double(target) / double(std::max(1, rgb.width));
    const double rh = double(target) / double(std::max(1, rgb.height));
    const double ratio = std::min(rw, rh);
    const int new_w = std::max(1, std::min(target, int(std::lround(double(rgb.width) * ratio))));
    const int new_h = std::max(1, std::min(target, int(std::lround(double(rgb.height) * ratio))));
    const RgbImage resized = resize_bicubic_pil(rgb, new_w, new_h);

    RgbImage out;
    out.width = target; out.height = target; out.channels = 3; out.exif_orientation = 1;
    out.data.assign(size_t(target) * size_t(target) * 3u, pad_rgb);
    const int ox = (target - new_w) / 2;
    const int oy = (target - new_h) / 2;
    for (int y = 0; y < new_h; ++y) {
        std::memcpy(out.data.data() + (size_t(oy + y) * size_t(target) + size_t(ox)) * 3u,
                    resized.data.data() + size_t(y) * size_t(new_w) * 3u,
                    size_t(new_w) * 3u);
    }
    return out;
}

// Convert HWC uint8 [H, W, 3] -> CHW BF16 [3, H, W] normalized with mean=0.5, std=0.5 -> (x/255 - 0.5)/0.5
inline std::vector<uint16_t> normalize_chw_bf16(const RgbImage& rgb) {
    const size_t hw = size_t(rgb.width) * size_t(rgb.height);
    std::vector<uint16_t> out(3u * hw);
    static uint16_t lut[256];
    static bool init = false;
    if (!init) {
        for (int i = 0; i < 256; ++i) {
            const float v = (float(i) / 255.0f - 0.5f) / 0.5f;
            lut[i] = f32_to_bf16_rne(v);
        }
        init = true;
    }
    for (size_t i = 0; i < hw; ++i) {
        out[0u * hw + i] = lut[rgb.data[i * 3u + 0u]];
        out[1u * hw + i] = lut[rgb.data[i * 3u + 1u]];
        out[2u * hw + i] = lut[rgb.data[i * 3u + 2u]];
    }
    return out;
}

// Strict IHDR/IDAT/IEND-only PNG writer (zero ancillary metadata chunks, zero PII).
inline bool write_png_strict(const std::string& path, const uint8_t* rgb, int W, int H) {
    std::vector<uint8_t> raw;
    raw.reserve(size_t(H) * (1u + size_t(W) * 3u));
    for (int y = 0; y < H; ++y) {
        raw.push_back(0u);
        const uint8_t* row = rgb + size_t(y) * size_t(W) * 3u;
        raw.insert(raw.end(), row, row + size_t(W) * 3u);
    }
    uLongf zlen = compressBound(uLong(raw.size()));
    std::vector<uint8_t> z(zlen);
    if (compress2(z.data(), &zlen, raw.data(), uLong(raw.size()), 6) != Z_OK) return false;
    z.resize(zlen);

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    ofs.write(reinterpret_cast<const char*>(sig), 8);

    auto write_chunk = [&](const char type[4], const uint8_t* data, size_t len) {
        uint8_t be[4] = {uint8_t(len >> 24), uint8_t(len >> 16), uint8_t(len >> 8), uint8_t(len & 0xFFu)};
        ofs.write(reinterpret_cast<const char*>(be), 4);
        std::vector<uint8_t> body(4u + len);
        std::memcpy(body.data(), type, 4);
        if (len) std::memcpy(body.data() + 4, data, len);
        ofs.write(reinterpret_cast<const char*>(body.data()), std::streamsize(body.size()));
        const uint32_t crc = uint32_t(crc32(0L, body.data(), uInt(body.size())));
        uint8_t cbe[4] = {uint8_t(crc >> 24), uint8_t(crc >> 16), uint8_t(crc >> 8), uint8_t(crc & 0xFFu)};
        ofs.write(reinterpret_cast<const char*>(cbe), 4);
    };
    uint8_t ihdr[13] = {
        uint8_t(W >> 24), uint8_t(W >> 16), uint8_t(W >> 8), uint8_t(W & 0xFF),
        uint8_t(H >> 24), uint8_t(H >> 16), uint8_t(H >> 8), uint8_t(H & 0xFF),
        8, 2, 0, 0, 0
    };
    write_chunk("IHDR", ihdr, 13);
    write_chunk("IDAT", z.data(), z.size());
    write_chunk("IEND", nullptr, 0);
    return ofs.good();
}

} // namespace usvg
