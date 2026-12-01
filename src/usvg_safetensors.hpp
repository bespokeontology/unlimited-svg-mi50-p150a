// SPDX-License-Identifier: Apache-2.0
// Zero-copy mmap safetensors loader for baidu/Unlimited-SVG (handles null/absent __metadata__).
#pragma once

#include "usvg_json.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace usvg {

struct TensorView {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t offset_in_payload = 0;
    size_t nbytes = 0;

    int64_t numel() const noexcept {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
    const uint16_t* as_bf16() const {
        if (dtype != "BF16") throw std::runtime_error("Tensor " + name + " is not BF16 (" + dtype + ")");
        return reinterpret_cast<const uint16_t*>(data);
    }
    const float* as_f32() const {
        if (dtype != "F32") throw std::runtime_error("Tensor " + name + " is not F32 (" + dtype + ")");
        return reinterpret_cast<const float*>(data);
    }
};

class SafeTensorsFile {
public:
    SafeTensorsFile() = default;
    ~SafeTensorsFile() { close(); }
    SafeTensorsFile(const SafeTensorsFile&) = delete;
    SafeTensorsFile& operator=(const SafeTensorsFile&) = delete;

    void open(const std::string& path) {
        close();
        path_ = path;
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("SafeTensorsFile: failed to open " + path);
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size < 16) {
            close();
            throw std::runtime_error("SafeTensorsFile: invalid stat on " + path);
        }
        file_bytes_ = size_t(st.st_size);
        void* p = ::mmap(nullptr, file_bytes_, PROT_READ, MAP_SHARED, fd_, 0);
        if (p == MAP_FAILED) {
            close();
            throw std::runtime_error("SafeTensorsFile: mmap failed on " + path);
        }
        base_ = static_cast<const uint8_t*>(p);
        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, base_, sizeof(hdr_len));
        if (hdr_len == 0 || 8u + hdr_len > file_bytes_) {
            close();
            throw std::runtime_error("SafeTensorsFile: bad header length");
        }
        payload_off_ = 8u + size_t(hdr_len);
        const JsonValue hdr = JsonParser::parse(reinterpret_cast<const char*>(base_ + 8u), size_t(hdr_len));
        if (!hdr.is_object()) {
            close();
            throw std::runtime_error("SafeTensorsFile: header is not JSON object");
        }
        tensors_.reserve(hdr.obj_val.size());
        for (const auto& kv : hdr.obj_val) {
            if (kv.first == "__metadata__") continue; // absent/null in Unlimited-SVG
            const JsonValue& info = kv.second;
            if (!info.is_object() || !info.has("dtype") || !info.has("shape") || !info.has("data_offsets")) continue;
            TensorView tv;
            tv.name = kv.first;
            tv.dtype = info.at("dtype").as_string();
            for (const auto& d : info.at("shape").arr_val) tv.shape.push_back(d.as_int());
            const auto& offs = info.at("data_offsets").arr_val;
            if (offs.size() != 2) throw std::runtime_error("SafeTensorsFile: bad data_offsets for " + kv.first);
            const size_t b0 = size_t(offs[0].as_int());
            const size_t b1 = size_t(offs[1].as_int());
            if (b1 < b0 || payload_off_ + b1 > file_bytes_) {
                throw std::runtime_error("SafeTensorsFile: out-of-range offsets for " + kv.first);
            }
            tv.offset_in_payload = b0;
            tv.nbytes = b1 - b0;
            tv.data = base_ + payload_off_ + b0;
            tensors_.emplace(tv.name, std::move(tv));
        }
    }

    void close() noexcept {
        tensors_.clear();
        if (base_ != nullptr) { ::munmap(const_cast<uint8_t*>(base_), file_bytes_); base_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
        file_bytes_ = 0;
        payload_off_ = 0;
    }

    bool has(const std::string& name) const noexcept { return tensors_.find(name) != tensors_.end(); }
    const TensorView& at(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error("SafeTensorsFile: missing tensor " + name);
        return it->second;
    }
    size_t num_tensors() const noexcept { return tensors_.size(); }
    size_t file_bytes() const noexcept { return file_bytes_; }
    size_t payload_offset() const noexcept { return payload_off_; }
    const uint8_t* raw_base() const noexcept { return base_; }
    const std::string& path() const noexcept { return path_; }

private:
    std::string path_;
    int fd_ = -1;
    const uint8_t* base_ = nullptr;
    size_t file_bytes_ = 0;
    size_t payload_off_ = 0;
    std::unordered_map<std::string, TensorView> tensors_;
};

// Prefer /dev/shm/unlimited_svg_weights_ddr4 when present and matching size, else fall back to weights_dir.
inline std::string resolve_safetensors_path(const std::string& weights_dir) {
    struct stat st{};
    const char* shm_env = std::getenv("USVG_WEIGHTS_SHM");
    const std::string shm_p = (shm_env && shm_env[0]) ? shm_env : "/dev/shm/unlimited_svg_weights_ddr4";
    if (::stat(shm_p.c_str(), &st) == 0 && st.st_size > 6000000000LL) return shm_p;
    return weights_dir + "/model-00001-of-000001.safetensors";
}

} // namespace usvg
