// SPDX-License-Identifier: Apache-2.0
// Zero-copy POSIX Shared Memory IPC Protocol (/dev/shm/usvg_p150_ipc) between
// bin/unlimited_svg_fe / bin/unlimited_svg_bench and bin/p150_unlimited_svg_worker (2x Blackhole P150A).
#pragma once

#include "usvg_config.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <string>

namespace usvg {

static constexpr uint32_t USVG_P150_SHM_MAGIC   = 0x55535647u; // "USVG"
static constexpr uint32_t USVG_P150_SHM_VERSION = 1u;

static constexpr uint32_t USVG_P150_OP_PING          = 1u;
static constexpr uint32_t USVG_P150_OP_ENCODE_VISION = 2u;
static constexpr uint32_t USVG_P150_OP_PREFILL       = 3u;
static constexpr uint32_t USVG_P150_OP_DECODE_BATCH  = 4u;
static constexpr uint32_t USVG_P150_OP_TRUNCATE_KV   = 5u;
static constexpr uint32_t USVG_P150_OP_RESET_KV      = 6u;
static constexpr uint32_t USVG_P150_OP_DEBUG_LAYER   = 7u;
static constexpr uint32_t USVG_P150_OP_SHUTDOWN      = 99u;

static constexpr uint32_t USVG_P150_FLAG_RETURN_LOGITS = 1u << 0;

static constexpr size_t USVG_P150_MAX_PREFILL_M = 2048u;
static constexpr size_t USVG_P150_MAX_DECODE_M  = 8u;
static constexpr size_t USVG_P150_IMG_ELEMS     = 3u * 2048u * 2048u; // 12,582,912 BF16 = 24 MiB

struct alignas(64) UsvgP150ShmChannel {
    uint32_t magic;
    uint32_t version;
    std::atomic<uint32_t> ready;
    std::atomic<uint32_t> req_seq;
    std::atomic<uint32_t> resp_seq;

    // Hardware & L1/GDDR6 telemetry published by worker on startup
    uint32_t num_cards;
    uint32_t cores_per_card;
    uint32_t fabric_active;
    uint32_t trace_enabled;
    uint32_t spine_l1_pinned;
    uint32_t hot_routed_l1_count;
    uint64_t l1_bytes_per_card;
    uint64_t l1_bytes_per_core;
    uint64_t l1_bank_limit_per_core;
    uint64_t gddr6_bytes_per_card;

    // Request parameters
    uint32_t op;
    uint32_t flags;
    uint32_t M;
    uint32_t pos_start;
    uint32_t layer_idx;
    int32_t  status;
    uint64_t last_device_ns;
    int32_t  token_ids[USVG_P150_MAX_DECODE_M];
    int32_t  out_argmax_ids[USVG_P150_MAX_DECODE_M];

    // Payloads (total SHM size ~36 MiB inside /dev/shm)
    // 1. Vision input CHW BF16 [3, 2048, 2048] (24 MiB)
    uint16_t vision_chw_bf16[USVG_P150_IMG_ELEMS];
    // 2. Vision output [1057, 1280] BF16 (2.58 MiB) OR Prefill/Debug hidden [<=2048, 1280] BF16 (5.0 MiB)
    uint16_t hidden_bf16[USVG_P150_MAX_PREFILL_M * ModelConfig::kHiddenSize];
    // 3. Optional FP32 logits [<=8, 129280] (3.95 MiB)
    float logits_f32[USVG_P150_MAX_DECODE_M * ModelConfig::kVocabSize];
};

inline void usvg_p150_cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#endif
}

struct UsvgP150ShmMapping {
    int fd = -1;
    UsvgP150ShmChannel* ptr = nullptr;
    std::string name;
    bool owner = false;

    ~UsvgP150ShmMapping() { close(); }

    bool create_server(const std::string& shm_name) {
        close();
        name = shm_name;
        owner = true;
        ::shm_unlink(shm_name.c_str());
        fd = ::shm_open(shm_name.c_str(), O_CREAT | O_RDWR, 0600);
        if (fd < 0) return false;
        if (::ftruncate(fd, off_t(sizeof(UsvgP150ShmChannel))) != 0) { close(); return false; }
        void* p = ::mmap(nullptr, sizeof(UsvgP150ShmChannel), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) { close(); return false; }
        ptr = static_cast<UsvgP150ShmChannel*>(p);
        std::memset(static_cast<void*>(ptr), 0, sizeof(UsvgP150ShmChannel));
        ptr->magic = USVG_P150_SHM_MAGIC;
        ptr->version = USVG_P150_SHM_VERSION;
        return true;
    }

    bool attach_client(const std::string& shm_name) {
        close();
        name = shm_name;
        owner = false;
        fd = ::shm_open(shm_name.c_str(), O_RDWR, 0600);
        if (fd < 0) return false;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || size_t(st.st_size) < sizeof(UsvgP150ShmChannel)) { close(); return false; }
        void* p = ::mmap(nullptr, sizeof(UsvgP150ShmChannel), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) { close(); return false; }
        ptr = static_cast<UsvgP150ShmChannel*>(p);
        if (ptr->magic != USVG_P150_SHM_MAGIC || ptr->version != USVG_P150_SHM_VERSION) { close(); return false; }
        return true;
    }

    bool call_blocking(uint32_t op, uint32_t flags = 0u) noexcept {
        if (!ptr || ptr->ready.load(std::memory_order_acquire) == 0u) return false;
        ptr->op = op;
        ptr->flags = flags;
        const uint32_t seq = ptr->req_seq.load(std::memory_order_relaxed) + 1u;
        ptr->req_seq.store(seq, std::memory_order_release);
        while (ptr->resp_seq.load(std::memory_order_acquire) != seq) {
            usvg_p150_cpu_relax();
        }
        return ptr->status == 0;
    }

    void close() noexcept {
        if (ptr) { ::munmap(ptr, sizeof(UsvgP150ShmChannel)); ptr = nullptr; }
        if (fd >= 0) { ::close(fd); fd = -1; }
        if (owner && !name.empty()) { ::shm_unlink(name.c_str()); }
        owner = false;
    }
};

} // namespace usvg
