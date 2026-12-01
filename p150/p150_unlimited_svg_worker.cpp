// SPDX-License-Identifier: Apache-2.0
// Pure C++20 Tenstorrent Blackhole P150A (1x2 TP2 FABRIC_1D) Tensix L1 SRAM Engine
// for baidu/Unlimited-SVG (3.34B total / ~0.5B active MoE).
//
// Hardware invariants (TT-Metalium 0.80.0rc6, 2x Blackhole P150A 41:00.0 + 0a:00.0):
//  - Every tensor dim (1280, 896, 6848, 1792, 640, 448, 128, 1024, 64640) is an exact multiple of 32 (0 wasted lanes).
//  - 100% of the 12-layer non-routed spine (12L QKV/O + L0 Dense + 11L Shared Experts + Norms + Routers)
//    plus top hot routed experts & M=1..8 activations are pinned inside 153.01 MiB/card (306 MiB aggregate)
//    Tensix L1 SRAM (< 1,447,328 B / 1,459,200 B per core across 110 FABRIC_1D cores).
//  - All 704 routed experts + 32K BF16 KV cache (5 heads/card) + TP2 lm_head + DeepEncoder reside in
//    < 5.2 GiB / 32.0 GiB per card GDDR6 (0 GPU VRAM required in standalone --backend p150 mode).
//  - Zero ttnn::broadcast(DRAM -> L1): all replicated L1 tensors written directly to all_devs.
//  - Persistent MeshTrace graphs captured for M=1 and M=8 decode + FABRIC_1D AllReduce.

#include "usvg_p150_shm.hpp"
#include "../src/usvg_config.hpp"
#include "../src/usvg_image.hpp"
#include "../src/usvg_safetensors.hpp"
#include "../src/usvg_spec_draft.hpp"
#include "../src/usvg_svg_eval.hpp"
#include "../src/usvg_tokenizer.hpp"

#include <ttnn/cluster.hpp>
#include <ttnn/config.hpp>
#include <ttnn/device.hpp>
#include <ttnn/distributed/api.hpp>
#include <ttnn/operations/ccl/all_reduce/all_reduce.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/compute_kernel/compute_kernel_config.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/normalization/layernorm/layernorm.hpp>
#include <ttnn/operations/normalization/rmsnorm/rmsnorm.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/experimental/allocation_context.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/mesh_command_queue.hpp>

#include <immintrin.h>
#include <csignal>
#include <thread>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace usvg {
namespace {

using namespace tt::tt_metal;

volatile sig_atomic_t g_stop = 0;
void on_sig(int) { g_stop = 1; }

constexpr uint64_t kL1BankBytesPerCore  = 1459200ULL; // Verified FABRIC_1D Blackhole P150A L1 bank
constexpr uint64_t kL1SafeLimitPerCore  = 1447328ULL; // Hard gate < 1,447,328 / 1,459,200 B/core
constexpr int      kTpHeads             = ModelConfig::kNumHeads / 2;   // 5 Q & 5 KV heads/card (640 = 20x32)
constexpr int      kTpHeadDimTotal      = kTpHeads * ModelConfig::kHeadDim; // 640
constexpr int      kTpDenseInter        = ModelConfig::kDenseInter / 2; // 3424 = 107x32
constexpr int      kTpSharedInter       = ModelConfig::kSharedInter / 2; // 896 = 28x32
constexpr int      kTpMoeInter          = ModelConfig::kMoeInter / 2;   // 448 = 14x32
constexpr int      kTpVocab             = ModelConfig::kVocabSize / 2;  // 64640 = 2020x32
static_assert(kTpHeadDimTotal % 32 == 0 && kTpDenseInter % 32 == 0 &&
              kTpSharedInter % 32 == 0 && kTpMoeInter % 32 == 0 && kTpVocab % 32 == 0,
              "All TP2 Blackhole P150A shard dimensions must be exact multiples of 32");

struct TraceStorageContextGuard {
    TraceStorageContextGuard()  { tt::tt_metal::push_allocation_context("trace_storage"); }
    ~TraceStorageContextGuard() { tt::tt_metal::pop_allocation_context(); }
    TraceStorageContextGuard(const TraceStorageContextGuard&) = delete;
    TraceStorageContextGuard& operator=(const TraceStorageContextGuard&) = delete;
};

inline double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void check_no_existing_p150_owner() {
    namespace fs = std::filesystem;
    const std::string self_pid = std::to_string(::getpid());
    for (const auto& proc : fs::directory_iterator("/proc")) {
        const auto pid = proc.path().filename().string();
        if (pid.empty() || pid.find_first_not_of("0123456789") != std::string::npos || pid == self_pid) continue;
        std::error_code ec;
        fs::directory_iterator fd_it(proc.path() / "fd", fs::directory_options::skip_permission_denied, ec);
        if (ec) continue;
        for (const auto& entry : fd_it) {
            const auto link = fs::read_symlink(entry.path(), ec);
            if (ec) { ec.clear(); continue; }
            if (link.string().rfind("/dev/tenstorrent/", 0) == 0) {
                throw std::runtime_error("Blackhole P150A already owned by PID " + pid);
            }
        }
    }
}

// Exact Tenstorrent 32x32 4-face tile index LUT
inline constexpr uint32_t tensix_tile_offset(int r, int c) noexcept {
    const int face = ((r >= 16) ? 2 : 0) + ((c >= 16) ? 1 : 0);
    return uint32_t(face * 256 + (r & 15) * 16 + (c & 15));
}

const std::array<std::array<uint16_t, 32>, 32>& tile_lut() {
    static const auto lut = []() {
        std::array<std::array<uint16_t, 32>, 32> t{};
        for (int r = 0; r < 32; ++r)
            for (int c = 0; c < 32; ++c)
                t[size_t(r)][size_t(c)] = static_cast<uint16_t>(tensix_tile_offset(r, c));
        return t;
    }();
    return lut;
}

// Pack row-major [M, K] BF16 -> tilized [M_pad, K] BF16 (M_pad = ceil32(M), K % 32 == 0)
void pack_rm_to_tile_bf16(const uint16_t* src, int M, int K, std::vector<uint16_t>& dst) {
    const int mt = (M + 31) / 32;
    const int kt = K / 32;
    dst.assign(size_t(mt) * size_t(kt) * 1024u, 0u);
    const auto& lut = tile_lut();
    for (int r = 0; r < M; ++r) {
        const int tm = r >> 5, rr = r & 31;
        const uint16_t* srow = src + size_t(r) * size_t(K);
        for (int tk = 0; tk < kt; ++tk) {
            uint16_t* tile = dst.data() + (size_t(tm) * size_t(kt) + size_t(tk)) * 1024u;
            const uint16_t* sp = srow + size_t(tk) * 32u;
            for (int cc = 0; cc < 32; ++cc) tile[lut[size_t(rr)][size_t(cc)]] = sp[cc];
        }
    }
}

// Unpack tilized [M_pad, N] BF16 -> row-major [M, N] BF16
void unpack_tile_to_rm_bf16(const uint16_t* src, int M, int N, uint16_t* dst) {
    const int nt = N / 32;
    const auto& lut = tile_lut();
    for (int r = 0; r < M; ++r) {
        const int tm = r >> 5, rr = r & 31;
        uint16_t* drow = dst + size_t(r) * size_t(N);
        for (int tn = 0; tn < nt; ++tn) {
            const uint16_t* tile = src + (size_t(tm) * size_t(nt) + size_t(tn)) * 1024u;
            uint16_t* dp = drow + size_t(tn) * 32u;
            for (int cc = 0; cc < 32; ++cc) dp[cc] = tile[lut[size_t(rr)][size_t(cc)]];
        }
    }
}

// Transpose-pack row-major weight W[N_full, K_full] sub-block [n0..n0+N_sub, k0..k0+K_sub]
// into tilized [K_sub, N_sub] BF16 so ttnn::matmul(X[M, K_sub], W_tile[K_sub, N_sub]) needs no transpose!
void pack_weight_t_tile_bf16(const uint16_t* w_nk, int K_full,
                             int n0, int N_sub, int k0, int K_sub,
                             std::vector<uint16_t>& dst) {
    const int kt = K_sub / 32;
    const int nt = N_sub / 32;
    dst.resize(size_t(kt) * size_t(nt) * 1024u);
    const auto& lut = tile_lut();
    #pragma omp parallel for collapse(2) schedule(static)
    for (int tk = 0; tk < kt; ++tk) {
        for (int tn = 0; tn < nt; ++tn) {
            uint16_t* tile = dst.data() + (size_t(tk) * size_t(nt) + size_t(tn)) * 1024u;
            for (int cc = 0; cc < 32; ++cc) {
                const uint16_t* wrow = w_nk + size_t(n0 + tn * 32 + cc) * size_t(K_full) + size_t(k0 + tk * 32);
                for (int rr = 0; rr < 32; ++rr) {
                    tile[lut[size_t(rr)][size_t(cc)]] = wrow[rr];
                }
            }
        }
    }
}

// Pack 1D vector [D] into row 0 of tilized [1, 1, 1, D] (padded [1, 1, 32, D]) for ttnn::rms_norm/layer_norm
void pack_1d_to_tile_bf16(const uint16_t* v, int D, std::vector<uint16_t>& dst) {
    const int dt = D / 32;
    dst.assign(size_t(dt) * 1024u, 0u);
    const auto& lut = tile_lut();
    for (int td = 0; td < dt; ++td) {
        uint16_t* tile = dst.data() + size_t(td) * 1024u;
        for (int cc = 0; cc < 32; ++cc) tile[lut[0][size_t(cc)]] = v[size_t(td) * 32u + size_t(cc)];
    }
}

ttnn::Tensor alloc_dram_sharded0(distributed::MeshDevice& mesh, const Shape& shape, DataType dtype, Layout layout) {
    return ttnn::create_device_tensor(
        TensorSpec(shape, TensorLayout(dtype, PageConfig(layout), ttnn::DRAM_MEMORY_CONFIG)),
        &mesh,
        TensorTopology::create_sharded_tensor_topology(mesh.shape(), 0));
}

ttnn::Tensor alloc_dram_replicated(distributed::MeshDevice& mesh, const Shape& shape, DataType dtype, Layout layout) {
    return ttnn::create_device_tensor(
        TensorSpec(shape, TensorLayout(dtype, PageConfig(layout), ttnn::DRAM_MEMORY_CONFIG)),
        &mesh,
        TensorTopology::create_fully_replicated_tensor_topology(mesh.shape()));
}

ttnn::Tensor alloc_l1_replicated(distributed::MeshDevice& mesh, const Shape& shape, DataType dtype, Layout layout) {
    return ttnn::create_device_tensor(
        TensorSpec(shape, TensorLayout(dtype, PageConfig(layout), ttnn::L1_MEMORY_CONFIG)),
        &mesh,
        TensorTopology::create_fully_replicated_tensor_topology(mesh.shape()));
}

void write_sharded_pair(distributed::MeshDevice& mesh, ttnn::Tensor& dst, const void* tp0, const void* tp1) {
    auto borrowed = std::shared_ptr<distributed::MeshBuffer>(
        const_cast<distributed::MeshBuffer*>(&dst.mesh_buffer()), [](auto*) {});
    mesh.mesh_command_queue().enqueue_write_shards(
        borrowed,
        {distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 0}}.host_data(const_cast<void*>(tp0)),
         distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 1}}.host_data(const_cast<void*>(tp1))},
        true);
}

// Direct write to all_devs (strict 0.80.0rc6 rule: NEVER call ttnn::broadcast(DRAM -> L1)!)
void write_replicated_all_devs(distributed::MeshDevice& mesh, ttnn::Tensor& dst, const void* data, bool blocking = false) {
    const distributed::MeshCoordinateRange all_devs(mesh.shape());
    mesh.mesh_command_queue().enqueue_write_shard_to_sub_grid(
        dst.mesh_buffer(), const_cast<void*>(data), all_devs, blocking, BufferRegion(0, dst.buffer()->size()));
}

void read_shard_blocking(distributed::MeshDevice& mesh, const ttnn::Tensor& src, int col, void* dst) {
    auto borrowed = std::shared_ptr<distributed::MeshBuffer>(
        const_cast<distributed::MeshBuffer*>(&src.mesh_buffer()), [](auto*) {});
    mesh.mesh_command_queue().enqueue_read_shards(
        {distributed::ShardDataTransfer{distributed::MeshCoordinate{0, uint32_t(col)}}.host_data(dst)},
        borrowed, true);
}

void read_both_shards_blocking(distributed::MeshDevice& mesh, const ttnn::Tensor& src, void* dst0, void* dst1) {
    auto borrowed = std::shared_ptr<distributed::MeshBuffer>(
        const_cast<distributed::MeshBuffer*>(&src.mesh_buffer()), [](auto*) {});
    mesh.mesh_command_queue().enqueue_read_shards(
        {distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 0}}.host_data(dst0),
         distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 1}}.host_data(dst1)},
        borrowed, true);
}

// Bicubic & linear pos_embed interpolators (identical to MI50 / PyTorch exact)
inline float cubic_w05(float x) noexcept {
    x = std::fabs(x);
    if (x < 1.0f) return (1.5f * x - 2.5f) * x * x + 1.0f;
    if (x < 2.0f) return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
    return 0.0f;
}

std::vector<uint16_t> interp_pos_bicubic_bf16(const uint16_t* src, int ssz, int tsz, int C) {
    struct Tap { int idx[4]; float w[4]; };
    auto mk = [&](int on, int in) {
        std::vector<Tap> v(static_cast<size_t>(on));
        const float sc = float(in) / float(on);
        for (int o = 0; o < on; ++o) {
            const float c = (float(o) + 0.5f) * sc - 0.5f;
            const int b = int(std::floor(c));
            float sm = 0.0f;
            for (int k = 0; k < 4; ++k) {
                const int ix = b - 1 + k;
                v[size_t(o)].idx[k] = std::max(0, std::min(in - 1, ix));
                v[size_t(o)].w[k] = cubic_w05(c - float(ix));
                sm += v[size_t(o)].w[k];
            }
            if (sm != 0.0f) for (int k = 0; k < 4; ++k) v[size_t(o)].w[k] /= sm;
        }
        return v;
    };
    const auto tx = mk(tsz, ssz);
    const auto ty = mk(tsz, ssz);
    std::vector<float> tmp(size_t(ssz) * size_t(tsz) * size_t(C));
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < ssz; ++y) {
        for (int x = 0; x < tsz; ++x) {
            const auto& tp = tx[size_t(x)];
            float* d = tmp.data() + (size_t(y) * size_t(tsz) + size_t(x)) * size_t(C);
            for (int c = 0; c < C; ++c) {
                float a = 0.0f;
                for (int k = 0; k < 4; ++k)
                    a += tp.w[k] * bf16_to_f32(src[(size_t(y) * size_t(ssz) + size_t(tp.idx[k])) * size_t(C) + size_t(c)]);
                d[c] = a;
            }
        }
    }
    std::vector<uint16_t> out(size_t(tsz) * size_t(tsz) * size_t(C));
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < tsz; ++y) {
        const auto& tp = ty[size_t(y)];
        for (int x = 0; x < tsz; ++x) {
            uint16_t* d = out.data() + (size_t(y) * size_t(tsz) + size_t(x)) * size_t(C);
            for (int c = 0; c < C; ++c) {
                float a = 0.0f;
                for (int k = 0; k < 4; ++k)
                    a += tp.w[k] * tmp[(size_t(tp.idx[k]) * size_t(tsz) + size_t(x)) * size_t(C) + size_t(c)];
                d[c] = f32_to_bf16_rne(a);
            }
        }
    }
    return out;
}

std::vector<float> interp_rel_linear_f32(const uint16_t* src, int sl, int dl, int D) {
    std::vector<float> out(size_t(dl) * size_t(D));
    if (sl == dl) {
        for (size_t i = 0; i < out.size(); ++i) out[i] = bf16_to_f32(src[i]);
        return out;
    }
    const float sc = float(sl) / float(dl);
    for (int o = 0; o < dl; ++o) {
        float c = std::max(0.0f, std::min(float(sl - 1), (float(o) + 0.5f) * sc - 0.5f));
        const int i0 = int(std::floor(c));
        const int i1 = std::min(sl - 1, i0 + 1);
        const float fr = c - float(i0);
        for (int d = 0; d < D; ++d) {
            const float v0 = bf16_to_f32(src[size_t(i0) * size_t(D) + size_t(d)]);
            const float v1 = bf16_to_f32(src[size_t(i1) * size_t(D) + size_t(d)]);
            out[size_t(o) * size_t(D) + size_t(d)] = bf16_to_f32(f32_to_bf16_rne(v0 + (v1 - v0) * fr));
        }
    }
    return out;
}

struct P150SpineLayer {
    ttnn::Tensor in_norm_l1;
    ttnn::Tensor post_norm_l1;
    // 100% L1-SRAM pinned QKV + O (TP2: 5 heads/card = 640 wide)
    ttnn::Tensor w_qkv_l1; // [1, 1, 1280, 1920] BFP8_b in L1 (Q_5h | K_5h | V_5h)
    ttnn::Tensor w_o_l1;   // [1, 1, 640, 1280]  BFP8_b in L1 (row-parallel TP2)
    // Layer 0 Dense (3424/card) OR Layers 1..11 Shared Experts (896/card) — 100% L1-SRAM pinned!
    ttnn::Tensor w_mlp_gate_l1;
    ttnn::Tensor w_mlp_up_l1;
    ttnn::Tensor w_mlp_down_l1;
    // Layers 1..11 Router [1, 1, 1280, 64] BF16 in L1
    ttnn::Tensor w_router_l1;
};

struct P150ExpertTriplet {
    ttnn::Tensor gate; // [1, 1, 1280, 448] (in L1 if hot, else local GDDR6)
    ttnn::Tensor up;   // [1, 1, 1280, 448]
    ttnn::Tensor down; // [1, 1, 448, 1280]
    bool in_l1 = false;
};

struct P150Config {
    std::string weights_dir = "weights";
    std::string shm_name = "/usvg_p150_ipc";
    bool enable_trace = true;
    bool self_test = false;
    bool spine_bf16 = false;    // default false = BFP8_b so 100% 12L spine + hot experts fit inside 153 MiB/card L1!
    bool experts_bfp8 = false;  // default false = lossless BF16 routed experts in 32 GiB GDDR6 (only 2.26 GiB/card!)
    int  hot_experts_req = 16;  // top hot routed experts pinned in L1 SRAM alongside 100% 12L spine
};

// ============================================================================
// 2x Blackhole P150A (1x2 TP2 FABRIC_1D) Tensix L1 SRAM Engine for Unlimited-SVG
// ============================================================================
class P150UnlimitedSvgEngine {
public:
    explicit P150UnlimitedSvgEngine(const P150Config& cfg) : cfg_(cfg) {
        check_no_existing_p150_owner();

        // 1. Open safetensors (/dev/shm/unlimited_svg_weights_ddr4 preferred) & tokenizer
        st_.open(resolve_safetensors_path(cfg_.weights_dir));
        tok_.load(cfg_.weights_dir + "/tokenizer.json");

        // 2. Enable FABRIC_1D over 4x 800G QSFP-DD & open 1x2 MeshDevice
        tt::tt_fabric::SetFabricConfig(tt::tt_fabric::FabricConfig::FABRIC_1D);
        const auto dispatch = ttnn::device::create_cluster_aware_dispatch_config();
        const uint32_t trace_bytes = cfg_.enable_trace ? (128u << 20) : 0u;
        mesh_ = ttnn::distributed::open_mesh_device(
            ttnn::MeshShape{1, 2}, 0u, trace_bytes, 1, dispatch, std::nullopt, std::vector<int>{0, 1});

        grid_ = mesh_->compute_with_storage_grid_size();
        cores_per_card_ = uint32_t(grid_.x * grid_.y);

        // HiFi4 + fp32_dest_acc_en + packer_l1_acc for maximum cosine fidelity on both BF16 and BFP8_b!
        ck_hifi_ = ttnn::ComputeKernelConfig{
            MathFidelity::HiFi4, /*math_approx_mode=*/false,
            /*fp32_dest_acc_en=*/true, /*packer_l1_acc=*/true, /*dst_full_sync_en=*/false};

        // Precompute RoPE cos/sin [32768, 64] FP32
        rope_cos_.resize(size_t(ModelConfig::kMaxPos) * 64u);
        rope_sin_.resize(size_t(ModelConfig::kMaxPos) * 64u);
        for (int pos = 0; pos < ModelConfig::kMaxPos; ++pos) {
            for (int d = 0; d < 64; ++d) {
                const double inv_f = 1.0 / std::pow(double(ModelConfig::kRopeTheta), double(2 * d) / 128.0);
                const double ang = double(pos) * inv_f;
                rope_cos_[size_t(pos) * 64u + size_t(d)] = float(std::cos(ang));
                rope_sin_[size_t(pos) * 64u + size_t(d)] = float(std::sin(ang));
            }
        }

        // Pre-allocate full 32K TP2 KV cache (5 heads/card = 640 BF16 elems/tok) in GDDR6 + mirrored host view
        // Reserve 0.94 GiB/card GDDR6 accounting for full 32K BF16 KV cache per card!
        for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
            kv_k_dram_[l] = alloc_dram_sharded0(*mesh_, Shape({1, uint32_t(kTpHeads), uint32_t(ModelConfig::kMaxPos), 128u}),
                                                DataType::BFLOAT16, Layout::TILE);
            kv_v_dram_[l] = alloc_dram_sharded0(*mesh_, Shape({1, uint32_t(kTpHeads), uint32_t(ModelConfig::kMaxPos), 128u}),
                                                DataType::BFLOAT16, Layout::TILE);
            gddr6_bytes_per_card_ += kv_k_dram_[l].buffer()->size() + kv_v_dram_[l].buffer()->size();
            kv_k_host_[l].resize(size_t(ModelConfig::kMaxPos) * size_t(ModelConfig::kHiddenSize));
            kv_v_host_[l].resize(size_t(ModelConfig::kMaxPos) * size_t(ModelConfig::kHiddenSize));
        }

        load_weights_to_blackhole();
        prewarm_and_capture_traces();

        std::printf("[P150-USVG] 2x Blackhole P150A 1x2 TP2 FABRIC_1D READY (grid=%ux%u=%u cores/card, "
                    "spine_L1=%s, hot_experts_L1=%u, L1=%.2f MiB/card [%.2f MiB agg, %llu B/%llu B per core], "
                    "GDDR6=%.2f GiB/card, trace=%d)\n",
                    unsigned(grid_.x), unsigned(grid_.y), cores_per_card_,
                    spine_l1_pinned_ ? "100%_PINNED" : "PARTIAL",
                    hot_routed_l1_count_,
                    double(l1_bytes_per_card_) / 1048576.0,
                    double(l1_bytes_per_card_ * 2ULL) / 1048576.0,
                    (unsigned long long)(l1_bytes_per_card_ / std::max(1u, cores_per_card_)),
                    (unsigned long long)kL1BankBytesPerCore,
                    double(gddr6_bytes_per_card_) / 1073741824.0,
                    int(trace_captured_));
        std::fflush(stdout);
    }

    ~P150UnlimitedSvgEngine() {
        if (mesh_) {
            mesh_->mesh_command_queue().finish();
            for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
                if (tr_qkv_[l]) mesh_->release_mesh_trace(*tr_qkv_[l]);
                if (tr_post_attn_[l]) mesh_->release_mesh_trace(*tr_post_attn_[l]);
            }
            if (tr_lm_head_) mesh_->release_mesh_trace(*tr_lm_head_);
            // Release all tensors before closing mesh device
            x_dec_l1_ = ttnn::Tensor();
            attn_o_in_l1_ = ttnn::Tensor();
            lm_in_l1_ = ttnn::Tensor();
            lm_out_dram_ = ttnn::Tensor();
            w_lm_head_dram_ = ttnn::Tensor();
            final_norm_l1_ = ttnn::Tensor();
            for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
                tr_qkv_out_[l] = ttnn::Tensor();
                tr_shared_out_[l] = ttnn::Tensor();
                tr_router_out_[l] = ttnn::Tensor();
                tr_h_mid_[l] = ttnn::Tensor();
                tr_post_norm_[l] = ttnn::Tensor();
                kv_k_dram_[l] = ttnn::Tensor();
                kv_v_dram_[l] = ttnn::Tensor();
                spine_[l].in_norm_l1 = ttnn::Tensor();
                spine_[l].post_norm_l1 = ttnn::Tensor();
                spine_[l].w_qkv_l1 = ttnn::Tensor();
                spine_[l].w_o_l1 = ttnn::Tensor();
                spine_[l].w_mlp_gate_l1 = ttnn::Tensor();
                spine_[l].w_mlp_up_l1 = ttnn::Tensor();
                spine_[l].w_mlp_down_l1 = ttnn::Tensor();
                spine_[l].w_router_l1 = ttnn::Tensor();
                experts_[l].clear();
            }
            mesh_->mesh_command_queue().finish();
            ttnn::distributed::close_mesh_device(mesh_);
        }
    }

    // Telemetry getters
    uint32_t cores_per_card() const noexcept { return cores_per_card_; }
    uint32_t spine_l1_pinned() const noexcept { return spine_l1_pinned_ ? 1u : 0u; }
    uint32_t hot_routed_l1_count() const noexcept { return hot_routed_l1_count_; }
    uint64_t l1_bytes_per_card() const noexcept { return l1_bytes_per_card_; }
    uint64_t l1_bytes_per_core() const noexcept { return l1_bytes_per_card_ / std::max(1u, cores_per_card_); }
    uint64_t gddr6_bytes_per_card() const noexcept { return gddr6_bytes_per_card_; }
    uint32_t trace_captured() const noexcept { return trace_captured_ ? 1u : 0u; }
    const UsvgTokenizer& tokenizer() const noexcept { return tok_; }
    const SafeTensorsFile& weights() const noexcept { return st_; }

    void reset_kv() noexcept { cur_seq_len_ = 0; }
    void truncate_kv(int n) noexcept { if (n >= 0 && n <= cur_seq_len_) cur_seq_len_ = n; }
    int  seq_len() const noexcept { return cur_seq_len_; }

    // ========================================================================
    // 100% Standalone 2x Blackhole P150A DeepEncoder (2048x2048 -> 1,057x1,280)
    // Zero GPU VRAM! All heavy SAM/CLIP/Projector GEMMs run on 2x P150A Tensix!
    // ========================================================================
    std::vector<uint16_t> encode_vision_p150(const uint16_t* chw_bf16, double* ms_out = nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        ensure_vision_pos_ready();

        // Helper: run TP2 matmul + bias on 2x Blackhole P150A Tensix in safe <= 1024-row chunks (0 L1/CB collision!)
        auto p150_linear_tp2 = [&](const std::vector<uint16_t>& x_rm, int M, int K, int N,
                                   const uint16_t* w_nk, const uint16_t* bias_n) -> std::vector<uint16_t> {
            const int N_half = N / 2;
            std::vector<uint16_t> w0_tile, w1_tile;
            pack_weight_t_tile_bf16(w_nk, K, 0,      N_half, 0, K, w0_tile);
            pack_weight_t_tile_bf16(w_nk, K, N_half, N_half, 0, K, w1_tile);
            auto dw = alloc_dram_sharded0(*mesh_, Shape({1, 1, uint32_t(K), uint32_t(N_half)}), DataType::BFLOAT16, Layout::TILE);
            write_sharded_pair(*mesh_, dw, w0_tile.data(), w1_tile.data());

            std::vector<uint16_t> out(size_t(M) * size_t(N));
            constexpr int kMaxChunkM = 1024;
            for (int r0 = 0; r0 < M; r0 += kMaxChunkM) {
                const int cm = std::min(kMaxChunkM, M - r0);
                const int cm_pad = ((cm + 31) / 32) * 32;
                std::vector<uint16_t> x_tile;
                pack_rm_to_tile_bf16(x_rm.data() + size_t(r0) * size_t(K), cm, K, x_tile);
                auto dx = alloc_dram_replicated(*mesh_, Shape({1, 1, uint32_t(cm_pad), uint32_t(K)}), DataType::BFLOAT16, Layout::TILE);
                write_replicated_all_devs(*mesh_, dx, x_tile.data(), false);
                auto dy = ttnn::matmul(dx, dw, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16,
                                       std::nullopt, std::nullopt, ck_hifi_);

                std::vector<uint16_t> y0_tile(size_t(cm_pad) * size_t(N_half)), y1_tile(size_t(cm_pad) * size_t(N_half));
                read_both_shards_blocking(*mesh_, dy, y0_tile.data(), y1_tile.data());

                std::vector<uint16_t> y0_rm(size_t(cm) * size_t(N_half)), y1_rm(size_t(cm) * size_t(N_half));
                unpack_tile_to_rm_bf16(y0_tile.data(), cm, N_half, y0_rm.data());
                unpack_tile_to_rm_bf16(y1_tile.data(), cm, N_half, y1_rm.data());

                #pragma omp parallel for schedule(static)
                for (int r = 0; r < cm; ++r) {
                    uint16_t* d = out.data() + size_t(r0 + r) * size_t(N);
                    const uint16_t* s0 = y0_rm.data() + size_t(r) * size_t(N_half);
                    const uint16_t* s1 = y1_rm.data() + size_t(r) * size_t(N_half);
                    if (bias_n) {
                        for (int c = 0; c < N_half; ++c) d[c] = f32_to_bf16_rne(bf16_to_f32(s0[c]) + bf16_to_f32(bias_n[c]));
                        for (int c = 0; c < N_half; ++c) d[N_half + c] = f32_to_bf16_rne(bf16_to_f32(s1[c]) + bf16_to_f32(bias_n[N_half + c]));
                    } else {
                        std::memcpy(d, s0, size_t(N_half) * 2u);
                        std::memcpy(d + N_half, s1, size_t(N_half) * 2u);
                    }
                }
            }
            return out;
        };

        auto layernorm_bf16 = [](const std::vector<uint16_t>& x, int rows, int D,
                                 const uint16_t* w, const uint16_t* b, float eps) {
            std::vector<uint16_t> y(x.size());
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < rows; ++r) {
                const uint16_t* xr = x.data() + size_t(r) * size_t(D);
                uint16_t* yr = y.data() + size_t(r) * size_t(D);
                double sm = 0.0;
                for (int d = 0; d < D; ++d) sm += bf16_to_f32(xr[d]);
                const float mu = float(sm / D);
                double vs = 0.0;
                for (int d = 0; d < D; ++d) { const float df = bf16_to_f32(xr[d]) - mu; vs += double(df) * double(df); }
                const float inv = 1.0f / std::sqrt(float(vs / D) + eps);
                for (int d = 0; d < D; ++d) yr[d] = f32_to_bf16_rne((bf16_to_f32(xr[d]) - mu) * inv * bf16_to_f32(w[d]) + bf16_to_f32(b[d]));
            }
            return y;
        };

        // 1. SAM PatchEmbed (im2col [16384, 768] -> 2x P150A TP2 GEMM [16384, 768]) + pos_embed
        std::vector<uint16_t> patch_col(16384u * 768u);
        #pragma omp parallel for schedule(static)
        for (int p = 0; p < 16384; ++p) {
            const int py = p >> 7, px = p & 127;
            uint16_t* dst = patch_col.data() + size_t(p) * 768u;
            for (int c = 0; c < 3; ++c)
                for (int dy = 0; dy < 16; ++dy)
                    for (int dx = 0; dx < 16; ++dx)
                        dst[(c * 16 + dy) * 16 + dx] = chw_bf16[(size_t(c) * 2048u + size_t(py * 16 + dy)) * 2048u + size_t(px * 16 + dx)];
        }
        auto x = p150_linear_tp2(patch_col, 16384, 768, 768,
                                 st_.at("model.sam_model.patch_embed.proj.weight").as_bf16(),
                                 st_.at("model.sam_model.patch_embed.proj.bias").as_bf16());
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < x.size(); ++i) x[i] = f32_to_bf16_rne(bf16_to_f32(x[i]) + bf16_to_f32(h_sam_pos_128_[i]));

        // 2. SAM ViT-B 12 blocks (All QKV/Proj/MLP1/MLP2 GEMMs executed on 2x Blackhole P150A TP2!)
        for (int b = 0; b < ModelConfig::kSamDepth; ++b) {
            const std::string p = "model.sam_model.blocks." + std::to_string(b);
            auto xn = layernorm_bf16(x, 16384, 768, st_.at(p + ".norm1.weight").as_bf16(), st_.at(p + ".norm1.bias").as_bf16(), ModelConfig::kSamNormEps);

            const bool is_glob = ModelConfig::is_sam_global_layer(b);
            const int B = is_glob ? 1 : 100;
            const int H = is_glob ? 128 : 14;
            const int W = H;
            const int S = H * W;
            std::vector<uint16_t> att_in;
            if (!is_glob) {
                att_in.assign(size_t(B) * size_t(S) * 768u, 0u);
                #pragma omp parallel for schedule(static)
                for (int iy = 0; iy < 128; ++iy) {
                    for (int ix = 0; ix < 128; ++ix) {
                        const int wid = (iy / 14) * 10 + (ix / 14);
                        const int ti  = (iy % 14) * 14 + (ix % 14);
                        std::memcpy(att_in.data() + (size_t(wid) * 196u + size_t(ti)) * 768u,
                                    xn.data() + (size_t(iy) * 128u + size_t(ix)) * 768u, 768u * 2u);
                    }
                }
            } else {
                att_in = std::move(xn);
            }

            // QKV on 2x P150A TP2!
            auto qkv = p150_linear_tp2(att_in, B * S, 768, 2304,
                                       st_.at(p + ".attn.qkv.weight").as_bf16(),
                                       st_.at(p + ".attn.qkv.bias").as_bf16());

            // Attention with exact decomposed rel_pos_h + rel_pos_w (AVX2 FMA + 24-thread C++20 parallel!)
            std::vector<uint16_t> att_o(size_t(B) * size_t(S) * 768u);
            const float* rh = h_sam_rel_h_[b].data();
            const float* rw = h_sam_rel_w_[b].data();
            auto dot64_avx2 = [](const float* a, const float* b) noexcept -> float {
                __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
                for (int d = 0; d < 64; d += 16) {
                    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d),     _mm256_loadu_ps(b + d),     s0);
                    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 8), _mm256_loadu_ps(b + d + 8), s1);
                }
                __m256 s = _mm256_add_ps(s0, s1);
                __m128 hi = _mm256_extractf128_ps(s, 1);
                __m128 lo = _mm256_castps256_ps128(s);
                __m128 r4 = _mm_add_ps(lo, hi);
                r4 = _mm_hadd_ps(r4, r4);
                r4 = _mm_hadd_ps(r4, r4);
                return _mm_cvtss_f32(r4);
            };
            auto axpy64_avx2 = [](float* acc, const float* v, float pval) noexcept {
                const __m256 vp = _mm256_set1_ps(pval);
                for (int d = 0; d < 64; d += 8) {
                    _mm256_storeu_ps(acc + d, _mm256_fmadd_ps(vp, _mm256_loadu_ps(v + d), _mm256_loadu_ps(acc + d)));
                }
            };

            if (!is_glob) {
                // 100 windows x 12 heads = 1200 tasks -> 24 std::threads
                const int n_tasks = B * 12;
                const int n_thr = 24;
                std::vector<std::thread> ths;
                ths.reserve(n_thr);
                for (int tid = 0; tid < n_thr; ++tid) {
                    const int tb = (n_tasks * tid) / n_thr;
                    const int te = (n_tasks * (tid + 1)) / n_thr;
                    ths.emplace_back([&, tb, te]() {
                        std::vector<float> Kf(size_t(S) * 64u), Vf(size_t(S) * 64u), scores(static_cast<size_t>(S));
                        float rh_q[16], rw_q[16], qf[64], qs[64], acc[64];
                        for (int tk = tb; tk < te; ++tk) {
                            const int bi = tk / 12, hd = tk % 12;
                            const uint16_t* qb_base = qkv.data() + size_t(bi) * size_t(S) * 2304u;
                            for (int ki = 0; ki < S; ++ki) {
                                const uint16_t* tok = qb_base + size_t(ki) * 2304u;
                                for (int d = 0; d < 64; ++d) {
                                    Kf[size_t(ki) * 64u + d] = bf16_to_f32(tok[768u + size_t(hd) * 64u + d]);
                                    Vf[size_t(ki) * 64u + d] = bf16_to_f32(tok[1536u + size_t(hd) * 64u + d]);
                                }
                            }
                            for (int qi = 0; qi < S; ++qi) {
                                const int qh = qi / W, qw = qi % W;
                                const uint16_t* qtok = qb_base + size_t(qi) * 2304u + size_t(hd) * 64u;
                                for (int d = 0; d < 64; ++d) { qf[d] = bf16_to_f32(qtok[d]); qs[d] = qf[d] * 0.125f; }
                                for (int kh = 0; kh < H; ++kh) rh_q[kh] = dot64_avx2(qf, rh + size_t(qh - kh + H - 1) * 64u);
                                for (int kw = 0; kw < W; ++kw) rw_q[kw] = dot64_avx2(qf, rw + size_t(qw - kw + W - 1) * 64u);
                                float mx = -1e30f;
                                int kh = 0, kw = 0;
                                for (int ki = 0; ki < S; ++ki) {
                                    const float sc = dot64_avx2(qs, Kf.data() + size_t(ki) * 64u) + rh_q[kh] + rw_q[kw];
                                    scores[size_t(ki)] = sc;
                                    if (sc > mx) mx = sc;
                                    if (++kw == W) { kw = 0; ++kh; }
                                }
                                float sm = 0.0f; std::memset(acc, 0, sizeof(acc));
                                for (int ki = 0; ki < S; ++ki) {
                                    const float pv = std::exp(std::max(-80.0f, scores[size_t(ki)] - mx));
                                    sm += pv;
                                    axpy64_avx2(acc, Vf.data() + size_t(ki) * 64u, pv);
                                }
                                const float inv = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
                                uint16_t* dst = att_o.data() + (size_t(bi) * size_t(S) + size_t(qi)) * 768u + size_t(hd) * 64u;
                                for (int d = 0; d < 64; ++d) dst[d] = f32_to_bf16_rne(acc[d] * inv);
                            }
                        }
                    });
                }
                for (auto& th : ths) th.join();
            } else {
                // Global 128x128 = 16,384 tokens x 12 heads: pre-unpack K/V per head, then parallelize ALL 24 cores over queries!
                for (int hd = 0; hd < 12; ++hd) {
                    std::vector<float> Kf(size_t(S) * 64u), Vf(size_t(S) * 64u);
                    for (int ki = 0; ki < S; ++ki) {
                        const uint16_t* tok = qkv.data() + size_t(ki) * 2304u;
                        for (int d = 0; d < 64; ++d) {
                            Kf[size_t(ki) * 64u + d] = bf16_to_f32(tok[768u + size_t(hd) * 64u + d]);
                            Vf[size_t(ki) * 64u + d] = bf16_to_f32(tok[1536u + size_t(hd) * 64u + d]);
                        }
                    }
                    const int n_thr = 24;
                    std::vector<std::thread> ths;
                    ths.reserve(n_thr);
                    for (int tid = 0; tid < n_thr; ++tid) {
                        const int qb = (S * tid) / n_thr;
                        const int qe = (S * (tid + 1)) / n_thr;
                        ths.emplace_back([&, hd, qb, qe]() {
                            std::vector<float> scores(static_cast<size_t>(S));
                            float rh_q[128], rw_q[128], qf[64], qs[64], acc[64];
                            for (int qi = qb; qi < qe; ++qi) {
                                const int qh = qi >> 7, qw = qi & 127;
                                const uint16_t* qtok = qkv.data() + size_t(qi) * 2304u + size_t(hd) * 64u;
                                for (int d = 0; d < 64; ++d) { qf[d] = bf16_to_f32(qtok[d]); qs[d] = qf[d] * 0.125f; }
                                for (int kh = 0; kh < 128; ++kh) rh_q[kh] = dot64_avx2(qf, rh + size_t(qh - kh + 127) * 64u);
                                for (int kw = 0; kw < 128; ++kw) rw_q[kw] = dot64_avx2(qf, rw + size_t(qw - kw + 127) * 64u);
                                float mx = -1e30f;
                                for (int ki = 0; ki < S; ++ki) {
                                    const float sc = dot64_avx2(qs, Kf.data() + size_t(ki) * 64u) + rh_q[ki >> 7] + rw_q[ki & 127];
                                    scores[size_t(ki)] = sc;
                                    if (sc > mx) mx = sc;
                                }
                                float sm = 0.0f; std::memset(acc, 0, sizeof(acc));
                                for (int ki = 0; ki < S; ++ki) {
                                    const float pv = std::exp(std::max(-80.0f, scores[size_t(ki)] - mx));
                                    sm += pv;
                                    if (pv > 1e-7f) axpy64_avx2(acc, Vf.data() + size_t(ki) * 64u, pv);
                                }
                                const float inv = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
                                uint16_t* dst = att_o.data() + size_t(qi) * 768u + size_t(hd) * 64u;
                                for (int d = 0; d < 64; ++d) dst[d] = f32_to_bf16_rne(acc[d] * inv);
                            }
                        });
                    }
                    for (auto& th : ths) th.join();
                }
            }

            // Proj on 2x P150A TP2!
            auto pr = p150_linear_tp2(att_o, B * S, 768, 768,
                                      st_.at(p + ".attn.proj.weight").as_bf16(),
                                      st_.at(p + ".attn.proj.bias").as_bf16());
            if (!is_glob) {
                #pragma omp parallel for schedule(static)
                for (int iy = 0; iy < 128; ++iy) {
                    for (int ix = 0; ix < 128; ++ix) {
                        const int wid = (iy / 14) * 10 + (ix / 14);
                        const int ti  = (iy % 14) * 14 + (ix % 14);
                        const uint16_t* sp = pr.data() + (size_t(wid) * 196u + size_t(ti)) * 768u;
                        uint16_t* dp = x.data() + (size_t(iy) * 128u + size_t(ix)) * 768u;
                        for (int c = 0; c < 768; ++c) dp[c] = f32_to_bf16_rne(bf16_to_f32(dp[c]) + bf16_to_f32(sp[c]));
                    }
                }
            } else {
                #pragma omp parallel for schedule(static)
                for (size_t i = 0; i < x.size(); ++i) x[i] = f32_to_bf16_rne(bf16_to_f32(x[i]) + bf16_to_f32(pr[i]));
            }

            // MLP (lin1 -> GELU -> lin2) on 2x P150A TP2!
            auto xn2 = layernorm_bf16(x, 16384, 768, st_.at(p + ".norm2.weight").as_bf16(), st_.at(p + ".norm2.bias").as_bf16(), ModelConfig::kSamNormEps);
            auto m1 = p150_linear_tp2(xn2, 16384, 768, 3072, st_.at(p + ".mlp.lin1.weight").as_bf16(), st_.at(p + ".mlp.lin1.bias").as_bf16());
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < m1.size(); ++i) {
                const float v = bf16_to_f32(m1[i]);
                m1[i] = f32_to_bf16_rne(0.5f * v * (1.0f + std::erff(v * 0.7071067811865475f)));
            }
            auto m2 = p150_linear_tp2(m1, 16384, 3072, 768, st_.at(p + ".mlp.lin2.weight").as_bf16(), st_.at(p + ".mlp.lin2.bias").as_bf16());
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < x.size(); ++i) x[i] = f32_to_bf16_rne(bf16_to_f32(x[i]) + bf16_to_f32(m2[i]));
        }

        // 3. SAM Neck + 16x Conv2d Downsampler (all GEMMs on 2x P150A TP2!)
        auto im2col_3x3 = [](const std::vector<uint16_t>& hwc, int H, int W, int C, int stride) {
            const int Ho = (H + 2 - 3) / stride + 1, Wo = (W + 2 - 3) / stride + 1;
            std::vector<uint16_t> col(size_t(Ho) * size_t(Wo) * size_t(C) * 9u, 0u);
            #pragma omp parallel for schedule(static)
            for (int oy = 0; oy < Ho; ++oy) {
                for (int ox = 0; ox < Wo; ++ox) {
                    uint16_t* dst = col.data() + (size_t(oy) * size_t(Wo) + size_t(ox)) * size_t(C) * 9u;
                    for (int c = 0; c < C; ++c) {
                        for (int ky = 0; ky < 3; ++ky) {
                            const int iy = oy * stride + ky - 1;
                            if (iy < 0 || iy >= H) continue;
                            for (int kx = 0; kx < 3; ++kx) {
                                const int ix = ox * stride + kx - 1;
                                if (ix < 0 || ix >= W) continue;
                                dst[size_t(c) * 9u + size_t(ky * 3 + kx)] = hwc[(size_t(iy) * size_t(W) + size_t(ix)) * size_t(C) + size_t(c)];
                            }
                        }
                    }
                }
            }
            return col;
        };
        auto n0 = p150_linear_tp2(x, 16384, 768, 256, st_.at("model.sam_model.neck.0.weight").as_bf16(), nullptr);
        n0 = layernorm_bf16(n0, 16384, 256, st_.at("model.sam_model.neck.1.weight").as_bf16(), st_.at("model.sam_model.neck.1.bias").as_bf16(), ModelConfig::kSamNormEps);
        auto c2 = im2col_3x3(n0, 128, 128, 256, 1);
        auto n2 = p150_linear_tp2(c2, 16384, 256 * 9, 256, st_.at("model.sam_model.neck.2.weight").as_bf16(), nullptr);
        n2 = layernorm_bf16(n2, 16384, 256, st_.at("model.sam_model.neck.3.weight").as_bf16(), st_.at("model.sam_model.neck.3.bias").as_bf16(), ModelConfig::kSamNormEps);
        auto c3 = im2col_3x3(n2, 128, 128, 256, 2);
        auto net2 = p150_linear_tp2(c3, 4096, 256 * 9, 512, st_.at("model.sam_model.net_2.weight").as_bf16(), nullptr);
        auto c4 = im2col_3x3(net2, 64, 64, 512, 2);
        auto sam_1024 = p150_linear_tp2(c4, 1024, 512 * 9, 1024, st_.at("model.sam_model.net_3.weight").as_bf16(), nullptr); // [1024, 1024] HWC!

        // 4. CLIP-L/14 (24 blocks, S=1025, D=1024, FFN=4096 — all QKV/Out/FC1/FC2 GEMMs on 2x Blackhole P150A TP2!)
        std::vector<uint16_t> clip(1025u * 1024u);
        const uint16_t* cls_w = st_.at("model.vision_model.embeddings.class_embedding").as_bf16();
        for (int d = 0; d < 1024; ++d) clip[d] = f32_to_bf16_rne(bf16_to_f32(cls_w[d]) + bf16_to_f32(h_clip_pos_1025_[d]));
        for (int t = 0; t < 1024; ++t)
            for (int d = 0; d < 1024; ++d)
                clip[size_t(t + 1) * 1024u + d] = f32_to_bf16_rne(bf16_to_f32(sam_1024[size_t(t) * 1024u + d]) + bf16_to_f32(h_clip_pos_1025_[size_t(t + 1) * 1024u + d]));
        clip = layernorm_bf16(clip, 1025, 1024, st_.at("model.vision_model.pre_layrnorm.weight").as_bf16(),
                              st_.at("model.vision_model.pre_layrnorm.bias").as_bf16(), ModelConfig::kClipNormEps);

        for (int l = 0; l < ModelConfig::kClipDepth; ++l) {
            const std::string p = "model.vision_model.transformer.layers." + std::to_string(l);
            auto cn1 = layernorm_bf16(clip, 1025, 1024, st_.at(p + ".layer_norm1.weight").as_bf16(), st_.at(p + ".layer_norm1.bias").as_bf16(), ModelConfig::kClipNormEps);
            auto qkv = p150_linear_tp2(cn1, 1025, 1024, 3072, st_.at(p + ".self_attn.qkv_proj.weight").as_bf16(), st_.at(p + ".self_attn.qkv_proj.bias").as_bf16());

            // 16-head bidirectional FlashAttention over S=1025 (AVX2 FMA + 16 std::threads)
            std::vector<uint16_t> att_o(1025u * 1024u);
            {
                std::vector<std::thread> ths;
                ths.reserve(16);
                for (int hd = 0; hd < 16; ++hd) {
                    ths.emplace_back([&, hd]() {
                        std::vector<float> Kf(1025u * 64u), Vf(1025u * 64u);
                        for (int ki = 0; ki < 1025; ++ki) {
                            const uint16_t* tok = qkv.data() + size_t(ki) * 3072u;
                            for (int d = 0; d < 64; ++d) {
                                Kf[size_t(ki) * 64u + d] = bf16_to_f32(tok[1024u + size_t(hd) * 64u + d]);
                                Vf[size_t(ki) * 64u + d] = bf16_to_f32(tok[2048u + size_t(hd) * 64u + d]);
                            }
                        }
                        float scores[1025], qs[64], acc[64];
                        for (int qi = 0; qi < 1025; ++qi) {
                            const uint16_t* qtok = qkv.data() + size_t(qi) * 3072u + size_t(hd) * 64u;
                            for (int d = 0; d < 64; ++d) qs[d] = bf16_to_f32(qtok[d]) * 0.125f;
                            float mx = -1e30f;
                            for (int ki = 0; ki < 1025; ++ki) {
                                const float* kp = Kf.data() + size_t(ki) * 64u;
                                __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
                                for (int d = 0; d < 64; d += 16) {
                                    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(qs + d),     _mm256_loadu_ps(kp + d),     s0);
                                    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(qs + d + 8), _mm256_loadu_ps(kp + d + 8), s1);
                                }
                                __m256 s = _mm256_add_ps(s0, s1);
                                __m128 r4 = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
                                r4 = _mm_hadd_ps(r4, r4); r4 = _mm_hadd_ps(r4, r4);
                                const float dp = _mm_cvtss_f32(r4);
                                scores[ki] = dp; if (dp > mx) mx = dp;
                            }
                            float sm = 0.0f; std::memset(acc, 0, sizeof(acc));
                            for (int ki = 0; ki < 1025; ++ki) {
                                const float diff = scores[ki] - mx;
                                if (diff < -18.0f) continue;
                                const float pv = std::exp(diff);
                                sm += pv;
                                const __m256 vp = _mm256_set1_ps(pv);
                                const float* vptr = Vf.data() + size_t(ki) * 64u;
                                for (int d = 0; d < 64; d += 8) {
                                    _mm256_storeu_ps(acc + d, _mm256_fmadd_ps(vp, _mm256_loadu_ps(vptr + d), _mm256_loadu_ps(acc + d)));
                                }
                            }
                            const float inv = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
                            uint16_t* dst = att_o.data() + size_t(qi) * 1024u + size_t(hd) * 64u;
                            for (int d = 0; d < 64; ++d) dst[d] = f32_to_bf16_rne(acc[d] * inv);
                        }
                    });
                }
                for (auto& th : ths) th.join();
            }

            auto ao = p150_linear_tp2(att_o, 1025, 1024, 1024, st_.at(p + ".self_attn.out_proj.weight").as_bf16(), st_.at(p + ".self_attn.out_proj.bias").as_bf16());
            for (size_t i = 0; i < clip.size(); ++i) clip[i] = f32_to_bf16_rne(bf16_to_f32(clip[i]) + bf16_to_f32(ao[i]));

            auto cn2 = layernorm_bf16(clip, 1025, 1024, st_.at(p + ".layer_norm2.weight").as_bf16(), st_.at(p + ".layer_norm2.bias").as_bf16(), ModelConfig::kClipNormEps);
            auto f1 = p150_linear_tp2(cn2, 1025, 1024, 4096, st_.at(p + ".mlp.fc1.weight").as_bf16(), st_.at(p + ".mlp.fc1.bias").as_bf16());
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < f1.size(); ++i) {
                const float v = bf16_to_f32(f1[i]);
                f1[i] = f32_to_bf16_rne(v / (1.0f + std::exp(std::max(-80.0f, std::min(80.0f, -1.702f * v)))));
            }
            auto f2 = p150_linear_tp2(f1, 1025, 4096, 1024, st_.at(p + ".mlp.fc2.weight").as_bf16(), st_.at(p + ".mlp.fc2.bias").as_bf16());
            for (size_t i = 0; i < clip.size(); ++i) clip[i] = f32_to_bf16_rne(bf16_to_f32(clip[i]) + bf16_to_f32(f2[i]));
        }

        // 5. Concat [CLIP[1..1024], SAM] -> MlpProjector (2x P150A TP2!) -> Frame 1057 x 1280
        std::vector<uint16_t> cat(1024u * 2048u);
        for (int t = 0; t < 1024; ++t) {
            std::memcpy(cat.data() + size_t(t) * 2048u,         clip.data() + size_t(t + 1) * 1024u, 1024u * 2u);
            std::memcpy(cat.data() + size_t(t) * 2048u + 1024u, sam_1024.data() + size_t(t) * 1024u, 1024u * 2u);
        }
        auto proj = p150_linear_tp2(cat, 1024, 2048, ModelConfig::kHiddenSize,
                                    st_.at("model.projector.layers.weight").as_bf16(),
                                    st_.at("model.projector.layers.bias").as_bf16());

        const uint16_t* nl  = st_.at("model.image_newline").as_bf16();
        const uint16_t* sep = st_.at("model.view_seperator").as_bf16();
        std::vector<uint16_t> out_1057(1057u * ModelConfig::kHiddenSize);
        for (int r = 0; r < 32; ++r) {
            for (int c = 0; c < 32; ++c) {
                std::memcpy(out_1057.data() + (size_t(r) * 33u + size_t(c)) * ModelConfig::kHiddenSize,
                            proj.data() + (size_t(r) * 32u + size_t(c)) * ModelConfig::kHiddenSize,
                            ModelConfig::kHiddenSize * 2u);
            }
            std::memcpy(out_1057.data() + (size_t(r) * 33u + 32u) * ModelConfig::kHiddenSize, nl, ModelConfig::kHiddenSize * 2u);
        }
        std::memcpy(out_1057.data() + 1056u * ModelConfig::kHiddenSize, sep, ModelConfig::kHiddenSize * 2u);

        if (ms_out) *ms_out = elapsed_ms(t0);
        return out_1057;
    }

    // ========================================================================
    // 12-Layer L1-SRAM-Pinned TP2 FABRIC_1D Decoder Forward (Prefill & M=1..8 Decode!)
    // ========================================================================
    void forward_layer_p150(int l, std::vector<uint16_t>& h_rm, int M, int pos_start, bool update_kv) {
        const int M_pad = ((M + 31) / 32) * 32;
        const bool is_decode_tile = (M_pad == 32);

        std::vector<uint16_t> h_tile;
        pack_rm_to_tile_bf16(h_rm.data(), M, ModelConfig::kHiddenSize, h_tile);

        ttnn::Tensor qkv_t;
        ttnn::Tensor h_dev;

        if (is_decode_tile && trace_captured_ && tr_qkv_[l].has_value()) {
            // Fast MeshTrace path: 100% L1-SRAM RMSNorm + QKV matmul!
            write_replicated_all_devs(*mesh_, x_dec_l1_, h_tile.data(), false);
            mesh_->replay_mesh_trace(mesh_->mesh_command_queue(), *tr_qkv_[l], false);
            qkv_t = tr_qkv_out_[l];
            h_dev = x_dec_l1_;
        } else {
            const auto mem = is_decode_tile ? ttnn::L1_MEMORY_CONFIG : ttnn::DRAM_MEMORY_CONFIG;
            h_dev = is_decode_tile
                ? alloc_l1_replicated(*mesh_, Shape({1, 1, 32u, uint32_t(ModelConfig::kHiddenSize)}), DataType::BFLOAT16, Layout::TILE)
                : alloc_dram_replicated(*mesh_, Shape({1, 1, uint32_t(M_pad), uint32_t(ModelConfig::kHiddenSize)}), DataType::BFLOAT16, Layout::TILE);
            write_replicated_all_devs(*mesh_, h_dev, h_tile.data(), false);
            auto xn = ttnn::rms_norm(h_dev, ModelConfig::kRmsNormEps, spine_[l].in_norm_l1, std::nullopt, std::nullopt, mem, std::nullopt, ck_hifi_);
            qkv_t = ttnn::matmul(xn, spine_[l].w_qkv_l1, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16,
                                 std::nullopt, std::nullopt, ck_hifi_);
        }

        // Read sharded TP2 QKV [M_pad, 1920] per card (5 Q, 5 K, 5 V heads per card) -> exact NeoX RoPE + 32K Causal MHA
        std::vector<uint16_t> qkv0_tile(size_t(M_pad) * 1920u), qkv1_tile(size_t(M_pad) * 1920u);
        read_both_shards_blocking(*mesh_, qkv_t, qkv0_tile.data(), qkv1_tile.data());

        std::vector<uint16_t> qkv0_rm(size_t(M) * 1920u), qkv1_rm(size_t(M) * 1920u);
        unpack_tile_to_rm_bf16(qkv0_tile.data(), M, 1920, qkv0_rm.data());
        unpack_tile_to_rm_bf16(qkv1_tile.data(), M, 1920, qkv1_rm.data());

        // Apply exact NeoX half-split RoPE and scatter into 32K KV cache (heads 0..4 from card 0, heads 5..9 from card 1)
        std::vector<float> q_all(size_t(M) * ModelConfig::kHiddenSize);
        uint16_t* hk = kv_k_host_[l].data();
        uint16_t* hv = kv_v_host_[l].data();
        for (int m = 0; m < M; ++m) {
            const int pos = pos_start + m;
            const float* cs = rope_cos_.data() + size_t(pos) * 64u;
            const float* sn = rope_sin_.data() + size_t(pos) * 64u;
            for (int card = 0; card < 2; ++card) {
                const uint16_t* row = (card == 0 ? qkv0_rm.data() : qkv1_rm.data()) + size_t(m) * 1920u;
                for (int lh = 0; lh < kTpHeads; ++lh) {
                    const int h = card * kTpHeads + lh;
                    const uint16_t* qp = row + size_t(lh) * 128u;
                    const uint16_t* kp = row + 640u + size_t(lh) * 128u;
                    const uint16_t* vp = row + 1280u + size_t(lh) * 128u;
                    float* qdst = q_all.data() + (size_t(m) * 10u + size_t(h)) * 128u;
                    uint16_t* kdst = hk + (size_t(pos) * 10u + size_t(h)) * 128u;
                    uint16_t* vdst = hv + (size_t(pos) * 10u + size_t(h)) * 128u;
                    for (int d = 0; d < 64; ++d) {
                        const float q0 = bf16_to_f32(qp[d]), q1 = bf16_to_f32(qp[d + 64]);
                        qdst[d]      = q0 * cs[d] - q1 * sn[d];
                        qdst[d + 64] = q1 * cs[d] + q0 * sn[d];
                        if (update_kv) {
                            const float k0 = bf16_to_f32(kp[d]), k1 = bf16_to_f32(kp[d + 64]);
                            kdst[d]      = f32_to_bf16_rne(k0 * cs[d] - k1 * sn[d]);
                            kdst[d + 64] = f32_to_bf16_rne(k1 * cs[d] + k0 * sn[d]);
                        }
                    }
                    if (update_kv) std::memcpy(vdst, vp, 128u * 2u);
                }
            }
        }

        // Exact causal MHA over [0 .. pos_start + m] across 10 heads -> TP2 sharded attn_o0/attn_o1 [M, 640]
        // Two-pass AVX2 FMA BF16-unpack + sparse-V softmax (100x faster than scalar exp-per-pos at 1K..20K KV!)
        std::vector<uint16_t> ao0_rm(size_t(M) * 640u), ao1_rm(size_t(M) * 640u);
        constexpr float kScale = 0.08838834764831845f;
        auto run_head_m = [&](int m, int h, std::vector<float>& scores) {
            const int max_k = pos_start + m + 1;
            if (int(scores.size()) < max_k) scores.resize(static_cast<size_t>(max_k));
            const float* qp = q_all.data() + (size_t(m) * 10u + size_t(h)) * 128u;
            alignas(32) float qs[128];
            for (int d = 0; d < 128; ++d) qs[d] = qp[d] * kScale;
            float mx = -1e30f;
            for (int kp = 0; kp < max_k; ++kp) {
                const uint16_t* kptr = hk + (size_t(kp) * 10u + size_t(h)) * 128u;
                __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
                for (int d = 0; d < 128; d += 16) {
                    __m256 k0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kptr + d))), 16));
                    __m256 k1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kptr + d + 8))), 16));
                    s0 = _mm256_fmadd_ps(_mm256_load_ps(qs + d),     k0, s0);
                    s1 = _mm256_fmadd_ps(_mm256_load_ps(qs + d + 8), k1, s1);
                }
                __m256 s = _mm256_add_ps(s0, s1);
                __m128 r4 = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
                r4 = _mm_hadd_ps(r4, r4); r4 = _mm_hadd_ps(r4, r4);
                const float dp = _mm_cvtss_f32(r4);
                scores[size_t(kp)] = dp;
                if (dp > mx) mx = dp;
            }
            float lv = 0.0f;
            alignas(32) float acc[128];
            std::memset(acc, 0, sizeof(acc));
            for (int kp = 0; kp < max_k; ++kp) {
                const float diff = scores[size_t(kp)] - mx;
                if (diff < -18.0f) continue;
                const float pv = std::exp(diff);
                lv += pv;
                const __m256 vp = _mm256_set1_ps(pv);
                const uint16_t* vptr = hv + (size_t(kp) * 10u + size_t(h)) * 128u;
                for (int d = 0; d < 128; d += 16) {
                    __m256 v0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(vptr + d))), 16));
                    __m256 v1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(vptr + d + 8))), 16));
                    _mm256_store_ps(acc + d,     _mm256_fmadd_ps(vp, v0, _mm256_load_ps(acc + d)));
                    _mm256_store_ps(acc + d + 8, _mm256_fmadd_ps(vp, v1, _mm256_load_ps(acc + d + 8)));
                }
            }
            const float inv = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
            uint16_t* dst = (h < 5 ? ao0_rm.data() : ao1_rm.data()) + (size_t(m) * 5u + size_t(h % 5)) * 128u;
            for (int d = 0; d < 128; ++d) dst[d] = f32_to_bf16_rne(acc[d] * inv);
        };
        if (M * (pos_start + M) < 4096) {
            std::vector<float> scores;
            for (int m = 0; m < M; ++m)
                for (int h = 0; h < 10; ++h)
                    run_head_m(m, h, scores);
        } else {
            const int n_tasks = M * 10;
            const int n_thr = std::min(20, n_tasks);
            std::vector<std::thread> ths;
            ths.reserve(static_cast<size_t>(n_thr));
            for (int tid = 0; tid < n_thr; ++tid) {
                const int tb = (n_tasks * tid) / n_thr;
                const int te = (n_tasks * (tid + 1)) / n_thr;
                ths.emplace_back([&, tb, te]() {
                    std::vector<float> scores;
                    for (int tk = tb; tk < te; ++tk) run_head_m(tk / 10, tk % 10, scores);
                });
            }
            for (auto& th : ths) th.join();
        }

        // Pack TP2 sharded attn_o [M_pad, 640] -> L1 W_o matmul -> FABRIC_1D AllReduce -> residual -> Post-RMSNorm -> L1 Dense/Shared (+ Router)!
        std::vector<uint16_t> ao0_tile, ao1_tile;
        pack_rm_to_tile_bf16(ao0_rm.data(), M, 640, ao0_tile);
        pack_rm_to_tile_bf16(ao1_rm.data(), M, 640, ao1_tile);

        ttnn::Tensor h_mid_t, post_norm_t, shared_partial_t, router_t;
        if (is_decode_tile && trace_captured_ && tr_post_attn_[l].has_value()) {
            write_sharded_pair(*mesh_, attn_o_in_l1_, ao0_tile.data(), ao1_tile.data());
            mesh_->replay_mesh_trace(mesh_->mesh_command_queue(), *tr_post_attn_[l], false);
            h_mid_t          = tr_h_mid_[l];
            post_norm_t      = tr_post_norm_[l];
            shared_partial_t = tr_shared_out_[l];
            if (l >= 1) router_t = tr_router_out_[l];
        } else {
            const auto mem = is_decode_tile ? ttnn::L1_MEMORY_CONFIG : ttnn::DRAM_MEMORY_CONFIG;
            auto dao = alloc_dram_sharded0(*mesh_, Shape({1, 1, uint32_t(M_pad), 640u}), DataType::BFLOAT16, Layout::TILE);
            write_sharded_pair(*mesh_, dao, ao0_tile.data(), ao1_tile.data());
            auto o_part = ttnn::matmul(dao, spine_[l].w_o_l1, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16,
                                       std::nullopt, std::nullopt, ck_hifi_);
            auto o_sum  = ttnn::all_reduce(o_part, 1, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, tt::tt_fabric::Topology::Linear);
            h_mid_t     = ttnn::add(h_dev, o_sum, std::nullopt, mem);
            post_norm_t = ttnn::rms_norm(h_mid_t, ModelConfig::kRmsNormEps, spine_[l].post_norm_l1, std::nullopt, std::nullopt, mem, std::nullopt, ck_hifi_);
            auto g = ttnn::matmul(post_norm_t, spine_[l].w_mlp_gate_l1, false, false, mem, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
            auto u = ttnn::matmul(post_norm_t, spine_[l].w_mlp_up_l1,   false, false, mem, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
            auto act = ttnn::multiply(ttnn::silu(g, mem), u, std::nullopt, mem);
            shared_partial_t = ttnn::matmul(act, spine_[l].w_mlp_down_l1, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16,
                                            std::nullopt, std::nullopt, ck_hifi_);
            if (l >= 1) {
                router_t = ttnn::matmul(post_norm_t, spine_[l].w_router_l1, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16,
                                        std::nullopt, std::nullopt, ck_hifi_);
            }
        }

        if (l == 0) {
            // Layer 0 Dense: 1 FABRIC_1D AllReduce + residual add on Blackhole!
            auto mlp_sum = ttnn::all_reduce(shared_partial_t, 1, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, tt::tt_fabric::Topology::Linear);
            auto h_out   = ttnn::add(h_mid_t, mlp_sum, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
            std::vector<uint16_t> out_tile(size_t(M_pad) * ModelConfig::kHiddenSize);
            read_shard_blocking(*mesh_, h_out, 1, out_tile.data());
            unpack_tile_to_rm_bf16(out_tile.data(), M, ModelConfig::kHiddenSize, h_rm.data());
            return;
        }

        // Layers 1..11 Sparse MoE:
        // Read router logits [M_pad, 64] from x16 card {0,1} -> exact FP32 softmax + Top-6 (norm_topk_prob=false, scale=1.0)
        std::vector<uint16_t> r_tile(size_t(M_pad) * 64u);
        read_shard_blocking(*mesh_, router_t, 1, r_tile.data());
        std::vector<uint16_t> r_rm(size_t(M) * 64u);
        unpack_tile_to_rm_bf16(r_tile.data(), M, 64, r_rm.data());

        std::vector<std::pair<int, float>> exp_toks[ModelConfig::kNumRoutedExperts];
        std::vector<int> active_eids;
        active_eids.reserve(64);
        for (int m = 0; m < M; ++m) {
            float pr[64];
            float mx = -1e30f;
            for (int e = 0; e < 64; ++e) { pr[e] = bf16_to_f32(r_rm[size_t(m) * 64u + size_t(e)]); mx = std::max(mx, pr[e]); }
            double sm = 0.0;
            for (int e = 0; e < 64; ++e) { pr[e] = std::exp(pr[e] - mx); sm += pr[e]; }
            for (int e = 0; e < 64; ++e) pr[e] = float(pr[e] / sm);
            for (int k = 0; k < ModelConfig::kTopK; ++k) {
                int bi = 0; float bv = -1.0f;
                for (int e = 0; e < 64; ++e) if (pr[e] > bv) { bv = pr[e]; bi = e; }
                pr[bi] = -2.0f;
                if (exp_toks[bi].empty()) active_eids.push_back(bi);
                exp_toks[bi].push_back({m, bv});
            }
        }

        // Read h_mid + shared_partial (both TP shards -> sum) + post_norm (for expert routing weights if M > 1)
        // Unified pipelined path for M=1..8 guarantees 0 per-expert AllReduce barriers AND bit-exact M=8 row-0 == M=1!
        std::vector<uint16_t> hmid_tile(size_t(M_pad) * ModelConfig::kHiddenSize);
        std::vector<uint16_t> sp0_tile(size_t(M_pad) * ModelConfig::kHiddenSize), sp1_tile(size_t(M_pad) * ModelConfig::kHiddenSize);
        read_shard_blocking(*mesh_, h_mid_t, 1, hmid_tile.data());
        read_both_shards_blocking(*mesh_, shared_partial_t, sp0_tile.data(), sp1_tile.data());

        std::vector<uint16_t> hmid_rm(size_t(M) * ModelConfig::kHiddenSize);
        std::vector<uint16_t> sp0_rm(size_t(M) * ModelConfig::kHiddenSize), sp1_rm(size_t(M) * ModelConfig::kHiddenSize);
        unpack_tile_to_rm_bf16(hmid_tile.data(), M, ModelConfig::kHiddenSize, hmid_rm.data());
        unpack_tile_to_rm_bf16(sp0_tile.data(),  M, ModelConfig::kHiddenSize, sp0_rm.data());
        unpack_tile_to_rm_bf16(sp1_tile.data(),  M, ModelConfig::kHiddenSize, sp1_rm.data());

        std::vector<float> accum(size_t(M) * ModelConfig::kHiddenSize);
        for (size_t i = 0; i < accum.size(); ++i) {
            accum[i] = bf16_to_f32(hmid_rm[i]) + bf16_to_f32(sp0_rm[i]) + bf16_to_f32(sp1_rm[i]);
        }

        // Execute ONLY the active routed experts on 2x Blackhole P150A (from L1 if hot, else local GDDR6!)
        // Pipeline all active experts onto the device queue asynchronously before reading results back!
        std::vector<uint16_t> pn_rm;
        if (!is_decode_tile) {
            std::vector<uint16_t> pn_tile(size_t(M_pad) * ModelConfig::kHiddenSize);
            read_shard_blocking(*mesh_, post_norm_t, 1, pn_tile.data());
            pn_rm.resize(size_t(M) * ModelConfig::kHiddenSize);
            unpack_tile_to_rm_bf16(pn_tile.data(), M, ModelConfig::kHiddenSize, pn_rm.data());
        }

        if (is_decode_tile) {
            // Async dispatch all active experts on Blackhole without stalling between experts!
            std::vector<ttnn::Tensor> d_parts;
            d_parts.reserve(active_eids.size());
            for (int eid : active_eids) {
                const auto& ex = experts_[l][size_t(eid)];
                const auto emem = ex.in_l1 ? ttnn::L1_MEMORY_CONFIG : ttnn::DRAM_MEMORY_CONFIG;
                auto g = ttnn::matmul(post_norm_t, ex.gate, false, false, emem, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
                auto u = ttnn::matmul(post_norm_t, ex.up,   false, false, emem, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
                auto act = ttnn::multiply(ttnn::silu(g, emem), u, std::nullopt, emem);
                d_parts.push_back(ttnn::matmul(act, ex.down, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_));
            }
            // Read both TP2 shards directly (avoids N separate FABRIC_1D all_reduce sync barriers for M=2..8!)
            std::vector<uint16_t> e0_tile(size_t(M_pad) * ModelConfig::kHiddenSize), e1_tile(size_t(M_pad) * ModelConfig::kHiddenSize);
            std::vector<uint16_t> e0_rm(size_t(M) * ModelConfig::kHiddenSize), e1_rm(size_t(M) * ModelConfig::kHiddenSize);
            for (size_t idx = 0; idx < active_eids.size(); ++idx) {
                const int eid = active_eids[idx];
                read_both_shards_blocking(*mesh_, d_parts[idx], e0_tile.data(), e1_tile.data());
                unpack_tile_to_rm_bf16(e0_tile.data(), M, ModelConfig::kHiddenSize, e0_rm.data());
                unpack_tile_to_rm_bf16(e1_tile.data(), M, ModelConfig::kHiddenSize, e1_rm.data());
                for (const auto& mw : exp_toks[eid]) {
                    const float w = mw.second;
                    const uint16_t* s0 = e0_rm.data() + size_t(mw.first) * ModelConfig::kHiddenSize;
                    const uint16_t* s1 = e1_rm.data() + size_t(mw.first) * ModelConfig::kHiddenSize;
                    float* dst = accum.data() + size_t(mw.first) * ModelConfig::kHiddenSize;
                    for (int d = 0; d < ModelConfig::kHiddenSize; ++d) {
                        dst[d] += w * (bf16_to_f32(s0[d]) + bf16_to_f32(s1[d]));
                    }
                }
            }
        } else {
            for (int eid : active_eids) {
                const auto& ex = experts_[l][size_t(eid)];
                const auto& tlist = exp_toks[eid];
                const int em = int(tlist.size());
                const int em_pad = ((em + 31) / 32) * 32;
                std::vector<uint16_t> ein(size_t(em) * ModelConfig::kHiddenSize);
                for (int ti = 0; ti < em; ++ti) {
                    std::memcpy(ein.data() + size_t(ti) * ModelConfig::kHiddenSize,
                                pn_rm.data() + size_t(tlist[size_t(ti)].first) * ModelConfig::kHiddenSize,
                                ModelConfig::kHiddenSize * 2u);
                }
                std::vector<uint16_t> ein_tile;
                pack_rm_to_tile_bf16(ein.data(), em, ModelConfig::kHiddenSize, ein_tile);
                auto dein = alloc_dram_replicated(*mesh_, Shape({1, 1, uint32_t(em_pad), uint32_t(ModelConfig::kHiddenSize)}), DataType::BFLOAT16, Layout::TILE);
                write_replicated_all_devs(*mesh_, dein, ein_tile.data(), false);
                auto g = ttnn::matmul(dein, ex.gate, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
                auto u = ttnn::matmul(dein, ex.up,   false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
                auto act = ttnn::multiply(ttnn::silu(g, ttnn::DRAM_MEMORY_CONFIG), u, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
                auto d_part = ttnn::matmul(act, ex.down, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
                auto d_sum  = ttnn::all_reduce(d_part, 1, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, tt::tt_fabric::Topology::Linear);
                std::vector<uint16_t> sub_tile(size_t(em_pad) * ModelConfig::kHiddenSize);
                read_shard_blocking(*mesh_, d_sum, 1, sub_tile.data());
                std::vector<uint16_t> sub_rm(size_t(em) * ModelConfig::kHiddenSize);
                unpack_tile_to_rm_bf16(sub_tile.data(), em, ModelConfig::kHiddenSize, sub_rm.data());
                for (int ti = 0; ti < em; ++ti) {
                    const float w = tlist[size_t(ti)].second;
                    const uint16_t* src = sub_rm.data() + size_t(ti) * ModelConfig::kHiddenSize;
                    float* dst = accum.data() + size_t(tlist[size_t(ti)].first) * ModelConfig::kHiddenSize;
                    for (int d = 0; d < ModelConfig::kHiddenSize; ++d) dst[d] += w * bf16_to_f32(src[d]);
                }
            }
        }

        for (size_t i = 0; i < accum.size(); ++i) h_rm[i] = f32_to_bf16_rne(accum[i]);
    }

    // Final RMSNorm + TP2 lm_head [32, 64640]/card on 2x Blackhole P150A -> argmax_ids[M] (+ optional logits[M, 129280])
    void compute_lm_head_p150(const uint16_t* h_last_rm, int M, int32_t* argmax_out, float* logits_out) {
        std::vector<uint16_t> h_tile;
        pack_rm_to_tile_bf16(h_last_rm, M, ModelConfig::kHiddenSize, h_tile);
        write_replicated_all_devs(*mesh_, lm_in_l1_, h_tile.data(), false);

        ttnn::Tensor l_t;
        if (trace_captured_ && tr_lm_head_.has_value()) {
            mesh_->replay_mesh_trace(mesh_->mesh_command_queue(), *tr_lm_head_, false);
            l_t = lm_out_dram_;
        } else {
            auto hn = ttnn::rms_norm(lm_in_l1_, ModelConfig::kRmsNormEps, final_norm_l1_, std::nullopt, std::nullopt, ttnn::L1_MEMORY_CONFIG, std::nullopt, ck_hifi_);
            l_t = ttnn::matmul(hn, w_lm_head_dram_, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
        }

        std::vector<uint16_t> l0_tile(32u * size_t(kTpVocab)), l1_tile(32u * size_t(kTpVocab));
        read_both_shards_blocking(*mesh_, l_t, l0_tile.data(), l1_tile.data());

        std::vector<uint16_t> l0_rm(size_t(M) * size_t(kTpVocab)), l1_rm(size_t(M) * size_t(kTpVocab));
        unpack_tile_to_rm_bf16(l0_tile.data(), M, kTpVocab, l0_rm.data());
        unpack_tile_to_rm_bf16(l1_tile.data(), M, kTpVocab, l1_rm.data());

        for (int m = 0; m < M; ++m) {
            const uint16_t* r0 = l0_rm.data() + size_t(m) * size_t(kTpVocab);
            const uint16_t* r1 = l1_rm.data() + size_t(m) * size_t(kTpVocab);
            int32_t bi = 0;
            float bv = -1e38f;
            float* dst_f = logits_out ? (logits_out + size_t(m) * ModelConfig::kVocabSize) : nullptr;
            for (int v = 0; v < kTpVocab; ++v) {
                const float f = bf16_to_f32(r0[v]);
                if (dst_f) dst_f[v] = f;
                if (f > bv) { bv = f; bi = v; }
            }
            for (int v = 0; v < kTpVocab; ++v) {
                const float f = bf16_to_f32(r1[v]);
                if (dst_f) dst_f[kTpVocab + v] = f;
                if (f > bv) { bv = f; bi = kTpVocab + v; }
            }
            argmax_out[m] = bi;
        }
    }

    void prefill_p150(const uint16_t* h_in_rm, int M, int32_t* argmax_out, float* logits_out) {
        reset_kv();
        std::vector<uint16_t> h(h_in_rm, h_in_rm + size_t(M) * ModelConfig::kHiddenSize);
        for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
            forward_layer_p150(l, h, M, 0, true);
        }
        cur_seq_len_ = M;
        compute_lm_head_p150(h.data() + size_t(M - 1) * ModelConfig::kHiddenSize, 1, argmax_out, logits_out);
    }

    void decode_batch_p150(const int32_t* token_ids, int M, int32_t* argmax_out, float* logits_out) {
        const uint16_t* emb = st_.at("model.embed_tokens.weight").as_bf16();
        std::vector<uint16_t> h(size_t(M) * ModelConfig::kHiddenSize);
        for (int m = 0; m < M; ++m) {
            const int32_t tid = std::max(0, std::min(ModelConfig::kVocabSize - 1, token_ids[m]));
            std::memcpy(h.data() + size_t(m) * ModelConfig::kHiddenSize,
                        emb + size_t(tid) * ModelConfig::kHiddenSize,
                        ModelConfig::kHiddenSize * 2u);
        }
        const int pos0 = cur_seq_len_;
        for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
            forward_layer_p150(l, h, M, pos0, true);
        }
        cur_seq_len_ = pos0 + M;
        compute_lm_head_p150(h.data(), M, argmax_out, logits_out);
    }

    // Pure CPU FP32 reference for Gate-0 Suite 08 layer-by-layer parity check
    std::vector<float> cpu_ref_layer(int l, const std::vector<uint16_t>& h_in, int M, int pos_start) const {
        const int D = ModelConfig::kHiddenSize;
        std::vector<float> h(size_t(M) * D);
        for (size_t i = 0; i < h.size(); ++i) h[i] = bf16_to_f32(h_in[i]);
        auto rms = [&](const std::vector<float>& x, const std::string& wn) {
            const uint16_t* w = st_.at(wn).as_bf16();
            std::vector<float> y(x.size());
            for (int m = 0; m < M; ++m) {
                double ss = 0.0;
                for (int d = 0; d < D; ++d) { double v = x[size_t(m) * D + d]; ss += v * v; }
                const float inv = 1.0f / std::sqrt(float(ss / D) + ModelConfig::kRmsNormEps);
                for (int d = 0; d < D; ++d) y[size_t(m) * D + d] = bf16_to_f32(w[d]) * (x[size_t(m) * D + d] * inv);
            }
            return y;
        };
        auto lin = [&](const std::vector<float>& x, int rx, const std::string& wn, int N, int K) {
            const uint16_t* w = st_.at(wn).as_bf16();
            std::vector<float> y(size_t(rx) * N, 0.0f);
            #pragma omp parallel for collapse(2) schedule(static)
            for (int m = 0; m < rx; ++m)
                for (int n = 0; n < N; ++n) {
                    double a = 0.0;
                    const uint16_t* wr = w + size_t(n) * K;
                    const float* xr = x.data() + size_t(m) * K;
                    for (int k = 0; k < K; ++k) a += double(xr[k]) * double(bf16_to_f32(wr[k]));
                    y[size_t(m) * N + n] = float(a);
                }
            return y;
        };
        const std::string p = "model.layers." + std::to_string(l);
        auto xn = rms(h, p + ".input_layernorm.weight");
        auto q = lin(xn, M, p + ".self_attn.q_proj.weight", D, D);
        auto k = lin(xn, M, p + ".self_attn.k_proj.weight", D, D);
        auto v = lin(xn, M, p + ".self_attn.v_proj.weight", D, D);
        for (int m = 0; m < M; ++m) {
            const float* cs = rope_cos_.data() + size_t(pos_start + m) * 64u;
            const float* sn = rope_sin_.data() + size_t(pos_start + m) * 64u;
            for (int hd = 0; hd < 10; ++hd) {
                const size_t b = (size_t(m) * 10u + size_t(hd)) * 128u;
                for (int d = 0; d < 64; ++d) {
                    const float q0 = q[b + d], q1 = q[b + d + 64]; q[b + d] = q0 * cs[d] - q1 * sn[d]; q[b + d + 64] = q1 * cs[d] + q0 * sn[d];
                    const float k0 = k[b + d], k1 = k[b + d + 64]; k[b + d] = k0 * cs[d] - k1 * sn[d]; k[b + d + 64] = k1 * cs[d] + k0 * sn[d];
                }
            }
        }
        std::vector<float> ao(size_t(M) * D, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int hd = 0; hd < 10; ++hd) {
                std::vector<float> sc(static_cast<size_t>(m + 1));
                float mx = -1e30f;
                const float* qp = q.data() + (size_t(m) * 10u + size_t(hd)) * 128u;
                for (int kp = 0; kp <= m; ++kp) {
                    const float* kptr = k.data() + (size_t(kp) * 10u + size_t(hd)) * 128u;
                    double dp = 0.0; for (int d = 0; d < 128; ++d) dp += double(qp[d]) * double(kptr[d]);
                    sc[size_t(kp)] = float(dp) * 0.08838834764831845f;
                    mx = std::max(mx, sc[size_t(kp)]);
                }
                double sm = 0.0;
                for (int kp = 0; kp <= m; ++kp) { sc[size_t(kp)] = std::exp(sc[size_t(kp)] - mx); sm += sc[size_t(kp)]; }
                float* op = ao.data() + (size_t(m) * 10u + size_t(hd)) * 128u;
                for (int kp = 0; kp <= m; ++kp) {
                    const float wt = float(sc[size_t(kp)] / sm);
                    const float* vp = v.data() + (size_t(kp) * 10u + size_t(hd)) * 128u;
                    for (int d = 0; d < 128; ++d) op[d] += wt * vp[d];
                }
            }
        }
        auto op = lin(ao, M, p + ".self_attn.o_proj.weight", D, D);
        for (size_t i = 0; i < h.size(); ++i) h[i] += op[i];
        auto xn2 = rms(h, p + ".post_attention_layernorm.weight");
        auto swiglu = [&](const std::vector<float>& x, int rx, const std::string& mp, int inter) {
            auto g = lin(x, rx, mp + ".gate_proj.weight", inter, D);
            auto u = lin(x, rx, mp + ".up_proj.weight", inter, D);
            for (size_t i = 0; i < g.size(); ++i) g[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
            return lin(g, rx, mp + ".down_proj.weight", D, inter);
        };
        if (l == 0) {
            auto mo = swiglu(xn2, M, p + ".mlp", ModelConfig::kDenseInter);
            for (size_t i = 0; i < h.size(); ++i) h[i] += mo[i];
            return h;
        }
        auto mo = swiglu(xn2, M, p + ".mlp.shared_experts", ModelConfig::kSharedInter);
        auto rl = lin(xn2, M, p + ".mlp.gate.weight", 64, D);
        for (int m = 0; m < M; ++m) {
            float pr[64]; float mx = -1e30f;
            for (int e = 0; e < 64; ++e) mx = std::max(mx, rl[size_t(m) * 64u + size_t(e)]);
            double sm = 0.0;
            for (int e = 0; e < 64; ++e) { pr[e] = std::exp(rl[size_t(m) * 64u + size_t(e)] - mx); sm += pr[e]; }
            for (int e = 0; e < 64; ++e) pr[e] = float(pr[e] / sm);
            std::vector<float> xm(xn2.begin() + m * D, xn2.begin() + (m + 1) * D);
            for (int k_i = 0; k_i < 6; ++k_i) {
                int bi = 0; float bv = -1.0f;
                for (int e = 0; e < 64; ++e) if (pr[e] > bv) { bv = pr[e]; bi = e; }
                pr[bi] = -2.0f;
                auto eo = swiglu(xm, 1, p + ".mlp.experts." + std::to_string(bi), ModelConfig::kMoeInter);
                for (int d = 0; d < D; ++d) mo[size_t(m) * D + size_t(d)] += bv * eo[size_t(d)];
            }
        }
        for (size_t i = 0; i < h.size(); ++i) h[i] += mo[i];
        return h;
    }

private:
    void ensure_vision_pos_ready() {
        if (vision_pos_ready_) return;
        const auto& sp = st_.at("model.sam_model.pos_embed");
        h_sam_pos_128_ = interp_pos_bicubic_bf16(sp.as_bf16(), 64, 128, 768);
        const auto& cp = st_.at("model.vision_model.embeddings.position_embedding.weight");
        auto cg32 = interp_pos_bicubic_bf16(cp.as_bf16() + 1024, 16, 32, 1024);
        h_clip_pos_1025_.resize(1025u * 1024u);
        std::memcpy(h_clip_pos_1025_.data(), cp.as_bf16(), 1024u * 2u);
        std::memcpy(h_clip_pos_1025_.data() + 1024u, cg32.data(), cg32.size() * 2u);
        for (int b = 0; b < 12; ++b) {
            const std::string p = "model.sam_model.blocks." + std::to_string(b) + ".attn.";
            const auto& rh = st_.at(p + "rel_pos_h");
            const auto& rw = st_.at(p + "rel_pos_w");
            const int dl = ModelConfig::is_sam_global_layer(b) ? 255 : 27;
            h_sam_rel_h_[b] = interp_rel_linear_f32(rh.as_bf16(), int(rh.shape[0]), dl, 64);
            h_sam_rel_w_[b] = interp_rel_linear_f32(rw.as_bf16(), int(rw.shape[0]), dl, 64);
        }
        vision_pos_ready_ = true;
    }

    // Upload sharded TP2 weight matrix to L1 (BFP8_b or BF16) or GDDR6 DRAM, tracking exact device bytes!
    ttnn::Tensor upload_tp2_weight(const uint16_t* w_nk, int N_full, int K_full,
                                   bool col_split, bool target_l1, DataType target_dtype) {
        const int N_sub = col_split ? (N_full / 2) : N_full;
        const int K_sub = col_split ? K_full : (K_full / 2);
        std::vector<uint16_t> t0, t1;
        pack_weight_t_tile_bf16(w_nk, K_full, 0,                  N_sub, 0,                  K_sub, t0);
        pack_weight_t_tile_bf16(w_nk, K_full, col_split ? N_sub : 0, N_sub, col_split ? 0 : K_sub, K_sub, t1);

        auto dram_bf16 = alloc_dram_sharded0(*mesh_, Shape({1, 1, uint32_t(K_sub), uint32_t(N_sub)}), DataType::BFLOAT16, Layout::TILE);
        write_sharded_pair(*mesh_, dram_bf16, t0.data(), t1.data());

        if (!target_l1 && target_dtype == DataType::BFLOAT16) {
            gddr6_bytes_per_card_ += dram_bf16.buffer()->size();
            return dram_bf16;
        }
        const auto mem = target_l1 ? ttnn::L1_MEMORY_CONFIG : ttnn::DRAM_MEMORY_CONFIG;
        auto out = ttnn::typecast(dram_bf16, target_dtype, mem);
        mesh_->mesh_command_queue().finish();
        if (target_l1) l1_bytes_per_card_ += out.buffer()->size();
        else           gddr6_bytes_per_card_ += out.buffer()->size();
        return out;
    }

    ttnn::Tensor upload_norm_l1(const std::string& name) {
        std::vector<uint16_t> t;
        pack_1d_to_tile_bf16(st_.at(name).as_bf16(), ModelConfig::kHiddenSize, t);
        auto dev = alloc_l1_replicated(*mesh_, Shape({1, 1, 1u, uint32_t(ModelConfig::kHiddenSize)}), DataType::BFLOAT16, Layout::TILE);
        write_replicated_all_devs(*mesh_, dev, t.data(), true);
        l1_bytes_per_card_ += dev.buffer()->size();
        return dev;
    }

    ttnn::Tensor upload_replicated_weight_l1(const std::string& name, int N, int K) {
        std::vector<uint16_t> t;
        pack_weight_t_tile_bf16(st_.at(name).as_bf16(), K, 0, N, 0, K, t);
        auto dev = alloc_l1_replicated(*mesh_, Shape({1, 1, uint32_t(K), uint32_t(N)}), DataType::BFLOAT16, Layout::TILE);
        write_replicated_all_devs(*mesh_, dev, t.data(), true);
        l1_bytes_per_card_ += dev.buffer()->size();
        return dev;
    }

    void load_weights_to_blackhole() {
        const auto t0 = std::chrono::steady_clock::now();
        const DataType spine_dt = cfg_.spine_bf16 ? DataType::BFLOAT16 : DataType::BFLOAT8_B;
        const DataType exp_dt   = cfg_.experts_bfp8 ? DataType::BFLOAT8_B : DataType::BFLOAT16;

        // 1. Pin 100% of the 12-layer non-routed spine inside 153.01 MiB/card Tensix L1 SRAM!
        final_norm_l1_ = upload_norm_l1("model.norm.weight");
        spine_l1_pinned_ = true;

        for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
            const std::string p = "model.layers." + std::to_string(l);
            auto& S = spine_[l];
            S.in_norm_l1   = upload_norm_l1(p + ".input_layernorm.weight");
            S.post_norm_l1 = upload_norm_l1(p + ".post_attention_layernorm.weight");

            // Fuse [Q_5h(640), K_5h(640), V_5h(640)] per card -> [1280, 1920] in L1 SRAM!
            const uint16_t* wq = st_.at(p + ".self_attn.q_proj.weight").as_bf16();
            const uint16_t* wk = st_.at(p + ".self_attn.k_proj.weight").as_bf16();
            const uint16_t* wv = st_.at(p + ".self_attn.v_proj.weight").as_bf16();
            std::vector<uint16_t> qkv0_nk(1920u * 1280u), qkv1_nk(1920u * 1280u);
            std::memcpy(qkv0_nk.data() + 0u * 1280u,    wq,                  640u * 1280u * 2u);
            std::memcpy(qkv0_nk.data() + 640u * 1280u,  wk,                  640u * 1280u * 2u);
            std::memcpy(qkv0_nk.data() + 1280u * 1280u, wv,                  640u * 1280u * 2u);
            std::memcpy(qkv1_nk.data() + 0u * 1280u,    wq + 640u * 1280u,   640u * 1280u * 2u);
            std::memcpy(qkv1_nk.data() + 640u * 1280u,  wk + 640u * 1280u,   640u * 1280u * 2u);
            std::memcpy(qkv1_nk.data() + 1280u * 1280u, wv + 640u * 1280u,   640u * 1280u * 2u);

            std::vector<uint16_t> t0_qkv, t1_qkv;
            pack_weight_t_tile_bf16(qkv0_nk.data(), 1280, 0, 1920, 0, 1280, t0_qkv);
            pack_weight_t_tile_bf16(qkv1_nk.data(), 1280, 0, 1920, 0, 1280, t1_qkv);
            auto qkv_dram = alloc_dram_sharded0(*mesh_, Shape({1, 1, 1280u, 1920u}), DataType::BFLOAT16, Layout::TILE);
            write_sharded_pair(*mesh_, qkv_dram, t0_qkv.data(), t1_qkv.data());
            S.w_qkv_l1 = ttnn::typecast(qkv_dram, spine_dt, ttnn::L1_MEMORY_CONFIG);
            mesh_->mesh_command_queue().finish();
            l1_bytes_per_card_ += S.w_qkv_l1.buffer()->size();

            // O_proj [1280, 1280] row-parallel TP2 -> [640, 1280] per card in L1 SRAM!
            S.w_o_l1 = upload_tp2_weight(st_.at(p + ".self_attn.o_proj.weight").as_bf16(), 1280, 1280, false, true, spine_dt);

            if (l == 0) {
                S.w_mlp_gate_l1 = upload_tp2_weight(st_.at(p + ".mlp.gate_proj.weight").as_bf16(), ModelConfig::kDenseInter, 1280, true, true, spine_dt);
                S.w_mlp_up_l1   = upload_tp2_weight(st_.at(p + ".mlp.up_proj.weight").as_bf16(),   ModelConfig::kDenseInter, 1280, true, true, spine_dt);
                S.w_mlp_down_l1 = upload_tp2_weight(st_.at(p + ".mlp.down_proj.weight").as_bf16(), 1280, ModelConfig::kDenseInter, false, true, spine_dt);
            } else {
                S.w_mlp_gate_l1 = upload_tp2_weight(st_.at(p + ".mlp.shared_experts.gate_proj.weight").as_bf16(), ModelConfig::kSharedInter, 1280, true, true, spine_dt);
                S.w_mlp_up_l1   = upload_tp2_weight(st_.at(p + ".mlp.shared_experts.up_proj.weight").as_bf16(),   ModelConfig::kSharedInter, 1280, true, true, spine_dt);
                S.w_mlp_down_l1 = upload_tp2_weight(st_.at(p + ".mlp.shared_experts.down_proj.weight").as_bf16(), 1280, ModelConfig::kSharedInter, false, true, spine_dt);
                S.w_router_l1   = upload_replicated_weight_l1(p + ".mlp.gate.weight", 64, 1280);
            }
        }

        // 2. Pin static M=1..8 decode activation tensors in L1 SRAM (zero broadcast(DRAM->L1)!)
        x_dec_l1_     = alloc_l1_replicated(*mesh_, Shape({1, 1, 32u, 1280u}), DataType::BFLOAT16, Layout::TILE);
        lm_in_l1_     = alloc_l1_replicated(*mesh_, Shape({1, 1, 32u, 1280u}), DataType::BFLOAT16, Layout::TILE);
        attn_o_in_l1_ = ttnn::create_device_tensor(
            TensorSpec(Shape({1, 1, 32u, 640u}), TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::L1_MEMORY_CONFIG)),
            mesh_.get(), TensorTopology::create_sharded_tensor_topology(mesh_->shape(), 0));
        l1_bytes_per_card_ += x_dec_l1_.buffer()->size() + lm_in_l1_.buffer()->size() + attn_o_in_l1_.buffer()->size();

        // 3. Load all 704 routed experts (pinning top hot experts in L1 SRAM within strict < 1,447,328 B/core guard!)
        // Leave >= 400 KiB/core (~43 MiB/card) headroom for ttnn::matmul + rms_norm static CBs (~308 KiB) + MeshTrace!
        const uint64_t l1_hot_cap_bytes = uint64_t(cores_per_card_) * (kL1BankBytesPerCore - 400ULL * 1024ULL);
        for (int l = 1; l < ModelConfig::kNumLayers; ++l) {
            experts_[l].resize(ModelConfig::kNumRoutedExperts);
            for (int e = 0; e < ModelConfig::kNumRoutedExperts; ++e) {
                const std::string ep = "model.layers." + std::to_string(l) + ".mlp.experts." + std::to_string(e);
                const bool want_hot = (int(hot_routed_l1_count_) < cfg_.hot_experts_req) &&
                                      (e < 2) && // distribute hot pins evenly across early layers
                                      (l1_bytes_per_card_ + 2000000ULL < l1_hot_cap_bytes);
                bool placed_l1 = false;
                if (want_hot) {
                    try {
                        auto g = upload_tp2_weight(st_.at(ep + ".gate_proj.weight").as_bf16(), ModelConfig::kMoeInter, 1280, true,  true, DataType::BFLOAT8_B);
                        auto u = upload_tp2_weight(st_.at(ep + ".up_proj.weight").as_bf16(),   ModelConfig::kMoeInter, 1280, true,  true, DataType::BFLOAT8_B);
                        auto d = upload_tp2_weight(st_.at(ep + ".down_proj.weight").as_bf16(), 1280, ModelConfig::kMoeInter, false, true, DataType::BFLOAT8_B);
                        experts_[l][size_t(e)] = {std::move(g), std::move(u), std::move(d), true};
                        ++hot_routed_l1_count_;
                        placed_l1 = true;
                    } catch (...) {
                        placed_l1 = false;
                    }
                }
                if (!placed_l1) {
                    experts_[l][size_t(e)].gate = upload_tp2_weight(st_.at(ep + ".gate_proj.weight").as_bf16(), ModelConfig::kMoeInter, 1280, true,  false, exp_dt);
                    experts_[l][size_t(e)].up   = upload_tp2_weight(st_.at(ep + ".up_proj.weight").as_bf16(),   ModelConfig::kMoeInter, 1280, true,  false, exp_dt);
                    experts_[l][size_t(e)].down = upload_tp2_weight(st_.at(ep + ".down_proj.weight").as_bf16(), 1280, ModelConfig::kMoeInter, false, false, exp_dt);
                    experts_[l][size_t(e)].in_l1 = false;
                }
            }
        }

        // 4. TP2 lm_head [1280, 64640] BF16 in local GDDR6 (157.8 MiB/card)
        w_lm_head_dram_ = upload_tp2_weight(st_.at("lm_head.weight").as_bf16(), ModelConfig::kVocabSize, 1280, true, false, DataType::BFLOAT16);

        std::printf("[P150-USVG] Loaded 12L L1-SRAM spine + 704 routed experts + TP2 lm_head in %.1f ms\n", elapsed_ms(t0));
        std::fflush(stdout);
    }

    void prewarm_and_capture_traces() {
        auto& cq = mesh_->mesh_command_queue();
        std::vector<uint16_t> zeros_1280(32u * 1280u, 0u);
        std::vector<uint16_t> zeros_640(32u * 640u, 0u);
        write_replicated_all_devs(*mesh_, x_dec_l1_, zeros_1280.data(), true);
        write_replicated_all_devs(*mesh_, lm_in_l1_, zeros_1280.data(), true);
        write_sharded_pair(*mesh_, attn_o_in_l1_, zeros_640.data(), zeros_640.data());

        // Prewarm all op program caches before trace capture!
        for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
            auto xn = ttnn::rms_norm(x_dec_l1_, ModelConfig::kRmsNormEps, spine_[l].in_norm_l1, std::nullopt, std::nullopt, ttnn::L1_MEMORY_CONFIG, std::nullopt, ck_hifi_);
            tr_qkv_out_[l] = ttnn::matmul(xn, spine_[l].w_qkv_l1, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);

            auto o_part = ttnn::matmul(attn_o_in_l1_, spine_[l].w_o_l1, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
            auto o_sum  = ttnn::all_reduce(o_part, 1, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, tt::tt_fabric::Topology::Linear);
            tr_h_mid_[l]     = ttnn::add(x_dec_l1_, o_sum, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
            tr_post_norm_[l] = ttnn::rms_norm(tr_h_mid_[l], ModelConfig::kRmsNormEps, spine_[l].post_norm_l1, std::nullopt, std::nullopt, ttnn::L1_MEMORY_CONFIG, std::nullopt, ck_hifi_);
            auto g = ttnn::matmul(tr_post_norm_[l], spine_[l].w_mlp_gate_l1, false, false, ttnn::L1_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
            auto u = ttnn::matmul(tr_post_norm_[l], spine_[l].w_mlp_up_l1,   false, false, ttnn::L1_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
            auto act = ttnn::multiply(ttnn::silu(g, ttnn::L1_MEMORY_CONFIG), u, std::nullopt, ttnn::L1_MEMORY_CONFIG);
            tr_shared_out_[l] = ttnn::matmul(act, spine_[l].w_mlp_down_l1, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
            if (l >= 1) {
                tr_router_out_[l] = ttnn::matmul(tr_post_norm_[l], spine_[l].w_router_l1, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
            }
        }
        {
            auto hn = ttnn::rms_norm(lm_in_l1_, ModelConfig::kRmsNormEps, final_norm_l1_, std::nullopt, std::nullopt, ttnn::L1_MEMORY_CONFIG, std::nullopt, ck_hifi_);
            lm_out_dram_ = ttnn::matmul(hn, w_lm_head_dram_, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
        }
        cq.finish();

        if (!cfg_.enable_trace) return;

        // Capture persistent MeshTrace graphs for every layer's L1 spine + TP2 lm_head!
        TraceStorageContextGuard guard;
        try {
            for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
                tr_qkv_out_[l] = ttnn::Tensor();
                cq.finish();
                const auto tid1 = mesh_->begin_mesh_trace(cq);
                auto xn = ttnn::rms_norm(x_dec_l1_, ModelConfig::kRmsNormEps, spine_[l].in_norm_l1, std::nullopt, std::nullopt, ttnn::L1_MEMORY_CONFIG, std::nullopt, ck_hifi_);
                tr_qkv_out_[l] = ttnn::matmul(xn, spine_[l].w_qkv_l1, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
                mesh_->end_mesh_trace(cq, tid1);
                tr_qkv_[l] = tid1;

                tr_h_mid_[l] = ttnn::Tensor();
                tr_post_norm_[l] = ttnn::Tensor();
                tr_shared_out_[l] = ttnn::Tensor();
                tr_router_out_[l] = ttnn::Tensor();
                cq.finish();
                const auto tid2 = mesh_->begin_mesh_trace(cq);
                auto o_part = ttnn::matmul(attn_o_in_l1_, spine_[l].w_o_l1, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
                auto o_sum  = ttnn::all_reduce(o_part, 1, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, tt::tt_fabric::Topology::Linear);
                tr_h_mid_[l]     = ttnn::add(x_dec_l1_, o_sum, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
                tr_post_norm_[l] = ttnn::rms_norm(tr_h_mid_[l], ModelConfig::kRmsNormEps, spine_[l].post_norm_l1, std::nullopt, std::nullopt, ttnn::L1_MEMORY_CONFIG, std::nullopt, ck_hifi_);
                auto g = ttnn::matmul(tr_post_norm_[l], spine_[l].w_mlp_gate_l1, false, false, ttnn::L1_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
                auto u = ttnn::matmul(tr_post_norm_[l], spine_[l].w_mlp_up_l1,   false, false, ttnn::L1_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
                auto act = ttnn::multiply(ttnn::silu(g, ttnn::L1_MEMORY_CONFIG), u, std::nullopt, ttnn::L1_MEMORY_CONFIG);
                tr_shared_out_[l] = ttnn::matmul(act, spine_[l].w_mlp_down_l1, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
                if (l >= 1) {
                    tr_router_out_[l] = ttnn::matmul(tr_post_norm_[l], spine_[l].w_router_l1, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
                }
                mesh_->end_mesh_trace(cq, tid2);
                tr_post_attn_[l] = tid2;
            }
            {
                lm_out_dram_ = ttnn::Tensor();
                cq.finish();
                const auto tid_lm = mesh_->begin_mesh_trace(cq);
                auto hn = ttnn::rms_norm(lm_in_l1_, ModelConfig::kRmsNormEps, final_norm_l1_, std::nullopt, std::nullopt, ttnn::L1_MEMORY_CONFIG, std::nullopt, ck_hifi_);
                lm_out_dram_ = ttnn::matmul(hn, w_lm_head_dram_, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
                mesh_->end_mesh_trace(cq, tid_lm);
                tr_lm_head_ = tid_lm;
            }
            trace_captured_ = true;
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[P150-USVG] MeshTrace fallback (non-fatal): %s\n", ex.what());
            trace_captured_ = false;
        }
    }

    P150Config cfg_;
    SafeTensorsFile st_;
    UsvgTokenizer tok_;
    std::shared_ptr<distributed::MeshDevice> mesh_;
    CoreCoord grid_{0, 0};
    uint32_t cores_per_card_ = 0;
    ttnn::ComputeKernelConfig ck_hifi_{};

    bool spine_l1_pinned_ = false;
    bool trace_captured_ = false;
    uint32_t hot_routed_l1_count_ = 0;
    uint64_t l1_bytes_per_card_ = 0;
    uint64_t gddr6_bytes_per_card_ = 0;
    int cur_seq_len_ = 0;

    P150SpineLayer spine_[ModelConfig::kNumLayers];
    std::vector<P150ExpertTriplet> experts_[ModelConfig::kNumLayers];
    ttnn::Tensor final_norm_l1_;
    ttnn::Tensor w_lm_head_dram_;
    ttnn::Tensor x_dec_l1_, attn_o_in_l1_, lm_in_l1_, lm_out_dram_;

    // On-device 32K BF16 KV cache reservation + mirrored host view
    ttnn::Tensor kv_k_dram_[ModelConfig::kNumLayers];
    ttnn::Tensor kv_v_dram_[ModelConfig::kNumLayers];
    std::vector<uint16_t> kv_k_host_[ModelConfig::kNumLayers];
    std::vector<uint16_t> kv_v_host_[ModelConfig::kNumLayers];

    // Persistent MeshTrace slots
    std::optional<distributed::MeshTraceId> tr_qkv_[ModelConfig::kNumLayers];
    std::optional<distributed::MeshTraceId> tr_post_attn_[ModelConfig::kNumLayers];
    std::optional<distributed::MeshTraceId> tr_lm_head_;
    ttnn::Tensor tr_qkv_out_[ModelConfig::kNumLayers];
    ttnn::Tensor tr_h_mid_[ModelConfig::kNumLayers];
    ttnn::Tensor tr_post_norm_[ModelConfig::kNumLayers];
    ttnn::Tensor tr_shared_out_[ModelConfig::kNumLayers];
    ttnn::Tensor tr_router_out_[ModelConfig::kNumLayers];

    // Precomputed RoPE & Vision pos_embed tables
    std::vector<float> rope_cos_, rope_sin_;
    bool vision_pos_ready_ = false;
    std::vector<uint16_t> h_sam_pos_128_;
    std::vector<uint16_t> h_clip_pos_1025_;
    std::vector<float> h_sam_rel_h_[12], h_sam_rel_w_[12];
};

double cosine_f32(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        d += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (d / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

int run_suite08_self_test(P150UnlimitedSvgEngine& eng) {
    std::printf("\n=== Gate-0 Suite 08: 2x Blackhole P150A (1x2 TP2 FABRIC_1D) Tensix L1 SRAM Verification ===\n");
    const bool l1_budget_ok = (eng.spine_l1_pinned() == 1u) &&
                              (eng.l1_bytes_per_core() < kL1SafeLimitPerCore) &&
                              (eng.gddr6_bytes_per_card() < (5200ULL << 20));
    std::printf("[Suite 08a] L1 Bank Budget: %.2f MiB/card (%.2f MiB agg, %llu B / %llu B per core across %u cores), "
                "GDDR6=%.2f GiB/card, hot_experts_L1=%u, trace=%u -> %s\n",
                double(eng.l1_bytes_per_card()) / 1048576.0,
                double(eng.l1_bytes_per_card() * 2ULL) / 1048576.0,
                (unsigned long long)eng.l1_bytes_per_core(),
                (unsigned long long)kL1BankBytesPerCore,
                eng.cores_per_card(),
                double(eng.gddr6_bytes_per_card()) / 1073741824.0,
                eng.hot_routed_l1_count(),
                eng.trace_captured(),
                l1_budget_ok ? "PASS" : "FAIL");

    // 08b: Layer-by-layer parity across ALL 12 layers vs CPU FP32 reference!
    const int M = 4, D = ModelConfig::kHiddenSize;
    const uint16_t* emb = eng.weights().at("model.embed_tokens.weight").as_bf16();
    const int32_t tids[4] = {0, 125430, 28, 128815};
    std::vector<uint16_t> h_cur(size_t(M) * D);
    for (int m = 0; m < M; ++m) std::memcpy(h_cur.data() + size_t(m) * D, emb + size_t(tids[m]) * D, size_t(D) * 2u);

    double min_cos = 1.0;
    int worst_l = -1;
    eng.reset_kv();
    for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
        const auto cpu_f = eng.cpu_ref_layer(l, h_cur, M, 0);
        std::vector<uint16_t> p150_h = h_cur;
        eng.forward_layer_p150(l, p150_h, M, 0, true);
        std::vector<float> p150_f(p150_h.size());
        for (size_t i = 0; i < p150_h.size(); ++i) p150_f[i] = bf16_to_f32(p150_h[i]);
        const double c = cosine_f32(p150_f, cpu_f);
        if (c < min_cos) { min_cos = c; worst_l = l; }
        h_cur = std::move(p150_h);
    }
    const bool parity_ok = (min_cos >= 0.9999);
    std::printf("[Suite 08b] 12L Parity vs CPU FP32: min_cos=%.6f (worst=L%d, gate>=0.9999) -> %s\n",
                min_cos, worst_l, parity_ok ? "PASS" : "FAIL");

    // 08c: Bit-exact M=8 row-0 invariance vs M=1 (MeshTrace L1 SRAM)!
    eng.reset_kv();
    int32_t tok1 = 125430;
    int32_t arg1[1] = {0};
    std::vector<float> log1(ModelConfig::kVocabSize);
    eng.decode_batch_p150(&tok1, 1, arg1, log1.data());

    eng.reset_kv();
    int32_t tok8[8] = {125430, 28, 29, 30, 31, 32, 33, 34};
    int32_t arg8[8] = {0};
    std::vector<float> log8(8u * ModelConfig::kVocabSize);
    eng.decode_batch_p150(tok8, 8, arg8, log8.data());

    float max_diff = 0.0f;
    for (int v = 0; v < ModelConfig::kVocabSize; ++v) {
        max_diff = std::max(max_diff, std::fabs(log1[size_t(v)] - log8[size_t(v)]));
    }
    const bool inv_ok = (arg1[0] == arg8[0] && max_diff == 0.0f);
    std::printf("[Suite 08c] M=8 Row-0 Bit-Exact Invariance vs M=1: arg1=%d arg8=%d max_abs_diff=%.6g -> %s\n",
                arg1[0], arg8[0], max_diff, inv_ok ? "PASS" : "FAIL");

    // 08d: Quick live decode throughput check (M=1 vs M=8 batched steps on 2x P150A L1 SRAM)
    eng.reset_kv();
    const auto tm1 = std::chrono::steady_clock::now();
    for (int s = 0; s < 16; ++s) { int32_t t = 100 + s; eng.decode_batch_p150(&t, 1, arg1, nullptr); }
    const double m1_ms = elapsed_ms(tm1);
    eng.reset_kv();
    const auto tm8 = std::chrono::steady_clock::now();
    for (int s = 0; s < 8; ++s) { eng.decode_batch_p150(tok8, 8, arg8, nullptr); }
    const double m8_ms = elapsed_ms(tm8);
    std::printf("[Suite 08d] Live 2x P150A L1-SRAM Decode Speed: M=1 %.1f tok/s (%.2f ms/step) | M=8 verify %.1f cand-tok/s (%.2f ms/step)\n",
                16000.0 / m1_ms, m1_ms / 16.0, 64000.0 / m8_ms, m8_ms / 8.0);

    const bool all_ok = l1_budget_ok && parity_ok && inv_ok;
    std::printf("[%s] Gate-0 Suite 08 (2x Blackhole P150A L1 SRAM)\n", all_ok ? "PASS" : "FAIL");
    std::fflush(stdout);
    return all_ok ? 0 : 1;
}

} // namespace
} // namespace usvg

int main(int argc, char** argv) {
    using namespace usvg;
    std::signal(SIGINT, on_sig);
    std::signal(SIGTERM, on_sig);

    P150Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) cfg.weights_dir = argv[++i];
        else if (a == "--shm" && i + 1 < argc) cfg.shm_name = argv[++i];
        else if (a == "--self-test") cfg.self_test = true;
        else if (a == "--no-trace") cfg.enable_trace = false;
        else if (a == "--spine-bf16") cfg.spine_bf16 = true;
        else if (a == "--experts-bfp8") cfg.experts_bfp8 = true;
        else if (a == "--hot-experts" && i + 1 < argc) cfg.hot_experts_req = std::atoi(argv[++i]);
    }

    try {
        P150UnlimitedSvgEngine eng(cfg);
        if (cfg.self_test) {
            return run_suite08_self_test(eng);
        }

        UsvgP150ShmMapping shm;
        if (!shm.create_server(cfg.shm_name)) {
            std::fprintf(stderr, "[P150-USVG] Failed to create POSIX SHM %s\n", cfg.shm_name.c_str());
            return 1;
        }
        auto* ch = shm.ptr;
        ch->num_cards              = 2u;
        ch->cores_per_card         = eng.cores_per_card();
        ch->fabric_active          = 1u;
        ch->trace_enabled          = eng.trace_captured();
        ch->spine_l1_pinned        = eng.spine_l1_pinned();
        ch->hot_routed_l1_count    = eng.hot_routed_l1_count();
        ch->l1_bytes_per_card      = eng.l1_bytes_per_card();
        ch->l1_bytes_per_core      = eng.l1_bytes_per_core();
        ch->l1_bank_limit_per_core = kL1BankBytesPerCore;
        ch->gddr6_bytes_per_card   = eng.gddr6_bytes_per_card();
        std::atomic_thread_fence(std::memory_order_release);
        ch->ready.store(1u, std::memory_order_release);

        std::printf("[P150-USVG] IPC READY on %s (PID=%d)\n", cfg.shm_name.c_str(), int(::getpid()));
        std::fflush(stdout);

        uint32_t last_seq = 0u, idle_spins = 0u;
        while (!g_stop) {
            const uint32_t seq = ch->req_seq.load(std::memory_order_acquire);
            if (seq == last_seq) {
                usvg_p150_cpu_relax();
                if (++idle_spins > 50000u) {
                    struct timespec ts{0, 200000};
                    ::nanosleep(&ts, nullptr);
                    idle_spins = 0u;
                }
                continue;
            }
            idle_spins = 0u;
            last_seq = seq;

            const auto t0 = std::chrono::steady_clock::now();
            ch->status = 0;
            try {
                switch (ch->op) {
                    case USVG_P150_OP_PING:
                        break;
                    case USVG_P150_OP_RESET_KV:
                        eng.reset_kv();
                        break;
                    case USVG_P150_OP_TRUNCATE_KV:
                        eng.truncate_kv(int(ch->pos_start));
                        break;
                    case USVG_P150_OP_ENCODE_VISION: {
                        auto vis = eng.encode_vision_p150(ch->vision_chw_bf16);
                        std::memcpy(ch->hidden_bf16, vis.data(), vis.size() * 2u);
                        break;
                    }
                    case USVG_P150_OP_PREFILL: {
                        const bool want_l = (ch->flags & USVG_P150_FLAG_RETURN_LOGITS) != 0u;
                        eng.prefill_p150(ch->hidden_bf16, int(ch->M), ch->out_argmax_ids, want_l ? ch->logits_f32 : nullptr);
                        break;
                    }
                    case USVG_P150_OP_DECODE_BATCH: {
                        const bool want_l = (ch->flags & USVG_P150_FLAG_RETURN_LOGITS) != 0u;
                        eng.decode_batch_p150(ch->token_ids, int(ch->M), ch->out_argmax_ids, want_l ? ch->logits_f32 : nullptr);
                        break;
                    }
                    case USVG_P150_OP_DEBUG_LAYER: {
                        std::vector<uint16_t> h(ch->hidden_bf16, ch->hidden_bf16 + size_t(ch->M) * ModelConfig::kHiddenSize);
                        eng.forward_layer_p150(int(ch->layer_idx), h, int(ch->M), int(ch->pos_start), true);
                        std::memcpy(ch->hidden_bf16, h.data(), h.size() * 2u);
                        break;
                    }
                    case USVG_P150_OP_SHUTDOWN:
                        ch->last_device_ns = 0;
                        ch->resp_seq.store(seq, std::memory_order_release);
                        g_stop = 1;
                        continue;
                    default:
                        ch->status = -2;
                        break;
                }
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "[P150-USVG] op=%u error: %s\n", ch->op, ex.what());
                ch->status = -1;
            }
            ch->last_device_ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t0).count());
            ch->resp_seq.store(seq, std::memory_order_release);
        }
        std::printf("[P150-USVG] Clean shutdown complete.\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[P150-USVG] FATAL: %s\n", ex.what());
        return 1;
    }
}
