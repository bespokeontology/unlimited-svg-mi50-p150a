// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 / gfx906 HIP MI50 Runtime implementation for baidu/Unlimited-SVG.
// Co-resident safe on 0000:05:00.0 (<= 680 MiB HBM2 cap when co-resident with :8052;
// full-resident when standalone >= 9.5 GiB free). Zero Python.
#include "usvg_mi50_runtime.hpp"
#include "usvg_kernels.hpp"

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_map>

namespace usvg {
namespace mi50 {

namespace {

inline void hip_chk(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        throw std::runtime_error(std::string("HIP error in ") + what + ": " + hipGetErrorString(e));
    }
}

inline void rocblas_chk(rocblas_status s, const char* what) {
    if (s != rocblas_status_success) {
        throw std::runtime_error(std::string("rocBLAS error in ") + what + " (code " + std::to_string(int(s)) + ")");
    }
}

inline double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

inline std::string to_lower_str(std::string s) {
    for (char& c : s) if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    return s;
}

// PyTorch-exact bicubic (a = -0.5, align_corners = false) 2D upsampling for pos_embed (64->128, 16->32)
inline float cubic_weight_a05(float x) noexcept {
    x = std::fabs(x);
    if (x < 1.0f) return (1.5f * x - 2.5f) * x * x + 1.0f;
    if (x < 2.0f) return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
    return 0.0f;
}

inline std::vector<uint16_t> interpolate_pos_embed_bicubic_bf16(const uint16_t* src_hwc,
                                                                int src_sz, int tgt_sz, int C) {
    // Separable bicubic in FP32 with align_corners=false (exact match to F.interpolate mode='bicubic', antialias=True for upsample)
    std::vector<float> tmp(size_t(src_sz) * size_t(tgt_sz) * size_t(C), 0.0f);
    const float scale = float(src_sz) / float(tgt_sz);

    auto make_taps = [&](int out_n, int in_n) {
        struct Tap { int idx[4]; float w[4]; };
        std::vector<Tap> taps(static_cast<size_t>(out_n));
        for (int o = 0; o < out_n; ++o) {
            const float center = (float(o) + 0.5f) * scale - 0.5f;
            const int base = int(std::floor(center));
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                const int ix = base - 1 + k;
                taps[size_t(o)].idx[k] = std::max(0, std::min(in_n - 1, ix));
                const float wt = cubic_weight_a05(center - float(ix));
                taps[size_t(o)].w[k] = wt;
                sum += wt;
            }
            if (sum != 0.0f) for (int k = 0; k < 4; ++k) taps[size_t(o)].w[k] /= sum;
        }
        return taps;
    };

    const auto tx = make_taps(tgt_sz, src_sz);
    const auto ty = make_taps(tgt_sz, src_sz);

    // Horizontal pass
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < src_sz; ++y) {
        for (int x = 0; x < tgt_sz; ++x) {
            const auto& tp = tx[size_t(x)];
            float* dst = tmp.data() + (size_t(y) * size_t(tgt_sz) + size_t(x)) * size_t(C);
            for (int c = 0; c < C; ++c) {
                float acc = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    acc += tp.w[k] * bf16_to_f32(src_hwc[(size_t(y) * size_t(src_sz) + size_t(tp.idx[k])) * size_t(C) + size_t(c)]);
                }
                dst[c] = acc;
            }
        }
    }

    // Vertical pass -> BF16
    std::vector<uint16_t> out(size_t(tgt_sz) * size_t(tgt_sz) * size_t(C));
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < tgt_sz; ++y) {
        const auto& tp = ty[size_t(y)];
        for (int x = 0; x < tgt_sz; ++x) {
            uint16_t* dst = out.data() + (size_t(y) * size_t(tgt_sz) + size_t(x)) * size_t(C);
            for (int c = 0; c < C; ++c) {
                float acc = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    acc += tp.w[k] * tmp[(size_t(tp.idx[k]) * size_t(tgt_sz) + size_t(x)) * size_t(C) + size_t(c)];
                }
                dst[c] = f32_to_bf16_rne(acc);
            }
        }
    }
    return out;
}

// PyTorch F.interpolate(..., mode="linear", align_corners=False) for SAM global rel_pos [127, 64] -> [255, 64]
inline std::vector<float> interpolate_rel_pos_linear_f32(const uint16_t* src_bf16, int src_len, int dst_len, int D) {
    std::vector<float> out(size_t(dst_len) * size_t(D));
    if (src_len == dst_len) {
        for (size_t i = 0; i < out.size(); ++i) out[i] = bf16_to_f32(src_bf16[i]);
        return out;
    }
    const float scale = float(src_len) / float(dst_len);
    for (int o = 0; o < dst_len; ++o) {
        float c = (float(o) + 0.5f) * scale - 0.5f;
        if (c < 0.0f) c = 0.0f;
        if (c > float(src_len - 1)) c = float(src_len - 1);
        const int i0 = int(std::floor(c));
        const int i1 = std::min(src_len - 1, i0 + 1);
        const float frac = c - float(i0);
        for (int d = 0; d < D; ++d) {
            const float v0 = bf16_to_f32(src_bf16[size_t(i0) * size_t(D) + size_t(d)]);
            const float v1 = bf16_to_f32(src_bf16[size_t(i1) * size_t(D) + size_t(d)]);
            // Match PyTorch: cast interpolated tensor back to BF16 before use
            out[size_t(o) * size_t(D) + size_t(d)] = bf16_to_f32(f32_to_bf16_rne(v0 + (v1 - v0) * frac));
        }
    }
    return out;
}

struct DevBuf {
    void* ptr = nullptr;
    size_t bytes = 0;
    void alloc(size_t n) {
        free();
        if (n == 0) return;
        hip_chk(hipMalloc(&ptr, n), "hipMalloc");
        bytes = n;
    }
    void free() noexcept {
        if (ptr != nullptr) { (void)hipFree(ptr); ptr = nullptr; }
        bytes = 0;
    }
    ~DevBuf() { free(); }
    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    uint16_t* bf16() const noexcept { return static_cast<uint16_t*>(ptr); }
    float* f32() const noexcept { return static_cast<float*>(ptr); }
    int32_t* i32() const noexcept { return static_cast<int32_t*>(ptr); }
    uint8_t* u8() const noexcept { return static_cast<uint8_t*>(ptr); }
};

struct SpineLayerGpu {
    DevBuf in_norm, post_norm;
    DevBuf q_w, k_w, v_w, o_w;
    DevBuf router_w; // layers 1..11 only
    // Optional resident MLP weights (pinned if standalone, streamed if co-resident)
    DevBuf shared_gate, shared_up, shared_down;
};

struct ExpertHlut4Set {
    Hlut4Matrix gate, up, down;
};

} // namespace

struct UsvgMi50Runtime::Impl {
    SafeTensorsFile st;
    UsvgTokenizer tok;
    Mi50Status info;

    hipStream_t s_comp = nullptr;
    hipStream_t s_copy = nullptr;
    rocblas_handle blas = nullptr;

    // Persistent GPU buffers
    DevBuf d_cos_tab, d_sin_tab; // [32768, 64] FP32 (16 MiB total -> 0 hw trig!)
    DevBuf d_final_norm;
    DevBuf d_lm_head; // Pinned in HBM2 when >= 460 MiB safety margin remains!
    SpineLayerGpu layers[ModelConfig::kNumLayers];

    // KV Cache: resident on GPU up to `gpu_kv_cap` tokens per layer, plus host DDR4 full 32K backing store!
    int gpu_kv_cap = 0;
    int cur_seq_len = 0;
    DevBuf d_k_cache[ModelConfig::kNumLayers];
    DevBuf d_v_cache[ModelConfig::kNumLayers];
    // Full 32K host DDR4 KV backing store (used seamlessly when cur_seq_len > gpu_kv_cap in co-resident mode)
    std::vector<uint16_t> h_k_cache[ModelConfig::kNumLayers];
    std::vector<uint16_t> h_v_cache[ModelConfig::kNumLayers];
    bool host_kv_allocated = false;

    // Shared GPU Arena (reused between DeepEncoder and Decoder to stay strictly <= 680 MiB co-resident!)
    // Arena A: 192 MiB activation workspace; Arena B: 2 x 48 MiB = 96 MiB double-buffered weight staging ring!
    static constexpr size_t kActArenaBytes   = 192u * 1024u * 1024u;
    static constexpr size_t kStageSlotBytes  = 48u * 1024u * 1024u;
    static constexpr int    kMaxSplitK       = 16;
    static constexpr int    kMaxDecodeM      = 8;

    DevBuf d_act_arena;
    DevBuf d_stage[2];
    hipEvent_t ev_copy[2] = {nullptr, nullptr};
    hipEvent_t ev_comp[2] = {nullptr, nullptr};

    // Small persistent decoder scratch buffers (~6 MiB total)
    DevBuf d_partial_o;   // [8, 10, 16, 128] FP32
    DevBuf d_partial_ml;  // [8, 10, 16, 2] FP32
    DevBuf d_host_o;      // [8, 10, 128] FP32
    DevBuf d_host_ml;     // [8, 10, 2] FP32
    DevBuf d_topk_ids;    // [2048 * 6] int32
    DevBuf d_topk_w;      // [2048 * 6] float
    DevBuf d_logits_f32;  // [8, 129280] FP32 (~4 MiB)
    DevBuf d_argmax_i32;  // [8] int32

    // Pre-interpolated host vision positional embeddings (computed once on init)
    std::vector<uint16_t> h_sam_pos_128;       // [128*128*768] BF16
    std::vector<uint16_t> h_clip_pos_1025;     // [1025*1024] BF16
    std::vector<float>    h_sam_rel_h[12];     // [27, 64] or [255, 64] FP32
    std::vector<float>    h_sam_rel_w[12];

    // Optional WHT128-HLUT4 bank for all 704 routed experts (11 layers x 64 experts = ~1.17 GiB in DDR4)
    bool hlut4_ready = false;
    std::vector<ExpertHlut4Set> hlut4_experts[ModelConfig::kNumLayers]; // indexed [1..11][0..63]
    double hlut4_mean_sqnr_db = 0.0;

    // Pinned host bounce buffers for async copy
    void* h_pinned_w[2] = {nullptr, nullptr};
    static constexpr size_t kPinnedSlotBytes = 48u * 1024u * 1024u;

    ~Impl() {
        for (int i = 0; i < 2; ++i) {
            if (h_pinned_w[i]) (void)hipHostFree(h_pinned_w[i]);
            if (ev_copy[i]) (void)hipEventDestroy(ev_copy[i]);
            if (ev_comp[i]) (void)hipEventDestroy(ev_comp[i]);
        }
        if (blas) (void)rocblas_destroy_handle(blas);
        if (s_comp) (void)hipStreamDestroy(s_comp);
        if (s_copy) (void)hipStreamDestroy(s_copy);
    }

    size_t track_alloc(DevBuf& b, size_t n) {
        b.alloc(n);
        info.vram_allocated_bytes += n;
        return n;
    }

    void upload_tensor_to_dev(const std::string& name, DevBuf& dst) {
        const auto& tv = st.at(name);
        track_alloc(dst, tv.nbytes);
        hip_chk(hipMemcpy(dst.ptr, tv.data, tv.nbytes, hipMemcpyHostToDevice), name.c_str());
    }

    // Async stage a host buffer into d_stage[slot] using pinned host memory when <= 48 MiB
    void stage_async(int slot, const void* src, size_t nbytes) {
        if (nbytes > kStageSlotBytes) {
            throw std::runtime_error("stage_async overflow: " + std::to_string(nbytes));
        }
        hip_chk(hipEventSynchronize(ev_copy[slot]), "sync_prev_copy");
        hip_chk(hipStreamWaitEvent(s_copy, ev_comp[slot], 0), "wait_comp");
        std::memcpy(h_pinned_w[slot], src, nbytes);
        hip_chk(hipMemcpyAsync(d_stage[slot].ptr, h_pinned_w[slot], nbytes, hipMemcpyHostToDevice, s_copy), "stage_h2d");
        hip_chk(hipEventRecord(ev_copy[slot], s_copy), "rec_copy");
    }

    void wait_stage(int slot) {
        hip_chk(hipStreamWaitEvent(s_comp, ev_copy[slot], 0), "wait_copy");
    }

    void mark_stage_done(int slot) {
        hip_chk(hipEventRecord(ev_comp[slot], s_comp), "rec_comp");
    }

    // rocBLAS BF16 GEMM: C[M, N] = A[M, K] * B[N, K]^T + beta * C[M, N] (row-major!)
    // In column-major rocBLAS: C_cm[N, M] = B_cm[K, N]^T * A_cm[K, M]
    void gemm_bf16_nt(const uint16_t* dA, const uint16_t* dB, uint16_t* dC,
                      int M, int N, int K, float alpha = 1.0f, float beta = 0.0f) {
        if (M <= 8 && beta == 0.0f && (K % 8 == 0)) {
            launch_bf16_gemv_m(dA, dB, dC, M, N, K, alpha, 0, s_comp);
            return;
        }
        if (M <= 8 && beta == 1.0f && (K % 8 == 0)) {
            launch_bf16_gemv_m(dA, dB, dC, M, N, K, alpha, 1, s_comp);
            return;
        }
        rocblas_chk(rocblas_gemm_ex(
            blas,
            rocblas_operation_transpose, rocblas_operation_none,
            N, M, K,
            &alpha,
            dB, rocblas_datatype_bf16_r, K,
            dA, rocblas_datatype_bf16_r, K,
            &beta,
            dC, rocblas_datatype_bf16_r, N,
            dC, rocblas_datatype_bf16_r, N,
            rocblas_datatype_f32_r,
            rocblas_gemm_algo_standard, 0, 0), "rocblas_gemm_ex_bf16");
    }

    void ensure_host_kv() {
        if (host_kv_allocated) return;
        const size_t per_layer = size_t(ModelConfig::kMaxPos) * size_t(ModelConfig::kHiddenSize);
        for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
            h_k_cache[l].resize(per_layer);
            h_v_cache[l].resize(per_layer);
        }
        host_kv_allocated = true;
    }

    void build_hlut4_bank() {
        if (hlut4_ready) return;
        auto t0 = std::chrono::steady_clock::now();
        double sqnr_sum = 0.0;
        int sqnr_cnt = 0;
        for (int l = 1; l < ModelConfig::kNumLayers; ++l) {
            hlut4_experts[l].resize(ModelConfig::kNumRoutedExperts);
            for (int e = 0; e < ModelConfig::kNumRoutedExperts; ++e) {
                const std::string pfx = "model.layers." + std::to_string(l) + ".mlp.experts." + std::to_string(e);
                const auto& tg = st.at(pfx + ".gate_proj.weight");
                const auto& tu = st.at(pfx + ".up_proj.weight");
                const auto& td = st.at(pfx + ".down_proj.weight");
                hlut4_experts[l][size_t(e)].gate = quantize_bf16_to_hlut4(tg.as_bf16(), ModelConfig::kMoeInter, ModelConfig::kHiddenSize);
                hlut4_experts[l][size_t(e)].up   = quantize_bf16_to_hlut4(tu.as_bf16(), ModelConfig::kMoeInter, ModelConfig::kHiddenSize);
                hlut4_experts[l][size_t(e)].down = quantize_bf16_to_hlut4(td.as_bf16(), ModelConfig::kHiddenSize, ModelConfig::kMoeInter);
                sqnr_sum += hlut4_experts[l][size_t(e)].gate.mean_sqnr_db +
                            hlut4_experts[l][size_t(e)].up.mean_sqnr_db +
                            hlut4_experts[l][size_t(e)].down.mean_sqnr_db;
                sqnr_cnt += 3;
            }
        }
        hlut4_mean_sqnr_db = sqnr_cnt ? (sqnr_sum / double(sqnr_cnt)) : 0.0;
        hlut4_ready = true;
        std::fprintf(stderr, "[usvg-mi50] Built WHT128-HLUT4 bank for 704 routed experts in %.1f ms (mean SQNR = %.2f dB)\n",
                     elapsed_ms(t0), hlut4_mean_sqnr_db);
    }

    // Host AVX2/OpenMP Flash-Decode for older KV prefix [0 .. host_len - 1] when seq_len > gpu_kv_cap
    void host_older_kv_attention(int layer_idx, const uint16_t* h_q_bf16, int M, int host_len,
                                 std::vector<float>& out_o, std::vector<float>& out_ml) {
        out_o.assign(size_t(M) * 10u * 128u, 0.0f);
        out_ml.assign(size_t(M) * 10u * 2u, 0.0f);
        if (host_len <= 0) return;

        const uint16_t* hk = h_k_cache[layer_idx].data();
        const uint16_t* hv = h_v_cache[layer_idx].data();
        constexpr float kScale = 0.08838834764831845f;

        #pragma omp parallel for collapse(2) schedule(static)
        for (int m = 0; m < M; ++m) {
            for (int h = 0; h < 10; ++h) {
                float qf[128];
                const uint16_t* qp = h_q_bf16 + (size_t(m) * 10u + size_t(h)) * 128u;
                for (int d = 0; d < 128; ++d) qf[d] = bf16_to_f32(qp[d]) * kScale;

                float m_val = -1e30f, l_val = 0.0f;
                float acc[128];
                std::memset(acc, 0, sizeof(acc));

                for (int kp = 0; kp < host_len; ++kp) {
                    const uint16_t* kptr = hk + (size_t(kp) * 10u + size_t(h)) * 128u;
                    float dot = 0.0f;
                    for (int d = 0; d < 128; ++d) dot += qf[d] * bf16_to_f32(kptr[d]);
                    const float m_new = std::max(m_val, dot);
                    const float alpha = std::exp(std::max(-80.0f, m_val - m_new));
                    const float p     = std::exp(std::max(-80.0f, dot - m_new));
                    l_val = l_val * alpha + p;
                    const uint16_t* vptr = hv + (size_t(kp) * 10u + size_t(h)) * 128u;
                    for (int d = 0; d < 128; ++d) acc[d] = acc[d] * alpha + p * bf16_to_f32(vptr[d]);
                    m_val = m_new;
                }
                const size_t hi = size_t(m) * 10u + size_t(h);
                std::memcpy(out_o.data() + hi * 128u, acc, 128u * sizeof(float));
                out_ml[hi * 2u + 0u] = m_val;
                out_ml[hi * 2u + 1u] = l_val;
            }
        }
    }

    // Run 1 decoder layer on d_h [M, 1280] BF16 in-place, updating KV cache at [pos_start .. pos_start + M - 1].
    void run_decoder_layer_gpu(int l, uint16_t* d_h, int M, int pos_start, bool update_kv) {
        // Carve decoder workspace out of d_act_arena (192 MiB — plenty for M <= 2048!)
        uint8_t* ptr = d_act_arena.u8();
        auto bump = [&](size_t nbytes) -> uint16_t* {
            const size_t aligned = (nbytes + 255u) & ~size_t(255u);
            uint16_t* out = reinterpret_cast<uint16_t*>(ptr);
            ptr += aligned;
            return out;
        };

        // Ensure d_h does not alias arena
        const size_t hid_bytes = size_t(M) * size_t(ModelConfig::kHiddenSize) * 2u;
        uint16_t* d_norm    = bump(hid_bytes);
        uint16_t* d_q       = bump(hid_bytes);
        uint16_t* d_k       = bump(hid_bytes);
        uint16_t* d_v       = bump(hid_bytes);
        uint16_t* d_attn_o  = bump(hid_bytes);
        uint16_t* d_proj_o  = bump(hid_bytes);

        const auto& L = layers[l];

        // 1. Input RMSNorm
        launch_rmsnorm_bf16(d_h, L.in_norm.bf16(), d_norm, M, ModelConfig::kHiddenSize, ModelConfig::kRmsNormEps, s_comp);

        // 2. QKV projections (100% resident in HBM2!)
        gemm_bf16_nt(d_norm, L.q_w.bf16(), d_q, M, ModelConfig::kHiddenSize, ModelConfig::kHiddenSize);
        gemm_bf16_nt(d_norm, L.k_w.bf16(), d_k, M, ModelConfig::kHiddenSize, ModelConfig::kHiddenSize);
        gemm_bf16_nt(d_norm, L.v_w.bf16(), d_v, M, ModelConfig::kHiddenSize, ModelConfig::kHiddenSize);

        // 3. NeoX half-split RoPE (0 hardware trig!)
        launch_rope_neox_bf16(d_q, d_k, d_cos_tab.f32(), d_sin_tab.f32(),
                              M, pos_start, ModelConfig::kNumHeads, ModelConfig::kHeadDim, s_comp);

        // 4. KV Cache update + Attention
        const int kv_len_total = pos_start + M;
        if (update_kv) {
            if (kv_len_total <= gpu_kv_cap) {
                launch_kv_scatter_bf16(d_k, d_v, d_k_cache[l].bf16(), d_v_cache[l].bf16(),
                                       M, pos_start, ModelConfig::kHiddenSize, s_comp);
                // Mirror to host backing store lazily if co-resident so overflow beyond gpu_kv_cap is seamless!
                if (info.co_resident_mode && host_kv_allocated) {
                    hip_chk(hipMemcpyAsync(h_k_cache[l].data() + size_t(pos_start) * ModelConfig::kHiddenSize,
                                           d_k, hid_bytes, hipMemcpyDeviceToHost, s_comp), "kv_mirror_k");
                    hip_chk(hipMemcpyAsync(h_v_cache[l].data() + size_t(pos_start) * ModelConfig::kHiddenSize,
                                           d_v, hid_bytes, hipMemcpyDeviceToHost, s_comp), "kv_mirror_v");
                }
            } else {
                // Co-resident overflow beyond gpu_kv_cap: keep full history in pinned DDR4 + hot suffix on GPU!
                if (!host_kv_allocated) {
                    ensure_host_kv();
                    // Copy existing [0..pos_start-1] from GPU KV to host once when crossing gpu_kv_cap
                    const int existing = std::min(pos_start, gpu_kv_cap);
                    if (existing > 0) {
                        for (int ly = 0; ly < ModelConfig::kNumLayers; ++ly) {
                            const size_t nb = size_t(existing) * ModelConfig::kHiddenSize * 2u;
                            hip_chk(hipMemcpy(h_k_cache[ly].data(), d_k_cache[ly].bf16(), nb, hipMemcpyDeviceToHost), "spill_k");
                            hip_chk(hipMemcpy(h_v_cache[ly].data(), d_v_cache[ly].bf16(), nb, hipMemcpyDeviceToHost), "spill_v");
                        }
                    }
                }
                hip_chk(hipStreamSynchronize(s_comp), "sync_kv_overflow");
                hip_chk(hipMemcpy(h_k_cache[l].data() + size_t(pos_start) * ModelConfig::kHiddenSize,
                                  d_k, hid_bytes, hipMemcpyDeviceToHost), "host_kv_k");
                hip_chk(hipMemcpy(h_v_cache[l].data() + size_t(pos_start) * ModelConfig::kHiddenSize,
                                  d_v, hid_bytes, hipMemcpyDeviceToHost), "host_kv_v");
            }
        }

        if (kv_len_total <= gpu_kv_cap) {
            if (M > kMaxDecodeM) {
                launch_mha_prefill_flash_bf16(d_q, d_k_cache[l].bf16(), d_v_cache[l].bf16(),
                                              d_attn_o, M, pos_start, kv_len_total, s_comp);
            } else {
                const int splits = std::max(1, std::min(kMaxSplitK, (kv_len_total + 127) / 128));
                launch_mha_decode_splitk_bf16(d_q, d_k_cache[l].bf16(), d_v_cache[l].bf16(),
                                              d_partial_o.f32(), d_partial_ml.f32(),
                                              M, pos_start, kv_len_total, splits, s_comp);
                launch_mha_splitk_reduce_bf16(d_partial_o.f32(), d_partial_ml.f32(),
                                              nullptr, nullptr, d_attn_o, M, splits, 0, s_comp);
            }
        } else {
            // Hybrid 32K co-resident attention: host 32C EPYC AVX2 Flash-Decode over [0..kv_len_total-1]
            // (exact causal per query m = 0..M-1) -> uploaded directly to d_attn_o
            hip_chk(hipStreamSynchronize(s_comp), "sync_q_host");
            std::vector<uint16_t> hq(size_t(M) * ModelConfig::kHiddenSize);
            hip_chk(hipMemcpy(hq.data(), d_q, hid_bytes, hipMemcpyDeviceToHost), "copy_q_host");
            std::vector<uint16_t> ho_bf16(size_t(M) * ModelConfig::kHiddenSize);
            const uint16_t* hk = h_k_cache[l].data();
            const uint16_t* hv = h_v_cache[l].data();
            constexpr float kScale = 0.08838834764831845f;
            #pragma omp parallel for collapse(2) schedule(static)
            for (int m = 0; m < M; ++m) {
                for (int h = 0; h < 10; ++h) {
                    const int max_k = pos_start + m + 1;
                    float qf[128];
                    const uint16_t* qp = hq.data() + (size_t(m) * 10u + size_t(h)) * 128u;
                    for (int d = 0; d < 128; ++d) qf[d] = bf16_to_f32(qp[d]) * kScale;
                    float m_val = -1e30f, l_val = 0.0f;
                    float acc[128];
                    std::memset(acc, 0, sizeof(acc));
                    for (int kp = 0; kp < max_k; ++kp) {
                        const uint16_t* kptr = hk + (size_t(kp) * 10u + size_t(h)) * 128u;
                        float dot = 0.0f;
                        for (int d = 0; d < 128; ++d) dot += qf[d] * bf16_to_f32(kptr[d]);
                        const float m_new = std::max(m_val, dot);
                        const float alpha = std::exp(std::max(-80.0f, m_val - m_new));
                        const float p     = std::exp(std::max(-80.0f, dot - m_new));
                        l_val = l_val * alpha + p;
                        const uint16_t* vptr = hv + (size_t(kp) * 10u + size_t(h)) * 128u;
                        for (int d = 0; d < 128; ++d) acc[d] = acc[d] * alpha + p * bf16_to_f32(vptr[d]);
                        m_val = m_new;
                    }
                    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
                    uint16_t* dp = ho_bf16.data() + (size_t(m) * 10u + size_t(h)) * 128u;
                    for (int d = 0; d < 128; ++d) dp[d] = f32_to_bf16_rne(acc[d] * inv_l);
                }
            }
            hip_chk(hipMemcpyAsync(d_attn_o, ho_bf16.data(), hid_bytes, hipMemcpyHostToDevice, s_comp), "upload_ho");
        }

        // 5. O projection + residual
        gemm_bf16_nt(d_attn_o, L.o_w.bf16(), d_proj_o, M, ModelConfig::kHiddenSize, ModelConfig::kHiddenSize);
        launch_add_bf16(d_h, d_proj_o, int64_t(M) * ModelConfig::kHiddenSize, s_comp);

        // 6. Post-attention RMSNorm
        launch_rmsnorm_bf16(d_h, L.post_norm.bf16(), d_norm, M, ModelConfig::kHiddenSize, ModelConfig::kRmsNormEps, s_comp);

        // 7. MLP: Layer 0 Dense SwiGLU (6848) vs Layers 1..11 Sparse MoE (64 routed top-6 + 2 fused shared)
        if (l == 0) {
            const int inter = ModelConfig::kDenseInter;
            uint16_t* d_gate = bump(size_t(M) * size_t(inter) * 2u);
            uint16_t* d_up   = bump(size_t(M) * size_t(inter) * 2u);

            if (L.shared_gate.ptr != nullptr) {
                gemm_bf16_nt(d_norm, L.shared_gate.bf16(), d_gate, M, inter, ModelConfig::kHiddenSize);
                gemm_bf16_nt(d_norm, L.shared_up.bf16(),   d_up,   M, inter, ModelConfig::kHiddenSize);
                launch_swiglu_bf16(d_gate, d_up, d_gate, int64_t(M) * inter, s_comp);
                gemm_bf16_nt(d_gate, L.shared_down.bf16(), d_proj_o, M, ModelConfig::kHiddenSize, inter);
            } else {
                // Stream L0 dense matrices (16.7 MiB each) via double-buffered stage slots
                const auto& tg = st.at("model.layers.0.mlp.gate_proj.weight");
                const auto& tu = st.at("model.layers.0.mlp.up_proj.weight");
                const auto& td = st.at("model.layers.0.mlp.down_proj.weight");
                stage_async(0, tg.data, tg.nbytes);
                stage_async(1, tu.data, tu.nbytes);
                wait_stage(0);
                gemm_bf16_nt(d_norm, d_stage[0].bf16(), d_gate, M, inter, ModelConfig::kHiddenSize);
                mark_stage_done(0);
                stage_async(0, td.data, td.nbytes);
                wait_stage(1);
                gemm_bf16_nt(d_norm, d_stage[1].bf16(), d_up, M, inter, ModelConfig::kHiddenSize);
                mark_stage_done(1);
                launch_swiglu_bf16(d_gate, d_up, d_gate, int64_t(M) * inter, s_comp);
                wait_stage(0);
                gemm_bf16_nt(d_gate, d_stage[0].bf16(), d_proj_o, M, ModelConfig::kHiddenSize, inter);
                mark_stage_done(0);
            }
            launch_add_bf16(d_h, d_proj_o, int64_t(M) * ModelConfig::kHiddenSize, s_comp);
            return;
        }

        // Layers 1..11: Sparse MoE
        // Step 7a: Router Top-6 (FP32 logits + FP32 softmax + greedy top-6)
        launch_moe_router_top6_f32(d_norm, L.router_w.bf16(), d_topk_ids.i32(), d_topk_w.f32(), M, s_comp);

        std::vector<int32_t> h_ids(size_t(M) * 6u);
        std::vector<float>   h_wts(size_t(M) * 6u);
        hip_chk(hipMemcpyAsync(h_ids.data(), d_topk_ids.i32(), h_ids.size() * sizeof(int32_t), hipMemcpyDeviceToHost, s_comp), "router_ids");
        hip_chk(hipMemcpyAsync(h_wts.data(), d_topk_w.f32(),   h_wts.size() * sizeof(float),  hipMemcpyDeviceToHost, s_comp), "router_wts");

        // Step 7b: Shared experts (pre-fused 1792 SwiGLU) -> d_proj_o (overlapped while router D2H finishes!)
        {
            const int si = ModelConfig::kSharedInter;
            uint16_t* d_sg = bump(size_t(M) * size_t(si) * 2u);
            uint16_t* d_su = bump(size_t(M) * size_t(si) * 2u);
            if (L.shared_gate.ptr != nullptr) {
                gemm_bf16_nt(d_norm, L.shared_gate.bf16(), d_sg, M, si, ModelConfig::kHiddenSize);
                gemm_bf16_nt(d_norm, L.shared_up.bf16(),   d_su, M, si, ModelConfig::kHiddenSize);
                launch_swiglu_bf16(d_sg, d_su, d_sg, int64_t(M) * si, s_comp);
                gemm_bf16_nt(d_sg, L.shared_down.bf16(), d_proj_o, M, ModelConfig::kHiddenSize, si);
            } else {
                const std::string spfx = "model.layers." + std::to_string(l) + ".mlp.shared_experts";
                const auto& tg = st.at(spfx + ".gate_proj.weight");
                const auto& tu = st.at(spfx + ".up_proj.weight");
                const auto& td = st.at(spfx + ".down_proj.weight");
                // Pack gate+up+down (3 x 4.375 MiB = 13.125 MiB) into 1 stage slot!
                const size_t total_sb = tg.nbytes + tu.nbytes + td.nbytes;
                hip_chk(hipEventSynchronize(ev_copy[0]), "sync_prev_s0");
                hip_chk(hipStreamWaitEvent(s_copy, ev_comp[0], 0), "wait_s0");
                uint8_t* hp = static_cast<uint8_t*>(h_pinned_w[0]);
                std::memcpy(hp, tg.data, tg.nbytes);
                std::memcpy(hp + tg.nbytes, tu.data, tu.nbytes);
                std::memcpy(hp + tg.nbytes + tu.nbytes, td.data, td.nbytes);
                hip_chk(hipMemcpyAsync(d_stage[0].ptr, hp, total_sb, hipMemcpyHostToDevice, s_copy), "shared_h2d");
                hip_chk(hipEventRecord(ev_copy[0], s_copy), "rec_shared");
                wait_stage(0);
                const uint16_t* dg = d_stage[0].bf16();
                const uint16_t* du = reinterpret_cast<const uint16_t*>(d_stage[0].u8() + tg.nbytes);
                const uint16_t* dd = reinterpret_cast<const uint16_t*>(d_stage[0].u8() + tg.nbytes + tu.nbytes);
                gemm_bf16_nt(d_norm, dg, d_sg, M, si, ModelConfig::kHiddenSize);
                gemm_bf16_nt(d_norm, du, d_su, M, si, ModelConfig::kHiddenSize);
                launch_swiglu_bf16(d_sg, d_su, d_sg, int64_t(M) * si, s_comp);
                gemm_bf16_nt(d_sg, dd, d_proj_o, M, ModelConfig::kHiddenSize, si);
                mark_stage_done(0);
            }
        }
        hip_chk(hipStreamSynchronize(s_comp), "sync_router_shared");

        // Step 7c: Group tokens by active expert ID (eliminates duplicate expert transfers across M tokens!)
        std::vector<std::pair<int, float>> expert_toks[ModelConfig::kNumRoutedExperts];
        std::vector<int> active_experts;
        active_experts.reserve(64);
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < ModelConfig::kTopK; ++k) {
                const int eid = h_ids[size_t(m) * 6u + size_t(k)];
                const float wt = h_wts[size_t(m) * 6u + size_t(k)];
                if (expert_toks[eid].empty()) active_experts.push_back(eid);
                expert_toks[eid].push_back({m, wt});
            }
        }

        // Buffers for grouped expert inputs/outputs inside remaining arena
        const int max_e_toks = M;
        const int ei = ModelConfig::kMoeInter;
        uint16_t* d_ex_in   = bump(size_t(max_e_toks) * ModelConfig::kHiddenSize * 2u);
        uint16_t* d_ex_rot  = bump(size_t(max_e_toks) * ModelConfig::kHiddenSize * 2u);
        uint16_t* d_ex_gate = bump(size_t(max_e_toks) * size_t(ei) * 2u);
        uint16_t* d_ex_up   = bump(size_t(max_e_toks) * size_t(ei) * 2u);
        uint16_t* d_ex_rot2 = bump(size_t(max_e_toks) * size_t(ei) * 2u);
        uint16_t* d_ex_out  = bump(size_t(max_e_toks) * ModelConfig::kHiddenSize * 2u);

        const bool use_hlut4 = (info.precision == PrecisionMode::kHlut4 && hlut4_ready && M <= kMaxDecodeM);

        // Pre-stage expert 0 into slot 0, then double-buffer remaining active experts!
        auto stage_expert = [&](int slot, int eid) -> std::tuple<size_t, size_t, size_t> {
            hip_chk(hipEventSynchronize(ev_copy[slot]), "sync_prev_ex_copy");
            hip_chk(hipStreamWaitEvent(s_copy, ev_comp[slot], 0), "wait_ex_comp");
            uint8_t* hp = static_cast<uint8_t*>(h_pinned_w[slot]);
            if (use_hlut4) {
                const auto& ex = hlut4_experts[l][size_t(eid)];
                const size_t bg = ex.gate.blocks.size() * sizeof(Hlut4Block128);
                const size_t bu = ex.up.blocks.size() * sizeof(Hlut4Block128);
                const size_t bd = ex.down.blocks.size() * sizeof(Hlut4Block128);
                std::memcpy(hp, ex.gate.blocks.data(), bg);
                std::memcpy(hp + bg, ex.up.blocks.data(), bu);
                std::memcpy(hp + bg + bu, ex.down.blocks.data(), bd);
                hip_chk(hipMemcpyAsync(d_stage[slot].ptr, hp, bg + bu + bd, hipMemcpyHostToDevice, s_copy), "ex_hlut4_h2d");
                hip_chk(hipEventRecord(ev_copy[slot], s_copy), "rec_ex_copy");
                return {bg, bu, bd};
            } else {
                const std::string epfx = "model.layers." + std::to_string(l) + ".mlp.experts." + std::to_string(eid);
                const auto& tg = st.at(epfx + ".gate_proj.weight");
                const auto& tu = st.at(epfx + ".up_proj.weight");
                const auto& td = st.at(epfx + ".down_proj.weight");
                std::memcpy(hp, tg.data, tg.nbytes);
                std::memcpy(hp + tg.nbytes, tu.data, tu.nbytes);
                std::memcpy(hp + tg.nbytes + tu.nbytes, td.data, td.nbytes);
                hip_chk(hipMemcpyAsync(d_stage[slot].ptr, hp, tg.nbytes + tu.nbytes + td.nbytes, hipMemcpyHostToDevice, s_copy), "ex_bf16_h2d");
                hip_chk(hipEventRecord(ev_copy[slot], s_copy), "rec_ex_copy");
                return {tg.nbytes, tu.nbytes, td.nbytes};
            }
        };

        std::tuple<size_t, size_t, size_t> cur_sz{0, 0, 0};
        if (!active_experts.empty()) {
            cur_sz = stage_expert(0, active_experts[0]);
        }

        for (size_t idx = 0; idx < active_experts.size(); ++idx) {
            const int slot = int(idx & 1u);
            const int next_slot = slot ^ 1;
            const int eid = active_experts[idx];
            std::tuple<size_t, size_t, size_t> nxt_sz{0, 0, 0};
            if (idx + 1 < active_experts.size()) {
                nxt_sz = stage_expert(next_slot, active_experts[idx + 1]);
            }

            const auto& tlist = expert_toks[eid];
            const int em = int(tlist.size());
            // Gather token activations for this expert
            const uint16_t* ex_in_ptr = nullptr;
            if (em == 1) {
                ex_in_ptr = d_norm + size_t(tlist[0].first) * ModelConfig::kHiddenSize;
            } else {
                for (int ti = 0; ti < em; ++ti) {
                    hip_chk(hipMemcpyAsync(d_ex_in + size_t(ti) * ModelConfig::kHiddenSize,
                                           d_norm + size_t(tlist[size_t(ti)].first) * ModelConfig::kHiddenSize,
                                           ModelConfig::kHiddenSize * 2u, hipMemcpyDeviceToDevice, s_comp), "ex_gather");
                }
                ex_in_ptr = d_ex_in;
            }

            wait_stage(slot);
            const size_t bg = std::get<0>(cur_sz);
            const size_t bu = std::get<1>(cur_sz);
            const uint8_t* base = d_stage[slot].u8();

            if (use_hlut4) {
                launch_wht128_bf16_to_f16(ex_in_ptr, d_ex_rot, em, ModelConfig::kHiddenSize, s_comp);
                launch_hlut4_gemv_fdot2(d_ex_rot, base,           d_ex_gate, em, ei, ModelConfig::kHiddenSize, 1.0f, 0, s_comp);
                launch_hlut4_gemv_fdot2(d_ex_rot, base + bg,      d_ex_up,   em, ei, ModelConfig::kHiddenSize, 1.0f, 0, s_comp);
                launch_swiglu_bf16(d_ex_gate, d_ex_up, d_ex_gate, int64_t(em) * ei, s_comp);
                launch_wht128_bf16_to_f16(d_ex_gate, d_ex_rot2, em, ei, s_comp);
                if (em == 1) {
                    launch_hlut4_gemv_fdot2(d_ex_rot2, base + bg + bu,
                                            d_proj_o + size_t(tlist[0].first) * ModelConfig::kHiddenSize,
                                            1, ModelConfig::kHiddenSize, ei, tlist[0].second, 1, s_comp);
                } else {
                    launch_hlut4_gemv_fdot2(d_ex_rot2, base + bg + bu, d_ex_out, em, ModelConfig::kHiddenSize, ei, 1.0f, 0, s_comp);
                    for (int ti = 0; ti < em; ++ti) {
                        launch_add_scaled_bf16(d_proj_o + size_t(tlist[size_t(ti)].first) * ModelConfig::kHiddenSize,
                                               d_ex_out + size_t(ti) * ModelConfig::kHiddenSize,
                                               tlist[size_t(ti)].second, ModelConfig::kHiddenSize, s_comp);
                    }
                }
            } else {
                const uint16_t* dg = reinterpret_cast<const uint16_t*>(base);
                const uint16_t* du = reinterpret_cast<const uint16_t*>(base + bg);
                const uint16_t* dd = reinterpret_cast<const uint16_t*>(base + bg + bu);
                gemm_bf16_nt(ex_in_ptr, dg, d_ex_gate, em, ei, ModelConfig::kHiddenSize);
                gemm_bf16_nt(ex_in_ptr, du, d_ex_up,   em, ei, ModelConfig::kHiddenSize);
                launch_swiglu_bf16(d_ex_gate, d_ex_up, d_ex_gate, int64_t(em) * ei, s_comp);
                if (em == 1) {
                    gemm_bf16_nt(d_ex_gate, dd, d_proj_o + size_t(tlist[0].first) * ModelConfig::kHiddenSize,
                                 1, ModelConfig::kHiddenSize, ei, tlist[0].second, 1.0f);
                } else {
                    gemm_bf16_nt(d_ex_gate, dd, d_ex_out, em, ModelConfig::kHiddenSize, ei);
                    for (int ti = 0; ti < em; ++ti) {
                        launch_add_scaled_bf16(d_proj_o + size_t(tlist[size_t(ti)].first) * ModelConfig::kHiddenSize,
                                               d_ex_out + size_t(ti) * ModelConfig::kHiddenSize,
                                               tlist[size_t(ti)].second, ModelConfig::kHiddenSize, s_comp);
                    }
                }
            }
            mark_stage_done(slot);
            cur_sz = nxt_sz;
        }

        // Residual add (shared + routed)
        launch_add_bf16(d_h, d_proj_o, int64_t(M) * ModelConfig::kHiddenSize, s_comp);
    }

    // Stream lm_head [129280, 1280] in 8 double-buffered chunks if unpinned, or 1 direct HBM2 GEMV if pinned!
    void compute_lm_head_gpu(const uint16_t* d_h_norm, int M) {
        if (d_lm_head.ptr != nullptr) {
            launch_bf16_gemv_to_f32(d_h_norm, d_lm_head.bf16(), d_logits_f32.f32(),
                                    M, ModelConfig::kVocabSize, ModelConfig::kHiddenSize, s_comp);
            return;
        }
        const auto& lm = st.at("lm_head.weight");
        constexpr int kChunks = 8;
        constexpr int kChunkRows = ModelConfig::kVocabSize / kChunks; // 16,160 exact!
        constexpr size_t kChunkBytes = size_t(kChunkRows) * ModelConfig::kHiddenSize * 2u; // 41,369,600 B (< 48 MiB)

        // Chunk 0 pre-stage
        stage_async(0, lm.data, kChunkBytes);

        // Temporary contiguous per-chunk output inside d_act_arena tail if M > 1
        float* d_chunk_out = reinterpret_cast<float*>(d_act_arena.u8() + (kActArenaBytes - size_t(kMaxDecodeM) * kChunkRows * 4u));

        for (int c = 0; c < kChunks; ++c) {
            const int slot = c & 1;
            const int next_slot = slot ^ 1;
            if (c + 1 < kChunks) {
                stage_async(next_slot, lm.data + size_t(c + 1) * kChunkBytes, kChunkBytes);
            }
            wait_stage(slot);
            if (M == 1) {
                launch_bf16_gemv_to_f32(d_h_norm, d_stage[slot].bf16(),
                                        d_logits_f32.f32() + size_t(c) * kChunkRows,
                                        1, kChunkRows, ModelConfig::kHiddenSize, s_comp);
            } else {
                launch_bf16_gemv_to_f32(d_h_norm, d_stage[slot].bf16(),
                                        d_chunk_out, M, kChunkRows, ModelConfig::kHiddenSize, s_comp);
                for (int m = 0; m < M; ++m) {
                    hip_chk(hipMemcpyAsync(d_logits_f32.f32() + size_t(m) * ModelConfig::kVocabSize + size_t(c) * kChunkRows,
                                           d_chunk_out + size_t(m) * kChunkRows,
                                           size_t(kChunkRows) * sizeof(float), hipMemcpyDeviceToDevice, s_comp), "lm_copy");
                }
            }
            mark_stage_done(slot);
        }
    }
};

UsvgMi50Runtime::UsvgMi50Runtime() : impl_(std::make_unique<Impl>()) {}
UsvgMi50Runtime::~UsvgMi50Runtime() = default;

void UsvgMi50Runtime::init(const std::string& weights_dir, PrecisionMode prec, const std::string& target_pci_bus) {
    impl_->info = Mi50Status{};
    impl_->info.precision = prec;

    // 1. Select explicit MI50 device by PCI bus ID (0000:05:00.0)
    int ndev = 0;
    hip_chk(hipGetDeviceCount(&ndev), "hipGetDeviceCount");
    if (ndev <= 0) throw std::runtime_error("No HIP devices visible");

    const std::string want = to_lower_str(target_pci_bus);
    int chosen = -1;
    for (int i = 0; i < ndev; ++i) {
        char bus[64] = {0};
        if (hipDeviceGetPCIBusId(bus, sizeof(bus), i) == hipSuccess) {
            if (to_lower_str(bus) == want) { chosen = i; break; }
        }
    }
    if (chosen < 0) {
        if (ndev == 1) chosen = 0;
        else throw std::runtime_error("Target MI50 PCI bus " + target_pci_bus + " not found among visible HIP devices");
    }

    hip_chk(hipSetDevice(chosen), "hipSetDevice");
    hipDeviceProp_t prop{};
    hip_chk(hipGetDeviceProperties(&prop, chosen), "hipGetDeviceProperties");
    char bus_str[64] = {0};
    hip_chk(hipDeviceGetPCIBusId(bus_str, sizeof(bus_str), chosen), "hipDeviceGetPCIBusId");

    size_t vfree = 0, vtot = 0;
    hip_chk(hipMemGetInfo(&vfree, &vtot), "hipMemGetInfo");

    impl_->info.hip_device_id = chosen;
    impl_->info.pci_bus_id = bus_str;
    impl_->info.device_name = prop.name;
    impl_->info.vram_total_bytes = vtot;
    impl_->info.vram_free_before_bytes = vfree;
    // Standalone only if >= 9.5 GiB free; otherwise strict co-resident <= 680 MiB cap!
    impl_->info.co_resident_mode = (vfree < (9500ULL * 1024ULL * 1024ULL));

    // 2. Open safetensors (/dev/shm/unlimited_svg_weights_ddr4 preferred) & tokenizer
    const std::string st_path = resolve_safetensors_path(weights_dir);
    impl_->st.open(st_path);
    impl_->tok.load(weights_dir + "/tokenizer.json");

    // 3. Create streams, events, rocBLAS handle
    hip_chk(hipStreamCreateWithFlags(&impl_->s_comp, hipStreamNonBlocking), "s_comp");
    hip_chk(hipStreamCreateWithFlags(&impl_->s_copy, hipStreamNonBlocking), "s_copy");
    for (int i = 0; i < 2; ++i) {
        hip_chk(hipEventCreateWithFlags(&impl_->ev_copy[i], hipEventDisableTiming), "ev_copy");
        hip_chk(hipEventCreateWithFlags(&impl_->ev_comp[i], hipEventDisableTiming), "ev_comp");
        hip_chk(hipEventRecord(impl_->ev_copy[i], impl_->s_copy), "init_ev_copy");
        hip_chk(hipEventRecord(impl_->ev_comp[i], impl_->s_comp), "init_ev_comp");
        hip_chk(hipHostMalloc(&impl_->h_pinned_w[i], Impl::kPinnedSlotBytes, hipHostMallocDefault), "hipHostMalloc");
    }
    rocblas_chk(rocblas_create_handle(&impl_->blas), "rocblas_create_handle");
    rocblas_chk(rocblas_set_stream(impl_->blas, impl_->s_comp), "rocblas_set_stream");

    // 4. Precompute exact FP64 -> FP32 NeoX RoPE cos/sin tables [32768, 64] (0 hw trig on gfx906!)
    {
        const int half = ModelConfig::kHeadDim / 2;
        std::vector<float> h_cos(size_t(ModelConfig::kMaxPos) * size_t(half));
        std::vector<float> h_sin(size_t(ModelConfig::kMaxPos) * size_t(half));
        std::vector<double> inv_freq(static_cast<size_t>(half));
        for (int d = 0; d < half; ++d) {
            inv_freq[size_t(d)] = 1.0 / std::pow(double(ModelConfig::kRopeTheta), double(2 * d) / double(ModelConfig::kHeadDim));
        }
        for (int pos = 0; pos < ModelConfig::kMaxPos; ++pos) {
            for (int d = 0; d < half; ++d) {
                const double ang = double(pos) * inv_freq[size_t(d)];
                h_cos[size_t(pos) * size_t(half) + size_t(d)] = float(std::cos(ang));
                h_sin[size_t(pos) * size_t(half) + size_t(d)] = float(std::sin(ang));
            }
        }
        const size_t tb = h_cos.size() * sizeof(float);
        impl_->track_alloc(impl_->d_cos_tab, tb);
        impl_->track_alloc(impl_->d_sin_tab, tb);
        hip_chk(hipMemcpy(impl_->d_cos_tab.ptr, h_cos.data(), tb, hipMemcpyHostToDevice), "cos_tab");
        hip_chk(hipMemcpy(impl_->d_sin_tab.ptr, h_sin.data(), tb, hipMemcpyHostToDevice), "sin_tab");
    }

    // 5. Upload 12L QKV/O + Norms + Routers (151.8 MiB total — always resident in HBM2!)
    impl_->upload_tensor_to_dev("model.norm.weight", impl_->d_final_norm);
    for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
        const std::string p = "model.layers." + std::to_string(l);
        auto& L = impl_->layers[l];
        impl_->upload_tensor_to_dev(p + ".input_layernorm.weight", L.in_norm);
        impl_->upload_tensor_to_dev(p + ".post_attention_layernorm.weight", L.post_norm);
        impl_->upload_tensor_to_dev(p + ".self_attn.q_proj.weight", L.q_w);
        impl_->upload_tensor_to_dev(p + ".self_attn.k_proj.weight", L.k_w);
        impl_->upload_tensor_to_dev(p + ".self_attn.v_proj.weight", L.v_w);
        impl_->upload_tensor_to_dev(p + ".self_attn.o_proj.weight", L.o_w);
        if (l >= 1) {
            impl_->upload_tensor_to_dev(p + ".mlp.gate.weight", L.router_w);
        }
        // In standalone mode (>= 9.5 GiB free), also pin L0 dense & all 11L shared experts in HBM2!
        if (!impl_->info.co_resident_mode) {
            if (l == 0) {
                impl_->upload_tensor_to_dev(p + ".mlp.gate_proj.weight", L.shared_gate);
                impl_->upload_tensor_to_dev(p + ".mlp.up_proj.weight",   L.shared_up);
                impl_->upload_tensor_to_dev(p + ".mlp.down_proj.weight", L.shared_down);
            } else {
                impl_->upload_tensor_to_dev(p + ".mlp.shared_experts.gate_proj.weight", L.shared_gate);
                impl_->upload_tensor_to_dev(p + ".mlp.shared_experts.up_proj.weight",   L.shared_up);
                impl_->upload_tensor_to_dev(p + ".mlp.shared_experts.down_proj.weight", L.shared_down);
            }
        }
    }

    // 6. Allocate shared activation arena (192 MiB) + double-buffered weight staging (2 x 48 MiB = 96 MiB)
    impl_->track_alloc(impl_->d_act_arena, Impl::kActArenaBytes);
    impl_->track_alloc(impl_->d_stage[0], Impl::kStageSlotBytes);
    impl_->track_alloc(impl_->d_stage[1], Impl::kStageSlotBytes);

    // 7. Allocate persistent small scratch buffers (~6 MiB)
    impl_->track_alloc(impl_->d_partial_o,  size_t(Impl::kMaxDecodeM) * 10u * Impl::kMaxSplitK * 128u * sizeof(float));
    impl_->track_alloc(impl_->d_partial_ml, size_t(Impl::kMaxDecodeM) * 10u * Impl::kMaxSplitK * 2u * sizeof(float));
    impl_->track_alloc(impl_->d_host_o,     size_t(Impl::kMaxDecodeM) * 10u * 128u * sizeof(float));
    impl_->track_alloc(impl_->d_host_ml,    size_t(Impl::kMaxDecodeM) * 10u * 2u * sizeof(float));
    impl_->track_alloc(impl_->d_topk_ids,   2048u * 6u * sizeof(int32_t));
    impl_->track_alloc(impl_->d_topk_w,     2048u * 6u * sizeof(float));
    impl_->track_alloc(impl_->d_logits_f32, size_t(Impl::kMaxDecodeM) * ModelConfig::kVocabSize * sizeof(float));
    impl_->track_alloc(impl_->d_argmax_i32, size_t(Impl::kMaxDecodeM) * sizeof(int32_t));

    // 8. Allocate GPU KV Cache within safe VRAM budget!
    // Co-resident budget target: <= 680 MiB total (~463 MiB allocated so far -> 192 MiB for 3,200 tokens GPU KV -> ~655 MiB total, leaving ~548 MiB free on 05:00.0!)
    // Standalone: full 32,768 tokens GPU KV!
    if (impl_->info.co_resident_mode) {
        size_t cur_free = 0, cur_tot = 0;
        hip_chk(hipMemGetInfo(&cur_free, &cur_tot), "hipMemGetInfo_kv");
        // Keep >= 480 MiB untouched safety headroom for live :8052 + desktop!
        const size_t avail_for_kv = (cur_free > 500ULL * 1024ULL * 1024ULL) ? (cur_free - 500ULL * 1024ULL * 1024ULL) : (128ULL * 1024ULL * 1024ULL);
        const size_t kv_cap_bytes = std::min<size_t>(avail_for_kv, 210u * 1024u * 1024u);
        // 61,440 B / token across 12 layers
        impl_->gpu_kv_cap = std::max(2048, int((kv_cap_bytes / 61440u) & ~size_t(63u)));
    } else {
        impl_->gpu_kv_cap = ModelConfig::kMaxPos;
    }
    impl_->info.gpu_kv_cap = impl_->gpu_kv_cap;
    const size_t kv_per_layer_bytes = size_t(impl_->gpu_kv_cap) * ModelConfig::kHiddenSize * 2u;
    for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
        impl_->track_alloc(impl_->d_k_cache[l], kv_per_layer_bytes);
        impl_->track_alloc(impl_->d_v_cache[l], kv_per_layer_bytes);
    }

    // 8b. Opportunistically pin L0 Dense + 11L Shared Experts (194.5 MiB) and lm_head (315.6 MiB)
    //     when co-resident ONLY if >= 450 MiB untouched free VRAM remains on 0000:05:00.0!
    {
        size_t cur_free = 0, cur_tot = 0;
        hip_chk(hipMemGetInfo(&cur_free, &cur_tot), "hipMemGetInfo_opt_pin");
        const size_t guard_bytes = 450u * 1024u * 1024u;
        const size_t spine_mlp_bytes = 196u * 1024u * 1024u;
        if (impl_->info.co_resident_mode && cur_free >= guard_bytes + spine_mlp_bytes) {
            for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
                const std::string p = "model.layers." + std::to_string(l);
                auto& L = impl_->layers[l];
                if (l == 0) {
                    impl_->upload_tensor_to_dev(p + ".mlp.gate_proj.weight", L.shared_gate);
                    impl_->upload_tensor_to_dev(p + ".mlp.up_proj.weight",   L.shared_up);
                    impl_->upload_tensor_to_dev(p + ".mlp.down_proj.weight", L.shared_down);
                } else {
                    impl_->upload_tensor_to_dev(p + ".mlp.shared_experts.gate_proj.weight", L.shared_gate);
                    impl_->upload_tensor_to_dev(p + ".mlp.shared_experts.up_proj.weight",   L.shared_up);
                    impl_->upload_tensor_to_dev(p + ".mlp.shared_experts.down_proj.weight", L.shared_down);
                }
            }
            hip_chk(hipMemGetInfo(&cur_free, &cur_tot), "hipMemGetInfo_opt_lm");
        }
        const size_t lm_bytes = impl_->st.at("lm_head.weight").nbytes;
        if (!impl_->info.co_resident_mode || cur_free >= guard_bytes + lm_bytes) {
            impl_->upload_tensor_to_dev("lm_head.weight", impl_->d_lm_head);
        }
    }

    // 9. Precompute interpolated SAM & CLIP positional embeddings on CPU (once at init, ~20 ms)
    {
        const auto& sam_pos = impl_->st.at("model.sam_model.pos_embed");
        impl_->h_sam_pos_128 = interpolate_pos_embed_bicubic_bf16(
            sam_pos.as_bf16(), ModelConfig::kSamBaseGrid, ModelConfig::kSamGrid, ModelConfig::kSamDim);

        const auto& clip_pos = impl_->st.at("model.vision_model.embeddings.position_embedding.weight");
        const uint16_t* cp = clip_pos.as_bf16();
        auto clip_grid_32 = interpolate_pos_embed_bicubic_bf16(
            cp + ModelConfig::kClipDim, ModelConfig::kClipBaseGrid, ModelConfig::kClipGrid, ModelConfig::kClipDim);
        impl_->h_clip_pos_1025.resize(size_t(ModelConfig::kClipSeqLen) * ModelConfig::kClipDim);
        std::memcpy(impl_->h_clip_pos_1025.data(), cp, ModelConfig::kClipDim * 2u);
        std::memcpy(impl_->h_clip_pos_1025.data() + ModelConfig::kClipDim, clip_grid_32.data(), clip_grid_32.size() * 2u);

        for (int b = 0; b < ModelConfig::kSamDepth; ++b) {
            const std::string p = "model.sam_model.blocks." + std::to_string(b) + ".attn.";
            const auto& rh = impl_->st.at(p + "rel_pos_h");
            const auto& rw = impl_->st.at(p + "rel_pos_w");
            const int dst_len = ModelConfig::is_sam_global_layer(b) ? (2 * ModelConfig::kSamGrid - 1) : (2 * ModelConfig::kSamWindowSize - 1);
            impl_->h_sam_rel_h[b] = interpolate_rel_pos_linear_f32(rh.as_bf16(), int(rh.shape[0]), dst_len, ModelConfig::kSamHeadDim);
            impl_->h_sam_rel_w[b] = interpolate_rel_pos_linear_f32(rw.as_bf16(), int(rw.shape[0]), dst_len, ModelConfig::kSamHeadDim);
        }
    }

    if (prec == PrecisionMode::kHlut4) {
        impl_->build_hlut4_bank();
    }

    size_t vfree_after = 0;
    hip_chk(hipMemGetInfo(&vfree_after, &vtot), "hipMemGetInfo_after");
    std::fprintf(stderr, "[usvg-mi50] Ready on HIP[%d] %s (%s): allocated %.1f MiB HBM2 (free before=%.1f MiB, after=%.1f MiB, mode=%s, gpu_kv_cap=%d, prec=%s)\n",
                 impl_->info.hip_device_id, impl_->info.pci_bus_id.c_str(), impl_->info.device_name.c_str(),
                 double(impl_->info.vram_allocated_bytes) / (1024.0 * 1024.0),
                 double(impl_->info.vram_free_before_bytes) / (1024.0 * 1024.0),
                 double(vfree_after) / (1024.0 * 1024.0),
                 impl_->info.co_resident_mode ? "co-resident" : "standalone",
                 impl_->gpu_kv_cap,
                 (prec == PrecisionMode::kHlut4) ? "WHT128-HLUT4" : "BF16");
}

void UsvgMi50Runtime::set_precision(PrecisionMode prec) {
    impl_->info.precision = prec;
    if (prec == PrecisionMode::kHlut4) impl_->build_hlut4_bank();
}

PrecisionMode UsvgMi50Runtime::precision() const noexcept { return impl_->info.precision; }
const Mi50Status& UsvgMi50Runtime::status() const noexcept { return impl_->info; }
const UsvgTokenizer& UsvgMi50Runtime::tokenizer() const noexcept { return impl_->tok; }
const SafeTensorsFile& UsvgMi50Runtime::weights() const noexcept { return impl_->st; }
void UsvgMi50Runtime::reset_kv() noexcept { impl_->cur_seq_len = 0; }
int UsvgMi50Runtime::seq_len() const noexcept { return impl_->cur_seq_len; }
void UsvgMi50Runtime::truncate_kv(int new_seq_len) noexcept {
    if (new_seq_len >= 0 && new_seq_len <= impl_->cur_seq_len) impl_->cur_seq_len = new_seq_len;
}

// ============================================================================
// DeepEncoder GPU Forward: [3, 2048, 2048] CHW BF16 -> [1057, 1280] BF16
// ============================================================================
std::vector<uint16_t> UsvgMi50Runtime::encode_vision_chw(const std::vector<uint16_t>& chw_bf16,
                                                         double* vision_ms_out) {
    auto t0 = std::chrono::steady_clock::now();
    if (chw_bf16.size() != size_t(3) * ModelConfig::kImageSize * ModelConfig::kImageSize) {
        throw std::runtime_error("encode_vision_chw: bad input size");
    }

    // Helper to copy a safetensors tensor directly into d_stage[0] offset and return typed pointer
    auto stage_load = [&](size_t& off, const std::string& name) -> uint16_t* {
        const auto& tv = impl_->st.at(name);
        off = (off + 255u) & ~size_t(255u);
        if (off + tv.nbytes > Impl::kStageSlotBytes) {
            throw std::runtime_error("vision stage_load overflow on " + name);
        }
        uint16_t* dp = reinterpret_cast<uint16_t*>(impl_->d_stage[0].u8() + off);
        hip_chk(hipMemcpyAsync(dp, tv.data, tv.nbytes, hipMemcpyHostToDevice, impl_->s_comp), name.c_str());
        off += tv.nbytes;
        return dp;
    };

    // Layout inside 192 MiB d_act_arena for SAM ViT-B:
    //   d_x       [16384, 768] BF16 = 24 MiB  (offset 0)
    //   d_tmp1    [19600, 768] BF16 = 28.7 MiB (offset 24 MiB) (holds img_chw 24 MiB initially, then normed/windowed)
    //   d_qkv     [19600, 2304] BF16 = 86.1 MiB (offset 56 MiB) (reused for im2col 72 MiB & MLP chunks!)
    //   d_tmp2    [19600, 768] BF16 = 28.7 MiB (offset 144 MiB) (reused for attn_out / mlp_out)
    //   Total peak = 173 MiB <= 192 MiB!
    uint8_t* arena = impl_->d_act_arena.u8();
    uint16_t* d_x    = reinterpret_cast<uint16_t*>(arena + 0);
    uint16_t* d_tmp1 = reinterpret_cast<uint16_t*>(arena + 24u * 1024u * 1024u);
    uint16_t* d_qkv  = reinterpret_cast<uint16_t*>(arena + 56u * 1024u * 1024u);
    uint16_t* d_tmp2 = reinterpret_cast<uint16_t*>(arena + 144u * 1024u * 1024u);

    // 1. PatchEmbed (24 MiB input image in d_tmp1 -> [128, 128, 768] in d_x) + pos_embed
    {
        hip_chk(hipMemcpyAsync(d_tmp1, chw_bf16.data(), chw_bf16.size() * 2u, hipMemcpyHostToDevice, impl_->s_comp), "img_h2d");
        size_t off = 0;
        uint16_t* pw = stage_load(off, "model.sam_model.patch_embed.proj.weight");
        uint16_t* pb = stage_load(off, "model.sam_model.patch_embed.proj.bias");
        launch_patch_embed_16x16_bf16(d_tmp1, pw, pb, d_x, impl_->s_comp);

        // Add interpolated pos_embed [128*128*768] (24 MiB -> copy to d_tmp1)
        hip_chk(hipMemcpyAsync(d_tmp1, impl_->h_sam_pos_128.data(), impl_->h_sam_pos_128.size() * 2u, hipMemcpyHostToDevice, impl_->s_comp), "sam_pos");
        launch_add_bf16(d_x, d_tmp1, int64_t(16384) * 768, impl_->s_comp);
    }

    // 2. SAM ViT-B 12 blocks (windowed 14x14 on {0,1,3,4,6,7,9,10}, global 128x128 on {2,5,8,11})
    for (int b = 0; b < ModelConfig::kSamDepth; ++b) {
        const std::string p = "model.sam_model.blocks." + std::to_string(b);
        size_t off = 0;
        uint16_t* n1w   = stage_load(off, p + ".norm1.weight");
        uint16_t* n1b   = stage_load(off, p + ".norm1.bias");
        uint16_t* qkvw  = stage_load(off, p + ".attn.qkv.weight");
        uint16_t* qkvb  = stage_load(off, p + ".attn.qkv.bias");
        uint16_t* projw = stage_load(off, p + ".attn.proj.weight");
        uint16_t* projb = stage_load(off, p + ".attn.proj.bias");
        uint16_t* n2w   = stage_load(off, p + ".norm2.weight");
        uint16_t* n2b   = stage_load(off, p + ".norm2.bias");
        uint16_t* l1w   = stage_load(off, p + ".mlp.lin1.weight");
        uint16_t* l1b   = stage_load(off, p + ".mlp.lin1.bias");
        uint16_t* l2w   = stage_load(off, p + ".mlp.lin2.weight");
        uint16_t* l2b   = stage_load(off, p + ".mlp.lin2.bias");

        // Upload FP32 rel_pos_h & rel_pos_w into d_stage[1]
        float* d_rh = impl_->d_stage[1].f32();
        float* d_rw = d_rh + impl_->h_sam_rel_h[b].size();
        hip_chk(hipMemcpyAsync(d_rh, impl_->h_sam_rel_h[b].data(), impl_->h_sam_rel_h[b].size() * 4u, hipMemcpyHostToDevice, impl_->s_comp), "rel_h");
        hip_chk(hipMemcpyAsync(d_rw, impl_->h_sam_rel_w[b].data(), impl_->h_sam_rel_w[b].size() * 4u, hipMemcpyHostToDevice, impl_->s_comp), "rel_w");

        // norm1(x) -> d_tmp2
        launch_layernorm_bf16(d_x, n1w, n1b, d_tmp2, 16384, 768, ModelConfig::kSamNormEps, impl_->s_comp);

        if (!ModelConfig::is_sam_global_layer(b)) {
            // Window partition [128,128,768] -> [100, 196, 768] in d_tmp1
            launch_window_partition_14_bf16(d_tmp2, d_tmp1, 128, 128, 768, impl_->s_comp);
            // QKV [19600, 2304]
            impl_->gemm_bf16_nt(d_tmp1, qkvw, d_qkv, 19600, 2304, 768);
            launch_add_bias_bf16(d_qkv, qkvb, 19600, 2304, impl_->s_comp);
            // Windowed FlashAttention with online rel_h + rel_w -> d_tmp2 [19600, 768]
            launch_sam_flash_attn_relpos_bf16(d_qkv, d_rh, d_rw, d_tmp2, 100, 14, 14, impl_->s_comp);
            // proj -> d_tmp1 [19600, 768]
            impl_->gemm_bf16_nt(d_tmp2, projw, d_tmp1, 19600, 768, 768);
            launch_add_bias_bf16(d_tmp1, projb, 19600, 768, impl_->s_comp);
            // Window unpartition + residual add into d_x
            launch_window_unpartition_add_bf16(d_tmp1, d_x, 128, 128, 768, impl_->s_comp);
        } else {
            // Global 128x128 = 16384 tokens
            impl_->gemm_bf16_nt(d_tmp2, qkvw, d_qkv, 16384, 2304, 768);
            launch_add_bias_bf16(d_qkv, qkvb, 16384, 2304, impl_->s_comp);
            launch_sam_flash_attn_relpos_bf16(d_qkv, d_rh, d_rw, d_tmp1, 1, 128, 128, impl_->s_comp);
            impl_->gemm_bf16_nt(d_tmp1, projw, d_tmp2, 16384, 768, 768);
            launch_add_bias_bf16(d_tmp2, projb, 16384, 768, impl_->s_comp);
            launch_add_bf16(d_x, d_tmp2, int64_t(16384) * 768, impl_->s_comp);
        }

        // norm2(x) -> d_tmp1 [16384, 768], MLP chunked by 4096 rows so intermediate [4096, 3072] = 24 MiB fits in d_qkv!
        launch_layernorm_bf16(d_x, n2w, n2b, d_tmp1, 16384, 768, ModelConfig::kSamNormEps, impl_->s_comp);
        for (int r0 = 0; r0 < 16384; r0 += 4096) {
            impl_->gemm_bf16_nt(d_tmp1 + size_t(r0) * 768u, l1w, d_qkv, 4096, 3072, 768);
            launch_add_bias_bf16(d_qkv, l1b, 4096, 3072, impl_->s_comp);
            launch_gelu_exact_bf16(d_qkv, int64_t(4096) * 3072, impl_->s_comp);
            impl_->gemm_bf16_nt(d_qkv, l2w, d_tmp2 + size_t(r0) * 768u, 4096, 768, 3072);
            launch_add_bias_bf16(d_tmp2 + size_t(r0) * 768u, l2b, 4096, 768, impl_->s_comp);
        }
        launch_add_bf16(d_x, d_tmp2, int64_t(16384) * 768, impl_->s_comp);
    }

    // 3. SAM Neck + 16x Conv2d Downsampler -> global_features_1 [1024, 32, 32] (2 MiB) stored at d_sam_out!
    uint16_t* d_sam_out = reinterpret_cast<uint16_t*>(arena + 180u * 1024u * 1024u); // last 12 MiB of arena!
    {
        size_t off = 0;
        uint16_t* n0w  = stage_load(off, "model.sam_model.neck.0.weight"); // [256, 768, 1, 1]
        uint16_t* n1w  = stage_load(off, "model.sam_model.neck.1.weight");
        uint16_t* n1b  = stage_load(off, "model.sam_model.neck.1.bias");
        uint16_t* n2w  = stage_load(off, "model.sam_model.neck.2.weight"); // [256, 256, 3, 3]
        uint16_t* n3w  = stage_load(off, "model.sam_model.neck.3.weight");
        uint16_t* n3b  = stage_load(off, "model.sam_model.neck.3.bias");
        uint16_t* net2 = stage_load(off, "model.sam_model.net_2.weight");  // [512, 256, 3, 3]
        uint16_t* net3 = stage_load(off, "model.sam_model.net_3.weight");  // [1024, 512, 3, 3]

        // neck.0 (1x1 conv): d_x [16384, 768] * n0w [256, 768]^T -> d_tmp1 [16384, 256], transpose -> d_tmp2 [256, 16384]
        impl_->gemm_bf16_nt(d_x, n0w, d_tmp1, 16384, 256, 768);
        launch_transpose_2d_bf16(d_tmp1, d_tmp2, 16384, 256, impl_->s_comp);
        // neck.1: LayerNorm2d(256)
        launch_layernorm2d_chw_bf16(d_tmp2, n1w, n1b, 256, 128, 128, ModelConfig::kSamNormEps, impl_->s_comp);
        // neck.2 (3x3 s=1 p=1): im2col [16384, 2304] in d_qkv -> GEMM -> d_tmp1 [16384, 256] -> transpose -> d_tmp2 [256, 128, 128]
        launch_im2col_3x3_bf16(d_tmp2, d_qkv, 256, 128, 128, 1, impl_->s_comp);
        impl_->gemm_bf16_nt(d_qkv, n2w, d_tmp1, 16384, 256, 256 * 9);
        launch_transpose_2d_bf16(d_tmp1, d_tmp2, 16384, 256, impl_->s_comp);
        // neck.3: LayerNorm2d(256)
        launch_layernorm2d_chw_bf16(d_tmp2, n3w, n3b, 256, 128, 128, ModelConfig::kSamNormEps, impl_->s_comp);
        // net_2 (3x3 s=2 p=1): [256, 128, 128] -> im2col [4096, 2304] -> GEMM -> [4096, 512] -> transpose -> [512, 64, 64]
        launch_im2col_3x3_bf16(d_tmp2, d_qkv, 256, 128, 128, 2, impl_->s_comp);
        impl_->gemm_bf16_nt(d_qkv, net2, d_tmp1, 4096, 512, 256 * 9);
        launch_transpose_2d_bf16(d_tmp1, d_tmp2, 4096, 512, impl_->s_comp);
        // net_3 (3x3 s=2 p=1): [512, 64, 64] -> im2col [1024, 4608] -> GEMM -> [1024, 1024] -> transpose -> d_sam_out [1024, 32, 32]
        launch_im2col_3x3_bf16(d_tmp2, d_qkv, 512, 64, 64, 2, impl_->s_comp);
        impl_->gemm_bf16_nt(d_qkv, net3, d_tmp1, 1024, 1024, 512 * 9);
        launch_transpose_2d_bf16(d_tmp1, d_sam_out, 1024, 1024, impl_->s_comp);
    }

    // 4. CLIP-L/14 (24 blocks, S = 1025, D = 1024, FFN = 4096, quick_gelu)
    // d_clip [1025, 1024] at arena offset 0 (2.1 MiB)
    uint16_t* d_clip = d_x;
    {
        size_t off = 0;
        uint16_t* cls_w  = stage_load(off, "model.vision_model.embeddings.class_embedding");
        uint16_t* pre_w  = stage_load(off, "model.vision_model.pre_layrnorm.weight");
        uint16_t* pre_b  = stage_load(off, "model.vision_model.pre_layrnorm.bias");
        uint16_t* d_cpos = impl_->d_stage[1].bf16();
        hip_chk(hipMemcpyAsync(d_cpos, impl_->h_clip_pos_1025.data(), impl_->h_clip_pos_1025.size() * 2u, hipMemcpyHostToDevice, impl_->s_comp), "clip_pos");

        launch_clip_prep_tokens_bf16(d_sam_out, cls_w, d_cpos, d_tmp1, impl_->s_comp);
        launch_layernorm_bf16(d_tmp1, pre_w, pre_b, d_clip, ModelConfig::kClipSeqLen, ModelConfig::kClipDim, ModelConfig::kClipNormEps, impl_->s_comp);
    }

    for (int l = 0; l < ModelConfig::kClipDepth; ++l) {
        const std::string p = "model.vision_model.transformer.layers." + std::to_string(l);
        size_t off = 0;
        uint16_t* ln1w = stage_load(off, p + ".layer_norm1.weight");
        uint16_t* ln1b = stage_load(off, p + ".layer_norm1.bias");
        uint16_t* qkvw = stage_load(off, p + ".self_attn.qkv_proj.weight");
        uint16_t* qkvb = stage_load(off, p + ".self_attn.qkv_proj.bias");
        uint16_t* outw = stage_load(off, p + ".self_attn.out_proj.weight");
        uint16_t* outb = stage_load(off, p + ".self_attn.out_proj.bias");
        uint16_t* ln2w = stage_load(off, p + ".layer_norm2.weight");
        uint16_t* ln2b = stage_load(off, p + ".layer_norm2.bias");
        uint16_t* fc1w = stage_load(off, p + ".mlp.fc1.weight");
        uint16_t* fc1b = stage_load(off, p + ".mlp.fc1.bias");
        uint16_t* fc2w = stage_load(off, p + ".mlp.fc2.weight");
        uint16_t* fc2b = stage_load(off, p + ".mlp.fc2.bias");

        constexpr int S = ModelConfig::kClipSeqLen; // 1025
        launch_layernorm_bf16(d_clip, ln1w, ln1b, d_tmp1, S, 1024, ModelConfig::kClipNormEps, impl_->s_comp);
        impl_->gemm_bf16_nt(d_tmp1, qkvw, d_qkv, S, 3072, 1024);
        launch_add_bias_bf16(d_qkv, qkvb, S, 3072, impl_->s_comp);
        launch_clip_flash_attn_bf16(d_qkv, d_tmp2, S, impl_->s_comp);
        impl_->gemm_bf16_nt(d_tmp2, outw, d_tmp1, S, 1024, 1024);
        launch_add_bias_bf16(d_tmp1, outb, S, 1024, impl_->s_comp);
        launch_add_bf16(d_clip, d_tmp1, int64_t(S) * 1024, impl_->s_comp);

        launch_layernorm_bf16(d_clip, ln2w, ln2b, d_tmp1, S, 1024, ModelConfig::kClipNormEps, impl_->s_comp);
        impl_->gemm_bf16_nt(d_tmp1, fc1w, d_qkv, S, 4096, 1024);
        launch_add_bias_bf16(d_qkv, fc1b, S, 4096, impl_->s_comp);
        launch_quick_gelu_bf16(d_qkv, int64_t(S) * 4096, impl_->s_comp);
        impl_->gemm_bf16_nt(d_qkv, fc2w, d_tmp2, S, 1024, 4096);
        launch_add_bias_bf16(d_tmp2, fc2b, S, 1024, impl_->s_comp);
        launch_add_bf16(d_clip, d_tmp2, int64_t(S) * 1024, impl_->s_comp);
    }

    // 5. Concat [CLIP[1..1024], SAM_hwc] -> [1024, 2048] -> MlpProjector -> Frame 1057 x 1280!
    std::vector<uint16_t> out_1057(size_t(ModelConfig::kImageTokens) * ModelConfig::kHiddenSize);
    {
        size_t off = 0;
        uint16_t* prw = stage_load(off, "model.projector.layers.weight");
        uint16_t* prb = stage_load(off, "model.projector.layers.bias");
        uint16_t* nl  = stage_load(off, "model.image_newline");
        uint16_t* sep = stage_load(off, "model.view_seperator");

        launch_concat_clip_sam_bf16(d_clip, d_sam_out, d_qkv, impl_->s_comp);
        impl_->gemm_bf16_nt(d_qkv, prw, d_tmp1, 1024, ModelConfig::kHiddenSize, ModelConfig::kProjectorIn);
        launch_add_bias_bf16(d_tmp1, prb, 1024, ModelConfig::kHiddenSize, impl_->s_comp);
        launch_frame_vision_1057_bf16(d_tmp1, nl, sep, d_tmp2, impl_->s_comp);

        hip_chk(hipMemcpyAsync(out_1057.data(), d_tmp2, out_1057.size() * 2u, hipMemcpyDeviceToHost, impl_->s_comp), "vis_d2h");
        hip_chk(hipStreamSynchronize(impl_->s_comp), "vis_sync");
    }

    if (vision_ms_out) *vision_ms_out = elapsed_ms(t0);
    return out_1057;
}

std::vector<uint16_t> UsvgMi50Runtime::encode_vision_image(const RgbImage& raw_img,
                                                           double* preprocess_ms_out,
                                                           double* vision_ms_out) {
    auto tp0 = std::chrono::steady_clock::now();
    const RgbImage canvas = preprocess_to_canvas(raw_img, ModelConfig::kImageSize, 127u);
    const auto chw = normalize_chw_bf16(canvas);
    if (preprocess_ms_out) *preprocess_ms_out = elapsed_ms(tp0);
    return encode_vision_chw(chw, vision_ms_out);
}

// ============================================================================
// Decoder Prefill & Batched M=1..8 Decode
// ============================================================================
std::vector<float> UsvgMi50Runtime::prefill(const PromptEncoding& penc,
                                            const std::vector<uint16_t>& vision_1057,
                                            double* prefill_ms_out) {
    auto t0 = std::chrono::steady_clock::now();
    reset_kv();
    const int M = int(penc.input_ids.size());
    if (M <= 0 || M > 2048) throw std::runtime_error("prefill: bad prompt length " + std::to_string(M));

    // Build spliced host input embeddings [M, 1280] BF16
    const auto& emb = impl_->st.at("model.embed_tokens.weight");
    const uint16_t* emb_ptr = emb.as_bf16();
    std::vector<uint16_t> h_in(size_t(M) * ModelConfig::kHiddenSize);
    int vis_idx = 0;
    for (int i = 0; i < M; ++i) {
        if (penc.image_mask[size_t(i)]) {
            if (vis_idx >= ModelConfig::kImageTokens) throw std::runtime_error("prefill: vision count overflow");
            std::memcpy(h_in.data() + size_t(i) * ModelConfig::kHiddenSize,
                        vision_1057.data() + size_t(vis_idx++) * ModelConfig::kHiddenSize,
                        ModelConfig::kHiddenSize * 2u);
        } else {
            const int32_t tid = std::max(0, std::min(ModelConfig::kVocabSize - 1, penc.input_ids[size_t(i)]));
            std::memcpy(h_in.data() + size_t(i) * ModelConfig::kHiddenSize,
                        emb_ptr + size_t(tid) * ModelConfig::kHiddenSize,
                        ModelConfig::kHiddenSize * 2u);
        }
    }

    // Put d_h at the tail of d_act_arena (offset 184 MiB -> 8 MiB reserved for [<=2048, 1280] BF16)
    uint16_t* d_h = reinterpret_cast<uint16_t*>(impl_->d_act_arena.u8() + 184u * 1024u * 1024u);
    hip_chk(hipMemcpyAsync(d_h, h_in.data(), h_in.size() * 2u, hipMemcpyHostToDevice, impl_->s_comp), "prefill_in");

    for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
        impl_->run_decoder_layer_gpu(l, d_h, M, 0, true);
    }
    impl_->cur_seq_len = M;

    // Final RMSNorm + lm_head on ONLY the last prompt token!
    uint16_t* d_last_norm = impl_->d_act_arena.bf16();
    launch_rmsnorm_bf16(d_h + size_t(M - 1) * ModelConfig::kHiddenSize,
                        impl_->d_final_norm.bf16(), d_last_norm, 1, ModelConfig::kHiddenSize,
                        ModelConfig::kRmsNormEps, impl_->s_comp);
    impl_->compute_lm_head_gpu(d_last_norm, 1);

    std::vector<float> logits(ModelConfig::kVocabSize);
    hip_chk(hipMemcpyAsync(logits.data(), impl_->d_logits_f32.f32(),
                           ModelConfig::kVocabSize * sizeof(float), hipMemcpyDeviceToHost, impl_->s_comp), "prefill_logits");
    hip_chk(hipStreamSynchronize(impl_->s_comp), "prefill_sync");

    if (prefill_ms_out) *prefill_ms_out = elapsed_ms(t0);
    return logits;
}

void UsvgMi50Runtime::decode_batch(const int32_t* token_ids, int M,
                                   std::vector<int32_t>& argmax_ids,
                                   std::vector<float>* logits_out) {
    if (M <= 0 || M > Impl::kMaxDecodeM) throw std::runtime_error("decode_batch: M must be in 1..8");
    if (impl_->cur_seq_len + M > ModelConfig::kMaxPos) throw std::runtime_error("decode_batch: KV exceeds 32768");

    const auto& emb = impl_->st.at("model.embed_tokens.weight");
    const uint16_t* emb_ptr = emb.as_bf16();
    std::vector<uint16_t> h_in(size_t(M) * ModelConfig::kHiddenSize);
    for (int m = 0; m < M; ++m) {
        const int32_t tid = std::max(0, std::min(ModelConfig::kVocabSize - 1, token_ids[m]));
        std::memcpy(h_in.data() + size_t(m) * ModelConfig::kHiddenSize,
                    emb_ptr + size_t(tid) * ModelConfig::kHiddenSize,
                    ModelConfig::kHiddenSize * 2u);
    }

    uint16_t* d_h = reinterpret_cast<uint16_t*>(impl_->d_act_arena.u8() + 184u * 1024u * 1024u);
    hip_chk(hipMemcpyAsync(d_h, h_in.data(), h_in.size() * 2u, hipMemcpyHostToDevice, impl_->s_comp), "dec_in");

    const int pos_start = impl_->cur_seq_len;
    for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
        impl_->run_decoder_layer_gpu(l, d_h, M, pos_start, true);
    }
    impl_->cur_seq_len = pos_start + M;

    uint16_t* d_last_norm = impl_->d_act_arena.bf16();
    launch_rmsnorm_bf16(d_h, impl_->d_final_norm.bf16(), d_last_norm, M, ModelConfig::kHiddenSize,
                        ModelConfig::kRmsNormEps, impl_->s_comp);
    impl_->compute_lm_head_gpu(d_last_norm, M);
    launch_argmax_f32(impl_->d_logits_f32.f32(), impl_->d_argmax_i32.i32(), M, ModelConfig::kVocabSize, impl_->s_comp);

    argmax_ids.resize(size_t(M));
    hip_chk(hipMemcpyAsync(argmax_ids.data(), impl_->d_argmax_i32.i32(), size_t(M) * sizeof(int32_t), hipMemcpyDeviceToHost, impl_->s_comp), "argmax_d2h");
    if (logits_out != nullptr) {
        logits_out->resize(size_t(M) * ModelConfig::kVocabSize);
        hip_chk(hipMemcpyAsync(logits_out->data(), impl_->d_logits_f32.f32(), logits_out->size() * sizeof(float), hipMemcpyDeviceToHost, impl_->s_comp), "logits_d2h");
    }
    hip_chk(hipStreamSynchronize(impl_->s_comp), "decode_sync");
}

// ============================================================================
// Sampling & End-to-End Image -> SVG Generation (M=1 & Lossless M=8 Speculative)
// ============================================================================
namespace {

inline int32_t sample_token(const float* logits, int vocab, float temperature, float top_p,
                            float rep_penalty, const std::vector<int32_t>& recent, std::mt19937_64& rng) {
    if (temperature <= 1e-5f) {
        int32_t best_i = 0;
        float best_v = logits[0];
        for (int i = 1; i < vocab; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best_i = i; }
        }
        return best_i;
    }
    std::vector<float> sc(logits, logits + vocab);
    if (rep_penalty > 1.0f && !recent.empty()) {
        const size_t win = std::min<size_t>(recent.size(), 128u);
        for (size_t i = recent.size() - win; i < recent.size(); ++i) {
            const int32_t t = recent[i];
            if (t >= 0 && t < vocab) sc[size_t(t)] = (sc[size_t(t)] > 0.0f) ? (sc[size_t(t)] / rep_penalty) : (sc[size_t(t)] * rep_penalty);
        }
    }
    const float inv_t = 1.0f / temperature;
    float mx = -1e30f;
    for (int i = 0; i < vocab; ++i) { sc[size_t(i)] *= inv_t; mx = std::max(mx, sc[size_t(i)]); }
    // Collect top-64 candidates for fast exact nucleus sampling
    std::vector<std::pair<float, int32_t>> top;
    top.reserve(64);
    for (int i = 0; i < vocab; ++i) {
        const float p = std::exp(std::max(-80.0f, sc[size_t(i)] - mx));
        if (top.size() < 64) {
            top.push_back({p, i});
            if (top.size() == 64) std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        } else if (p > top.back().first) {
            top.back() = {p, i};
            for (int k = 62; k >= 0 && top[size_t(k)].first < top[size_t(k + 1)].first; --k) std::swap(top[size_t(k)], top[size_t(k + 1)]);
        }
    }
    std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    float sum = 0.0f;
    for (const auto& kv : top) sum += kv.first;
    float cum = 0.0f;
    size_t cut = top.size();
    for (size_t i = 0; i < top.size(); ++i) {
        cum += top[i].first / sum;
        if (cum >= top_p) { cut = i + 1; break; }
    }
    float csum = 0.0f;
    for (size_t i = 0; i < cut; ++i) csum += top[i].first;
    std::uniform_real_distribution<float> uni(0.0f, csum);
    float r = uni(rng);
    for (size_t i = 0; i < cut; ++i) {
        r -= top[i].first;
        if (r <= 0.0f) return top[i].second;
    }
    return top[0].second;
}

} // namespace

GenResult UsvgMi50Runtime::generate_svg(const RgbImage& raw_img,
                                        const GenOptions& opts,
                                        const std::function<void(const std::string&)>& on_piece) {
    GenResult res;
    res.backend_tag = (impl_->info.precision == PrecisionMode::kHlut4) ? "mi50-hlut4" : "mi50-bf16";

    const auto vis_1057 = encode_vision_image(raw_img, &res.preprocess_ms, &res.vision_ms);
    const auto penc = impl_->tok.build_svg_prompt(opts.prompt, ModelConfig::kClipGrid);
    res.prompt_tokens = int(penc.input_ids.size());

    const auto first_logits = prefill(penc, vis_1057, &res.prefill_ms);
    std::mt19937_64 rng(opts.seed);

    SvgSpecDrafter drafter;
    const bool use_spec = opts.enable_spec_m8 && (opts.temperature <= 1e-5f);
    if (use_spec) drafter.init_grammar(impl_->tok);

    int32_t cur_tok = sample_token(first_logits.data(), ModelConfig::kVocabSize,
                                   opts.temperature, opts.top_p, opts.repetition_penalty, res.generated_ids, rng);

    auto t_dec0 = std::chrono::steady_clock::now();
    std::vector<int32_t> argmax_buf;
    std::vector<float> logits_buf;

    auto emit_tok = [&](int32_t tid) -> bool {
        if (impl_->tok.is_eos(tid)) return true;
        res.generated_ids.push_back(tid);
        if (use_spec) drafter.observe(tid);
        const std::string piece = impl_->tok.decode_token(tid, true);
        res.raw_text += piece;
        if (on_piece && !piece.empty()) on_piece(piece);
        if (opts.stop_on_close_svg && res.raw_text.size() >= 6u &&
            res.raw_text.rfind("</svg>") != std::string::npos) {
            return true;
        }
        return false;
    };

    if (emit_tok(cur_tok)) {
        res.decode_ms = elapsed_ms(t_dec0);
        res.generated_tokens = int(res.generated_ids.size());
        res.decode_tok_s = (res.decode_ms > 0.0) ? (1000.0 * res.generated_tokens / res.decode_ms) : 0.0;
        res.svg_text = extract_svg_fragment(res.raw_text);
        res.svg_stats = validate_svg(res.raw_text);
        return res;
    }

    int32_t pending = cur_tok;
    while (int(res.generated_ids.size()) < opts.max_new_tokens &&
           impl_->cur_seq_len + 1 < ModelConfig::kMaxPos) {
        if (use_spec) {
            const int rem = std::min(opts.max_new_tokens - int(res.generated_ids.size()) - 1,
                                     ModelConfig::kMaxPos - impl_->cur_seq_len - 2);
            const int max_k = std::max(0, std::min(SvgSpecDrafter::kMaxDraft, rem));
            auto draft = drafter.propose(max_k);
            int32_t batch[Impl::kMaxDecodeM];
            batch[0] = pending;
            const int K = int(draft.size());
            for (int i = 0; i < K; ++i) batch[i + 1] = draft[size_t(i)];
            const int M = 1 + K;
            const int kv_before = impl_->cur_seq_len;

            decode_batch(batch, M, argmax_buf, nullptr);

            // Lossless greedy verification: accept longest prefix where argmax[i] == draft[i], plus 1 bonus token!
            int accepted = 0;
            bool stopped = false;
            for (int i = 0; i < K; ++i) {
                if (argmax_buf[size_t(i)] == draft[size_t(i)]) {
                    ++accepted;
                    if (emit_tok(draft[size_t(i)])) { stopped = true; break; }
                } else {
                    break;
                }
            }
            drafter.record_verify(K, accepted);
            // Roll back KV to kv_before + 1 + accepted (so the bonus token `next_tok` is fed next step!)
            truncate_kv(kv_before + 1 + accepted);
            if (stopped) break;

            const int32_t bonus_tok = argmax_buf[size_t(accepted)];
            if (emit_tok(bonus_tok)) break;
            pending = bonus_tok;
        } else {
            decode_batch(&pending, 1, argmax_buf, (opts.temperature > 1e-5f) ? &logits_buf : nullptr);
            const int32_t next_tok = (opts.temperature > 1e-5f)
                ? sample_token(logits_buf.data(), ModelConfig::kVocabSize, opts.temperature, opts.top_p,
                               opts.repetition_penalty, res.generated_ids, rng)
                : argmax_buf[0];
            if (emit_tok(next_tok)) break;
            pending = next_tok;
        }
    }

    res.decode_ms = elapsed_ms(t_dec0);
    res.generated_tokens = int(res.generated_ids.size());
    res.decode_tok_s = (res.decode_ms > 0.0) ? (1000.0 * res.generated_tokens / res.decode_ms) : 0.0;
    res.spec_stats = drafter.stats();
    res.svg_text = extract_svg_fragment(res.raw_text);
    res.svg_stats = validate_svg(res.raw_text);
    return res;
}

// ============================================================================
// Gate-0 Unit Parity Hooks & CPU FP32 Ground-Truth References (Suites 03 & 04)
// ============================================================================
std::vector<float> UsvgMi50Runtime::debug_run_decoder_layer(int layer_idx,
                                                            const std::vector<uint16_t>& h_in_bf16,
                                                            int M, int pos_start) {
    uint16_t* d_h = reinterpret_cast<uint16_t*>(impl_->d_act_arena.u8() + 184u * 1024u * 1024u);
    hip_chk(hipMemcpyAsync(d_h, h_in_bf16.data(), h_in_bf16.size() * 2u, hipMemcpyHostToDevice, impl_->s_comp), "dbg_in");
    impl_->run_decoder_layer_gpu(layer_idx, d_h, M, pos_start, true);
    std::vector<uint16_t> h_out(h_in_bf16.size());
    hip_chk(hipMemcpyAsync(h_out.data(), d_h, h_out.size() * 2u, hipMemcpyDeviceToHost, impl_->s_comp), "dbg_out");
    hip_chk(hipStreamSynchronize(impl_->s_comp), "dbg_sync");
    std::vector<float> f(h_out.size());
    for (size_t i = 0; i < h_out.size(); ++i) f[i] = bf16_to_f32(h_out[i]);
    return f;
}

std::vector<float> UsvgMi50Runtime::cpu_ref_decoder_layer(int l,
                                                          const std::vector<uint16_t>& h_in_bf16,
                                                          int M, int pos_start,
                                                          const std::vector<float>& k_hist_f32,
                                                          const std::vector<float>& v_hist_f32) const {
    const int D = ModelConfig::kHiddenSize;
    std::vector<float> h(size_t(M) * size_t(D));
    for (size_t i = 0; i < h.size(); ++i) h[i] = bf16_to_f32(h_in_bf16[i]);

    auto rmsnorm = [&](const std::vector<float>& x, const std::string& wname) {
        const uint16_t* w = impl_->st.at(wname).as_bf16();
        std::vector<float> y(x.size());
        for (int m = 0; m < M; ++m) {
            double ss = 0.0;
            for (int d = 0; d < D; ++d) { const double v = x[size_t(m) * D + d]; ss += v * v; }
            const float inv = 1.0f / std::sqrt(float(ss / D) + ModelConfig::kRmsNormEps);
            for (int d = 0; d < D; ++d) y[size_t(m) * D + d] = bf16_to_f32(w[d]) * (x[size_t(m) * D + d] * inv);
        }
        return y;
    };
    auto linear = [&](const std::vector<float>& x, int rows_x, const std::string& wname, int N, int K) {
        const uint16_t* w = impl_->st.at(wname).as_bf16();
        std::vector<float> y(size_t(rows_x) * size_t(N), 0.0f);
        #pragma omp parallel for collapse(2) schedule(static)
        for (int m = 0; m < rows_x; ++m) {
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                const uint16_t* wr = w + size_t(n) * size_t(K);
                const float* xr = x.data() + size_t(m) * size_t(K);
                for (int k = 0; k < K; ++k) acc += double(xr[k]) * double(bf16_to_f32(wr[k]));
                y[size_t(m) * size_t(N) + size_t(n)] = float(acc);
            }
        }
        return y;
    };

    const std::string p = "model.layers." + std::to_string(l);
    auto xn = rmsnorm(h, p + ".input_layernorm.weight");
    auto q = linear(xn, M, p + ".self_attn.q_proj.weight", D, D);
    auto k = linear(xn, M, p + ".self_attn.k_proj.weight", D, D);
    auto v = linear(xn, M, p + ".self_attn.v_proj.weight", D, D);

    // NeoX RoPE
    const int half = ModelConfig::kHeadDim / 2;
    for (int m = 0; m < M; ++m) {
        const int pos = pos_start + m;
        for (int hd = 0; hd < ModelConfig::kNumHeads; ++hd) {
            const size_t base = (size_t(m) * ModelConfig::kNumHeads + size_t(hd)) * ModelConfig::kHeadDim;
            for (int d = 0; d < half; ++d) {
                const double inv_f = 1.0 / std::pow(double(ModelConfig::kRopeTheta), double(2 * d) / double(ModelConfig::kHeadDim));
                const float cs = float(std::cos(double(pos) * inv_f));
                const float sn = float(std::sin(double(pos) * inv_f));
                const float q0 = q[base + d], q1 = q[base + d + half];
                q[base + d] = q0 * cs - q1 * sn; q[base + d + half] = q1 * cs + q0 * sn;
                const float k0 = k[base + d], k1 = k[base + d + half];
                k[base + d] = k0 * cs - k1 * sn; k[base + d + half] = k1 * cs + k0 * sn;
            }
        }
    }

    // Build full KV history [0..pos_start+M-1]
    const int kv_len = pos_start + M;
    std::vector<float> k_all(size_t(kv_len) * D, 0.0f);
    std::vector<float> v_all(size_t(kv_len) * D, 0.0f);
    if (pos_start > 0 && int(k_hist_f32.size()) >= pos_start * D) {
        std::memcpy(k_all.data(), k_hist_f32.data(), size_t(pos_start) * D * sizeof(float));
        std::memcpy(v_all.data(), v_hist_f32.data(), size_t(pos_start) * D * sizeof(float));
    }
    std::memcpy(k_all.data() + size_t(pos_start) * D, k.data(), k.size() * sizeof(float));
    std::memcpy(v_all.data() + size_t(pos_start) * D, v.data(), v.size() * sizeof(float));

    // Causal MHA
    std::vector<float> ao(size_t(M) * D, 0.0f);
    const float sc = 1.0f / std::sqrt(float(ModelConfig::kHeadDim));
    for (int m = 0; m < M; ++m) {
        const int max_k = pos_start + m + 1;
        for (int hd = 0; hd < ModelConfig::kNumHeads; ++hd) {
            std::vector<float> scores(static_cast<size_t>(max_k));
            float mx = -1e30f;
            const float* qp = q.data() + (size_t(m) * 10u + size_t(hd)) * 128u;
            for (int kp = 0; kp < max_k; ++kp) {
                const float* kptr = k_all.data() + (size_t(kp) * 10u + size_t(hd)) * 128u;
                double dot = 0.0;
                for (int d = 0; d < 128; ++d) dot += double(qp[d]) * double(kptr[d]);
                scores[size_t(kp)] = float(dot) * sc;
                mx = std::max(mx, scores[size_t(kp)]);
            }
            double sm = 0.0;
            for (int kp = 0; kp < max_k; ++kp) { scores[size_t(kp)] = std::exp(scores[size_t(kp)] - mx); sm += scores[size_t(kp)]; }
            float* op = ao.data() + (size_t(m) * 10u + size_t(hd)) * 128u;
            for (int kp = 0; kp < max_k; ++kp) {
                const float w = float(scores[size_t(kp)] / sm);
                const float* vp = v_all.data() + (size_t(kp) * 10u + size_t(hd)) * 128u;
                for (int d = 0; d < 128; ++d) op[d] += w * vp[d];
            }
        }
    }

    auto op = linear(ao, M, p + ".self_attn.o_proj.weight", D, D);
    for (size_t i = 0; i < h.size(); ++i) h[i] += op[i];
    auto xn2 = rmsnorm(h, p + ".post_attention_layernorm.weight");

    auto swiglu_mlp = [&](const std::vector<float>& x, int rows_x, const std::string& mpfx, int inter) {
        auto g = linear(x, rows_x, mpfx + ".gate_proj.weight", inter, D);
        auto u = linear(x, rows_x, mpfx + ".up_proj.weight",   inter, D);
        for (size_t i = 0; i < g.size(); ++i) g[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
        return linear(g, rows_x, mpfx + ".down_proj.weight", D, inter);
    };

    if (l == 0) {
        auto mo = swiglu_mlp(xn2, M, p + ".mlp", ModelConfig::kDenseInter);
        for (size_t i = 0; i < h.size(); ++i) h[i] += mo[i];
        return h;
    }

    // Shared + Top-6/64 Routed MoE
    auto mo = swiglu_mlp(xn2, M, p + ".mlp.shared_experts", ModelConfig::kSharedInter);
    auto rlogits = linear(xn2, M, p + ".mlp.gate.weight", ModelConfig::kNumRoutedExperts, D);
    for (int m = 0; m < M; ++m) {
        float probs[64];
        float mx = -1e30f;
        for (int e = 0; e < 64; ++e) mx = std::max(mx, rlogits[size_t(m) * 64u + size_t(e)]);
        double sm = 0.0;
        for (int e = 0; e < 64; ++e) { probs[e] = std::exp(rlogits[size_t(m) * 64u + size_t(e)] - mx); sm += probs[e]; }
        for (int e = 0; e < 64; ++e) probs[e] = float(probs[e] / sm);

        std::vector<float> xm(xn2.begin() + m * D, xn2.begin() + (m + 1) * D);
        for (int k_idx = 0; k_idx < ModelConfig::kTopK; ++k_idx) {
            int bi = 0; float bv = -1.0f;
            for (int e = 0; e < 64; ++e) if (probs[e] > bv) { bv = probs[e]; bi = e; }
            probs[bi] = -2.0f;
            auto eo = swiglu_mlp(xm, 1, p + ".mlp.experts." + std::to_string(bi), ModelConfig::kMoeInter);
            for (int d = 0; d < D; ++d) mo[size_t(m) * D + size_t(d)] += bv * eo[size_t(d)];
        }
    }
    for (size_t i = 0; i < h.size(); ++i) h[i] += mo[i];
    return h;
}

std::vector<float> UsvgMi50Runtime::cpu_ref_sam_patch_pos(const std::vector<uint16_t>& chw_bf16, int num_patches_check) const {
    const uint16_t* w = impl_->st.at("model.sam_model.patch_embed.proj.weight").as_bf16();
    const uint16_t* b = impl_->st.at("model.sam_model.patch_embed.proj.bias").as_bf16();
    std::vector<float> out(size_t(num_patches_check) * 768u);
    #pragma omp parallel for schedule(static)
    for (int p = 0; p < num_patches_check; ++p) {
        const int py = p / 128;
        const int px = p % 128;
        float patch[768];
        for (int c = 0; c < 3; ++c) {
            for (int dy = 0; dy < 16; ++dy) {
                for (int dx = 0; dx < 16; ++dx) {
                    patch[(c * 16 + dy) * 16 + dx] = bf16_to_f32(
                        chw_bf16[(size_t(c) * 2048u + size_t(py * 16 + dy)) * 2048u + size_t(px * 16 + dx)]);
                }
            }
        }
        for (int oc = 0; oc < 768; ++oc) {
            double acc = bf16_to_f32(b[oc]);
            const uint16_t* wr = w + size_t(oc) * 768u;
            for (int i = 0; i < 768; ++i) acc += double(patch[i]) * double(bf16_to_f32(wr[i]));
            out[size_t(p) * 768u + size_t(oc)] = float(acc) + bf16_to_f32(impl_->h_sam_pos_128[size_t(p) * 768u + size_t(oc)]);
        }
    }
    return out;
}

std::vector<float> UsvgMi50Runtime::debug_run_sam_patch_pos(const std::vector<uint16_t>& chw_bf16, int num_patches_check) {
    uint8_t* arena = impl_->d_act_arena.u8();
    uint16_t* d_x    = reinterpret_cast<uint16_t*>(arena + 0);
    uint16_t* d_tmp1 = reinterpret_cast<uint16_t*>(arena + 24u * 1024u * 1024u);
    hip_chk(hipMemcpyAsync(d_tmp1, chw_bf16.data(), chw_bf16.size() * 2u, hipMemcpyHostToDevice, impl_->s_comp), "dbg_img");
    const auto& tw = impl_->st.at("model.sam_model.patch_embed.proj.weight");
    const auto& tb = impl_->st.at("model.sam_model.patch_embed.proj.bias");
    uint16_t* dp_w = impl_->d_stage[0].bf16();
    uint16_t* dp_b = reinterpret_cast<uint16_t*>(impl_->d_stage[0].u8() + ((tw.nbytes + 255u) & ~size_t(255u)));
    hip_chk(hipMemcpyAsync(dp_w, tw.data, tw.nbytes, hipMemcpyHostToDevice, impl_->s_comp), "dbg_pw");
    hip_chk(hipMemcpyAsync(dp_b, tb.data, tb.nbytes, hipMemcpyHostToDevice, impl_->s_comp), "dbg_pb");
    launch_patch_embed_16x16_bf16(d_tmp1, dp_w, dp_b, d_x, impl_->s_comp);
    hip_chk(hipMemcpyAsync(d_tmp1, impl_->h_sam_pos_128.data(), impl_->h_sam_pos_128.size() * 2u, hipMemcpyHostToDevice, impl_->s_comp), "dbg_pos");
    launch_add_bf16(d_x, d_tmp1, int64_t(16384) * 768, impl_->s_comp);
    std::vector<uint16_t> h(size_t(num_patches_check) * 768u);
    hip_chk(hipMemcpyAsync(h.data(), d_x, h.size() * 2u, hipMemcpyDeviceToHost, impl_->s_comp), "dbg_out");
    hip_chk(hipStreamSynchronize(impl_->s_comp), "dbg_sync");
    std::vector<float> f(h.size());
    for (size_t i = 0; i < h.size(); ++i) f[i] = bf16_to_f32(h[i]);
    return f;
}

std::vector<float> UsvgMi50Runtime::cpu_ref_projector_1057(const std::vector<uint16_t>& clip_1025_bf16,
                                                           const std::vector<uint16_t>& sam_chw_bf16) const {
    const uint16_t* prw = impl_->st.at("model.projector.layers.weight").as_bf16();
    const uint16_t* prb = impl_->st.at("model.projector.layers.bias").as_bf16();
    const uint16_t* nl  = impl_->st.at("model.image_newline").as_bf16();
    const uint16_t* sep = impl_->st.at("model.view_seperator").as_bf16();
    std::vector<float> proj(1024u * 1280u);
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < 1024; ++t) {
        float x[2048];
        for (int d = 0; d < 1024; ++d) {
            x[d]        = bf16_to_f32(clip_1025_bf16[size_t(t + 1) * 1024u + size_t(d)]);
            x[1024 + d] = bf16_to_f32(sam_chw_bf16[size_t(d) * 1024u + size_t(t)]);
        }
        for (int o = 0; o < 1280; ++o) {
            double acc = bf16_to_f32(prb[o]);
            const uint16_t* wr = prw + size_t(o) * 2048u;
            for (int k = 0; k < 2048; ++k) acc += double(x[k]) * double(bf16_to_f32(wr[k]));
            proj[size_t(t) * 1280u + size_t(o)] = float(acc);
        }
    }
    std::vector<float> out(1057u * 1280u);
    for (int r = 0; r < 32; ++r) {
        for (int c = 0; c < 32; ++c) {
            std::memcpy(out.data() + (size_t(r) * 33u + size_t(c)) * 1280u,
                        proj.data() + (size_t(r) * 32u + size_t(c)) * 1280u, 1280u * sizeof(float));
        }
        for (int d = 0; d < 1280; ++d) out[(size_t(r) * 33u + 32u) * 1280u + size_t(d)] = bf16_to_f32(nl[d]);
    }
    for (int d = 0; d < 1280; ++d) out[1056u * 1280u + size_t(d)] = bf16_to_f32(sep[d]);
    return out;
}

std::vector<float> UsvgMi50Runtime::debug_run_projector_1057(const std::vector<uint16_t>& clip_1025_bf16,
                                                             const std::vector<uint16_t>& sam_chw_bf16) {
    uint8_t* arena = impl_->d_act_arena.u8();
    uint16_t* d_clip = reinterpret_cast<uint16_t*>(arena);
    uint16_t* d_sam  = reinterpret_cast<uint16_t*>(arena + 4u * 1024u * 1024u);
    uint16_t* d_cat  = reinterpret_cast<uint16_t*>(arena + 8u * 1024u * 1024u);
    uint16_t* d_pr   = reinterpret_cast<uint16_t*>(arena + 16u * 1024u * 1024u);
    uint16_t* d_out  = reinterpret_cast<uint16_t*>(arena + 24u * 1024u * 1024u);
    hip_chk(hipMemcpyAsync(d_clip, clip_1025_bf16.data(), clip_1025_bf16.size() * 2u, hipMemcpyHostToDevice, impl_->s_comp), "d_clip");
    hip_chk(hipMemcpyAsync(d_sam,  sam_chw_bf16.data(),   sam_chw_bf16.size() * 2u,   hipMemcpyHostToDevice, impl_->s_comp), "d_sam");

    size_t off = 0;
    auto sload = [&](const std::string& name) -> uint16_t* {
        const auto& tv = impl_->st.at(name);
        off = (off + 255u) & ~size_t(255u);
        uint16_t* dp = reinterpret_cast<uint16_t*>(impl_->d_stage[0].u8() + off);
        hip_chk(hipMemcpyAsync(dp, tv.data, tv.nbytes, hipMemcpyHostToDevice, impl_->s_comp), name.c_str());
        off += tv.nbytes;
        return dp;
    };
    uint16_t* prw = sload("model.projector.layers.weight");
    uint16_t* prb = sload("model.projector.layers.bias");
    uint16_t* nl  = sload("model.image_newline");
    uint16_t* sep = sload("model.view_seperator");

    launch_concat_clip_sam_bf16(d_clip, d_sam, d_cat, impl_->s_comp);
    impl_->gemm_bf16_nt(d_cat, prw, d_pr, 1024, 1280, 2048);
    launch_add_bias_bf16(d_pr, prb, 1024, 1280, impl_->s_comp);
    launch_frame_vision_1057_bf16(d_pr, nl, sep, d_out, impl_->s_comp);

    std::vector<uint16_t> h(1057u * 1280u);
    hip_chk(hipMemcpyAsync(h.data(), d_out, h.size() * 2u, hipMemcpyDeviceToHost, impl_->s_comp), "dbg_pr_out");
    hip_chk(hipStreamSynchronize(impl_->s_comp), "dbg_pr_sync");
    std::vector<float> f(h.size());
    for (size_t i = 0; i < h.size(); ++i) f[i] = bf16_to_f32(h[i]);
    return f;
}

} // namespace mi50
} // namespace usvg
