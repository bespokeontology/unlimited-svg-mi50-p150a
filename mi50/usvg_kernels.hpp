// SPDX-License-Identifier: Apache-2.0
// Zero-scratch gfx906 (AMD Instinct MI50) HIP kernel declarations for baidu/Unlimited-SVG
// DeepEncoder (SAM ViT-B + 16x Conv2d + CLIP-L/14 + MlpProjector) & 12L Non-MLA MHA + MoE Decoder.
#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

namespace usvg {
namespace mi50 {

// ---- Vision (DeepEncoder) Kernels ----
void launch_patch_embed_16x16_bf16(const uint16_t* img_chw, const uint16_t* w, const uint16_t* b,
                                   uint16_t* out_hwc, hipStream_t stream);

void launch_add_bf16(uint16_t* y, const uint16_t* a, int64_t n, hipStream_t stream);
void launch_add_bias_bf16(uint16_t* y, const uint16_t* b, int rows, int cols, hipStream_t stream);

void launch_layernorm_bf16(const uint16_t* x, const uint16_t* w, const uint16_t* b,
                           uint16_t* out, int rows, int dim, float eps, hipStream_t stream);

void launch_layernorm2d_chw_bf16(uint16_t* x_chw, const uint16_t* w, const uint16_t* b,
                                 int C, int H, int W, float eps, hipStream_t stream);

void launch_window_partition_14_bf16(const uint16_t* in_hwc, uint16_t* out_win,
                                     int H, int W, int C, hipStream_t stream);

void launch_window_unpartition_add_bf16(const uint16_t* win_in, uint16_t* residual_hwc,
                                        int H, int W, int C, hipStream_t stream);

void launch_gelu_exact_bf16(uint16_t* x, int64_t n, hipStream_t stream);
void launch_quick_gelu_bf16(uint16_t* x, int64_t n, hipStream_t stream);

// SAM FlashAttention with online decomposed rel_pos_h + rel_pos_w (zero SxS materialization)
// qkv: [B, H*W, 3, 12, 64] BF16; rel_h: [2H-1, 64] FP32; rel_w: [2W-1, 64] FP32; out: [B, H*W, 768] BF16
void launch_sam_flash_attn_relpos_bf16(const uint16_t* qkv, const float* rel_h, const float* rel_w,
                                       uint16_t* out, int B, int H, int W, hipStream_t stream);

// CLIP bidirectional FlashAttention: qkv [S, 3, 16, 64] BF16 -> out [S, 1024] BF16
void launch_clip_flash_attn_bf16(const uint16_t* qkv, uint16_t* out, int S, hipStream_t stream);

// 3x3 im2col for neck.2 (s=1), net_2 (s=2), net_3 (s=2): in [Cin, Hin, Win] -> col [Hout*Wout, Cin*9]
void launch_im2col_3x3_bf16(const uint16_t* in_chw, uint16_t* col_out,
                            int Cin, int Hin, int Win, int stride, hipStream_t stream);

// Transpose [HW, C] -> [C, HW] or [C, HW] -> [HW, C]
void launch_transpose_2d_bf16(const uint16_t* in, uint16_t* out, int rows, int cols, hipStream_t stream);

// Prepend CLIP CLS token [1024] to flattened SAM features [1024, 1024] (from [1024, 32, 32]) and add pos_embed [1025, 1024]
void launch_clip_prep_tokens_bf16(const uint16_t* sam_chw, const uint16_t* cls_emb,
                                  const uint16_t* pos_emb, uint16_t* out_1025, hipStream_t stream);

// Concat [CLIP[1..1024], SAM_hwc] -> [1024, 2048] BF16
void launch_concat_clip_sam_bf16(const uint16_t* clip_1025, const uint16_t* sam_chw,
                                 uint16_t* out_1024x2048, hipStream_t stream);

// Frame [32, 32, 1280] + image_newline [1280] + view_seperator [1280] -> [1057, 1280] BF16
void launch_frame_vision_1057_bf16(const uint16_t* proj_1024, const uint16_t* img_nl,
                                   const uint16_t* view_sep, uint16_t* out_1057, hipStream_t stream);

// ---- Decoder (12L Non-MLA MHA + Top-6/64 MoE) Kernels ----
void launch_rmsnorm_bf16(const uint16_t* x, const uint16_t* w, uint16_t* out,
                         int M, int D, float eps, hipStream_t stream);

// Standard NeoX half-split RoPE (theta=10000) using precomputed FP32 cos/sin tables (0 hw trig!)
void launch_rope_neox_bf16(uint16_t* q, uint16_t* k, const float* cos_tab, const float* sin_tab,
                           int M, int pos_start, int num_heads, int head_dim, hipStream_t stream);

// Scatter K,V [M, H, D] into KV cache [max_len, H, D] at [pos_start .. pos_start + M - 1]
void launch_kv_scatter_bf16(const uint16_t* k_in, const uint16_t* v_in,
                            uint16_t* k_cache, uint16_t* v_cache,
                            int M, int pos_start, int kv_stride_elems, hipStream_t stream);

// Causal MHA Flash Prefill (M queries at pos_start..pos_start+M-1 attending over [0..kv_len-1])
void launch_mha_prefill_flash_bf16(const uint16_t* q, const uint16_t* k_cache, const uint16_t* v_cache,
                                   uint16_t* out, int M, int pos_start, int kv_len, hipStream_t stream);

// Split-K Causal MHA Decode (M=1..8 queries attending over local GPU KV cache [0..kv_len_gpu-1])
// Produces partial_o [M, 10, splits, 128] FP32 and partial_ml [M, 10, splits, 2] FP32 (max, lse_sum)
void launch_mha_decode_splitk_bf16(const uint16_t* q, const uint16_t* k_cache, const uint16_t* v_cache,
                                   float* partial_o, float* partial_ml,
                                   int M, int q_pos_in_gpu_window, int kv_len_gpu, int num_splits,
                                   hipStream_t stream);

// Reduce split-K partials (+ optional host-DDR4 older-KV prefix partial_o_host/partial_ml_host) -> BF16 [M, 1280]
void launch_mha_splitk_reduce_bf16(const float* partial_o, const float* partial_ml,
                                   const float* host_o, const float* host_ml,
                                   uint16_t* out, int M, int num_splits, int has_host_prefix,
                                   hipStream_t stream);

void launch_swiglu_bf16(const uint16_t* gate, const uint16_t* up, uint16_t* out,
                        int64_t n, hipStream_t stream);

// Fused FP32 router matvec + FP32 softmax + greedy Top-6 selection (norm_topk_prob=false, scale=1.0)
void launch_moe_router_top6_f32(const uint16_t* h_norm, const uint16_t* gate_w,
                                int32_t* topk_ids, float* topk_w, int M, hipStream_t stream);

// Fast gfx906 BF16 GEMV/small-GEMM for M=1..8: y[M, N] = x[M, K] * W[N, K]^T (optional accumulate with alpha)
void launch_bf16_gemv_m(const uint16_t* x, const uint16_t* w, uint16_t* y,
                        int M, int N, int K, float alpha, int accumulate, hipStream_t stream);

// Fast gfx906 BF16 GEMV outputting FP32 logits (for lm_head chunks)
void launch_bf16_gemv_to_f32(const uint16_t* x, const uint16_t* w, float* y_f32,
                             int M, int N, int K, hipStream_t stream);

// WHT128 transform on x[M, K] -> x_rot_f16[M, K] (FP16) for hardware v_dot2_f32_f16 HLUT4 GEMV
void launch_wht128_bf16_to_f16(const uint16_t* x_bf16, uint16_t* x_rot_f16,
                               int M, int K, hipStream_t stream);

// WHT128-HLUT4 (66 B / 128 weights) GEMV using hardware v_dot2_f32_f16 on gfx906!
void launch_hlut4_gemv_fdot2(const uint16_t* x_rot_f16, const uint8_t* w_hlut4_blocks,
                             uint16_t* y_bf16, int M, int N, int K, float alpha, int accumulate,
                             hipStream_t stream);

// Scale + accumulate helper: dst[m, d] = bf16(f32(dst[m, d]) + w_scale * f32(src[m, d]))
void launch_add_scaled_bf16(uint16_t* dst, const uint16_t* src, float scale, int64_t n, hipStream_t stream);

// Fast GPU argmax over FP32 logits [M, vocab] -> token_ids[M]
void launch_argmax_f32(const float* logits, int32_t* out_ids, int M, int vocab, hipStream_t stream);

} // namespace mi50
} // namespace usvg
