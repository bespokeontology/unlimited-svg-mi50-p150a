// SPDX-License-Identifier: Apache-2.0
// Zero-scratch gfx906 (AMD Instinct MI50) HIP kernels for baidu/Unlimited-SVG.
// Audited invariants: ScratchSize == 0, 0 spills, 0 hardware trig (v_sin/v_cos), 0 slc, 0 P2P.
#include "usvg_kernels.hpp"

#include <hip/hip_fp16.h>
#include <cstdint>

namespace usvg {
namespace mi50 {

// ---- Bit-exact BF16 <-> FP32 device helpers (zero scratch, zero trig) ----
__device__ __forceinline__ float bf16_f32(uint16_t b) {
    return __uint_as_float(uint32_t(b) << 16);
}

__device__ __forceinline__ uint16_t f32_bf16_rne(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rb  = 0x7FFFu + lsb;
    return uint16_t((u + rb) >> 16);
}

__device__ __forceinline__ float wave64_sum(float v) {
    v += __shfl_xor(v, 32);
    v += __shfl_xor(v, 16);
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}

__device__ __forceinline__ float wave64_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 32));
    v = fmaxf(v, __shfl_xor(v, 16));
    v = fmaxf(v, __shfl_xor(v, 8));
    v = fmaxf(v, __shfl_xor(v, 4));
    v = fmaxf(v, __shfl_xor(v, 2));
    v = fmaxf(v, __shfl_xor(v, 1));
    return v;
}

// Fast rational erf(x) (Abramowitz & Stegun 7.1.26, max error < 1.5e-7, 0 scratch, 0 trig)
__device__ __forceinline__ float fast_erf(float x) {
    const float s = (x < 0.0f) ? -1.0f : 1.0f;
    const float ax = fabsf(x);
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f +
                       t * (-1.453152027f + t * 1.061405429f))));
    const float ex = __expf(fmaxf(-80.0f, -ax * ax));
    return s * (1.0f - poly * ex);
}

// 16-entry unit-variance Gaussian Lloyd-Max HLUT4 codebook in constant memory (both FP16 and FP32)
__constant__ float c_hlut4_f32[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f,
    -0.9423f, -0.6568f, -0.3880f, -0.1284f,
     0.1284f,  0.3880f,  0.6568f,  0.9423f,
     1.2562f,  1.6180f,  2.0690f,  2.7326f
};

// ============================================================================
// 1. Vision (DeepEncoder) Kernels
// ============================================================================

// PatchEmbed Conv2d(3 -> 768, k=16, s=16): grid=(128*128, 3), block=256 (each thread = 1 out channel of 768)
__global__ void k_patch_embed_16x16_bf16(const uint16_t* __restrict__ img_chw,
                                         const uint16_t* __restrict__ w,
                                         const uint16_t* __restrict__ b,
                                         uint16_t* __restrict__ out_hwc) {
    const int patch = blockIdx.x; // 0..16383
    const int py = patch >> 7;
    const int px = patch & 127;
    const int oc = blockIdx.y * 256 + threadIdx.x; // 0..767

    __shared__ float s_patch[768]; // 3 * 16 * 16 = 768 floats = 3 KiB LDS
    const int tid = threadIdx.x;
    for (int i = tid; i < 768; i += 256) {
        const int c = i >> 8;
        const int rem = i & 255;
        const int dy = rem >> 4;
        const int dx = rem & 15;
        const int iy = (py << 4) + dy;
        const int ix = (px << 4) + dx;
        s_patch[i] = bf16_f32(img_chw[(size_t(c) * 2048u + size_t(iy)) * 2048u + size_t(ix)]);
    }
    __syncthreads();

    const uint16_t* wrow = w + size_t(oc) * 768u;
    float acc = bf16_f32(b[oc]);
    for (int i = 0; i < 768; i += 4) {
        acc = fmaf(s_patch[i + 0], bf16_f32(wrow[i + 0]), acc);
        acc = fmaf(s_patch[i + 1], bf16_f32(wrow[i + 1]), acc);
        acc = fmaf(s_patch[i + 2], bf16_f32(wrow[i + 2]), acc);
        acc = fmaf(s_patch[i + 3], bf16_f32(wrow[i + 3]), acc);
    }
    out_hwc[size_t(patch) * 768u + size_t(oc)] = f32_bf16_rne(acc);
}

void launch_patch_embed_16x16_bf16(const uint16_t* img_chw, const uint16_t* w, const uint16_t* b,
                                   uint16_t* out_hwc, hipStream_t stream) {
    dim3 grid(128 * 128, 3);
    dim3 blk(256);
    hipLaunchKernelGGL(k_patch_embed_16x16_bf16, grid, blk, 0, stream, img_chw, w, b, out_hwc);
}

__global__ void k_add_bf16(uint16_t* __restrict__ y, const uint16_t* __restrict__ a, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = f32_bf16_rne(bf16_f32(y[i]) + bf16_f32(a[i]));
}

void launch_add_bf16(uint16_t* y, const uint16_t* a, int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    const int blk = 256;
    const int grd = int((n + blk - 1) / blk);
    hipLaunchKernelGGL(k_add_bf16, dim3(grd), dim3(blk), 0, stream, y, a, n);
}

__global__ void k_add_bias_bf16(uint16_t* __restrict__ y, const uint16_t* __restrict__ b,
                                int rows, int cols) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = int64_t(rows) * int64_t(cols);
    if (idx < tot) {
        const int col = int(idx % cols);
        y[idx] = f32_bf16_rne(bf16_f32(y[idx]) + bf16_f32(b[col]));
    }
}

void launch_add_bias_bf16(uint16_t* y, const uint16_t* b, int rows, int cols, hipStream_t stream) {
    const int64_t tot = int64_t(rows) * int64_t(cols);
    if (tot <= 0) return;
    const int blk = 256;
    const int grd = int((tot + blk - 1) / blk);
    hipLaunchKernelGGL(k_add_bias_bf16, dim3(grd), dim3(blk), 0, stream, y, b, rows, cols);
}

__global__ void k_layernorm_bf16(const uint16_t* __restrict__ x,
                                 const uint16_t* __restrict__ w,
                                 const uint16_t* __restrict__ b,
                                 uint16_t* __restrict__ out,
                                 int dim, float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lid = tid & 63;
    const uint16_t* xr = x + size_t(row) * size_t(dim);
    uint16_t* yr = out + size_t(row) * size_t(dim);

    float sum = 0.0f;
    for (int d = tid; d < dim; d += 256) sum += bf16_f32(xr[d]);
    sum = wave64_sum(sum);
    __shared__ float s_buf[4];
    if (lid == 0) s_buf[wid] = sum;
    __syncthreads();
    const float mean = (s_buf[0] + s_buf[1] + s_buf[2] + s_buf[3]) / float(dim);

    float vsum = 0.0f;
    for (int d = tid; d < dim; d += 256) {
        const float df = bf16_f32(xr[d]) - mean;
        vsum = fmaf(df, df, vsum);
    }
    vsum = wave64_sum(vsum);
    if (lid == 0) s_buf[wid] = vsum;
    __syncthreads();
    const float inv_std = rsqrtf((s_buf[0] + s_buf[1] + s_buf[2] + s_buf[3]) / float(dim) + eps);

    for (int d = tid; d < dim; d += 256) {
        const float v = (bf16_f32(xr[d]) - mean) * inv_std;
        yr[d] = f32_bf16_rne(fmaf(v, bf16_f32(w[d]), bf16_f32(b[d])));
    }
}

void launch_layernorm_bf16(const uint16_t* x, const uint16_t* w, const uint16_t* b,
                           uint16_t* out, int rows, int dim, float eps, hipStream_t stream) {
    if (rows <= 0) return;
    hipLaunchKernelGGL(k_layernorm_bf16, dim3(rows), dim3(256), 0, stream, x, w, b, out, dim, eps);
}

// LayerNorm2d over CHW [C=256, H=128, W=128]: 1 block per pixel, 256 threads = 1 thread per channel
__global__ void k_layernorm2d_chw_bf16(uint16_t* __restrict__ x_chw,
                                       const uint16_t* __restrict__ w,
                                       const uint16_t* __restrict__ b,
                                       int C, int HW, float eps) {
    const int p = blockIdx.x;
    const int c = threadIdx.x;
    const int wid = c >> 6;
    const int lid = c & 63;

    float v = (c < C) ? bf16_f32(x_chw[size_t(c) * size_t(HW) + size_t(p)]) : 0.0f;
    float s = wave64_sum(v);
    __shared__ float s_buf[4];
    if (lid == 0) s_buf[wid] = s;
    __syncthreads();
    const float mean = (s_buf[0] + s_buf[1] + s_buf[2] + s_buf[3]) / float(C);

    const float df = (c < C) ? (v - mean) : 0.0f;
    float vs = wave64_sum(df * df);
    if (lid == 0) s_buf[wid] = vs;
    __syncthreads();
    const float inv_std = rsqrtf((s_buf[0] + s_buf[1] + s_buf[2] + s_buf[3]) / float(C) + eps);

    if (c < C) {
        x_chw[size_t(c) * size_t(HW) + size_t(p)] =
            f32_bf16_rne(fmaf(df * inv_std, bf16_f32(w[c]), bf16_f32(b[c])));
    }
}

void launch_layernorm2d_chw_bf16(uint16_t* x_chw, const uint16_t* w, const uint16_t* b,
                                 int C, int H, int W, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(k_layernorm2d_chw_bf16, dim3(H * W), dim3(256), 0, stream, x_chw, w, b, C, H * W, eps);
}

__global__ void k_window_partition_14_bf16(const uint16_t* __restrict__ in_hwc,
                                           uint16_t* __restrict__ out_win,
                                           int H, int W, int C) {
    const int nw = (W + 13) / 14;
    const int wid = blockIdx.x; // 0..99
    const int wy = wid / nw;
    const int wx = wid % nw;
    const int ti = blockIdx.y; // 0..195
    const int ty = ti / 14;
    const int tx = ti % 14;
    const int iy = wy * 14 + ty;
    const int ix = wx * 14 + tx;
    const bool valid = (iy < H && ix < W);
    uint16_t* dst = out_win + (size_t(wid) * 196u + size_t(ti)) * size_t(C);
    const uint16_t* src = valid ? (in_hwc + (size_t(iy) * size_t(W) + size_t(ix)) * size_t(C)) : nullptr;
    for (int c = threadIdx.x; c < C; c += 256) {
        dst[c] = valid ? src[c] : uint16_t(0);
    }
}

void launch_window_partition_14_bf16(const uint16_t* in_hwc, uint16_t* out_win,
                                     int H, int W, int C, hipStream_t stream) {
    const int nh = (H + 13) / 14;
    const int nw = (W + 13) / 14;
    hipLaunchKernelGGL(k_window_partition_14_bf16, dim3(nh * nw, 196), dim3(256), 0, stream, in_hwc, out_win, H, W, C);
}

__global__ void k_window_unpartition_add_bf16(const uint16_t* __restrict__ win_in,
                                              uint16_t* __restrict__ res_hwc,
                                              int H, int W, int C) {
    const int nw = (W + 13) / 14;
    const int p = blockIdx.x; // 0..H*W-1
    const int iy = p / W;
    const int ix = p % W;
    const int wy = iy / 14;
    const int wx = ix / 14;
    const int ty = iy % 14;
    const int tx = ix % 14;
    const int wid = wy * nw + wx;
    const int ti = ty * 14 + tx;
    const uint16_t* src = win_in + (size_t(wid) * 196u + size_t(ti)) * size_t(C);
    uint16_t* dst = res_hwc + size_t(p) * size_t(C);
    for (int c = threadIdx.x; c < C; c += 256) {
        dst[c] = f32_bf16_rne(bf16_f32(dst[c]) + bf16_f32(src[c]));
    }
}

void launch_window_unpartition_add_bf16(const uint16_t* win_in, uint16_t* residual_hwc,
                                        int H, int W, int C, hipStream_t stream) {
    hipLaunchKernelGGL(k_window_unpartition_add_bf16, dim3(H * W), dim3(256), 0, stream, win_in, residual_hwc, H, W, C);
}

__global__ void k_gelu_exact_bf16(uint16_t* __restrict__ x, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = bf16_f32(x[i]);
        const float g = 0.5f * v * (1.0f + fast_erf(v * 0.7071067811865475f));
        x[i] = f32_bf16_rne(g);
    }
}

void launch_gelu_exact_bf16(uint16_t* x, int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    const int blk = 256;
    hipLaunchKernelGGL(k_gelu_exact_bf16, dim3(int((n + blk - 1) / blk)), dim3(blk), 0, stream, x, n);
}

__global__ void k_quick_gelu_bf16(uint16_t* __restrict__ x, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = bf16_f32(x[i]);
        const float e = __expf(fmaxf(-80.0f, fminf(80.0f, -1.702f * v)));
        x[i] = f32_bf16_rne(v / (1.0f + e));
    }
}

void launch_quick_gelu_bf16(uint16_t* x, int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    const int blk = 256;
    hipLaunchKernelGGL(k_quick_gelu_bf16, dim3(int((n + blk - 1) / blk)), dim3(blk), 0, stream, x, n);
}

// SAM FlashAttention with online decomposed rel_pos_h + rel_pos_w!
// 4 wavefronts (256 threads) per block = 4 queries x 64 lanes (head_dim=64 = 1 wavefront!).
// K/V tiles of 32 tokens loaded into LDS -> 4x HBM2 reuse, 0 scratch, 0 SxS materialization.
__global__ void k_sam_flash_attn_relpos_bf16(const uint16_t* __restrict__ qkv,
                                             const float* __restrict__ rel_h,
                                             const float* __restrict__ rel_w,
                                             uint16_t* __restrict__ out,
                                             int H, int W) {
    const int S = H * W;
    const int bh = blockIdx.y; // b * 12 + head
    const int b  = bh / 12;
    const int hd = bh % 12;
    const int wid = threadIdx.x >> 6; // 0..3
    const int d   = threadIdx.x & 63; // 0..63 (exact head_dim!)
    const int qi  = blockIdx.x * 4 + wid;
    const bool valid_q = (qi < S);
    const int qh = valid_q ? (qi / W) : 0;
    const int qw = valid_q ? (qi % W) : 0;

    // qkv layout: [B, S, 3, 12, 64] -> stride per token = 2304
    const uint16_t* qkv_b = qkv + size_t(b) * size_t(S) * 2304u;
    const float q_raw = valid_q ? bf16_f32(qkv_b[size_t(qi) * 2304u + size_t(hd) * 64u + size_t(d)]) : 0.0f;
    const float q_scaled = q_raw * 0.125f; // 1/sqrt(64)

    // Precompute decomposed rel_h[4][128] and rel_w[4][128] in LDS (4 KiB total!)
    __shared__ float s_rh[4][128];
    __shared__ float s_rw[4][128];
    __shared__ uint16_t s_k[32][64];
    __shared__ uint16_t s_v[32][64];

    for (int kh = 0; kh < H; ++kh) {
        const float rv = rel_h[size_t(qh - kh + H - 1) * 64u + size_t(d)];
        const float dp = wave64_sum(q_raw * rv);
        if (d == 0) s_rh[wid][kh] = dp;
    }
    for (int kw = 0; kw < W; ++kw) {
        const float rv = rel_w[size_t(qw - kw + W - 1) * 64u + size_t(d)];
        const float dp = wave64_sum(q_raw * rv);
        if (d == 0) s_rw[wid][kw] = dp;
    }
    __syncthreads();

    float m_val = -1e30f;
    float l_val = 0.0f;
    float acc   = 0.0f;

    const size_t k_base_off = 768u + size_t(hd) * 64u;
    const size_t v_base_off = 1536u + size_t(hd) * 64u;

    for (int k0 = 0; k0 < S; k0 += 32) {
        // 256 threads load 32 x 64 K and 32 x 64 V into LDS (8 elements per thread)
        const int tile_n = min(32, S - k0);
        for (int t = wid; t < tile_n; t += 4) {
            const uint16_t* tok = qkv_b + size_t(k0 + t) * 2304u;
            s_k[t][d] = tok[k_base_off + size_t(d)];
            s_v[t][d] = tok[v_base_off + size_t(d)];
        }
        __syncthreads();

        if (valid_q) {
            if (W == 128) {
                // Fast power-of-2 bitshift path for 128x128 global attention (zero integer division!)
                const int kh_base = k0 >> 7;
                const int kw_base = k0 & 127;
                const float rh_val = s_rh[wid][kh_base]; // 32-token tile never crosses a 128-wide row boundary!
                for (int t = 0; t < tile_n; ++t) {
                    const float kd = bf16_f32(s_k[t][d]);
                    const float score = wave64_sum(q_scaled * kd) + rh_val + s_rw[wid][kw_base + t];
                    const float m_new = fmaxf(m_val, score);
                    const float alpha = __expf(fmaxf(-80.0f, m_val - m_new));
                    const float p     = __expf(fmaxf(-80.0f, score - m_new));
                    l_val = l_val * alpha + p;
                    acc   = acc * alpha + p * bf16_f32(s_v[t][d]);
                    m_val = m_new;
                }
            } else {
                // Incremental row/col update for 14x14 windowed attention (zero integer division!)
                int kh = k0 / W;
                int kw = k0 - kh * W;
                for (int t = 0; t < tile_n; ++t) {
                    const float kd = bf16_f32(s_k[t][d]);
                    const float score = wave64_sum(q_scaled * kd) + s_rh[wid][kh] + s_rw[wid][kw];
                    const float m_new = fmaxf(m_val, score);
                    const float alpha = __expf(fmaxf(-80.0f, m_val - m_new));
                    const float p     = __expf(fmaxf(-80.0f, score - m_new));
                    l_val = l_val * alpha + p;
                    acc   = acc * alpha + p * bf16_f32(s_v[t][d]);
                    m_val = m_new;
                    if (++kw == W) { kw = 0; ++kh; }
                }
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        out[(size_t(b) * size_t(S) + size_t(qi)) * 768u + size_t(hd) * 64u + size_t(d)] =
            f32_bf16_rne(acc * inv_l);
    }
}

void launch_sam_flash_attn_relpos_bf16(const uint16_t* qkv, const float* rel_h, const float* rel_w,
                                       uint16_t* out, int B, int H, int W, hipStream_t stream) {
    const int S = H * W;
    dim3 grid((S + 3) / 4, B * 12);
    dim3 blk(256);
    hipLaunchKernelGGL(k_sam_flash_attn_relpos_bf16, grid, blk, 0, stream, qkv, rel_h, rel_w, out, H, W);
}

// CLIP bidirectional FlashAttention (16 heads, head_dim=64, qkv [S, 3, 16, 64] -> out [S, 1024])
__global__ void k_clip_flash_attn_bf16(const uint16_t* __restrict__ qkv,
                                       uint16_t* __restrict__ out, int S) {
    const int hd  = blockIdx.y; // 0..15
    const int wid = threadIdx.x >> 6; // 0..3
    const int d   = threadIdx.x & 63;
    const int qi  = blockIdx.x * 4 + wid;
    const bool valid_q = (qi < S);

    // stride per token = 3 * 1024 = 3072
    const float q_scaled = valid_q ? (bf16_f32(qkv[size_t(qi) * 3072u + size_t(hd) * 64u + size_t(d)]) * 0.125f) : 0.0f;

    __shared__ uint16_t s_k[32][64];
    __shared__ uint16_t s_v[32][64];

    float m_val = -1e30f;
    float l_val = 0.0f;
    float acc   = 0.0f;

    const size_t k_off = 1024u + size_t(hd) * 64u;
    const size_t v_off = 2048u + size_t(hd) * 64u;

    for (int k0 = 0; k0 < S; k0 += 32) {
        const int tile_n = min(32, S - k0);
        for (int t = wid; t < tile_n; t += 4) {
            const uint16_t* tok = qkv + size_t(k0 + t) * 3072u;
            s_k[t][d] = tok[k_off + size_t(d)];
            s_v[t][d] = tok[v_off + size_t(d)];
        }
        __syncthreads();

        if (valid_q) {
            for (int t = 0; t < tile_n; ++t) {
                const float score = wave64_sum(q_scaled * bf16_f32(s_k[t][d]));
                const float m_new = fmaxf(m_val, score);
                const float alpha = __expf(fmaxf(-80.0f, m_val - m_new));
                const float p     = __expf(fmaxf(-80.0f, score - m_new));
                l_val = l_val * alpha + p;
                acc   = acc * alpha + p * bf16_f32(s_v[t][d]);
                m_val = m_new;
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        out[size_t(qi) * 1024u + size_t(hd) * 64u + size_t(d)] = f32_bf16_rne(acc * inv_l);
    }
}

void launch_clip_flash_attn_bf16(const uint16_t* qkv, uint16_t* out, int S, hipStream_t stream) {
    dim3 grid((S + 3) / 4, 16);
    dim3 blk(256);
    hipLaunchKernelGGL(k_clip_flash_attn_bf16, grid, blk, 0, stream, qkv, out, S);
}

// 3x3 im2col with pad=1: in [Cin, Hin, Win] -> col [Hout*Wout, Cin*9]
__global__ void k_im2col_3x3_bf16(const uint16_t* __restrict__ in_chw,
                                  uint16_t* __restrict__ col_out,
                                  int Cin, int Hin, int Win, int stride, int Hout, int Wout) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int K = Cin * 9;
    const int64_t tot = int64_t(Hout) * int64_t(Wout) * int64_t(K);
    if (idx >= tot) return;
    const int col = int(idx % K);
    const int p   = int(idx / K);
    const int oy  = p / Wout;
    const int ox  = p % Wout;
    const int c   = col / 9;
    const int k   = col % 9;
    const int ky  = (k / 3) - 1;
    const int kx  = (k % 3) - 1;
    const int iy  = oy * stride + ky;
    const int ix  = ox * stride + kx;
    uint16_t val = 0;
    if (iy >= 0 && iy < Hin && ix >= 0 && ix < Win) {
        val = in_chw[(size_t(c) * size_t(Hin) + size_t(iy)) * size_t(Win) + size_t(ix)];
    }
    col_out[idx] = val;
}

void launch_im2col_3x3_bf16(const uint16_t* in_chw, uint16_t* col_out,
                            int Cin, int Hin, int Win, int stride, hipStream_t stream) {
    const int Hout = (Hin + 2 - 3) / stride + 1;
    const int Wout = (Win + 2 - 3) / stride + 1;
    const int64_t tot = int64_t(Hout) * int64_t(Wout) * int64_t(Cin) * 9;
    const int blk = 256;
    hipLaunchKernelGGL(k_im2col_3x3_bf16, dim3(int((tot + blk - 1) / blk)), dim3(blk), 0, stream,
                       in_chw, col_out, Cin, Hin, Win, stride, Hout, Wout);
}

__global__ void k_transpose_2d_bf16(const uint16_t* __restrict__ in, uint16_t* __restrict__ out,
                                    int rows, int cols) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = int64_t(rows) * int64_t(cols);
    if (idx >= tot) return;
    const int r = int(idx / cols);
    const int c = int(idx % cols);
    out[size_t(c) * size_t(rows) + size_t(r)] = in[idx];
}

void launch_transpose_2d_bf16(const uint16_t* in, uint16_t* out, int rows, int cols, hipStream_t stream) {
    const int64_t tot = int64_t(rows) * int64_t(cols);
    const int blk = 256;
    hipLaunchKernelGGL(k_transpose_2d_bf16, dim3(int((tot + blk - 1) / blk)), dim3(blk), 0, stream,
                       in, out, rows, cols);
}

__global__ void k_clip_prep_tokens_bf16(const uint16_t* __restrict__ sam_chw,
                                        const uint16_t* __restrict__ cls_emb,
                                        const uint16_t* __restrict__ pos_emb,
                                        uint16_t* __restrict__ out_1025) {
    const int t = blockIdx.x; // 0..1024
    const int d = threadIdx.x + blockIdx.y * 256; // 0..1023
    float v = (t == 0) ? bf16_f32(cls_emb[d]) : bf16_f32(sam_chw[size_t(d) * 1024u + size_t(t - 1)]);
    v += bf16_f32(pos_emb[size_t(t) * 1024u + size_t(d)]);
    out_1025[size_t(t) * 1024u + size_t(d)] = f32_bf16_rne(v);
}

void launch_clip_prep_tokens_bf16(const uint16_t* sam_chw, const uint16_t* cls_emb,
                                  const uint16_t* pos_emb, uint16_t* out_1025, hipStream_t stream) {
    hipLaunchKernelGGL(k_clip_prep_tokens_bf16, dim3(1025, 4), dim3(256), 0, stream,
                       sam_chw, cls_emb, pos_emb, out_1025);
}

// Exact concat order: [CLIP[1..1024], SAM_hwc] -> [1024, 2048]
__global__ void k_concat_clip_sam_bf16(const uint16_t* __restrict__ clip_1025,
                                       const uint16_t* __restrict__ sam_chw,
                                       uint16_t* __restrict__ out_1024x2048) {
    const int t = blockIdx.x; // 0..1023
    const int d = threadIdx.x + blockIdx.y * 256; // 0..1023
    out_1024x2048[size_t(t) * 2048u + size_t(d)] = clip_1025[size_t(t + 1) * 1024u + size_t(d)];
    out_1024x2048[size_t(t) * 2048u + 1024u + size_t(d)] = sam_chw[size_t(d) * 1024u + size_t(t)];
}

void launch_concat_clip_sam_bf16(const uint16_t* clip_1025, const uint16_t* sam_chw,
                                 uint16_t* out_1024x2048, hipStream_t stream) {
    hipLaunchKernelGGL(k_concat_clip_sam_bf16, dim3(1024, 4), dim3(256), 0, stream,
                       clip_1025, sam_chw, out_1024x2048);
}

// Frame [32, 32, 1280] -> [32, 33, 1280] + [1, 1280] = [1057, 1280]
__global__ void k_frame_vision_1057_bf16(const uint16_t* __restrict__ proj_1024,
                                         const uint16_t* __restrict__ img_nl,
                                         const uint16_t* __restrict__ view_sep,
                                         uint16_t* __restrict__ out_1057) {
    const int t = blockIdx.x; // 0..1056
    const int d = threadIdx.x + blockIdx.y * 256; // 0..1279
    if (d >= 1280) return;
    uint16_t v = 0;
    if (t == 1056) {
        v = view_sep[d];
    } else {
        const int r = t / 33;
        const int c = t % 33;
        v = (c == 32) ? img_nl[d] : proj_1024[(size_t(r) * 32u + size_t(c)) * 1280u + size_t(d)];
    }
    out_1057[size_t(t) * 1280u + size_t(d)] = v;
}

void launch_frame_vision_1057_bf16(const uint16_t* proj_1024, const uint16_t* img_nl,
                                   const uint16_t* view_sep, uint16_t* out_1057, hipStream_t stream) {
    hipLaunchKernelGGL(k_frame_vision_1057_bf16, dim3(1057, 5), dim3(256), 0, stream,
                       proj_1024, img_nl, view_sep, out_1057);
}

// ============================================================================
// 2. Language Decoder Kernels (12L Non-MLA MHA + Top-6/64 MoE)
// ============================================================================

__global__ void k_rmsnorm_bf16(const uint16_t* __restrict__ x,
                               const uint16_t* __restrict__ w,
                               uint16_t* __restrict__ out,
                               int D, float eps) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lid = tid & 63;
    const uint16_t* xr = x + size_t(m) * size_t(D);
    uint16_t* yr = out + size_t(m) * size_t(D);

    float ss = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float v = bf16_f32(xr[d]);
        ss = fmaf(v, v, ss);
    }
    ss = wave64_sum(ss);
    __shared__ float s_buf[4];
    if (lid == 0) s_buf[wid] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_buf[0] + s_buf[1] + s_buf[2] + s_buf[3]) / float(D) + eps);

    // Match DeepseekV2RMSNorm exact cast: weight * cast_bf16(x_f32 * rsqrt)
    for (int d = tid; d < D; d += 256) {
        const uint16_t norm_b = f32_bf16_rne(bf16_f32(xr[d]) * inv);
        yr[d] = f32_bf16_rne(bf16_f32(norm_b) * bf16_f32(w[d]));
    }
}

void launch_rmsnorm_bf16(const uint16_t* x, const uint16_t* w, uint16_t* out,
                         int M, int D, float eps, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(k_rmsnorm_bf16, dim3(M), dim3(256), 0, stream, x, w, out, D, eps);
}

// NeoX half-split RoPE (0 hardware trig: uses host-precomputed FP32 cos_tab/sin_tab [max_pos, 64])
__global__ void k_rope_neox_bf16(uint16_t* __restrict__ q, uint16_t* __restrict__ k,
                                 const float* __restrict__ cos_tab, const float* __restrict__ sin_tab,
                                 int pos_start, int num_heads, int head_dim) {
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x; // 0..63 (half head_dim)
    const int half = head_dim >> 1;
    if (d >= half) return;
    const int pos = pos_start + m;
    const float cs = cos_tab[size_t(pos) * size_t(half) + size_t(d)];
    const float sn = sin_tab[size_t(pos) * size_t(half) + size_t(d)];
    const size_t base = (size_t(m) * size_t(num_heads) + size_t(h)) * size_t(head_dim);

    const float q0 = bf16_f32(q[base + size_t(d)]);
    const float q1 = bf16_f32(q[base + size_t(d + half)]);
    q[base + size_t(d)]        = f32_bf16_rne(q0 * cs - q1 * sn);
    q[base + size_t(d + half)] = f32_bf16_rne(q1 * cs + q0 * sn);

    const float k0 = bf16_f32(k[base + size_t(d)]);
    const float k1 = bf16_f32(k[base + size_t(d + half)]);
    k[base + size_t(d)]        = f32_bf16_rne(k0 * cs - k1 * sn);
    k[base + size_t(d + half)] = f32_bf16_rne(k1 * cs + k0 * sn);
}

void launch_rope_neox_bf16(uint16_t* q, uint16_t* k, const float* cos_tab, const float* sin_tab,
                           int M, int pos_start, int num_heads, int head_dim, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(k_rope_neox_bf16, dim3(M, num_heads), dim3(head_dim / 2), 0, stream,
                       q, k, cos_tab, sin_tab, pos_start, num_heads, head_dim);
}

__global__ void k_kv_scatter_bf16(const uint16_t* __restrict__ k_in, const uint16_t* __restrict__ v_in,
                                  uint16_t* __restrict__ k_cache, uint16_t* __restrict__ v_cache,
                                  int pos_start, int kv_stride) {
    const int m = blockIdx.x;
    const uint16_t* ks = k_in + size_t(m) * size_t(kv_stride);
    const uint16_t* vs = v_in + size_t(m) * size_t(kv_stride);
    uint16_t* kd = k_cache + size_t(pos_start + m) * size_t(kv_stride);
    uint16_t* vd = v_cache + size_t(pos_start + m) * size_t(kv_stride);
    for (int d = threadIdx.x; d < kv_stride; d += 256) {
        kd[d] = ks[d];
        vd[d] = vs[d];
    }
}

void launch_kv_scatter_bf16(const uint16_t* k_in, const uint16_t* v_in,
                            uint16_t* k_cache, uint16_t* v_cache,
                            int M, int pos_start, int kv_stride_elems, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(k_kv_scatter_bf16, dim3(M), dim3(256), 0, stream,
                       k_in, v_in, k_cache, v_cache, pos_start, kv_stride_elems);
}

// Causal MHA Flash Prefill: 4 wavefronts (4 queries) x 64 lanes (each lane handles d and d+64 = 128 head_dim)
__global__ void k_mha_prefill_flash_bf16(const uint16_t* __restrict__ q,
                                         const uint16_t* __restrict__ k_cache,
                                         const uint16_t* __restrict__ v_cache,
                                         uint16_t* __restrict__ out,
                                         int M, int pos_start, int kv_len) {
    const int h   = blockIdx.y; // 0..9
    const int wid = threadIdx.x >> 6; // 0..3
    const int d   = threadIdx.x & 63; // 0..63
    const int mi  = blockIdx.x * 4 + wid;
    const bool valid_q = (mi < M);
    const int q_pos = pos_start + mi;
    const int max_k = valid_q ? min(kv_len - 1, q_pos) : -1;

    constexpr float kScale = 0.08838834764831845f; // 1/sqrt(128)
    const size_t q_off = (size_t(mi) * 10u + size_t(h)) * 128u;
    const float q0 = valid_q ? (bf16_f32(q[q_off + size_t(d)]) * kScale) : 0.0f;
    const float q1 = valid_q ? (bf16_f32(q[q_off + size_t(d + 64)]) * kScale) : 0.0f;

    __shared__ uint16_t s_k[16][128];
    __shared__ uint16_t s_v[16][128];

    float m_val = -1e30f;
    float l_val = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    const int block_max_k = min(kv_len - 1, pos_start + blockIdx.x * 4 + 3);
    for (int k0 = 0; k0 <= block_max_k; k0 += 16) {
        const int tile_n = min(16, block_max_k - k0 + 1);
        for (int t = wid; t < tile_n; t += 4) {
            const size_t kv_off = (size_t(k0 + t) * 10u + size_t(h)) * 128u;
            s_k[t][d]      = k_cache[kv_off + size_t(d)];
            s_k[t][d + 64] = k_cache[kv_off + size_t(d + 64)];
            s_v[t][d]      = v_cache[kv_off + size_t(d)];
            s_v[t][d + 64] = v_cache[kv_off + size_t(d + 64)];
        }
        __syncthreads();

        if (valid_q) {
            for (int t = 0; t < tile_n; ++t) {
                const int kp = k0 + t;
                if (kp > max_k) break;
                const float dot = q0 * bf16_f32(s_k[t][d]) + q1 * bf16_f32(s_k[t][d + 64]);
                const float score = wave64_sum(dot);
                const float m_new = fmaxf(m_val, score);
                const float alpha = __expf(fmaxf(-80.0f, m_val - m_new));
                const float p     = __expf(fmaxf(-80.0f, score - m_new));
                l_val = l_val * alpha + p;
                acc0  = acc0 * alpha + p * bf16_f32(s_v[t][d]);
                acc1  = acc1 * alpha + p * bf16_f32(s_v[t][d + 64]);
                m_val = m_new;
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        out[q_off + size_t(d)]      = f32_bf16_rne(acc0 * inv_l);
        out[q_off + size_t(d + 64)] = f32_bf16_rne(acc1 * inv_l);
    }
}

void launch_mha_prefill_flash_bf16(const uint16_t* q, const uint16_t* k_cache, const uint16_t* v_cache,
                                   uint16_t* out, int M, int pos_start, int kv_len, hipStream_t stream) {
    if (M <= 0) return;
    dim3 grid((M + 3) / 4, 10);
    hipLaunchKernelGGL(k_mha_prefill_flash_bf16, grid, dim3(256), 0, stream,
                       q, k_cache, v_cache, out, M, pos_start, kv_len);
}

// Split-K Causal MHA Decode (M=1..8): grid=(num_splits, 10, M), block=64 (1 wavefront = 2 elems/lane)
__global__ void k_mha_decode_splitk_bf16(const uint16_t* __restrict__ q,
                                         const uint16_t* __restrict__ k_cache,
                                         const uint16_t* __restrict__ v_cache,
                                         float* __restrict__ partial_o,
                                         float* __restrict__ partial_ml,
                                         int q_pos_in_gpu, int kv_len_gpu, int num_splits) {
    const int sp = blockIdx.x;
    const int h  = blockIdx.y; // 0..9
    const int m  = blockIdx.z; // 0..M-1
    const int d  = threadIdx.x; // 0..63

    const int max_k = min(kv_len_gpu, q_pos_in_gpu + m + 1);
    const int chunk = (max_k + num_splits - 1) / num_splits;
    const int k_beg = sp * chunk;
    const int k_end = min(max_k, k_beg + chunk);

    constexpr float kScale = 0.08838834764831845f;
    const size_t q_off = (size_t(m) * 10u + size_t(h)) * 128u;
    const float q0 = bf16_f32(q[q_off + size_t(d)]) * kScale;
    const float q1 = bf16_f32(q[q_off + size_t(d + 64)]) * kScale;

    float m_val = -1e30f;
    float l_val = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (int kp = k_beg; kp < k_end; ++kp) {
        const size_t kv_off = (size_t(kp) * 10u + size_t(h)) * 128u;
        const float dot = q0 * bf16_f32(k_cache[kv_off + size_t(d)]) +
                          q1 * bf16_f32(k_cache[kv_off + size_t(d + 64)]);
        const float score = wave64_sum(dot);
        const float m_new = fmaxf(m_val, score);
        const float alpha = __expf(fmaxf(-80.0f, m_val - m_new));
        const float p     = __expf(fmaxf(-80.0f, score - m_new));
        l_val = l_val * alpha + p;
        acc0  = acc0 * alpha + p * bf16_f32(v_cache[kv_off + size_t(d)]);
        acc1  = acc1 * alpha + p * bf16_f32(v_cache[kv_off + size_t(d + 64)]);
        m_val = m_new;
    }

    const size_t p_idx = (size_t(m) * 10u + size_t(h)) * size_t(num_splits) + size_t(sp);
    partial_o[p_idx * 128u + size_t(d)]      = acc0;
    partial_o[p_idx * 128u + size_t(d + 64)] = acc1;
    if (d == 0) {
        partial_ml[p_idx * 2u + 0u] = m_val;
        partial_ml[p_idx * 2u + 1u] = l_val;
    }
}

void launch_mha_decode_splitk_bf16(const uint16_t* q, const uint16_t* k_cache, const uint16_t* v_cache,
                                   float* partial_o, float* partial_ml,
                                   int M, int q_pos_in_gpu_window, int kv_len_gpu, int num_splits,
                                   hipStream_t stream) {
    if (M <= 0 || num_splits <= 0) return;
    dim3 grid(num_splits, 10, M);
    hipLaunchKernelGGL(k_mha_decode_splitk_bf16, grid, dim3(64), 0, stream,
                       q, k_cache, v_cache, partial_o, partial_ml, q_pos_in_gpu_window, kv_len_gpu, num_splits);
}

__global__ void k_mha_splitk_reduce_bf16(const float* __restrict__ partial_o,
                                         const float* __restrict__ partial_ml,
                                         const float* __restrict__ host_o,
                                         const float* __restrict__ host_ml,
                                         uint16_t* __restrict__ out,
                                         int num_splits, int has_host_prefix) {
    const int h = blockIdx.x; // 0..9
    const int m = blockIdx.y; // 0..M-1
    const int d = threadIdx.x; // 0..63
    const size_t base_sp = (size_t(m) * 10u + size_t(h)) * size_t(num_splits);

    float g_max = -1e30f;
    for (int sp = 0; sp < num_splits; ++sp) {
        const float ls = partial_ml[(base_sp + size_t(sp)) * 2u + 1u];
        if (ls > 0.0f) g_max = fmaxf(g_max, partial_ml[(base_sp + size_t(sp)) * 2u + 0u]);
    }
    if (has_host_prefix) {
        const size_t hi = size_t(m) * 10u + size_t(h);
        if (host_ml[hi * 2u + 1u] > 0.0f) g_max = fmaxf(g_max, host_ml[hi * 2u + 0u]);
    }

    float l_tot = 0.0f, o0 = 0.0f, o1 = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        const float ls = partial_ml[(base_sp + size_t(sp)) * 2u + 1u];
        if (ls > 0.0f) {
            const float ms = partial_ml[(base_sp + size_t(sp)) * 2u + 0u];
            const float w  = __expf(fmaxf(-80.0f, ms - g_max));
            l_tot += ls * w;
            o0 += partial_o[(base_sp + size_t(sp)) * 128u + size_t(d)] * w;
            o1 += partial_o[(base_sp + size_t(sp)) * 128u + size_t(d + 64)] * w;
        }
    }
    if (has_host_prefix) {
        const size_t hi = size_t(m) * 10u + size_t(h);
        const float ls = host_ml[hi * 2u + 1u];
        if (ls > 0.0f) {
            const float ms = host_ml[hi * 2u + 0u];
            const float w  = __expf(fmaxf(-80.0f, ms - g_max));
            l_tot += ls * w;
            o0 += host_o[hi * 128u + size_t(d)] * w;
            o1 += host_o[hi * 128u + size_t(d + 64)] * w;
        }
    }

    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    const size_t out_off = (size_t(m) * 10u + size_t(h)) * 128u;
    out[out_off + size_t(d)]      = f32_bf16_rne(o0 * inv_l);
    out[out_off + size_t(d + 64)] = f32_bf16_rne(o1 * inv_l);
}

void launch_mha_splitk_reduce_bf16(const float* partial_o, const float* partial_ml,
                                   const float* host_o, const float* host_ml,
                                   uint16_t* out, int M, int num_splits, int has_host_prefix,
                                   hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(k_mha_splitk_reduce_bf16, dim3(10, M), dim3(64), 0, stream,
                       partial_o, partial_ml, host_o, host_ml, out, num_splits, has_host_prefix);
}

__global__ void k_swiglu_bf16(const uint16_t* __restrict__ gate,
                              const uint16_t* __restrict__ up,
                              uint16_t* __restrict__ out, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = bf16_f32(gate[i]);
        const float u = bf16_f32(up[i]);
        const float sig = 1.0f / (1.0f + __expf(fmaxf(-80.0f, fminf(80.0f, -g))));
        out[i] = f32_bf16_rne((g * sig) * u);
    }
}

void launch_swiglu_bf16(const uint16_t* gate, const uint16_t* up, uint16_t* out,
                        int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    const int blk = 256;
    hipLaunchKernelGGL(k_swiglu_bf16, dim3(int((n + blk - 1) / blk)), dim3(blk), 0, stream, gate, up, out, n);
}

// Fused FP32 router GEMV + FP32 softmax + greedy Top-6 (norm_topk_prob=false, scale=1.0)
// 1 block of 64 threads per token m -> thread e (0..63) owns expert e!
__global__ void k_moe_router_top6_f32(const uint16_t* __restrict__ h_norm,
                                      const uint16_t* __restrict__ gate_w,
                                      int32_t* __restrict__ topk_ids,
                                      float* __restrict__ topk_w) {
    const int m = blockIdx.x;
    const int e = threadIdx.x; // 0..63
    __shared__ float s_h[1280];
    const uint16_t* hm = h_norm + size_t(m) * 1280u;
    for (int d = e; d < 1280; d += 64) s_h[d] = bf16_f32(hm[d]);
    __syncthreads();

    const uint16_t* we = gate_w + size_t(e) * 1280u;
    float acc = 0.0f;
    for (int d = 0; d < 1280; d += 4) {
        acc = fmaf(s_h[d + 0], bf16_f32(we[d + 0]), acc);
        acc = fmaf(s_h[d + 1], bf16_f32(we[d + 1]), acc);
        acc = fmaf(s_h[d + 2], bf16_f32(we[d + 2]), acc);
        acc = fmaf(s_h[d + 3], bf16_f32(we[d + 3]), acc);
    }

    const float mx = wave64_max(acc);
    const float ex = __expf(fmaxf(-80.0f, acc - mx));
    const float sm = wave64_sum(ex);
    float prob = ex / sm;

    __shared__ float s_prob[64];
    s_prob[e] = prob;
    __syncthreads();

    if (e == 0) {
        for (int k = 0; k < 6; ++k) {
            int best_i = 0;
            float best_v = -1.0f;
            for (int j = 0; j < 64; ++j) {
                if (s_prob[j] > best_v) { best_v = s_prob[j]; best_i = j; }
            }
            topk_ids[m * 6 + k] = best_i;
            topk_w[m * 6 + k]   = best_v;
            s_prob[best_i] = -2.0f;
        }
    }
}

void launch_moe_router_top6_f32(const uint16_t* h_norm, const uint16_t* gate_w,
                                int32_t* topk_ids, float* topk_w, int M, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(k_moe_router_top6_f32, dim3(M), dim3(64), 0, stream, h_norm, gate_w, topk_ids, topk_w);
}

// Fast gfx906 BF16 GEMV for M=1 (4 wavefronts = 4 output rows/block, uint4 16B coalesced weight loads)
__global__ void k_bf16_gemv_m1(const uint16_t* __restrict__ x,
                               const uint16_t* __restrict__ w,
                               uint16_t* __restrict__ y,
                               int N, int K, float alpha, int accumulate) {
    const int wid = threadIdx.x >> 6; // 0..3
    const int lid = threadIdx.x & 63; // 0..63
    const int row = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const uint16_t* wrow = w + size_t(row) * size_t(K);
    const int k8 = K >> 3;
    const uint4* wv = reinterpret_cast<const uint4*>(wrow);
    const uint4* xv = reinterpret_cast<const uint4*>(x);

    float acc = 0.0f;
    for (int i = lid; i < k8; i += 64) {
        const uint4 ww = wv[i];
        const uint4 xx = xv[i];
        acc = fmaf(bf16_f32(uint16_t(ww.x & 0xFFFFu)), bf16_f32(uint16_t(xx.x & 0xFFFFu)), acc);
        acc = fmaf(bf16_f32(uint16_t(ww.x >> 16)),     bf16_f32(uint16_t(xx.x >> 16)),     acc);
        acc = fmaf(bf16_f32(uint16_t(ww.y & 0xFFFFu)), bf16_f32(uint16_t(xx.y & 0xFFFFu)), acc);
        acc = fmaf(bf16_f32(uint16_t(ww.y >> 16)),     bf16_f32(uint16_t(xx.y >> 16)),     acc);
        acc = fmaf(bf16_f32(uint16_t(ww.z & 0xFFFFu)), bf16_f32(uint16_t(xx.z & 0xFFFFu)), acc);
        acc = fmaf(bf16_f32(uint16_t(ww.z >> 16)),     bf16_f32(uint16_t(xx.z >> 16)),     acc);
        acc = fmaf(bf16_f32(uint16_t(ww.w & 0xFFFFu)), bf16_f32(uint16_t(xx.w & 0xFFFFu)), acc);
        acc = fmaf(bf16_f32(uint16_t(ww.w >> 16)),     bf16_f32(uint16_t(xx.w >> 16)),     acc);
    }
    acc = wave64_sum(acc);
    if (lid == 0) {
        const float v = acc * alpha;
        y[row] = accumulate ? f32_bf16_rne(bf16_f32(y[row]) + v) : f32_bf16_rne(v);
    }
}

// Fast gfx906 BF16 small-GEMM for M=2..8 (reads weight matrix ONCE for all M draft tokens!)
__global__ void k_bf16_gemv_m8(const uint16_t* __restrict__ x,
                               const uint16_t* __restrict__ w,
                               uint16_t* __restrict__ y,
                               int M, int N, int K, float alpha, int accumulate) {
    const int wid = threadIdx.x >> 6;
    const int lid = threadIdx.x & 63;
    const int row = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const uint16_t* wrow = w + size_t(row) * size_t(K);
    const int k8 = K >> 3;
    const uint4* wv = reinterpret_cast<const uint4*>(wrow);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (int i = lid; i < k8; i += 64) {
        const uint4 ww = wv[i];
        const float w0 = bf16_f32(uint16_t(ww.x & 0xFFFFu));
        const float w1 = bf16_f32(uint16_t(ww.x >> 16));
        const float w2 = bf16_f32(uint16_t(ww.y & 0xFFFFu));
        const float w3 = bf16_f32(uint16_t(ww.y >> 16));
        const float w4 = bf16_f32(uint16_t(ww.z & 0xFFFFu));
        const float w5 = bf16_f32(uint16_t(ww.z >> 16));
        const float w6 = bf16_f32(uint16_t(ww.w & 0xFFFFu));
        const float w7 = bf16_f32(uint16_t(ww.w >> 16));

        auto dot_row = [&](int m, float& acc) {
            if (m < M) {
                const uint4 xx = reinterpret_cast<const uint4*>(x + size_t(m) * size_t(K))[i];
                acc = fmaf(w0, bf16_f32(uint16_t(xx.x & 0xFFFFu)), acc);
                acc = fmaf(w1, bf16_f32(uint16_t(xx.x >> 16)),     acc);
                acc = fmaf(w2, bf16_f32(uint16_t(xx.y & 0xFFFFu)), acc);
                acc = fmaf(w3, bf16_f32(uint16_t(xx.y >> 16)),     acc);
                acc = fmaf(w4, bf16_f32(uint16_t(xx.z & 0xFFFFu)), acc);
                acc = fmaf(w5, bf16_f32(uint16_t(xx.z >> 16)),     acc);
                acc = fmaf(w6, bf16_f32(uint16_t(xx.w & 0xFFFFu)), acc);
                acc = fmaf(w7, bf16_f32(uint16_t(xx.w >> 16)),     acc);
            }
        };
        dot_row(0, a0); dot_row(1, a1); dot_row(2, a2); dot_row(3, a3);
        dot_row(4, a4); dot_row(5, a5); dot_row(6, a6); dot_row(7, a7);
    }

    auto store_row = [&](int m, float acc) {
        if (m < M) {
            acc = wave64_sum(acc);
            if (lid == 0) {
                const size_t idx = size_t(m) * size_t(N) + size_t(row);
                const float v = acc * alpha;
                y[idx] = accumulate ? f32_bf16_rne(bf16_f32(y[idx]) + v) : f32_bf16_rne(v);
            }
        }
    };
    store_row(0, a0); store_row(1, a1); store_row(2, a2); store_row(3, a3);
    store_row(4, a4); store_row(5, a5); store_row(6, a6); store_row(7, a7);
}

void launch_bf16_gemv_m(const uint16_t* x, const uint16_t* w, uint16_t* y,
                        int M, int N, int K, float alpha, int accumulate, hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    const dim3 grd((N + 3) / 4);
    const dim3 blk(256);
    if (M == 1) {
        hipLaunchKernelGGL(k_bf16_gemv_m1, grd, blk, 0, stream, x, w, y, N, K, alpha, accumulate);
    } else {
        hipLaunchKernelGGL(k_bf16_gemv_m8, grd, blk, 0, stream, x, w, y, M, N, K, alpha, accumulate);
    }
}

__global__ void k_bf16_gemv_to_f32_m8(const uint16_t* __restrict__ x,
                                      const uint16_t* __restrict__ w,
                                      float* __restrict__ y_f32,
                                      int M, int N, int K) {
    const int wid = threadIdx.x >> 6;
    const int lid = threadIdx.x & 63;
    const int row = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const int k8 = K >> 3;
    const uint4* wv = reinterpret_cast<const uint4*>(w + size_t(row) * size_t(K));

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (int i = lid; i < k8; i += 64) {
        const uint4 ww = wv[i];
        const float w0 = bf16_f32(uint16_t(ww.x & 0xFFFFu));
        const float w1 = bf16_f32(uint16_t(ww.x >> 16));
        const float w2 = bf16_f32(uint16_t(ww.y & 0xFFFFu));
        const float w3 = bf16_f32(uint16_t(ww.y >> 16));
        const float w4 = bf16_f32(uint16_t(ww.z & 0xFFFFu));
        const float w5 = bf16_f32(uint16_t(ww.z >> 16));
        const float w6 = bf16_f32(uint16_t(ww.w & 0xFFFFu));
        const float w7 = bf16_f32(uint16_t(ww.w >> 16));

        auto dot_row = [&](int m, float& acc) {
            if (m < M) {
                const uint4 xx = reinterpret_cast<const uint4*>(x + size_t(m) * size_t(K))[i];
                acc = fmaf(w0, bf16_f32(uint16_t(xx.x & 0xFFFFu)), acc);
                acc = fmaf(w1, bf16_f32(uint16_t(xx.x >> 16)),     acc);
                acc = fmaf(w2, bf16_f32(uint16_t(xx.y & 0xFFFFu)), acc);
                acc = fmaf(w3, bf16_f32(uint16_t(xx.y >> 16)),     acc);
                acc = fmaf(w4, bf16_f32(uint16_t(xx.z & 0xFFFFu)), acc);
                acc = fmaf(w5, bf16_f32(uint16_t(xx.z >> 16)),     acc);
                acc = fmaf(w6, bf16_f32(uint16_t(xx.w & 0xFFFFu)), acc);
                acc = fmaf(w7, bf16_f32(uint16_t(xx.w >> 16)),     acc);
            }
        };
        dot_row(0, a0); dot_row(1, a1); dot_row(2, a2); dot_row(3, a3);
        dot_row(4, a4); dot_row(5, a5); dot_row(6, a6); dot_row(7, a7);
    }

    auto store_row = [&](int m, float acc) {
        if (m < M) {
            acc = wave64_sum(acc);
            if (lid == 0) y_f32[size_t(m) * size_t(N) + size_t(row)] = acc;
        }
    };
    store_row(0, a0); store_row(1, a1); store_row(2, a2); store_row(3, a3);
    store_row(4, a4); store_row(5, a5); store_row(6, a6); store_row(7, a7);
}

void launch_bf16_gemv_to_f32(const uint16_t* x, const uint16_t* w, float* y_f32,
                             int M, int N, int K, hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    hipLaunchKernelGGL(k_bf16_gemv_to_f32_m8, dim3((N + 3) / 4), dim3(256), 0, stream, x, w, y_f32, M, N, K);
}

// ============================================================================
// 3. WHT128-HLUT4 Native gfx906 v_dot2_f32_f16 Kernels (4.125 bpw, 66 B/blk)
// ============================================================================

// 128-point unit-norm FWHT in LDS -> FP16 output ready for hardware fdot2
__global__ void k_wht128_bf16_to_f16(const uint16_t* __restrict__ x_bf16,
                                     uint16_t* __restrict__ x_rot_f16,
                                     int K) {
    const int m  = blockIdx.y;
    const int cb = blockIdx.x; // 0 .. K/128 - 1
    const int t  = threadIdx.x; // 0..63 (handles 2 elements per butterfly stage!)
    __shared__ float s[128];

    const uint16_t* src = x_bf16 + size_t(m) * size_t(K) + size_t(cb) * 128u;
    s[t]      = bf16_f32(src[t]);
    s[t + 64] = bf16_f32(src[t + 64]);
    __syncthreads();

    for (int len = 1; len < 128; len <<= 1) {
        const int block = t / len;
        const int j     = t - block * len;
        const int i0    = block * (len << 1) + j;
        const int i1    = i0 + len;
        const float a = s[i0];
        const float b = s[i1];
        __syncthreads();
        s[i0] = a + b;
        s[i1] = a - b;
        __syncthreads();
    }

    constexpr float kInvSqrt128 = 0.08838834764831845f;
    __half* dst = reinterpret_cast<__half*>(x_rot_f16 + size_t(m) * size_t(K) + size_t(cb) * 128u);
    dst[t]      = __float2half_rn(s[t] * kInvSqrt128);
    dst[t + 64] = __float2half_rn(s[t + 64] * kInvSqrt128);
}

void launch_wht128_bf16_to_f16(const uint16_t* x_bf16, uint16_t* x_rot_f16,
                               int M, int K, hipStream_t stream) {
    if (M <= 0 || K <= 0) return;
    hipLaunchKernelGGL(k_wht128_bf16_to_f16, dim3(K / 128, M), dim3(64), 0, stream, x_bf16, x_rot_f16, K);
}

// Native gfx906 v_dot2_f32_f16 WHT128-HLUT4 GEMV (M=1..8, 4 output rows/block, 66 B/block)
__global__ void k_hlut4_gemv_fdot2(const uint16_t* __restrict__ x_rot_f16,
                                   const uint8_t* __restrict__ w_blocks,
                                   uint16_t* __restrict__ y_bf16,
                                   int M, int N, int K, float alpha, int accumulate) {
    const int wid = threadIdx.x >> 6; // 0..3
    const int lid = threadIdx.x & 63; // 0..63 -> handles 1 byte (2 weights!) per 128-blk!
    const int row = blockIdx.x * 4 + wid;

    __shared__ __half s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = __float2half_rn(c_hlut4_f32[threadIdx.x]);
    __syncthreads();
    if (row >= N) return;

    const int nblk_c = K >> 7;
    const uint8_t* wrow = w_blocks + size_t(row) * size_t(nblk_c) * 66u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    using f16x2_t = _Float16 __attribute__((ext_vector_type(2)));

    for (int cb = 0; cb < nblk_c; ++cb) {
        const uint8_t* blk = wrow + size_t(cb) * 66u;
        const uint8_t nb   = blk[lid];
        const uint16_t sc_bits = uint16_t(blk[64]) | (uint16_t(blk[65]) << 8);
        const float sc = __half2float(*reinterpret_cast<const __half*>(&sc_bits));

        const _Float16 wl = static_cast<_Float16>(s_lut[nb & 0x0Fu]);
        const _Float16 wh = static_cast<_Float16>(s_lut[nb >> 4]);
        const f16x2_t w2  = {wl, wh};

        const int x_idx = cb * 128 + lid * 2;
        auto step_m = [&](int m, float& acc) {
            if (m < M) {
                const uint16_t* xp = x_rot_f16 + size_t(m) * size_t(K) + size_t(x_idx);
                f16x2_t x2;
                x2[0] = *reinterpret_cast<const _Float16*>(&xp[0]);
                x2[1] = *reinterpret_cast<const _Float16*>(&xp[1]);
                const float d2 = __builtin_amdgcn_fdot2(w2, x2, 0.0f, false);
                acc = fmaf(d2, sc, acc);
            }
        };
        step_m(0, a0); step_m(1, a1); step_m(2, a2); step_m(3, a3);
        step_m(4, a4); step_m(5, a5); step_m(6, a6); step_m(7, a7);
    }

    auto store_m = [&](int m, float acc) {
        if (m < M) {
            acc = wave64_sum(acc);
            if (lid == 0) {
                const size_t idx = size_t(m) * size_t(N) + size_t(row);
                const float v = acc * alpha;
                y_bf16[idx] = accumulate ? f32_bf16_rne(bf16_f32(y_bf16[idx]) + v) : f32_bf16_rne(v);
            }
        }
    };
    store_m(0, a0); store_m(1, a1); store_m(2, a2); store_m(3, a3);
    store_m(4, a4); store_m(5, a5); store_m(6, a6); store_m(7, a7);
}

void launch_hlut4_gemv_fdot2(const uint16_t* x_rot_f16, const uint8_t* w_hlut4_blocks,
                             uint16_t* y_bf16, int M, int N, int K, float alpha, int accumulate,
                             hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    hipLaunchKernelGGL(k_hlut4_gemv_fdot2, dim3((N + 3) / 4), dim3(256), 0, stream,
                       x_rot_f16, w_hlut4_blocks, y_bf16, M, N, K, alpha, accumulate);
}

__global__ void k_add_scaled_bf16(uint16_t* __restrict__ dst, const uint16_t* __restrict__ src,
                                  float scale, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_bf16_rne(fmaf(scale, bf16_f32(src[i]), bf16_f32(dst[i])));
}

void launch_add_scaled_bf16(uint16_t* dst, const uint16_t* src, float scale, int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    const int blk = 256;
    hipLaunchKernelGGL(k_add_scaled_bf16, dim3(int((n + blk - 1) / blk)), dim3(blk), 0, stream, dst, src, scale, n);
}

// Fast GPU argmax over [M, vocab] FP32 logits (1 block of 256 threads per token m)
__global__ void k_argmax_f32(const float* __restrict__ logits, int32_t* __restrict__ out_ids, int vocab) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row = logits + size_t(m) * size_t(vocab);

    float best_v = -1e38f;
    int best_i = 0;
    for (int i = tid; i < vocab; i += 256) {
        const float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float s_v[256];
    __shared__ int   s_i[256];
    s_v[tid] = best_v;
    s_i[tid] = best_i;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_v[tid + stride] > s_v[tid] || (s_v[tid + stride] == s_v[tid] && s_i[tid + stride] < s_i[tid])) {
                s_v[tid] = s_v[tid + stride];
                s_i[tid] = s_i[tid + stride];
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_ids[m] = s_i[0];
}

void launch_argmax_f32(const float* logits, int32_t* out_ids, int M, int vocab, hipStream_t stream) {
    if (M <= 0 || vocab <= 0) return;
    hipLaunchKernelGGL(k_argmax_f32, dim3(M), dim3(256), 0, stream, logits, out_ids, vocab);
}

} // namespace mi50
} // namespace usvg
