<!-- SPDX-License-Identifier: Apache-2.0 -->

# Exact Architecture Audit — `baidu/Unlimited-SVG` (`3.34B` Total / `~0.5B` Active MoE)

Verified directly against `model-00001-of-000001.safetensors` (`6,672,547,088 B` total, `334,600 B` JSON header, `2,710` `BF16` tensors, `"__metadata__"` absent / `null`), `config.json`, `processor_config.json`, `tokenizer.json`, and the read-only upstream modeling definitions.

## 1. Workstation Baseline (`SB-M5-P2-192G` — Stage 0)

- **Host:** `AMD EPYC 7542` (`32C/64T`), `512 GiB` (`503 GiB` usable) 8-channel `3200 MT/s` ECC DDR4 (`D18F0x110 = 0x0000003B`, `262 GiB` available, `34 GiB` `/dev/shm` free after staging `/dev/shm/unlimited_svg_weights_ddr4` = `6.3 GiB`).
- **MI50 Mapping (`rocm-smi --showbus`):**
  - `GPU[0]` `0000:C7:00.0` (`32 GiB`), `GPU[1]` `0000:85:00.0` (`16 GiB`), `GPU[2]` `0000:88:00.0` (`32 GiB`), **`GPU[3]` `0000:05:00.0` (`16 GiB`, target isolation device — verified by PCI bus ID `0000:05:00.0`, `1,208 MiB` free while `:8052` is co-resident)**, `GPU[4]` `0000:08:00.0` (`32 GiB`).
  - Dynamic VRAM budgeting (`hipMemGetInfo`): pins all `6.67 GB` `BF16` weights in HBM2 when `free >= 9.5 GiB` (standalone), or automatically operates in co-resident streaming mode (`<= 768 MiB` HBM2 cap, leaving `>= 440 MiB` free safety margin for live `:8052` + Wayland) over pinned 8-channel `/dev/shm/unlimited_svg_weights_ddr4` (`13.62 GB/s` concurrent H2D on `05:00.0`).
- **Blackhole P150A (`41:00.0` + `0a:00.0`):** `2x 32 GiB` GDDR6 (`64 GiB` aggregate) + `2x 110` active `FABRIC_1D` Tensix cores (`1,459,200 B/core` = `153.01 MiB/card`, `306.03 MiB` aggregate over `4x 800G` QSFP-DD).
- **Hardware Health:** `AER_TOTAL = 0`, `EDAC_UE = 0`.

## 2. Input Canvas & Tokenizer Exact Specification

1. **Image Preprocessor (`src/usvg_image.hpp`):**
   - Apply EXIF orientation transpose (`1..8`).
   - Composite alpha onto solid white `RGB(255, 255, 255)` (`flatten_alpha`).
   - Aspect-preserving bicubic `ImageOps.pad(..., (2048, 2048), color=(127, 127, 127))` (`base_size = 2048`, `image_size = 2048`, `crop_mode = False`).
   - Normalize `uint8 -> float32 -> BF16`: `(px / 255.0 - 0.5) / 0.5` (`mean = (0.5, 0.5, 0.5)`, `std = (0.5, 0.5, 0.5)`).
2. **Tokenizer (`src/usvg_tokenizer.hpp` / `.cpp`):**
   - `vocab_size = 129,280` (BPE with `merges` stored as 2-element string arrays, `added_tokens` containing both special tokens and literal SVG/numeric tokens such as `".99"`..`".00"`).
   - Special IDs: `bos_id = 0` (`<｜begin▁of▁sentence｜>`), `eos_id = 1` (`<｜end▁of▁sentence｜>`), `pad_id = 2` (`<｜▁pad▁｜>`), `image_token_id = 128815` (`<image>`), `<|User|> = 128825`, `<|Assistant|> = 128826`.
   - 3-stage `Sequence` pre-tokenizer (`Split(\p{N}{1,3})`, `Split([一-龥぀-ゟ゠-ヿ]+)`, `Split(regex)`, `ByteLevel(add_prefix_space=false)`).
   - Default upstream prompt (`infer_hf.py` / `infer_vllm.py`, `sft_format = 'plain'`): `"<image> SVG:"` (also supports `"<image>\nSVG:"`).
   - Vision splice layout at `2048 × 2048` (`patch_size = 16`, `downsample_ratio = 4`, `num_queries = 32`):
     - `[BOS (0)]` + **`1,057` × `image_token_id (128815)`** (`32` rows × (`32` spatial tokens + `1` `image_newline`) + `1` trailing `view_seperator`) + `encode(" SVG:", add_special_tokens=false)` (`[125430, 28]`).
     - Total prefill length for `"<image> SVG:"`: **`1 + 1,057 + 2 = 1,060` tokens**.

## 3. Exact Vision Encoder (`DeepEncoder`: `2048 × 2048 -> 1,057 × 1,280`)

### 3.1 `SAM ViT-B` (`model.sam_model.*`)
- `patch_embed.proj`: Conv2d `(3 -> 768, k=16, s=16, bias=true)` -> `[1, 128, 128, 768]`.
- `pos_embed`: stored `[1, 64, 64, 768]` `BF16` -> bicubic (`antialias=true`, `align_corners=false`) interpolated in FP32 to `[1, 128, 128, 768]`, cast to `BF16`, added to patch embeddings.
- `12` transformer blocks (`blocks.0..11`, `dim = 768`, `heads = 12`, `head_dim = 64`, `mlp_dim = 3072`, `LayerNorm eps = 1e-6`, `GELU` exact erf):
  - Window attention (`window_size = 14`, padded `128 -> 140 = 10×10` windows of `196` tokens) on layers `{0, 1, 3, 4, 6, 7, 9, 10}`, with `rel_pos_h` / `rel_pos_w` `[27, 64]`.
  - Global attention (`128 × 128 = 16,384` tokens) on layers `{2, 5, 8, 11}`, with `rel_pos_h` / `rel_pos_w` `[127, 64]` linearly interpolated (`align_corners=false`) to `[255, 64]`.
  - Attention score per `(qh, qw) -> (kh, kw)`: `q·k / sqrt(64) + dot(q, Rh[qh - kh + H - 1]) + dot(q, Rw[qw - kw + W - 1])` (computed online in FlashAttention without materializing `16384 × 16384`).
- `neck`:
  - `neck.0`: Conv2d `768 -> 256`, `k=1, s=1, bias=false`
  - `neck.1`: `LayerNorm2d(256, eps=1e-6)`
  - `neck.2`: Conv2d `256 -> 256`, `k=3, s=1, p=1, bias=false`
  - `neck.3`: `LayerNorm2d(256, eps=1e-6)`
- `16x` spatial downsampler:
  - `net_2`: Conv2d `256 -> 512`, `k=3, s=2, p=1, bias=false` -> `[1, 512, 64, 64]`
  - `net_3`: Conv2d `512 -> 1024`, `k=3, s=2, p=1, bias=false` -> **`[1, 1024, 32, 32]`** (`global_features_1`)

### 3.2 `CLIP-L/14` (`model.vision_model.*`)
- Takes `patch_embeds = global_features_1` directly (`[1, 1024, 32, 32]` flattened to `[1, 1024, 1024]`, bypassing `embeddings.patch_embedding.weight`).
- Prepends `embeddings.class_embedding` (`[1024]`) -> `[1, 1025, 1024]`.
- Adds `embeddings.position_embedding.weight` (`[257, 1024]` = `1` CLS + `16×16` grid bicubic `antialias=true` interpolated to `32×32` -> `[1025, 1024]`).
- Applies `pre_layrnorm` (`LayerNorm(1024, eps=1e-5)`).
- Runs `24` transformer layers (`transformer.layers.0..23`, `dim = 1024`, `heads = 16`, `head_dim = 64`, `ffn = 4096`, `LayerNorm eps = 1e-5`, `quick_gelu(x) = x * sigmoid(1.702 * x)`, bidirectional full attention over `1,025` tokens) -> `global_features_2` (`[1, 1025, 1024]`).

### 3.3 `MlpProjector` & `1,057`-Token Framing
- Concatenation order (exact match to `modeling_unlimitedsvg.py:476`):
  `cat([global_features_2[:, 1:], global_features_1.flatten(2).permute(0, 2, 1)], dim=-1)` -> `[1, 1024, 2048]` (`CLIP` first `1,024`, `SAM` second `1,024`).
- `model.projector.layers`: Linear `2048 -> 1280` (`weight [1280, 2048]`, `bias [1280]`) -> `[32, 32, 1280]`.
- Append `model.image_newline` (`[1280]`) to each of `32` rows -> `[32, 33, 1280]` flattened to `[1056, 1280]`, then append `model.view_seperator` (`[1280]`) -> **`[1057, 1280]`**.

## 4. Exact `12`-Layer Language Decoder (`DeepseekV2Model`, `use_mla = false`)

| Parameter | Exact Value | Tensor Name / Alignment (`32×32` Tensix / `128` WHT) |
| :--- | :--- | :--- |
| `num_hidden_layers` | `12` (`L0` dense, `L1..L11` MoE) | `model.layers.{0..11}.*` |
| `hidden_size` | `1,280` | `40 × 32`, `10 × 128` |
| `num_attention_heads` / `num_key_value_heads` | `10` / `10` (`head_dim = 128`, `LlamaAttention` MHA) | `q/k/v/o_proj [1280, 1280]`; `TP2` = `5` Q & `5` KV heads (`640 = 20 × 32`/card) |
| `RoPE` | Standard NeoX half-split `rotate_half`, `rope_theta = 10000.0`, `rope_scaling = null` | `LlamaAttention` (`use_mla = false`) |
| `RMSNorm` | `eps = 1e-6`, FP32 variance -> `weight * cast_bf16(x * rsqrt(var + eps))` | `input_layernorm`, `post_attention_layernorm`, `model.norm` |
| Layer `0` Dense MLP | `SwiGLU` `1280 -> 6848 -> 1280` (`bias = false`) | `6848 = 214 × 32` (`TP2` = `3424 = 107 × 32`/card) |
| Layers `1..11` MoE Router | `gate.weight [64, 1280]`, FP32 `softmax`, `topk_method = greedy`, `k = 6`, `norm_topk_prob = false`, `routed_scaling_factor = 1.0` | `model.layers.{1..11}.mlp.gate.weight` |
| Layers `1..11` Routed Experts | `64` experts × `SwiGLU(1280 -> 896 -> 1280)` (`704` total) | `896 = 28 × 32 = 7 × 128` (`TP2` = `448 = 14 × 32`/card) |
| Layers `1..11` Shared Experts | Pre-fused `2` shared experts: `SwiGLU(1280 -> 1792 -> 1280)` | `1792 = 56 × 32 = 14 × 128` (`TP2` = `896 = 28 × 32`/card) |
| Embeddings & LM Head | `embed_tokens [129280, 1280]`, `lm_head [129280, 1280]` (`tie_word_embeddings = false`) | `129280 = 4040 × 32` (`TP2` = `64640 = 2020 × 32`/card) |
| Context & Generation | `max_position_embeddings = 32,768`, `max_new_tokens = 30,000` | `KV` = `12L × 2 × 10 × 128 × 2 B = 61,440 B/tok` (`~1.88 GiB` @ `32K`; `~0.94 GiB/card` under `TP2`) |

## 5. Exact Byte Budget (All `2,710` Tensors = `6,672,212,480 B` Payload)

- **`DeepEncoder` (`SAM ViT-B` + `neck`/`net_2`/`net_3` + `CLIP-L/14` + `MlpProjector`):** `~796 MiB` `BF16` total (`SAM` `~183 MiB` + `CLIP-L/14` `~608 MiB` + `Projector` `~5 MiB`).
- **`12`-Layer Non-Routed Decoder Spine (`QKV/O` + `L0` Dense + `11L` Shared Experts + `Norms/Routers`):**
  - `12L` `QKV/O`: `12 × 4 × 1280 × 1280 × 2 B = 150.00 MiB` `BF16` (`~75.0 MiB` `BFP8_b` total = **`~37.5 MiB/card` `TP2`**).
  - `L0` Dense (`6848`): `3 × 6848 × 1280 × 2 B = 50.16 MiB` `BF16` (`~25.1 MiB` `BFP8_b` total = **`~12.5 MiB/card` `TP2`**).
  - `11L` Shared Experts (`1792`): `11 × 3 × 1792 × 1280 × 2 B = 144.38 MiB` `BF16` (`~72.2 MiB` `BFP8_b` total = **`~36.1 MiB/card` `TP2`**).
  - `Norms + Routers`: `~1.80 MiB` `BF16`.
  - **Total `12`-Layer Non-Routed Spine:** `346.3 MiB` `BF16` (`~173.2 MiB/card` `TP2` in `BF16`, **`~87.9 MiB/card` `TP2` in `BFP8_b`** -> fits `100%` inside `153.01 MiB/card` Blackhole P150A Tensix L1 SRAM alongside `~6 MiB` `M=1..8` activations + top `16` hottest routed experts!).
- **All `704` Routed Experts (`11 × 64`):** `704 × 3 × 896 × 1280 × 2 B = 4,620.00 MiB` (`4.51 GiB` `BF16` total = `2.26 GiB/card` `TP2`; **`~1.17 GiB` total** in `WHT128-HLUT4`).
- **Token Embeddings + LM Head:** `2 × 129,280 × 1,280 × 2 B = 631.25 MiB` `BF16` (`315.6 MiB` each; `157.8 MiB/card` `TP2`).
