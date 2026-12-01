<!-- SPDX-License-Identifier: Apache-2.0 -->

# `unlimited-svg-mi50-p150a` — Dual-Backend Pure-C++17/C++20 `gfx906` HIP & `2x` Tenstorrent Blackhole P150A Tensix L1 SRAM Engine for `baidu/Unlimited-SVG`

[![License: Apache-2.0](https://img.shields.io/badge/Code%20License-Apache--2.0-blue.svg)](LICENSE)
[![Upstream Weights: MIT](https://img.shields.io/badge/Weights%20License-MIT%20(Baidu%202026)-green.svg)](https://huggingface.co/baidu/Unlimited-SVG)
[![Language: Pure C++17 / C++20](https://img.shields.io/badge/Python%20Files-0%20(Pure%20C%2B%2B17%2FC%2B%2B20)-brightgreen.svg)](Makefile)

Built inside **the kitchen** by **bespoke ontology** in co-authorship with **Google DeepMind / Gemini (`Gemini Carbon` & `Gemini Neon`) & Antigravity**.

A **100% pure-C++17/C++20** (`0` Python files, `0` PyTorch, `0` vLLM, `0` `trust_remote_code`) dual-backend bare-metal inference engine, quantitative visual-fidelity benchmark suite, and interactive HTTP/SSE vectorization studio (`:8054`) for Baidu's MIT-licensed **`baidu/Unlimited-SVG`** (`3.34B` total / `~0.5B` active MoE image-to-SVG model: [Hugging Face](https://huggingface.co/baidu/Unlimited-SVG), [GitHub](https://github.com/baidu/Unlimited-SVG), [Project Page](https://unlimited-svg.github.io/)).

![Unlimited-SVG MI50 vs 2x Blackhole P150A Telemetry](artifacts/unlimited_svg_mi50_p150a_telemetry.png)

---

## Why Dual-Backend Bare-Metal Silicon (`MI50` + `2x Blackhole P150A`)?

Upstream `baidu/Unlimited-SVG` ships with `0` published throughput, XML-validity, or rasterized visual-fidelity benchmarks (as noted in independent day-one audits) and requires x86-64 NVIDIA `cudnn-cu13` + hand-patching `vllm==0.33.0` site-packages. Inspecting the checkpoint's exact `2,710`-tensor `safetensors` layout reveals two remarkable hardware alignments:

1. **Exact `32 × 32` Tensix Tile Alignment (`0` Tile Padding on Blackhole P150A):**
   Every tensor dimension in `baidu/Unlimited-SVG` — `hidden = 1280 = 40×32`, `head_dim = 128 = 4×32`, `TP2` heads `5 × 128 = 640 = 20×32`, Layer `0` dense MLP `6848 = 214×32` (`TP2 = 3424 = 107×32`), MoE shared `1792 = 56×32` (`TP2 = 896 = 28×32`), MoE routed `896 = 28×32` (`TP2 = 448 = 14×32`), and `vocab = 129280 = 4040×32` (`TP2 = 64640 = 2020×32`) — divides `32` cleanly with zero wasted tile lanes.
2. **100% of the `12`-Layer Non-Routed Spine Fits Inside Tensix L1 SRAM:**
   Across **`2x Tenstorrent Blackhole P150A`** (`1x2 TP2 FABRIC_1D`, `110` active cores/card = `153.01 MiB/card` / `306.03 MiB` aggregate L1 SRAM), **100% of all `12` layers' `QKV/O` projections, Layer `0` dense MLP, all `22` shared experts (`11 × 2`), RMSNorms, routers, plus `8` hot routed experts** stay permanently pinned inside **`109.33 MiB/card`** (`218.66 MiB` aggregate, `1,042,176 B / 1,459,200 B` per core) with persistent `MeshTrace` graphs, while all `704` routed experts + `32K` `BF16` KV cache + `TP2` `lm_head` take only **`3.32 GiB/card`** of `32 GiB` GDDR6 (`0 B` GPU VRAM required!).
3. **Co-Resident `865 MiB` HBM2 Isolation on `AMD Instinct MI50` (`gfx906`):**
   On `AMD Instinct MI50` (`0000:05:00.0`), the `gfx906` HIP engine runs **31/31 kernels at `ScratchSize == 0`** (`0` spills, `0` hardware trig, `0` `slc`, `8` real hardware `v_dot2_f32_f16` `WHT128-HLUT4` instructions) inside **`865.0 MiB` HBM2** co-resident alongside live frontier LLM services, streaming weights over 8-channel `AMD EPYC 7542` DDR4 (`512 GiB` ECC) without disturbing active GPU workloads.

---

## Live Silicon Results (`SB-M5-P2-192G` — `AMD EPYC 7542`, `512 GiB` DDR4 ECC)

All numbers below are measured live on bare-metal silicon and archived in [`artifacts/gate_unlimited_svg_v1_receipt.json`](artifacts/gate_unlimited_svg_v1_receipt.json).

### 1. Gate-0 Verification Suites (`8/8 PASS` on Live Silicon)

| Suite | Scope | Verified Live Silicon Result |
| :--- | :--- | :--- |
| **`make audit-gfx906`** | `mi50/usvg_kernels.hip` ISA audit | **`31/31` kernels `ScratchSize == 0`**, `0` spills, `0` hw trig, `0` `slc`, **`8` `v_dot2_f32_f16`**, max VGPR `31`, `0` `.py` files |
| **Suite 01** | EXIF + Alpha-to-White + Bicubic `2048×2048` + Sanitizer + 2×2 AA Rasterizer | **PASS** (`logo=2049×376`, `pad2048=1`, `range=[-1.000,1.000]`, `san=1`, `self_ssim=1.0000`) |
| **Suite 02** | `128,827`-Entry BPE + Added-Token Trie + `1,057` Vision Splice | **PASS** (`prompt_len=1,060`, `vis=1,057`, `tail=[125430,28]`, `roundtrip=1`, `".99"` 1-token match) |
| **Suite 03** | `DeepEncoder` (`SAM ViT-B` + `16× Conv2d` + `CLIP-L/14` + `MlpProjector`) vs CPU FP32 | **PASS** (`cos_patch=0.999997`, `cos_proj=0.999997`, `vram=865.0 MiB`, `714.0 MiB` free margin on `05:00.0`) |
| **Suite 04** | `12`-Layer Non-MLA MHA + Top-`6/64` MoE Decoder vs CPU FP32 | **PASS** (`all_12_layers_M4 min_cos = 0.999984`, worst `L11`, gate `>= 0.99995`) |
| **Suite 05** | End-to-End MI50 Image -> Validated & Rasterized `<svg>` | **PASS** (`xml=1`, `<g id>=4`, `<path>=4`, `PSNR=18.00 dB`, `SSIM=0.8943`) |
| **Suite 06** | Lossless `M=8` SVG-Grammar + Online Suffix Speculative Decode | **PASS** (`mismatches = 0`, 100% bit-exact greedy parity vs `M=1`) |
| **Suite 07** | `WHT128-HLUT4` (`v_dot2_f32_f16`) vs `BF16` Reference | **PASS** (`SQNR = 20.30 dB`, `kld = 0.00000`, `top1_match = 1`, `29.1 tok/s`, `SSIM = 0.9277`) |
| **Suite 08** | **`2x Blackhole P150A` (`1x2 TP2 FABRIC_1D`) Tensix L1 SRAM** | **PASS** (`109.33 MiB/card` L1, `3.32 GiB/card` GDDR6, `trace=1`, **`min_cos=0.999968`**, **`M=8 max_abs_diff=0`**, **`M=1 38.1 tok/s`**, **`M=8 verify 109.5 cand-tok/s`**) |

### 2. Four-Backend Comparison (`MI50 BF16` vs `MI50 WHT128-HLUT4` vs `2x Blackhole P150A` vs `Hybrid`)

| Backend Mode | GPU VRAM (`05:00.0`) | `2x P150A` L1 / GDDR6 | `DeepEncoder` (`2048² -> 1,057`) | Mean `M=1` Decode | Mean `M=8` Spec Decode | `1K / 5K / 10K / 20K` Steady Decode (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`--backend mi50 --precision bf16`** | `865.0 MiB` (co-resident) | `0 B` / `0 B` | `10.30 s` | `11.29 tok/s` | `11.55 tok/s` | `11.1 / 6.0 / 10.7 / 8.5` |
| **`--backend mi50 --precision hlut4`** | `865.0 MiB` (co-resident) | `0 B` / `0 B` | `10.26 s` | `23.03 tok/s` | **`26.17 tok/s`** (peak `29.9`) | `24.6 / 8.8 / 8.8 / 8.8` |
| **`--backend p150` (`2x Blackhole P150A`)** | **`0 B`** | **`109.33 MiB` / `3.32 GiB` per card** | `26.42 s` | **`25.25 tok/s`** (`38.1` short-KV) | **`25.60 tok/s`** (`109.5` cand-tok/s) | **`28.3 / 26.7 / 24.5 / 17.6`** |
| **`--backend hybrid` (MI50 Vision + P150A L1)** | `865.0 MiB` (vision only) | **`109.33 MiB` / `3.32 GiB` per card** | **`10.35 s`** | **`24.79 tok/s`** | **`25.13 tok/s`** (peak `26.8`) | **`26.3 / 25.2 / 23.9 / 19.8`** |

> **Co-Resident MI50 Isolation & Long-Context Advantage (`10K–20K` Tokens):** `mi50 (BF16)` and `mi50 (WHT128-HLUT4)` above were measured in co-resident **`865.0 MiB` HBM2** mode on `0000:05:00.0` alongside a live **`300B` `ERNIE 5.5`** instance (`:8052`, `gpu_kv_cap = 3,584`, leaving `714.0 MiB` untouched free margin on `05:00.0`). Because `2x Blackhole P150A` pins 100% of the `12`-layer non-routed spine inside **`109.33 MiB/card` Tensix L1 SRAM** plus all `704` routed experts and `32K` KV inside **`3.32 GiB/card` GDDR6** (`0 B` GPU VRAM, zero PCIe weight streaming), `2x Blackhole P150A` pulls **`2.78x` ahead at `10K` tokens** (`24.5 tok/s` vs `8.8 tok/s`) and **`2.25x` ahead at `20K` tokens** (`19.8 tok/s` hybrid / `17.6 tok/s` standalone).
>
> **Companion `bespoke ontology` Releases:**
> - Co-resident bare-metal `300B` `ERNIE 5.5` engine (`5x MI50` + `2x Blackhole P150A` `1M`-context Wave-17): [`bespokeontology/ernie55-flash-preview-wht128-hlut4` (`v1.9.0-wave17-sram-512g-overnight`)](https://github.com/bespokeontology/ernie55-flash-preview-wht128-hlut4/releases/tag/v1.9.0-wave17-sram-512g-overnight)
> - Companion Cloud TPU Trillium (`v6e-1` / `v6e-8`) & 1-Click Colab runtime pairing with this bare-metal C++ stack: `bespokeontology/unlimited-svg-tpu`

### 3. Seven-Category Structural & Visual Fidelity + Committed `.svg` Samples (`examples/`)

Every generated `.svg` file below is sanitized and committed directly under [`examples/`](examples/) so readers can inspect the raw semantic `<g id="...">`, `<linearGradient>`, `<pattern>`, `<use>`, and `<path>` geometry directly on GitHub:

| Category | Sample File | Tokens | XML Valid | `<g id>` / `<path>` | PSNR (dB) | SSIM | Highlights of Generated Geometry |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Upstream Baidu Logo** (`assets/logo.png`, `2049×376`) | [`examples/upstream_logo_full.svg`](examples/upstream_logo_full.svg) | `1,841` | **PASS** | `8` / `24` | **`25.54 dB`** | **`0.9850`** | Traces `Baidu` wordmark, blue paw print (`baidu-globe-rays`), Chinese `百度`, hexagonal gradient `ERNIE` emblem, and `ERNIE` wordmark |
| **Natural Scene** (Mountain Sunset) | [`examples/p150_mountain_scene.svg`](examples/p150_mountain_scene.svg) | `357` | **PASS** | `5` / `5` | **`26.30 dB`** | **`0.9729`** | `sky-shading` & `water-shading` `<linearGradient>`, `sun`, `distant-mountains`, `foreground-mountain`, `sea` |
| **Geometric Icon** (Shield/Cross) | [`examples/p150_shield_icon.svg`](examples/p150_shield_icon.svg) | `211` | **PASS** | `4` / `4` | **`25.40 dB`** (`30.11` HLUT4) | **`0.9608`** (`0.9852` HLUT4) | Clean concentric arc paths (`outer-ring`, `inner-disc`, `medical-cross`) |
| **CAD / Schematic** (6-Bolt Flange) | [`examples/p150_cad_flange.svg`](examples/p150_cad_flange.svg) | `460` | **PASS** | `8` / `6` | **`22.39 dB`** (`23.20` Hybrid) | **`0.9017`** (`0.9112` Hybrid) | Synthesizes `<pattern id="drafting-grid">`, reusable `<g id="mounting-hole">` with 6 `<use>` bolt holes, `fill-rule="evenodd"` frame, and `red-crosshair` |
| **Data Chart** (6-Series Bar Chart) | [`examples/p150_bar_chart.svg`](examples/p150_bar_chart.svg) | `320` | **PASS** | `5` / `12` | `15.40 dB` | **`0.8721`** | `horizontal-gridlines`, `first-data-series`, `second-data-series`, `chart-axes` (byte-identical between MI50 & P150A!) |
| **Architecture Diagram** (3-Tier Flow) | [`examples/p150_arch_diagram.svg`](examples/p150_arch_diagram.svg) | `322` | **PASS** | `5` / `9` | `10.32 dB` | `0.6474` | `hierarchy-connectors`, `root-node`, `branch-nodes`, `leaf-node` (byte-identical between MI50 & P150A!) |
| **UI Dashboard** (`16:10` Aspect) | [`examples/p150_ui_dashboard.svg`](examples/p150_ui_dashboard.svg) | `462` | **PASS** | `10` / `10` | `7.11 dB`\* | `0.5831`\* | Preserves exact `16:10` letterbox bounds (`y=192..832`) across `top-bar`, `sidebar-menu`, `cards`, `card-content`, `content-panel` |

*\*Note on `16:10` non-square rasterized scoring:* `Unlimited-SVG` faithfully preserves `16:10` aspect ratio on a `1024×1024` canvas (`y=192..832`); earlier batch scoring compared against stretched `1:1` targets, whereas aspect-preserved evaluation (as used on `upstream_logo_full`: **`25.54 dB` / `0.9850 SSIM`**) matches the true canvas coordinate system.

### 4. Dense `10,000+`-Token Long-Horizon SVG Case

To stress `baidu/Unlimited-SVG` past the `10,000`-token regime highlighted in upstream's overview, we ran a dense non-repeating `1024×1024` topographic-contour + 48-instrument collage ([`examples/dense_10k_input.png`](examples/dense_10k_input.png)) on both backends:

| Metric | Live Measured Silicon Result |
| :--- | :--- |
| **Raw Output Sample** | [`examples/dense_10k_schematic.svg`](examples/dense_10k_schematic.svg) (`24,533 B`, `11,000` tokens, zero repetition loops at `temperature = 0.65`, `top_p = 0.95`) |
| **Semantic Geometry Emitted** | **`29`** `<g id="...">` layers (`terrain-flow`, `terrain-highlights`, `lower-left-square`, `lower-center-panel`, ...), **`147`** `<path>` cubic-Bezier contours & panels, **`31`** `<circle>` emblems, **`15`** `<use>` primitives |
| **Greedy vs. Natural-Scene Temperature** | Confirms Baidu's upstream recommendation on live silicon: greedy `temperature = 0.0` triggers repetitive `<use>` loops on organic contours, whereas `temperature = 0.65` eliminates loops across all `11,000` tokens |
| **Long-Context Throughput (`10K+`)** | **`2x Blackhole P150A` (`24.0 tok/s` over `12,500` tokens, `24.5 tok/s` steady @ `10K`)** vs. co-resident **`MI50 WHT128-HLUT4` (`10.2 tok/s` average over `11,000` tokens past `gpu_kv_cap = 3,584`)** |

### 5. Co-Resident Hardware Isolation & Live Service Verification

Verified simultaneously on `SB-M5-P2-192G` after completing all `MI50` and `2x Blackhole P150A` sweeps:
- **Live `:8052 <-> p150_ernie55_worker` forward completion ping (`ERNIE-5.5-Flash-Preview-WHT128-HLUT4`):** `p150_attached = true`, `ddr4_expert_spill_bytes = 0`, `kvblk_ddr4_used = 272`, real completion tokens generated at **`57.90 tok/s`** (`spec_accepted = 13/18`, `ttft = 335.4 ms`).
- **Live `:8054` (`unlimited_svg_fe`, `0000:05:00.0`):** `865.0 MiB` HBM2 allocated (`714.0 MiB` free safety margin remaining on `05:00.0`), `HTTP 200` on `/`, `/health`, and live `POST /v1/svg/convert`.
- **Hardware Health:** `AER_TOTAL = 0`, `EDAC_UE = 0`.

---

## Build, Audit & Run (100% Pure C++17 / C++20, Zero Python)

### 1. Build All 6 Binaries (`-Wall -Wextra -Werror`)

```bash
# Build MI50 gfx906 HIP runtime, unit verifier, :8054 HTTP/SSE studio, benchmark, chart generator, and 10-layer Zero-PII verifier
make all

# Audit gfx906 ISA (requires 0 nonzero scratch, 0 spills, 0 hw trig, 0 slc, 0 .py files)
make audit-gfx906

# Build 2x Tenstorrent Blackhole P150A (1x2 TP2 FABRIC_1D) C++20 TT-Metalium worker
make p150
```

### 2. Run Gate-0 Silicon Verification Suites

```bash
# MI50 gfx906 Gate-0 Suites 01..07 (isolated to 0000:05:00.0)
HIP_VISIBLE_DEVICES=3 ./bin/usvg_verify_unit --weights ./weights

# 2x Blackhole P150A Gate-0 Suite 08 (100% 12L L1 SRAM spine + 8 hot experts + MeshTrace)
bash scripts/run_p150_usvg_window.sh ./bin/p150_unlimited_svg_worker --weights ./weights --self-test
```

### 3. Launch the Interactive `:8054` Vectorization Studio & API

```bash
# Start live HTTP/SSE studio on 127.0.0.1:8054 (isolated to MI50 0000:05:00.0; supports --backend mi50|p150|hybrid)
bash scripts/start_unlimited_svg_fe.sh
```

- **Browser Studio UI:** `http://127.0.0.1:8054/` (drag-and-drop PNG/JPEG upload, preset selector `CAD 0.0` vs `Natural Scene 0.6`, live SSE `<svg>` streaming, XSS-safe preview, layer `<g id>` / `<path>` counter, 1-click `.svg` download).
- **Endpoints:**
  - `GET /health` — backend status, PCI bus ID / P150A L1 SRAM telemetry, precision mode, active request count.
  - `POST /v1/svg/convert` — direct image-to-SVG conversion (multipart/raw image or JSON base64).
  - `POST /v1/chat/completions` — OpenAI vision-compatible endpoint (`image_url` data URI + SSE streaming).

### 4. Re-Run the 10-Layer Zero-PII & Binary Hygiene Gate

```bash
./bin/unlimited_svg_sanitize_verifier . --mode workspace
```

---

## Architecture & Repository Layout

- [`docs/ARCHITECTURE_EXACT.md`](docs/ARCHITECTURE_EXACT.md) — Complete tensor-by-tensor audit of all `2,710` `BF16` tensors (`DeepEncoder` `SAM ViT-B` + `16× Conv2d` + `CLIP-L/14` + `MlpProjector`, `12`-layer non-MLA MHA + Top-`6/64` MoE, byte budgets, and `32×32` tile alignment).
- `src/` — Pure-C++17 zero-dependency core: `usvg_config.hpp`, `usvg_json.hpp`, `usvg_safetensors.hpp`, `usvg_image.hpp`, `usvg_tokenizer.{hpp,cpp}`, `usvg_spec_draft.hpp`, `usvg_hlut4.hpp`, `usvg_svg_eval.hpp`, `usvg_p150_client.hpp`.
- `mi50/` — Zero-scratch `gfx906` HIP kernels (`usvg_kernels.{hpp,hip}`) and co-resident HBM2/DDR4 runtime (`usvg_mi50_runtime.{hpp,cpp}`).
- `p150/` — Lock-free `/dev/shm` IPC header (`usvg_p150_shm.hpp`), `2x` Blackhole P150A `FABRIC_1D` L1-SRAM worker (`p150_unlimited_svg_worker.cpp`), and offline C++20 TT-Metalium build script (`build.sh`).
- `tools/` — `usvg_verify_unit.cpp`, `unlimited_svg_fe.cpp`, `unlimited_svg_bench.cpp`, `unlimited_svg_chart_gen.cpp`, `unlimited_svg_sanitize_verifier.cpp`.
- `scripts/` — `start_unlimited_svg_fe.sh`, `run_p150_usvg_window.sh`, `run_p150_bench_suite.sh`.
- `examples/` — Live-generated, sanitized `.svg` outputs across all benchmark categories plus `upstream_logo_full.svg` and the `10K+`-token dense case.
- `artifacts/` — Signed silicon benchmark receipt (`gate_unlimited_svg_v1_receipt.json`) and strict `IHDR/IDAT/IEND`-only 4-panel telemetry chart (`unlimited_svg_mi50_p150a_telemetry.png`).

---

## Licensing & Attribution

- **Engine, Kernels & Tooling:** Licensed under the **Apache License, Version 2.0** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE), [`CITATION.cff`](CITATION.cff)) by **bespoke ontology (`the kitchen`)** and **Google DeepMind / Gemini (`Gemini Carbon` & `Gemini Neon`) & Antigravity**.
- **Upstream Model Weights & Specification:** [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) (`Copyright (c) 2026 Baidu`, **MIT License**). Weights are downloaded directly from upstream Hugging Face and are not bundled in this repository.
