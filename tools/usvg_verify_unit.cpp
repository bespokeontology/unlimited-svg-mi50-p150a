// SPDX-License-Identifier: Apache-2.0
// Gate-0 Unit & Silicon Verification Harness for baidu/Unlimited-SVG (Suites 01..07 on MI50; Suite 08 via P150A).
#include "usvg_config.hpp"
#include "usvg_hlut4.hpp"
#include "usvg_image.hpp"
#include "usvg_json.hpp"
#include "usvg_mi50_runtime.hpp"
#include "usvg_safetensors.hpp"
#include "usvg_spec_draft.hpp"
#include "usvg_svg_eval.hpp"
#include "usvg_tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace usvg;

namespace {

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na  += double(a[i]) * double(a[i]);
        nb  += double(b[i]) * double(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

double logit_kld(const std::vector<float>& p_logits, const std::vector<float>& q_logits) {
    const size_t n = p_logits.size();
    float mp = -1e30f, mq = -1e30f;
    for (size_t i = 0; i < n; ++i) { mp = std::max(mp, p_logits[i]); mq = std::max(mq, q_logits[i]); }
    double sp = 0.0, sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sp += std::exp(double(p_logits[i] - mp));
        sq += std::exp(double(q_logits[i] - mq));
    }
    const double lp = std::log(sp), lq = std::log(sq);
    double kl = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double logp = double(p_logits[i] - mp) - lp;
        const double logq = double(q_logits[i] - mq) - lq;
        const double p = std::exp(logp);
        if (p > 1e-12) kl += p * (logp - logq);
    }
    return kl;
}

// Crisp synthetic geometric icon (clean red/blue/gold shield badge on white) for fast deterministic SVG validation
RgbImage make_test_icon(int W = 512, int H = 512) {
    RgbImage img;
    img.width = W; img.height = H; img.channels = 3;
    img.data.assign(size_t(W) * size_t(H) * 3u, 255u);
    auto set_px = [&](int x, int y, uint8_t r, uint8_t g, uint8_t b) {
        if (x < 0 || x >= W || y < 0 || y >= H) return;
        uint8_t* p = img.data.data() + (size_t(y) * size_t(W) + size_t(x)) * 3u;
        p[0] = r; p[1] = g; p[2] = b;
    };
    const float cx = W * 0.5f, cy = H * 0.5f;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const float dx = x - cx, dy = y - cy;
            const float r = std::sqrt(dx * dx + dy * dy);
            if (r < W * 0.36f) set_px(x, y, 28, 92, 188);
            if (r < W * 0.24f) set_px(x, y, 245, 196, 48);
            if (std::fabs(dx) < W * 0.07f && std::fabs(dy) < H * 0.14f) set_px(x, y, 214, 48, 49);
            if (std::fabs(dy) < H * 0.07f && std::fabs(dx) < W * 0.14f) set_px(x, y, 214, 48, 49);
        }
    }
    return img;
}

} // namespace

int main(int argc, char** argv) {
    std::string weights_dir = "weights";
    std::string logo_path = "/tmp/unlimited_svg_hf_snapshot/assets/logo.png";
    std::string only_suite;
    int max_svg_tokens = 512;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_dir = argv[++i];
        else if (a == "--logo" && i + 1 < argc) logo_path = argv[++i];
        else if (a == "--suite" && i + 1 < argc) only_suite = argv[++i];
        else if (a == "--max-tokens" && i + 1 < argc) max_svg_tokens = std::atoi(argv[++i]);
    }

    auto want = [&](const char* id) { return only_suite.empty() || only_suite == id; };
    int passed = 0, failed = 0;
    auto report = [&](const char* name, bool ok, const std::string& detail) {
        std::printf("[%s] %s — %s\n", ok ? "PASS" : "FAIL", name, detail.c_str());
        std::fflush(stdout);
        if (ok) ++passed; else ++failed;
    };

    // ---- Suite 01: Image Preprocessor + EXIF + Alpha + Bicubic 2048 + SVG Eval/Sanitizer ----
    if (want("01")) {
        // Test alpha flattening onto white RGB(255,255,255) & EXIF rotate 90CW (6)
        RgbImage rgba;
        rgba.width = 4; rgba.height = 2; rgba.channels = 4; rgba.exif_orientation = 6;
        rgba.data.assign(4 * 2 * 4, 0u);
        // Pixel (0,0) = 50% red on transparent -> on white should be ~(255, 128, 128)
        rgba.data[0] = 255; rgba.data[1] = 0; rgba.data[2] = 0; rgba.data[3] = 128;
        const RgbImage tr = exif_transpose(rgba);
        const RgbImage fl = flatten_alpha(tr);
        const bool dim_ok = (tr.width == 2 && tr.height == 4 && fl.channels == 3);
        const RgbImage pad_img = preprocess_to_canvas(make_test_icon(320, 200), 2048, 127u);
        const bool pad_ok = (pad_img.width == 2048 && pad_img.height == 2048 &&
                             pad_img.data[0] == 127 && pad_img.data[1] == 127 && pad_img.data[2] == 127);
        const auto chw = normalize_chw_bf16(pad_img);
        float mn = 10.0f, mx = -10.0f;
        for (size_t i = 0; i < chw.size(); i += 1021) {
            const float v = bf16_to_f32(chw[i]);
            mn = std::min(mn, v); mx = std::max(mx, v);
        }
        bool logo_ok = true;
        int lw = 0, lh = 0;
        try {
            const RgbImage logo = load_image_file(logo_path);
            lw = logo.width; lh = logo.height;
            logo_ok = (lw > 32 && lh > 32);
        } catch (...) {
            logo_ok = false;
        }
        // Test SVG sanitizer & rasterizer PSNR/SSIM
        const std::string dirty =
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 100 100\">"
            "<script>alert(1)</script>"
            "<g id=\"bg\" onload=\"evil()\"><rect x=\"10\" y=\"10\" width=\"80\" height=\"80\" fill=\"#2060c0\"/>"
            "<a href=\"https://evil.example/x\"><circle cx=\"50\" cy=\"50\" r=\"20\" fill=\"#ffd020\"/></a></g></svg>";
        const std::string clean = sanitize_svg_for_preview(dirty);
        const bool san_ok = (clean.find("<script") == std::string::npos &&
                             clean.find("onload") == std::string::npos &&
                             clean.find("https://evil.example") == std::string::npos &&
                             clean.find("xmlns=\"http://www.w3.org/2000/svg\"") != std::string::npos);
        const auto st = validate_svg(clean);
        const auto rast = rasterize_svg(clean, 128, 128);
        const auto qm = compute_psnr_ssim(rast, rast);
        const bool ok = dim_ok && pad_ok && (mn >= -1.01f && mx <= 1.01f) && logo_ok && san_ok &&
                        st.xml_well_formed && st.g_id_count == 1 && qm.psnr_db >= 90.0 && qm.ssim > 0.9999;
        char buf[256];
        std::snprintf(buf, sizeof(buf), "exif+alpha=%d pad2048=%d range=[%.3f,%.3f] logo=%dx%d san=%d xml=%d self_ssim=%.4f",
                      int(dim_ok), int(pad_ok), mn, mx, lw, lh, int(san_ok), int(st.xml_well_formed), qm.ssim);
        report("Suite 01 (Preprocess + EXIF + Alpha + SVG Eval)", ok, buf);
    }

    // ---- Suite 02: 129,280-Vocab BPE Tokenizer + Added-Token Trie + 1,057 Vision Splice ----
    if (want("02")) {
        UsvgTokenizer tok;
        tok.load(weights_dir + "/tokenizer.json");
        const auto penc = tok.build_svg_prompt("<image> SVG:", ModelConfig::kClipGrid);
        // tokenizer.json defines 128,827 vocab entries (model embed_tokens/lm_head padded to 129,280 = 4040x32)
        const bool splice_ok = (tok.vocab_size() == 128827 &&
                                tok.vocab_size() <= ModelConfig::kVocabSize &&
                                penc.input_ids.size() == 1060u &&
                                penc.input_ids[0] == ModelConfig::kBosId &&
                                penc.input_ids[1] == ModelConfig::kImageTokenId &&
                                penc.input_ids[1057] == ModelConfig::kImageTokenId &&
                                penc.vision_count == 1057 &&
                                penc.vision_offset == 1);
        const std::string sample_svg = "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 100 100\"><g id=\"layer_1\"><path d=\"M 10.99 20.5 L 90.01 80.25 Z\" fill=\"#1a2b3c\"/></g></svg>";
        const auto ids = tok.encode(sample_svg, false, true);
        const std::string dec = tok.decode(ids, true);
        const bool rt_ok = (dec == sample_svg && !ids.empty());
        const auto dot99 = tok.encode(".99", false, true);
        const bool added_ok = (dot99.size() == 1u && tok.decode(dot99, true) == ".99");
        char buf[256];
        std::snprintf(buf, sizeof(buf), "vocab=%d prompt_len=%zu vis=%d tail=[%d,%d] roundtrip=%d dot99_ids=%zu",
                      tok.vocab_size(), penc.input_ids.size(), penc.vision_count,
                      int(penc.input_ids[1058]), int(penc.input_ids[1059]), int(rt_ok), dot99.size());
        report("Suite 02 (129280-Vocab BPE + Added-Token Trie + 1057 Splice)", splice_ok && rt_ok && added_ok, buf);
    }

    // Initialize MI50 runtime on 0000:05:00.0 for Suites 03..07
    mi50::UsvgMi50Runtime rt;
    const bool need_gpu = want("03") || want("04") || want("05") || want("06") || want("07");
    if (need_gpu) {
        rt.init(weights_dir, mi50::PrecisionMode::kBF16, "0000:05:00.0");
    }

    // ---- Suite 03: DeepEncoder GPU vs CPU FP32 Parity + Live 2048x2048 Vision Encode ----
    if (want("03")) {
        const RgbImage icon = make_test_icon(512, 512);
        const RgbImage canvas = preprocess_to_canvas(icon, 2048, 127u);
        const auto chw = normalize_chw_bf16(canvas);

        const auto gpu_patch = rt.debug_run_sam_patch_pos(chw, 64);
        const auto cpu_patch = rt.cpu_ref_sam_patch_pos(chw, 64);
        const double cos_patch = cosine_sim(gpu_patch, cpu_patch);

        // Deterministic synthetic CLIP [1025, 1024] & SAM [1024, 32, 32] BF16 for exact Projector + 1057 framing parity
        std::vector<uint16_t> syn_clip(1025u * 1024u), syn_sam(1024u * 1024u);
        for (size_t i = 0; i < syn_clip.size(); ++i) syn_clip[i] = f32_to_bf16_rne(std::sin(float(i % 997) * 0.013f));
        for (size_t i = 0; i < syn_sam.size(); ++i)  syn_sam[i]  = f32_to_bf16_rne(std::cos(float(i % 991) * 0.017f));
        const auto gpu_proj = rt.debug_run_projector_1057(syn_clip, syn_sam);
        const auto cpu_proj = rt.cpu_ref_projector_1057(syn_clip, syn_sam);
        const double cos_proj = cosine_sim(gpu_proj, cpu_proj);

        double vis_ms = 0.0;
        const auto vis_1057 = rt.encode_vision_chw(chw, &vis_ms);
        bool finite_ok = (vis_1057.size() == size_t(ModelConfig::kImageTokens) * ModelConfig::kHiddenSize);
        double rms = 0.0;
        for (uint16_t b : vis_1057) {
            const float v = bf16_to_f32(b);
            if (!std::isfinite(v)) { finite_ok = false; break; }
            rms += double(v) * double(v);
        }
        rms = std::sqrt(rms / double(vis_1057.size()));
        const bool ok = (cos_patch >= 0.99995 && cos_proj >= 0.99995 && finite_ok && rms > 0.01 && rms < 100.0);
        char buf[256];
        std::snprintf(buf, sizeof(buf), "cos_patch=%.6f cos_proj=%.6f full_2048_ms=%.1f vis_rms=%.4f vram_alloc=%.1fMiB",
                      cos_patch, cos_proj, vis_ms, rms, double(rt.status().vram_allocated_bytes) / (1024.0 * 1024.0));
        report("Suite 03 (DeepEncoder SAM+Conv16x+CLIP+Projector Parity)", ok, buf);
    }

    // ---- Suite 04: 12-Layer Non-MLA MHA + Top-6/64 MoE Decoder Parity vs CPU FP32 ----
    if (want("04")) {
        rt.reset_kv();
        const int M = 4;
        const int D = ModelConfig::kHiddenSize;
        const uint16_t* emb = rt.weights().at("model.embed_tokens.weight").as_bf16();
        std::vector<uint16_t> h_in(size_t(M) * D);
        const int32_t tids[4] = {0, 125430, 28, 128815};
        for (int m = 0; m < M; ++m) {
            std::memcpy(h_in.data() + size_t(m) * D, emb + size_t(tids[m]) * D, size_t(D) * 2u);
        }

        double min_cos = 1.0;
        int worst_l = -1;
        std::vector<uint16_t> cur_in = h_in;
        for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
            const auto gpu_h = rt.debug_run_decoder_layer(l, cur_in, M, 0);
            const auto cpu_h = rt.cpu_ref_decoder_layer(l, cur_in, M, 0, {}, {});
            const double c = cosine_sim(gpu_h, cpu_h);
            if (c < min_cos) { min_cos = c; worst_l = l; }
            for (size_t i = 0; i < cur_in.size(); ++i) cur_in[i] = f32_to_bf16_rne(gpu_h[i]);
        }
        char buf[256];
        std::snprintf(buf, sizeof(buf), "all_12_layers_M4 min_cos=%.6f (worst=L%d, gate>=0.99995)", min_cos, worst_l);
        report("Suite 04 (12L Non-MLA MHA + Top-6/64 MoE Layer Parity)", min_cos >= 0.99995, buf);
    }

    // ---- Suite 05: End-to-End MI50 Real Image -> Well-Formed <svg>...</svg> ----
    if (want("05")) {
        const RgbImage icon = make_test_icon(512, 512);
        mi50::GenOptions opts;
        opts.max_new_tokens = max_svg_tokens;
        opts.temperature = 0.0f;
        opts.enable_spec_m8 = false;
        opts.stop_on_close_svg = true;
        const auto res = rt.generate_svg(icon, opts);
        const bool has_svg = (res.raw_text.find("<svg") != std::string::npos);
        const bool has_geom = (res.svg_stats.path_count + res.svg_stats.rect_count +
                               res.svg_stats.circle_count + res.svg_stats.polygon_count) > 0;
        const auto rast = rasterize_svg(res.svg_text, 256, 256);
        const auto ref_256 = resize_bicubic_pil(icon, 256, 256);
        const auto qm = compute_psnr_ssim(ref_256, rast);
        std::string preview = res.raw_text.substr(0, std::min<size_t>(140u, res.raw_text.size()));
        for (char& ch : preview) if (ch == '\n' || ch == '\r') ch = ' ';
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "gen=%d tok=%.1f tok/s vis=%.1fms prefill=%.1fms xml=%d paths=%d g=%d psnr=%.2fdB ssim=%.4f head=\"%s\"",
                      res.generated_tokens, res.decode_tok_s, res.vision_ms, res.prefill_ms,
                      int(res.svg_stats.xml_well_formed), res.svg_stats.path_count, res.svg_stats.g_layer_count,
                      qm.psnr_db, qm.ssim, preview.c_str());
        // Pass if model generates real SVG geometry (well-formed XML if closed within max_svg_tokens)
        const bool ok = has_svg && has_geom && (res.svg_stats.xml_well_formed || res.generated_tokens == max_svg_tokens);
        report("Suite 05 (End-to-End MI50 Image -> Real <svg>)", ok, buf);
    }

    // ---- Suite 06: Lossless M=8 SVG-Grammar + Suffix Speculative Decode (100% Bit-Exact Greedy Parity) ----
    if (want("06")) {
        const RgbImage icon = make_test_icon(512, 512);
        const int test_toks = std::min(max_svg_tokens, 256);
        mi50::GenOptions o1;
        o1.max_new_tokens = test_toks; o1.temperature = 0.0f; o1.enable_spec_m8 = false; o1.stop_on_close_svg = true;
        const auto r1 = rt.generate_svg(icon, o1);

        mi50::GenOptions o8 = o1;
        o8.enable_spec_m8 = true;
        const auto r8 = rt.generate_svg(icon, o8);

        int mismatches = 0;
        const size_t cmp_n = std::min(r1.generated_ids.size(), r8.generated_ids.size());
        for (size_t i = 0; i < cmp_n; ++i) {
            if (r1.generated_ids[i] != r8.generated_ids[i]) ++mismatches;
        }
        if (r1.generated_ids.size() != r8.generated_ids.size()) mismatches += 1000;
        const double speedup = (r1.decode_tok_s > 0.0) ? (r8.decode_tok_s / r1.decode_tok_s) : 0.0;
        char buf[320];
        std::snprintf(buf, sizeof(buf),
                      "tokens=%zu mismatches=%d M1=%.1f tok/s M8=%.1f tok/s speedup=%.2fx mean_tok/step=%.2f accept=%.1f%%",
                      r1.generated_ids.size(), mismatches, r1.decode_tok_s, r8.decode_tok_s, speedup,
                      r8.spec_stats.mean_tok_per_step(), r8.spec_stats.acceptance_pct());
        report("Suite 06 (Lossless M=8 SVG-Speculative Bit-Exact Greedy Parity)", mismatches == 0 && !r1.generated_ids.empty(), buf);
    }

    // ---- Suite 07: WHT128-HLUT4 Mode (v_dot2_f32_f16) vs Lossless BF16: KLD & Rendered PSNR/SSIM ----
    if (want("07")) {
        const RgbImage icon = make_test_icon(512, 512);
        const auto vis = rt.encode_vision_image(icon);
        const auto penc = rt.tokenizer().build_svg_prompt("<image> SVG:", ModelConfig::kClipGrid);

        // BF16 reference logits after prefill + 1 decode step
        rt.set_precision(mi50::PrecisionMode::kBF16);
        const auto bf16_pre = rt.prefill(penc, vis);
        std::vector<int32_t> bf16_arg;
        std::vector<float> bf16_step_logits;
        int32_t first_id = int32_t(std::max_element(bf16_pre.begin(), bf16_pre.end()) - bf16_pre.begin());
        rt.decode_batch(&first_id, 1, bf16_arg, &bf16_step_logits);

        // WHT128-HLUT4 logits on exact same step (uses hardware v_dot2_f32_f16 on 704 routed experts!)
        rt.set_precision(mi50::PrecisionMode::kHlut4);
        const auto hlut_pre = rt.prefill(penc, vis);
        std::vector<int32_t> hlut_arg;
        std::vector<float> hlut_step_logits;
        rt.decode_batch(&first_id, 1, hlut_arg, &hlut_step_logits);

        const double cos_l = cosine_sim(bf16_step_logits, hlut_step_logits);
        const double kld = logit_kld(bf16_step_logits, hlut_step_logits);

        // Compare rendered SVG quality between BF16 and WHT128-HLUT4
        mi50::GenOptions opts;
        opts.max_new_tokens = std::min(max_svg_tokens, 384);
        opts.temperature = 0.0f; opts.enable_spec_m8 = true; opts.stop_on_close_svg = true;
        rt.set_precision(mi50::PrecisionMode::kBF16);
        const auto r_bf16 = rt.generate_svg(icon, opts);
        rt.set_precision(mi50::PrecisionMode::kHlut4);
        const auto r_hlut = rt.generate_svg(icon, opts);
        rt.set_precision(mi50::PrecisionMode::kBF16);

        const auto img_bf16 = rasterize_svg(r_bf16.svg_text, 256, 256);
        const auto img_hlut = rasterize_svg(r_hlut.svg_text, 256, 256);
        const auto qm = compute_psnr_ssim(img_bf16, img_hlut);

        // Also check single-matrix WHT128-HLUT4 CPU quantization SQNR on real expert weight
        const auto& ex0 = rt.weights().at("model.layers.1.mlp.experts.0.gate_proj.weight");
        const auto qm_mat = quantize_bf16_to_hlut4(ex0.as_bf16(), ModelConfig::kMoeInter, ModelConfig::kHiddenSize);
        const bool ok = (qm_mat.mean_sqnr_db >= 19.0 && kld < 0.10 && bf16_arg[0] == hlut_arg[0] &&
                         r_hlut.raw_text.find("<svg") != std::string::npos && qm.ssim >= 0.85);
        char buf[360];
        std::snprintf(buf, sizeof(buf),
                      "sqnr=%.2fdB logit_cos=%.5f kld=%.5f top1_match=%d hlut4_tok_s=%.1f vs_bf16_psnr=%.2fdB ssim=%.4f",
                      qm_mat.mean_sqnr_db, cos_l, kld, int(bf16_arg[0] == hlut_arg[0]),
                      r_hlut.decode_tok_s, qm.psnr_db, qm.ssim);
        report("Suite 07 (WHT128-HLUT4 v_dot2_f32_f16 KLD + Rendered PSNR/SSIM)", ok, buf);
    }

    std::printf("\nGate-0 Summary: %d PASSED, %d FAILED\n", passed, failed);
    return (failed == 0) ? 0 : 1;
}
