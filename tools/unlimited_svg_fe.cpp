// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 HTTP/SSE Server & Live Vector Studio for baidu/Unlimited-SVG (port 8054).
// Supports --backend mi50 (co-resident on 0000:05:00.0), --backend p150 (2x Blackhole P150A L1 SRAM),
// and --backend hybrid (MI50 DeepEncoder + 2x Blackhole P150A L1-SRAM Decoder).
// Endpoints: GET / (Live Vector Studio), GET /health, GET /v1/models,
//            POST /v1/svg/convert, POST /v1/chat/completions (OpenAI multimodal SSE + JSON).
#include "usvg_config.hpp"
#include "usvg_image.hpp"
#include "usvg_json.hpp"
#include "usvg_mi50_runtime.hpp"
#include "usvg_p150_client.hpp"
#include "usvg_svg_eval.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace usvg;

namespace {

volatile sig_atomic_t g_stop = 0;
void on_sig(int) { g_stop = 1; }

// Pure-C++17 Base64 decoder (handles data:image/...;base64,... URIs cleanly)
std::vector<uint8_t> base64_decode(const std::string& in) {
    static const int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    size_t start = 0;
    const size_t comma = in.find("base64,");
    if (comma != std::string::npos) start = comma + 7u;
    std::vector<uint8_t> out;
    out.reserve((in.size() - start) * 3u / 4u);
    uint32_t val = 0;
    int valb = -8;
    for (size_t i = start; i < in.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(in[i]);
        if (c == '=') break;
        const int d = kDec[c];
        if (d < 0) continue;
        val = (val << 6) | uint32_t(d);
        valb += 6;
        if (valb >= 0) {
            out.push_back(uint8_t((val >> valb) & 0xFFu));
            valb -= 8;
        }
    }
    return out;
}

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        const ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += size_t(n);
    }
    return true;
}

void send_http(int fd, int code, const char* status_txt, const char* ctype, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << " " << status_txt << "\r\n"
        << "Content-Type: " << ctype << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Connection: close\r\n\r\n";
    const std::string hdr = oss.str();
    send_all(fd, hdr.data(), hdr.size());
    if (!body.empty()) send_all(fd, body.data(), body.size());
}

void send_sse_headers(int fd) {
    const std::string hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n";
    send_all(fd, hdr.data(), hdr.size());
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string content_type;
    std::string body;
};

bool read_http_request(int fd, HttpRequest& req) {
    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        raw.append(buf, size_t(n));
        hdr_end = raw.find("\r\n\r\n");
        if (raw.size() > 64u * 1024u && hdr_end == std::string::npos) return false;
    }
    const std::string hdr = raw.substr(0, hdr_end);
    const size_t line_end = hdr.find("\r\n");
    const std::string req_line = hdr.substr(0, line_end);
    std::istringstream iss(req_line);
    iss >> req.method >> req.path;
    const size_t q = req.path.find('?');
    if (q != std::string::npos) req.path.resize(q);

    size_t content_len = 0;
    size_t pos = (line_end == std::string::npos) ? hdr.size() : (line_end + 2u);
    while (pos < hdr.size()) {
        size_t e = hdr.find("\r\n", pos);
        if (e == std::string::npos) e = hdr.size();
        const std::string line = hdr.substr(pos, e - pos);
        const size_t col = line.find(':');
        if (col != std::string::npos) {
            std::string k = line.substr(0, col);
            for (char& c : k) if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
            std::string v = line.substr(col + 1u);
            while (!v.empty() && (v[0] == ' ' || v[0] == '\t')) v.erase(0, 1);
            if (k == "content-length") content_len = size_t(std::strtoull(v.c_str(), nullptr, 10));
            else if (k == "content-type") req.content_type = v;
        }
        pos = e + 2u;
    }
    if (content_len > 64u * 1024u * 1024u) return false;

    req.body = raw.substr(hdr_end + 4u);
    while (req.body.size() < content_len) {
        const ssize_t n = ::recv(fd, buf, std::min(sizeof(buf), content_len - req.body.size()), 0);
        if (n <= 0) break;
        req.body.append(buf, size_t(n));
    }
    return true;
}

const char* kStudioHtml = R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Unlimited-SVG Live Vector Studio — bespoke ontology</title>
<style>
  :root{--bg:#0d1117;--panel:#161b22;--border:#30363d;--fg:#e6edf3;--muted:#8b949e;--accent:#58a6ff;--ok:#3fb950;}
  *{box-sizing:border-box} body{margin:0;font-family:system-ui,-apple-system,sans-serif;background:var(--bg);color:var(--fg);}
  header{padding:14px 22px;border-bottom:1px solid var(--border);display:flex;justify-content:space-between;align-items:center;background:var(--panel);}
  h1{margin:0;font-size:18px;font-weight:600} .badge{font-size:12px;padding:3px 9px;border-radius:12px;background:#1f6feb33;color:var(--accent);border:1px solid #1f6feb66;}
  main{display:grid;grid-template-columns:360px 1fr 1fr;gap:16px;padding:16px;min-height:calc(100vh - 58px);}
  .card{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:14px;display:flex;flex-direction:column;gap:10px;}
  .drop{border:2px dashed var(--border);border-radius:8px;padding:24px;text-align:center;cursor:pointer;color:var(--muted);}
  .drop:hover{border-color:var(--accent);color:var(--fg);}
  label{font-size:12px;color:var(--muted);display:flex;justify-content:space-between;align-items:center;gap:8px;}
  input[type=number],select{background:var(--bg);color:var(--fg);border:1px solid var(--border);border-radius:6px;padding:5px 8px;width:130px;}
  button{background:var(--accent);color:#0d1117;font-weight:600;border:none;border-radius:7px;padding:9px 14px;cursor:pointer;}
  button.secondary{background:#21262d;color:var(--fg);border:1px solid var(--border);}
  #previewBox{background:#ffffff;border-radius:8px;min-height:420px;display:flex;align-items:center;justify-content:center;overflow:hidden;padding:8px;}
  #previewBox svg{max-width:100%;max-height:520px;width:auto;height:auto;}
  #srcImg{max-width:100%;max-height:220px;border-radius:6px;display:none;object-fit:contain;background:#fff;}
  pre{margin:0;background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:10px;overflow:auto;font-size:12px;line-height:1.45;flex:1;max-height:540px;white-space:pre-wrap;word-break:break-all;}
  .stats{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;font-size:12px;}
  .stat{background:var(--bg);border:1px solid var(--border);border-radius:6px;padding:7px;text-align:center;}
  .stat b{display:block;font-size:15px;color:var(--ok);}
</style>
</head>
<body>
<header>
  <h1>Unlimited-SVG Live Vector Studio <span style="color:var(--muted);font-weight:400">(Pure-C++17 MI50 + Blackhole P150A)</span></h1>
  <span id="healthBadge" class="badge">Connecting...</span>
</header>
<main>
  <section class="card">
    <div id="drop" class="drop">Click or Drop PNG / JPEG / PPM Image<input id="fileIn" type="file" accept="image/png,image/jpeg,image/x-portable-pixmap" style="display:none"/></div>
    <img id="srcImg" alt="source"/>
    <label>Preset
      <select id="preset">
        <option value="cad">CAD / Diagram (T=0.0, M=8 Spec)</option>
        <option value="logo">Icon / Logo (T=0.2)</option>
        <option value="scene">Natural Scene (T=0.6)</option>
      </select>
    </label>
    <label>Max SVG Tokens <input id="maxTok" type="number" value="4096" min="64" max="30000"/></label>
    <div style="display:flex;gap:8px;">
      <button id="runBtn" style="flex:1">Vectorize to SVG</button>
      <button id="dlBtn" class="secondary">Download .svg</button>
    </div>
    <div class="stats">
      <div class="stat"><b id="stToks">0</b>Tokens</div>
      <div class="stat"><b id="stTps">0.0</b>tok/s</div>
      <div class="stat"><b id="stVis">0 ms</b>DeepEncoder</div>
      <div class="stat"><b id="stLayers">0</b>&lt;g id&gt;</div>
      <div class="stat"><b id="stPaths">0</b>&lt;path&gt;</div>
      <div class="stat"><b id="stXml">-</b>XML Valid</div>
    </div>
  </section>
  <section class="card">
    <div style="font-size:13px;font-weight:600">Sanitized Live SVG Preview (Zero XSS / External Refs)</div>
    <div id="previewBox"><span style="color:#666">Upload an image to synthesize layered vector geometry</span></div>
  </section>
  <section class="card">
    <div style="font-size:13px;font-weight:600">Streaming SVG Markup</div>
    <pre id="codeOut">&lt;!-- SVG tokens stream here --&gt;</pre>
  </section>
</main>
<script>
let imgDataUrl = "";
let lastSanitizedSvg = "";
async function refreshHealth(){
  try{
    const r = await fetch('/health'); const j = await r.json();
    document.getElementById('healthBadge').textContent = j.backend + ' | ' + j.precision + ' | READY';
  }catch(e){ document.getElementById('healthBadge').textContent = 'OFFLINE'; }
}
refreshHealth();
const drop = document.getElementById('drop'), fileIn = document.getElementById('fileIn');
drop.onclick = () => fileIn.click();
drop.ondragover = e => { e.preventDefault(); };
drop.ondrop = e => { e.preventDefault(); if(e.dataTransfer.files[0]) loadFile(e.dataTransfer.files[0]); };
fileIn.onchange = e => { if(e.target.files[0]) loadFile(e.target.files[0]); };
function loadFile(f){
  const fr = new FileReader();
  fr.onload = () => {
    imgDataUrl = fr.result;
    const im = document.getElementById('srcImg');
    im.src = imgDataUrl; im.style.display = 'block';
  };
  fr.readAsDataURL(f);
}
document.getElementById('runBtn').onclick = async () => {
  if(!imgDataUrl) return alert('Select an image first.');
  const preset = document.getElementById('preset').value;
  const temp = preset==='cad' ? 0.0 : (preset==='logo' ? 0.2 : 0.6);
  const maxTok = parseInt(document.getElementById('maxTok').value||'4096',10);
  document.getElementById('codeOut').textContent = 'Encoding 2048x2048 canvas via DeepEncoder...';
  document.getElementById('runBtn').disabled = true;
  try{
    const resp = await fetch('/v1/svg/convert', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({image_base64: imgDataUrl, max_tokens: maxTok, temperature: temp, spec_m8: temp===0.0, stream: false})
    });
    const j = await resp.json();
    lastSanitizedSvg = j.sanitized_svg || '';
    document.getElementById('codeOut').textContent = j.svg || j.raw_text || '';
    // Safe sandboxed preview via DOMParser + image/svg+xml blob objectURL (zero inline script execution!)
    const box = document.getElementById('previewBox');
    box.innerHTML = '';
    if(lastSanitizedSvg){
      const blob = new Blob([lastSanitizedSvg], {type:'image/svg+xml'});
      const img = document.createElement('img');
      img.src = URL.createObjectURL(blob);
      img.style.maxWidth = '100%'; img.style.maxHeight = '500px';
      box.appendChild(img);
    }
    document.getElementById('stToks').textContent = j.generated_tokens || 0;
    document.getElementById('stTps').textContent = (j.decode_tok_s||0).toFixed(1);
    document.getElementById('stVis').textContent = (j.vision_ms||0).toFixed(0) + ' ms';
    document.getElementById('stLayers').textContent = (j.svg_stats&&j.svg_stats.g_id_count)||0;
    document.getElementById('stPaths').textContent = (j.svg_stats&&j.svg_stats.path_count)||0;
    document.getElementById('stXml').textContent = (j.svg_stats&&j.svg_stats.xml_well_formed)?'YES':'PARTIAL';
  }catch(e){ document.getElementById('codeOut').textContent = 'Error: ' + e; }
  document.getElementById('runBtn').disabled = false;
};
document.getElementById('dlBtn').onclick = () => {
  if(!lastSanitizedSvg) return;
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([lastSanitizedSvg], {type:'image/svg+xml'}));
  a.download = 'unlimited_svg_output.svg'; a.click();
};
</script>
</body>
</html>)HTML";

struct ServerState {
    std::string backend = "mi50"; // mi50 | p150 | hybrid
    mi50::UsvgMi50Runtime mi50_rt;
    UsvgP150Client p150_cli;
    bool has_mi50 = false;
    bool has_p150 = false;
    std::mutex exec_mu;
    std::atomic<int> active_reqs{0};
    std::atomic<uint64_t> total_reqs{0};
    std::atomic<uint64_t> total_tokens{0};
    double last_decode_tok_s = 0.0;
};

mi50::GenResult run_generation(ServerState& st, const RgbImage& img, const mi50::GenOptions& opts,
                               const std::function<void(const std::string&)>& cb = nullptr) {
    std::lock_guard<std::mutex> lk(st.exec_mu);
    if (st.backend == "p150" && st.has_p150) {
        return st.p150_cli.generate_svg(img, opts, nullptr, cb);
    }
    if (st.backend == "hybrid" && st.has_p150 && st.has_mi50) {
        return st.p150_cli.generate_svg(img, opts, &st.mi50_rt, cb);
    }
    return st.mi50_rt.generate_svg(img, opts, cb);
}

void handle_client(int cfd, ServerState* st) {
    HttpRequest req;
    if (!read_http_request(cfd, req)) { ::close(cfd); return; }
    if (req.method == "OPTIONS") {
        send_http(cfd, 204, "No Content", "text/plain", "");
        ::close(cfd);
        return;
    }

    if (req.method == "GET" && (req.path == "/" || req.path == "/index.html")) {
        send_http(cfd, 200, "OK", "text/html; charset=utf-8", kStudioHtml);
        ::close(cfd);
        return;
    }

    if (req.method == "GET" && req.path == "/health") {
        JsonValue j = JsonValue::object();
        j["status"] = "ok";
        j["model"] = "baidu/Unlimited-SVG";
        j["backend"] = st->backend;
        j["precision"] = (st->has_mi50 && st->mi50_rt.precision() == mi50::PrecisionMode::kHlut4) ? "WHT128-HLUT4" : "BF16";
        j["active_requests"] = int64_t(st->active_reqs.load());
        j["total_requests"] = int64_t(st->total_reqs.load());
        j["total_tokens"] = int64_t(st->total_tokens.load());
        j["last_decode_tok_s"] = st->last_decode_tok_s;
        if (st->has_mi50) {
            const auto& ms = st->mi50_rt.status();
            j["mi50_pci_bus"] = ms.pci_bus_id;
            j["mi50_vram_alloc_mib"] = double(ms.vram_allocated_bytes) / (1024.0 * 1024.0);
            j["mi50_gpu_kv_cap"] = int64_t(ms.gpu_kv_cap);
        }
        if (st->has_p150) {
            const auto& pt = st->p150_cli.telemetry();
            j["p150_cards"] = int64_t(pt.num_cards);
            j["p150_l1_mib_per_card"] = double(pt.l1_bytes_per_card) / 1048576.0;
            j["p150_gddr6_gib_per_card"] = double(pt.gddr6_bytes_per_card) / 1073741824.0;
        }
        send_http(cfd, 200, "OK", "application/json", json_stringify(j));
        ::close(cfd);
        return;
    }

    if (req.method == "GET" && req.path == "/v1/models") {
        JsonValue m = JsonValue::object();
        m["id"] = "baidu/Unlimited-SVG";
        m["object"] = "model";
        m["owned_by"] = "bespoke-ontology";
        JsonValue arr = JsonValue::array();
        arr.arr_val.push_back(std::move(m));
        JsonValue root = JsonValue::object();
        root["object"] = "list";
        root["data"] = std::move(arr);
        send_http(cfd, 200, "OK", "application/json", json_stringify(root));
        ::close(cfd);
        return;
    }

    if (req.method == "POST" && (req.path == "/v1/svg/convert" || req.path == "/v1/chat/completions")) {
        st->active_reqs.fetch_add(1);
        try {
            RgbImage img;
            mi50::GenOptions opts;
            bool stream = false;
            const bool is_openai = (req.path == "/v1/chat/completions");

            if (!is_openai && req.content_type.find("image/") != std::string::npos) {
                img = decode_image_bytes(reinterpret_cast<const uint8_t*>(req.body.data()), req.body.size());
            } else {
                const JsonValue body = JsonParser::parse(req.body);
                if (body.has("max_tokens")) opts.max_new_tokens = std::max(1, std::min(30000, int(body.at("max_tokens").as_int())));
                if (body.has("temperature")) opts.temperature = float(body.at("temperature").as_number());
                if (body.has("spec_m8")) opts.enable_spec_m8 = body.at("spec_m8").as_bool();
                if (body.has("stream")) stream = body.at("stream").as_bool();
                if (body.has("prompt") && body.at("prompt").is_string()) opts.prompt = body.at("prompt").as_string();

                std::string img_b64;
                if (body.has("image_base64") && body.at("image_base64").is_string()) {
                    img_b64 = body.at("image_base64").as_string();
                } else if (body.has("messages") && body.at("messages").is_array()) {
                    for (const auto& msg : body.at("messages").arr_val) {
                        if (!msg.is_object() || !msg.has("content")) continue;
                        const auto& c = msg.at("content");
                        if (c.is_array()) {
                            for (const auto& item : c.arr_val) {
                                if (!item.is_object() || !item.has("type")) continue;
                                const std::string tp = item.at("type").as_string();
                                if (tp == "image_url" && item.has("image_url")) {
                                    const auto& iu = item.at("image_url");
                                    if (iu.is_string()) img_b64 = iu.as_string();
                                    else if (iu.is_object() && iu.has("url")) img_b64 = iu.at("url").as_string();
                                } else if (tp == "text" && item.has("text") && !item.at("text").as_string().empty()) {
                                    const std::string t = item.at("text").as_string();
                                    if (t.find("<image>") != std::string::npos) opts.prompt = t;
                                }
                            }
                        }
                    }
                }
                if (img_b64.empty()) {
                    send_http(cfd, 400, "Bad Request", "application/json", "{\"error\":\"missing image_base64 or image_url\"}");
                    st->active_reqs.fetch_sub(1);
                    ::close(cfd);
                    return;
                }
                const auto bytes = base64_decode(img_b64);
                img = decode_image_bytes(bytes.data(), bytes.size());
            }

            if (stream) {
                send_sse_headers(cfd);
                auto cb = [&](const std::string& piece) {
                    JsonValue delta = JsonValue::object();
                    delta["content"] = piece;
                    JsonValue ch = JsonValue::object();
                    ch["index"] = int64_t(0);
                    ch["delta"] = std::move(delta);
                    JsonValue arr = JsonValue::array();
                    arr.arr_val.push_back(std::move(ch));
                    JsonValue ev = JsonValue::object();
                    ev["object"] = "chat.completion.chunk";
                    ev["model"] = "baidu/Unlimited-SVG";
                    ev["choices"] = std::move(arr);
                    const std::string line = "data: " + json_stringify(ev) + "\n\n";
                    send_all(cfd, line.data(), line.size());
                };
                const auto res = run_generation(*st, img, opts, cb);
                st->total_reqs.fetch_add(1);
                st->total_tokens.fetch_add(uint64_t(res.generated_tokens));
                st->last_decode_tok_s = res.decode_tok_s;
                const std::string done = "data: [DONE]\n\n";
                send_all(cfd, done.data(), done.size());
            } else {
                const auto res = run_generation(*st, img, opts, nullptr);
                st->total_reqs.fetch_add(1);
                st->total_tokens.fetch_add(uint64_t(res.generated_tokens));
                st->last_decode_tok_s = res.decode_tok_s;

                if (is_openai) {
                    JsonValue msg = JsonValue::object();
                    msg["role"] = "assistant";
                    msg["content"] = res.svg_text.empty() ? res.raw_text : res.svg_text;
                    JsonValue ch = JsonValue::object();
                    ch["index"] = int64_t(0);
                    ch["message"] = std::move(msg);
                    ch["finish_reason"] = "stop";
                    JsonValue arr = JsonValue::array();
                    arr.arr_val.push_back(std::move(ch));
                    JsonValue usage = JsonValue::object();
                    usage["prompt_tokens"] = int64_t(res.prompt_tokens);
                    usage["completion_tokens"] = int64_t(res.generated_tokens);
                    usage["total_tokens"] = int64_t(res.prompt_tokens + res.generated_tokens);
                    JsonValue root = JsonValue::object();
                    root["id"] = "usvg-1";
                    root["object"] = "chat.completion";
                    root["model"] = "baidu/Unlimited-SVG";
                    root["choices"] = std::move(arr);
                    root["usage"] = std::move(usage);
                    send_http(cfd, 200, "OK", "application/json", json_stringify(root));
                } else {
                    JsonValue sst = JsonValue::object();
                    sst["xml_well_formed"] = res.svg_stats.xml_well_formed;
                    sst["g_layer_count"] = int64_t(res.svg_stats.g_layer_count);
                    sst["g_id_count"] = int64_t(res.svg_stats.g_id_count);
                    sst["path_count"] = int64_t(res.svg_stats.path_count);
                    sst["total_elements"] = int64_t(res.svg_stats.total_elements);

                    JsonValue root = JsonValue::object();
                    root["backend"] = res.backend_tag;
                    root["raw_text"] = res.raw_text;
                    root["svg"] = res.svg_text;
                    root["sanitized_svg"] = sanitize_svg_for_preview(res.svg_text);
                    root["prompt_tokens"] = int64_t(res.prompt_tokens);
                    root["generated_tokens"] = int64_t(res.generated_tokens);
                    root["preprocess_ms"] = res.preprocess_ms;
                    root["vision_ms"] = res.vision_ms;
                    root["prefill_ms"] = res.prefill_ms;
                    root["decode_ms"] = res.decode_ms;
                    root["decode_tok_s"] = res.decode_tok_s;
                    root["svg_stats"] = std::move(sst);
                    send_http(cfd, 200, "OK", "application/json", json_stringify(root));
                }
            }
        } catch (const std::exception& ex) {
            JsonValue e = JsonValue::object();
            e["error"] = std::string(ex.what());
            send_http(cfd, 500, "Internal Server Error", "application/json", json_stringify(e));
        }
        st->active_reqs.fetch_sub(1);
        ::close(cfd);
        return;
    }

    send_http(cfd, 404, "Not Found", "application/json", "{\"error\":\"not found\"}");
    ::close(cfd);
}

} // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, on_sig);
    std::signal(SIGTERM, on_sig);
    std::signal(SIGPIPE, SIG_IGN);

    std::string host = "127.0.0.1";
    int port = 8054;
    std::string weights_dir = "weights";
    std::string backend = "mi50";
    std::string precision = "bf16";
    std::string p150_shm = "/usvg_p150_ipc";
    std::string pci_bus = "0000:05:00.0";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (a == "--weights" && i + 1 < argc) weights_dir = argv[++i];
        else if (a == "--backend" && i + 1 < argc) backend = argv[++i];
        else if (a == "--precision" && i + 1 < argc) precision = argv[++i];
        else if (a == "--p150-shm" && i + 1 < argc) p150_shm = argv[++i];
        else if (a == "--pci-bus" && i + 1 < argc) pci_bus = argv[++i];
    }

    ServerState st;
    st.backend = backend;

    try {
        const auto pm = (precision == "hlut4") ? mi50::PrecisionMode::kHlut4 : mi50::PrecisionMode::kBF16;
        if (backend == "mi50" || backend == "hybrid") {
            st.mi50_rt.init(weights_dir, pm, pci_bus);
            st.has_mi50 = true;
        }
        if (backend == "p150" || backend == "hybrid") {
            if (!st.p150_cli.attach(weights_dir, p150_shm)) {
                throw std::runtime_error("Failed to attach to Blackhole P150A SHM " + p150_shm +
                                         " (start bin/p150_unlimited_svg_worker first)");
            }
            st.has_p150 = true;
        }
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[unlimited_svg_fe] Init failed: %s\n", ex.what());
        return 1;
    }

    int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) { std::perror("socket"); return 1; }
    int opt = 1;
    ::setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(uint16_t(port));
    ::inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    if (::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::perror("bind");
        ::close(sfd);
        return 1;
    }
    if (::listen(sfd, 32) != 0) {
        std::perror("listen");
        ::close(sfd);
        return 1;
    }

    std::printf("[unlimited_svg_fe] LIVE on http://%s:%d/ (backend=%s, precision=%s, studio=enabled)\n",
                host.c_str(), port, backend.c_str(), precision.c_str());
    std::fflush(stdout);

    while (!g_stop) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(sfd, &rfds);
        timeval tv{0, 250000};
        const int r = ::select(sfd + 1, &rfds, nullptr, nullptr, &tv);
        if (r > 0 && FD_ISSET(sfd, &rfds)) {
            int cfd = ::accept(sfd, nullptr, nullptr);
            if (cfd >= 0) {
                std::thread(handle_client, cfd, &st).detach();
            }
        }
    }

    ::close(sfd);
    std::printf("[unlimited_svg_fe] Clean shutdown.\n");
    return 0;
}
