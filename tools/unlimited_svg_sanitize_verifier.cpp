// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 10-Layer Zero-PII, Secret, ELF Prefix-Map, PNG Ancillary Chunk & Hardware AER Verifier
// for bespoke ontology (the kitchen) Apache-2.0 public release gates.
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <regex>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

bool is_elf_file(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    char m[4] = {};
    f.read(m, 4);
    return f.gcount() == 4 && m[0] == 0x7F && m[1] == 'E' && m[2] == 'L' && m[3] == 'F';
}

bool is_png_file(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    uint8_t m[8] = {};
    f.read(reinterpret_cast<char*>(m), 8);
    const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    return f.gcount() == 8 && std::memcmp(m, sig, 8) == 0;
}

std::string read_all_bytes(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

bool check_png_chunks_strict(const fs::path& p, std::string& bad_chunk) {
    const std::string data = read_all_bytes(p);
    if (data.size() < 33) { bad_chunk = "truncated"; return false; }
    size_t pos = 8;
    while (pos + 12 <= data.size()) {
        const uint32_t len = (uint32_t(uint8_t(data[pos])) << 24) | (uint32_t(uint8_t(data[pos + 1])) << 16) |
                             (uint32_t(uint8_t(data[pos + 2])) << 8) | uint32_t(uint8_t(data[pos + 3]));
        const std::string ct = data.substr(pos + 4, 4);
        if (ct != "IHDR" && ct != "IDAT" && ct != "IEND") { bad_chunk = ct; return false; }
        pos += 12u + size_t(len);
        if (ct == "IEND") break;
    }
    return true;
}

int check_pcie_aer_total() {
    int tot = 0;
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator("/sys/bus/pci/devices", ec)) {
        for (const char* fn : {"aer_dev_fatal", "aer_dev_nonfatal"}) {
            std::ifstream f(entry.path() / fn);
            std::string k;
            long long v = 0;
            while (f >> k >> v) tot += int(v);
        }
    }
    return tot;
}

} // namespace

int main(int argc, char** argv) {
    std::string root_dir = ".";
    std::string mode = "workspace"; // workspace | github
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a[0] != '-') root_dir = a;
    }

    const char* env_user = std::getenv("USER");
    const std::string cur_user = (env_user && env_user[0]) ? env_user : "";

    std::vector<fs::path> files;
    std::error_code ec;
    for (auto it = fs::recursive_directory_iterator(root_dir, fs::directory_options::skip_permission_denied, ec);
         it != fs::recursive_directory_iterator(); it.increment(ec)) {
        const fs::path p = it->path();
        const std::string rel = fs::relative(p, root_dir, ec).string();
        if (rel == ".git" || rel.rfind(".git/", 0) == 0 ||
            rel == "weights" || rel.rfind("weights/", 0) == 0 ||
            rel == "build" || rel.rfind("build/", 0) == 0 ||
            rel == "logs" || rel.rfind("logs/", 0) == 0 ||
            rel == "release_github_staging" || rel.rfind("release_github_staging/", 0) == 0) {
            if (it->is_directory()) it.disable_recursion_pending();
            continue;
        }
        if (it->is_regular_file()) files.push_back(p);
    }

    int layers_pass = 0;
    auto check_layer = [&](int num, const char* name, int hits, const std::string& sample) {
        const bool ok = (hits == 0);
        std::printf("[Layer %02d/10 %s] %-38s hits=%d %s\n",
                    num, ok ? "PASS" : "FAIL", name, hits, sample.empty() ? "" : ("(" + sample + ")").c_str());
        if (ok) ++layers_pass;
    };

    // Layer 1: Prohibited files (.py, .env, config.yaml, *.key, *.pem, .hf_tok*, .part*)
    int l1 = 0; std::string l1s;
    for (const auto& p : files) {
        const std::string fn = p.filename().string();
        const std::string ext = p.extension().string();
        if (ext == ".py" || ext == ".key" || ext == ".pem" || fn == ".env" || fn.rfind(".env.", 0) == 0 ||
            fn == "config.yaml" || fn.rfind(".hf_tok", 0) == 0 || fn.find(".part") != std::string::npos) {
            ++l1; if (l1s.empty()) l1s = p.string();
        }
    }
    check_layer(1, "Prohibited files (0 .py/.env/.key)", l1, l1s);

    // Layer 2: Secrets & API keys
    const std::regex re_secret(
        "(AIza[0-9A-Za-z_-]{35}|hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|"
        "github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}|GEMINI_API_KEY=|GOOGLE_API_KEY=|HF_TOKEN=)");
    int l2 = 0; std::string l2s;
    for (const auto& p : files) {
        if (p.filename() == "unlimited_svg_sanitize_verifier.cpp" || p.filename() == "unlimited_svg_sanitize_verifier") continue;
        const std::string data = read_all_bytes(p);
        if (std::regex_search(data, re_secret)) { ++l2; if (l2s.empty()) l2s = p.string(); }
    }
    check_layer(2, "Secrets & API keys (text + ELF)", l2, l2s);

    // Layer 3: Local /home/ paths & $USER PII (in text files & ELF binaries)
    int l3 = 0; std::string l3s;
    const std::string home_pfx = std::string("/") + "home" + "/";
    for (const auto& p : files) {
        if (p.filename() == "unlimited_svg_sanitize_verifier.cpp" || p.filename() == "unlimited_svg_sanitize_verifier") continue;
        const std::string data = read_all_bytes(p);
        const bool bad_home = (data.find(home_pfx) != std::string::npos);
        const bool bad_user = (!cur_user.empty() && cur_user.size() >= 4 && data.find(cur_user) != std::string::npos);
        if (bad_home || bad_user) { ++l3; if (l3s.empty()) l3s = p.string(); }
    }
    check_layer(3, "Local home paths & user PII", l3, l3s);

    // Layer 4: RFC1918 & Tailscale CGNAT IPs & MAC addresses
    const std::regex re_ip("\\b(192\\.168\\.[0-9]+\\.[0-9]+|10\\.[0-9]+\\.[0-9]+\\.[0-9]+|100\\.(6[4-9]|[7-9][0-9]|1[0-1][0-9]|12[0-7])\\.[0-9]+\\.[0-9]+)\\b");
    const std::regex re_mac("\\b([0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}\\b");
    int l4 = 0; std::string l4s;
    for (const auto& p : files) {
        if (is_elf_file(p) || is_png_file(p) || p.filename() == "unlimited_svg_sanitize_verifier.cpp") continue;
        const std::string data = read_all_bytes(p);
        if (std::regex_search(data, re_ip) || std::regex_search(data, re_mac)) { ++l4; if (l4s.empty()) l4s = p.string(); }
    }
    check_layer(4, "RFC1918 / CGNAT IPs & MACs", l4, l4s);

    // Layer 5: Non-placeholder emails (allow only noreply@github.com)
    const std::regex re_email("[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}");
    int l5 = 0; std::string l5s;
    for (const auto& p : files) {
        if (is_elf_file(p) || is_png_file(p) || p.filename() == "unlimited_svg_sanitize_verifier.cpp") continue;
        const std::string data = read_all_bytes(p);
        auto beg = std::sregex_iterator(data.begin(), data.end(), re_email);
        for (auto it = beg; it != std::sregex_iterator(); ++it) {
            const std::string m = it->str();
            if (m != "noreply@github.com" && m.find("example.com") == std::string::npos) {
                ++l5; if (l5s.empty()) l5s = p.string() + ":" + m;
            }
        }
    }
    check_layer(5, "Non-placeholder emails", l5, l5s);

    // Layer 6: Terminology & cost policy (block banned rig slang and wall-power $/kWh cost strings)
    const std::regex re_term("\\b(home\\s+rig|mining\\s+rig|\\$[0-9]+\\.[0-9]+/kWh|[0-9]+\\s*cents/kWh)\\b", std::regex::icase);
    int l6 = 0; std::string l6s;
    for (const auto& p : files) {
        if (is_elf_file(p) || is_png_file(p) || p.filename() == "unlimited_svg_sanitize_verifier.cpp") continue;
        const std::string data = read_all_bytes(p);
        if (std::regex_search(data, re_term)) { ++l6; if (l6s.empty()) l6s = p.string(); }
    }
    check_layer(6, "Terminology & wall-power cost policy", l6, l6s);

    // Layer 7: Apache-2.0 + NOTICE + SPDX headers on all .cpp/.hpp/.h/.hip files
    int l7 = 0; std::string l7s;
    if (!fs::is_regular_file(fs::path(root_dir) / "LICENSE")) { ++l7; l7s = "missing LICENSE"; }
    if (!fs::is_regular_file(fs::path(root_dir) / "NOTICE"))  { ++l7; if (l7s.empty()) l7s = "missing NOTICE"; }
    for (const auto& p : files) {
        const std::string ext = p.extension().string();
        if (ext == ".cpp" || ext == ".hpp" || ext == ".h" || ext == ".hip") {
            const std::string data = read_all_bytes(p);
            if (data.find("SPDX-License-Identifier: Apache-2.0") == std::string::npos) {
                ++l7; if (l7s.empty()) l7s = p.string();
            }
        }
    }
    check_layer(7, "Apache-2.0 LICENSE/NOTICE/SPDX", l7, l7s);

    // Layer 8: ELF binary prefix-map hygiene (0 leaked workspace absolute paths)
    int l8 = 0; std::string l8s;
    const std::string ws_leak = fs::weakly_canonical(root_dir, ec).string();
    for (const auto& p : files) {
        if (!is_elf_file(p)) continue;
        const std::string data = read_all_bytes(p);
        if ((!ws_leak.empty() && ws_leak.size() > 4 && data.find(ws_leak) != std::string::npos) ||
            data.find(home_pfx) != std::string::npos) {
            ++l8; if (l8s.empty()) l8s = p.string();
        }
    }
    check_layer(8, "ELF binary -ffile-prefix-map hygiene", l8, l8s);

    // Layer 9: PNG ancillary chunk hygiene (IHDR/IDAT/IEND only!)
    int l9 = 0; std::string l9s;
    for (const auto& p : files) {
        if (!is_png_file(p)) continue;
        std::string bad;
        if (!check_png_chunks_strict(p, bad)) { ++l9; if (l9s.empty()) l9s = p.string() + ":" + bad; }
    }
    check_layer(9, "PNG strict IHDR/IDAT/IEND chunks", l9, l9s);

    // Layer 10: Hardware PCIe AER check (AER_TOTAL == 0)
    const int aer = check_pcie_aer_total();
    check_layer(10, "PCIe AER_TOTAL == 0", aer, aer ? ("AER=" + std::to_string(aer)) : "");

    std::printf("\nZero-PII Sanitizer [%s]: %d/10 PASS\n", mode.c_str(), layers_pass);
    return (layers_pass == 10) ? 0 : 1;
}
