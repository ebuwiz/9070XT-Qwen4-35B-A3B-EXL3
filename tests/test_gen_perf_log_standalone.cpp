// Standalone logic test for GenPerfLog (copied verbatim from src/server/http_api.cpp
// with a GenerateResult stub, since the real header needs ROCm/HIP).
//
// Not wired into CMake (self-contained, no engine dependency). Build & run on any
// host with a C++20 compiler, e.g.:
//   g++ -std=c++20 -O2 -Wall -Wextra tests/test_gen_perf_log_standalone.cpp -o /tmp/t && /tmp/t
//
// Expected output: progress lines like
//   [PERF] req=1 chat decode: 51 tok @ 49.8 tok/s (elapsed 1.0 s)
// once per second of decoding, a final summary line per request, no division by
// zero for empty generations, and "TEST OK" at the end.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

struct GenerateResult {
    std::vector<int> tokens;
    double ttft_ms = 0.0;
    double decode_ms = 0.0;
    size_t speculative_drafted = 0;
    size_t speculative_accepted = 0;
};

class GenPerfLog {
public:
    void start(const std::string& endpoint, size_t prompt_tokens) {
        id_ = ++s_seq_;
        endpoint_ = endpoint;
        prompt_tokens_ = prompt_tokens;
        tokens_ = 0;
        next_report_s_ = 1.0;
        first_tok_done_ = false;
        t_start_ = std::chrono::steady_clock::now();
    }

    void on_token() {
        const auto now = std::chrono::steady_clock::now();
        if (!first_tok_done_) {
            first_tok_done_ = true;
            t_first_ = now;
        }
        ++tokens_;
        const double elapsed = std::chrono::duration<double>(now - t_first_).count();
        if (elapsed >= next_report_s_ && tokens_ >= 4) {
            std::printf("[PERF] req=%llu %s decode: %zu tok @ %.1f tok/s (elapsed %.1f s)\n",
                        static_cast<unsigned long long>(id_), endpoint_.c_str(), tokens_,
                        static_cast<double>(tokens_) / elapsed, elapsed);
            std::fflush(stdout);
            next_report_s_ += 1.0;
        }
    }

    void finish(const GenerateResult& gres) {
        const auto now = std::chrono::steady_clock::now();
        const double total_s = std::chrono::duration<double>(now - t_start_).count();
        const size_t n = gres.tokens.empty() ? tokens_ : gres.tokens.size();
        const double tok_s = total_s > 0.0 ? static_cast<double>(n) / total_s : 0.0;
        std::printf("[PERF] req=%llu %s done: %zu tok in %.2f s = %.1f tok/s | prompt=%zu tok",
                    static_cast<unsigned long long>(id_), endpoint_.c_str(), n, total_s, tok_s,
                    prompt_tokens_);
        if (gres.decode_ms > 0.0) {
            const double dec_s = gres.decode_ms / 1000.0;
            std::printf(" | ttft=%.0f ms | decode=%.0f ms", gres.ttft_ms, gres.decode_ms);
            if (dec_s > 0.0 && n > 1) {
                std::printf(" (%.1f tok/s)", static_cast<double>(n - 1) / dec_s);
            }
        }
        if (gres.speculative_drafted > 0) {
            std::printf(" | spec=%.0f%%",
                        100.0 * static_cast<double>(gres.speculative_accepted) /
                            static_cast<double>(gres.speculative_drafted));
        }
        std::printf("\n");
        std::fflush(stdout);
    }

private:
    static inline std::atomic<uint64_t> s_seq_{0};
    uint64_t id_ = 0;
    std::string endpoint_{};
    size_t prompt_tokens_ = 0;
    size_t tokens_ = 0;
    double next_report_s_ = 1.0;
    bool first_tok_done_ = false;
    std::chrono::steady_clock::time_point t_start_{};
    std::chrono::steady_clock::time_point t_first_{};
};

int main() {
    // Test 1: ~2.5 s of decoding at ~50 tok/s -> expect progress lines at ~1 s and ~2 s.
    {
        GenPerfLog perf;
        perf.start("chat", 1234);
        auto t0 = std::chrono::steady_clock::now();
        int sent = 0;
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 2.5) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            perf.on_token();
            ++sent;
        }
        GenerateResult g;
        g.tokens.assign(sent, 1);
        g.ttft_ms = 245.0;
        g.decode_ms = 2480.0;
        g.speculative_drafted = sent * 3;
        g.speculative_accepted = sent * 2;
        perf.finish(g);
    }

    // Test 2: very short generation (< 1 s) -> only the final line, no progress spam.
    {
        GenPerfLog perf;
        perf.start("messages", 42);
        for (int i = 0; i < 10; ++i) perf.on_token();
        GenerateResult g;
        g.tokens.assign(10, 1);
        g.ttft_ms = 12.0;
        g.decode_ms = 90.0;
        perf.finish(g);
    }

    // Test 3: zero tokens generated (immediate stop) -> finish must not divide by zero.
    {
        GenPerfLog perf;
        perf.start("responses", 7);
        GenerateResult g;
        perf.finish(g);
    }
    std::printf("TEST OK\n");
    return 0;
}