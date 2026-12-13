// Standalone unit test for qwen4::LoopBreaker (pure CPU — no GPU/HIP required,
// builds and runs on any host:
//   g++ -std=c++20 -O2 -Wall -Wextra -I src tests/test_loop_breaker.cpp -o /tmp/test_loop_breaker
//
// Scenarios mirror the real degeneration observed on the RX 9070 XT server:
// duplicated path fragments ("9070XT-9070XT-"), duplicated user fragments
// ("loren/loren/"), single-token runs, plus legitimate content that must NOT
// be flagged (false-positive guard).
#include "model/loop_breaker.hpp"

#include <cstdio>
#include <random>
#include <vector>

using qwen4::LoopBreaker;

static int g_failures = 0;

static void check(bool cond, const char* msg) {
    std::printf("%s : %s\n", cond ? "ok  " : "FAIL", msg);
    if (!cond) ++g_failures;
}

// Feed tokens through push+check, counting actions.
static LoopBreaker::Action feed(LoopBreaker& lb, const std::vector<int32_t>& toks,
                                int* suppress_count = nullptr, int* stop_count = nullptr) {
    LoopBreaker::Action last = LoopBreaker::Action::None;
    for (int32_t t : toks) {
        lb.push(t);
        last = lb.check();
        if (suppress_count && last == LoopBreaker::Action::SuppressToken) ++(*suppress_count);
        if (stop_count && last == LoopBreaker::Action::Stop) ++(*stop_count);
    }
    return last;
}

int main() {
    // 1) Path-duplication loop ("9070XT-" style cycle, period 4): must be flagged,
    //    the suppress token must be the cycle head, and a persisting cycle must Stop.
    {
        LoopBreaker lb;
        const std::vector<int32_t> cycle{101, 202, 303, 404};
        int suppresses = 0;
        int stops = 0;
        for (int rep = 0; rep < 10 && stops == 0; ++rep) {
            feed(lb, cycle, &suppresses, &stops);
        }
        check(lb.period() == 4, "period-4 loop: detected period is 4");
        check(lb.repeats() >= 3, "period-4 loop: repeats >= 3");
        check(lb.suppress_token() == 101, "period-4 loop: suppress token is cycle head");
        check(lb.pattern().size() == 4 && lb.pattern()[0] == 101, "period-4 loop: pattern exposed");
        check(stops >= 1, "period-4 loop: persistent cycle eventually Stops");
        check(suppresses >= 1, "period-4 loop: suppress verdicts issued");
    }

    // 2) Single-token run (>= 8 identical tokens): period-1 detection.
    {
        LoopBreaker lb;
        LoopBreaker::Action last = LoopBreaker::Action::None;
        for (int i = 0; i < 12; ++i) {
            last = feed(lb, {777});
        }
        check(last == LoopBreaker::Action::SuppressToken || last == LoopBreaker::Action::Stop,
              "single-token run flagged");
        check(lb.period() == 1 && lb.suppress_token() == 777, "single-token run: period 1, suppress 777");
    }

    // 3) Legitimate diverse content: NO detection (false-positive guard).
    {
        LoopBreaker lb;
        std::mt19937 rng(1234);
        std::uniform_int_distribution<int32_t> dist(1, 248000);
        LoopBreaker::Action last = LoopBreaker::Action::None;
        for (int i = 0; i < 4000; ++i) {
            last = feed(lb, {dist(rng)});
            if (last != LoopBreaker::Action::None) break;
        }
        check(last == LoopBreaker::Action::None, "random diverse text: no false positive");
    }

    // 4) Pattern repeated only 2x: below detection minimum -> no action.
    {
        LoopBreaker lb;
        std::mt19937 rng(99);
        std::uniform_int_distribution<int32_t> dist(1000, 100000);
        std::vector<int32_t> filler;
        for (int i = 0; i < 60; ++i) filler.push_back(dist(rng));
        check(feed(lb, filler) == LoopBreaker::Action::None, "random filler: no false positive");
        const std::vector<int32_t> cycle{5, 6, 7};
        LoopBreaker::Action last = feed(lb, cycle);
        last = feed(lb, cycle);
        check(last == LoopBreaker::Action::None, "pattern x2 only: below threshold, no action");
    }

    // 5) Escape after first strike: episode closes, no Stop.
    {
        LoopBreaker lb;
        const std::vector<int32_t> cycle{11, 22, 33, 44};
        feed(lb, cycle);
        feed(lb, cycle);
        feed(lb, cycle);  // triggers first strike
        check(lb.in_episode(), "escape test: episode open after first strike");
        std::mt19937 rng(7);
        std::uniform_int_distribution<int32_t> dist(500, 900);
        LoopBreaker::Action last = LoopBreaker::Action::None;
        for (int i = 0; i < 200; ++i) {
            last = feed(lb, {dist(rng)});
            if (last == LoopBreaker::Action::Stop) break;
        }
        check(last != LoopBreaker::Action::Stop, "escape after strike: no Stop");
        check(!lb.in_episode(), "escape after strike: episode closed by grace");
    }

    // 6) Stop only with stronger evidence: exactly min_repeats copies + escape -> no Stop.
    {
        LoopBreaker lb;
        const std::vector<int32_t> cycle{9, 8, 7};
        feed(lb, cycle);
        feed(lb, cycle);
        feed(lb, cycle);  // detection at exactly min_repeats
        LoopBreaker::Action last = feed(lb, {12345});  // model escapes immediately
        check(last != LoopBreaker::Action::Stop, "min-repeats detection + escape: no Stop");
    }

    // 7) Window cap: long history stays bounded, no crash.
    {
        LoopBreaker lb;
        for (int i = 0; i < 5000; ++i) {
            lb.push(i % 1000);
            lb.check();
        }
        check(true, "window overflow: 5000 tokens, no crash");
    }

    if (g_failures == 0) {
        std::printf("\nALL TESTS PASSED\n");
        return 0;
    }
    std::printf("\n%d TEST(S) FAILED\n", g_failures);
    return 1;
}