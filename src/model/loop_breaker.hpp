#pragma once

// Degeneration circuit-breaker for autoregressive decoding (pure CPU, zero HIP deps).
//
// The EXL3-quantized Qwen4 engine can fall into periodic repetition loops during long
// structured generations (tool markup, file paths, code): the tail of the token stream
// becomes an exact cycle such as "9070XT-9070XT-9070XT-" or "loren/loren/loren/". Left
// unchecked, generation burns the entire max_new_tokens budget emitting garbage.
//
// LoopBreaker watches the tail of every committed token and detects cycles with a
// minimal-period scan, then hands the decode loop graduated actions:
//   1) SuppressToken: block the cycle's continuation token (the engine additionally
//      escalates the repetition penalty) and give the model a chance to escape;
//   2) Stop: if the same cycle survives suppression (or grows beyond the detection
//      minimum), terminate generation early so the client gets control back.
//
// Thresholds are deliberately conservative: a cycle only counts when an exact pattern
// of 2..max_period tokens repeats >= min_repeats times back-to-back at the very tail
// (>= min_repeats_single for one repeated token), and Stop requires stronger evidence.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace qwen4 {

class LoopBreaker {
public:
    struct Config {
        int window = 192;            // tail window analyzed (tokens)
        int max_period = 24;         // max cycle length considered (tokens)
        int min_repeats = 3;         // back-to-back copies to flag a cycle (period >= 2)
        int min_repeats_single = 8;  // back-to-back copies for one repeated token
        int suppress_steps = 6;      // tokens the suppression stays armed per verdict
        int episode_grace = 16;      // quiet tokens that close a loop episode
        int suppress_budget = 24;    // total suppress verdicts per episode before Stop
    };

    enum class Action { None, SuppressToken, Stop };

    // Feed one committed token (call once per generated token, in order).
    void push(int32_t tok) {
        tail_.push_back(tok);
        if (static_cast<int>(tail_.size()) > cfg_.window) {
            tail_.erase(tail_.begin(), tail_.end() - static_cast<size_t>(cfg_.window));
        }
    }

    // Call after each push(). Returns the graduated action for the decode loop.
    Action check() {
        if (suppress_left_ > 0) --suppress_left_;

        Hit hit = detect();
        if (!hit.found) {
            if (in_episode_) {
                quiet_streak_++;
                if (quiet_streak_ >= cfg_.episode_grace) in_episode_ = false;
            }
            return Action::None;
        }

        quiet_streak_ = 0;
        period_ = hit.period;
        repeats_ = hit.repeats;
        suppress_tok_ = hit.next_tok;
        pattern_.assign(tail_.end() - static_cast<ptrdiff_t>(hit.period), tail_.end());

        if (!in_episode_) {
            // Fresh loop episode: first strike -> suppress the cycle head and let the
            // engine escalate penalties; the model may simply escape from here.
            in_episode_ = true;
            suppressed_in_episode_ = 0;
            suppress_left_ = cfg_.suppress_steps;
            return Action::SuppressToken;
        }

        // Cycle persisted inside the episode. Stop when the cycle shows a stronger
        // repeat count than the detection minimum (it refuses to break) or when the
        // episode's total suppression budget is exhausted.
        const int threshold = (hit.period == 1) ? cfg_.min_repeats_single : cfg_.min_repeats;
        const bool strong_evidence = (hit.repeats > threshold);
        if (suppressed_in_episode_ >= cfg_.suppress_budget ||
            (strong_evidence && suppressed_in_episode_ >= 2)) {
            return Action::Stop;
        }
        suppress_left_ = cfg_.suppress_steps;
        ++suppressed_in_episode_;
        return Action::SuppressToken;
    }

    void reset() {
        tail_.clear();
        in_episode_ = false;
        quiet_streak_ = 0;
        suppressed_in_episode_ = 0;
        suppress_left_ = 0;
        suppress_tok_ = -1;
        period_ = 0;
        repeats_ = 0;
        pattern_.clear();
    }

    int32_t suppress_token() const { return suppress_tok_; }
    int period() const { return period_; }
    int repeats() const { return repeats_; }
    const std::vector<int32_t>& pattern() const { return pattern_; }
    bool in_episode() const { return in_episode_; }

private:
    struct Hit {
        bool found = false;
        int period = 0;
        int repeats = 0;
        int32_t next_tok = -1;
    };

    // Minimal-period scan over the tail: for each candidate period L (smallest first)
    // count how many times the trailing L-token pattern repeats back-to-back.
    Hit detect() const {
        const size_t n = tail_.size();
        const int lmax = std::min<int>(cfg_.max_period, static_cast<int>(n / 2));
        for (int L = 1; L <= lmax; ++L) {
            const int threshold = (L == 1) ? cfg_.min_repeats_single : cfg_.min_repeats;
            int reps = 1;
            while (static_cast<size_t>((reps + 1) * L) <= n) {
                const size_t prev = n - static_cast<size_t>((reps + 1) * L);
                const size_t cur = n - static_cast<size_t>(reps * L);
                bool same = true;
                for (int k = 0; k < L; ++k) {
                    if (tail_[prev + static_cast<size_t>(k)] !=
                        tail_[cur + static_cast<size_t>(k)]) {
                        same = false;
                        break;
                    }
                }
                if (!same) break;
                ++reps;
            }
            if (reps >= threshold) {
                return Hit{true, L, reps, tail_[n - static_cast<size_t>(L)]};
            }
        }
        return Hit{};
    }

    Config cfg_{};
    std::vector<int32_t> tail_;
    bool in_episode_ = false;
    int quiet_streak_ = 0;
    int suppressed_in_episode_ = 0;
    int suppress_left_ = 0;
    int32_t suppress_tok_ = -1;
    int period_ = 0;
    int repeats_ = 0;
    std::vector<int32_t> pattern_;
};

}  // namespace qwen4