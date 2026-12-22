// src/poly/guesses_test.cpp - Guesses on a machine whose times are set: the block goes on guessing after a slow
// stretch, a stalled round and a stalled ask, comes back when windows begin to pay, and costs little where they
// do not.
//
//   g++ -std=c++20 -Iinclude src/poly/guesses_test.cpp src/spec/draft_policy.cpp -o guesses_test && ./guesses_test
#include "guesses.hpp"

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>

using strata::poly::Guesses;
using strata::spec::DraftPolicy;

namespace {

int checks = 0;
void check(bool ok, const char* what, double got) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s (%.3f)\n", what, got);
        std::exit(1);
    }
}

// A token alone takes `one` ms, a token more in a window `step` of that, and asking the block `ask`: a block that
// is a model of its own, as Gemma 4's, takes about this much of a token.  A round's time is multiplied by
// slow(round), an ask's by slow_ask(round).
struct Machine {
    double one = 18.0, step = 0.33, ask = 5.0;
    std::function<double(long long)> slow = [](long long) { return 1.0; };
    std::function<double(long long)> slow_ask = [](long long) { return 1.0; };
};

struct Sum {
    long long rounds = 0, windows = 0, tokens = 0;
    double ms = 0.0;
    double share() const { return double(windows) / double(rounds); }   // of the rounds, those with a guess in
    double rate() const { return 1000.0 * double(tokens) / ms; }        // tokens a second
};

// Rounds as Session::generate() makes them, without repeats.  More than half of the block's guesses are nearly
// sure, some are likely and a few are not, and a guess is right as often as the block says.
template<class G>
struct Play {
    G g;
    DraftPolicy policy{4};
    std::mt19937 rng{20261010};
    long long round = 0;

    Sum rounds(const Machine& m, long long n) {
        Sum s;
        std::uniform_real_distribution<double> u(0.0, 1.0);
        for (long long i = 0; i < n; ++i, ++round) {
            const bool ask = g.begin(true, policy);
            bool right[3] = {};
            double asking = 0.0;
            int n_d = 0;
            if (ask)
                for (; n_d < 3 && g.wants(n_d); ++n_d) {
                    const double kind = u(rng);
                    const double p = kind < 0.55 ? 0.85 + 0.14 * u(rng) : kind < 0.85 ? 0.5 + 0.35 * u(rng) : 0.05 + 0.45 * u(rng);
                    const double took = m.ask * m.slow_ask(round);
                    asking += took;
                    right[n_d] = u(rng) < p;
                    if (!g.takes(n_d, p, took)) break;
                }
            const int t = 1 + n_d;
            int ok = 0;
            while (ok < n_d && right[ok]) ++ok;
            const double ms = m.one * (1.0 + m.step * (t - 1)) * m.slow(round) + asking;
            policy.observe(false, t, ok, 0, g.end(t, 1 + ok, ms, false));
            ++s.rounds, s.windows += t > 1, s.tokens += 1 + ok, s.ms += ms;
        }
        return s;
    }
};

// What each case measures, for any rule with Guesses' four calls.
struct Cases {
    double steady = 0, steady_rate = 0;   // the share of rounds with a guess on the machine as it is, and tokens/s
    double after_stretch = 0;             // that share after 30 rounds that took 20 times as long
    double after_round = 0;               // after one round that took 30 times as long
    double after_ask = 0;                 // after one ask that took 100 times as long
    double after_cold = 0;                // after 400 rounds in which a token more cost nearly a token
    double dear_rate = 0;                 // tokens/s where a token more always costs nearly a token
};

template<class G>
Cases cases() {
    Cases c;
    const Machine plain;
    {
        Play<G> p;
        p.rounds(plain, 300);
        const Sum s = p.rounds(plain, 2000);
        c.steady = s.share(), c.steady_rate = s.rate();
    }
    {
        Play<G> p;
        Machine m;
        m.slow = [](long long r) { return r >= 300 && r < 330 ? 20.0 : 1.0; };
        p.rounds(m, 300 + 30 + 100);
        c.after_stretch = p.rounds(m, 300).share();
    }
    {
        Play<G> p;
        Machine m;
        m.slow = [](long long r) { return r == 300 ? 30.0 : 1.0; };
        p.rounds(m, 301);
        c.after_round = p.rounds(m, 300).share();
    }
    {
        Play<G> p;
        Machine m;
        m.slow_ask = [](long long r) { return r == 300 ? 100.0 : 1.0; };
        p.rounds(m, 301);
        c.after_ask = p.rounds(m, 300).share();
    }
    {
        Play<G> p;
        Machine dear;
        dear.step = 0.97;
        p.rounds(dear, 400);
        p.rounds(plain, 150);
        c.after_cold = p.rounds(plain, 300).share();
    }
    {
        Play<G> p;
        Machine dear;
        dear.step = 0.97;
        p.rounds(dear, 300);
        c.dear_rate = p.rounds(dear, 4000).rate();
    }
    return c;
}

}  // namespace

#ifndef GUESSES_TEST_NO_MAIN
int main() {
    const Cases c = cases<Guesses>();
    const double alone = 1000.0 / Machine().one;   // tokens a second without a guess
    check(c.steady > 0.8, "on a machine as it is, most rounds have a guess", c.steady);
    check(c.steady_rate > 1.05 * alone, "and the answer is written faster for them", c.steady_rate / alone);
    check(c.after_stretch > 0.9 * c.steady, "the guesses come back after a slow stretch", c.after_stretch);
    check(c.after_round > 0.9 * c.steady, "one stalled round does not stop them", c.after_round);
    check(c.after_ask > 0.9 * c.steady, "nor does one stalled ask", c.after_ask);
    check(c.after_cold > 0.9 * c.steady, "they begin when windows begin to pay", c.after_cold);
    check(c.dear_rate > 0.97 * alone, "where a window does not pay, looking again costs under 3%", c.dear_rate / alone);

    // AngelSpec D-cut: fast full-VRAM GPU (step = 0.05) should keep deeper windows; slow verify (step = 0.45) with
    // overconfident tail probabilities should truncate and beat naive full-block verify.
    {
        std::mt19937 rng{4242};
        std::uniform_real_distribution<double> u(0.0, 1.0);
        // Overconfident top-16 probabilities (reported ~0.85 while true acceptance decays by slot)
        const double true_p[7] = {0.82, 0.72, 0.60, 0.45, 0.30, 0.20, 0.15};
        const float rep_p[7] = {0.92f, 0.88f, 0.85f, 0.80f, 0.75f, 0.70f, 0.65f};
        auto run_sim = [&](double step, bool use_dcut) {
            Guesses g;
            DraftPolicy pol{8};
            double tot_ms = 0.0;
            long long tot_tok = 0, tot_k = 0;
            const int rounds = 600;
            for (int r = 0; r < rounds; ++r) {
                g.begin(true, pol, true);
                const int k = use_dcut ? g.choose_block(rep_p, 7, 1.5) : 7;
                int ok = 0;
                while (ok < k && u(rng) < true_p[ok]) ++ok;
                const double vms = 10.0 * (1.0 + step * double(k));
                const double ms = vms + 1.5;
                if (use_dcut) g.observe_block(k, ok);
                g.end(1 + k, 1 + ok, ms, false);
                if (r >= 100) {
                    tot_ms += ms;
                    tot_tok += 1 + ok;
                    tot_k += k;
                }
            }
            return std::pair<double, double>{1000.0 * double(tot_tok) / tot_ms, double(tot_k) / 500.0};
        };
        const auto [fast_rate, fast_k] = run_sim(0.05, true);
        const auto [fast_full, _f] = run_sim(0.05, false);
        const auto [slow_dcut, slow_k] = run_sim(0.45, true);
        const auto [slow_full, _s] = run_sim(0.45, false);
        check(fast_k > slow_k + 1.0, "D-cut keeps deeper windows on fast GPU than slow verify", fast_k - slow_k);
        check(slow_dcut > slow_full * 1.10, "D-cut beats naive full-block when verify is expensive", slow_dcut / slow_full);
        check(fast_rate >= fast_full * 0.99 && fast_rate > 205.0,
              "D-cut matches or beats full-block on fast full-VRAM GPU", fast_rate / fast_full);
    }
    // Fixed-cost deterministic mode (STRATA_GUESS_FIXED=1 / T=0 auto-fixed):
    // wall-clock stalls (20x-50x jitter) and CUDA Graph capture rounds (recorded=true/false) must NOT change
    // any sequential or D-cut window size decision.
    {
        auto run_fixed_seq = [&](double slow_mult, bool flip_recorded) {
            Guesses g;
            g.set_fixed(true);
            DraftPolicy pol{8};
            pol.set_fixed_costs(nullptr, 0);
            std::mt19937 rng{991122};
            std::uniform_real_distribution<double> u(0.0, 1.0);
            std::vector<int> trace;
            for (int r = 0; r < 200; ++r) {
                const bool ask = g.begin(true, pol, false);
                trace.push_back(ask ? 1 : 0);
                int n_d = 0;
                float dp[7] = {};
                bool ok_arr[7] = {};
                if (ask) {
                    for (; n_d < 7 && g.wants(n_d); ++n_d) {
                        const double p = 0.45 + 0.54 * u(rng);
                        dp[n_d] = (float) p;
                        ok_arr[n_d] = u(rng) < p;
                        const double ask_ms = (r % 7 == 0 ? 40.0 * slow_mult : 0.4 * slow_mult);
                        if (!g.takes(n_d, p, ask_ms)) break;
                    }
                    if (n_d > 0) g.record_seq(dp, n_d);
                }
                const int t_win = 1 + n_d;
                trace.push_back(t_win);
                int ok = 0;
                while (ok < n_d && ok_arr[ok]) ++ok;
                const bool rec = flip_recorded ? (r < 12 || r % 11 == 0) : false;
                const double ms = (r % 5 == 0 ? 80.0 * slow_mult : 4.5 * slow_mult) * (1.0 + 0.2 * n_d);
                g.observe_block(n_d, ok);
                pol.observe(false, t_win, ok, 0, g.end(t_win, 1 + ok, ms, rec, false));
            }
            return trace;
        };
        const auto tr_a = run_fixed_seq(1.0, false);
        const auto tr_b = run_fixed_seq(25.0, true);
        check(tr_a == tr_b, "fixed sequential Guesses is 100% invariant to wall-clock jitter and graph recording",
              (double) (tr_a == tr_b));
        int multi = 0;
        for (size_t i = 1; i < tr_a.size(); i += 2) multi += tr_a[i] > 1;
        check(multi > 150, "fixed sequential Guesses still chooses multi-token speculative windows", (double) multi);

        auto run_fixed_dcut = [&](double slow_mult, bool flip_recorded) {
            Guesses g;
            g.set_fixed(true);
            DraftPolicy pol{8};
            pol.set_fixed_costs(nullptr, 0);
            std::mt19937 rng{773311};
            std::uniform_real_distribution<double> u(0.0, 1.0);
            std::vector<int> trace;
            for (int r = 0; r < 200; ++r) {
                const bool ask = g.begin(true, pol, true);
                check(g.has_ask_ms(), "fixed mode has_ask_ms() is true from round 1", 1.0);
                float rep_p[7];
                for (int i = 0; i < 7; ++i) rep_p[i] = (float) (0.94 - 0.08 * i + 0.04 * (u(rng) - 0.5));
                const double ask_ms = (r % 3 == 0 ? 50.0 * slow_mult : 1.2 * slow_mult);
                const int k = ask ? g.choose_block(rep_p, 7, ask_ms) : 0;
                trace.push_back(k);
                int ok = 0;
                while (ok < k && u(rng) < rep_p[ok] * 0.9) ++ok;
                const bool rec = flip_recorded ? (r < 8 || r % 9 == 0) : false;
                const double ms = (r % 4 == 0 ? 120.0 * slow_mult : 9.0 * slow_mult);
                g.observe_block(k, ok);
                pol.observe(false, 1 + k, ok, 0, g.end(1 + k, 1 + ok, ms, rec, true));
            }
            return trace;
        };
        const auto dc_a = run_fixed_dcut(1.0, false);
        const auto dc_b = run_fixed_dcut(30.0, true);
        check(dc_a == dc_b, "fixed D-cut Guesses is 100% invariant to wall-clock jitter and graph recording",
              (double) (dc_a == dc_b));
        int dc_multi = 0;
        for (int k : dc_a) dc_multi += k >= 2;
        check(dc_multi > 150, "fixed D-cut Guesses still selects deep speculative windows", (double) dc_multi);
    }

    std::printf("guesses_test: %d checks passed\n", checks);
    return 0;
}
#endif
