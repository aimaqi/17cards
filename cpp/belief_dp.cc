#include "ddz_search.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

namespace ddz {

namespace {

constexpr double NEG_INF = -std::numeric_limits<double>::infinity();
constexpr double LOG_FACT[5] = {
    0.0,
    0.0,
    0.69314718055994530942,
    1.79175946922805500081,
    3.17805383034794561965
};

inline double logaddexp(double a, double b) noexcept {
    if (a == NEG_INF) return b;
    if (b == NEG_INF) return a;
    if (a < b) std::swap(a, b);
    return a + std::log1p(std::exp(b - a));
}

struct BeliefProblem {
    bool feasible = false;
    bool used_uniform_fallback = false;
    std::array<std::array<int, 3>, NUM_RANKS> lower{};
    std::array<int, NUM_RANKS> m{};
    std::array<int, NUM_RANKS + 1> rem_after{};
    std::array<int, 3> cap{};
    std::array<std::array<double, 3>, NUM_RANKS> score{};  // beta / tau_b
    // DP table F[r][c0][c1] for r in 0..15, c0 in 0..cap[0], c1 in 0..cap[1]
    int stride0 = 1;
    int stride1 = 1;
    std::vector<double> dp;

    inline double& F(int r, int c0, int c1) noexcept {
        return dp[(r * stride0 + c0) * stride1 + c1];
    }
    inline double F(int r, int c0, int c1) const noexcept {
        return dp[(r * stride0 + c0) * stride1 + c1];
    }
};

BeliefProblem build_belief_dp(
    const uint8_t* cards_7x15,
    const uint8_t* public_109,
    const float* beta_15x3,
    double tau_b) {
    BeliefProblem prob{};

    // 1. Determine hard lower bounds l_{r,h} (SPEC Section 5.1)
    bool bottom_rev = (public_109[38] != 0);
    int rel_landlord = -1;
    if (public_109[15 + 1] != 0) rel_landlord = 1;
    else if (public_109[15 + 2] != 0) rel_landlord = 2;

    std::array<int, 3> sum_l = {0, 0, 0};
    int sum_m = 0;
    for (int r = 0; r < NUM_RANKS; ++r) {
        prob.lower[r] = {0, 0, 0};
        if (bottom_rev && rel_landlord == 1) {
            int bot = cards_7x15[4 * NUM_RANKS + r];
            int played_L = cards_7x15[2 * NUM_RANKS + r];
            prob.lower[r][0] = std::max(0, bot - played_L);
        } else if (bottom_rev && rel_landlord == 2) {
            int bot = cards_7x15[4 * NUM_RANKS + r];
            int played_L = cards_7x15[3 * NUM_RANKS + r];
            prob.lower[r][1] = std::max(0, bot - played_L);
        }
        int u = static_cast<int>(cards_7x15[6 * NUM_RANKS + r]);
        int l_tot = prob.lower[r][0] + prob.lower[r][1] + prob.lower[r][2];
        if (l_tot > u) {
            prob.feasible = false;
            return prob;
        }
        prob.m[r] = u - l_tot;
        sum_m += prob.m[r];
        for (int h = 0; h < 3; ++h) sum_l[h] += prob.lower[r][h];
    }

    // 2. Remaining container capacities C_h = n_h - sum_r l_{r,h}
    int n0 = static_cast<int>(public_109[23 + 1]);
    int n1 = static_cast<int>(public_109[23 + 2]);
    int n2 = bottom_rev ? 0 : 3;
    prob.cap[0] = n0 - sum_l[0];
    prob.cap[1] = n1 - sum_l[1];
    prob.cap[2] = n2 - sum_l[2];
    if (prob.cap[0] < 0 || prob.cap[1] < 0 || prob.cap[2] < 0 ||
        prob.cap[0] + prob.cap[1] + prob.cap[2] != sum_m) {
        prob.feasible = false;
        return prob;
    }

    // 3. Validate beta & tau_b; fall back to beta=0 if any non-finite (SPEC Section 5.1)
    bool finite_ok = std::isfinite(tau_b) && tau_b > 1e-8;
    if (finite_ok && beta_15x3 != nullptr) {
        for (int i = 0; i < NUM_RANKS * 3; ++i) {
            if (!std::isfinite(beta_15x3[i])) {
                finite_ok = false;
                break;
            }
        }
    } else if (beta_15x3 == nullptr) {
        finite_ok = false;
    }

    prob.used_uniform_fallback = !finite_ok;
    for (int r = 0; r < NUM_RANKS; ++r) {
        for (int h = 0; h < 3; ++h) {
            prob.score[r][h] = finite_ok ? (static_cast<double>(beta_15x3[r * 3 + h]) / tau_b) : 0.0;
        }
    }

    // 4. Suffix totals rem_after[r] = sum_{k=r}^{14} m[k]
    prob.rem_after[NUM_RANKS] = 0;
    for (int r = NUM_RANKS - 1; r >= 0; --r) {
        prob.rem_after[r] = prob.rem_after[r + 1] + prob.m[r];
    }

    // 5. Log-space suffix DP: F(r, c0, c1) with c2 = rem_after[r] - c0 - c1
    prob.stride0 = prob.cap[0] + 1;
    prob.stride1 = prob.cap[1] + 1;
    prob.dp.assign(static_cast<size_t>(NUM_RANKS + 1) * prob.stride0 * prob.stride1, NEG_INF);
    prob.F(NUM_RANKS, 0, 0) = 0.0;

    for (int r = NUM_RANKS - 1; r >= 0; --r) {
        const int mr = prob.m[r];
        const int rem = prob.rem_after[r];
        const int c0_max = std::min(prob.cap[0], rem);
        const int c1_max = std::min(prob.cap[1], rem);
        const double b0 = prob.score[r][0];
        const double b1 = prob.score[r][1];
        const double b2 = prob.score[r][2];
        const double lfm = LOG_FACT[mr];

        for (int c0 = 0; c0 <= c0_max; ++c0) {
            int c1_lo = std::max(0, rem - c0 - prob.cap[2]);
            int c1_hi = std::min(c1_max, rem - c0);
            for (int c1 = c1_lo; c1 <= c1_hi; ++c1) {
                int c2 = rem - c0 - c1;
                double acc = NEG_INF;
                int x0_hi = std::min(mr, c0);
                for (int x0 = 0; x0 <= x0_hi; ++x0) {
                    int left = mr - x0;
                    int x1_lo = std::max(0, left - c2);
                    int x1_hi = std::min(left, c1);
                    for (int x1 = x1_lo; x1 <= x1_hi; ++x1) {
                        int x2 = left - x1;
                        double nxt = prob.F(r + 1, c0 - x0, c1 - x1);
                        if (nxt == NEG_INF) continue;
                        double lw = lfm - LOG_FACT[x0] - LOG_FACT[x1] - LOG_FACT[x2] +
                                    x0 * b0 + x1 * b1 + x2 * b2;
                        acc = logaddexp(acc, lw + nxt);
                    }
                }
                prob.F(r, c0, c1) = acc;
            }
        }
    }

    double log_z = prob.F(0, prob.cap[0], prob.cap[1]);
    prob.feasible = std::isfinite(log_z);
    return prob;
}

}  // namespace

BeliefSampleResult belief_sample_worlds(
    const uint8_t* cards_7x15,
    const uint8_t* public_109,
    const float* beta_15x3,
    double tau_b,
    int num_worlds,
    uint64_t seed) {
    BeliefSampleResult res{};
    BeliefProblem prob = build_belief_dp(cards_7x15, public_109, beta_15x3, tau_b);
    res.feasible = prob.feasible;
    res.used_uniform_fallback = prob.used_uniform_fallback;
    if (!prob.feasible || num_worlds <= 0) return res;

    res.log_z = prob.F(0, prob.cap[0], prob.cap[1]);
    res.num_worlds = num_worlds;
    res.worlds.assign(static_cast<size_t>(num_worlds) * 3 * NUM_RANKS, 0);

    SplitMix64 rng(seed);
    struct Choice {
        int x0, x1, x2;
        double weight;
    };
    std::array<Choice, 16> choices{};  // max triples for m<=4 is (4+2 choose 2)=15

    for (int w = 0; w < num_worlds; ++w) {
        uint8_t* dst = res.worlds.data() + static_cast<size_t>(w) * 3 * NUM_RANKS;
        int c0 = prob.cap[0];
        int c1 = prob.cap[1];

        for (int r = 0; r < NUM_RANKS; ++r) {
            const int mr = prob.m[r];
            const int c2 = prob.rem_after[r] - c0 - c1;
            const double cur_f = prob.F(r, c0, c1);
            const double b0 = prob.score[r][0];
            const double b1 = prob.score[r][1];
            const double b2 = prob.score[r][2];
            const double lfm = LOG_FACT[mr];

            int n_ch = 0;
            double sum_p = 0.0;
            int x0_hi = std::min(mr, c0);
            for (int x0 = 0; x0 <= x0_hi; ++x0) {
                int left = mr - x0;
                int x1_lo = std::max(0, left - c2);
                int x1_hi = std::min(left, c1);
                for (int x1 = x1_lo; x1 <= x1_hi; ++x1) {
                    int x2 = left - x1;
                    double nxt = prob.F(r + 1, c0 - x0, c1 - x1);
                    if (nxt == NEG_INF) continue;
                    double lw = lfm - LOG_FACT[x0] - LOG_FACT[x1] - LOG_FACT[x2] +
                                x0 * b0 + x1 * b1 + x2 * b2;
                    double p = std::exp(lw + nxt - cur_f);
                    choices[n_ch++] = Choice{x0, x1, x2, p};
                    sum_p += p;
                }
            }

            // Draw uniform u in [0, sum_p)
            double u = (static_cast<double>(rng.next() >> 11) * (1.0 / 9007199254740992.0)) * sum_p;
            int pick = n_ch - 1;
            double cum = 0.0;
            for (int k = 0; k < n_ch; ++k) {
                cum += choices[k].weight;
                if (u < cum) {
                    pick = k;
                    break;
                }
            }

            const auto& ch = choices[pick];
            dst[0 * NUM_RANKS + r] = static_cast<uint8_t>(prob.lower[r][0] + ch.x0);
            dst[1 * NUM_RANKS + r] = static_cast<uint8_t>(prob.lower[r][1] + ch.x1);
            dst[2 * NUM_RANKS + r] = static_cast<uint8_t>(prob.lower[r][2] + ch.x2);
            c0 -= ch.x0;
            c1 -= ch.x1;
        }
    }

    return res;
}

BeliefEnumResult belief_enumerate_worlds(
    const uint8_t* cards_7x15,
    const uint8_t* public_109,
    const float* beta_15x3,
    double tau_b,
    int max_worlds) {
    BeliefEnumResult res{};
    BeliefProblem prob = build_belief_dp(cards_7x15, public_109, beta_15x3, tau_b);
    res.feasible = prob.feasible;
    res.used_uniform_fallback = prob.used_uniform_fallback;
    if (!prob.feasible || max_worlds <= 0) return res;

    res.log_z = prob.F(0, prob.cap[0], prob.cap[1]);

    // DFS enumeration with exact cap check; aborts immediately if worlds exceed max_worlds
    std::array<uint8_t, 3 * NUM_RANKS> cur{};
    bool overflow = false;

    auto dfs = [&](auto&& self, int r, int c0, int c1, double acc_logw) -> void {
        if (overflow) return;
        if (r == NUM_RANKS) {
            if (res.num_worlds >= max_worlds) {
                overflow = true;
                return;
            }
            res.worlds.insert(res.worlds.end(), cur.begin(), cur.end());
            res.probs.push_back(std::exp(acc_logw - res.log_z));
            res.num_worlds += 1;
            return;
        }

        const int mr = prob.m[r];
        const int c2 = prob.rem_after[r] - c0 - c1;
        const double b0 = prob.score[r][0];
        const double b1 = prob.score[r][1];
        const double b2 = prob.score[r][2];
        const double lfm = LOG_FACT[mr];

        int x0_hi = std::min(mr, c0);
        for (int x0 = 0; x0 <= x0_hi; ++x0) {
            int left = mr - x0;
            int x1_lo = std::max(0, left - c2);
            int x1_hi = std::min(left, c1);
            for (int x1 = x1_lo; x1 <= x1_hi; ++x1) {
                int x2 = left - x1;
                if (prob.F(r + 1, c0 - x0, c1 - x1) == NEG_INF) continue;
                cur[0 * NUM_RANKS + r] = static_cast<uint8_t>(prob.lower[r][0] + x0);
                cur[1 * NUM_RANKS + r] = static_cast<uint8_t>(prob.lower[r][1] + x1);
                cur[2 * NUM_RANKS + r] = static_cast<uint8_t>(prob.lower[r][2] + x2);
                double lw = lfm - LOG_FACT[x0] - LOG_FACT[x1] - LOG_FACT[x2] +
                            x0 * b0 + x1 * b1 + x2 * b2;
                self(self, r + 1, c0 - x0, c1 - x1, acc_logw + lw);
                if (overflow) return;
            }
        }
    };

    dfs(dfs, 0, prob.cap[0], prob.cap[1], 0.0);
    if (overflow) {
        // SPEC Section 5.2: never use partial prefix of enumeration! Clear and signal incomplete.
        res.complete = false;
        res.num_worlds = 0;
        res.worlds.clear();
        res.probs.clear();
    } else {
        res.complete = true;
        // Renormalize probs strictly to 1.0 to eliminate FP rounding drift
        double s = 0.0;
        for (double p : res.probs) s += p;
        if (s > 0.0) {
            for (double& p : res.probs) p /= s;
        }
    }
    return res;
}

double belief_joint_nll(
    const uint8_t* cards_7x15,
    const uint8_t* public_109,
    const uint8_t* private_3x15,
    const float* beta_15x3,
    double tau_b) {
    BeliefProblem prob = build_belief_dp(cards_7x15, public_109, beta_15x3, tau_b);
    if (!prob.feasible) return std::numeric_limits<double>::quiet_NaN();

    double log_z = prob.F(0, prob.cap[0], prob.cap[1]);
    double log_w_true = 0.0;
    for (int r = 0; r < NUM_RANKS; ++r) {
        int x0 = static_cast<int>(private_3x15[0 * NUM_RANKS + r]) - prob.lower[r][0];
        int x1 = static_cast<int>(private_3x15[1 * NUM_RANKS + r]) - prob.lower[r][1];
        int x2 = static_cast<int>(private_3x15[2 * NUM_RANKS + r]) - prob.lower[r][2];
        if (x0 < 0 || x1 < 0 || x2 < 0 || x0 + x1 + x2 != prob.m[r]) {
            return std::numeric_limits<double>::infinity();
        }
        log_w_true += LOG_FACT[prob.m[r]] - LOG_FACT[x0] - LOG_FACT[x1] - LOG_FACT[x2] +
                      x0 * prob.score[r][0] + x1 * prob.score[r][1] + x2 * prob.score[r][2];
    }
    return log_z - log_w_true;
}

RootSnapshot root_snapshot_from_view(
    int root_seat,
    const uint8_t* cards_7x15,
    const uint8_t* public_109,
    const uint8_t* hist_Hx20,
    const uint8_t* mask_H,
    int H) {
    RootSnapshot snap{};
    snap.root_seat = static_cast<int8_t>(root_seat);
    snap.rule_id = (public_109[108] != 0) ? RULE_CLASSIC_ROB_V1 : RULE_DZ_FIXED_V1;

    auto rel_to_abs = [root_seat](int rel) -> int8_t {
        return static_cast<int8_t>((root_seat + rel) % 3);
    };

    // Landlord (public[15:19])
    snap.landlord = SEAT_NONE;
    for (int rel = 0; rel < 3; ++rel) {
        if (public_109[15 + rel] != 0) snap.landlord = rel_to_abs(rel);
    }
    // Table owner (public[19:23])
    snap.table_owner = SEAT_NONE;
    for (int rel = 0; rel < 3; ++rel) {
        if (public_109[19 + rel] != 0) snap.table_owner = rel_to_abs(rel);
    }
    // First caller (public[4:7]) & caller (public[7:11])
    snap.first_caller = SEAT_NONE;
    for (int rel = 0; rel < 3; ++rel) {
        if (public_109[4 + rel] != 0) snap.first_caller = rel_to_abs(rel);
    }
    snap.caller = SEAT_NONE;
    for (int rel = 0; rel < 3; ++rel) {
        if (public_109[7 + rel] != 0) snap.caller = rel_to_abs(rel);
    }

    // Pass count (public[29:32])
    snap.pass_count = 0;
    if (public_109[30] != 0) snap.pass_count = 1;
    else if (public_109[31] != 0) snap.pass_count = 2;

    snap.robs = public_109[35];
    snap.bombs = public_109[36];
    snap.rockets = public_109[37];
    snap.bottom_revealed = (public_109[38] != 0);

    std::memcpy(snap.my_hand.data(), cards_7x15 + 0 * NUM_RANKS, NUM_RANKS);
    std::memcpy(snap.bottom.data(), cards_7x15 + 4 * NUM_RANKS, NUM_RANKS);

    for (int rel = 0; rel < 3; ++rel) {
        int abs_s = rel_to_abs(rel);
        std::memcpy(snap.played[abs_s].data(), cards_7x15 + (1 + rel) * NUM_RANKS, NUM_RANKS);
        snap.play_turns[abs_s] = public_109[26 + rel];
        uint8_t ds = DBL_UNKNOWN;
        if (public_109[39 + rel * 3 + DBL_YES] != 0) ds = DBL_YES;
        else if (public_109[39 + rel * 3 + DBL_NO] != 0) ds = DBL_NO;
        snap.double_states[abs_s] = ds;
        snap.double_mult[abs_s] = (ds == DBL_YES) ? 2 : 1;
    }

    // Bid log (public[48:76])
    snap.bid_log_len = 0;
    for (int i = 0; i < 4; ++i) {
        int base = 48 + i * 7;
        int rel_s = -1;
        for (int r = 0; r < 3; ++r) {
            if (public_109[base + r] != 0) rel_s = r;
        }
        int code = -1;
        for (int c = 0; c < 4; ++c) {
            if (public_109[base + 3 + c] != 0) code = c;
        }
        if (rel_s >= 0 && code >= 0) {
            snap.bid_log[snap.bid_log_len++] = BidEntry{
                static_cast<uint8_t>(rel_to_abs(rel_s)),
                static_cast<uint8_t>(code)
            };
        }
    }

    // Table action (cards[5] + public[76:107])
    snap.table_action = make_simple_action(ACT_PASS);
    if (snap.table_owner != SEAT_NONE) {
        std::memcpy(snap.table_action.counts.data(), cards_7x15 + 5 * NUM_RANKS, NUM_RANKS);
        for (int k = 0; k < 15; ++k) {
            if (public_109[76 + k] != 0) snap.table_action.kind = static_cast<uint8_t>(k);
        }
        for (int m = 0; m < 15; ++m) {
            if (public_109[91 + m] != 0) snap.table_action.main = static_cast<uint8_t>(m);
        }
        snap.table_action.run = public_109[106];
        snap.table_action.n = static_cast<uint8_t>(hand_count(snap.table_action.counts));
    }

    // Public history (rotate relative seats back to absolute seats)
    snap.hist.clear();
    if (hist_Hx20 != nullptr && mask_H != nullptr && H > 0) {
        snap.hist.reserve(H);
        for (int i = 0; i < H; ++i) {
            if (!mask_H[i]) break;
            const uint8_t* ptr = hist_Hx20 + static_cast<size_t>(i) * HIST_EVENT_BYTES;
            HistEntry e{};
            e.action = action_from_bytes(ptr);
            e.abs_seat = static_cast<uint8_t>(rel_to_abs(ptr[19]));
            snap.hist.push_back(e);
        }
    }

    return snap;
}

}  // namespace ddz
