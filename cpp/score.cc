#include "ddz_core.h"

#include <algorithm>
#include <vector>

namespace ddz {

const std::array<int64_t, NUM_VALUE_BINS>& value_support() {
    static const std::array<int64_t, NUM_VALUE_BINS> kSupport = []() {
        std::vector<int64_t> vals;
        vals.reserve(NUM_VALUE_BINS);
        vals.push_back(0);
        for (int k = 0; k <= 21; ++k) {
            int64_t v = int64_t{1} << k;
            vals.push_back(v);
            vals.push_back(-v);
        }
        for (int k = 0; k <= 19; ++k) {
            int64_t v = int64_t{3} << k;
            vals.push_back(v);
            vals.push_back(-v);
        }
        std::sort(vals.begin(), vals.end());
        vals.erase(std::unique(vals.begin(), vals.end()), vals.end());
        if (vals.size() != NUM_VALUE_BINS) {
            throw std::logic_error("Support Z size mismatch (expected 85)");
        }
        std::array<int64_t, NUM_VALUE_BINS> arr{};
        std::copy(vals.begin(), vals.end(), arr.begin());
        return arr;
    }();
    return kSupport;
}

int score_to_bin(int64_t score) noexcept {
    const auto& sup = value_support();
    auto it = std::lower_bound(sup.begin(), sup.end(), score);
    if (it != sup.end() && *it == score) {
        return static_cast<int>(it - sup.begin());
    }
    return -1;
}

std::array<int64_t, 3> compute_terminal_rewards(
    RuleId rule_id,
    int8_t winner,
    int8_t landlord,
    uint8_t robs,
    uint8_t bombs,
    uint8_t rockets,
    const std::array<uint8_t, 3>& play_turns,
    const std::array<uint8_t, 3>& double_mult,
    bool& out_spring) {
    out_spring = false;
    std::array<int64_t, 3> rew = {0, 0, 0};

    const int f = (landlord + 1) % 3;
    const int g = (landlord + 2) % 3;
    const int64_t w = (winner == landlord) ? 1 : -1;

    if (rule_id == RULE_DZ_FIXED_V1) {
        int shift = static_cast<int>(bombs) + static_cast<int>(rockets);
        int64_t mult = int64_t{1} << shift;
        rew[landlord] = w * 2 * mult;
        rew[f] = -w * mult;
        rew[g] = -w * mult;
    } else {
        bool is_spring = false;
        if (w == 1) {
            is_spring = (play_turns[f] == 0 && play_turns[g] == 0);
        } else {
            is_spring = (play_turns[landlord] == 1);
        }
        out_spring = is_spring;
        int shift = static_cast<int>(robs) + static_cast<int>(bombs) +
                    static_cast<int>(rockets) + (is_spring ? 1 : 0);
        int64_t M = int64_t{1} << shift;
        int64_t dL = double_mult[landlord];
        int64_t df = double_mult[f];
        int64_t dg = double_mult[g];
        rew[landlord] = w * M * dL * (df + dg);
        rew[f] = -w * M * dL * df;
        rew[g] = -w * M * dL * dg;
    }

    // Invariants from SPEC Section 1.2 & 1.3
    if (rew[0] + rew[1] + rew[2] != 0) {
        throw std::logic_error("Zero-sum invariant violated!");
    }
    for (int s = 0; s < 3; ++s) {
        if (rew[s] == 0 || score_to_bin(rew[s]) < 0) {
            throw std::logic_error("Terminal reward outside discrete support Z \\ {0}!");
        }
    }
    return rew;
}

}  // namespace ddz
