#include "ddz_core.h"

#include <cstring>
#include <numeric>
#include <sstream>

namespace ddz {

namespace {
constexpr const char* RANK_NAMES[NUM_RANKS] = {
    "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2", "SJ", "BJ"
};

constexpr const char* KIND_NAMES[ACT_KIND_COUNT] = {
    "PASS", "SINGLE", "PAIR", "TRIPLE", "TRIPLE+1", "TRIPLE+2",
    "STRAIGHT", "PAIR_CHAIN", "TRIPLE_CHAIN", "AIRPLANE+1", "AIRPLANE+2",
    "4+2S", "4+2P", "BOMB", "ROCKET",
    "NO_CALL", "CALL", "NO_ROB", "ROB", "NO_DOUBLE", "DOUBLE"
};
}  // namespace

RuleConfig make_rule_config(const std::string& rule_name) {
    RuleConfig cfg{};
    if (rule_name == "dz_fixed_v1") {
        cfg.rule_id = RULE_DZ_FIXED_V1;
        cfg.has_auction = false;
        cfg.has_double = false;
        cfg.has_spring = false;
        cfg.allow_dup_airplane_single_wings = false;
        cfg.max_redeals = DEFAULT_MAX_REDEALS;
        return cfg;
    }
    if (rule_name == "classic_rob_v1") {
        cfg.rule_id = RULE_CLASSIC_ROB_V1;
        cfg.has_auction = true;
        cfg.has_double = true;
        cfg.has_spring = true;
        cfg.allow_dup_airplane_single_wings = false;
        cfg.max_redeals = DEFAULT_MAX_REDEALS;
        return cfg;
    }
    throw std::invalid_argument("Unknown rule_id: " + rule_name);
}

std::string rule_id_to_string(RuleId id) {
    switch (id) {
        case RULE_DZ_FIXED_V1: return "dz_fixed_v1";
        case RULE_CLASSIC_ROB_V1: return "classic_rob_v1";
        default: throw std::invalid_argument("Invalid RuleId");
    }
}

ActionRec make_simple_action(uint8_t kind) {
    ActionRec a{};
    a.kind = kind;
    a.main = MAIN_NONE;
    a.run = 0;
    a.n = 0;
    return a;
}

ActionRec action_from_bytes(const uint8_t* ptr) {
    ActionRec a{};
    std::memcpy(a.counts.data(), ptr, NUM_RANKS);
    a.kind = ptr[15];
    a.main = ptr[16];
    a.run = ptr[17];
    a.n = ptr[18];
    return a;
}

void action_to_bytes(const ActionRec& a, uint8_t* ptr) {
    std::memcpy(ptr, a.counts.data(), NUM_RANKS);
    ptr[15] = a.kind;
    ptr[16] = a.main;
    ptr[17] = a.run;
    ptr[18] = a.n;
}

int hand_count(const Hand& h) noexcept {
    int total = 0;
    for (uint8_t c : h) total += c;
    return total;
}

std::string format_hand(const Hand& h) {
    std::ostringstream oss;
    bool first = true;
    for (int r = 0; r < NUM_RANKS; ++r) {
        for (int k = 0; k < h[r]; ++k) {
            if (!first) oss << ' ';
            oss << RANK_NAMES[r];
            first = false;
        }
    }
    return oss.str();
}

std::string format_action(const ActionRec& a) {
    if (a.kind == ACT_PASS) return "PASS";
    if (a.kind >= ACT_NO_CALL && a.kind < ACT_KIND_COUNT) {
        return KIND_NAMES[a.kind];
    }
    std::ostringstream oss;
    if (a.kind < ACT_KIND_COUNT) {
        oss << KIND_NAMES[a.kind] << "[" << format_hand(a.counts) << "]";
    } else {
        oss << "INVALID(" << static_cast<int>(a.kind) << ")";
    }
    return oss.str();
}

uint64_t derive_deal_seed(uint64_t match_seed, uint32_t redeal_idx) noexcept {
    // Independent seed mixing from (match_seed, redeal_idx)
    uint64_t x = match_seed ^ (static_cast<uint64_t>(redeal_idx) * 0x9e3779b97f4a7c15ULL + 0xbf58476d1ce4e5b9ULL);
    SplitMix64 sm(x);
    return sm.next();
}

Deal deal_cards(uint64_t match_seed, uint32_t redeal_idx, RuleId rule_id) {
    SplitMix64 rng(derive_deal_seed(match_seed, redeal_idx));
    std::array<uint8_t, 54> deck{};
    int idx = 0;
    for (int r = 0; r < NUM_RANKS; ++r) {
        for (int c = 0; c < DECK_COUNTS[r]; ++c) {
            deck[idx++] = static_cast<uint8_t>(r);
        }
    }
    // Fisher-Yates shuffle
    for (int i = 53; i > 0; --i) {
        int j = static_cast<int>(rng.uniform(static_cast<uint64_t>(i + 1)));
        std::swap(deck[i], deck[j]);
    }

    Deal d{};
    for (int s = 0; s < 3; ++s) {
        for (int k = 0; k < 17; ++k) {
            d.hands[s][deck[s * 17 + k]] += 1;
        }
    }
    for (int k = 51; k < 54; ++k) {
        d.bottom[deck[k]] += 1;
    }

    if (rule_id == RULE_DZ_FIXED_V1) {
        d.landlord = static_cast<int8_t>(rng.uniform(3));
        d.first_caller = SEAT_NONE;
    } else {
        d.landlord = SEAT_NONE;
        d.first_caller = static_cast<int8_t>(rng.uniform(3));
    }
    return d;
}

void validate_deal(const Deal& d, RuleId rule_id) {
    Hand total{};
    for (int s = 0; s < 3; ++s) {
        int cnt = hand_count(d.hands[s]);
        if (cnt != 17) {
            throw std::invalid_argument("Each seat initial hand must have exactly 17 cards");
        }
        for (int r = 0; r < NUM_RANKS; ++r) total[r] += d.hands[s][r];
    }
    if (hand_count(d.bottom) != 3) {
        throw std::invalid_argument("Bottom must have exactly 3 cards");
    }
    for (int r = 0; r < NUM_RANKS; ++r) {
        total[r] += d.bottom[r];
        if (total[r] != DECK_COUNTS[r]) {
            throw std::invalid_argument("Deal card counts do not sum to a valid 54-card deck");
        }
    }
    if (rule_id == RULE_DZ_FIXED_V1) {
        if (d.landlord < 0 || d.landlord > 2) {
            throw std::invalid_argument("dz_fixed_v1 deal must specify landlord in 0..2");
        }
    } else {
        if (d.first_caller < 0 || d.first_caller > 2) {
            throw std::invalid_argument("classic_rob_v1 deal must specify first_caller in 0..2");
        }
    }
}

}  // namespace ddz
