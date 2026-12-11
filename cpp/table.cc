#include "ddz_core.h"

#include <algorithm>
#include <cstring>

namespace ddz {

namespace {
inline int rel_seat(int abs_seat, int obs_seat) noexcept {
    return (abs_seat - obs_seat + 3) % 3;
}
}  // namespace

void Table::init_from_deal(const Deal& d) {
    hands_ = d.hands;
    played_ = {};
    play_turns_ = {0, 0, 0};
    bottom_ = d.bottom;
    hist_.clear();
    table_owner_ = SEAT_NONE;
    table_action_ = make_simple_action(ACT_PASS);
    pass_count_ = 0;
    bombs_ = 0;
    rockets_ = 0;
    last_spring_ = false;
    last_reward_ = {0, 0, 0};

    if (cfg_.rule_id == RULE_DZ_FIXED_V1) {
        landlord_ = d.landlord;
        bottom_revealed_ = true;
        for (int r = 0; r < NUM_RANKS; ++r) {
            hands_[landlord_][r] += bottom_[r];
        }
        auction_.init(SEAT_NONE);
        double_states_ = {DBL_NO, DBL_NO, DBL_NO};
        double_mult_ = {1, 1, 1};
        phase_ = PHASE_PLAY;
        current_seat_ = landlord_;
    } else {
        landlord_ = SEAT_NONE;
        bottom_revealed_ = false;
        auction_.init(d.first_caller);
        double_states_ = {DBL_UNKNOWN, DBL_UNKNOWN, DBL_UNKNOWN};
        double_mult_ = {1, 1, 1};
        phase_ = PHASE_CALL;
        current_seat_ = d.first_caller;
    }
}

void Table::reset(uint64_t match_seed, const std::string& rule_name) {
    cfg_ = make_rule_config(rule_name);
    match_seed_ = match_seed;
    redeal_count_ = 0;
    liveness_fault_ = false;
    Deal d = deal_cards(match_seed_, 0, cfg_.rule_id);
    init_from_deal(d);
}

void Table::reset_with_deal(uint64_t match_seed, const std::string& rule_name, const Deal& deal) {
    cfg_ = make_rule_config(rule_name);
    validate_deal(deal, cfg_.rule_id);
    match_seed_ = match_seed;
    redeal_count_ = 0;
    liveness_fault_ = false;
    init_from_deal(deal);
}

std::vector<int> Table::pending() const {
    if (liveness_fault_ || phase_ == PHASE_DONE) return {};
    if (phase_ == PHASE_DOUBLE) return {0, 1, 2};
    return {static_cast<int>(current_seat_)};
}

std::vector<ActionRec> Table::legal(int seat) const {
    if (seat < 0 || seat > 2) {
        throw std::invalid_argument("seat out of range 0..2");
    }
    if (liveness_fault_ || phase_ == PHASE_DONE) return {};
    if (phase_ == PHASE_DOUBLE) {
        return {make_simple_action(ACT_NO_DOUBLE), make_simple_action(ACT_DOUBLE)};
    }
    if (seat != current_seat_) return {};
    if (phase_ == PHASE_CALL) {
        return {make_simple_action(ACT_NO_CALL), make_simple_action(ACT_CALL)};
    }
    if (phase_ == PHASE_ROB) {
        return {make_simple_action(ACT_NO_ROB), make_simple_action(ACT_ROB)};
    }
    // PHASE_PLAY
    bool table_empty = (table_owner_ == SEAT_NONE);
    return generate_legal_play_moves(hands_[seat], table_action_, table_empty, cfg_);
}

StepOutput Table::step(const std::vector<std::pair<int, ActionRec>>& choices) {
    if (liveness_fault_) {
        throw std::runtime_error("Table halted on liveness fault");
    }
    if (phase_ == PHASE_DONE) {
        throw std::invalid_argument("Cannot step a finished game");
    }

    // 1. Atomic validation BEFORE mutating any state!
    auto pend = pending();
    if (choices.size() != pend.size()) {
        throw std::invalid_argument("choices keys count does not match pending()");
    }

    std::array<bool, 3> seen = {false, false, false};
    std::array<ActionRec, 3> by_seat{};
    for (const auto& kv : choices) {
        int s = kv.first;
        if (s < 0 || s > 2 || seen[s]) {
            throw std::invalid_argument("Invalid or duplicate seat in choices");
        }
        if (std::find(pend.begin(), pend.end(), s) == pend.end()) {
            throw std::invalid_argument("Seat in choices is not in pending()");
        }
        auto leg = legal(s);
        if (std::find(leg.begin(), leg.end(), kv.second) == leg.end()) {
            throw std::invalid_argument("Illegal action for seat " + std::to_string(s) +
                                        ": " + format_action(kv.second));
        }
        seen[s] = true;
        by_seat[s] = kv.second;
    }

    // 2. Apply validated transition
    StepOutput out{};

    if (phase_ == PHASE_CALL || phase_ == PHASE_ROB) {
        int8_t s = current_seat_;
        ActionRec act = by_seat[s];
        hist_.push_back(HistEntry{act, static_cast<uint8_t>(s)});

        int8_t final_landlord = SEAT_NONE;
        AuctionOutcome oc = apply_auction_action(auction_, phase_, s, act, final_landlord);
        if (oc == AuctionOutcome::CONTINUE_CALL) {
            phase_ = PHASE_CALL;
            current_seat_ = auction_.current_seat;
        } else if (oc == AuctionOutcome::CONTINUE_ROB) {
            phase_ = PHASE_ROB;
            current_seat_ = auction_.current_seat;
        } else if (oc == AuctionOutcome::REDEAL) {
            redeal_count_ += 1;
            if (redeal_count_ >= cfg_.max_redeals) {
                liveness_fault_ = true;
                out.liveness_fault = true;
                out.redealt = false;
                return out;
            }
            Deal next_deal = deal_cards(match_seed_, redeal_count_, cfg_.rule_id);
            init_from_deal(next_deal);
            out.redealt = true;
        } else if (oc == AuctionOutcome::TO_DOUBLE) {
            landlord_ = final_landlord;
            bottom_revealed_ = true;
            for (int r = 0; r < NUM_RANKS; ++r) {
                hands_[landlord_][r] += bottom_[r];
            }
            double_states_ = {DBL_UNKNOWN, DBL_UNKNOWN, DBL_UNKNOWN};
            phase_ = PHASE_DOUBLE;
            current_seat_ = SEAT_NONE;
        }
        return out;
    }

    if (phase_ == PHASE_DOUBLE) {
        for (int s = 0; s < 3; ++s) {
            bool dbl = (by_seat[s].kind == ACT_DOUBLE);
            double_states_[s] = dbl ? DBL_YES : DBL_NO;
            double_mult_[s] = dbl ? 2 : 1;
        }
        // SPEC Section 2: reveal all 3 doubles in fixed order relative to landlord: L, L+1, L+2
        for (int offset = 0; offset < 3; ++offset) {
            int s = (landlord_ + offset) % 3;
            hist_.push_back(HistEntry{by_seat[s], static_cast<uint8_t>(s)});
        }
        phase_ = PHASE_PLAY;
        current_seat_ = landlord_;
        return out;
    }

    // PHASE_PLAY
    int8_t s = current_seat_;
    ActionRec act = by_seat[s];
    hist_.push_back(HistEntry{act, static_cast<uint8_t>(s)});

    if (act.kind == ACT_PASS) {
        pass_count_ += 1;
        if (pass_count_ == 2) {
            table_owner_ = SEAT_NONE;
            table_action_ = make_simple_action(ACT_PASS);
            pass_count_ = 0;
        }
        current_seat_ = static_cast<int8_t>((s + 1) % 3);
        return out;
    }

    // Non-pass play
    for (int r = 0; r < NUM_RANKS; ++r) {
        hands_[s][r] -= act.counts[r];
        played_[s][r] += act.counts[r];
    }
    play_turns_[s] += 1;
    if (act.kind == ACT_BOMB) bombs_ += 1;
    if (act.kind == ACT_ROCKET) rockets_ += 1;

    table_owner_ = s;
    table_action_ = act;
    pass_count_ = 0;

    if (hand_count(hands_[s]) == 0) {
        bool spring = false;
        auto rew = compute_terminal_rewards(
            cfg_.rule_id, s, landlord_, auction_.robs, bombs_, rockets_,
            play_turns_, double_mult_, spring);
        phase_ = PHASE_DONE;
        current_seat_ = SEAT_NONE;
        last_spring_ = spring;
        last_reward_ = rew;
        out.done = true;
        out.reward = rew;
        out.spring = spring;
        return out;
    }

    current_seat_ = static_cast<int8_t>((s + 1) % 3);
    return out;
}

void Table::encode_obs(
    int obs_seat,
    uint8_t* out_cards,
    uint8_t* out_public,
    uint8_t* out_hist,
    uint8_t* out_mask,
    int hist_cap,
    bool full_history) const {
    if (obs_seat < 0 || obs_seat > 2) {
        throw std::invalid_argument("obs_seat out of range 0..2");
    }

    // 1. cards [7, 15]
    std::memset(out_cards, 0, CARDS_PLANES * NUM_RANKS);
    // Plane 0: observer's current hand
    std::memcpy(out_cards + 0 * NUM_RANKS, hands_[obs_seat].data(), NUM_RANKS);
    // Planes 1,2,3: cumulative played of relative seats 0,1,2
    for (int rel = 0; rel < 3; ++rel) {
        int abs_s = (obs_seat + rel) % 3;
        std::memcpy(out_cards + (1 + rel) * NUM_RANKS, played_[abs_s].data(), NUM_RANKS);
    }
    // Plane 4: revealed original bottom (zeros if not revealed)
    if (bottom_revealed_) {
        std::memcpy(out_cards + 4 * NUM_RANKS, bottom_.data(), NUM_RANKS);
    }
    // Plane 5: active table action counts (zeros if empty)
    if (table_owner_ != SEAT_NONE) {
        std::memcpy(out_cards + 5 * NUM_RANKS, table_action_.counts.data(), NUM_RANKS);
    }
    // Plane 6: unknown = deck - my_hand - sum(played[0..2])
    uint8_t* unk = out_cards + 6 * NUM_RANKS;
    for (int r = 0; r < NUM_RANKS; ++r) {
        int u = static_cast<int>(DECK_COUNTS[r]) - static_cast<int>(hands_[obs_seat][r]) -
                static_cast<int>(played_[0][r]) - static_cast<int>(played_[1][r]) -
                static_cast<int>(played_[2][r]);
        if (u < 0) throw std::logic_error("Negative unknown card count!");
        unk[r] = static_cast<uint8_t>(u);
    }

    // 2. public [109]
    std::memset(out_public, 0, PUBLIC_BYTES);
    // 0:4 phase one-hot (CALL, ROB, DOUBLE, PLAY)
    if (phase_ < 4) {
        out_public[static_cast<int>(phase_)] = 1;
    }
    // 4:7 first_caller relative one-hot (zeros in dz_fixed_v1)
    if (cfg_.rule_id != RULE_DZ_FIXED_V1 && auction_.first_caller != SEAT_NONE) {
        out_public[4 + rel_seat(auction_.first_caller, obs_seat)] = 1;
    }
    // 7:11 caller (rel 0/1/2 or NONE=3)
    if (auction_.caller != SEAT_NONE) {
        out_public[7 + rel_seat(auction_.caller, obs_seat)] = 1;
    } else {
        out_public[7 + 3] = 1;
    }
    // 11:15 temp_landlord (ONLY valid in PHASE_ROB; otherwise NONE=3)
    if (phase_ == PHASE_ROB && auction_.temp_landlord != SEAT_NONE) {
        out_public[11 + rel_seat(auction_.temp_landlord, obs_seat)] = 1;
    } else {
        out_public[11 + 3] = 1;
    }
    // 15:19 final landlord
    if (landlord_ != SEAT_NONE) {
        out_public[15 + rel_seat(landlord_, obs_seat)] = 1;
    } else {
        out_public[15 + 3] = 1;
    }
    // 19:23 table_owner
    if (table_owner_ != SEAT_NONE) {
        out_public[19 + rel_seat(table_owner_, obs_seat)] = 1;
    } else {
        out_public[19 + 3] = 1;
    }
    // 23:26 remaining hand counts of rel seats 0,1,2 (raw uint8, scaled /20 in float)
    // 26:29 non-pass played turns of rel seats 0,1,2 (raw uint8, scaled /20 in float)
    for (int rel = 0; rel < 3; ++rel) {
        int abs_s = (obs_seat + rel) % 3;
        out_public[23 + rel] = static_cast<uint8_t>(hand_count(hands_[abs_s]));
        out_public[26 + rel] = play_turns_[abs_s];
    }
    // 29:32 consecutive passes on table one-hot (0,1,2)
    out_public[29 + std::min<uint8_t>(pass_count_, 2)] = 1;

    // 32:35 remaining rob-eligible mask (only in PHASE_ROB)
    uint8_t rob_mask = auction_.rob_eligible_mask(phase_);
    for (int rel = 0; rel < 3; ++rel) {
        int abs_s = (obs_seat + rel) % 3;
        out_public[32 + rel] = (rob_mask & (1u << abs_s)) ? 1 : 0;
    }
    // 35 robs, 36 bombs, 37 rockets, 38 bottom_revealed
    out_public[35] = auction_.robs;
    out_public[36] = bombs_;
    out_public[37] = rockets_;
    out_public[38] = bottom_revealed_ ? 1 : 0;

    // 39:48 double status per rel seat (UNKNOWN=0, NO=1, YES=2)
    for (int rel = 0; rel < 3; ++rel) {
        int abs_s = (obs_seat + rel) % 3;
        uint8_t ds = (phase_ == PHASE_DOUBLE) ? static_cast<uint8_t>(DBL_UNKNOWN) : double_states_[abs_s];
        out_public[39 + rel * 3 + ds] = 1;
    }

    // 48:76 full call/rob log: 4 slots x (3 rel_seat + 4 action NO_CALL/CALL/NO_ROB/ROB)
    for (uint8_t i = 0; i < auction_.bid_log_len && i < 4; ++i) {
        int base = 48 + i * 7;
        out_public[base + rel_seat(auction_.bid_log[i].abs_seat, obs_seat)] = 1;
        out_public[base + 3 + auction_.bid_log[i].bid_code] = 1;
    }

    // 76:107 current table action: kind(15) + main(15) + run(1); zeros if table empty
    if (table_owner_ != SEAT_NONE) {
        if (table_action_.kind < 15) {
            out_public[76 + table_action_.kind] = 1;
        }
        if (table_action_.main < 15) {
            out_public[91 + table_action_.main] = 1;
        }
        out_public[106] = table_action_.run;
    }

    // 107:109 rule one-hot
    out_public[107 + static_cast<int>(cfg_.rule_id)] = 1;

    // 3. hist_event [hist_cap, 20] & hist_mask [hist_cap]
    std::memset(out_hist, 0, static_cast<size_t>(hist_cap) * HIST_EVENT_BYTES);
    std::memset(out_mask, 0, static_cast<size_t>(hist_cap));

    const int total_h = static_cast<int>(hist_.size());
    int start = 0;
    int count = 0;
    if (full_history) {
        count = std::min(total_h, hist_cap);
        start = total_h - count;  // caller provides hist_cap >= total_h for full prefix
    } else {
        count = std::min(total_h, hist_cap);
        start = total_h - count;  // last hist_cap events
    }

    for (int i = 0; i < count; ++i) {
        const auto& e = hist_[start + i];
        uint8_t* dst = out_hist + i * HIST_EVENT_BYTES;
        action_to_bytes(e.action, dst);
        dst[19] = static_cast<uint8_t>(rel_seat(e.abs_seat, obs_seat));
        out_mask[i] = 1;
    }
}

void Table::encode_private(int obs_seat, uint8_t* out_private) const {
    if (obs_seat < 0 || obs_seat > 2) {
        throw std::invalid_argument("obs_seat out of range 0..2");
    }
    std::memset(out_private, 0, 3 * NUM_RANKS);
    int rel1 = (obs_seat + 1) % 3;
    int rel2 = (obs_seat + 2) % 3;
    std::memcpy(out_private + 0 * NUM_RANKS, hands_[rel1].data(), NUM_RANKS);
    std::memcpy(out_private + 1 * NUM_RANKS, hands_[rel2].data(), NUM_RANKS);
    if (!bottom_revealed_) {
        std::memcpy(out_private + 2 * NUM_RANKS, bottom_.data(), NUM_RANKS);
    }
}

void Table::compute_belief_targets(
    const uint8_t* cards_7x15,
    const uint8_t* public_109,
    const uint8_t* private_3x15,
    uint8_t* out_targets_15x3) {
    // Hard lower bound l_{rL} = max(0, bottom_r - played_{Lr}) if bottom_revealed and landlord is rel 1 or 2
    bool bottom_rev = (public_109[38] != 0);
    int rel_landlord = -1;
    if (public_109[15 + 1] != 0) rel_landlord = 1;
    else if (public_109[15 + 2] != 0) rel_landlord = 2;

    for (int r = 0; r < NUM_RANKS; ++r) {
        int l0 = 0, l1 = 0, l2 = 0;
        if (bottom_rev && rel_landlord == 1) {
            int bot = cards_7x15[4 * NUM_RANKS + r];
            int played_L = cards_7x15[2 * NUM_RANKS + r];  // plane 2 = rel 1 played
            l0 = std::max(0, bot - played_L);
        } else if (bottom_rev && rel_landlord == 2) {
            int bot = cards_7x15[4 * NUM_RANKS + r];
            int played_L = cards_7x15[3 * NUM_RANKS + r];  // plane 3 = rel 2 played
            l1 = std::max(0, bot - played_L);
        }

        int t0 = static_cast<int>(private_3x15[0 * NUM_RANKS + r]) - l0;
        int t1 = static_cast<int>(private_3x15[1 * NUM_RANKS + r]) - l1;
        int t2 = static_cast<int>(private_3x15[2 * NUM_RANKS + r]) - l2;
        if (t0 < 0 || t1 < 0 || t2 < 0) {
            throw std::logic_error("Private hand violates hard lower bound!");
        }
        int u = static_cast<int>(cards_7x15[6 * NUM_RANKS + r]);
        if (t0 + t1 + t2 + l0 + l1 + l2 != u) {
            throw std::logic_error("Belief target sum mismatch against unknown plane!");
        }
        out_targets_15x3[r * 3 + 0] = static_cast<uint8_t>(t0);
        out_targets_15x3[r * 3 + 1] = static_cast<uint8_t>(t1);
        out_targets_15x3[r * 3 + 2] = static_cast<uint8_t>(t2);
    }
}

}  // namespace ddz
