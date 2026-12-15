#include "ddz_search.h"

#include <algorithm>
#include <cstring>
#include <thread>

namespace ddz {

namespace {
inline int rel_seat(int abs_seat, int obs_seat) noexcept {
    return (abs_seat - obs_seat + 3) % 3;
}
}  // namespace

BatchedRollout::BatchedRollout(int num_threads)
    : num_threads_(std::max(1, num_threads)) {}

void BatchedRollout::apply_play_move(SimState& st, const ActionRec& act, int64_t& out_root_score) {
    int8_t s = st.current_seat;
    st.hist.push_back(HistEntry{act, static_cast<uint8_t>(s)});
    st.ply += 1;

    if (act.kind == ACT_PASS) {
        st.pass_count += 1;
        if (st.pass_count == 2) {
            st.table_owner = SEAT_NONE;
            st.table_action = make_simple_action(ACT_PASS);
            st.pass_count = 0;
        }
        st.current_seat = static_cast<int8_t>((s + 1) % 3);
        return;
    }

    for (int r = 0; r < NUM_RANKS; ++r) {
        st.hands[s][r] -= act.counts[r];
        st.played[s][r] += act.counts[r];
    }
    st.play_turns[s] += 1;
    if (act.kind == ACT_BOMB) st.bombs += 1;
    if (act.kind == ACT_ROCKET) st.rockets += 1;
    st.table_owner = s;
    st.table_action = act;
    st.pass_count = 0;

    if (hand_count(st.hands[s]) == 0) {
        bool spring = false;
        auto rew = compute_terminal_rewards(
            st.cfg.rule_id, s, st.landlord, st.robs, st.bombs, st.rockets,
            st.play_turns, st.double_mult, spring);
        out_root_score = rew[st.root_seat];
        st.done = true;
        st.cached_legal.clear();
        return;
    }

    st.current_seat = static_cast<int8_t>((s + 1) % 3);
}

void BatchedRollout::init(
    const RootSnapshot& root,
    const std::vector<ActionRec>& candidates,
    const uint8_t* worlds_Wx3x15,
    int num_worlds,
    uint64_t base_seed) {
    num_worlds_ = num_worlds;
    num_candidates_ = static_cast<int>(candidates.size());
    base_seed_ = base_seed;
    const int total = num_worlds_ * num_candidates_;
    sims_.clear();
    sims_.resize(static_cast<size_t>(total));
    root_scores_.assign(static_cast<size_t>(total), 0);

    RuleConfig cfg = make_rule_config(rule_id_to_string(root.rule_id));
    int rel1 = (root.root_seat + 1) % 3;
    int rel2 = (root.root_seat + 2) % 3;

    auto init_range = [&](int start, int end) {
        for (int idx = start; idx < end; ++idx) {
            int w = idx / num_candidates_;
            int k = idx % num_candidates_;
            SimState& st = sims_[idx];
            st.done = false;
            st.world_idx = w;
            st.cand_idx = k;
            st.ply = 0;
            st.cfg = cfg;
            st.root_seat = root.root_seat;
            st.landlord = root.landlord;
            st.current_seat = root.root_seat;
            st.table_owner = root.table_owner;
            st.table_action = root.table_action;
            st.pass_count = root.pass_count;
            st.robs = root.robs;
            st.bombs = root.bombs;
            st.rockets = root.rockets;
            st.bottom_revealed = root.bottom_revealed;
            st.bottom = root.bottom;
            st.played = root.played;
            st.play_turns = root.play_turns;
            st.double_states = root.double_states;
            st.double_mult = root.double_mult;
            st.first_caller = root.first_caller;
            st.caller = root.caller;
            st.bid_log = root.bid_log;
            st.bid_log_len = root.bid_log_len;
            st.hist = root.hist;
            st.hist.reserve(root.hist.size() + 32);

            st.hands[root.root_seat] = root.my_hand;
            const uint8_t* wptr = worlds_Wx3x15 + static_cast<size_t>(w) * 3 * NUM_RANKS;
            std::memcpy(st.hands[rel1].data(), wptr + 0 * NUM_RANKS, NUM_RANKS);
            std::memcpy(st.hands[rel2].data(), wptr + 1 * NUM_RANKS, NUM_RANKS);

            // Apply fixed root candidate k immediately!
            int64_t rscore = 0;
            apply_play_move(st, candidates[k], rscore);
            if (st.done) {
                root_scores_[idx] = rscore;
            } else {
                bool tbl_empty = (st.table_owner == SEAT_NONE);
                st.cached_legal = generate_legal_play_moves(
                    st.hands[st.current_seat], st.table_action, tbl_empty, st.cfg);
            }
        }
    };

    int nt = std::min(num_threads_, std::max(1, total / 64));
    if (nt <= 1) {
        init_range(0, total);
    } else {
        std::vector<std::thread> threads;
        int chunk = (total + nt - 1) / nt;
        for (int t = 0; t < nt; ++t) {
            int s = t * chunk;
            int e = std::min(total, s + chunk);
            if (s < e) threads.emplace_back(init_range, s, e);
        }
        for (auto& th : threads) th.join();
    }

    active_count_ = 0;
    for (const auto& st : sims_) {
        if (!st.done) active_count_ += 1;
    }
}

void BatchedRollout::encode_sim_obs(
    const SimState& st,
    uint8_t* out_cards,
    uint8_t* out_pub,
    uint8_t* out_hist,
    uint8_t* out_mask,
    int hist_cap,
    bool full_history) const {
    const int obs_seat = st.current_seat;

    // 1. cards [7, 15] — strictly from obs_seat's private PolicyView ONLY!
    std::memset(out_cards, 0, CARDS_PLANES * NUM_RANKS);
    std::memcpy(out_cards + 0 * NUM_RANKS, st.hands[obs_seat].data(), NUM_RANKS);
    for (int rel = 0; rel < 3; ++rel) {
        int abs_s = (obs_seat + rel) % 3;
        std::memcpy(out_cards + (1 + rel) * NUM_RANKS, st.played[abs_s].data(), NUM_RANKS);
    }
    if (st.bottom_revealed) {
        std::memcpy(out_cards + 4 * NUM_RANKS, st.bottom.data(), NUM_RANKS);
    }
    if (st.table_owner != SEAT_NONE) {
        std::memcpy(out_cards + 5 * NUM_RANKS, st.table_action.counts.data(), NUM_RANKS);
    }
    uint8_t* unk = out_cards + 6 * NUM_RANKS;
    for (int r = 0; r < NUM_RANKS; ++r) {
        int u = static_cast<int>(DECK_COUNTS[r]) - static_cast<int>(st.hands[obs_seat][r]) -
                static_cast<int>(st.played[0][r]) - static_cast<int>(st.played[1][r]) -
                static_cast<int>(st.played[2][r]);
        unk[r] = static_cast<uint8_t>(std::max(0, u));
    }

    // 2. public [109]
    std::memset(out_pub, 0, PUBLIC_BYTES);
    out_pub[static_cast<int>(PHASE_PLAY)] = 1;
    if (st.cfg.rule_id != RULE_DZ_FIXED_V1 && st.first_caller != SEAT_NONE) {
        out_pub[4 + rel_seat(st.first_caller, obs_seat)] = 1;
    }
    if (st.caller != SEAT_NONE) out_pub[7 + rel_seat(st.caller, obs_seat)] = 1;
    else out_pub[7 + 3] = 1;
    out_pub[11 + 3] = 1;  // temp_landlord always NONE in PLAY
    if (st.landlord != SEAT_NONE) out_pub[15 + rel_seat(st.landlord, obs_seat)] = 1;
    else out_pub[15 + 3] = 1;
    if (st.table_owner != SEAT_NONE) out_pub[19 + rel_seat(st.table_owner, obs_seat)] = 1;
    else out_pub[19 + 3] = 1;

    for (int rel = 0; rel < 3; ++rel) {
        int abs_s = (obs_seat + rel) % 3;
        out_pub[23 + rel] = static_cast<uint8_t>(hand_count(st.hands[abs_s]));
        out_pub[26 + rel] = st.play_turns[abs_s];
        out_pub[39 + rel * 3 + st.double_states[abs_s]] = 1;
    }
    out_pub[29 + std::min<uint8_t>(st.pass_count, 2)] = 1;
    out_pub[35] = st.robs;
    out_pub[36] = st.bombs;
    out_pub[37] = st.rockets;
    out_pub[38] = st.bottom_revealed ? 1 : 0;

    for (uint8_t i = 0; i < st.bid_log_len && i < 4; ++i) {
        int base = 48 + i * 7;
        out_pub[base + rel_seat(st.bid_log[i].abs_seat, obs_seat)] = 1;
        out_pub[base + 3 + st.bid_log[i].bid_code] = 1;
    }
    if (st.table_owner != SEAT_NONE) {
        if (st.table_action.kind < 15) out_pub[76 + st.table_action.kind] = 1;
        if (st.table_action.main < 15) out_pub[91 + st.table_action.main] = 1;
        out_pub[106] = st.table_action.run;
    }
    out_pub[107 + static_cast<int>(st.cfg.rule_id)] = 1;

    // 3. hist & mask
    std::memset(out_hist, 0, static_cast<size_t>(hist_cap) * HIST_EVENT_BYTES);
    std::memset(out_mask, 0, static_cast<size_t>(hist_cap));
    int total_h = static_cast<int>(st.hist.size());
    int count = std::min(total_h, hist_cap);
    int start = total_h - count;
    for (int i = 0; i < count; ++i) {
        const auto& e = st.hist[start + i];
        uint8_t* dst = out_hist + static_cast<size_t>(i) * HIST_EVENT_BYTES;
        action_to_bytes(e.action, dst);
        dst[19] = static_cast<uint8_t>(rel_seat(e.abs_seat, obs_seat));
        out_mask[i] = 1;
    }
}

RolloutGatherBatch BatchedRollout::gather(bool full_history, int hist_cap) {
    RolloutGatherBatch batch{};
    const int total = static_cast<int>(sims_.size());
    batch.traj_ids.reserve(active_count_);
    batch.offsets.reserve(active_count_ + 1);
    batch.offsets.push_back(0);

    int H = full_history ? 1 : std::max(1, hist_cap);
    for (int i = 0; i < total; ++i) {
        if (sims_[i].done) continue;
        batch.traj_ids.push_back(i);
        batch.offsets.push_back(batch.offsets.back() + static_cast<int32_t>(sims_[i].cached_legal.size()));
        if (full_history) {
            int hl = static_cast<int>(sims_[i].hist.size());
            if (hl > H) H = hl;
        }
    }

    const int B = static_cast<int>(batch.traj_ids.size());
    batch.num_active = B;
    batch.hist_len = H;
    batch.total_actions = batch.offsets.back();
    if (B == 0) return batch;

    batch.cards.resize(static_cast<size_t>(B) * CARDS_PLANES * NUM_RANKS);
    batch.pub.resize(static_cast<size_t>(B) * PUBLIC_BYTES);
    batch.hist.resize(static_cast<size_t>(B) * H * HIST_EVENT_BYTES);
    batch.mask.resize(static_cast<size_t>(B) * H);
    batch.legal_rec.resize(static_cast<size_t>(batch.total_actions) * ACTION_REC_BYTES);
    batch.step_seeds.resize(B);

    auto encode_range = [&](int start, int end) {
        for (int bi = start; bi < end; ++bi) {
            const SimState& st = sims_[batch.traj_ids[bi]];
            encode_sim_obs(
                st,
                batch.cards.data() + static_cast<size_t>(bi) * CARDS_PLANES * NUM_RANKS,
                batch.pub.data() + static_cast<size_t>(bi) * PUBLIC_BYTES,
                batch.hist.data() + static_cast<size_t>(bi) * H * HIST_EVENT_BYTES,
                batch.mask.data() + static_cast<size_t>(bi) * H,
                H,
                full_history);

            uint8_t* dst = batch.legal_rec.data() + static_cast<size_t>(batch.offsets[bi]) * ACTION_REC_BYTES;
            for (size_t k = 0; k < st.cached_legal.size(); ++k) {
                action_to_bytes(st.cached_legal[k], dst + k * ACTION_REC_BYTES);
            }

            // Common Random Number seed derived purely from (base_seed, world_idx, ply, seat)
            uint64_t mix = base_seed_ ^
                           (static_cast<uint64_t>(st.world_idx) * 0x9e3779b97f4a7c15ULL) ^
                           (static_cast<uint64_t>(st.ply) * 0xbf58476d1ce4e5b9ULL) ^
                           (static_cast<uint64_t>(st.current_seat) * 0x94d049bb133111ebULL);
            SplitMix64 sm(mix);
            batch.step_seeds[bi] = sm.next();
        }
    };

    int nt = std::min(num_threads_, std::max(1, B / 96));
    if (nt <= 1) {
        encode_range(0, B);
    } else {
        std::vector<std::thread> threads;
        int chunk = (B + nt - 1) / nt;
        for (int t = 0; t < nt; ++t) {
            int s = t * chunk;
            int e = std::min(B, s + chunk);
            if (s < e) threads.emplace_back(encode_range, s, e);
        }
        for (auto& th : threads) th.join();
    }

    return batch;
}

void BatchedRollout::step(
    const std::vector<int32_t>& traj_ids,
    const std::vector<int32_t>& local_picks) {
    const int B = static_cast<int>(traj_ids.size());
    if (static_cast<int>(local_picks.size()) != B) {
        throw std::invalid_argument("BatchedRollout::step length mismatch");
    }

    auto step_range = [&](int start, int end) {
        for (int bi = start; bi < end; ++bi) {
            int tid = traj_ids[bi];
            int pick = local_picks[bi];
            SimState& st = sims_[tid];
            if (st.done) continue;
            if (pick < 0 || static_cast<size_t>(pick) >= st.cached_legal.size()) {
                throw std::invalid_argument("BatchedRollout pick out of range");
            }
            ActionRec act = st.cached_legal[pick];
            int64_t rscore = 0;
            apply_play_move(st, act, rscore);
            if (st.done) {
                root_scores_[tid] = rscore;
            } else {
                bool tbl_empty = (st.table_owner == SEAT_NONE);
                st.cached_legal = generate_legal_play_moves(
                    st.hands[st.current_seat], st.table_action, tbl_empty, st.cfg);
            }
        }
    };

    int nt = std::min(num_threads_, std::max(1, B / 96));
    if (nt <= 1) {
        step_range(0, B);
    } else {
        std::vector<std::thread> threads;
        int chunk = (B + nt - 1) / nt;
        for (int t = 0; t < nt; ++t) {
            int s = t * chunk;
            int e = std::min(B, s + chunk);
            if (s < e) threads.emplace_back(step_range, s, e);
        }
        for (auto& th : threads) th.join();
    }

    active_count_ = 0;
    for (const auto& st : sims_) {
        if (!st.done) active_count_ += 1;
    }
}

}  // namespace ddz
