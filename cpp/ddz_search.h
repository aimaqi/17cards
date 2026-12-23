#pragma once

#include "ddz_core.h"

#include <chrono>
#include <cstdint>
#include <vector>

namespace ddz {

// Exact partitions into uncontested leads for a visible hand of 0..20 cards.
constexpr int HAND_PLAN_SIZE = 10;
void plan_hands(const uint8_t* hands, size_t count, uint16_t* out,
                int num_threads, const RuleConfig& cfg);
void closing_moves(const uint8_t* cards, const uint8_t* pub, size_t count,
                   const uint8_t* actions, size_t num_actions, const int64_t* offsets,
                   uint8_t* allowed, bool allow_lower_bombs = false, bool recapture = false,
                   int landlord_chain = 0);

// ============================================================
// 1. Exact Log-Space Suffix DP Belief Sampler (SPEC Section 5.1)
// ============================================================

struct BeliefSampleResult {
    bool feasible = false;
    bool used_uniform_fallback = false;
    double log_z = 0.0;
    int num_worlds = 0;
    // [num_worlds * 3 * 15]: container 0=rel1 hand, 1=rel2 hand, 2=unrevealed bottom (x + l)
    std::vector<uint8_t> worlds;
};

struct BeliefEnumResult {
    bool feasible = false;
    bool complete = false;  // true iff ALL feasible positive-weight worlds fit within max_worlds
    bool used_uniform_fallback = false;
    double log_z = 0.0;
    int num_worlds = 0;
    std::vector<uint8_t> worlds;  // [num_worlds * 3 * 15]
    std::vector<double> probs;    // [num_worlds], normalized q(x|o), sums to 1.0
};

BeliefSampleResult belief_sample_worlds(
    const uint8_t* cards_7x15,
    const uint8_t* public_109,
    const float* beta_15x3,
    double tau_b,
    int num_worlds,
    uint64_t seed);

BeliefEnumResult belief_enumerate_worlds(
    const uint8_t* cards_7x15,
    const uint8_t* public_109,
    const float* beta_15x3,
    double tau_b,
    int max_worlds);

// Exact joint conditional negative log-likelihood: logZ - logw(true_x)
double belief_joint_nll(
    const uint8_t* cards_7x15,
    const uint8_t* public_109,
    const uint8_t* private_3x15,
    const float* beta_15x3,
    double tau_b);

// ============================================================
// 2. Public Root Snapshot for Search (Reconstructible from PolicyView + world)
// ============================================================

struct RootSnapshot {
    RuleId rule_id = RULE_CLASSIC_ROB_V1;
    int8_t root_seat = 0;       // absolute 0..2 (0 in relative POV)
    int8_t landlord = 0;        // absolute 0..2
    int8_t table_owner = SEAT_NONE;
    ActionRec table_action{};
    uint8_t pass_count = 0;
    uint8_t robs = 0;
    uint8_t bombs = 0;
    uint8_t rockets = 0;
    bool bottom_revealed = true;
    Hand my_hand{};
    Hand bottom{};
    std::array<Hand, 3> played{};
    std::array<uint8_t, 3> play_turns = {0, 0, 0};
    std::array<uint8_t, 3> double_states = {DBL_NO, DBL_NO, DBL_NO};
    std::array<uint8_t, 3> double_mult = {1, 1, 1};
    // Optional auction metadata for preserving full observation fidelity in rollouts
    int8_t first_caller = SEAT_NONE;
    int8_t caller = SEAT_NONE;
    std::array<BidEntry, 4> bid_log{};
    uint8_t bid_log_len = 0;
    std::vector<HistEntry> hist;
};

// Reconstruct a RootSnapshot directly from PolicyView's (cards, public, hist, mask) + rule_id!
// Guaranteed ZERO private state access.
RootSnapshot root_snapshot_from_view(
    int root_seat,
    const uint8_t* cards_7x15,
    const uint8_t* public_109,
    const uint8_t* hist_Hx20,
    const uint8_t* mask_H,
    int H);

// ============================================================
// 3. Exact Endgame Alpha-Beta Solver with TT (SPEC Section 5.2)
// ============================================================

struct EndgameBatchResult {
    bool completed = false;
    int worlds_completed = 0;
    int num_candidates = 0;
    uint64_t total_nodes = 0;
    // [num_worlds * num_candidates]: exact root-seat raw int64 personal score
    std::vector<int64_t> scores;
};

EndgameBatchResult solve_endgame_worlds(
    const RootSnapshot& root,
    const std::vector<ActionRec>& candidates,
    const uint8_t* worlds_Wx3x15,
    int num_worlds,
    int64_t deadline_steady_ns,
    int num_threads);

// ============================================================
// 4. C++17 Batched Parallel Rollout Engine (SPEC Section 5.2)
// ============================================================

struct RolloutGatherBatch {
    int num_active = 0;
    int hist_len = 1;
    int total_actions = 0;

    std::vector<int32_t> traj_ids;   // [B] index in 0..(W*K - 1)
    std::vector<uint8_t> cards;      // [B * 7 * 15]
    std::vector<uint8_t> pub;        // [B * 109]
    std::vector<uint8_t> hist;       // [B * H * 20]
    std::vector<uint8_t> mask;       // [B * H]
    std::vector<uint8_t> legal_rec;  // [A * 19]
    std::vector<int32_t> offsets;    // [B + 1]
    // Deterministic per-(world, ply, seat) PRNG seed for common random numbers!
    std::vector<uint64_t> step_seeds;  // [B]
};

class BatchedRollout {
public:
    BatchedRollout(int num_threads = 8);

    // Initialize W * K simulated trajectories from root snapshot + W sampled worlds + K root actions
    void init(
        const RootSnapshot& root,
        const std::vector<ActionRec>& candidates,
        const uint8_t* worlds_Wx3x15,
        int num_worlds,
        uint64_t base_seed);

    bool all_done() const noexcept { return active_count_ == 0; }
    int active_count() const noexcept { return active_count_; }
    int num_worlds() const noexcept { return num_worlds_; }
    int num_candidates() const noexcept { return num_candidates_; }

    RolloutGatherBatch gather(bool full_history, int hist_cap);
    void step(const std::vector<int32_t>& traj_ids, const std::vector<int32_t>& local_picks);

    // Root-seat exact raw int64 score [W * K] once all_done()
    const std::vector<int64_t>& root_scores() const noexcept { return root_scores_; }

private:
    struct SimState {
        bool done = false;
        int world_idx = 0;
        int cand_idx = 0;
        int ply = 0;
        RuleConfig cfg{};
        int8_t root_seat = 0;
        int8_t landlord = 0;
        int8_t current_seat = 0;
        int8_t table_owner = SEAT_NONE;
        ActionRec table_action{};
        uint8_t pass_count = 0;
        uint8_t robs = 0;
        uint8_t bombs = 0;
        uint8_t rockets = 0;
        bool bottom_revealed = true;
        Hand bottom{};
        std::array<Hand, 3> hands{};
        std::array<Hand, 3> played{};
        std::array<uint8_t, 3> play_turns = {0, 0, 0};
        std::array<uint8_t, 3> double_states = {DBL_NO, DBL_NO, DBL_NO};
        std::array<uint8_t, 3> double_mult = {1, 1, 1};
        int8_t first_caller = SEAT_NONE;
        int8_t caller = SEAT_NONE;
        std::array<BidEntry, 4> bid_log{};
        uint8_t bid_log_len = 0;
        std::vector<HistEntry> hist;
        std::vector<ActionRec> cached_legal;
    };

    void apply_play_move(SimState& st, const ActionRec& act, int64_t& out_root_score);
    void encode_sim_obs(
        const SimState& st,
        uint8_t* out_cards,
        uint8_t* out_pub,
        uint8_t* out_hist,
        uint8_t* out_mask,
        int hist_cap,
        bool full_history) const;

    int num_threads_ = 8;
    int num_worlds_ = 0;
    int num_candidates_ = 0;
    int active_count_ = 0;
    uint64_t base_seed_ = 0;
    std::vector<SimState> sims_;
    std::vector<int64_t> root_scores_;
};

}  // namespace ddz
