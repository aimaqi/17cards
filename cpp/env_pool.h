#pragma once

#include "ddz_core.h"

#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace ddz {

struct EpisodeSpec {
    int64_t episode_id = 0;
    uint64_t seed = 0;
    std::string rule_id = "classic_rob_v1";
    std::array<int32_t, 3> seat_policy = {0, 0, 0};  // 0 = current training policy
};

struct LoggedStep {
    uint8_t num_choices = 0;  // 1 normally, 3 for DOUBLE
    std::array<uint8_t, 3> seats = {0, 0, 0};
    std::array<ActionRec, 3> actions{};
    std::array<int32_t, 3> picks = {0, 0, 0};
    std::array<float, 3> logps = {0.0f, 0.0f, 0.0f};
    uint32_t redeal_idx = 0;
};

struct CompletedEpisode {
    EpisodeSpec spec{};
    std::vector<LoggedStep> steps;
    std::array<int64_t, 3> final_reward = {0, 0, 0};
    uint32_t redeal_count = 0;
    int8_t landlord = SEAT_NONE;
    bool liveness_fault = false;
    bool spring = false;
    uint8_t bombs = 0;
    uint8_t rockets = 0;
    uint8_t robs = 0;
};

// Contiguous ready batch for one policy_id, directly convertible to zero-copy NumPy/Torch
struct PolicyBatch {
    int32_t policy_id = 0;
    int32_t num_states = 0;
    int32_t hist_len = 1;
    int32_t total_actions = 0;

    std::vector<int32_t> slot_ids;   // [B]
    std::vector<int32_t> seats;      // [B]
    std::vector<int32_t> hist_start; // incremental sampling only, prefix already consumed by this seat
    std::vector<uint8_t> cards;      // [B * 7 * 15]
    std::vector<uint8_t> pub;        // [B * 109]
    std::vector<uint8_t> hist;       // [B * H * 20]
    std::vector<uint8_t> mask;       // [B * H] (0/1 bool)
    std::vector<uint8_t> legal_rec;  // [A * 19]
    std::vector<int32_t> offsets;    // [B + 1]
};

// Reconstructed generation training batch (ONLY rows belonging to current policy_id == 0)
struct TrainBatchData {
    int32_t num_rows = 0;
    int32_t hist_len = 1;
    int32_t total_actions = 0;

    std::vector<uint8_t> cards;           // [N * 7 * 15]
    std::vector<uint8_t> pub;             // [N * 109]
    std::vector<uint8_t> hist;            // [N * H * 20]
    std::vector<uint8_t> mask;            // [N * H]
    std::vector<uint8_t> priv;            // [N * 3 * 15]
    std::vector<uint8_t> belief_targets;  // [N * 15 * 3]
    std::vector<uint8_t> legal_rec;       // [A * 19]
    std::vector<int32_t> offsets;         // [N + 1]
    std::vector<int32_t> picks;           // [N]
    std::vector<float> old_logp;          // [N]
    std::vector<int64_t> targets;         // [N] raw int64 score (0 on zero_bootstrap redeals)
    std::vector<uint8_t> seats;           // [N]
    std::vector<int64_t> episode_ids;     // [N]
    std::vector<uint32_t> redeal_idxs;    // [N]

    // Generation-level diagnostics
    int32_t num_episodes = 0;
    int32_t num_liveness_faults = 0;
    int32_t total_redeals = 0;
    int32_t total_decisions_all_seats = 0;
    int32_t total_springs = 0;
    int32_t total_bombs = 0;
    int32_t total_rockets = 0;
};

// Persistent lightweight C++17 worker thread pool (zero per-step thread spawn overhead)
class ThreadPool {
public:
    explicit ThreadPool(int num_threads, bool pin_cores);
    ~ThreadPool();

    void parallel_for(int count, const std::function<void(int, int)>& fn);
    int size() const noexcept { return static_cast<int>(workers_.size()); }

private:
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    bool stop_ = false;
    uint64_t epoch_ = 0;
    int active_jobs_ = 0;
    int total_items_ = 0;
    std::function<void(int, int)> current_fn_;
};

class EnvPool {
public:
    EnvPool(int num_threads, int envs_per_thread, bool pin_cores = true);
    ~EnvPool() = default;

    void reset_generation(const std::vector<EpisodeSpec>& plan,
                          bool incremental = false, bool defer_forced = false);
    // Rebuild arbitrary branch points without encoding observations for forced prefixes.
    void reset_prefixes(const std::vector<EpisodeSpec>& plan,
                        const std::vector<std::vector<int32_t>>& prefixes);
    bool is_done() const noexcept;
    int active_count() const noexcept;
    int completed_count() const noexcept;
    const std::vector<CompletedEpisode>& completed() const noexcept { return completed_; }
    int total_planned() const noexcept { return static_cast<int>(plan_.size()); }

    // Gather all currently pending decisions across active slots, grouped by policy_id.
    // Runs across C++ worker threads with zero GIL!
    std::vector<PolicyBatch> gather_batches(bool full_history, int hist_cap);

    // Commit chosen local action indices & behavior logps for all gathered items,
    // advance tables in parallel, commit finished episodes, and dynamically assign new ones.
    void step_batches(
        const std::vector<int32_t>& slot_ids,
        const std::vector<int32_t>& seats,
        const std::vector<int32_t>& local_picks,
        const std::vector<float>& logps);

    // Deterministically replay all completed episodes in parallel across C++ threads
    // to build exact TrainBatchData for current training policy (policy_id == 0).
    TrainBatchData build_train_batch(
        bool full_history,
        int hist_cap,
        bool redeal_zero_bootstrap);

private:
    struct Slot {
        bool active = false;
        StepOutput result{};
        Table table{};
        EpisodeSpec spec{};
        std::vector<LoggedStep> log_steps;
        std::array<int32_t, 3> history_cursor{};

        // Cached legal actions for currently pending seats (up to 3 in PHASE_DOUBLE)
        std::array<bool, 3> seat_pending = {false, false, false};
        std::array<std::vector<ActionRec>, 3> cached_legal{};
        std::array<bool, 3> choice_ready = {false, false, false};
        std::array<ActionRec, 3> chosen_action{};
        std::array<int32_t, 3> chosen_pick = {0, 0, 0};
        std::array<float, 3> chosen_logp = {0.0f, 0.0f, 0.0f};
    };

    void start_slot(int slot_idx, const EpisodeSpec& spec);
    void refresh_slot_legal(Slot& sl);

    ThreadPool pool_;
    int num_slots_ = 0;
    bool incremental_ = false;
    bool defer_forced_ = false;
    std::vector<Slot> slots_;
    std::vector<EpisodeSpec> plan_;
    size_t next_plan_idx_ = 0;
    std::vector<CompletedEpisode> completed_;
};

}  // namespace ddz
