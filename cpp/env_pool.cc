#include "env_pool.h"

#include <algorithm>
#include <cstring>
#include <map>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

namespace ddz {

// ============================================================
// Persistent ThreadPool with optional Linux core pinning
// ============================================================

ThreadPool::ThreadPool(int num_threads, bool pin_cores) {
    int nt = std::max(1, num_threads);
    workers_.reserve(nt);
    for (int tid = 0; tid < nt; ++tid) {
        workers_.emplace_back([this, tid, nt, pin_cores]() {
#ifdef __linux__
            if (pin_cores) {
                // Pin worker threads to distinct logical CPUs on first CCD / physical stride
                cpu_set_t cpuset;
                CPU_ZERO(&cpuset);
                int ncpu = static_cast<int>(std::thread::hardware_concurrency());
                if (ncpu > 0) {
                    int target = (tid < ncpu) ? tid : (tid % ncpu);
                    CPU_SET(target, &cpuset);
                    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
                }
            }
#endif
            uint64_t seen_epoch = 0;
            while (true) {
                int total = 0;
                std::function<void(int, int)> fn;
                {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_work_.wait(lk, [&]() { return stop_ || epoch_ != seen_epoch; });
                    if (stop_) return;
                    seen_epoch = epoch_;
                    total = total_items_;
                    fn = current_fn_;
                }
                int chunk = (total + nt - 1) / nt;
                int s = tid * chunk;
                int e = std::min(total, s + chunk);
                if (s < e) {
                    fn(s, e);
                }
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    active_jobs_ -= 1;
                    if (active_jobs_ == 0) {
                        cv_done_.notify_one();
                    }
                }
            }
        });
    }
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_work_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
}

void ThreadPool::parallel_for(int count, const std::function<void(int, int)>& fn) {
    if (count <= 0) return;
    if (workers_.size() <= 1 || count <= 4) {
        fn(0, count);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        total_items_ = count;
        current_fn_ = fn;
        active_jobs_ = static_cast<int>(workers_.size());
        epoch_ += 1;
    }
    cv_work_.notify_all();
    {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return active_jobs_ == 0; });
    }
}

// ============================================================
// EnvPool
// ============================================================

EnvPool::EnvPool(int num_threads, int envs_per_thread, bool pin_cores)
    : pool_(num_threads, pin_cores),
      num_slots_(std::max(1, num_threads) * std::max(1, envs_per_thread)),
      slots_(static_cast<size_t>(num_slots_)) {}

void EnvPool::refresh_slot_legal(Slot& sl) {
    sl.seat_pending = {false, false, false};
    sl.choice_ready = {false, false, false};
    for (int s = 0; s < 3; ++s) sl.cached_legal[s].clear();
    auto pend = sl.table.pending();
    for (int s : pend) {
        sl.seat_pending[s] = true;
        sl.cached_legal[s] = sl.table.legal(s);
    }
}

void EnvPool::start_slot(int slot_idx, const EpisodeSpec& spec) {
    Slot& sl = slots_[slot_idx];
    sl.active = true;
    sl.result = {};
    sl.spec = spec;
    sl.history_cursor = {};
    sl.log_steps.clear();
    sl.log_steps.reserve(64);
    sl.table.reset(spec.seed, spec.rule_id);
    refresh_slot_legal(sl);
}

void EnvPool::reset_generation(const std::vector<EpisodeSpec>& plan, bool incremental, bool defer_forced) {
    incremental_ = incremental;
    defer_forced_ = defer_forced;
    plan_ = plan;
    completed_.clear();
    completed_.reserve(plan_.size());

    int initial_active = std::min<int>(num_slots_, static_cast<int>(plan_.size()));
    next_plan_idx_ = static_cast<size_t>(initial_active);

    pool_.parallel_for(num_slots_, [this, initial_active](int s, int e) {
        for (int i = s; i < e; ++i) {
            if (i < initial_active) {
                start_slot(i, plan_[i]);
            } else {
                slots_[i].active = false;
                slots_[i].seat_pending = {false, false, false};
            }
        }
    });
}

void EnvPool::reset_prefixes(const std::vector<EpisodeSpec>& plan,
                             const std::vector<std::vector<int32_t>>& prefixes) {
    if (prefixes.size() != plan.size() || plan.size() > slots_.size()) {
        throw std::invalid_argument("Expected one concurrent slot per prefix");
    }
    // Reject bad rules on the calling thread before dispatch to the workers.
    for (const auto& spec : plan) make_rule_config(spec.rule_id);
    reset_generation(plan);
    std::vector<size_t> cursor(plan.size());
    std::vector<int32_t> ids, seats, picks;
    std::vector<float> logps;
    while (true) {
        ids.clear();
        seats.clear();
        picks.clear();
        for (size_t i = 0; i < plan.size(); ++i) {
            if (cursor[i] == prefixes[i].size()) continue;
            const auto& slot = slots_[i];
            if (!slot.active) throw std::invalid_argument("Prefix extends past settlement");
            for (int s = 0; s < 3; ++s) {
                if (!slot.seat_pending[s]) continue;
                if (cursor[i] == prefixes[i].size()) {
                    throw std::invalid_argument("Prefix cuts a simultaneous double");
                }
                ids.push_back(static_cast<int32_t>(i));
                seats.push_back(s);
                picks.push_back(prefixes[i][cursor[i]++]);
            }
        }
        if (ids.empty()) break;
        logps.assign(ids.size(), 0.f);
        step_batches(ids, seats, picks, logps);
    }
}

bool EnvPool::is_done() const noexcept {
    return completed_.size() >= plan_.size();
}

int EnvPool::active_count() const noexcept {
    int c = 0;
    for (const auto& sl : slots_) {
        if (sl.active) ++c;
    }
    return c;
}

int EnvPool::completed_count() const noexcept {
    return static_cast<int>(completed_.size());
}

std::vector<PolicyBatch> EnvPool::gather_batches(bool full_history, int hist_cap) {
    if (incremental_ && !full_history) {
        throw std::invalid_argument("Incremental sampling requires a full-history policy");
    }
    struct ItemRef {
        int32_t slot_id;
        int32_t seat;
        int32_t num_legal;
        int32_t h_len;
        int32_t h_start;
    };

    std::map<int32_t, std::vector<ItemRef>> by_policy;
    for (int i = 0; i < num_slots_; ++i) {
        const Slot& sl = slots_[i];
        if (!sl.active) continue;
        int32_t hl = sl.table.hist_length();
        for (int s = 0; s < 3; ++s) {
            if (!sl.seat_pending[s]) continue;
            int32_t pid = sl.spec.seat_policy[s];
            const int32_t size = static_cast<int32_t>(sl.cached_legal[s].size());
            const int32_t start = incremental_ ? sl.history_cursor[s] : 0;
            // Deferred rows consume no history. The next non-forced decision
            // receives all events since the previous network invocation.
            const int32_t len = (defer_forced_ && size == 1) ? 0 : hl - start;
            by_policy[pid].push_back(ItemRef{i, s, size, len, start});
        }
    }

    std::vector<PolicyBatch> out;
    out.reserve(by_policy.size());

    for (auto& kv : by_policy) {
        int32_t pid = kv.first;
        const auto& items = kv.second;
        int32_t B = static_cast<int32_t>(items.size());
        if (B == 0) continue;

        int32_t H = full_history ? 1 : std::max(1, hist_cap);
        if (full_history) {
            for (const auto& it : items) {
                if (it.h_len > H) H = it.h_len;
            }
        }

        PolicyBatch batch{};
        batch.policy_id = pid;
        batch.num_states = B;
        batch.hist_len = H;
        batch.slot_ids.resize(B);
        batch.seats.resize(B);
        if (incremental_) batch.hist_start.resize(B);
        batch.offsets.resize(B + 1);
        batch.offsets[0] = 0;
        for (int i = 0; i < B; ++i) {
            batch.slot_ids[i] = items[i].slot_id;
            batch.seats[i] = items[i].seat;
            if (incremental_) batch.hist_start[i] = items[i].h_start;
            batch.offsets[i + 1] = batch.offsets[i] + items[i].num_legal;
        }
        batch.total_actions = batch.offsets[B];

        batch.cards.resize(static_cast<size_t>(B) * CARDS_PLANES * NUM_RANKS);
        batch.pub.resize(static_cast<size_t>(B) * PUBLIC_BYTES);
        batch.hist.resize(static_cast<size_t>(B) * H * HIST_EVENT_BYTES);
        batch.mask.resize(static_cast<size_t>(B) * H);
        batch.legal_rec.resize(static_cast<size_t>(batch.total_actions) * ACTION_REC_BYTES);

        pool_.parallel_for(B, [&](int start, int end) {
            for (int i = start; i < end; ++i) {
                const auto& it = items[i];
                const Slot& sl = slots_[it.slot_id];
                sl.table.encode_obs(
                    it.seat,
                    batch.cards.data() + static_cast<size_t>(i) * CARDS_PLANES * NUM_RANKS,
                    batch.pub.data() + static_cast<size_t>(i) * PUBLIC_BYTES,
                    batch.hist.data() + static_cast<size_t>(i) * H * HIST_EVENT_BYTES,
                    batch.mask.data() + static_cast<size_t>(i) * H,
                    incremental_ ? it.h_len : H,
                    full_history);

                const auto& leg = sl.cached_legal[it.seat];
                uint8_t* dst = batch.legal_rec.data() +
                               static_cast<size_t>(batch.offsets[i]) * ACTION_REC_BYTES;
                for (size_t k = 0; k < leg.size(); ++k) {
                    action_to_bytes(leg[k], dst + k * ACTION_REC_BYTES);
                }
            }
        });

        out.push_back(std::move(batch));
    }

    return out;
}

void EnvPool::step_batches(
    const std::vector<int32_t>& slot_ids,
    const std::vector<int32_t>& seats,
    const std::vector<int32_t>& local_picks,
    const std::vector<float>& logps) {
    const size_t n = slot_ids.size();
    if (seats.size() != n || local_picks.size() != n || logps.size() != n) {
        throw std::invalid_argument("step_batches vector lengths mismatch");
    }

    // 1. Record chosen actions into slots and identify touched slots
    std::vector<int32_t> touched;
    touched.reserve(n);
    std::vector<uint8_t> mark(static_cast<size_t>(num_slots_), 0);

    for (size_t i = 0; i < n; ++i) {
        int32_t sid = slot_ids[i];
        int32_t seat = seats[i];
        int32_t pick = local_picks[i];
        if (sid < 0 || sid >= num_slots_ || seat < 0 || seat > 2) {
            throw std::invalid_argument("Invalid slot_id or seat in step_batches");
        }
        Slot& sl = slots_[sid];
        if (!sl.active || !sl.seat_pending[seat]) {
            throw std::invalid_argument("Slot/seat is not pending in step_batches");
        }
        const auto& leg = sl.cached_legal[seat];
        if (pick < 0 || static_cast<size_t>(pick) >= leg.size()) {
            throw std::invalid_argument("local_pick out of range in step_batches");
        }
        sl.choice_ready[seat] = true;
        sl.chosen_action[seat] = leg[pick];
        sl.chosen_pick[seat] = pick;
        sl.chosen_logp[seat] = logps[i];
        if (!mark[sid]) {
            mark[sid] = 1;
            touched.push_back(sid);
        }
    }

    // 2. Step all ready slots in parallel across worker threads!
    const int num_touched = static_cast<int>(touched.size());
    pool_.parallel_for(num_touched, [this, &touched](int start, int end) {
        std::vector<std::pair<int, ActionRec>> choices;
        choices.reserve(3);
        for (int idx = start; idx < end; ++idx) {
            int sid = touched[idx];
            Slot& sl = slots_[sid];
            if (!sl.active) continue;

            // Ensure all pending seats of this slot have received their pick
            bool all_ready = true;
            for (int s = 0; s < 3; ++s) {
                if (sl.seat_pending[s] && !sl.choice_ready[s]) {
                    all_ready = false;
                    break;
                }
            }
            if (!all_ready) continue;

            choices.clear();
            LoggedStep rec{};
            rec.redeal_idx = sl.table.redeal_count();
            for (int s = 0; s < 3; ++s) {
                if (sl.seat_pending[s]) {
                    choices.emplace_back(s, sl.chosen_action[s]);
                    uint8_t k = rec.num_choices++;
                    rec.seats[k] = static_cast<uint8_t>(s);
                    rec.actions[k] = sl.chosen_action[s];
                    rec.picks[k] = sl.chosen_pick[s];
                    rec.logps[k] = sl.chosen_logp[s];
                }
            }
            sl.log_steps.push_back(rec);

            // Cursor is the length *before* the simultaneous step. All three
            // double declarations must appear together on the next observation.
            if (incremental_) {
                for (const auto& choice : choices) {
                    int s = choice.first;
                    if (!defer_forced_ || sl.cached_legal[s].size() > 1) {
                        sl.history_cursor[s] = sl.table.hist_length();
                    }
                }
            }
            sl.result = sl.table.step(choices);
            if (sl.result.redealt) sl.history_cursor = {};
            if (!sl.result.done && !sl.result.liveness_fault) refresh_slot_legal(sl);
        }
    });

    // Commit in input order after the barrier. Worker scheduling must not change
    // replay row order or which deal consumes the next random samples in a slot.
    for (int sid : touched) {
        Slot& sl = slots_[sid];
        if (!sl.result.done && !sl.result.liveness_fault) continue;
        auto& ep = completed_.emplace_back();
        ep.spec = sl.spec;
        ep.steps = std::move(sl.log_steps);
        ep.final_reward = sl.result.reward;
        ep.redeal_count = sl.table.redeal_count();
        ep.landlord = static_cast<int8_t>(sl.table.landlord());
        ep.liveness_fault = sl.result.liveness_fault;
        ep.spring = sl.result.spring;
        ep.bombs = sl.table.bombs();
        ep.rockets = sl.table.rockets();
        ep.robs = sl.table.robs();
        if (next_plan_idx_ < plan_.size()) {
            start_slot(sid, plan_[next_plan_idx_++]);
        } else {
            sl.active = false;
            sl.seat_pending = {false, false, false};
        }
    }
}

TrainBatchData EnvPool::build_train_batch(
    bool full_history,
    int hist_cap,
    bool redeal_zero_bootstrap) {
    const int num_eps = static_cast<int>(completed_.size());

    struct PerEpReplay {
        int32_t num_rows = 0;
        int32_t max_hist = 1;
        int32_t total_actions = 0;
        int32_t all_decisions = 0;

        std::vector<uint8_t> cards;
        std::vector<uint8_t> pub;
        std::vector<std::vector<uint8_t>> hist_var;  // exact per-row history bytes (len * 20)
        std::vector<int32_t> hist_lens;
        std::vector<uint8_t> priv;
        std::vector<uint8_t> belief_targets;
        std::vector<uint8_t> legal_rec;
        std::vector<int32_t> legal_lens;
        std::vector<int32_t> picks;
        std::vector<float> old_logp;
        std::vector<int64_t> targets;
        std::vector<uint8_t> seats;
        std::vector<int64_t> episode_ids;
        std::vector<uint32_t> redeal_idxs;
    };

    std::vector<PerEpReplay> per_ep(static_cast<size_t>(num_eps));

    // Deterministic parallel replay of EVERY completed episode (SPEC Section 4.1)
    pool_.parallel_for(num_eps, [&](int start, int end) {
        std::vector<std::pair<int, ActionRec>> choices;
        choices.reserve(3);
        std::vector<uint8_t> tmp_hist;
        std::vector<uint8_t> tmp_mask;

        for (int e = start; e < end; ++e) {
            const CompletedEpisode& ep = completed_[e];
            if (ep.liveness_fault) continue;

            PerEpReplay& dst = per_ep[e];
            Table tbl;
            tbl.reset(ep.spec.seed, ep.spec.rule_id);

            const uint32_t final_redeal = ep.redeal_count;

            for (const auto& st : ep.steps) {
                dst.all_decisions += st.num_choices;

                for (uint8_t k = 0; k < st.num_choices; ++k) {
                    int seat = st.seats[k];
                    // Only emit training rows for seats controlled by current training policy (0)
                    if (ep.spec.seat_policy[seat] != 0) continue;

                    auto leg = tbl.legal(seat);
                    int32_t pick = st.picks[k];
                    if (pick < 0 || static_cast<size_t>(pick) >= leg.size() ||
                        leg[pick] != st.actions[k]) {
                        throw std::logic_error("Deterministic replay action/index mismatch!");
                    }

                    int cur_h = tbl.hist_length();
                    int cap = full_history ? std::max(1, cur_h) : std::max(1, hist_cap);
                    int actual_len = full_history ? cur_h : std::min(cur_h, cap);

                    uint8_t c_buf[CARDS_PLANES * NUM_RANKS];
                    uint8_t p_buf[PUBLIC_BYTES];
                    uint8_t pr_buf[3 * NUM_RANKS];
                    uint8_t bt_buf[NUM_RANKS * 3];

                    tmp_hist.resize(static_cast<size_t>(cap) * HIST_EVENT_BYTES);
                    tmp_mask.resize(static_cast<size_t>(cap));
                    tbl.encode_obs(seat, c_buf, p_buf, tmp_hist.data(), tmp_mask.data(), cap, full_history);
                    tbl.encode_private(seat, pr_buf);
                    Table::compute_belief_targets(c_buf, p_buf, pr_buf, bt_buf);

                    dst.cards.insert(dst.cards.end(), c_buf, c_buf + CARDS_PLANES * NUM_RANKS);
                    dst.pub.insert(dst.pub.end(), p_buf, p_buf + PUBLIC_BYTES);
                    dst.priv.insert(dst.priv.end(), pr_buf, pr_buf + 3 * NUM_RANKS);
                    dst.belief_targets.insert(dst.belief_targets.end(), bt_buf, bt_buf + NUM_RANKS * 3);

                    std::vector<uint8_t> h_row(
                        tmp_hist.begin(),
                        tmp_hist.begin() + static_cast<size_t>(actual_len) * HIST_EVENT_BYTES);
                    dst.hist_var.push_back(std::move(h_row));
                    dst.hist_lens.push_back(actual_len);
                    if (actual_len > dst.max_hist) dst.max_hist = actual_len;

                    for (const auto& a : leg) {
                        uint8_t abuf[ACTION_REC_BYTES];
                        action_to_bytes(a, abuf);
                        dst.legal_rec.insert(dst.legal_rec.end(), abuf, abuf + ACTION_REC_BYTES);
                    }
                    dst.legal_lens.push_back(static_cast<int32_t>(leg.size()));
                    dst.total_actions += static_cast<int32_t>(leg.size());

                    dst.picks.push_back(pick);
                    dst.old_logp.push_back(st.logps[k]);

                    // Apply redeal target rule (SPEC v1.2 Section 1.1 & 1.3)
                    int64_t tgt = ep.final_reward[seat];
                    if (redeal_zero_bootstrap && st.redeal_idx < final_redeal) {
                        tgt = 0;
                    }
                    dst.targets.push_back(tgt);
                    dst.seats.push_back(static_cast<uint8_t>(seat));
                    dst.episode_ids.push_back(ep.spec.episode_id);
                    dst.redeal_idxs.push_back(st.redeal_idx);
                    dst.num_rows += 1;
                }

                choices.clear();
                for (uint8_t k = 0; k < st.num_choices; ++k) {
                    choices.emplace_back(static_cast<int>(st.seats[k]), st.actions[k]);
                }
                StepOutput out = tbl.step(choices);
                if (out.done) {
                    if (out.reward != ep.final_reward) {
                        throw std::logic_error("Deterministic replay terminal reward mismatch!");
                    }
                }
            }
        }
    });

    // Concatenate into single contiguous TrainBatchData
    TrainBatchData out{};
    out.num_episodes = num_eps;
    int32_t H = full_history ? 1 : std::max(1, hist_cap);
    std::vector<int32_t> row_offsets(static_cast<size_t>(num_eps) + 1, 0);
    std::vector<int32_t> act_offsets(static_cast<size_t>(num_eps) + 1, 0);

    for (int e = 0; e < num_eps; ++e) {
        const auto& ep = completed_[e];
        if (ep.liveness_fault) out.num_liveness_faults += 1;
        out.total_redeals += static_cast<int32_t>(ep.redeal_count);
        out.total_springs += ep.spring ? 1 : 0;
        out.total_bombs += ep.bombs;
        out.total_rockets += ep.rockets;

        const auto& pe = per_ep[e];
        out.total_decisions_all_seats += pe.all_decisions;
        row_offsets[e + 1] = row_offsets[e] + pe.num_rows;
        act_offsets[e + 1] = act_offsets[e] + pe.total_actions;
        if (full_history && pe.max_hist > H) H = pe.max_hist;
    }

    int32_t N = row_offsets[num_eps];
    int32_t A = act_offsets[num_eps];
    out.num_rows = N;
    out.hist_len = H;
    out.total_actions = A;

    out.cards.resize(static_cast<size_t>(N) * CARDS_PLANES * NUM_RANKS);
    out.pub.resize(static_cast<size_t>(N) * PUBLIC_BYTES);
    out.hist.assign(static_cast<size_t>(N) * H * HIST_EVENT_BYTES, 0);
    out.mask.assign(static_cast<size_t>(N) * H, 0);
    out.priv.resize(static_cast<size_t>(N) * 3 * NUM_RANKS);
    out.belief_targets.resize(static_cast<size_t>(N) * NUM_RANKS * 3);
    out.legal_rec.resize(static_cast<size_t>(A) * ACTION_REC_BYTES);
    out.offsets.resize(static_cast<size_t>(N) + 1);
    out.picks.resize(N);
    out.old_logp.resize(N);
    out.targets.resize(N);
    out.seats.resize(N);
    out.episode_ids.resize(N);
    out.redeal_idxs.resize(N);

    // Build global CSR offsets sequentially (tiny O(N) pass)
    int32_t cur_off = 0;
    int32_t r_pos = 0;
    out.offsets[0] = 0;
    for (int e = 0; e < num_eps; ++e) {
        for (int32_t L : per_ep[e].legal_lens) {
            cur_off += L;
            out.offsets[++r_pos] = cur_off;
        }
    }

    // Parallel copy of episode payloads into contiguous buffers
    pool_.parallel_for(num_eps, [&](int start, int end) {
        for (int e = start; e < end; ++e) {
            const auto& pe = per_ep[e];
            if (pe.num_rows == 0) continue;
            int32_t r0 = row_offsets[e];
            int32_t a0 = act_offsets[e];

            std::memcpy(out.cards.data() + static_cast<size_t>(r0) * CARDS_PLANES * NUM_RANKS,
                        pe.cards.data(), pe.cards.size());
            std::memcpy(out.pub.data() + static_cast<size_t>(r0) * PUBLIC_BYTES,
                        pe.pub.data(), pe.pub.size());
            std::memcpy(out.priv.data() + static_cast<size_t>(r0) * 3 * NUM_RANKS,
                        pe.priv.data(), pe.priv.size());
            std::memcpy(out.belief_targets.data() + static_cast<size_t>(r0) * NUM_RANKS * 3,
                        pe.belief_targets.data(), pe.belief_targets.size());
            std::memcpy(out.legal_rec.data() + static_cast<size_t>(a0) * ACTION_REC_BYTES,
                        pe.legal_rec.data(), pe.legal_rec.size());
            std::memcpy(out.picks.data() + r0, pe.picks.data(), pe.picks.size() * sizeof(int32_t));
            std::memcpy(out.old_logp.data() + r0, pe.old_logp.data(), pe.old_logp.size() * sizeof(float));
            std::memcpy(out.targets.data() + r0, pe.targets.data(), pe.targets.size() * sizeof(int64_t));
            std::memcpy(out.seats.data() + r0, pe.seats.data(), pe.seats.size() * sizeof(uint8_t));
            std::memcpy(out.episode_ids.data() + r0, pe.episode_ids.data(), pe.episode_ids.size() * sizeof(int64_t));
            std::memcpy(out.redeal_idxs.data() + r0, pe.redeal_idxs.data(), pe.redeal_idxs.size() * sizeof(uint32_t));

            for (int32_t i = 0; i < pe.num_rows; ++i) {
                int32_t len = pe.hist_lens[i];
                if (len > 0) {
                    std::memcpy(
                        out.hist.data() + static_cast<size_t>(r0 + i) * H * HIST_EVENT_BYTES,
                        pe.hist_var[i].data(),
                        static_cast<size_t>(len) * HIST_EVENT_BYTES);
                    std::memset(
                        out.mask.data() + static_cast<size_t>(r0 + i) * H,
                        1,
                        static_cast<size_t>(len));
                }
            }
        }
    });

    return out;
}

}  // namespace ddz
