#include "ddz_search.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <limits>
#include <thread>

namespace ddz {

namespace {

constexpr int32_t INF_SCORE = 1000000000;
constexpr size_t TT_SIZE = 1u << 16;  // 1 MiB per worker, reused within this root only
constexpr size_t TT_MASK = TT_SIZE - 1;

enum TTFlag : uint8_t {
    TT_EMPTY = 0,
    TT_EXACT = 1,
    TT_LOWER = 2,
    TT_UPPER = 3
};

struct TTEntry {
    uint64_t key = 0;
    int32_t val = 0;
    uint8_t flag = TT_EMPTY;
};

struct ZobristKeys {
    uint64_t hand[3][NUM_RANKS][5]{};
    uint64_t cur_seat[3]{};
    uint64_t tbl_owner[4]{};   // 0..2 or 3=NONE
    uint64_t tbl_kind[16]{};
    uint64_t tbl_main[16]{};
    uint64_t tbl_run[13]{};
    uint64_t pass_cnt[3]{};
    uint64_t bombs[14]{};
    uint64_t rockets[2]{};
    uint64_t landlord_turns[3]{};  // 0, 1, >=2 (anti-spring exact state)
    uint64_t peasant_played[2]{};  // 0 or >=1 (spring exact state)

    ZobristKeys() {
        SplitMix64 rng(0xD0D12026ABCDEF17ULL);
        for (int s = 0; s < 3; ++s)
            for (int r = 0; r < NUM_RANKS; ++r)
                for (int c = 0; c < 5; ++c) hand[s][r][c] = rng.next();
        for (int i = 0; i < 3; ++i) cur_seat[i] = rng.next();
        for (int i = 0; i < 4; ++i) tbl_owner[i] = rng.next();
        for (int i = 0; i < 16; ++i) tbl_kind[i] = rng.next();
        for (int i = 0; i < 16; ++i) tbl_main[i] = rng.next();
        for (int i = 0; i < 13; ++i) tbl_run[i] = rng.next();
        for (int i = 0; i < 3; ++i) pass_cnt[i] = rng.next();
        for (int i = 0; i < 14; ++i) bombs[i] = rng.next();
        for (int i = 0; i < 2; ++i) rockets[i] = rng.next();
        for (int i = 0; i < 3; ++i) landlord_turns[i] = rng.next();
        for (int i = 0; i < 2; ++i) peasant_played[i] = rng.next();
    }
};

const ZobristKeys& zobrist() {
    static const ZobristKeys kZob{};
    return kZob;
}

struct EndgameState {
    RuleConfig cfg{};
    int8_t landlord = 0;
    int8_t current_seat = 0;
    int8_t table_owner = SEAT_NONE;
    ActionRec table_action{};
    uint8_t pass_count = 0;
    uint8_t robs = 0;
    uint8_t bombs = 0;
    uint8_t rockets = 0;
    std::array<Hand, 3> hands{};
    std::array<int, 3> hand_sizes = {0, 0, 0};
    std::array<uint8_t, 3> play_turns = {0, 0, 0};
    std::array<uint8_t, 3> double_mult = {1, 1, 1};
    int32_t fixed_magnitude = 0;

    // If neither a multiplier nor spring can still occur, a win is optimal.
    // Check each hand separately, as cards never change hands during play.
    void detect_fixed_score() {
        if (cfg.has_spring && (play_turns[landlord] < 2 ||
             (!play_turns[(landlord + 1) % 3] && !play_turns[(landlord + 2) % 3]))) return;
        for (const auto& hand : hands) {
            if (hand[13] && hand[14]) return;
            for (int r = 0; r < 13; ++r) if (hand[r] == 4) return;
        }
        fixed_magnitude = terminal_landlord_score(landlord);
    }

    uint64_t hash_key() const noexcept {
        const auto& Z = zobrist();
        uint64_t h = 0;
        for (int s = 0; s < 3; ++s) {
            for (int r = 0; r < NUM_RANKS; ++r) {
                uint8_t c = hands[s][r];
                if (c) h ^= Z.hand[s][r][c];
            }
        }
        h ^= Z.cur_seat[current_seat];
        int to = (table_owner == SEAT_NONE) ? 3 : table_owner;
        h ^= Z.tbl_owner[to];
        if (table_owner != SEAT_NONE) {
            h ^= Z.tbl_kind[table_action.kind & 15];
            h ^= Z.tbl_main[table_action.main & 15];
            h ^= Z.tbl_run[std::min<uint8_t>(table_action.run, 12)];
        }
        h ^= Z.pass_cnt[std::min<uint8_t>(pass_count, 2)];
        h ^= Z.bombs[std::min<uint8_t>(bombs, 13)];
        h ^= Z.rockets[std::min<uint8_t>(rockets, 1)];
        if (cfg.has_spring) {
            int f = (landlord + 1) % 3;
            int g = (landlord + 2) % 3;
            int lt = std::min<int>(play_turns[landlord], 2);
            int pp = (play_turns[f] > 0 || play_turns[g] > 0) ? 1 : 0;
            h ^= Z.landlord_turns[lt];
            h ^= Z.peasant_played[pp];
        }
        return h;
    }

    int32_t terminal_landlord_score(int8_t winner) const noexcept {
        bool spring = false;
        auto rew = compute_terminal_rewards(
            cfg.rule_id, winner, landlord, robs, bombs, rockets,
            play_turns, double_mult, spring);
        return static_cast<int32_t>(rew[landlord]);
    }
};

class AlphaBetaSolver {
public:
    explicit AlphaBetaSolver(int64_t deadline_ns)
        : tt_(TT_SIZE), deadline_ns_(deadline_ns) {}

    bool timed_out() const noexcept { return aborted_; }
    uint64_t nodes() const noexcept { return nodes_; }

    bool expired() {
        const auto now = std::chrono::steady_clock::now().time_since_epoch();
        if (std::chrono::duration_cast<std::chrono::nanoseconds>(now).count() >= deadline_ns_)
            aborted_ = true;
        return aborted_;
    }

    int32_t search(const EndgameState& st, int32_t alpha, int32_t beta) {
        if (aborted_ || ((++nodes_ & 127u) == 0u && expired())) return 0;

        const bool is_max = (st.current_seat == st.landlord);
        const uint64_t key = st.hash_key();
        const TTEntry& entry = tt_[key & TT_MASK];
        if (entry.flag != TT_EMPTY && entry.key == key) {
            if (entry.flag == TT_EXACT) return entry.val;
            if (entry.flag == TT_LOWER) {
                if (entry.val >= beta) return entry.val;
                if (entry.val > alpha) alpha = entry.val;
            } else if (entry.flag == TT_UPPER) {
                if (entry.val <= alpha) return entry.val;
                if (entry.val < beta) beta = entry.val;
            }
        }

        const int s = st.current_seat;
        const bool table_empty = (st.table_owner == SEAT_NONE);
        auto moves = generate_legal_play_moves(st.hands[s], st.table_action, table_empty, st.cfg);

        // Move ordering: 1-shot finish first, then shed more cards, then high rank; PASS last!
        const int my_sz = st.hand_sizes[s];
        std::sort(moves.begin(), moves.end(), [my_sz](const ActionRec& a, const ActionRec& b) {
            bool a_win = (a.n == my_sz);
            bool b_win = (b.n == my_sz);
            if (a_win != b_win) return a_win > b_win;
            bool a_pass = (a.kind == ACT_PASS);
            bool b_pass = (b.kind == ACT_PASS);
            if (a_pass != b_pass) return a_pass < b_pass;
            bool a_bomb = (a.kind == ACT_BOMB || a.kind == ACT_ROCKET);
            bool b_bomb = (b.kind == ACT_BOMB || b.kind == ACT_ROCKET);
            if (a_win && b_win && a_bomb != b_bomb) return a_bomb > b_bomb;
            if (a.n != b.n) return a.n > b.n;
            return a.main > b.main;
        });

        const int32_t orig_alpha = alpha;
        const int32_t orig_beta = beta;
        int32_t best = is_max ? -INF_SCORE : INF_SCORE;

        for (const auto& mv : moves) {
            EndgameState nxt = st;
            int32_t val = 0;

            if (mv.kind == ACT_PASS) {
                nxt.pass_count += 1;
                if (nxt.pass_count == 2) {
                    nxt.table_owner = SEAT_NONE;
                    nxt.table_action = make_simple_action(ACT_PASS);
                    nxt.pass_count = 0;
                }
                nxt.current_seat = static_cast<int8_t>((s + 1) % 3);
                val = search(nxt, alpha, beta);
            } else {
                for (int r = 0; r < NUM_RANKS; ++r) {
                    nxt.hands[s][r] -= mv.counts[r];
                }
                nxt.hand_sizes[s] -= mv.n;
                nxt.play_turns[s] += 1;
                if (mv.kind == ACT_BOMB) nxt.bombs += 1;
                if (mv.kind == ACT_ROCKET) nxt.rockets += 1;
                nxt.table_owner = static_cast<int8_t>(s);
                nxt.table_action = mv;
                nxt.pass_count = 0;

                if (nxt.hand_sizes[s] == 0) {
                    val = nxt.terminal_landlord_score(static_cast<int8_t>(s));
                } else {
                    nxt.current_seat = static_cast<int8_t>((s + 1) % 3);
                    val = search(nxt, alpha, beta);
                }
            }

            if (aborted_) return 0;

            if (is_max) {
                if (val > best) best = val;
                if (st.fixed_magnitude && best == st.fixed_magnitude) break;
                if (best > alpha) alpha = best;
                if (alpha >= beta) break;
            } else {
                if (val < best) best = val;
                if (st.fixed_magnitude && best == -st.fixed_magnitude) break;
                if (best < beta) beta = best;
                if (alpha >= beta) break;
            }
        }

        // Never store aborted searches into TT (SPEC Section 5.2)
        if (!aborted_) {
            TTEntry out{};
            out.key = key;
            out.val = best;
            if (best <= orig_alpha) out.flag = TT_UPPER;
            else if (best >= orig_beta) out.flag = TT_LOWER;
            else out.flag = TT_EXACT;
            tt_[key & TT_MASK] = out;
        }
        return best;
    }

private:
    std::vector<TTEntry> tt_;
    int64_t deadline_ns_ = 0;
    uint64_t nodes_ = 0;
    bool aborted_ = false;
};

int64_t landlord_score_to_root_score(
    int64_t g_landlord,
    int root_seat,
    int landlord,
    const std::array<uint8_t, 3>& double_mult) noexcept {
    if (root_seat == landlord) return g_landlord;
    int f = (landlord + 1) % 3;
    int g = (landlord + 2) % 3;
    int64_t df = double_mult[f];
    int64_t dg = double_mult[g];
    int64_t d_root = double_mult[root_seat];
    // Exact integer relation: G_L = w * M * d_L * (df + dg), G_root = -w * M * d_L * d_root
    return -(g_landlord / (df + dg)) * d_root;
}

}  // namespace

EndgameBatchResult solve_endgame_worlds(
    const RootSnapshot& root,
    const std::vector<ActionRec>& candidates,
    const uint8_t* worlds_Wx3x15,
    int num_worlds,
    int64_t deadline_steady_ns,
    int num_threads) {
    EndgameBatchResult res{};
    const int K = static_cast<int>(candidates.size());
    res.num_candidates = K;
    if (num_worlds <= 0 || K <= 0) {
        res.completed = true;
        return res;
    }

    res.scores.assign(static_cast<size_t>(num_worlds) * K, 0);
    std::atomic<int> next_world{0};
    std::atomic<bool> any_aborted{false};
    std::atomic<uint64_t> tot_nodes{0};
    std::atomic<int> done_worlds{0};

    RuleConfig cfg = make_rule_config(rule_id_to_string(root.rule_id));
    int nt = std::max(1, std::min(num_threads, num_worlds));

    auto worker = [&]() {
        AlphaBetaSolver solver(deadline_steady_ns);
        while (!any_aborted.load(std::memory_order_relaxed)) {
            int w = next_world.fetch_add(1, std::memory_order_relaxed);
            if (w >= num_worlds) break;

            // Build base state for world w
            EndgameState base{};
            base.cfg = cfg;
            base.landlord = root.landlord;
            base.current_seat = root.root_seat;
            base.table_owner = root.table_owner;
            base.table_action = root.table_action;
            base.pass_count = root.pass_count;
            base.robs = root.robs;
            base.bombs = root.bombs;
            base.rockets = root.rockets;
            base.play_turns = root.play_turns;
            base.double_mult = root.double_mult;

            int rel1 = (root.root_seat + 1) % 3;
            int rel2 = (root.root_seat + 2) % 3;
            base.hands[root.root_seat] = root.my_hand;
            const uint8_t* wptr = worlds_Wx3x15 + static_cast<size_t>(w) * 3 * NUM_RANKS;
            std::memcpy(base.hands[rel1].data(), wptr + 0 * NUM_RANKS, NUM_RANKS);
            std::memcpy(base.hands[rel2].data(), wptr + 1 * NUM_RANKS, NUM_RANKS);
            for (int s = 0; s < 3; ++s) base.hand_sizes[s] = hand_count(base.hands[s]);

            // All varying state (including all three hands) is in hash_key.
            // Rule, landlord, robs and doubles are invariant in this invocation.
            base.detect_fixed_score();

            bool world_ok = true;
            for (int k = 0; k < K; ++k) {
                if (solver.expired()) {
                    any_aborted.store(true, std::memory_order_relaxed);
                    world_ok = false;
                    break;
                }
                const ActionRec& mv = candidates[k];
                EndgameState nxt = base;
                int s = root.root_seat;
                int32_t gL = 0;

                if (mv.kind == ACT_PASS) {
                    nxt.pass_count += 1;
                    if (nxt.pass_count == 2) {
                        nxt.table_owner = SEAT_NONE;
                        nxt.table_action = make_simple_action(ACT_PASS);
                        nxt.pass_count = 0;
                    }
                    nxt.current_seat = static_cast<int8_t>((s + 1) % 3);
                    gL = solver.search(nxt, -INF_SCORE, INF_SCORE);
                } else {
                    for (int r = 0; r < NUM_RANKS; ++r) nxt.hands[s][r] -= mv.counts[r];
                    nxt.hand_sizes[s] -= mv.n;
                    nxt.play_turns[s] += 1;
                    if (mv.kind == ACT_BOMB) nxt.bombs += 1;
                    if (mv.kind == ACT_ROCKET) nxt.rockets += 1;
                    nxt.table_owner = static_cast<int8_t>(s);
                    nxt.table_action = mv;
                    nxt.pass_count = 0;

                    if (nxt.hand_sizes[s] == 0) {
                        gL = nxt.terminal_landlord_score(static_cast<int8_t>(s));
                    } else {
                        nxt.current_seat = static_cast<int8_t>((s + 1) % 3);
                        gL = solver.search(nxt, -INF_SCORE, INF_SCORE);
                    }
                }

                if (solver.timed_out()) {
                    any_aborted.store(true, std::memory_order_relaxed);
                    world_ok = false;
                    break;
                }

                res.scores[static_cast<size_t>(w) * K + k] =
                    landlord_score_to_root_score(gL, root.root_seat, root.landlord, root.double_mult);
            }

            if (world_ok) {
                done_worlds.fetch_add(1, std::memory_order_relaxed);
            }
        }
        tot_nodes.fetch_add(solver.nodes(), std::memory_order_relaxed);
    };

    if (nt == 1) {
        worker();
    } else {
        std::vector<std::thread> threads;
        threads.reserve(nt);
        for (int t = 0; t < nt; ++t) threads.emplace_back(worker);
        for (auto& th : threads) th.join();
    }

    res.worlds_completed = done_worlds.load();
    res.total_nodes = tot_nodes.load();
    res.completed = (!any_aborted.load() && res.worlds_completed == num_worlds);
    return res;
}

}  // namespace ddz
