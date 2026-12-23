#include "ddz_search.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <future>
#include <limits>
#include <numeric>
#include <unordered_map>

namespace ddz {
namespace {

// One nibble per rank. The high bit guards each count against underflow.
constexpr uint64_t GUARD = 0x0888888888888888ULL;

uint64_t pack(const Hand& counts) {
    uint64_t state = 0;
    for (int i = 0; i < NUM_RANKS; ++i)
        state |= uint64_t(counts[i]) << (4 * i);
    return state;
}

// Lexicographic cost. Every field is additive and fits in five bits, since a
// partition contains at most 20 plays. Rank 0..8 corresponds to 3 through J.
uint32_t cost(const ActionRec& a) {
    const bool single = a.kind == ACT_SINGLE;
    const bool pair = a.kind == ACT_PAIR;
    const bool low = a.main <= 8;
    const bool ordinary = a.kind != ACT_BOMB && a.kind != ACT_ROCKET;
    return (1u << 25) | (ordinary << 20) | ((single && low) << 15)
           | ((pair && low) << 10) | (single << 5) | pair;
}

struct Move {
    uint64_t cards;
    uint32_t cost;
};

struct Partition {
    std::array<std::vector<Move>, NUM_RANKS> containing;
    std::array<int, NUM_RANKS> order;
    std::unordered_map<uint64_t, uint32_t> memo;

    uint32_t solve(uint64_t state) {
        if (!state) return 0;
        const auto found = memo.find(state);
        if (found != memo.end()) return found->second;
        // Every partition covers the selected rank. Start with a rare rank
        // to avoid enumerating permutations of the same set of plays.
        uint32_t best = std::numeric_limits<uint32_t>::max();
        for (int r : order) {
            if (!((state >> (4*r)) & 7)) continue;
            for (const auto& move : containing[r]) {
                if ((((state | GUARD) - move.cards) & GUARD) == GUARD)
                    best = std::min(best, move.cost + solve(state - move.cards));
            }
            break;
        }
        memo.emplace(state, best);
        return best;
    }

    void plan(const Hand& hand, uint16_t* out, const RuleConfig& cfg) {
        std::fill_n(out, HAND_PLAN_SIZE, 0);
        const uint64_t state = pack(hand);
        if (!state) return;
        memo.clear();
        for (auto& list : containing) list.clear();
        auto legal = generate_legal_play_moves(hand, ActionRec{}, true, cfg);
        const bool rocket = hand[RANK_SJ] && hand[RANK_BJ];
        Hand rest = hand;
        int intact = 0;
        for (int r = 0; r < NUM_RANKS; ++r) {
            if (hand[r] == 4) {
                rest[r] = 0;
                ++intact;
            }
        }
        if (rocket) {
            rest[RANK_SJ] = rest[RANK_BJ] = 0;
            ++intact;
        }
        for (const auto& a : legal) {
            const Move move{pack(a.counts), cost(a)};
            for (int r = 0; r < NUM_RANKS; ++r)
                if (a.counts[r]) containing[r].push_back(move);
            memo.emplace(move.cards, move.cost);
            out[7] = std::max(out[7], uint16_t(a.n));
            out[8] += a.n >= 5;
            out[9] += a.n >= 3 && a.main >= 10;
        }
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return containing[a].size() < containing[b].size();
        });
        const auto best = solve(state);
        out[0] = best >> 25;
        out[1] = intact + (solve(pack(rest)) >> 25);
        out[2] = out[0] - ((best >> 20) & 31);
        out[3] = (best >> 15) & 31;
        out[4] = (best >> 10) & 31;
        out[5] = (best >> 5) & 31;
        out[6] = best & 31;
    }
};

}  // namespace

void plan_hands(const uint8_t* hands, size_t count, uint16_t* out,
                int num_threads, const RuleConfig& cfg) {
    if (num_threads < 1 || num_threads > 64)
        throw std::invalid_argument("Expected 1..64 planner threads");
    for (size_t i = 0; i < count; ++i) {
        int n = 0;
        for (int r = 0; r < NUM_RANKS; ++r) {
            const int x = hands[i*NUM_RANKS+r];
            if (x > DECK_COUNTS[r]) throw std::invalid_argument("Invalid rank count");
            n += x;
        }
        if (n > 20) throw std::invalid_argument("Hand exceeds 20 cards");
    }
    std::atomic<size_t> next{0};
    auto worker = [&] {
        Partition solver;
        Hand hand{};
        while (true) {
            const size_t lo = next.fetch_add(16, std::memory_order_relaxed);
            if (lo >= count) return;
            for (size_t i = lo; i < std::min(count, lo+16); ++i) {
                std::memcpy(hand.data(), hands+i*NUM_RANKS, NUM_RANKS);
                solver.plan(hand, out+i*HAND_PLAN_SIZE, cfg);
            }
        }
    };
    std::vector<std::future<void>> tasks;
    for (int i = 1; i < num_threads && size_t(i*16) < count; ++i)
        tasks.emplace_back(std::async(std::launch::async, worker));
    worker();
    for (auto& task : tasks) task.get();
}

}  // namespace ddz
