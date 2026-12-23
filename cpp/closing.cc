#include "ddz_search.h"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <unordered_map>

namespace ddz {
namespace {

// Each rank occupies a nibble. No candidate consumes more than four copies.
constexpr uint64_t GUARD = 0x0888888888888888ULL;

uint64_t code(const Hand& hand) {
    uint64_t result = 0;
    for (int r = 0; r < NUM_RANKS; ++r) result |= uint64_t(hand[r]) << (4*r);
    return result;
}

bool fits(uint64_t hand, uint64_t subset) {
    return (((hand | GUARD) - subset) & GUARD) == GUARD;
}

struct Opponent {
    Hand upper{};
    int size = 0;
    int strongest = -1;

    int top_bomb() const {
        if (size >= 2 && upper[RANK_SJ] && upper[RANK_BJ]) return RANK_BJ;
        if (size >= 4) {
            for (int r = RANK_SJ-1; r >= 0; --r)
                if (upper[r] == 4) return r;
        }
        return -1;
    }

    // Once outside bombs have been excluded, any cover must have a higher
    // body of identical kind and length. Ignoring a need for wings can only
    // overestimate the set of possible replies.
    bool may_cover(const ActionRec& a, bool include_equal = false) const {
        if (a.kind == ACT_ROCKET) return false;
        if (a.kind == ACT_BOMB) return strongest > int(a.main);
        if (strongest >= 0) return true;
        if (a.n > size) return false;
        const int copies = a.kind == ACT_SINGLE || a.kind == ACT_STRAIGHT ? 1
                         : a.kind == ACT_PAIR || a.kind == ACT_PAIR_CHAIN ? 2 : 3;
        const int run = std::max(1, int(a.run));
        const int highest = run > 1 ? MAX_CHAIN_RANK : RANK_BJ;
        for (int end = std::max(run-1, int(a.main)+!include_equal); end <= highest; ++end) {
            bool possible = true;
            for (int i = 0; i < run; ++i) {
                if (upper[end-i] < copies) {
                    possible = false;
                    break;
                }
            }
            if (possible) return true;
        }
        return false;
    }
};

struct Closing {
    std::array<Opponent, 2> other;
    Hand own{};
    Hand reserved{};
    std::vector<uint64_t> safe;
    std::unordered_map<uint64_t, bool> memo;

    bool initialize(const uint8_t* cards, const uint8_t* pub, bool allow_lower_bombs) {
        // The fixed-landlord rules have no first caller. They can interpret
        // some airplane declarations differently, so skip them entirely.
        if (!pub[3] || !pub[38] || !(pub[4] || pub[5] || pub[6])) return false;
        if (pub[15]+pub[16]+pub[17] != 1 || pub[23] > 20) return false;
        std::memcpy(own.data(), cards, NUM_RANKS);
        if (hand_count(own) != pub[23]) return false;
        const auto* unknown = cards + 6*NUM_RANKS;
        const auto* bottom = cards + 4*NUM_RANKS;
        const int landlord = pub[16] ? 1 : pub[17] ? 2 : 0;
        const auto* played = cards + (1+landlord)*NUM_RANKS;
        Hand minimum{};
        int total = 0;
        for (int r = 0; r < NUM_RANKS; ++r) {
            if (own[r]+unknown[r] > DECK_COUNTS[r]) return false;
            total += unknown[r];
            if (landlord && bottom[r] > played[r]) minimum[r] = bottom[r]-played[r];
            reserved[r] = own[r] == 4 || (r >= RANK_SJ && own[RANK_SJ] && own[RANK_BJ]);
        }
        if (total != pub[24]+pub[25]) return false;
        const int known = hand_count(minimum);
        for (int rel = 1; rel <= 2; ++rel) {
            auto& player = other[rel-1];
            player.size = pub[23+rel];
            for (int r = 0; r < NUM_RANKS; ++r) {
                // Public bottom cards not yet played by the landlord are a
                // lower bound. No assumption about who played a particular copy.
                const int available = rel == landlord
                    ? std::min<int>(unknown[r], player.size-known+minimum[r])
                    : std::min<int>(unknown[r]-minimum[r], player.size);
                if (available < 0) return false;
                player.upper[r] = uint8_t(available);
            }
            player.strongest = player.top_bomb();
            if (player.strongest >= 0 && !allow_lower_bombs) return false;
        }
        return true;
    }

    bool keeps_bombs(const ActionRec& a) const {
        if (!a.n || a.kind == ACT_PASS || a.kind > ACT_ROCKET) return false;
        if (a.kind == ACT_ROCKET || a.kind == ACT_BOMB) return true;
        for (int r = 0; r < NUM_RANKS; ++r)
            if (reserved[r] && a.counts[r]) return false;
        return true;
    }

    bool unbeatable(const ActionRec& a) const {
        return !other[0].may_cover(a) && !other[1].may_cover(a);
    }

    bool can_finish(uint64_t hand) {
        if (!hand) return true;
        auto found = memo.find(hand);
        if (found != memo.end()) return found->second;
        for (const auto sub : safe) {
            if (fits(hand, sub) && can_finish(hand-sub)) {
                memo.emplace(hand, true);
                return true;
            }
        }
        memo.emplace(hand, false);
        return false;
    }

    void mark(const uint8_t* data, size_t n, uint8_t* allowed, bool recapture) {
        const uint64_t full = code(own);
        bool any = false;
        for (size_t i = 0; i < n; ++i) {
            const auto a = action_from_bytes(data + i*ACTION_REC_BYTES);
            if (!keeps_bombs(a)) continue;
            if (a.counts == own) {
                allowed[i] = 1;
                return;
            }
            if (unbeatable(a)) any = true;
        }
        if (!any) return;
        safe.clear();
        memo.clear();
        // Every non-final move must force *both* other players to pass. This
        // preserves all public counts used for covers and any possible spring.
        // Without any outside bomb this attains the payout ceiling. With
        // possible lower bombs it guarantees the multiplier from our own
        // bombs only. An alternative line could induce more bombs.
        const auto leads = generate_legal_play_moves(own, ActionRec{}, true, RuleConfig{});
        for (const auto& lead : leads) {
            if (!keeps_bombs(lead)) continue;
            const auto sub = code(lead.counts);
            memo.emplace(sub, true);
            if (unbeatable(lead)) safe.push_back(sub);
        }
        bool forced = false;
        for (size_t i = 0; i < n; ++i) {
            const auto a = action_from_bytes(data + i*ACTION_REC_BYTES);
            const uint64_t part = code(a.counts);
            if (keeps_bombs(a) && unbeatable(a) && fits(full, part) && can_finish(full-part)) {
                allowed[i] = 1;
                forced = true;
            }
        }
        if (forced || !recapture) return;

        // Offer one contested trick. Outside bombs and springs have already
        // been excluded. Neither other player may go out on this trick. Keep
        // a disjoint reply strictly above *every* possible answer, including
        // when the other player could tie our highest rank. If both pass, we
        // can lead that reply ourselves. The remaining plan forces all passes.
        std::vector<ActionRec> stops;
        for (const auto& lead : leads) {
            if (!keeps_bombs(lead)) continue;
            if (lead.kind >= ACT_BOMB ||
                (!other[0].may_cover(lead, true) && !other[1].may_cover(lead, true)))
                stops.push_back(lead);
        }
        for (size_t i = 0; i < n; ++i) {
            const auto a = action_from_bytes(data + i*ACTION_REC_BYTES);
            if (!keeps_bombs(a) || unbeatable(a)) continue;
            if ((other[0].size == a.n && other[0].may_cover(a)) ||
                (other[1].size == a.n && other[1].may_cover(a))) continue;
            const uint64_t part = code(a.counts);
            if (!fits(full, part)) continue;
            for (const auto& stop : stops) {
                if (!action_beats(stop, a)) continue;
                const uint64_t reply = code(stop.counts);
                if (fits(full-part, reply) && can_finish(full-part-reply)) {
                    allowed[i] = 1;
                    break;
                }
            }
        }
    }
};

// A landlord can sometimes give up the lead several times and still go
// out. The two farmers are represented by their joint unseen cards and
// public sizes. Every reply fitting those bounds must have a continuation.
// The proof never depends on a guessed split, or on a farmer passing.
struct LandlordChain {
    struct Move { ActionRec action; uint64_t cards; };
    std::vector<Move> ours, theirs;
    int work = 0;

    // Filter the original legal sets after each subtraction. Keeping the
    // same order and charging *only* feasible moves means a certified
    // subtree fits a fresh budget when the landlord next acts.
    bool can_win(uint64_t hand, uint64_t unseen, int down, int up, const ActionRec& table) {
        for (const auto& move : ours) {
            if (!fits(hand, move.cards) || !action_beats(move.action, table)) continue;
            if (--work < 0) return false;
            if (after(hand - move.cards, unseen, down, up, move.action)) return true;
        }
        return false;
    }

    bool after(uint64_t left, uint64_t unseen, int down, int up, const ActionRec& play) {
        if (!left) return true;
        // First check both passing. A fresh lead does not have a PASS
        // action even if the previous two action indices were zero.
        if (!can_win(left, unseen, down, up, ActionRec{})) return false;
        // Only one farmer answers, the other passes. Equal seat sizes
        // still need separate branches because turn order is significant.
        for (const auto& a : theirs) {
            if (!fits(unseen, a.cards) || !action_beats(a.action, play)) continue;
            const int n = a.action.n;
            if (n > down && n > up) continue;
            if (--work < 0 || n == down || n == up) return false;
            const uint64_t rest = unseen - a.cards;
            if (n < up && !can_win(left, rest, down, up-n, a.action)) return false;
            if (n >= down) continue;
            if (!can_win(left, rest, down-n, up, a.action)) return false;
            // A second farmer can overtake the first, including with a
            // stronger bomb. Copies used by the first seat are gone.
            for (const auto& b : theirs) {
                const int m = b.action.n;
                if (m > up || !fits(rest, b.cards) || !action_beats(b.action, a.action)) continue;
                if (--work < 0 || m == up ||
                    !can_win(left, rest-b.cards, down-n, up-m, b.action)) return false;
            }
        }
        return true;
    }

    void mark(const Closing& planner, const uint8_t* cards, const uint8_t* pub,
              const uint8_t* data, size_t n, uint8_t* allowed, bool longest_first) {
        Hand unknown{};
        std::memcpy(unknown.data(), cards+6*NUM_RANKS, NUM_RANKS);
        const auto full = code(planner.own), unseen = code(unknown);
        for (const auto& move : generate_legal_play_moves(planner.own, ActionRec{}, true, RuleConfig{}))
            if (planner.keeps_bombs(move)) ours.push_back({move, code(move.counts)});
        for (const auto& move : generate_legal_play_moves(unknown, ActionRec{}, true, RuleConfig{}))
            if (move.n <= std::max(pub[24], pub[25])) theirs.push_back({move, code(move.counts)});
        std::vector<size_t> order(n);
        std::iota(order.begin(), order.end(), 0);
        if (longest_first) {
            // Examine short finishes before spending the budget on low
            // singles. The tie order of a subset must match a fresh search.
            std::stable_sort(ours.begin(), ours.end(), [](const Move& a, const Move& b) {
                return a.action.n > b.action.n;
            });
            std::stable_sort(order.begin(), order.end(), [data](size_t a, size_t b) {
                return data[a*ACTION_REC_BYTES+18] > data[b*ACTION_REC_BYTES+18];
            });
        }
        work = 1024;
        for (const auto i : order) {
            if (work <= 0) break;
            const auto move = action_from_bytes(data+i*ACTION_REC_BYTES);
            if (!planner.keeps_bombs(move) || !fits(full, code(move.counts))) continue;
            --work;
            if (after(full-code(move.counts), unseen, pub[24], pub[25], move)) allowed[i] = 1;
        }
    }
};

}  // namespace

void closing_moves(const uint8_t* cards, const uint8_t* pub, size_t count,
                   const uint8_t* actions, size_t num_actions, const int64_t* offsets,
                   uint8_t* allowed, bool allow_lower_bombs, bool recapture, int landlord_chain) {
    if (landlord_chain < 0 || landlord_chain > 2 || (landlord_chain && !recapture))
        throw std::invalid_argument("Invalid landlord chain mode");
    if (allow_lower_bombs && recapture)
        throw std::invalid_argument("Recapture requires exclusion of outside bombs");
    if (offsets[0] != 0 || offsets[count] != int64_t(num_actions))
        throw std::invalid_argument("Invalid closing action offsets");
    std::fill_n(allowed, num_actions, 0);
    Closing planner;
    for (size_t i = 0; i < count; ++i) {
        const auto lo = offsets[i], hi = offsets[i+1];
        if (lo < 0 || lo >= hi || hi > int64_t(num_actions))
            throw std::invalid_argument("Invalid closing action offsets");
        const auto* p = pub+i*PUBLIC_BYTES;
        const auto* c = cards+i*CARDS_PLANES*NUM_RANKS;
        const bool chain = landlord_chain && p[15] && p[23] <= 10 && p[24] && p[25]
                          && p[24]+p[25] <= 16;
        if (hi-lo == 1 || !planner.initialize(c, p, allow_lower_bombs || chain)) continue;
        const bool spring = p[15] ? (!p[27] && !p[28]) : p[p[16] ? 27 : 28] <= 1;
        const bool outside = planner.other[0].strongest >= 0 || planner.other[1].strongest >= 0;
        planner.mark(actions+lo*ACTION_REC_BYTES, hi-lo, allowed+lo,
                     recapture && !outside && !spring && p[23] <= 12);
        // Mode 1 only fills gaps in the forced-pass plan. In mode 2 a
        // possible lower bomb also warrants checking contested alternatives:
        // playing a set first and keeping the larger bomb for a counter can
        // earn another doubling. Keep all guaranteed moves for the policy.
        if (chain && !spring && ((outside && landlord_chain == 2) ||
                std::none_of(allowed+lo, allowed+hi, [](uint8_t x){ return x; })))
            LandlordChain{}.mark(planner, c, p, actions+lo*ACTION_REC_BYTES, hi-lo, allowed+lo,
                                 landlord_chain == 2);
    }
}

}  // namespace ddz
