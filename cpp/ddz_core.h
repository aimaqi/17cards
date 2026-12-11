#pragma once

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace ddz {

constexpr int NUM_RANKS = 15;
constexpr int MAX_CHAIN_RANK = 11;  // 'A'
constexpr int RANK_2 = 12;
constexpr int RANK_SJ = 13;
constexpr int RANK_BJ = 14;
constexpr uint8_t MAIN_NONE = 15;
constexpr int8_t SEAT_NONE = -1;

constexpr int ACTION_REC_BYTES = 19;
constexpr int HIST_EVENT_BYTES = 20;
constexpr int PUBLIC_BYTES = 109;
constexpr int CARDS_PLANES = 7;
constexpr int NUM_VALUE_BINS = 85;
constexpr uint32_t DEFAULT_MAX_REDEALS = 64;

constexpr std::array<uint8_t, NUM_RANKS> DECK_COUNTS = {
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 1, 1
};

using Hand = std::array<uint8_t, NUM_RANKS>;

enum ActionKind : uint8_t {
    ACT_PASS = 0,
    ACT_SINGLE = 1,
    ACT_PAIR = 2,
    ACT_TRIPLE = 3,
    ACT_TRIPLE_SINGLE = 4,
    ACT_TRIPLE_PAIR = 5,
    ACT_STRAIGHT = 6,
    ACT_PAIR_CHAIN = 7,
    ACT_TRIPLE_CHAIN = 8,
    ACT_AIRPLANE_SINGLE = 9,
    ACT_AIRPLANE_PAIR = 10,
    ACT_FOUR_TWO_SINGLE = 11,
    ACT_FOUR_TWO_PAIR = 12,
    ACT_BOMB = 13,
    ACT_ROCKET = 14,
    ACT_NO_CALL = 15,
    ACT_CALL = 16,
    ACT_NO_ROB = 17,
    ACT_ROB = 18,
    ACT_NO_DOUBLE = 19,
    ACT_DOUBLE = 20,
    ACT_KIND_COUNT = 21
};

enum Phase : uint8_t {
    PHASE_CALL = 0,
    PHASE_ROB = 1,
    PHASE_DOUBLE = 2,
    PHASE_PLAY = 3,
    PHASE_DONE = 4
};

enum DoubleState : uint8_t {
    DBL_UNKNOWN = 0,
    DBL_NO = 1,
    DBL_YES = 2
};

enum RuleId : uint8_t {
    RULE_DZ_FIXED_V1 = 0,
    RULE_CLASSIC_ROB_V1 = 1
};

struct RuleConfig {
    RuleId rule_id = RULE_CLASSIC_ROB_V1;
    bool has_auction = true;
    bool has_double = true;
    bool has_spring = true;
    bool allow_dup_airplane_single_wings = false;
    uint32_t max_redeals = DEFAULT_MAX_REDEALS;
};

RuleConfig make_rule_config(const std::string& rule_name);
std::string rule_id_to_string(RuleId id);

// Packed 19-byte ActionRec matching SPEC Section 2 ABI:
// counts[15], kind, main, run, n
struct ActionRec {
    Hand counts{};
    uint8_t kind = ACT_PASS;
    uint8_t main = MAIN_NONE;
    uint8_t run = 0;
    uint8_t n = 0;

    bool operator==(const ActionRec& o) const noexcept {
        return kind == o.kind && main == o.main && run == o.run &&
               n == o.n && counts == o.counts;
    }
    bool operator!=(const ActionRec& o) const noexcept { return !(*this == o); }

    // Canonical lexicographical order by (kind, main, run, counts)
    bool operator<(const ActionRec& o) const noexcept {
        if (kind != o.kind) return kind < o.kind;
        if (main != o.main) return main < o.main;
        if (run != o.run) return run < o.run;
        return counts < o.counts;
    }
};

static_assert(sizeof(ActionRec) == ACTION_REC_BYTES, "ActionRec must be exactly 19 bytes");

ActionRec make_simple_action(uint8_t kind);
ActionRec action_from_bytes(const uint8_t* ptr);
void action_to_bytes(const ActionRec& a, uint8_t* ptr);
int hand_count(const Hand& h) noexcept;
std::string format_hand(const Hand& h);
std::string format_action(const ActionRec& a);

// Deterministic platform-independent RNG (SplitMix64)
struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) noexcept : state(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    // Unbiased integer in [0, bound)
    uint64_t uniform(uint64_t bound) noexcept {
        uint64_t threshold = (-bound) % bound;
        while (true) {
            uint64_t r = next();
            if (r >= threshold) return r % bound;
        }
    }
};

uint64_t derive_deal_seed(uint64_t match_seed, uint32_t redeal_idx) noexcept;

struct Deal {
    std::array<Hand, 3> hands{};
    Hand bottom{};
    int8_t landlord = SEAT_NONE;
    int8_t first_caller = SEAT_NONE;
};

Deal deal_cards(uint64_t match_seed, uint32_t redeal_idx, RuleId rule_id);
void validate_deal(const Deal& d, RuleId rule_id);

// Move generation & comparison (cpp/moves.cc)
bool action_beats(const ActionRec& cand, const ActionRec& table) noexcept;
std::vector<ActionRec> generate_legal_play_moves(
    const Hand& hand,
    const ActionRec& table_action,
    bool table_empty,
    const RuleConfig& cfg);

// Scoring & 85-bin discrete support Z (cpp/score.cc)
const std::array<int64_t, NUM_VALUE_BINS>& value_support();
int score_to_bin(int64_t score) noexcept;
std::array<int64_t, 3> compute_terminal_rewards(
    RuleId rule_id,
    int8_t winner,
    int8_t landlord,
    uint8_t robs,
    uint8_t bombs,
    uint8_t rockets,
    const std::array<uint8_t, 3>& play_turns,
    const std::array<uint8_t, 3>& double_mult,
    bool& out_spring);

// Public history record (stored internally with absolute seat; rotated on observe)
struct HistEntry {
    ActionRec action{};
    uint8_t abs_seat = 0;
};

struct BidEntry {
    uint8_t abs_seat = 0;
    uint8_t bid_code = 0;  // 0=NO_CALL, 1=CALL, 2=NO_ROB, 3=ROB
};

// Auction state machine (cpp/auction.cc)
struct AuctionState {
    int8_t first_caller = SEAT_NONE;
    int8_t caller = SEAT_NONE;
    int8_t temp_landlord = SEAT_NONE;
    int8_t current_seat = SEAT_NONE;
    uint8_t robs = 0;
    uint8_t call_asked = 0;  // 0..3
    std::array<bool, 3> declined_call = {false, false, false};
    std::array<int8_t, 2> rob_queue = {SEAT_NONE, SEAT_NONE};
    uint8_t rob_queue_len = 0;
    uint8_t rob_queue_pos = 0;
    bool in_rerob = false;
    bool anyone_robbed = false;
    std::array<BidEntry, 4> bid_log{};
    uint8_t bid_log_len = 0;

    void init(int8_t first_caller_seat) noexcept;
    uint8_t rob_eligible_mask(Phase phase) const noexcept;
};

enum class AuctionOutcome : uint8_t {
    CONTINUE_CALL = 0,
    CONTINUE_ROB = 1,
    REDEAL = 2,
    TO_DOUBLE = 3
};

AuctionOutcome apply_auction_action(
    AuctionState& st,
    Phase current_phase,
    int8_t seat,
    const ActionRec& act,
    int8_t& out_final_landlord);

// Complete game table (cpp/table.cc)
struct StepOutput {
    bool done = false;
    std::array<int64_t, 3> reward = {0, 0, 0};
    bool redealt = false;
    bool liveness_fault = false;
    bool spring = false;
};

class Table {
public:
    Table() = default;

    void reset(uint64_t match_seed, const std::string& rule_name);
    void reset_with_deal(uint64_t match_seed, const std::string& rule_name, const Deal& deal);

    std::vector<int> pending() const;
    std::vector<ActionRec> legal(int seat) const;
    StepOutput step(const std::vector<std::pair<int, ActionRec>>& choices);

    // Strictly isolated observation encoding (zero private leakage)
    void encode_obs(
        int obs_seat,
        uint8_t* out_cards,   // [7 * 15]
        uint8_t* out_public,  // [109]
        uint8_t* out_hist,    // [hist_cap * 20]
        uint8_t* out_mask,    // [hist_cap] (bool)
        int hist_cap,
        bool full_history) const;

    int hist_length() const noexcept { return static_cast<int>(hist_.size()); }

    // Training-only private label encoding ([3 * 15]: rel1 hand, rel2 hand, unrevealed bottom)
    void encode_private(int obs_seat, uint8_t* out_private) const;

    // Belief target post hard lower-bounds ([15 * 3])
    static void compute_belief_targets(
        const uint8_t* cards_7x15,
        const uint8_t* public_109,
        const uint8_t* private_3x15,
        uint8_t* out_targets_15x3);

    // Public read-only accessors for inspection / CLI / tests
    Phase phase() const noexcept { return phase_; }
    RuleId rule_id() const noexcept { return cfg_.rule_id; }
    int landlord() const noexcept { return landlord_; }
    int current_seat() const noexcept { return current_seat_; }
    int table_owner() const noexcept { return table_owner_; }
    ActionRec table_action() const noexcept { return table_action_; }
    bool bottom_revealed() const noexcept { return bottom_revealed_; }
    Hand public_bottom() const noexcept { return bottom_revealed_ ? bottom_ : Hand{}; }
    Hand hand_of(int seat) const { return hands_.at(seat); }
    Hand played_of(int seat) const { return played_.at(seat); }
    int hand_size(int seat) const { return hand_count(hands_.at(seat)); }
    uint8_t robs() const noexcept { return auction_.robs; }
    uint8_t bombs() const noexcept { return bombs_; }
    uint8_t rockets() const noexcept { return rockets_; }
    uint32_t redeal_count() const noexcept { return redeal_count_; }
    bool liveness_fault() const noexcept { return liveness_fault_; }
    std::array<uint8_t, 3> double_states() const noexcept { return double_states_; }
    std::array<uint8_t, 3> double_mults() const noexcept { return double_mult_; }
    std::array<int64_t, 3> last_reward() const noexcept { return last_reward_; }
    const std::vector<HistEntry>& history() const noexcept { return hist_; }

private:
    void init_from_deal(const Deal& d);

    RuleConfig cfg_{};
    uint64_t match_seed_ = 0;
    uint32_t redeal_count_ = 0;
    bool liveness_fault_ = false;

    Phase phase_ = PHASE_DONE;
    std::array<Hand, 3> hands_{};
    std::array<Hand, 3> played_{};
    std::array<uint8_t, 3> play_turns_ = {0, 0, 0};
    Hand bottom_{};
    bool bottom_revealed_ = false;

    AuctionState auction_{};
    int8_t landlord_ = SEAT_NONE;
    int8_t current_seat_ = SEAT_NONE;

    std::array<uint8_t, 3> double_states_ = {DBL_UNKNOWN, DBL_UNKNOWN, DBL_UNKNOWN};
    std::array<uint8_t, 3> double_mult_ = {1, 1, 1};

    int8_t table_owner_ = SEAT_NONE;
    ActionRec table_action_{};
    uint8_t pass_count_ = 0;

    uint8_t bombs_ = 0;
    uint8_t rockets_ = 0;
    bool last_spring_ = false;
    std::array<int64_t, 3> last_reward_ = {0, 0, 0};

    std::vector<HistEntry> hist_;
};

}  // namespace ddz
