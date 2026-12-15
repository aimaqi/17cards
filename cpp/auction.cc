#include "ddz_core.h"

namespace ddz {

void AuctionState::init(int8_t first_caller_seat) noexcept {
    first_caller = first_caller_seat;
    caller = SEAT_NONE;
    temp_landlord = SEAT_NONE;
    current_seat = first_caller_seat;
    robs = 0;
    call_asked = 0;
    declined_call = {false, false, false};
    rob_queue = {SEAT_NONE, SEAT_NONE, SEAT_NONE};
    rob_queue_len = 0;
    rob_queue_pos = 0;
    bid_log = {};
    bid_log_len = 0;
}

uint8_t AuctionState::rob_eligible_mask(Phase phase) const noexcept {
    if (phase != PHASE_ROB) return 0;
    uint8_t mask = 0;
    for (uint8_t i = rob_queue_pos; i < rob_queue_len; ++i) {
        mask |= static_cast<uint8_t>(1u << rob_queue[i]);
    }
    return mask;
}

AuctionOutcome apply_auction_action(
    AuctionState& st,
    Phase current_phase,
    int8_t seat,
    const ActionRec& act,
    int8_t& out_final_landlord) {
    out_final_landlord = SEAT_NONE;

    if (current_phase == PHASE_CALL) {
        if (act.kind != ACT_NO_CALL && act.kind != ACT_CALL) {
            throw std::invalid_argument("Expected NO_CALL or CALL during PHASE_CALL");
        }
        if (st.bid_log_len < 4) {
            st.bid_log[st.bid_log_len++] = BidEntry{
                static_cast<uint8_t>(seat),
                static_cast<uint8_t>(act.kind == ACT_CALL ? 1 : 0)
            };
        }
        st.call_asked += 1;

        if (act.kind == ACT_NO_CALL) {
            st.declined_call[seat] = true;
            if (st.call_asked == 3) {
                return AuctionOutcome::REDEAL;
            }
            st.current_seat = static_cast<int8_t>((seat + 1) % 3);
            return AuctionOutcome::CONTINUE_CALL;
        }

        // One turn per eligible seat in play order, with the caller last.
        st.caller = seat;
        st.temp_landlord = seat;
        st.rob_queue_len = 0;
        st.rob_queue_pos = 0;
        for (int step = 1; step <= 3; ++step) {
            int8_t nxt = static_cast<int8_t>((seat + step) % 3);
            if (!st.declined_call[nxt]) {
                st.rob_queue[st.rob_queue_len++] = nxt;
            }
        }
    } else if (current_phase == PHASE_ROB) {
        if (act.kind != ACT_NO_ROB && act.kind != ACT_ROB) {
            throw std::invalid_argument("Expected NO_ROB or ROB during PHASE_ROB");
        }
        if (st.bid_log_len < 4) {
            st.bid_log[st.bid_log_len++] = BidEntry{
                static_cast<uint8_t>(seat),
                static_cast<uint8_t>(act.kind == ACT_ROB ? 3 : 2)
            };
        }

        if (act.kind == ACT_ROB) {
            st.temp_landlord = seat;
            st.robs += 1;
        }
        ++st.rob_queue_pos;
    } else {
        throw std::invalid_argument("apply_auction_action called outside CALL/ROB phase");
    }

    if (st.rob_queue_pos < st.rob_queue_len) {
        const int8_t next = st.rob_queue[st.rob_queue_pos];
        // A caller who still holds the lead cannot rob themselves.
        if (next != st.caller || st.robs > 0) {
            st.current_seat = next;
            return AuctionOutcome::CONTINUE_ROB;
        }
    }

    out_final_landlord = st.temp_landlord;
    st.temp_landlord = SEAT_NONE;
    st.current_seat = SEAT_NONE;
    return AuctionOutcome::TO_DOUBLE;
}

}  // namespace ddz
