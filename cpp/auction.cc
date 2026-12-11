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
    rob_queue = {SEAT_NONE, SEAT_NONE};
    rob_queue_len = 0;
    rob_queue_pos = 0;
    in_rerob = false;
    anyone_robbed = false;
    bid_log = {};
    bid_log_len = 0;
}

uint8_t AuctionState::rob_eligible_mask(Phase phase) const noexcept {
    if (phase != PHASE_ROB) return 0;
    uint8_t mask = 0;
    if (in_rerob) {
        if (caller >= 0 && caller < 3) {
            mask |= static_cast<uint8_t>(1u << caller);
        }
        return mask;
    }
    for (uint8_t i = rob_queue_pos; i < rob_queue_len; ++i) {
        int8_t s = rob_queue[i];
        if (s >= 0 && s < 3) {
            mask |= static_cast<uint8_t>(1u << s);
        }
    }
    // Caller retains conditional re-rob eligibility while ROB phase is active
    if (caller >= 0 && caller < 3 && (anyone_robbed || rob_queue_pos < rob_queue_len)) {
        mask |= static_cast<uint8_t>(1u << caller);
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

        // CALL: seat becomes first caller & temporary landlord
        st.caller = seat;
        st.temp_landlord = seat;
        st.rob_queue_len = 0;
        st.rob_queue_pos = 0;
        for (int step = 1; step <= 2; ++step) {
            int8_t nxt = static_cast<int8_t>((seat + step) % 3);
            if (!st.declined_call[nxt]) {
                st.rob_queue[st.rob_queue_len++] = nxt;
            }
        }
        if (st.rob_queue_len == 0) {
            // Both other seats already declined call -> immediate landlord
            out_final_landlord = seat;
            st.temp_landlord = SEAT_NONE;
            st.current_seat = SEAT_NONE;
            return AuctionOutcome::TO_DOUBLE;
        }
        st.current_seat = st.rob_queue[0];
        return AuctionOutcome::CONTINUE_ROB;
    }

    if (current_phase == PHASE_ROB) {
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
            if (!st.in_rerob) {
                st.anyone_robbed = true;
            }
        }

        if (st.in_rerob) {
            // Re-rob completes auction
            out_final_landlord = st.temp_landlord;
            st.temp_landlord = SEAT_NONE;
            st.current_seat = SEAT_NONE;
            return AuctionOutcome::TO_DOUBLE;
        }

        st.rob_queue_pos += 1;
        if (st.rob_queue_pos < st.rob_queue_len) {
            st.current_seat = st.rob_queue[st.rob_queue_pos];
            return AuctionOutcome::CONTINUE_ROB;
        }

        // All non-caller candidates asked
        if (st.anyone_robbed) {
            st.in_rerob = true;
            st.current_seat = st.caller;
            return AuctionOutcome::CONTINUE_ROB;
        }

        // Nobody robbed -> caller becomes landlord directly
        out_final_landlord = st.caller;
        st.temp_landlord = SEAT_NONE;
        st.current_seat = SEAT_NONE;
        return AuctionOutcome::TO_DOUBLE;
    }

    throw std::invalid_argument("apply_auction_action called outside CALL/ROB phase");
}

}  // namespace ddz
