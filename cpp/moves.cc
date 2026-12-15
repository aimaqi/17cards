#include "ddz_core.h"

#include <algorithm>

namespace ddz {

namespace {

int highest_triple(const Hand& counts) noexcept {
    for (int r = RANK_2; r >= 0; --r) {
        if (counts[r] == 3) return r;
    }
    return -1;
}

// kwai/DouZero 718a5c9 detects the previous move from its card multiset.
// The generator accepts repeated single wings, but the detector and selector
// treat an attached triple differently from an explicit classic declaration.
void fixed_plane_target(const Hand& counts, int& kind, int& run, int& min_main) {
    const int high = highest_triple(counts);
    const int triples = static_cast<int>(std::count(counts.begin(), counts.end(), 3));
    min_main = high + 1;
    if (run == 3 && triples == 4) {
        if (high <= MAX_CHAIN_RANK && high >= 3 && counts[high-1] == 3 &&
            counts[high-2] == 3 && counts[high-3] == 3) {
            kind = ACT_TRIPLE_CHAIN;
            run = 4;
        }
    } else if (triples != run || std::find(counts.begin(), counts.end(), 4) != counts.end()) {
        // The reference detector returns TYPE_15_WRONG for these generated
        // multisets. Only pass, bombs and rocket are then offered.
        kind = ACT_KIND_COUNT;
    }
}

// Recursively enumerate k distinct ranks from `avail` starting at `pos`
void emit_distinct_wings(
    const std::vector<int>& avail,
    int pos,
    int need,
    uint8_t wing_mult,
    ActionRec& cur,
    std::vector<ActionRec>& out) {
    if (need == 0) {
        out.push_back(cur);
        return;
    }
    const int n_avail = static_cast<int>(avail.size());
    for (int i = pos; i <= n_avail - need; ++i) {
        int r = avail[i];
        cur.counts[r] = wing_mult;
        emit_distinct_wings(avail, i + 1, need - 1, wing_mult, cur, out);
        cur.counts[r] = 0;
    }
}

// Optional multiset single wings (only if allow_dup_airplane_single_wings == true)
void emit_multiset_wings(
    const Hand& hand,
    const std::vector<int>& avail,
    int pos,
    int need,
    ActionRec& cur,
    std::vector<ActionRec>& out) {
    if (need == 0) {
        out.push_back(cur);
        return;
    }
    const int n_avail = static_cast<int>(avail.size());
    for (int i = pos; i < n_avail; ++i) {
        int r = avail[i];
        int max_take = std::min<int>(need, hand[r]);
        for (int take = 1; take <= max_take; ++take) {
            cur.counts[r] = static_cast<uint8_t>(take);
            emit_multiset_wings(hand, avail, i + 1, need - take, cur, out);
        }
        cur.counts[r] = 0;
    }
}

}  // namespace

bool action_beats(const ActionRec& cand, const ActionRec& table) noexcept {
    if (cand.kind == ACT_PASS) return false;
    if (cand.kind > ACT_ROCKET) return false;
    if (table.kind == ACT_PASS) return true;
    if (table.kind == ACT_ROCKET) return false;
    if (cand.kind == ACT_ROCKET) return true;
    if (cand.kind == ACT_BOMB) {
        return table.kind != ACT_BOMB || cand.main > table.main;
    }
    return cand.kind == table.kind && cand.run == table.run && cand.main > table.main;
}

std::vector<ActionRec> generate_legal_play_moves(
    const Hand& hand,
    const ActionRec& table_action,
    bool table_empty,
    const RuleConfig& cfg) {
    std::vector<ActionRec> out;
    out.reserve(64);

    const int total_cards = hand_count(hand);

    if (!table_empty) {
        out.push_back(make_simple_action(ACT_PASS));
        if (table_action.kind == ACT_ROCKET) {
            // Nothing beats a rocket
            return out;
        }
    }

    // Rocket (always legal when holding SJ + BJ and table is not rocket)
    if (hand[RANK_SJ] >= 1 && hand[RANK_BJ] >= 1) {
        ActionRec a{};
        a.counts[RANK_SJ] = 1;
        a.counts[RANK_BJ] = 1;
        a.kind = ACT_ROCKET;
        a.main = RANK_BJ;
        a.run = 0;
        a.n = 2;
        out.push_back(a);
    }

    // Bare Bombs (beat any non-bomb/non-rocket, or smaller bomb)
    {
        int min_bomb_rank = (!table_empty && table_action.kind == ACT_BOMB)
                                ? (static_cast<int>(table_action.main) + 1)
                                : 0;
        for (int r = min_bomb_rank; r <= RANK_2; ++r) {
            if (hand[r] == 4) {
                ActionRec a{};
                a.counts[r] = 4;
                a.kind = ACT_BOMB;
                a.main = static_cast<uint8_t>(r);
                a.run = 0;
                a.n = 4;
                out.push_back(a);
            }
        }
    }

    // If table is a BOMB, only higher bombs or rocket can beat it
    if (!table_empty && table_action.kind == ACT_BOMB) {
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return out;
    }

    const bool want_all = table_empty;
    int target_kind = table_empty ? static_cast<int>(ACT_PASS) : table_action.kind;
    int min_main = table_empty ? 0 : (static_cast<int>(table_action.main) + 1);
    int target_run = table_empty ? 0 : static_cast<int>(table_action.run);
    const bool fixed_plane = cfg.rule_id == RULE_DZ_FIXED_V1 &&
                             target_kind == ACT_AIRPLANE_SINGLE && target_run >= 3;
    if (fixed_plane) {
        fixed_plane_target(table_action.counts, target_kind, target_run, min_main);
    }

    // 1. SINGLE
    if (want_all || target_kind == ACT_SINGLE) {
        for (int r = min_main; r < NUM_RANKS; ++r) {
            if (hand[r] >= 1) {
                ActionRec a{};
                a.counts[r] = 1;
                a.kind = ACT_SINGLE;
                a.main = static_cast<uint8_t>(r);
                a.run = 0;
                a.n = 1;
                out.push_back(a);
            }
        }
    }

    // 2. PAIR
    if (want_all || target_kind == ACT_PAIR) {
        for (int r = min_main; r <= RANK_2; ++r) {
            if (hand[r] >= 2) {
                ActionRec a{};
                a.counts[r] = 2;
                a.kind = ACT_PAIR;
                a.main = static_cast<uint8_t>(r);
                a.run = 0;
                a.n = 2;
                out.push_back(a);
            }
        }
    }

    // 3. TRIPLE
    if (want_all || target_kind == ACT_TRIPLE) {
        for (int r = min_main; r <= RANK_2; ++r) {
            if (hand[r] >= 3) {
                ActionRec a{};
                a.counts[r] = 3;
                a.kind = ACT_TRIPLE;
                a.main = static_cast<uint8_t>(r);
                a.run = 0;
                a.n = 3;
                out.push_back(a);
            }
        }
    }

    // 4. TRIPLE_SINGLE
    if ((want_all || target_kind == ACT_TRIPLE_SINGLE) && total_cards >= 4) {
        for (int r = min_main; r <= RANK_2; ++r) {
            if (hand[r] < 3) continue;
            for (int w = 0; w < NUM_RANKS; ++w) {
                if (w == r || hand[w] < 1) continue;
                ActionRec a{};
                a.counts[r] = 3;
                a.counts[w] = 1;
                a.kind = ACT_TRIPLE_SINGLE;
                a.main = static_cast<uint8_t>(r);
                a.run = 0;
                a.n = 4;
                out.push_back(a);
            }
        }
    }

    // 5. TRIPLE_PAIR
    if ((want_all || target_kind == ACT_TRIPLE_PAIR) && total_cards >= 5) {
        for (int r = min_main; r <= RANK_2; ++r) {
            if (hand[r] < 3) continue;
            for (int w = 0; w <= RANK_2; ++w) {
                if (w == r || hand[w] < 2) continue;
                ActionRec a{};
                a.counts[r] = 3;
                a.counts[w] = 2;
                a.kind = ACT_TRIPLE_PAIR;
                a.main = static_cast<uint8_t>(r);
                a.run = 0;
                a.n = 5;
                out.push_back(a);
            }
        }
    }

    // 6. STRAIGHT (len >= 5, ranks 0..11)
    if ((want_all || target_kind == ACT_STRAIGHT) && total_cards >= 5) {
        int L_min = want_all ? 5 : target_run;
        int L_max = want_all ? std::min(12, total_cards) : target_run;
        for (int L = L_min; L <= L_max; ++L) {
            int s_min = std::max(0, min_main - L + 1);
            int s_max = MAX_CHAIN_RANK - L + 1;
            for (int s = s_min; s <= s_max; ++s) {
                bool ok = true;
                for (int r = s; r < s + L; ++r) {
                    if (hand[r] < 1) { ok = false; break; }
                }
                if (!ok) continue;
                ActionRec a{};
                for (int r = s; r < s + L; ++r) a.counts[r] = 1;
                a.kind = ACT_STRAIGHT;
                a.main = static_cast<uint8_t>(s + L - 1);
                a.run = static_cast<uint8_t>(L);
                a.n = static_cast<uint8_t>(L);
                out.push_back(a);
            }
        }
    }

    // 7. PAIR_CHAIN (len >= 3, ranks 0..11)
    if ((want_all || target_kind == ACT_PAIR_CHAIN) && total_cards >= 6) {
        int L_min = want_all ? 3 : target_run;
        int L_max = want_all ? std::min(12, total_cards / 2) : target_run;
        for (int L = L_min; L <= L_max; ++L) {
            int s_min = std::max(0, min_main - L + 1);
            int s_max = MAX_CHAIN_RANK - L + 1;
            for (int s = s_min; s <= s_max; ++s) {
                bool ok = true;
                for (int r = s; r < s + L; ++r) {
                    if (hand[r] < 2) { ok = false; break; }
                }
                if (!ok) continue;
                ActionRec a{};
                for (int r = s; r < s + L; ++r) a.counts[r] = 2;
                a.kind = ACT_PAIR_CHAIN;
                a.main = static_cast<uint8_t>(s + L - 1);
                a.run = static_cast<uint8_t>(L);
                a.n = static_cast<uint8_t>(2 * L);
                out.push_back(a);
            }
        }
    }

    // 8. TRIPLE_CHAIN (len >= 2, ranks 0..11)
    if ((want_all || target_kind == ACT_TRIPLE_CHAIN) && total_cards >= 6) {
        int L_min = want_all ? 2 : target_run;
        int L_max = want_all ? std::min(12, total_cards / 3) : target_run;
        for (int L = L_min; L <= L_max; ++L) {
            int s_min = std::max(0, min_main - L + 1);
            int s_max = MAX_CHAIN_RANK - L + 1;
            for (int s = s_min; s <= s_max; ++s) {
                bool ok = true;
                for (int r = s; r < s + L; ++r) {
                    if (hand[r] < 3) { ok = false; break; }
                }
                if (!ok) continue;
                ActionRec a{};
                for (int r = s; r < s + L; ++r) a.counts[r] = 3;
                a.kind = ACT_TRIPLE_CHAIN;
                a.main = static_cast<uint8_t>(s + L - 1);
                a.run = static_cast<uint8_t>(L);
                a.n = static_cast<uint8_t>(3 * L);
                out.push_back(a);
            }
        }
    }

    // 9. AIRPLANE_SINGLE (len >= 2, ranks 0..11, + L cards outside the backbone)
    if ((want_all || target_kind == ACT_AIRPLANE_SINGLE) && total_cards >= 8) {
        const auto first_plane = out.size();
        int L_min = want_all ? 2 : target_run;
        int L_max = want_all ? std::min(12, total_cards / 4) : target_run;
        std::vector<int> avail;
        avail.reserve(NUM_RANKS);
        for (int L = L_min; L <= L_max; ++L) {
            int s_min = fixed_plane ? 0 : std::max(0, min_main - L + 1);
            int s_max = MAX_CHAIN_RANK - L + 1;
            for (int s = s_min; s <= s_max; ++s) {
                bool ok = true;
                for (int r = s; r < s + L; ++r) {
                    if (hand[r] < 3) { ok = false; break; }
                }
                if (!ok) continue;
                avail.clear();
                for (int r = 0; r < NUM_RANKS; ++r) {
                    if (r >= s && r < s + L) continue;
                    if (hand[r] >= 1) avail.push_back(r);
                }
                ActionRec cur{};
                for (int r = s; r < s + L; ++r) cur.counts[r] = 3;
                cur.kind = ACT_AIRPLANE_SINGLE;
                cur.main = static_cast<uint8_t>(s + L - 1);
                cur.run = static_cast<uint8_t>(L);
                cur.n = static_cast<uint8_t>(4 * L);
                if (!cfg.allow_dup_airplane_single_wings) {
                    if (static_cast<int>(avail.size()) >= L) {
                        emit_distinct_wings(avail, 0, L, 1, cur, out);
                    }
                } else {
                    emit_multiset_wings(hand, avail, 0, L, cur, out);
                }
            }
        }
        if (fixed_plane) {
            out.erase(std::remove_if(out.begin() + first_plane, out.end(), [min_main](const ActionRec& a) {
                return highest_triple(a.counts) < min_main;
            }), out.end());
        }
    }

    // 10. AIRPLANE_PAIR (len >= 2, ranks 0..11, + L distinct pair kickers outside backbone)
    if ((want_all || target_kind == ACT_AIRPLANE_PAIR) && total_cards >= 10) {
        int L_min = want_all ? 2 : target_run;
        int L_max = want_all ? std::min(12, total_cards / 5) : target_run;
        std::vector<int> avail;
        avail.reserve(13);
        for (int L = L_min; L <= L_max; ++L) {
            int s_min = std::max(0, min_main - L + 1);
            int s_max = MAX_CHAIN_RANK - L + 1;
            for (int s = s_min; s <= s_max; ++s) {
                bool ok = true;
                for (int r = s; r < s + L; ++r) {
                    if (hand[r] < 3) { ok = false; break; }
                }
                if (!ok) continue;
                avail.clear();
                for (int r = 0; r <= RANK_2; ++r) {
                    if (r >= s && r < s + L) continue;
                    if (hand[r] >= 2) avail.push_back(r);
                }
                if (static_cast<int>(avail.size()) < L) continue;
                ActionRec cur{};
                for (int r = s; r < s + L; ++r) cur.counts[r] = 3;
                cur.kind = ACT_AIRPLANE_PAIR;
                cur.main = static_cast<uint8_t>(s + L - 1);
                cur.run = static_cast<uint8_t>(L);
                cur.n = static_cast<uint8_t>(5 * L);
                emit_distinct_wings(avail, 0, L, 2, cur, out);
            }
        }
    }

    // 11. FOUR_TWO_SINGLE (4 of main + 2 singles outside main; allows same-rank pair or SJ+BJ)
    if ((want_all || target_kind == ACT_FOUR_TWO_SINGLE) && total_cards >= 6) {
        for (int r = min_main; r <= RANK_2; ++r) {
            if (hand[r] < 4) continue;
            // Same-rank pair as 2 singles
            for (int a = 0; a <= RANK_2; ++a) {
                if (a == r || hand[a] < 2) continue;
                ActionRec rec{};
                rec.counts[r] = 4;
                rec.counts[a] = 2;
                rec.kind = ACT_FOUR_TWO_SINGLE;
                rec.main = static_cast<uint8_t>(r);
                rec.run = 0;
                rec.n = 6;
                out.push_back(rec);
            }
            // Two distinct ranks as 2 singles (includes SJ + BJ)
            for (int a = 0; a < NUM_RANKS; ++a) {
                if (a == r || hand[a] < 1) continue;
                for (int b = a + 1; b < NUM_RANKS; ++b) {
                    if (b == r || hand[b] < 1) continue;
                    ActionRec rec{};
                    rec.counts[r] = 4;
                    rec.counts[a] = 1;
                    rec.counts[b] = 1;
                    rec.kind = ACT_FOUR_TWO_SINGLE;
                    rec.main = static_cast<uint8_t>(r);
                    rec.run = 0;
                    rec.n = 6;
                    out.push_back(rec);
                }
            }
        }
    }

    // 12. FOUR_TWO_PAIR (4 of main + 2 distinct pairs outside main)
    if ((want_all || target_kind == ACT_FOUR_TWO_PAIR) && total_cards >= 8) {
        for (int r = min_main; r <= RANK_2; ++r) {
            if (hand[r] < 4) continue;
            for (int a = 0; a <= RANK_2; ++a) {
                if (a == r || hand[a] < 2) continue;
                for (int b = a + 1; b <= RANK_2; ++b) {
                    if (b == r || hand[b] < 2) continue;
                    ActionRec rec{};
                    rec.counts[r] = 4;
                    rec.counts[a] = 2;
                    rec.counts[b] = 2;
                    rec.kind = ACT_FOUR_TWO_PAIR;
                    rec.main = static_cast<uint8_t>(r);
                    rec.run = 0;
                    rec.n = 8;
                    out.push_back(rec);
                }
            }
        }
    }

    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

}  // namespace ddz
