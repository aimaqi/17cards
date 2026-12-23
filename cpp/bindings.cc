#include "ddz_core.h"
#include "env_pool.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>

namespace py = pybind11;
using namespace ddz;

namespace {

py::array_t<uint8_t> action_to_numpy(const ActionRec& a) {
    py::array_t<uint8_t> arr(ACTION_REC_BYTES);
    action_to_bytes(a, arr.mutable_data());
    return arr;
}

ActionRec numpy_or_bytes_to_action(const py::object& obj) {
    if (py::isinstance<py::bytes>(obj)) {
        std::string s = obj.cast<std::string>();
        if (s.size() != ACTION_REC_BYTES) {
            throw std::invalid_argument("ActionRec bytes must have length 19");
        }
        return action_from_bytes(reinterpret_cast<const uint8_t*>(s.data()));
    }
    auto arr = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>::ensure(obj);
    if (!arr || arr.ndim() != 1 || arr.shape(0) != ACTION_REC_BYTES) {
        throw std::invalid_argument("ActionRec array must be uint8[19]");
    }
    return action_from_bytes(arr.data());
}

py::array_t<uint8_t> actions_to_matrix(const std::vector<ActionRec>& acts) {
    py::array_t<uint8_t> arr({static_cast<py::ssize_t>(acts.size()),
                              static_cast<py::ssize_t>(ACTION_REC_BYTES)});
    uint8_t* ptr = arr.mutable_data();
    for (size_t i = 0; i < acts.size(); ++i) {
        action_to_bytes(acts[i], ptr + i * ACTION_REC_BYTES);
    }
    return arr;
}

}  // namespace

PYBIND11_MODULE(_ddz_cpp, m) {
    m.doc() = "C++17 high-throughput Dou Dizhu core engine (SPEC v1.2)";

    m.attr("NUM_RANKS") = NUM_RANKS;
    m.attr("ACTION_REC_BYTES") = ACTION_REC_BYTES;
    m.attr("HIST_EVENT_BYTES") = HIST_EVENT_BYTES;
    m.attr("PUBLIC_BYTES") = PUBLIC_BYTES;
    m.attr("NUM_VALUE_BINS") = NUM_VALUE_BINS;

    m.def("value_support", []() {
        const auto& sup = value_support();
        py::array_t<int64_t> arr(NUM_VALUE_BINS);
        std::memcpy(arr.mutable_data(), sup.data(), NUM_VALUE_BINS * sizeof(int64_t));
        return arr;
    });

    m.def("score_to_bin", &score_to_bin);

    m.def("format_hand", [](const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& h) {
        if (h.ndim() != 1 || h.shape(0) != NUM_RANKS) {
            throw std::invalid_argument("hand must be uint8[15]");
        }
        Hand arr{};
        std::memcpy(arr.data(), h.data(), NUM_RANKS);
        return format_hand(arr);
    });

    m.def("format_action", [](const py::object& obj) {
        return format_action(numpy_or_bytes_to_action(obj));
    });

    m.def("action_beats", [](const py::object& cand, const py::object& table, const std::string& rule) {
        const auto c = numpy_or_bytes_to_action(cand);
        const auto t = numpy_or_bytes_to_action(table);
        const auto cfg = make_rule_config(rule);
        // DouZero compares card multisets. Four consecutive triples also
        // admit two single-wing declarations in our action ABI, on either side.
        const bool ambiguous_table = t.kind == ACT_AIRPLANE_SINGLE && t.run >= 3;
        const bool ambiguous_reply = t.kind == ACT_TRIPLE_CHAIN && t.run == 4 &&
                                     c.kind == ACT_AIRPLANE_SINGLE && c.run == 3;
        if (cfg.rule_id == RULE_DZ_FIXED_V1 && (ambiguous_table || ambiguous_reply)) {
            if (c.kind == ACT_PASS || c.kind > ACT_ROCKET) return false;
            const auto moves = generate_legal_play_moves(c.counts, t, false, cfg);
            for (const auto& move : moves) {
                if (move.counts == c.counts) return true;
            }
            return false;
        }
        return action_beats(c, t);
    }, py::arg("cand"), py::arg("table"), py::arg("rule_id") = "classic_rob_v1");

    m.def("generate_legal_play_moves",
          [](const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& hand_arr,
             const py::object& table_obj,
             bool table_empty,
             const std::string& rule_name) {
              if (hand_arr.ndim() != 1 || hand_arr.shape(0) != NUM_RANKS) {
                  throw std::invalid_argument("hand must be uint8[15]");
              }
              Hand h{};
              std::memcpy(h.data(), hand_arr.data(), NUM_RANKS);
              ActionRec tbl = table_empty ? make_simple_action(ACT_PASS)
                                          : numpy_or_bytes_to_action(table_obj);
              RuleConfig cfg = make_rule_config(rule_name);
              auto acts = generate_legal_play_moves(h, tbl, table_empty, cfg);
              return actions_to_matrix(acts);
          });

    m.def("compute_belief_targets_batch",
          [](const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& cards,
             const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& pub,
             const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& priv) {
              if (cards.ndim() != 3 || cards.shape(1) != CARDS_PLANES || cards.shape(2) != NUM_RANKS) {
                  throw std::invalid_argument("cards must be uint8[B,7,15]");
              }
              py::ssize_t B = cards.shape(0);
              if (pub.ndim() != 2 || pub.shape(0) != B || pub.shape(1) != PUBLIC_BYTES) {
                  throw std::invalid_argument("public must be uint8[B,109]");
              }
              if (priv.ndim() != 3 || priv.shape(0) != B || priv.shape(1) != 3 || priv.shape(2) != NUM_RANKS) {
                  throw std::invalid_argument("private must be uint8[B,3,15]");
              }
              py::array_t<uint8_t> out({B, static_cast<py::ssize_t>(NUM_RANKS), static_cast<py::ssize_t>(3)});
              const uint8_t* c_ptr = cards.data();
              const uint8_t* p_ptr = pub.data();
              const uint8_t* pr_ptr = priv.data();
              uint8_t* o_ptr = out.mutable_data();
              for (py::ssize_t i = 0; i < B; ++i) {
                  Table::compute_belief_targets(
                      c_ptr + i * CARDS_PLANES * NUM_RANKS,
                      p_ptr + i * PUBLIC_BYTES,
                      pr_ptr + i * 3 * NUM_RANKS,
                      o_ptr + i * NUM_RANKS * 3);
              }
              return out;
          });

    py::class_<StepOutput>(m, "StepOutput")
        .def_readonly("done", &StepOutput::done)
        .def_readonly("reward", &StepOutput::reward)
        .def_readonly("redealt", &StepOutput::redealt)
        .def_readonly("liveness_fault", &StepOutput::liveness_fault)
        .def_readonly("spring", &StepOutput::spring);

    py::class_<Table>(m, "Table")
        .def(py::init<>())
        .def("reset", &Table::reset, py::arg("seed"), py::arg("rule_id"))
        .def("reset_with_deal",
             [](Table& self,
                uint64_t seed,
                const std::string& rule_id,
                const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& hands_arr,
                const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& bottom_arr,
                int landlord,
                int first_caller) {
                 if (hands_arr.ndim() != 2 || hands_arr.shape(0) != 3 || hands_arr.shape(1) != NUM_RANKS) {
                     throw std::invalid_argument("hands must be uint8[3,15]");
                 }
                 if (bottom_arr.ndim() != 1 || bottom_arr.shape(0) != NUM_RANKS) {
                     throw std::invalid_argument("bottom must be uint8[15]");
                 }
                 Deal d{};
                 for (int s = 0; s < 3; ++s) {
                     std::memcpy(d.hands[s].data(), hands_arr.data() + s * NUM_RANKS, NUM_RANKS);
                 }
                 std::memcpy(d.bottom.data(), bottom_arr.data(), NUM_RANKS);
                 d.landlord = static_cast<int8_t>(landlord);
                 d.first_caller = static_cast<int8_t>(first_caller);
                 self.reset_with_deal(seed, rule_id, d);
             },
             py::arg("seed"), py::arg("rule_id"), py::arg("hands"),
             py::arg("bottom"), py::arg("landlord") = -1, py::arg("first_caller") = -1)
        .def("pending", &Table::pending)
        .def("legal", [](const Table& self, int seat) {
            return actions_to_matrix(self.legal(seat));
        })
        .def("step", [](Table& self, const py::dict& choices) {
            std::vector<std::pair<int, ActionRec>> vec;
            vec.reserve(choices.size());
            for (auto item : choices) {
                int s = item.first.cast<int>();
                ActionRec a = numpy_or_bytes_to_action(py::reinterpret_borrow<py::object>(item.second));
                vec.emplace_back(s, a);
            }
            return self.step(vec);
        })
        .def("encode_obs",
             [](const Table& self, int obs_seat, int hist_cap, bool full_history) {
                 int cap = full_history ? std::max(1, std::max(hist_cap, self.hist_length()))
                                        : std::max(1, hist_cap);
                 py::array_t<uint8_t> cards({CARDS_PLANES, NUM_RANKS});
                 py::array_t<uint8_t> pub({PUBLIC_BYTES});
                 py::array_t<uint8_t> hist({cap, HIST_EVENT_BYTES});
                 py::array_t<bool> mask({cap});
                 self.encode_obs(
                     obs_seat,
                     cards.mutable_data(),
                     pub.mutable_data(),
                     hist.mutable_data(),
                     reinterpret_cast<uint8_t*>(mask.mutable_data()),
                     cap,
                     full_history);
                 return py::make_tuple(cards, pub, hist, mask);
             },
             py::arg("obs_seat"), py::arg("hist_cap") = 16, py::arg("full_history") = true)
        .def("encode_private", [](const Table& self, int obs_seat) {
            py::array_t<uint8_t> priv({3, NUM_RANKS});
            self.encode_private(obs_seat, priv.mutable_data());
            return priv;
        })
        .def("phase", [](const Table& self) { return static_cast<int>(self.phase()); })
        .def("rule_id", [](const Table& self) { return rule_id_to_string(self.rule_id()); })
        .def("landlord", &Table::landlord)
        .def("current_seat", &Table::current_seat)
        .def("table_owner", &Table::table_owner)
        .def("table_action", [](const Table& self) { return action_to_numpy(self.table_action()); })
        .def("bottom_revealed", &Table::bottom_revealed)
        .def("public_bottom", [](const Table& self) {
            auto b = self.public_bottom();
            py::array_t<uint8_t> arr(NUM_RANKS);
            std::memcpy(arr.mutable_data(), b.data(), NUM_RANKS);
            return arr;
        })
        .def("hand_of", [](const Table& self, int seat) {
            auto h = self.hand_of(seat);
            py::array_t<uint8_t> arr(NUM_RANKS);
            std::memcpy(arr.mutable_data(), h.data(), NUM_RANKS);
            return arr;
        })
        .def("played_of", [](const Table& self, int seat) {
            auto p = self.played_of(seat);
            py::array_t<uint8_t> arr(NUM_RANKS);
            std::memcpy(arr.mutable_data(), p.data(), NUM_RANKS);
            return arr;
        })
        .def("hand_size", &Table::hand_size)
        .def("robs", &Table::robs)
        .def("bombs", &Table::bombs)
        .def("rockets", &Table::rockets)
        .def("redeal_count", &Table::redeal_count)
        .def("liveness_fault", &Table::liveness_fault)
        .def("hist_length", &Table::hist_length)
        .def("double_states", &Table::double_states)
        .def("double_mults", &Table::double_mults)
        .def("last_reward", &Table::last_reward);

    // ============================================================
    // Multithreaded C++17 EnvPool bindings (SPEC v1.2 Section 4.1)
    // ============================================================
    py::class_<EpisodeSpec>(m, "EpisodeSpec")
        .def(py::init<>())
        .def(py::init([](int64_t episode_id, uint64_t seed, const std::string& rule_id,
                         std::array<int32_t, 3> seat_policy) {
                 EpisodeSpec s{};
                 s.episode_id = episode_id;
                 s.seed = seed;
                 s.rule_id = rule_id;
                 s.seat_policy = seat_policy;
                 return s;
             }),
             py::arg("episode_id"), py::arg("seed"), py::arg("rule_id"),
             py::arg("seat_policy") = std::array<int32_t, 3>{0, 0, 0})
        .def_readwrite("episode_id", &EpisodeSpec::episode_id)
        .def_readwrite("seed", &EpisodeSpec::seed)
        .def_readwrite("rule_id", &EpisodeSpec::rule_id)
        .def_readwrite("seat_policy", &EpisodeSpec::seat_policy);

    py::class_<EnvPool>(m, "EnvPool")
        .def(py::init<int, int, bool>(),
             py::arg("num_threads") = 12,
             py::arg("envs_per_thread") = 32,
             py::arg("pin_cores") = true)
        .def("reset_generation", &EnvPool::reset_generation,
             py::arg("plan"), py::arg("incremental") = false, py::arg("defer_forced") = false,
             py::call_guard<py::gil_scoped_release>())
        .def("reset_prefixes", &EnvPool::reset_prefixes,
             py::arg("plan"), py::arg("prefixes"), py::call_guard<py::gil_scoped_release>())
        .def("is_done", &EnvPool::is_done)
        .def("active_count", &EnvPool::active_count)
        .def("completed_count", &EnvPool::completed_count)
        .def("total_planned", &EnvPool::total_planned)
        .def("gather_batches",
             [](EnvPool& self, bool full_history, int hist_cap) {
                 std::vector<PolicyBatch> batches;
                 {
                     py::gil_scoped_release rel;
                     batches = self.gather_batches(full_history, hist_cap);
                 }
                 py::list result;
                 for (auto& b : batches) {
                     py::ssize_t B = b.num_states;
                     py::ssize_t H = b.hist_len;
                     py::ssize_t A = b.total_actions;

                     py::array_t<int32_t> slot_ids({B});
                     py::array_t<int32_t> seats({B});
                     py::array_t<uint8_t> cards({B, static_cast<py::ssize_t>(CARDS_PLANES),
                                                 static_cast<py::ssize_t>(NUM_RANKS)});
                     py::array_t<uint8_t> pub({B, static_cast<py::ssize_t>(PUBLIC_BYTES)});
                     py::array_t<uint8_t> hist({B, H, static_cast<py::ssize_t>(HIST_EVENT_BYTES)});
                     py::array_t<bool> mask({B, H});
                     py::array_t<uint8_t> legal_rec({A, static_cast<py::ssize_t>(ACTION_REC_BYTES)});
                     py::array_t<int32_t> offsets({B + 1});

                     std::memcpy(slot_ids.mutable_data(), b.slot_ids.data(), b.slot_ids.size() * sizeof(int32_t));
                     std::memcpy(seats.mutable_data(), b.seats.data(), b.seats.size() * sizeof(int32_t));
                     std::memcpy(cards.mutable_data(), b.cards.data(), b.cards.size());
                     std::memcpy(pub.mutable_data(), b.pub.data(), b.pub.size());
                     std::memcpy(hist.mutable_data(), b.hist.data(), b.hist.size());
                     std::memcpy(mask.mutable_data(), b.mask.data(), b.mask.size());
                     std::memcpy(legal_rec.mutable_data(), b.legal_rec.data(), b.legal_rec.size());
                     std::memcpy(offsets.mutable_data(), b.offsets.data(), b.offsets.size() * sizeof(int32_t));

                     py::dict d;
                     d["policy_id"] = b.policy_id;
                     d["slot_ids"] = slot_ids;
                     d["seats"] = seats;
                     if (!b.hist_start.empty()) {
                         py::array_t<int32_t> starts({B});
                         std::memcpy(starts.mutable_data(), b.hist_start.data(), b.hist_start.size() * sizeof(int32_t));
                         d["hist_start"] = starts;
                     }
                     d["cards"] = cards;
                     d["public"] = pub;
                     d["hist"] = hist;
                     d["mask"] = mask;
                     d["legal_rec"] = legal_rec;
                     d["offsets"] = offsets;
                     result.append(std::move(d));
                 }
                 return result;
             },
             py::arg("full_history") = true, py::arg("hist_cap") = 16)
        .def("step_batches",
             [](EnvPool& self,
                const py::array_t<int32_t, py::array::c_style | py::array::forcecast>& slot_ids,
                const py::array_t<int32_t, py::array::c_style | py::array::forcecast>& seats,
                const py::array_t<int32_t, py::array::c_style | py::array::forcecast>& picks,
                const py::array_t<float, py::array::c_style | py::array::forcecast>& logps) {
                 std::vector<int32_t> v_slot(slot_ids.data(), slot_ids.data() + slot_ids.size());
                 std::vector<int32_t> v_seat(seats.data(), seats.data() + seats.size());
                 std::vector<int32_t> v_pick(picks.data(), picks.data() + picks.size());
                 std::vector<float> v_lp(logps.data(), logps.data() + logps.size());
                 py::gil_scoped_release rel;
                 self.step_batches(v_slot, v_seat, v_pick, v_lp);
             })
        .def("episode_results", [](const EnvPool& self, bool faults_only, bool include_actions) {
            py::list rows;
            for (const auto& ep : self.completed()) {
                if (faults_only && !ep.liveness_fault) continue;
                py::dict row;
                row["episode_id"] = ep.spec.episode_id;
                row["seed"] = ep.spec.seed;
                row["rule_id"] = ep.spec.rule_id;
                row["seat_policy"] = ep.spec.seat_policy;
                row["reward"] = ep.final_reward;
                row["landlord"] = ep.landlord;
                row["redeals"] = ep.redeal_count;
                row["liveness_fault"] = ep.liveness_fault;
                row["spring"] = ep.spring;
                row["bombs"] = ep.bombs;
                row["rockets"] = ep.rockets;
                row["robs"] = ep.robs;
                if (!include_actions) {
                    rows.append(row);
                    continue;
                }
                // Legal indices in pending-seat order, including all redeals.
                std::vector<int32_t> picks;
                std::array<int, 3> calls{}, declines{};
                for (const auto& step : ep.steps) {
                    for (uint8_t k = 0; k < step.num_choices; ++k) {
                        picks.push_back(step.picks[k]);
                        const auto kind = step.actions[k].kind;
                        if (kind == ACT_CALL || kind == ACT_NO_CALL) ++calls[step.seats[k]];
                        if (kind == ACT_NO_CALL) ++declines[step.seats[k]];
                    }
                }
                row["picks"] = picks;
                row["calls"] = calls;
                row["declines"] = declines;
                rows.append(row);
            }
            return rows;
        }, py::arg("faults_only") = false, py::arg("include_actions") = true)
        .def("build_train_batch",
             [](EnvPool& self, bool full_history, int hist_cap, bool redeal_zero_bootstrap) {
                 TrainBatchData tb;
                 {
                     py::gil_scoped_release rel;
                     tb = self.build_train_batch(full_history, hist_cap, redeal_zero_bootstrap);
                 }
                 py::ssize_t N = tb.num_rows;
                 py::ssize_t H = tb.hist_len;
                 py::ssize_t A = tb.total_actions;

                 py::array_t<uint8_t> cards({N, static_cast<py::ssize_t>(CARDS_PLANES),
                                             static_cast<py::ssize_t>(NUM_RANKS)});
                 py::array_t<uint8_t> pub({N, static_cast<py::ssize_t>(PUBLIC_BYTES)});
                 py::array_t<uint8_t> hist({N, H, static_cast<py::ssize_t>(HIST_EVENT_BYTES)});
                 py::array_t<bool> mask({N, H});
                 py::array_t<uint8_t> priv({N, static_cast<py::ssize_t>(3),
                                            static_cast<py::ssize_t>(NUM_RANKS)});
                 py::array_t<uint8_t> bt({N, static_cast<py::ssize_t>(NUM_RANKS),
                                          static_cast<py::ssize_t>(3)});
                 py::array_t<uint8_t> legal_rec({A, static_cast<py::ssize_t>(ACTION_REC_BYTES)});
                 py::array_t<int32_t> offsets({N + 1});
                 py::array_t<int32_t> picks({N});
                 py::array_t<float> old_logp({N});
                 py::array_t<int64_t> targets({N});
                 py::array_t<uint8_t> seats({N});
                 py::array_t<int64_t> episode_ids({N});
                 py::array_t<uint32_t> redeal_idxs({N});

                 if (N > 0) {
                     std::memcpy(cards.mutable_data(), tb.cards.data(), tb.cards.size());
                     std::memcpy(pub.mutable_data(), tb.pub.data(), tb.pub.size());
                     std::memcpy(hist.mutable_data(), tb.hist.data(), tb.hist.size());
                     std::memcpy(mask.mutable_data(), tb.mask.data(), tb.mask.size());
                     std::memcpy(priv.mutable_data(), tb.priv.data(), tb.priv.size());
                     std::memcpy(bt.mutable_data(), tb.belief_targets.data(), tb.belief_targets.size());
                     std::memcpy(picks.mutable_data(), tb.picks.data(), tb.picks.size() * sizeof(int32_t));
                     std::memcpy(old_logp.mutable_data(), tb.old_logp.data(), tb.old_logp.size() * sizeof(float));
                     std::memcpy(targets.mutable_data(), tb.targets.data(), tb.targets.size() * sizeof(int64_t));
                     std::memcpy(seats.mutable_data(), tb.seats.data(), tb.seats.size() * sizeof(uint8_t));
                     std::memcpy(episode_ids.mutable_data(), tb.episode_ids.data(), tb.episode_ids.size() * sizeof(int64_t));
                     std::memcpy(redeal_idxs.mutable_data(), tb.redeal_idxs.data(), tb.redeal_idxs.size() * sizeof(uint32_t));
                 }
                 if (A > 0) {
                     std::memcpy(legal_rec.mutable_data(), tb.legal_rec.data(), tb.legal_rec.size());
                 }
                 std::memcpy(offsets.mutable_data(), tb.offsets.data(), tb.offsets.size() * sizeof(int32_t));

                 py::dict d;
                 d["cards"] = cards;
                 d["public"] = pub;
                 d["hist"] = hist;
                 d["mask"] = mask;
                 d["private"] = priv;
                 d["belief_targets"] = bt;
                 d["legal_rec"] = legal_rec;
                 d["offsets"] = offsets;
                 d["picks"] = picks;
                 d["old_logp"] = old_logp;
                 d["targets"] = targets;
                 d["seats"] = seats;
                 d["episode_ids"] = episode_ids;
                 d["redeal_idxs"] = redeal_idxs;
                 d["num_episodes"] = tb.num_episodes;
                 d["num_liveness_faults"] = tb.num_liveness_faults;
                 d["total_redeals"] = tb.total_redeals;
                 d["total_decisions_all_seats"] = tb.total_decisions_all_seats;
                 d["total_springs"] = tb.total_springs;
                 d["total_bombs"] = tb.total_bombs;
                 d["total_rockets"] = tb.total_rockets;
                 return d;
             },
             py::arg("full_history") = true,
             py::arg("hist_cap") = 16,
             py::arg("redeal_zero_bootstrap") = true);
}
