#include "ddz_core.h"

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

    m.def("action_beats", [](const py::object& cand, const py::object& table) {
        return action_beats(numpy_or_bytes_to_action(cand), numpy_or_bytes_to_action(table));
    });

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
}
