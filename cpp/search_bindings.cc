#include "ddz_search.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <chrono>
#include <cstring>

namespace py = pybind11;
using namespace ddz;

namespace {

std::vector<ActionRec> matrix_to_actions(
    const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& mat) {
    if (mat.ndim() != 2 || mat.shape(1) != ACTION_REC_BYTES) {
        throw std::invalid_argument("candidates must be uint8[K, 19]");
    }
    py::ssize_t K = mat.shape(0);
    std::vector<ActionRec> out;
    out.reserve(static_cast<size_t>(K));
    const uint8_t* ptr = mat.data();
    for (py::ssize_t i = 0; i < K; ++i) {
        out.push_back(action_from_bytes(ptr + i * ACTION_REC_BYTES));
    }
    return out;
}

RootSnapshot build_root_from_arrays(
    int root_seat,
    const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& cards,
    const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& pub,
    const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& hist,
    const py::array_t<bool, py::array::c_style | py::array::forcecast>& mask) {
    if (cards.ndim() != 2 || cards.shape(0) != CARDS_PLANES || cards.shape(1) != NUM_RANKS) {
        throw std::invalid_argument("cards must be uint8[7, 15]");
    }
    if (pub.ndim() != 1 || pub.shape(0) != PUBLIC_BYTES) {
        throw std::invalid_argument("public must be uint8[109]");
    }
    if (hist.ndim() != 2 || hist.shape(1) != HIST_EVENT_BYTES) {
        throw std::invalid_argument("hist must be uint8[H, 20]");
    }
    if (mask.ndim() != 1 || mask.shape(0) != hist.shape(0)) {
        throw std::invalid_argument("mask must be bool[H]");
    }
    return root_snapshot_from_view(
        root_seat,
        cards.data(),
        pub.data(),
        hist.data(),
        reinterpret_cast<const uint8_t*>(mask.data()),
        static_cast<int>(hist.shape(0)));
}

}  // namespace

PYBIND11_MODULE(_ddz_search_cpp, m) {
    m.def("closing_moves",
          [](const py::array_t<uint8_t, py::array::c_style>& cards,
             const py::array_t<uint8_t, py::array::c_style>& pub,
             const py::array_t<uint8_t, py::array::c_style>& actions,
             const py::array_t<int64_t, py::array::c_style | py::array::forcecast>& offsets,
             bool allow_lower_bombs, bool recapture, int landlord_chain) {
              if (cards.ndim() != 3 || cards.shape(1) != CARDS_PLANES ||
                  cards.shape(2) != NUM_RANKS || pub.ndim() != 2 ||
                  pub.shape(0) != cards.shape(0) || pub.shape(1) != PUBLIC_BYTES ||
                  actions.ndim() != 2 || actions.shape(1) != ACTION_REC_BYTES ||
                  offsets.ndim() != 1 || offsets.shape(0) != cards.shape(0)+1)
                  throw std::invalid_argument("Invalid closing-move batch");
              py::array_t<uint8_t> result(actions.shape(0));
              {
                  py::gil_scoped_release release;
                  closing_moves(cards.data(), pub.data(), cards.shape(0), actions.data(),
                                actions.shape(0), offsets.data(), result.mutable_data(), allow_lower_bombs,
                                recapture, landlord_chain);
              }
              return result;
          }, py::arg("cards").noconvert(), py::arg("public").noconvert(),
          py::arg("actions").noconvert(), py::arg("offsets"), py::arg("allow_lower_bombs") = false,
          py::arg("recapture") = false, py::arg("landlord_chain") = 0);
    m.def("plan_hands",
          [](const py::array_t<uint8_t, py::array::c_style>& hands, int num_threads,
             const std::string& rule) {
              if (hands.ndim() != 2 || hands.shape(1) != NUM_RANKS)
                  throw std::invalid_argument("Expected hands[N, 15]");
              const RuleConfig cfg = make_rule_config(rule);
              py::array_t<uint16_t> out({hands.shape(0), py::ssize_t(HAND_PLAN_SIZE)});
              {
                  py::gil_scoped_release release;
                  plan_hands(hands.data(), static_cast<size_t>(hands.shape(0)),
                             out.mutable_data(), num_threads, cfg);
              }
              return out;
          }, py::arg("hands").noconvert(), py::arg("num_threads") = 1,
          py::arg("rule") = "classic_rob_v1");
    m.doc() = "C++17 Inference Search Engine: Belief DP, Alpha-Beta Endgame, Batched Rollout (SPEC v1.2)";

    m.def("steady_clock_ns", []() -> int64_t {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    });

    m.def("belief_sample_worlds",
          [](const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& cards,
             const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& pub,
             const py::array_t<float, py::array::c_style | py::array::forcecast>& beta,
             double tau_b,
             int num_worlds,
             uint64_t seed) {
              if (cards.ndim() != 2 || cards.shape(0) != CARDS_PLANES || cards.shape(1) != NUM_RANKS) {
                  throw std::invalid_argument("cards must be uint8[7,15]");
              }
              if (pub.ndim() != 1 || pub.shape(0) != PUBLIC_BYTES) {
                  throw std::invalid_argument("public must be uint8[109]");
              }
              if (beta.ndim() != 2 || beta.shape(0) != NUM_RANKS || beta.shape(1) != 3) {
                  throw std::invalid_argument("beta must be float32[15,3]");
              }
              BeliefSampleResult res;
              {
                  py::gil_scoped_release rel;
                  res = belief_sample_worlds(cards.data(), pub.data(), beta.data(), tau_b, num_worlds, seed);
              }
              py::array_t<uint8_t> worlds({static_cast<py::ssize_t>(res.num_worlds),
                                           static_cast<py::ssize_t>(3),
                                           static_cast<py::ssize_t>(NUM_RANKS)});
              if (!res.worlds.empty()) {
                  std::memcpy(worlds.mutable_data(), res.worlds.data(), res.worlds.size());
              }
              py::dict d;
              d["feasible"] = res.feasible;
              d["used_uniform_fallback"] = res.used_uniform_fallback;
              d["log_z"] = res.log_z;
              d["worlds"] = worlds;
              return d;
          },
          py::arg("cards"), py::arg("public"), py::arg("beta"),
          py::arg("tau_b") = 1.0, py::arg("num_worlds") = 8, py::arg("seed") = 1);

    m.def("belief_enumerate_worlds",
          [](const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& cards,
             const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& pub,
             const py::array_t<float, py::array::c_style | py::array::forcecast>& beta,
             double tau_b,
             int max_worlds) {
              BeliefEnumResult res;
              {
                  py::gil_scoped_release rel;
                  res = belief_enumerate_worlds(cards.data(), pub.data(), beta.data(), tau_b, max_worlds);
              }
              py::array_t<uint8_t> worlds({static_cast<py::ssize_t>(res.num_worlds),
                                           static_cast<py::ssize_t>(3),
                                           static_cast<py::ssize_t>(NUM_RANKS)});
              py::array_t<double> probs({static_cast<py::ssize_t>(res.num_worlds)});
              if (!res.worlds.empty()) {
                  std::memcpy(worlds.mutable_data(), res.worlds.data(), res.worlds.size());
                  std::memcpy(probs.mutable_data(), res.probs.data(), res.probs.size() * sizeof(double));
              }
              py::dict d;
              d["feasible"] = res.feasible;
              d["complete"] = res.complete;
              d["used_uniform_fallback"] = res.used_uniform_fallback;
              d["log_z"] = res.log_z;
              d["worlds"] = worlds;
              d["probs"] = probs;
              return d;
          },
          py::arg("cards"), py::arg("public"), py::arg("beta"),
          py::arg("tau_b") = 1.0, py::arg("max_worlds") = 64);

    m.def("belief_joint_nll",
          [](const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& cards,
             const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& pub,
             const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& priv,
             const py::array_t<float, py::array::c_style | py::array::forcecast>& beta,
             double tau_b) {
              return belief_joint_nll(cards.data(), pub.data(), priv.data(), beta.data(), tau_b);
          },
          py::arg("cards"), py::arg("public"), py::arg("private"),
          py::arg("beta"), py::arg("tau_b") = 1.0);

    m.def("solve_endgame_worlds",
          [](int root_seat,
             const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& cards,
             const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& pub,
             const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& hist,
             const py::array_t<bool, py::array::c_style | py::array::forcecast>& mask,
             const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& candidates,
             const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& worlds,
             int64_t deadline_steady_ns,
             int num_threads) {
              if (worlds.ndim() != 3 || worlds.shape(1) != 3 || worlds.shape(2) != NUM_RANKS) {
                  throw std::invalid_argument("worlds must be uint8[W, 3, 15]");
              }
              RootSnapshot snap = build_root_from_arrays(root_seat, cards, pub, hist, mask);
              auto cands = matrix_to_actions(candidates);
              int W = static_cast<int>(worlds.shape(0));
              EndgameBatchResult res;
              {
                  py::gil_scoped_release rel;
                  res = solve_endgame_worlds(snap, cands, worlds.data(), W, deadline_steady_ns, num_threads);
              }
              py::array_t<int64_t> scores({static_cast<py::ssize_t>(W),
                                           static_cast<py::ssize_t>(res.num_candidates)});
              if (!res.scores.empty()) {
                  std::memcpy(scores.mutable_data(), res.scores.data(), res.scores.size() * sizeof(int64_t));
              }
              py::dict d;
              d["completed"] = res.completed;
              d["worlds_completed"] = res.worlds_completed;
              d["total_nodes"] = res.total_nodes;
              d["scores"] = scores;
              return d;
          },
          py::arg("root_seat"), py::arg("cards"), py::arg("public"), py::arg("hist"), py::arg("mask"),
          py::arg("candidates"), py::arg("worlds"), py::arg("deadline_steady_ns"),
          py::arg("num_threads") = 8);

    py::class_<BatchedRollout>(m, "BatchedRollout")
        .def(py::init<int>(), py::arg("num_threads") = 8)
        .def("init",
             [](BatchedRollout& self,
                int root_seat,
                const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& cards,
                const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& pub,
                const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& hist,
                const py::array_t<bool, py::array::c_style | py::array::forcecast>& mask,
                const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& candidates,
                const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& worlds,
                uint64_t base_seed) {
                 if (worlds.ndim() != 3 || worlds.shape(1) != 3 || worlds.shape(2) != NUM_RANKS) {
                     throw std::invalid_argument("worlds must be uint8[W, 3, 15]");
                 }
                 RootSnapshot snap = build_root_from_arrays(root_seat, cards, pub, hist, mask);
                 auto cands = matrix_to_actions(candidates);
                 int W = static_cast<int>(worlds.shape(0));
                 py::gil_scoped_release rel;
                 self.init(snap, cands, worlds.data(), W, base_seed);
             })
        .def("all_done", &BatchedRollout::all_done)
        .def("active_count", &BatchedRollout::active_count)
        .def("gather",
             [](BatchedRollout& self, bool full_history, int hist_cap) {
                 RolloutGatherBatch b;
                 {
                     py::gil_scoped_release rel;
                     b = self.gather(full_history, hist_cap);
                 }
                 py::ssize_t B = b.num_active;
                 py::ssize_t H = b.hist_len;
                 py::ssize_t A = b.total_actions;

                 py::array_t<int32_t> traj_ids({B});
                 py::array_t<uint8_t> cards({B, static_cast<py::ssize_t>(CARDS_PLANES),
                                             static_cast<py::ssize_t>(NUM_RANKS)});
                 py::array_t<uint8_t> pub({B, static_cast<py::ssize_t>(PUBLIC_BYTES)});
                 py::array_t<uint8_t> hist({B, H, static_cast<py::ssize_t>(HIST_EVENT_BYTES)});
                 py::array_t<bool> mask({B, H});
                 py::array_t<uint8_t> legal_rec({A, static_cast<py::ssize_t>(ACTION_REC_BYTES)});
                 py::array_t<int32_t> offsets({B + 1});
                 py::array_t<uint64_t> step_seeds({B});

                 if (B > 0) {
                     std::memcpy(traj_ids.mutable_data(), b.traj_ids.data(), b.traj_ids.size() * sizeof(int32_t));
                     std::memcpy(cards.mutable_data(), b.cards.data(), b.cards.size());
                     std::memcpy(pub.mutable_data(), b.pub.data(), b.pub.size());
                     std::memcpy(hist.mutable_data(), b.hist.data(), b.hist.size());
                     std::memcpy(mask.mutable_data(), b.mask.data(), b.mask.size());
                     std::memcpy(step_seeds.mutable_data(), b.step_seeds.data(), b.step_seeds.size() * sizeof(uint64_t));
                 }
                 if (A > 0) {
                     std::memcpy(legal_rec.mutable_data(), b.legal_rec.data(), b.legal_rec.size());
                 }
                 std::memcpy(offsets.mutable_data(), b.offsets.data(), b.offsets.size() * sizeof(int32_t));

                 py::dict d;
                 d["traj_ids"] = traj_ids;
                 d["cards"] = cards;
                 d["public"] = pub;
                 d["hist"] = hist;
                 d["mask"] = mask;
                 d["legal_rec"] = legal_rec;
                 d["offsets"] = offsets;
                 d["step_seeds"] = step_seeds;
                 return d;
             },
             py::arg("full_history") = true, py::arg("hist_cap") = 16)
        .def("step",
             [](BatchedRollout& self,
                const py::array_t<int32_t, py::array::c_style | py::array::forcecast>& traj_ids,
                const py::array_t<int32_t, py::array::c_style | py::array::forcecast>& local_picks) {
                 std::vector<int32_t> tids(traj_ids.data(), traj_ids.data() + traj_ids.size());
                 std::vector<int32_t> picks(local_picks.data(), local_picks.data() + local_picks.size());
                 py::gil_scoped_release rel;
                 self.step(tids, picks);
             })
        .def("root_scores", [](const BatchedRollout& self) {
            const auto& sc = self.root_scores();
            py::array_t<int64_t> arr({static_cast<py::ssize_t>(self.num_worlds()),
                                      static_cast<py::ssize_t>(self.num_candidates())});
            if (!sc.empty()) {
                std::memcpy(arr.mutable_data(), sc.data(), sc.size() * sizeof(int64_t));
            }
            return arr;
        });
}
