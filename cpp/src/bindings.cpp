// pybind11 module latmpc_cpp (L-10fa, L-10fb). Thin: numpy float64 arrays in, numpy out.
// Python-side wrapper with the MPPI.plan signature: latmpc/plan/cpp.py.
// SOURCE_HASH: sha256 of the sources this module was built from (LATMPC_SOURCE_HASH, set by setup.py and
// CMakeLists.txt with the scheme of latmpc.plan.cpp.source_hash); the wrapper refuses a stale module.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "latmpc/mppi.hpp"
#include "latmpc/nominal.hpp"

#ifndef LATMPC_SOURCE_HASH
#define LATMPC_SOURCE_HASH "unknown"
#endif

namespace py = pybind11;
using namespace latmpc;

using Arr = py::array_t<double, py::array::c_style | py::array::forcecast>;

namespace {

void need(const Arr& a, int ndim, int last, const char* what) {
    if (a.ndim() != ndim || a.shape(ndim - 1) != last)
        throw std::invalid_argument(std::string(what) + ": expected " + std::to_string(ndim) + "-d with last dim " +
                                    std::to_string(last));
}

template <size_t N>
void fill(double (&dst)[N], const std::vector<double>& v, const char* what) {
    if (v.size() != N) throw std::invalid_argument(std::string(what) + ": wrong length");
    for (size_t i = 0; i < N; ++i) dst[i] = v[i];
}

struct PlanIn {
    Arr x_hist, a_hist, x_ref, a_ref, z;
    const double* ap = nullptr;
    int H = 0, Ur = 0, Ar = 0, S = 0, U = 0;
};

PlanIn parse_plan(Arr x_hist, Arr a_hist, Arr x_ref, py::object a_ref_o, Arr z) {
    need(x_hist, 2, 18, "x_hist (H,18)");
    need(a_hist, 2, 4, "a_hist (H,4)");
    need(x_ref, 2, 18, "x_ref (U_r,18)");
    need(z, 3, 4, "z (S,U,4)");
    PlanIn in;
    in.H = static_cast<int>(x_hist.shape(0));
    if (a_hist.shape(0) != in.H) throw std::invalid_argument("x_hist and a_hist need the same H");
    if (!a_ref_o.is_none()) {
        in.a_ref = a_ref_o.cast<Arr>();
        need(in.a_ref, 2, 4, "a_ref (U_r,4)");
        in.ap = in.a_ref.data();
        in.Ar = static_cast<int>(in.a_ref.shape(0));
    }
    in.Ur = static_cast<int>(x_ref.shape(0));
    in.S = static_cast<int>(z.shape(0));
    in.U = static_cast<int>(z.shape(1));
    in.x_hist = std::move(x_hist);
    in.a_hist = std::move(a_hist);
    in.x_ref = std::move(x_ref);
    in.z = std::move(z);
    return in;
}

py::tuple plan_out(const PlanResult& r, int U) {
    Arr u({U, 4});
    std::copy(r.u.begin(), r.u.end(), u.mutable_data());
    Arr costs({static_cast<py::ssize_t>(r.costs.size())});
    std::copy(r.costs.begin(), r.costs.end(), costs.mutable_data());
    py::dict info;
    info["S_used"] = r.S_used;
    info["U_used"] = r.U_used;
    info["chunks_done"] = r.chunks_done;
    info["cost_min"] = r.cost_min;
    info["cost_mean"] = r.cost_mean;
    info["chunk_s"] = r.chunk_s;
    info["costs"] = costs;
    return py::make_tuple(u, info);
}

}  // namespace

PYBIND11_MODULE(latmpc_cpp, m) {
    m.doc() = "C++ MPPI core (L-10fa, L-10fb): Fixed and Anytime MPPI steps and a CPU nominal-physics Rollout";
    m.attr("HAS_ANYTIME") = true;   // L-10fb
    m.attr("SOURCE_HASH") = LATMPC_SOURCE_HASH;

    py::class_<Rollout, std::shared_ptr<Rollout>>(m, "Rollout")
        .def("action_bounds", [](const Rollout& self) -> py::object {
            double lo = 0.0, hi = 0.0;
            if (!self.action_bounds(&lo, &hi)) return py::none();
            return py::make_tuple(lo, hi);
        }, "(a_min, a_max) used to clamp samples, or None");

    py::class_<NominalPhysics, Rollout, std::shared_ptr<NominalPhysics>>(m, "NominalPhysics")
        .def(py::init([](double mass, std::vector<double> inertia, double arm, double km, double motor_tau,
                         std::vector<double> drag, double a_min, double a_max, double dt, double dt_sim) {
                 QuadParamsC p;
                 p.mass = mass; p.arm = arm; p.km = km; p.motor_tau = motor_tau; p.a_min = a_min; p.a_max = a_max;
                 fill(p.inertia, inertia, "inertia");
                 fill(p.drag, drag, "drag");
                 return std::make_shared<NominalPhysics>(p, dt, dt_sim);
             }),
             py::arg("mass"), py::arg("inertia"), py::arg("arm"), py::arg("km"), py::arg("motor_tau"),
             py::arg("drag"), py::arg("a_min"), py::arg("a_max"), py::arg("dt") = 0.05, py::arg("dt_sim") = 5e-3)
        .def_property_readonly("substeps", &NominalPhysics::substeps)
        .def("rollout",
             [](const NominalPhysics& self, Arr x_hist, Arr a_hist, Arr a_fut) {
                 need(x_hist, 2, 18, "x_hist (H,18)");
                 need(a_hist, 2, 4, "a_hist (H,4)");
                 need(a_fut, 3, 4, "a_fut (n,U,4)");
                 const int H = static_cast<int>(x_hist.shape(0));
                 if (a_hist.shape(0) != H) throw std::invalid_argument("x_hist and a_hist need the same H");
                 const int n = static_cast<int>(a_fut.shape(0)), U = static_cast<int>(a_fut.shape(1));
                 Arr out({n, U, 18});
                 self.rollout(x_hist.data(), a_hist.data(), H, a_fut.data(), n, U, out.mutable_data());
                 return out;
             },
             py::arg("x_hist"), py::arg("a_hist"), py::arg("a_fut"),
             "x_hist (H,18), a_hist (H,4) of one vehicle, a_fut (n,U,4) -> (n,U,18)");

    py::class_<MPPICore>(m, "MPPICore")
        .def(py::init([](std::shared_ptr<Rollout> model) { return new MPPICore(std::move(model), MPPIParams{}); }),
             py::arg("model"))
        .def("set_params",
             [](MPPICore& self, double lam, std::vector<double> sigma, std::vector<double> Q, std::vector<double> R,
                bool wrench, bool cost_norm, double sigma_scale, double mix_arm, double mix_km) {
                 MPPIParams p;
                 p.lam = lam; p.wrench = wrench; p.cost_norm = cost_norm; p.sigma_scale = sigma_scale;
                 p.mix_arm = mix_arm; p.mix_km = mix_km;
                 fill(p.sigma, sigma, "sigma");
                 fill(p.Q, Q, "Q");
                 fill(p.R, R, "R");
                 self.set_params(p);
             },
             py::arg("lam"), py::arg("sigma"), py::arg("Q"), py::arg("R"), py::arg("wrench"), py::arg("cost_norm"),
             py::arg("sigma_scale"), py::arg("mix_arm"), py::arg("mix_km"))
        .def_readwrite("shift_steps", &MPPICore::shift_steps)
        .def("reset_warm_start", &MPPICore::reset_warm_start)
        .def("set_warm_start",
             [](MPPICore& self, Arr u) {
                 need(u, 2, 4, "warm start (L,4)");
                 if (u.shape(0) < 1) throw std::invalid_argument("warm start needs >= 1 row");
                 self.set_warm_start(u.data(), static_cast<int>(u.shape(0)));
             })
        .def("warm_start",
             [](const MPPICore& self) -> py::object {
                 const auto& w = self.warm_start();
                 if (w.empty()) return py::none();
                 Arr out({static_cast<py::ssize_t>(w.size() / 4), static_cast<py::ssize_t>(4)});
                 std::copy(w.begin(), w.end(), out.mutable_data());
                 return std::move(out);
             })
        .def_property_readonly("M", [](const MPPICore& self) {
            Arr out({4, 4});
            std::copy(self.M(), self.M() + 16, out.mutable_data());
            return out;
        })
        .def_property_readonly("Minv", [](const MPPICore& self) {
            Arr out({4, 4});
            std::copy(self.Minv(), self.Minv() + 16, out.mutable_data());
            return out;
        })
        .def("plan",
             [](MPPICore& self, Arr x_hist, Arr a_hist, Arr x_ref, py::object a_ref_o, Arr z) {
                 PlanIn in = parse_plan(std::move(x_hist), std::move(a_hist), std::move(x_ref), a_ref_o, std::move(z));
                 PlanResult r;
                 {
                     py::gil_scoped_release nogil;
                     r = self.plan(in.x_hist.data(), in.a_hist.data(), in.H, in.x_ref.data(), in.Ur, in.ap, in.Ar,
                                   in.z.data(), in.S, in.U);
                 }
                 return plan_out(r, in.U);
             },
             py::arg("x_hist"), py::arg("a_hist"), py::arg("x_ref"), py::arg("a_ref"), py::arg("z"),
             "One Fixed-budget MPPI step; z (S,U,4) standard normal from Python's draw_noise. "
             "Raises FloatingPointError when every cost is non-finite (warm start kept).")
        .def("plan_anytime",
             [](MPPICore& self, Arr x_hist, Arr a_hist, Arr x_ref, py::object a_ref_o, Arr z, int chunk,
                py::object deadline_o, double elapsed0_s, py::object est_o, int max_chunks) {
                 PlanIn in = parse_plan(std::move(x_hist), std::move(a_hist), std::move(x_ref), a_ref_o, std::move(z));
                 const double nan = std::numeric_limits<double>::quiet_NaN();
                 const double deadline = deadline_o.is_none() ? nan : deadline_o.cast<double>();
                 double est = est_o.is_none() ? nan : est_o.cast<double>();
                 if (max_chunks < 0) throw std::invalid_argument("max_chunks must be >= 0 (0 = no cap)");
                 PlanResult r;
                 {
                     py::gil_scoped_release nogil;
                     r = self.plan_anytime(in.x_hist.data(), in.a_hist.data(), in.H, in.x_ref.data(), in.Ur, in.ap,
                                           in.Ar, in.z.data(), in.S, in.U, chunk, deadline, elapsed0_s, &est,
                                           max_chunks);
                 }
                 py::tuple out = plan_out(r, in.U);
                 out[1].cast<py::dict>()["est"] = std::isfinite(est) ? py::object(py::float_(est)) : py::none();
                 return out;
             },
             py::arg("x_hist"), py::arg("a_hist"), py::arg("x_ref"), py::arg("a_ref"), py::arg("z"),
             py::arg("chunk"), py::arg("deadline_s"), py::arg("elapsed0_s"), py::arg("est"),
             py::arg("max_chunks") = 0,
             "One Anytime MPPI step over the S samples of z in chunks of `chunk` (DESIGN §3.4). deadline_s None = "
             "run every chunk; elapsed0_s = time already spent since the caller's t_start; est = EWMA of one full "
             "chunk's cost [s] or None (returned updated in info['est']); max_chunks > 0 caps the chunk count "
             "(deterministic stop for tests).");

    m.def("so3_log",
          [](Arr R) {
              need(R, 2, 3, "R (3,3)");
              if (R.shape(0) != 3) throw std::invalid_argument("R must be (3,3)");
              Arr w({3});
              so3_log3(R.data(), w.mutable_data());
              return w;
          },
          py::arg("R"));

    m.def("select_action",
          [](const std::string& miss_policy, py::object plan_o, int plan_tick, bool adopted, int k, Arr last_a,
             int spt) {
              if (miss_policy != "shift" && miss_policy != "hold")
                  throw std::invalid_argument("miss_policy must be 'shift' or 'hold'");
              if (spt <= 0) throw std::invalid_argument("spt (ticks per model step) must be > 0");
              if (last_a.ndim() != 1 || last_a.shape(0) != 4) throw std::invalid_argument("last_a must have 4 entries");
              Arr out({4});
              const double* la = last_a.data();
              if (plan_o.is_none()) {
                  std::copy(la, la + 4, out.mutable_data());
                  return out;
              }
              Arr plan = plan_o.cast<Arr>();
              need(plan, 2, 4, "plan (rows,4)");
              select_action(miss_policy == "shift", plan.data(), static_cast<int>(plan.shape(0)), plan_tick, adopted,
                            k, la, spt, out.mutable_data());
              return out;
          },
          py::arg("miss_policy"), py::arg("plan"), py::arg("plan_tick"), py::arg("adopted"), py::arg("k"),
          py::arg("last_a"), py::arg("spt") = 5,
          "latmpc.runtime.loop.select_action in C++ (shift / hold miss policies, DESIGN §3.4)");

    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p) std::rethrow_exception(p);
        } catch (const std::domain_error& e) {
            PyErr_SetString(PyExc_FloatingPointError, e.what());
        }
    });
}
