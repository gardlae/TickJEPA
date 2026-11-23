// C++ MPPI core, Fixed budget (L-10fa) and Anytime chunking (L-10fb), D-026 b step 1. Same step as the
// reference path of latmpc.plan.mppi.MPPI.plan (fast_step off):
//
//   nominal  = warm start shifted by shift_steps and fitted to U rows (cut, or pad with its last row),
//              else a_ref, else the last applied action;
//   samples  = clamp(nominal + noise), noise = (z * sigma * sigma_scale) [@ Minv^T in "wrench" space],
//              sample 0 = the nominal (zero noise);
//   cost     = sum_j  Q-blocks on (p, v, SO(3) log(R_ref^T R), w)  +  sum_ch R_ch (da or M da)_ch^2;
//   weights  = softmax(-(c - c_min) / lam'), lam' = lam * spread (unbiased std of the finite costs, 1 if
//              zero) when cost_norm, else lam; non-finite costs get weight 0;
//   plan     = weighted mean of the samples, kept as the next warm start.
//
// The standard-normal draws z (S,U,4) come from the caller (Python's draw_noise), so the C++ and Python
// planners see paired noise. The miss policy lives in the loop (DESIGN §3.4); select_action mirrors
// latmpc.runtime.loop.select_action for C++ callers.
//
// Anytime (plan_anytime, DESIGN §3.4): the samples are rolled out and costed in chunks of `chunk` rows, in
// sample order. Before each chunk after the first, with a deadline, the core stops when the time left
// (deadline - elapsed, elapsed counted from the caller's t_start: `elapsed0_s` at entry plus the steady
// clock since) is less than `est`, the EWMA (alpha 0.3, full chunks only) of one full chunk's measured cost.
// The first chunk always runs. The weighting uses the samples that finished. `est` is in/out (NaN = none
// yet); the Python wrapper keeps it per horizon U, as MPPI.chunk_cost_s. `max_chunks` > 0 also stops after
// that many chunks: a deterministic stop for the parity tests (the time rule is unchanged and still runs).
#pragma once

#include <memory>
#include <vector>

#include "latmpc/rollout.hpp"

namespace latmpc {

struct MPPIParams {
    double lam = 1e-4;
    double sigma[4] = {0.60, 0.15, 0.15, 0.05};
    double Q[4] = {400, 40, 20, 20};
    double R[4] = {0.01, 0.05, 0.05, 0.10};
    bool wrench = true;          // noise_space "wrench" (D-021) or "motor"
    bool cost_norm = true;       // D-025(a)
    double sigma_scale = 1.0;
    double mix_arm = 0.17;       // nominal arm and km of the X mixer M (Python: load_nominal())
    double mix_km = 0.016;
};

struct PlanResult {
    std::vector<double> u;       // (U,4)
    int S_used = 0, U_used = 0, chunks_done = 0;
    double cost_min = 0.0, cost_mean = 0.0;
    std::vector<double> chunk_s;    // measured wall time of each chunk's rollout + cost [s] (Fixed: one entry)
    std::vector<double> costs;      // (S_used,) rollout cost of each finished sample, chunk after chunk
};

class MPPICore {
public:
    MPPICore(std::shared_ptr<Rollout> model, const MPPIParams& p);

    void set_params(const MPPIParams& p);
    const MPPIParams& params() const { return p_; }

    // x_hist (H,18), a_hist (H,4), x_ref (Ur,18) with Ur >= 1, a_ref (Ar,4) with Ar >= 1 or nullptr,
    // z (S,U,4) standard normal. Throws std::domain_error if every cost is non-finite (warm start kept).
    PlanResult plan(const double* x_hist, const double* a_hist, int H, const double* x_ref, int Ur,
                    const double* a_ref, int Ar, const double* z, int S, int U);

    // Anytime step (header comment). deadline_s NaN = no deadline (every chunk runs). est in/out.
    PlanResult plan_anytime(const double* x_hist, const double* a_hist, int H, const double* x_ref, int Ur,
                            const double* a_ref, int Ar, const double* z, int S, int U, int chunk,
                            double deadline_s, double elapsed0_s, double* est, int max_chunks = 0);

    int shift_steps = 1;
    void reset_warm_start() { u_prev_.clear(); }
    void set_warm_start(const double* u, int rows) { u_prev_.assign(u, u + static_cast<size_t>(rows) * 4); }
    const std::vector<double>& warm_start() const { return u_prev_; }   // (rows,4), empty if none

    const double* M() const { return M_; }        // wrench = M f
    const double* Minv() const { return Minv_; }

private:
    std::shared_ptr<Rollout> model_;
    MPPIParams p_;
    double M_[16], Minv_[16];
    std::vector<double> u_prev_;
    std::vector<double> a_, X_, c_;   // scratch

    PlanResult run(const double* x_hist, const double* a_hist, int H, const double* x_ref, int Ur,
                   const double* a_ref, int Ar, const double* z, int S, int U, bool anytime, int chunk,
                   double deadline_s, double elapsed0_s, double* est, int max_chunks);
};

// so3_log of a row-major 3x3 rotation (latmpc.utils.so3_log, same branches and thresholds).
void so3_log3(const double* R, double* w);

// latmpc.runtime.loop.select_action. plan (rows,4) or nullptr; writes the action executed at tick k.
// miss_policy "shift": the plan's row (k - plan_tick) // spt (capped); "hold": last_a unless adopted.
void select_action(bool shift, const double* plan, int rows, int plan_tick, bool adopted, int k,
                   const double* last_a, int spt, double* out);

}  // namespace latmpc
