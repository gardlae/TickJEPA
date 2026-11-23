// Abstract dynamics model for the C++ MPPI core (L-10fa; DESIGN §3.3 DynamicsModel.rollout).
//
// One vehicle's history, n action samples: the planner never needs a batched history, so the
// Python protocol's (B,H,18) / (B,H,4) expanded inputs become a single (H,18) / (H,4) window here.
// All arrays are row-major float64.
#pragma once

namespace latmpc {

class Rollout {
public:
    virtual ~Rollout() = default;

    // x_hist (H,18), a_hist (H,4), a_fut (n,U,4) -> out (n,U,18): out[i,j] is the state after
    // a_fut[i,j] has been applied for one model step (DESIGN §3.2 alignment, mppi.py docstring).
    virtual void rollout(const double* x_hist, const double* a_hist, int H,
                         const double* a_fut, int n, int U, double* out) const = 0;

    // Per-motor action bounds used by the planner to clamp samples (Python: model.action_bounds).
    // Returns false when the model has none (samples are then not clamped).
    virtual bool action_bounds(double* lo, double* hi) const { (void)lo; (void)hi; return false; }
};

}  // namespace latmpc
