// CPU nominal-physics Rollout (L-10fa): the equations of latmpc/sim/quad.py (QuadSim.step) as wrapped
// by latmpc.plan.mppi.ExactQuadModel.rollout, one platform for all samples. Test and reference use.
//
// Same integrator as QuadSim: classical RK4 at dt_sim, round(dt / dt_sim) substeps per model step,
// exact first-order motor lag at the RK4 stage times, body drag R diag(drag) R^T v, one Newton-Schulz
// polar step after each substep. The motor state is estimated as ExactQuadModel does: from hover
// (clamped), run the lag over the clamped a_hist with exp(-dt / tau) per history step.
//
// Difference [assume]: QuadSim.reset orthonormalises the start attitude by SVD; here by the Newton polar
// iteration X <- (X + X^-T) / 2, which converges to the same polar factor when det > 0 (a proper
// rotation is returned unchanged up to rounding). A start attitude with det <= 0 or NaN throws
// std::domain_error (FloatingPointError in Python, as an all-non-finite plan; L-10fb).
#pragma once

#include "latmpc/rollout.hpp"

namespace latmpc {

struct QuadParamsC {
    double mass = 1.3;
    double inertia[3] = {0.013382, 0.013382, 0.022941};
    double arm = 0.17;
    double km = 0.016;
    double motor_tau = 0.0125;
    double drag[3] = {0.3, 0.3, 0.3};
    double a_min = 0.0;
    double a_max = 12.753;
};

class NominalPhysics : public Rollout {
public:
    NominalPhysics(const QuadParamsC& p, double dt = 0.05, double dt_sim = 5e-3);

    void rollout(const double* x_hist, const double* a_hist, int H,
                 const double* a_fut, int n, int U, double* out) const override;
    bool action_bounds(double* lo, double* hi) const override;

    const QuadParamsC& params() const { return p_; }
    double dt() const { return dt_; }
    double dt_sim() const { return dt_sim_; }
    int substeps() const { return nsub_; }

private:
    QuadParamsC p_;
    double dt_, dt_sim_;
    int nsub_;
};

// Nearest rotation (polar factor) of a 3x3 row-major matrix, in place; throws std::domain_error if det <= 0
// or not finite.
void orthonormalise3(double* R);

}  // namespace latmpc
