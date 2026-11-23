// Nominal-physics Rollout (see include/latmpc/nominal.hpp). Mirrors latmpc/sim/quad.py line by line.
#include "latmpc/nominal.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace latmpc {

namespace {

constexpr double kG = 9.81;
// latmpc/sim/quad.py _MIX: [F_z, tau_x / d, tau_y / d, tau_z / km] = _MIX @ f
constexpr double kMix[4][4] = {{1.0, 1.0, 1.0, 1.0},
                               {1.0, 1.0, -1.0, -1.0},
                               {-1.0, 1.0, 1.0, -1.0},
                               {1.0, -1.0, 1.0, -1.0}};

struct Consts {
    double inv_mass, inertia[3], inv_inertia[3], drag[3], scale[4];
};

struct Deriv {
    double p[3], v[3], R[9], w[3];
};

inline void deriv(const Consts& c, const double* v, const double* R, const double* w, const double* f,
                  Deriv& d) {
    double u[4];
    for (int i = 0; i < 4; ++i) {
        double s = 0.0;
        for (int j = 0; j < 4; ++j) s += f[j] * kMix[i][j];
        u[i] = s * c.scale[i];
    }
    const double Fz = u[0];
    double vb[3], dw_[3];
    for (int i = 0; i < 3; ++i) vb[i] = R[0 * 3 + i] * v[0] + R[1 * 3 + i] * v[1] + R[2 * 3 + i] * v[2];
    double dvb[3];
    for (int i = 0; i < 3; ++i) dvb[i] = c.drag[i] * vb[i];
    for (int i = 0; i < 3; ++i) dw_[i] = R[i * 3 + 0] * dvb[0] + R[i * 3 + 1] * dvb[1] + R[i * 3 + 2] * dvb[2];
    for (int i = 0; i < 3; ++i) {
        d.p[i] = v[i];
        d.v[i] = (Fz * R[i * 3 + 2] - dw_[i]) * c.inv_mass - (i == 2 ? kG : 0.0);
    }
    // dR = R hat(w), hat(w) = [[0,-z,y],[z,0,-x],[-y,x,0]]
    const double H[9] = {0.0, -w[2], w[1], w[2], 0.0, -w[0], -w[1], w[0], 0.0};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            d.R[i * 3 + j] = R[i * 3 + 0] * H[0 * 3 + j] + R[i * 3 + 1] * H[1 * 3 + j] + R[i * 3 + 2] * H[2 * 3 + j];
    const double Jw[3] = {c.inertia[0] * w[0], c.inertia[1] * w[1], c.inertia[2] * w[2]};
    const double cr[3] = {w[1] * Jw[2] - w[2] * Jw[1], w[2] * Jw[0] - w[0] * Jw[2], w[0] * Jw[1] - w[1] * Jw[0]};
    for (int i = 0; i < 3; ++i) d.w[i] = (u[1 + i] - cr[i]) * c.inv_inertia[i];
}

inline double det3(const double* A) {
    return A[0] * (A[4] * A[8] - A[5] * A[7]) - A[1] * (A[3] * A[8] - A[5] * A[6]) +
           A[2] * (A[3] * A[7] - A[4] * A[6]);
}

}  // namespace

void orthonormalise3(double* R) {
    double X[9];
    std::copy(R, R + 9, X);
    for (int it = 0; it < 100; ++it) {
        const double det = det3(X);
        if (!(det > 0.0)) throw std::domain_error("orthonormalise3: start attitude needs a finite det > 0");   // FloatingPointError
        // X^-T = cofactor(X) / det
        double C[9];
        C[0] = X[4] * X[8] - X[5] * X[7];
        C[1] = X[5] * X[6] - X[3] * X[8];
        C[2] = X[3] * X[7] - X[4] * X[6];
        C[3] = X[2] * X[7] - X[1] * X[8];
        C[4] = X[0] * X[8] - X[2] * X[6];
        C[5] = X[1] * X[6] - X[0] * X[7];
        C[6] = X[1] * X[5] - X[2] * X[4];
        C[7] = X[2] * X[3] - X[0] * X[5];
        C[8] = X[0] * X[4] - X[1] * X[3];
        double delta = 0.0;
        for (int i = 0; i < 9; ++i) {
            const double nx = 0.5 * (X[i] + C[i] / det);
            delta = std::max(delta, std::fabs(nx - X[i]));
            X[i] = nx;
        }
        if (delta < 1e-15) break;
    }
    std::copy(X, X + 9, R);
}

NominalPhysics::NominalPhysics(const QuadParamsC& p, double dt, double dt_sim) : p_(p), dt_(dt), dt_sim_(dt_sim) {
    if (p.mass <= 0 || std::min({p.inertia[0], p.inertia[1], p.inertia[2]}) <= 0 || p.motor_tau <= 0 ||
        p.a_max < p.a_min)
        throw std::invalid_argument("NominalPhysics: invalid params");
    if (dt_sim <= 0) throw std::invalid_argument("dt_sim must be positive");
    nsub_ = static_cast<int>(std::nearbyint(dt / dt_sim));   // Python round(): half to even, as nearbyint
    if (nsub_ < 1) throw std::invalid_argument("dt is shorter than half of dt_sim");
    if (std::fabs(nsub_ * dt_sim - dt) > 1e-9)
        throw std::invalid_argument("dt is not a whole number of dt_sim substeps");
}

bool NominalPhysics::action_bounds(double* lo, double* hi) const {
    *lo = p_.a_min;
    *hi = p_.a_max;
    return true;
}

void NominalPhysics::rollout(const double* x_hist, const double* a_hist, int H, const double* a_fut, int n, int U,
                             double* out) const {
    if (H < 1 || n < 0 || U < 0) throw std::invalid_argument("rollout: bad shapes");
    Consts c;
    c.inv_mass = 1.0 / p_.mass;
    for (int i = 0; i < 3; ++i) {
        c.inertia[i] = p_.inertia[i];
        c.inv_inertia[i] = 1.0 / p_.inertia[i];
        c.drag[i] = p_.drag[i];
    }
    const double d = p_.arm / std::sqrt(2.0);
    c.scale[0] = 1.0; c.scale[1] = d; c.scale[2] = d; c.scale[3] = p_.km;
    auto clampa = [&](double a) { return std::max(std::min(a, p_.a_max), p_.a_min); };

    // Start state (shared by all samples): x_hist[-1], attitude orthonormalised (QuadSim.reset)
    const double* x0 = x_hist + static_cast<size_t>(H - 1) * 18;
    double R0[9];
    std::copy(x0 + 6, x0 + 15, R0);
    orthonormalise3(R0);
    // Motor state: hover (clamped), then the lag over the clamped history (ExactQuadModel.rollout)
    const double e_hist = std::exp(-dt_ / p_.motor_tau);
    double f0[4];
    const double hover = std::max(std::min(p_.mass * (kG / 4.0), p_.a_max), p_.a_min);
    for (int m = 0; m < 4; ++m) f0[m] = hover;
    for (int k = 0; k < H; ++k)
        for (int m = 0; m < 4; ++m) {
            const double ak = clampa(a_hist[k * 4 + m]);
            f0[m] = ak + (f0[m] - ak) * e_hist;
        }

    const double h = dt_sim_, h2 = 0.5 * h, h6 = h / 6.0;
    const double e_half = std::exp(-0.5 * h / p_.motor_tau);
    const double e_full = e_half * e_half;

    for (int i = 0; i < n; ++i) {
        double p[3], v[3], R[9], w[3], f[4];
        std::copy(x0, x0 + 3, p);
        std::copy(x0 + 3, x0 + 6, v);
        std::copy(R0, R0 + 9, R);
        std::copy(x0 + 15, x0 + 18, w);
        std::copy(f0, f0 + 4, f);
        for (int j = 0; j < U; ++j) {
            const double* aj = a_fut + (static_cast<size_t>(i) * U + j) * 4;
            double a[4];
            for (int m = 0; m < 4; ++m) a[m] = clampa(aj[m]);
            for (int s = 0; s < nsub_; ++s) {
                double fmid[4], fend[4];
                for (int m = 0; m < 4; ++m) {
                    const double df = f[m] - a[m];
                    fmid[m] = a[m] + df * e_half;
                    fend[m] = a[m] + df * e_full;
                }
                Deriv k1, k2, k3, k4;
                double vt[3], Rt[9], wt[3];
                deriv(c, v, R, w, f, k1);
                for (int q = 0; q < 3; ++q) { vt[q] = v[q] + h2 * k1.v[q]; wt[q] = w[q] + h2 * k1.w[q]; }
                for (int q = 0; q < 9; ++q) Rt[q] = R[q] + h2 * k1.R[q];
                deriv(c, vt, Rt, wt, fmid, k2);
                for (int q = 0; q < 3; ++q) { vt[q] = v[q] + h2 * k2.v[q]; wt[q] = w[q] + h2 * k2.w[q]; }
                for (int q = 0; q < 9; ++q) Rt[q] = R[q] + h2 * k2.R[q];
                deriv(c, vt, Rt, wt, fmid, k3);
                for (int q = 0; q < 3; ++q) { vt[q] = v[q] + h * k3.v[q]; wt[q] = w[q] + h * k3.w[q]; }
                for (int q = 0; q < 9; ++q) Rt[q] = R[q] + h * k3.R[q];
                deriv(c, vt, Rt, wt, fend, k4);
                for (int q = 0; q < 3; ++q) {
                    p[q] = p[q] + h6 * (k1.p[q] + 2.0 * (k2.p[q] + k3.p[q]) + k4.p[q]);
                    v[q] = v[q] + h6 * (k1.v[q] + 2.0 * (k2.v[q] + k3.v[q]) + k4.v[q]);
                    w[q] = w[q] + h6 * (k1.w[q] + 2.0 * (k2.w[q] + k3.w[q]) + k4.w[q]);
                }
                for (int q = 0; q < 9; ++q) R[q] = R[q] + h6 * (k1.R[q] + 2.0 * (k2.R[q] + k3.R[q]) + k4.R[q]);
                // Newton-Schulz polar step: R <- 0.5 R (3I - R^T R)
                double RtR[9], Rn[9];
                for (int r = 0; r < 3; ++r)
                    for (int s2 = 0; s2 < 3; ++s2)
                        RtR[r * 3 + s2] = (r == s2 ? 3.0 : 0.0) -
                                          (R[0 * 3 + r] * R[0 * 3 + s2] + R[1 * 3 + r] * R[1 * 3 + s2] +
                                           R[2 * 3 + r] * R[2 * 3 + s2]);
                for (int r = 0; r < 3; ++r)
                    for (int s2 = 0; s2 < 3; ++s2)
                        Rn[r * 3 + s2] = 0.5 * R[r * 3 + 0] * RtR[0 * 3 + s2] + 0.5 * R[r * 3 + 1] * RtR[1 * 3 + s2] +
                                         0.5 * R[r * 3 + 2] * RtR[2 * 3 + s2];
                std::copy(Rn, Rn + 9, R);
                std::copy(fend, fend + 4, f);
            }
            double* o = out + (static_cast<size_t>(i) * U + j) * 18;
            std::copy(p, p + 3, o);
            std::copy(v, v + 3, o + 3);
            std::copy(R, R + 9, o + 6);
            std::copy(w, w + 3, o + 15);
        }
    }
}

}  // namespace latmpc
