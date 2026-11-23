// C++ MPPI core, Fixed budget and Anytime chunking (see include/latmpc/mppi.hpp). Mirrors latmpc/plan/mppi.py (reference path).
#include "latmpc/mppi.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace latmpc {

namespace {

constexpr double kSmallAngle = 1e-4;   // latmpc.utils._SMALL_ANGLE
constexpr double kNearPi = 1e-2;       // latmpc.utils._NEAR_PI
constexpr double kPi = 3.14159265358979323846;
constexpr double kEwmaAlpha = 0.3;     // latmpc.plan.mppi._EWMA_ALPHA
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
using Clock = std::chrono::steady_clock;
inline double seconds(Clock::duration d) { return std::chrono::duration<double>(d).count(); }
constexpr double kMix[4][4] = {{1.0, 1.0, 1.0, 1.0},
                               {1.0, 1.0, -1.0, -1.0},
                               {-1.0, 1.0, 1.0, -1.0},
                               {1.0, -1.0, 1.0, -1.0}};

void invert4(const double* A, double* out) {
    double a[4][8];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 8; ++j) a[i][j] = j < 4 ? A[i * 4 + j] : (j - 4 == i ? 1.0 : 0.0);
    for (int col = 0; col < 4; ++col) {
        int piv = col;
        for (int r = col + 1; r < 4; ++r)
            if (std::fabs(a[r][col]) > std::fabs(a[piv][col])) piv = r;
        if (a[piv][col] == 0.0) throw std::invalid_argument("mixer matrix is singular");
        if (piv != col)
            for (int j = 0; j < 8; ++j) std::swap(a[piv][j], a[col][j]);
        const double d = a[col][col];
        for (int j = 0; j < 8; ++j) a[col][j] /= d;
        for (int r = 0; r < 4; ++r) {
            if (r == col) continue;
            const double f = a[r][col];
            if (f == 0.0) continue;
            for (int j = 0; j < 8; ++j) a[r][j] -= f * a[col][j];
        }
    }
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) out[i * 4 + j] = a[i][j + 4];
}

}  // namespace

void so3_log3(const double* R, double* w) {
    const double s[3] = {0.5 * (R[7] - R[5]), 0.5 * (R[2] - R[6]), 0.5 * (R[3] - R[1])};
    const double sin_th = std::sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
    const double cos_th = 0.5 * (R[0] + R[4] + R[8] - 1.0);
    const double th = std::atan2(sin_th, cos_th);
    if (th > kPi - kNearPi) {
        // (R + R^T)/2 = cos I + (1 - cos) n n^T
        const double omc = 1.0 - cos_th;
        double M[9];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                M[i * 3 + j] = (0.5 * (R[i * 3 + j] + R[j * 3 + i]) - (i == j ? cos_th : 0.0)) / omc;
        int k = 0;                                   // torch.argmax: first maximum
        for (int i = 1; i < 3; ++i)
            if (M[i * 4] > M[k * 4]) k = i;
        const double dk = std::sqrt(std::max(M[k * 4], 1e-300));
        double n[3] = {M[0 * 3 + k] / dk, M[1 * 3 + k] / dk, M[2 * 3 + k] / dk};
        const double nn = std::max(std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]), 1e-300);
        for (int i = 0; i < 3; ++i) n[i] /= nn;
        const double sign = (n[0] * s[0] + n[1] * s[1] + n[2] * s[2]) < 0 ? -1.0 : 1.0;
        for (int i = 0; i < 3; ++i) w[i] = (sign * th) * n[i];
        return;
    }
    double ratio;
    if (th < kSmallAngle) {
        const double th2 = th * th;
        ratio = 1.0 + th2 / 6.0 + 7.0 * th2 * th2 / 360.0;
    } else {
        ratio = th / (sin_th == 0.0 ? 1.0 : sin_th);
    }
    for (int i = 0; i < 3; ++i) w[i] = ratio * s[i];
}

void select_action(bool shift, const double* plan, int rows, int plan_tick, bool adopted, int k,
                   const double* last_a, int spt, double* out) {
    if (plan == nullptr || rows < 1) {
        std::copy(last_a, last_a + 4, out);
        return;
    }
    if (shift || adopted) {
        const int dk = k - plan_tick;
        int idx = dk / spt;
        if ((dk % spt != 0) && ((dk < 0) != (spt < 0))) --idx;   // Python floor division
        idx = std::min(idx, rows - 1);
        if (idx < 0) idx += rows;                                 // Python negative index
        std::copy(plan + static_cast<size_t>(idx) * 4, plan + static_cast<size_t>(idx) * 4 + 4, out);
        return;
    }
    std::copy(last_a, last_a + 4, out);
}

MPPICore::MPPICore(std::shared_ptr<Rollout> model, const MPPIParams& p) : model_(std::move(model)) {
    if (!model_) throw std::invalid_argument("MPPICore: model is null");
    set_params(p);
}

void MPPICore::set_params(const MPPIParams& p) {
    if (!(p.lam > 0)) throw std::invalid_argument("lam must be positive");
    p_ = p;
    const double d = p.mix_arm / std::sqrt(2.0);
    const double scale[4] = {1.0, d, d, p.mix_km};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) M_[i * 4 + j] = kMix[i][j] * scale[i];
    invert4(M_, Minv_);
}

PlanResult MPPICore::plan(const double* x_hist, const double* a_hist, int H, const double* x_ref, int Ur,
                          const double* a_ref, int Ar, const double* z, int S, int U) {
    return run(x_hist, a_hist, H, x_ref, Ur, a_ref, Ar, z, S, U, false, S, kNaN, 0.0, nullptr, 0);
}

PlanResult MPPICore::plan_anytime(const double* x_hist, const double* a_hist, int H, const double* x_ref, int Ur,
                                  const double* a_ref, int Ar, const double* z, int S, int U, int chunk,
                                  double deadline_s, double elapsed0_s, double* est, int max_chunks) {
    if (chunk < 1) throw std::invalid_argument("chunk must be >= 1");
    if (est == nullptr) throw std::invalid_argument("plan_anytime: est is null");
    return run(x_hist, a_hist, H, x_ref, Ur, a_ref, Ar, z, S, U, true, chunk, deadline_s, elapsed0_s, est,
               max_chunks);
}

PlanResult MPPICore::run(const double* x_hist, const double* a_hist, int H, const double* x_ref, int Ur,
                         const double* a_ref, int Ar, const double* z, int S, int U, bool anytime, int chunk,
                         double deadline_s, double elapsed0_s, double* est, int max_chunks) {
    const auto t_enter = Clock::now();
    if (H < 1 || Ur < 1 || S < 1 || U < 1 || (a_ref != nullptr && Ar < 1))
        throw std::invalid_argument("MPPICore.plan: bad shapes");
    const double* a_last = a_hist + static_cast<size_t>(H - 1) * 4;
    auto xr = [&](int j) { return x_ref + static_cast<size_t>(std::min(j, Ur - 1)) * 18; };
    auto ar = [&](int j) { return a_ref ? a_ref + static_cast<size_t>(std::min(j, Ar - 1)) * 4 : a_last; };

    // nominal (MPPI._nominal)
    std::vector<double> u(static_cast<size_t>(U) * 4);
    const int Lp = static_cast<int>(u_prev_.size() / 4);
    if (Lp > 0) {
        int k = Lp > 1 ? std::min(shift_steps, Lp - 1) : 0;
        if (k < 0) k = 0;
        const int L = Lp - k;
        for (int j = 0; j < U; ++j) {
            const int r = k + std::min(j, L - 1);
            std::copy(&u_prev_[static_cast<size_t>(r) * 4], &u_prev_[static_cast<size_t>(r) * 4] + 4, &u[j * 4]);
        }
    } else {
        for (int j = 0; j < U; ++j) std::copy(ar(j), ar(j) + 4, &u[j * 4]);
    }

    // samples (noise, sample 0 = nominal, clamp)
    double sig[4];
    for (int c = 0; c < 4; ++c) sig[c] = p_.sigma[c] * p_.sigma_scale;
    double lo = 0.0, hi = 0.0;
    const bool clamp = model_->action_bounds(&lo, &hi);
    const size_t SU = static_cast<size_t>(S) * U;
    a_.resize(SU * 4);
    for (size_t t = 0; t < SU; ++t) {
        const size_t i = t / U;
        const int j = static_cast<int>(t % U);
        double e[4];
        for (int c = 0; c < 4; ++c) e[c] = z[t * 4 + c] * sig[c];
        if (p_.wrench) {
            double m[4];
            for (int r = 0; r < 4; ++r) {
                double s = 0.0;
                for (int c = 0; c < 4; ++c) s += e[c] * Minv_[r * 4 + c];
                m[r] = s;
            }
            std::copy(m, m + 4, e);
        }
        for (int c = 0; c < 4; ++c) {
            double v = u[j * 4 + c] + (i == 0 ? 0.0 : e[c]);
            if (clamp) v = std::max(std::min(v, hi), lo);
            a_[t * 4 + c] = v;
        }
    }

    // rollout + cost (MPPI._rollout_cost), one chunk of n samples from i0 (Fixed: one chunk of S)
    c_.assign(S, 0.0);
    PlanResult res;
    auto cost_chunk = [&](int i0, int n) {
        X_.resize(static_cast<size_t>(n) * U * 18);
        model_->rollout(x_hist, a_hist, H, a_.data() + static_cast<size_t>(i0) * U * 4, n, U, X_.data());
        for (int i = i0; i < i0 + n; ++i) {
            double ci = 0.0;
            for (int j = 0; j < U; ++j) {
                const double* X = &X_[(static_cast<size_t>(i - i0) * U + j) * 18];
                const double* xrj = xr(j);
                double ep = 0, ev = 0, ew = 0;
                for (int q = 0; q < 3; ++q) {
                    const double dp = X[q] - xrj[q], dv = X[3 + q] - xrj[3 + q], dw = X[15 + q] - xrj[15 + q];
                    ep += dp * dp; ev += dv * dv; ew += dw * dw;
                }
                const double* Rm = X + 6;
                const double* Rr = xrj + 6;
                double E[9];   // Rr^T Rm
                for (int r = 0; r < 3; ++r)
                    for (int s = 0; s < 3; ++s)
                        E[r * 3 + s] = Rr[0 * 3 + r] * Rm[0 * 3 + s] + Rr[1 * 3 + r] * Rm[1 * 3 + s] + Rr[2 * 3 + r] * Rm[2 * 3 + s];
                double eR[3];
                so3_log3(E, eR);
                const double er = eR[0] * eR[0] + eR[1] * eR[1] + eR[2] * eR[2];
                double cj = p_.Q[0] * ep + p_.Q[1] * ev + p_.Q[2] * er + p_.Q[3] * ew;
                const double* aij = &a_[(static_cast<size_t>(i) * U + j) * 4];
                const double* arj = ar(j);
                double da[4];
                for (int c = 0; c < 4; ++c) da[c] = aij[c] - arj[c];
                if (p_.wrench) {
                    double m[4];
                    for (int r = 0; r < 4; ++r) {
                        double s = 0.0;
                        for (int c = 0; c < 4; ++c) s += da[c] * M_[r * 4 + c];
                        m[r] = s;
                    }
                    std::copy(m, m + 4, da);
                }
                double rc = 0.0;
                for (int c = 0; c < 4; ++c) rc += p_.R[c] * da[c] * da[c];
                ci += cj + rc;
            }
            c_[i] = ci;
        }
    };
    int done = 0, chunks = 0;
    if (!anytime) {
        const auto tc = Clock::now();
        cost_chunk(0, S);
        res.chunk_s.push_back(seconds(Clock::now() - tc));
        done = S;
        chunks = 1;
    } else {
        const bool has_deadline = std::isfinite(deadline_s);
        while (done < S) {
            if (chunks > 0 && max_chunks > 0 && chunks >= max_chunks) break;   // test hook (header)
            if (chunks > 0 && has_deadline) {
                const double left = deadline_s - (elapsed0_s + seconds(Clock::now() - t_enter));
                if (std::isfinite(*est) && left < *est) break;
            }
            const int n = std::min(chunk, S - done);
            const auto tc = Clock::now();
            cost_chunk(done, n);
            const double dt = seconds(Clock::now() - tc);
            res.chunk_s.push_back(dt);
            if (n == chunk) *est = std::isfinite(*est) ? (1.0 - kEwmaAlpha) * *est + kEwmaAlpha * dt : dt;
            done += n;
            ++chunks;
        }
    }

    // weighting
    const double inf = std::numeric_limits<double>::infinity();
    double c_min = inf, sum = 0.0;
    int nf = 0;
    for (int i = 0; i < done; ++i)
        if (std::isfinite(c_[i])) {
            c_min = std::min(c_min, c_[i]);
            sum += c_[i];
            ++nf;
        }
    if (nf == 0) throw std::domain_error("all MPPI rollout costs are non-finite");
    const double mean = sum / nf;
    double lam = p_.lam;
    if (p_.cost_norm) {
        double spread = 0.0;
        if (nf > 1) {
            double ss = 0.0;
            for (int i = 0; i < done; ++i)
                if (std::isfinite(c_[i])) ss += (c_[i] - mean) * (c_[i] - mean);
            spread = std::sqrt(ss / (nf - 1));
        }
        lam = lam * (spread > 0.0 ? spread : 1.0);
    }
    std::vector<double> w(done, 0.0);
    double wsum = 0.0;
    for (int i = 0; i < done; ++i)
        if (std::isfinite(c_[i])) {
            w[i] = std::exp(-(c_[i] - c_min) / lam);
            wsum += w[i];
        }
    res.u.assign(static_cast<size_t>(U) * 4, 0.0);
    for (int i = 0; i < done; ++i) {
        if (w[i] == 0.0) continue;
        const double wi = w[i] / wsum;
        const double* ai = &a_[static_cast<size_t>(i) * U * 4];
        for (size_t q = 0; q < static_cast<size_t>(U) * 4; ++q) res.u[q] += wi * ai[q];
    }
    u_prev_ = res.u;
    res.S_used = done;
    res.U_used = U;
    res.chunks_done = chunks;
    res.costs.assign(c_.begin(), c_.begin() + done);
    res.cost_min = c_min;
    res.cost_mean = mean;
    return res;
}

}  // namespace latmpc
