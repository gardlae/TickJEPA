"""Seeded synthetic latency traces (DESIGN §2 ``runtime/inject.py``).

Every generator returns a :class:`latmpc.runtime.clock.Trace` (write it with
:func:`latmpc.runtime.clock.write_trace`), so a synthetic trace and a device trace go
through the same REPLAY / CONSTANT / QUANTILE clocks. Randomness: one numpy stream per
source, ``SeedSequence([seed, stream])`` (stream 0 = latency jitter, 1 = bad-state
jitter, 2 = the Markov chain), so changing one knob does not reshuffle the others.

Generators
----------
* :func:`constant`
* :func:`lognormal`, :func:`gamma`: i.i.d., exact target mean and p95 *of the
  distribution* (the sample statistics converge as 1/sqrt(n)).
* :func:`periodic_spikes`: ``base_s`` with a spike of ``spike_s`` for ``width`` calls
  every ``period`` calls.
* :func:`bursty`: two-state Markov chain (good / bad); ``miss_rate`` is the stationary
  fraction of bad calls, ``mean_run`` the mean length of a run of bad calls
  (``mean_run = 1 / P(bad -> good)``; ``mean_run = 1 / (1 - miss_rate)`` is i.i.d.).
  Good latencies are lognormal below the deadline, bad ones lognormal above it.
* :func:`from_envelope`: maps (Lambda, m, mean run length) to :func:`bursty` parameters.

Envelope mapping and its accuracy ([assume], tested in ``tests/test_runtime.py``)
----------------------------------------------------------------------------------
Lambda = p95 latency / deadline and the miss rate m (fraction of calls above the
deadline) are NOT independent: for the latency *distribution*, p95 > deadline holds iff
m > 5 %. On a finite trace this holds only up to p95 interpolation at the 5 % boundary
(e.g. 95 calls at 5 ms + 5 at 1 s give m = 0.05 but Lambda = 5.5; L-09 critic). For the
envelope fit this means Lambda and m are near-collinear: check VIFs (paper, L-16). :func:`from_envelope`
therefore refuses ``Lambda > 1`` with ``m <= 0.05`` and ``Lambda <= 1`` with
``m > 0.05``. For m > 5 % the p95 of the mixture is the ``1 - 0.05/m`` quantile of the
bad-state lognormal (sigma ``bad_sigma``, default 0.1), which fixes its centre; for
m <= 5 % it is the ``0.95/(1-m)`` quantile of the good state. Good latencies are clipped
at the deadline and bad ones at 1.001 x deadline, which biases the result slightly when
the target sits within about 2 sigma of the deadline (Lambda near 1). Measured on
n = 20000 calls: m within +-0.02 absolute, mean run length within +-15 %,
Lambda within +-8 % for Lambda >= 1.3 (+-15 % close to 1); these are the tolerances
the tests assert. Short traces are noisier (std of m about sqrt(2 m (1-m) mean_run / n)).
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import torch

from latmpc.runtime.clock import Trace

DEADLINE_S = 0.01
_Z95 = NormalDist().inv_cdf(0.95)


def _rng(seed: int, stream: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(stream)]))


def _check_n(n: int) -> int:
    n = int(n)
    if n < 1:
        raise ValueError("n must be >= 1")
    return n


def _meta(kind: str, **kw) -> dict:
    return {"device": "synthetic", "device_mode": kind,
            "comments": {"generator": kind, **{k: v for k, v in kw.items()}}}


def constant(n: int, latency_s: float) -> Trace:
    n = _check_n(n)
    if latency_s < 0:
        raise ValueError("latency_s must be >= 0")
    return Trace(np.full(n, float(latency_s)), meta=_meta("constant", latency_s=latency_s))


def lognormal_params(mean_s: float, p95_s: float) -> tuple[float, float]:
    """(mu, sigma) of a lognormal with the given mean and p95 (needs p95 >= mean)."""
    if mean_s <= 0 or p95_s < mean_s:
        raise ValueError("need 0 < mean <= p95 for a lognormal (smaller-sigma root)")
    ln = math.log(p95_s / mean_s)
    disc = _Z95 ** 2 - 2.0 * ln
    if disc < 0:
        raise ValueError(f"p95/mean = {p95_s / mean_s:.2f} is beyond what a lognormal can reach "
                         f"({math.exp(_Z95 ** 2 / 2):.2f})")
    sigma = _Z95 - math.sqrt(disc)
    return math.log(mean_s) - sigma ** 2 / 2.0, sigma


def lognormal(n: int, mean_s: float, p95_s: float, seed: int = 0) -> Trace:
    n = _check_n(n)
    mu, sigma = lognormal_params(mean_s, p95_s)
    x = np.exp(mu + sigma * _rng(seed, 0).standard_normal(n))
    return Trace(x, meta=_meta("lognormal", mean_s=mean_s, p95_s=p95_s, seed=seed))


def _gamma_q95(k: float) -> float:
    """p95 of Gamma(shape k, scale 1) by bisection on the regularised incomplete gamma."""
    kk = torch.tensor(float(k), dtype=torch.float64)
    lo, hi = 0.0, float(k) + 40.0 * math.sqrt(k) + 40.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if float(torch.special.gammainc(kk, torch.tensor(mid, dtype=torch.float64))) < 0.95:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def gamma_shape(mean_s: float, p95_s: float) -> float:
    """Shape k with p95/mean = Q95(k)/k (ratio falls from ~20 at k=0.05 to 1 as k -> inf)."""
    r = p95_s / mean_s
    if r < 1.0:
        raise ValueError("need p95 >= mean")
    lo, hi = 0.05, 1e5
    if not (_gamma_q95(hi) / hi <= r <= _gamma_q95(lo) / lo):
        raise ValueError(f"p95/mean = {r:.2f} outside the gamma range")
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        if _gamma_q95(mid) / mid > r:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


def gamma(n: int, mean_s: float, p95_s: float, seed: int = 0) -> Trace:
    n = _check_n(n)
    k = gamma_shape(mean_s, p95_s)
    x = _rng(seed, 0).gamma(k, mean_s / k, size=n)
    return Trace(x, meta=_meta("gamma", mean_s=mean_s, p95_s=p95_s, seed=seed))


def periodic_spikes(n: int, base_s: float, spike_s: float, period: int, width: int = 1,
                    phase: int = 0, jitter: float = 0.0, seed: int = 0) -> Trace:
    """``base_s`` with ``spike_s`` for ``width`` calls every ``period`` (call i spikes when
    ``(i - phase) % period < width``); optional lognormal jitter (relative sigma)."""
    n = _check_n(n)
    if period < 1 or not 1 <= width <= period:
        raise ValueError("need period >= 1 and 1 <= width <= period")
    i = np.arange(n)
    x = np.where((i - int(phase)) % int(period) < int(width), float(spike_s), float(base_s))
    if jitter > 0:
        x = x * np.exp(jitter * _rng(seed, 0).standard_normal(n) - jitter ** 2 / 2)
    return Trace(x, meta=_meta("spikes", base_s=base_s, spike_s=spike_s, period=period, width=width, seed=seed))


def markov_states(n: int, miss_rate: float, mean_run: float, seed: int = 0) -> np.ndarray:
    """Bool array (n,): True = bad (miss). Stationary start; P(bad->good) = 1/mean_run,
    P(good->bad) chosen so the stationary bad fraction is ``miss_rate``."""
    n = _check_n(n)
    if not 0.0 <= miss_rate < 1.0:
        raise ValueError("miss_rate must be in [0, 1)")
    if mean_run < 1.0:
        raise ValueError("mean_run must be >= 1")
    q = 1.0 / mean_run
    p = miss_rate * q / (1.0 - miss_rate)
    if p > 1.0:
        raise ValueError(f"miss_rate={miss_rate} needs mean_run >= {1.0 / (1.0 - miss_rate):.2f}")
    u = _rng(seed, 2).random(n + 1)
    s = np.empty(n, dtype=bool)
    cur = u[0] < miss_rate
    for i in range(n):
        s[i] = cur
        cur = (u[i + 1] >= q) if cur else (u[i + 1] < p)
    return s


def bursty(n: int, miss_rate: float, mean_run: float, *, good_s: float | None = None,
           bad_s: float | None = None, good_sigma: float = 0.2, bad_sigma: float = 0.1,
           deadline_s: float = DEADLINE_S, seed: int = 0) -> Trace:
    """Two-state Markov latencies: good ~ lognormal(median ``good_s``, default 0.5 x
    deadline) clipped at the deadline; bad ~ lognormal(median ``bad_s``, default 2 x
    deadline) clipped at 1.001 x deadline."""
    good_s = 0.5 * deadline_s if good_s is None else good_s
    bad_s = 2.0 * deadline_s if bad_s is None else bad_s
    bad = markov_states(n, miss_rate, mean_run, seed)
    g = good_s * np.exp(good_sigma * _rng(seed, 0).standard_normal(len(bad)))
    b = bad_s * np.exp(bad_sigma * _rng(seed, 1).standard_normal(len(bad)))
    x = np.where(bad, np.maximum(b, 1.001 * deadline_s), np.minimum(g, deadline_s))
    return Trace(x, meta=_meta("bursty", miss_rate=miss_rate, mean_run=mean_run, good_s=good_s,
                               bad_s=bad_s, deadline_s=deadline_s, seed=seed))


def envelope_params(lam: float, m: float, mean_run: float, *, deadline_s: float = DEADLINE_S,
                    good_sigma: float = 0.2, bad_sigma: float = 0.1) -> dict:
    """Map (Lambda, m, mean run length) to :func:`bursty` keyword arguments (see module docs)."""
    if not 0.0 <= m < 1.0:
        raise ValueError("m must be in [0, 1)")
    target = lam * deadline_s
    if m > 0.05:
        if lam <= 1.0:
            raise ValueError(f"m={m} > 5% implies p95 > deadline, i.e. Lambda > 1 (got {lam})")
        z = NormalDist().inv_cdf(1.0 - 0.05 / m)
        return dict(miss_rate=m, mean_run=mean_run, good_s=0.5 * deadline_s,
                    bad_s=target / math.exp(bad_sigma * z), good_sigma=good_sigma,
                    bad_sigma=bad_sigma, deadline_s=deadline_s)
    if lam > 1.0:
        raise ValueError(f"m={m} <= 5% implies p95 <= deadline, i.e. Lambda <= 1 (got {lam})")
    z = NormalDist().inv_cdf(min(0.95 / (1.0 - m), 1.0 - 1e-9))
    return dict(miss_rate=m, mean_run=mean_run, good_s=target / math.exp(good_sigma * z),
                bad_s=2.0 * deadline_s, good_sigma=good_sigma, bad_sigma=bad_sigma,
                deadline_s=deadline_s)


def from_envelope(n: int, lam: float, m: float, mean_run: float, seed: int = 0, *,
                  deadline_s: float = DEADLINE_S) -> Trace:
    """A bursty trace whose (Lambda, m, mean miss run length) approximate the targets."""
    return bursty(n, seed=seed, **envelope_params(lam, m, mean_run, deadline_s=deadline_s))
