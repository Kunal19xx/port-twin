"""Analytic queueing results for verification. Gist §7 Verification (M/M/c)."""
from __future__ import annotations

import math

import numpy as np


def _log_factorial(n: int) -> float:
    """ln(n!)."""
    return math.lgamma(n + 1.0)


def erlang_c(c: int, offered_load: float) -> float:
    """Probability of waiting P(W>0) for M/M/c with a=lambda/mu < c. Numerically stable (log-space)."""
    if c < 1:
        msg = f"erlang_c needs c >= 1, got {c}"
        raise ValueError(msg)
    rho = offered_load / c
    if rho >= 1.0:
        msg = f"erlang_c undefined for rho >= 1 (offered_load={offered_load}, c={c})"
        raise ValueError(msg)
    # Erlang C: P = N / (D + N) with N = a^c/(c!(1-rho)) and D = sum_{k<c} a^k/k! (log-space).
    # M/M/1 check: N = rho/(1-rho), D = 1 -> P = rho.
    log_a = math.log(offered_load) if offered_load > 0 else float("-inf")
    log_num = c * log_a - _log_factorial(c) - math.log1p(-rho)
    acc = float("-inf")
    for k in range(c):
        acc = float(np.logaddexp(acc, k * log_a - _log_factorial(k)))
    return float(math.exp(log_num - float(np.logaddexp(acc, log_num))))


def mmc_metrics(lam: float, mu: float, c: int) -> dict[str, float]:
    """{rho, p_wait, Lq, Wq, W, L}; ValueError if rho >= 1."""
    if lam <= 0.0 or mu <= 0.0:
        msg = f"lam and mu must be positive, got lam={lam}, mu={mu}"
        raise ValueError(msg)
    rho = lam / (c * mu)
    if rho >= 1.0:
        msg = f"unstable queue: rho={rho:.3f} >= 1"
        raise ValueError(msg)
    p_wait = erlang_c(c, lam / mu)
    lq = p_wait * rho / (1.0 - rho)  # Erlang-C: Lq = P_wait * rho/(1-rho)
    wq = lq / lam if lam > 0 else 0.0
    w = wq + 1.0 / mu
    return {"rho": rho, "p_wait": p_wait, "Lq": lq, "Wq": wq, "W": w, "L": lam * w}


def mdc_wq_approx(lam: float, mu: float, c: int, cv_service: float) -> float:
    """Allen-Cunneen approximation for M/G/c (used for lognormal-service checks)."""
    if c < 1 or mu <= 0.0:
        msg = f"invalid parameters: c={c}, mu={mu}"
        raise ValueError(msg)
    rho = lam / (c * mu)
    if rho >= 1.0:
        msg = f"unstable queue: rho={rho:.3f} >= 1"
        raise ValueError(msg)
    # Wq = rho^(sqrt(2(c+1))-1) / (c*mu*(1-rho)) * (Ca^2 + Cs^2)/2
    exponent = math.sqrt(2.0 * (c + 1.0)) - 1.0
    wq = (rho ** exponent) / (c * mu * (1.0 - rho)) * (cv_service ** 2 + 1.0) / 2.0
    return float(wq)
