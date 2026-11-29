"""
Non-Asymptotic PAC-Bayes KL-Inversion, Ridge Excess-Risk Transfer,
Matrix Bennett Concentration, and Self-Bounding Rademacher Envelopes
(Track AP — ARR-2026-2KSEW48E6B8E1B6R).

Author: Lluis Eriksson (Independent Researcher, Ostersund, Sweden)
License: MIT
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
from scipy import linalg as sla, optimize


# ---------------------------------------------------------------------------
# Theorem 2.1: Binary KL Inversion Sandwich & All-n PAC-Bayes Normalizer
# ---------------------------------------------------------------------------

def binary_kl(p: float, q: float) -> float:
    """Exact binary KL divergence kl(p || q) on [0, 1]^2."""
    if p < 0.0 or p > 1.0 or q < 0.0 or q > 1.0:
        raise ValueError("p and q must be in [0, 1]")
    if p == q:
        return 0.0
    if q == 0.0 or q == 1.0:
        return math.inf
    val = 0.0
    if p > 0.0:
        val += p * math.log(p / q)
    if p < 1.0:
        val += (1.0 - p) * math.log((1.0 - p) / (1.0 - q))
    return max(0.0, val)


def kl_inv_plus(p: float, c: float) -> float:
    """Exact upper inverse kl_+^{-1}(p, c) = sup{q in [p, 1] : kl(p || q) <= c}."""
    if c <= 0.0:
        return float(p)
    if p >= 1.0:
        return 1.0
    if p == 0.0:
        return 1.0 - math.exp(-c)
    hi = 1.0 - 1e-15
    if binary_kl(p, hi) <= c:
        return 1.0
    return float(optimize.brentq(lambda q: binary_kl(p, q) - c, p, hi, xtol=1e-14))


def kl_inv_sandwich(p: float, c: float) -> Dict[str, float]:
    """Theorem 2.1(a) exact two-sided three-regime sandwich for kl_+^{-1}(p, c)."""
    exact = kl_inv_plus(p, c)
    lo = (2.0 * p + c + math.sqrt(c * c + 4.0 * c * p * (1.0 - p))) / (2.0 * (1.0 + c))
    b_pinsker = p + math.sqrt(0.5 * c)
    b_quad = p + c + math.sqrt(2.0 * p * c + c * c)
    b_hellinger = (math.sqrt(p) + math.sqrt(c)) ** 2
    hi = min(1.0, b_pinsker, b_quad, b_hellinger)
    return {
        "exact": exact,
        "lo": lo,
        "hi": hi,
        "pinsker": min(1.0, b_pinsker),
        "quad": min(1.0, b_quad),
        "hellinger": min(1.0, b_hellinger),
    }


def pac_bayes_xi_exact(n: int) -> float:
    """Exact PAC-Bayes normalizer xi(n) = sum_{k=0}^n C(n,k) (k/n)^k (1-k/n)^{n-k}."""
    total = 2.0  # k = 0 and k = n
    for k in range(1, n):
        log_term = (
            math.lgamma(n + 1)
            - math.lgamma(k + 1)
            - math.lgamma(n - k + 1)
            + k * math.log(k / n)
            + (n - k) * math.log((n - k) / n)
        )
        total += math.exp(log_term)
    return total


def pac_bayes_xi_bound(n: int) -> float:
    """Theorem 2.1(b) universal all-n >= 1 ceiling 2 + sqrt(pi * n / 2)."""
    return 2.0 + math.sqrt(0.5 * math.pi * n)


# ---------------------------------------------------------------------------
# Theorem 3.1: Ridge Excess-Risk Sandwich & Covariance-Perturbation Transfer
# ---------------------------------------------------------------------------

def ridge_risk_analysis(
    Sigma_hat: np.ndarray,
    Sigma_pop: np.ndarray,
    theta_star: np.ndarray,
    sigma_noise: float,
    n: int,
    lam: float,
) -> Dict[str, float]:
    """Compute exact fixed-design ridge bias/variance, Theorem 3.1(a) sandwiches,
    and Theorem 3.1(b) out-of-sample Loewner transfer bounds."""
    Sh = 0.5 * (Sigma_hat + Sigma_hat.T)
    Sp = 0.5 * (Sigma_pop + Sigma_pop.T)
    d = Sh.shape[0]
    ev, U = np.linalg.eigh(Sh)
    ev = np.maximum(ev, 0.0)
    rank = int(np.sum(ev > 1e-12))
    s_max = float(np.max(ev)) if ev.size else 0.0

    # Exact fixed-design bias & variance
    inv_reg = U @ np.diag(1.0 / (ev + lam)) @ U.T
    A_bias = (lam * lam) * (inv_reg @ Sh @ inv_reg)
    bias = float(theta_star @ (A_bias @ theta_star))
    var = float((sigma_noise ** 2 / n) * np.sum((ev / (ev + lam)) ** 2))
    r_in = bias + var
    d_eff = float(np.sum(ev / (ev + lam)))

    # Theorem 3.1(a) bounds
    var_lo = (sigma_noise ** 2 / n) * (d_eff ** 2) / max(rank, 1)
    var_hi_tight = (sigma_noise ** 2 / n) * (s_max / (s_max + lam)) * d_eff
    var_hi = (sigma_noise ** 2 / n) * d_eff
    bias_amgm = 0.25 * lam * float(theta_star @ theta_star)
    # Pseudoinverse term when theta_star in range(Sigma_hat)
    proj_coords = U.T @ theta_star
    if np.all(ev > 1e-12):
        bias_pinv = (lam * lam) * float(np.sum((proj_coords ** 2) / ev))
        bias_hi = min(bias_amgm, bias_pinv)
    else:
        bias_pinv = math.inf
        bias_hi = bias_amgm

    # Exact out-of-sample excess risk E[||Sigma^{1/2}(theta_hat - theta_*)||_2^2]
    # theta_hat - theta_* = -lam (Sh + lam I)^{-1} theta_* + (Sh + lam I)^{-1} (1/n) X^T eps
    # E[(1/n) X^T eps ((1/n) X^T eps)^T] = (sigma^2 / n) Sh
    b_vec = -lam * (inv_reg @ theta_star)
    out_bias = float(b_vec @ (Sp @ b_vec))
    out_var = float((sigma_noise ** 2 / n) * np.trace(Sp @ inv_reg @ Sh @ inv_reg))
    r_out = out_bias + out_var

    Sp_inv_sqrt = sla.inv(sla.sqrtm(Sp)).real
    Sp_inv_sqrt = 0.5 * (Sp_inv_sqrt + Sp_inv_sqrt.T)
    eps_mat = Sp_inv_sqrt @ (Sh - Sp) @ Sp_inv_sqrt
    eps_mat = 0.5 * (eps_mat + eps_mat.T)
    eps_rel = float(np.linalg.norm(eps_mat, ord=2))

    r_out_lo = r_in / (1.0 + eps_rel)
    r_out_hi = r_in / (1.0 - eps_rel) if eps_rel < 1.0 else math.inf

    return {
        "bias": bias,
        "var": var,
        "r_in": r_in,
        "d_eff": d_eff,
        "var_lo": var_lo,
        "var_hi_tight": var_hi_tight,
        "var_hi": var_hi,
        "bias_amgm": bias_amgm,
        "bias_pinv": bias_pinv,
        "bias_hi": bias_hi,
        "r_out": r_out,
        "eps_rel": eps_rel,
        "r_out_lo": r_out_lo,
        "r_out_hi": r_out_hi,
    }


# ---------------------------------------------------------------------------
# Theorem 4.1: Matrix Bennett vs Matrix Bernstein & Covariance Certificate
# ---------------------------------------------------------------------------

def bennett_h(u: float) -> float:
    """Bennett function h(u) = (1 + u) log(1 + u) - u for u >= 0."""
    if u <= 0.0:
        return 0.0
    return (1.0 + u) * math.log1p(u) - u


def matrix_bennett_tail(t: float, v: float, L: float, d: int) -> float:
    """Theorem 4.1(b) Matrix Bennett tail d * exp(-(v/L^2) h(L t / v))."""
    if t <= 0.0:
        return min(1.0, float(d))
    if v <= 0.0:
        return 0.0
    return float(d) * math.exp(-(v / (L * L)) * bennett_h(L * t / v))


def matrix_bernstein_tail(t: float, v: float, L: float, d: int) -> float:
    """Theorem 4.1(a) Matrix Bernstein tail d * exp(-t^2 / (2(v + L t / 3)))."""
    if t <= 0.0:
        return min(1.0, float(d))
    return float(d) * math.exp(-(0.5 * t * t) / (v + L * t / 3.0))


def matrix_bernstein_quantile(v: float, L: float, d_eff_count: int, delta: float) -> float:
    """Closed-form Matrix Bernstein quantile inversion for failure prob delta."""
    log_term = math.log(d_eff_count / delta)
    return (L / 3.0) * log_term + math.sqrt(((L / 3.0) * log_term) ** 2 + 2.0 * v * log_term)


def covariance_loewner_certificate(K: float, n: int, d: int, delta: float) -> float:
    """Theorem 4.1(c) high-probability relative Loewner covariance error bound."""
    L = K / n
    v = max(K - 1.0, 0.0) / n
    return matrix_bernstein_quantile(v=v, L=L, d_eff_count=2 * d, delta=delta)


# ---------------------------------------------------------------------------
# Theorem 5.1: Self-Bounding Rademacher Concentration & Generalization
# ---------------------------------------------------------------------------

def self_bounding_rademacher_upper(r_hat: float, n: int, delta: float) -> float:
    """Theorem 5.1(a) fast-rate self-bounding upper bound on population R_n(F)
    from empirical Rademacher complexity R_hat_n(F)."""
    c = math.log(1.0 / delta) / n
    return r_hat + c + math.sqrt(2.0 * r_hat * c + c * c)


def mcdiarmid_rademacher_upper(r_hat: float, n: int, delta: float) -> float:
    """Classical McDiarmid upper bound R_hat_n(F) + sqrt(log(1/delta) / (2 n))."""
    return r_hat + math.sqrt(math.log(1.0 / delta) / (2.0 * n))


def empirical_rademacher_ball(Z: np.ndarray, radius: float, n_mc: int, rng: np.random.Generator) -> float:
    """Exact/MC empirical Rademacher complexity for linear class ||w||_2 <= radius,
    f_w(z) = <w, z> in [-1, 1] (||z||_2 * radius <= 1).
    Notice: sup_{||w||<=R} (1/n) sum sigma_i <w, z_i> = (R / n) ||sum sigma_i z_i||_2!"""
    n = Z.shape[0]
    signs = rng.choice([-1.0, 1.0], size=(n_mc, n))
    sums = signs @ Z  # shape (n_mc, d)
    norms = np.linalg.norm(sums, axis=1)
    return float((radius / n) * np.mean(norms))
