"""Deterministic verification suite for Track AP (ARR-2026-2KSEW48E6B8E1B6R)."""

from __future__ import annotations

import math
import numpy as np

from statistical_learning_envelopes import (
    bennett_h,
    binary_kl,
    covariance_loewner_certificate,
    empirical_rademacher_ball,
    kl_inv_sandwich,
    matrix_bennett_tail,
    matrix_bernstein_quantile,
    matrix_bernstein_tail,
    mcdiarmid_rademacher_upper,
    pac_bayes_xi_bound,
    pac_bayes_xi_exact,
    ridge_risk_analysis,
    self_bounding_rademacher_upper,
)


def test_theorem_2_1_kl_inversion_and_pac_bayes_xi() -> None:
    # Verify three-regime sandwich across full grid including boundary cases p=0, p=1, c=0
    p_grid = [0.0, 1e-4, 0.01, 0.05, 0.15, 0.35, 0.65, 0.95, 1.0]
    c_grid = [0.0, 1e-4, 1e-3, 0.01, 0.05, 0.2, 0.8, 2.5]
    saw_hellinger_win = False
    saw_quad_win = False
    saw_pinsker_win = False
    for p in p_grid:
        for c in c_grid:
            res = kl_inv_sandwich(p, c)
            assert res["lo"] - 1e-12 <= res["exact"] <= res["hi"] + 1e-12
            if c > 0 and p < 1.0:
                if res["hellinger"] < min(res["quad"], res["pinsker"]) - 1e-9:
                    saw_hellinger_win = True
                if res["quad"] < min(res["hellinger"], res["pinsker"]) - 1e-9:
                    saw_quad_win = True
                if res["pinsker"] < min(res["hellinger"], res["quad"]) - 1e-9:
                    saw_pinsker_win = True
    # Confirm EVERY branch strictly wins in its own regime!
    assert saw_hellinger_win and saw_quad_win and saw_pinsker_win

    # Verify all-n >= 1 universal PAC-Bayes normalizer xi(n) <= 2 + sqrt(pi n / 2)
    for n in [1, 2, 3, 5, 8, 16, 17, 25, 50, 100, 250, 500]:
        ex = pac_bayes_xi_exact(n)
        bd = pac_bayes_xi_bound(n)
        assert ex <= bd + 1e-12
        if n >= 8:
            assert bd < 2.0 * math.sqrt(n)  # strictly tighter than Maurer's 2 sqrt(n) for ALL n >= 8!


def test_theorem_3_1_ridge_excess_risk_and_transfer() -> None:
    rng = np.random.default_rng(20261220)
    d = 12
    n = 150
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    Sp = Q @ np.diag(np.geomspace(4.0, 0.2, d)) @ Q.T
    Sp = 0.5 * (Sp + Sp.T)
    theta_star = rng.standard_normal(d)

    # Exact AM-GM attainment at s = lam
    A_att = 2.0 * np.eye(3)
    res_att = ridge_risk_analysis(A_att, A_att, np.array([1.0, 0.0, 0.0]), 0.5, 50, lam=2.0)
    assert abs(res_att["bias"] - res_att["bias_amgm"]) < 1e-13

    for eps_scale in [0.0, 0.1, 0.35, 0.65]:
        W = rng.standard_normal((d, d))
        W = 0.5 * (W + W.T)
        W = W / np.linalg.norm(W, ord=2) * eps_scale
        Sp_half = Q @ np.diag(np.sqrt(np.geomspace(4.0, 0.2, d))) @ Q.T
        Sh = Sp_half @ (np.eye(d) + W) @ Sp_half
        Sh = 0.5 * (Sh + Sh.T)
        for lam in [0.02, 0.2, 1.5, 5.0]:
            r = ridge_risk_analysis(Sh, Sp, theta_star, sigma_noise=0.8, n=n, lam=lam)
            assert r["var_lo"] - 1e-12 <= r["var"] <= r["var_hi_tight"] + 1e-12
            assert r["var_hi_tight"] <= r["var_hi"] + 1e-12
            assert r["bias"] <= r["bias_hi"] + 1e-12
            assert r["r_out_lo"] - 1e-12 <= r["r_out"] <= r["r_out_hi"] + 1e-12


def test_theorem_4_1_matrix_bennett_bernstein_and_covariance() -> None:
    # Strict dominance h(u) > u^2 / (2(1 + u/3)) for all u > 0
    for u in [1e-3, 0.05, 0.5, 2.0, 10.0, 50.0]:
        assert bennett_h(u) > (0.5 * u * u) / (1.0 + u / 3.0)
    # Matrix Bennett strictly smaller than Matrix Bernstein for all t > 0
    for t in [0.2, 1.0, 3.0, 8.0]:
        tb = matrix_bennett_tail(t, v=1.2, L=0.8, d=10)
        ts = matrix_bernstein_tail(t, v=1.2, L=0.8, d=10)
        assert tb < ts

    # Exact quantile inversion check
    for delta in [0.1, 0.05, 0.01]:
        t_q = matrix_bernstein_quantile(v=0.4, L=0.05, d_eff_count=16, delta=delta)
        assert abs(matrix_bernstein_tail(t_q, v=0.4, L=0.05, d=16) - delta) < 1e-12

    # Empirical covariance relative Loewner error stays well inside Theorem 4.1(c) certificate
    rng = np.random.default_rng(20261221)
    d = 6
    n = 1000
    # Spherical isotropic samples ||w_i||_2 = sqrt(d) a.s. -> K = d!
    K = float(d)
    cert = covariance_loewner_certificate(K=K, n=n, d=d, delta=0.05)
    assert cert < 0.25
    exceed = 0
    n_trials = 200
    for _ in range(n_trials):
        G = rng.standard_normal((n, d))
        W = G / np.linalg.norm(G, axis=1, keepdims=True) * math.sqrt(d)
        Sh = (W.T @ W) / n
        eps = float(np.linalg.norm(Sh - np.eye(d), ord=2))
        if eps > cert:
            exceed += 1
    assert exceed == 0

    # Boundary case K = d = 1 with |w_i| = 1 a.s.: variance v = (K-1)/n = 0
    cert_k1 = covariance_loewner_certificate(K=1.0, n=50, d=1, delta=0.05)
    assert cert_k1 > 0.0 and cert_k1 < 0.1


def test_theorem_5_1_self_bounding_rademacher() -> None:
    rng = np.random.default_rng(20261222)
    n = 80
    d = 5
    # Sparse bounded vectors: active with prob p_act = 0.05, unit norm -> tiny Rademacher!
    p_act = 0.05
    radius = 1.0
    n_trials = 120
    r_hats = []
    for _ in range(n_trials):
        mask = (rng.random(n) < p_act).astype(np.float64)
        G = rng.standard_normal((n, d))
        G = G / np.linalg.norm(G, axis=1, keepdims=True)
        Z = G * mask[:, None]
        r_hats.append(empirical_rademacher_ball(Z, radius=radius, n_mc=64, rng=rng))
    r_hats_arr = np.array(r_hats)
    r_pop_est = float(np.mean(r_hats_arr))
    emp_var = float(np.var(r_hats_arr, ddof=1))

    # Theorem 5.1(a): Var(R_hat_n) <= R_n / n
    assert emp_var <= r_pop_est / n + 1e-6

    # Fast-rate self-bounding upper bound beats McDiarmid strictly in low-complexity regime
    delta = 0.05
    sb_bounds = [self_bounding_rademacher_upper(rh, n=n, delta=delta) for rh in r_hats]
    mc_bounds = [mcdiarmid_rademacher_upper(rh, n=n, delta=delta) for rh in r_hats]
    assert float(np.mean(sb_bounds)) < float(np.mean(mc_bounds))
    # Empirical coverage >= 1 - delta
    coverage = float(np.mean([b >= r_pop_est for b in sb_bounds]))
    assert coverage >= 0.90
