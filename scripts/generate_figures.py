"""Generate publication figures and exact verification metrics for Track AP."""

from __future__ import annotations

import json
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from statistical_learning_envelopes import (
    covariance_loewner_certificate,
    empirical_rademacher_ball,
    kl_inv_sandwich,
    matrix_bennett_tail,
    matrix_bernstein_tail,
    mcdiarmid_rademacher_upper,
    pac_bayes_xi_bound,
    pac_bayes_xi_exact,
    ridge_risk_analysis,
    self_bounding_rademacher_upper,
)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 7.9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})


def main() -> None:
    fig_dir = ROOT / "figures"
    res_dir = ROOT / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    # ------------------------------------------------------------------
    # Figure 1: (a) Three-regime binary KL inversion sandwich (c = 0.08)
    #           (b) Out-of-sample ridge excess-risk Loewner transfer & bounds
    # ------------------------------------------------------------------
    c_val = 0.08
    ps = np.linspace(0.0, 0.70, 141)
    ex_kl, lo_kl, pin_kl, quad_kl, hel_kl, min_kl = [], [], [], [], [], []
    for p in ps:
        r = kl_inv_sandwich(float(p), c_val)
        ex_kl.append(r["exact"])
        lo_kl.append(r["lo"])
        pin_kl.append(r["pinsker"])
        quad_kl.append(r["quad"])
        hel_kl.append(r["hellinger"])
        min_kl.append(r["hi"])

    r_p0 = kl_inv_sandwich(0.0, c_val)
    r_p05 = kl_inv_sandwich(0.05, c_val)
    r_p35 = kl_inv_sandwich(0.35, c_val)
    summary["thm21"] = {
        "c": c_val,
        "p0": r_p0,
        "p05": r_p05,
        "p35": r_p35,
        "xi_n100_exact": pac_bayes_xi_exact(100),
        "xi_n100_bound": pac_bayes_xi_bound(100),
        "xi_n100_maurer": 2.0 * math.sqrt(100),
    }

    # Panel (b): Ridge excess risk across lambda with eps = 0.25
    rng1 = np.random.default_rng(20261224)
    d_r, n_r = 16, 200
    Q_r, _ = np.linalg.qr(rng1.standard_normal((d_r, d_r)))
    sp_eigs = np.geomspace(5.0, 0.25, d_r)
    Sp = Q_r @ np.diag(sp_eigs) @ Q_r.T
    Sp = 0.5 * (Sp + Sp.T)
    W_r = rng1.standard_normal((d_r, d_r))
    W_r = 0.5 * (W_r + W_r.T)
    W_r = W_r / np.linalg.norm(W_r, ord=2) * 0.25
    Sp_half = Q_r @ np.diag(np.sqrt(sp_eigs)) @ Q_r.T
    Sh = Sp_half @ (np.eye(d_r) + W_r) @ Sp_half
    Sh = 0.5 * (Sh + Sh.T)
    theta_star = rng1.standard_normal(d_r)
    theta_star /= np.linalg.norm(theta_star)

    lams = np.geomspace(0.01, 6.0, 45)
    r_in_v, r_out_v, r_lo_v, r_hi_v, bv_hi_v = [], [], [], [], []
    for lam in lams:
        rr = ridge_risk_analysis(Sh, Sp, theta_star, sigma_noise=1.0, n=n_r, lam=float(lam))
        r_in_v.append(rr["r_in"])
        r_out_v.append(rr["r_out"])
        r_lo_v.append(rr["r_out_lo"])
        r_hi_v.append(rr["r_out_hi"])
        bv_hi_v.append((rr["bias_hi"] + rr["var_hi_tight"]) / (1.0 - rr["eps_rel"]))

    idx_opt = int(np.argmin(r_out_v))
    summary["thm31"] = {
        "d": d_r,
        "n": n_r,
        "eps_rel": 0.25,
        "lam_opt": float(lams[idx_opt]),
        "r_in_opt": float(r_in_v[idx_opt]),
        "r_out_opt": float(r_out_v[idx_opt]),
        "r_out_lo_opt": float(r_lo_v[idx_opt]),
        "r_out_hi_opt": float(r_hi_v[idx_opt]),
        "bv_hi_opt": float(bv_hi_v[idx_opt]),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    ax1.plot(ps, pin_kl, "--", color="#7f7f7f", lw=1.5, label=r"Pinsker $p + \sqrt{c/2}$")
    ax1.plot(ps, quad_kl, "-.", color="#d62728", lw=1.5, label=r"Quadratic $p + c + \sqrt{2pc+c^2}$")
    ax1.plot(ps, hel_kl, ":", color="#ff7f0e", lw=1.8, label=r"Hellinger $(\sqrt{p}+\sqrt{c})^2$")
    ax1.plot(ps, min_kl, "-", color="#1f77b4", lw=2.0, label=r"Thm. 2.1(a) 3-regime upper envelope")
    ax1.plot(ps, ex_kl, "-", color="#2ca02c", lw=2.0, label=r"Exact $\mathrm{kl}_+^{-1}(p,c)$")
    ax1.plot(ps, lo_kl, "--", color="#2ca02c", lw=1.4, label=r"Thm. 2.1(a) $\chi^2$ lower envelope")
    ax1.set_title(r"(a) Three-Regime Binary KL-Inversion Sandwich ($c=0.08$)")
    ax1.set_xlabel("Empirical risk $p$")
    ax1.set_ylabel(r"Population risk bound $q$")
    ax1.set_ylim(0.0, 1.03)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)

    ax2.loglog(lams, bv_hi_v, "-.", color="#7f7f7f", lw=1.5, label=r"Thm. 3.1(a,b) closed-form ceiling")
    ax2.loglog(lams, r_hi_v, "--", color="#d62728", lw=1.7, label=r"Thm. 3.1(b) $\mathcal{R}_{\mathrm{in}}/(1-\epsilon)$")
    ax2.loglog(lams, r_out_v, "-", color="#1f77b4", lw=2.0, label=r"Exact out-of-sample $\mathcal{R}_{\mathrm{out}}(\lambda)$")
    ax2.loglog(lams, r_in_v, ":", color="#444444", lw=1.5, label=r"Exact in-sample $\mathcal{R}_{\mathrm{in}}(\lambda)$")
    ax2.loglog(lams, r_lo_v, "--", color="#2ca02c", lw=1.7, label=r"Thm. 3.1(b) $\mathcal{R}_{\mathrm{in}}/(1+\epsilon)$")
    ax2.set_title(r"(b) Ridge Excess-Risk Loewner Transfer ($\epsilon=0.25$)")
    ax2.set_xlabel(r"Regularization $\lambda$")
    ax2.set_ylabel("Excess risk")
    ax2.legend(loc="upper center", frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_pacbayes_ridge.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig1_pacbayes_ridge.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: (a) Matrix Bennett vs Matrix Bernstein super-Bernstein tail
    #           (b) Self-bounding Rademacher vs McDiarmid across sample size n
    # ------------------------------------------------------------------
    v_mb, L_mb, d_mb = 1.0, 1.0, 10
    ts = np.linspace(0.5, 14.0, 60)
    ben_tails = [matrix_bennett_tail(float(t), v_mb, L_mb, d_mb) for t in ts]
    ber_tails = [matrix_bernstein_tail(float(t), v_mb, L_mb, d_mb) for t in ts]

    # Also covariance Loewner certificate at d=6, K=6, delta=0.05 across n
    cert_n1000 = covariance_loewner_certificate(K=6.0, n=1000, d=6, delta=0.05)
    summary["thm41"] = {
        "v": v_mb,
        "L": L_mb,
        "d": d_mb,
        "t10_bennett": matrix_bennett_tail(10.0, v_mb, L_mb, d_mb),
        "t10_bernstein": matrix_bernstein_tail(10.0, v_mb, L_mb, d_mb),
        "ratio_t10": matrix_bernstein_tail(10.0, v_mb, L_mb, d_mb) / matrix_bennett_tail(10.0, v_mb, L_mb, d_mb),
        "cov_cert_d6_n1000_delta005": cert_n1000,
    }

    # Panel (b): Self-bounding Rademacher vs McDiarmid across n
    rng2 = np.random.default_rng(20261225)
    ns_rad = [50, 100, 200, 400, 800, 1600]
    p_act = 0.04
    d_rad = 4
    delta_rad = 0.05
    pop_r, sb_r, mc_r = [], [], []
    for n_cur in ns_rad:
        draws = []
        for _ in range(40):
            mask = (rng2.random(n_cur) < p_act).astype(np.float64)
            G = rng2.standard_normal((n_cur, d_rad))
            G = G / np.linalg.norm(G, axis=1, keepdims=True)
            Z = G * mask[:, None]
            draws.append(empirical_rademacher_ball(Z, radius=1.0, n_mc=48, rng=rng2))
        mean_rh = float(np.mean(draws))
        pop_r.append(mean_rh)
        sb_r.append(float(np.mean([self_bounding_rademacher_upper(rh, n_cur, delta_rad) for rh in draws])))
        mc_r.append(float(np.mean([mcdiarmid_rademacher_upper(rh, n_cur, delta_rad) for rh in draws])))

    summary["thm51"] = {
        "ns": ns_rad,
        "pop_r": pop_r,
        "sb_r": sb_r,
        "mc_r": mc_r,
        "gain_n1600": mc_r[-1] / sb_r[-1],
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    ax1.semilogy(ts, ber_tails, "--", color="#7f7f7f", lw=1.8, label=r"Matrix Bernstein $d\exp(-\frac{t^2/2}{v+Lt/3})$")
    ax1.semilogy(ts, ben_tails, "-", color="#1f77b4", lw=2.0, label=r"Thm. 4.1(a) Matrix Bennett $d\exp(-\frac{v}{L^2}h(\frac{Lt}{v}))$")
    ax1.set_title(r"(a) Matrix Bennett vs. Bernstein ($v=1, L=1, d=10$)")
    ax1.set_xlabel("Deviation threshold $t$")
    ax1.set_ylabel("Tail probability bound")
    ax1.set_ylim(1e-12, 10.0)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92)

    ax2.loglog(ns_rad, mc_r, "--^", color="#7f7f7f", lw=1.7, ms=5.0, label=r"McDiarmid $\widehat{\mathfrak{R}}_n + \sqrt{\frac{\ln(1/\delta)}{2n}}$")
    ax2.loglog(ns_rad, sb_r, "-s", color="#1f77b4", lw=2.0, ms=5.2, label=r"Thm. 5.1(b) self-bounding ceiling")
    ax2.loglog(ns_rad, pop_r, "-o", color="#2ca02c", lw=1.9, ms=5.0, label=r"Empirical mean $\widehat{\mathfrak{R}}_n(\mathcal{F})$ ($p_{\mathrm{act}}=0.04$)")
    ax2.set_title(r"(b) Self-Bounding vs. McDiarmid Rademacher ($\delta=0.05$)")
    ax2.set_xlabel("Sample size $n$")
    ax2.set_ylabel(r"Rademacher complexity bound")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_matrix_rademacher.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig2_matrix_rademacher.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    (res_dir / "verification_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print("TRACK_AP_FIGURES_AND_SUMMARY_OK")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
