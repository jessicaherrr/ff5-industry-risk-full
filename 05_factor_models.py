"""Step 5: Factor models, covariance rebuild, and 3-factor vs. 5-factor tests (H2).

Purpose
    H2: regress all 49 industries on the Fama-French factors, rebuild the covariance
    matrix as Sigma_hat = B F B' + D, and compare it with the sample covariance S.
    Compare the 3-factor model (Mkt-RF, SMB, HML) with the 5-factor model, both per
    industry (partial F-tests) and for all industries at once (multivariate LRT),
    and benchmark both against PCA with the same number of factors (2 x 2 table).
    Appendix: residual diagnostics, Newey-West standard errors, PCA of residuals,
    and the GRS test of zero intercepts.

Inputs
    data/processed/monthly_panel.csv
    data/processed/ff3_official.csv      (robustness check only)

Outputs
    figures/h2_*.png                     5 figures
    results/factor_exposures.csv         alphas, betas, SEs, 95% CIs, R-squared (5F)
    results/h2_r2_comparison.csv         R-squared and partial F-tests by industry
    results/h2_cov_fit.csv               covariance-fit metrics for every model
    results/h2_cov_fit_2x2.csv           the 2 x 2 table (PCA vs. FF, 3 vs. 5 factors)
    results/h2_tests.csv                 multivariate LRT and GRS tests
    results/h2_vif.csv, results/h2_newey_west.csv, results/h2_residual_pc1.csv
    results/h2_key_numbers.csv / .md     key numbers

Run
    python 05_factor_models.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor

import utils
from utils import BLUE, DIVERGING, ORANGE, label_axes, save_figure

ALPHA = 0.05
NEWEY_WEST_LAGS = 12


# ---- Regression ------------------------------------------------------------
def fit_ols(Y, X):
    """Multivariate multiple regression of Y (n x m) on [1, X] (n x (r+1)).

    Every industry has the same regressors, so OLS industry by industry equals
    the multivariate least-squares estimate (Johnson & Wichern, Section 7.7).
    """
    Z = np.column_stack([np.ones(len(X)), X.to_numpy()])      # n x (r+1) design
    n, p = Z.shape
    ZtZ_inv = np.linalg.inv(Z.T @ Z)
    coef = ZtZ_inv @ Z.T @ Y.to_numpy()                       # (r+1) x m
    resid = Y.to_numpy() - Z @ coef                           # n x m residuals
    sse = (resid ** 2).sum(axis=0)
    sst = ((Y - Y.mean()) ** 2).sum().to_numpy()
    s2 = sse / (n - p)                                        # residual variance, df n - r - 1
    se = np.sqrt(np.outer(np.diag(ZtZ_inv), s2))              # (r+1) x m standard errors
    return {
        "coef": coef, "resid": resid, "sse": sse, "s2": s2, "se": se,
        "r2": 1 - sse / sst,
        "adj_r2": 1 - (sse / (n - p)) / (sst / (n - 1)),
        "n": n, "p": p, "factors": list(X.columns), "industries": list(Y.columns),
    }


def exposure_table(fit):
    """Alphas, betas, standard errors and 95% CIs, one row per industry."""
    t_crit = stats.t.ppf(1 - ALPHA / 2, fit["n"] - fit["p"])
    names = ["alpha"] + fit["factors"]
    table = pd.DataFrame(index=pd.Index(fit["industries"], name="industry"))
    for i, name in enumerate(names):
        table[name] = fit["coef"][i]
    for i, name in enumerate(names):
        table[f"se_{name}"] = fit["se"][i]
        table[f"ci_low_{name}"] = fit["coef"][i] - t_crit * fit["se"][i]
        table[f"ci_high_{name}"] = fit["coef"][i] + t_crit * fit["se"][i]
    table["r2"] = fit["r2"]
    table["adj_r2"] = fit["adj_r2"]
    return table


# ---- Covariance rebuild and fit metrics -------------------------------------
def factor_model_cov(fit, X):
    """Sigma_hat = B F B' + D for a fitted factor model."""
    B = fit["coef"][1:].T             # B: m x r factor exposures (49 x 5 or 49 x 3)
    F = X.cov().to_numpy()            # F: r x r factor covariance (ddof = 1)
    D = np.diag(fit["s2"])            # D: diagonal residual variances (ddof = n - r - 1)
    return B @ F @ B.T + D


def pca_model_cov(S, k):
    """k-component PCA covariance with the diagonal matched exactly.

    Sigma_k = E_k Lambda_k E_k' + diag(S - E_k Lambda_k E_k').
    """
    values, vectors = utils.pca_eigen(S)
    common = vectors[:, :k] @ np.diag(values[:k]) @ vectors[:, :k].T
    return common + np.diag(np.diag(S - common))


def cov_fit_metrics(Sigma_hat, S):
    """Compare a model covariance with S using off-diagonal elements only.

    The diagonal is (almost) matched by construction, so including it would make
    every model look good.
    """
    S = np.asarray(S)
    implied_corr = utils.off_diagonal(utils.cov_to_corr(Sigma_hat))
    sample_corr = utils.off_diagonal(utils.cov_to_corr(S))
    gap = Sigma_hat - S
    np.fill_diagonal(gap, 0)
    S_off = S.copy()
    np.fill_diagonal(S_off, 0)
    return {
        "corr_implied_vs_sample": np.corrcoef(implied_corr, sample_corr)[0, 1],
        "mae_corr": np.mean(np.abs(implied_corr - sample_corr)),
        "rel_frobenius_offdiag_cov": np.linalg.norm(gap) / np.linalg.norm(S_off),
        "max_rel_diag_error": np.max(np.abs(np.diag(Sigma_hat) - np.diag(S)) / np.diag(S)),
    }


# ---- Tests -----------------------------------------------------------------
def partial_f_tests(fit_reduced, fit_full):
    """Per-industry partial F-test of the extra factors in the full model."""
    n, p_full = fit_full["n"], fit_full["p"]
    extra = p_full - fit_reduced["p"]                       # 2 extra factors (RMW, CMA)
    F = ((fit_reduced["sse"] - fit_full["sse"]) / extra) / (fit_full["sse"] / (n - p_full))
    return F, stats.f.sf(F, extra, n - p_full), (extra, n - p_full)


def multivariate_lrt(fit_reduced, fit_full):
    """Likelihood ratio test for all industries at once (Johnson & Wichern 7.7).

    Lambda = |Sigma_hat_full| / |Sigma_hat_reduced| with MLE residual covariances
    (divided by n). Statistic: -[n - r - 1 - (m - r + q + 1)/2] ln(Lambda),
    chi-square with m (r - q) df.
    """
    n = fit_full["n"]
    m = fit_full["resid"].shape[1]
    r, q = fit_full["p"] - 1, fit_reduced["p"] - 1
    # numpy 2 with Apple's Accelerate library raises false divide/overflow flags in
    # slogdet. We checked the result against eigenvalues and a Cholesky factor (they
    # agree to 13 digits), so these flags are silenced here only.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        _, logdet_full = np.linalg.slogdet(fit_full["resid"].T @ fit_full["resid"] / n)
        _, logdet_reduced = np.linalg.slogdet(fit_reduced["resid"].T @ fit_reduced["resid"] / n)
    log_lambda = logdet_full - logdet_reduced
    statistic = -(n - r - 1 - (m - r + q + 1) / 2) * log_lambda
    df = m * (r - q)
    return {"log_wilks_lambda": log_lambda, "lrt_statistic": statistic,
            "lrt_df": df, "lrt_p_value": stats.chi2.sf(statistic, df)}


def grs_test(fit, X):
    """Gibbons-Ross-Shanken test that all N intercepts are zero.

    GRS = (T/N) ((T-N-L)/(T-L-1)) (a' Sigma^-1 a) / (1 + mu' Omega^-1 mu) ~ F(N, T-N-L).
    """
    T, N, L = fit["n"], fit["resid"].shape[1], X.shape[1]
    a = fit["coef"][0]                                         # a: N intercepts
    Sigma = fit["resid"].T @ fit["resid"] / (T - L - 1)        # residual covariance
    mu = X.mean().to_numpy()                                   # factor means
    Omega = X.cov().to_numpy()                                 # factor covariance (ddof = 1)
    quad_alpha = a @ np.linalg.solve(Sigma, a)
    quad_mu = mu @ np.linalg.solve(Omega, mu)
    grs = (T / N) * ((T - N - L) / (T - L - 1)) * quad_alpha / (1 + quad_mu)
    return {"grs": grs, "df1": N, "df2": T - N - L, "p_value": stats.f.sf(grs, N, T - N - L)}


# ---- Appendix diagnostics ---------------------------------------------------
def vif_table(X):
    """Variance inflation factor of each factor (constant included in the design)."""
    Z = sm.add_constant(X)
    values = [variance_inflation_factor(Z.to_numpy(), i + 1) for i in range(X.shape[1])]
    return pd.Series(values, index=X.columns, name="vif")


def newey_west_comparison(Y, X, lags=NEWEY_WEST_LAGS):
    """Usual vs. Newey-West standard errors for every exposure (49 x 5 pairs)."""
    Z = sm.add_constant(X)
    rows = []
    for name in Y.columns:
        usual = sm.OLS(Y[name], Z).fit()
        hac = sm.OLS(Y[name], Z).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
        for factor in X.columns:
            rows.append({
                "industry": name, "factor": factor, "beta": usual.params[factor],
                "se_usual": usual.bse[factor], "se_newey_west": hac.bse[factor],
                "p_usual": usual.pvalues[factor], "p_newey_west": hac.pvalues[factor],
            })
    table = pd.DataFrame(rows)
    table["se_ratio"] = table["se_newey_west"] / table["se_usual"]
    return table


def residual_pca(fit):
    """Share of residual variance explained by the first residual PC, and its loadings."""
    resid_cov = np.cov(fit["resid"], rowvar=False)
    values, vectors = utils.pca_eigen(resid_cov)
    loadings = pd.Series(vectors[:, 0], index=fit["industries"], name="residual_pc1")
    return values[0] / values.sum(), values[1] / values.sum(), loadings


def cov_fit_numbers(cov_fit):
    """Flatten the covariance-fit table into key numbers with short model names."""
    short_names = {
        "FF5": "ff5", "FF3 (nested, from 5-factor file)": "ff3",
        "FF3 (official 3-factor file)": "ff3_official", "PCA5": "pca5", "PCA3": "pca3",
    }
    numbers = {}
    for model, short in short_names.items():
        for metric in ["corr_implied_vs_sample", "mae_corr", "rel_frobenius_offdiag_cov"]:
            numbers[f"{metric}_{short}"] = cov_fit.loc[model, metric]
    return numbers


# ---- Figures ---------------------------------------------------------------
def plot_corr_comparison(sample, implied, residual, order):
    """Sample, model-implied and residual correlations side by side (same order, scale)."""
    # constrained layout keeps one shared colorbar without a gap under the title
    fig, axes = plt.subplots(1, 3, figsize=(20, 7.2), layout="constrained")
    panels = [(sample, "Sample correlation"),
              (implied, "5-factor implied correlation"),
              (residual, "Residual correlation (5-factor)")]
    for ax, (matrix, title) in zip(axes, panels):
        data = pd.DataFrame(matrix, index=sample.index, columns=sample.columns).loc[order, order]
        image = ax.imshow(data, cmap=DIVERGING, vmin=-1, vmax=1)
        ax.set_xticks(range(len(order)), order, rotation=90, fontsize=5)
        ax.set_yticks(range(len(order)), order, fontsize=5)
        ax.grid(False)
        label_axes(ax, title, "Industry", "Industry")
    fig.colorbar(image, ax=axes, shrink=0.75, label="Pearson correlation (unitless)")
    fig.suptitle("Sample vs. five-factor model correlations (49 industries, same order and scale)",
                 fontweight="bold")
    return save_figure(fig, "h2_corr_sample_implied_residual")


def plot_exposures(table, factors):
    """Five-factor exposures with 95% CIs, one panel per factor."""
    order = table["Mkt-RF"].sort_values().index
    fig, axes = plt.subplots(1, len(factors), figsize=(16, 10), sharey=True)
    for ax, factor in zip(axes, factors):
        rows = table.loc[order]
        ax.errorbar(rows[factor], range(len(order)),
                    xerr=[rows[factor] - rows[f"ci_low_{factor}"],
                          rows[f"ci_high_{factor}"] - rows[factor]],
                    fmt="o", color=BLUE, ecolor="#9dc8f7", markersize=3, lw=1.5)
        ax.axvline(0, color="#999999", lw=0.8)
        ax.set_yticks(range(len(order)), order, fontsize=7)
        label_axes(ax, factor, "Exposure (beta, unitless)", "")
    axes[0].set_ylabel("Industry (sorted by market beta)")
    fig.suptitle("Five-factor exposures with 95% confidence intervals", fontweight="bold")
    return save_figure(fig, "h2_exposures_ci")


def plot_r2_comparison(r2_table, alpha_bonf):
    """R-squared of the 3-factor vs. 5-factor model, by industry."""
    significant = r2_table["partial_f_p"] < alpha_bonf
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(r2_table.loc[~significant, "r2_3f"], r2_table.loc[~significant, "r2_5f"],
               color=BLUE, s=25, label="Partial F not significant (Bonferroni)")
    ax.scatter(r2_table.loc[significant, "r2_3f"], r2_table.loc[significant, "r2_5f"],
               color=ORANGE, s=25, marker="D", label="Partial F significant (Bonferroni)")
    gain = (r2_table["r2_5f"] - r2_table["r2_3f"]).sort_values(ascending=False)
    for name in gain.index[:6]:
        ax.annotate(name, (r2_table.loc[name, "r2_3f"], r2_table.loc[name, "r2_5f"]),
                    fontsize=8, xytext=(4, -3), textcoords="offset points")
    low, high = r2_table[["r2_3f", "r2_5f"]].min().min(), 1
    ax.plot([low, high], [low, high], color="#999999", lw=1, label="Equal R-squared")
    ax.legend(loc="lower right", fontsize=8)
    label_axes(ax, "R-squared by industry: 3-factor vs. 5-factor model",
               "R-squared, 3-factor model (share of variance)",
               "R-squared, 5-factor model (share of variance)")
    return save_figure(fig, "h2_r2_3f_vs_5f")


def plot_residual_qq(fit, names):
    """Normal Q-Q plots of standardized 5-factor residuals for two industries."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, name in zip(axes, names):
        j = fit["industries"].index(name)
        z = fit["resid"][:, j] / np.sqrt(fit["s2"][j])
        theoretical, ordered = stats.probplot(z, dist="norm", fit=False)
        ax.scatter(theoretical, ordered, s=8, color=BLUE, alpha=0.6)
        limit = [theoretical.min(), theoretical.max()]
        ax.plot(limit, limit, color=ORANGE, lw=1.5)
        label_axes(ax, f"{name} (R-squared {fit['r2'][j]:.2f})",
                   "Normal quantile (SD units)", "Standardized residual (SD units)")
    fig.suptitle("Q-Q plots of five-factor regression residuals", fontweight="bold")
    return save_figure(fig, "h2_residual_qq")


def plot_residual_pc1(loadings, share):
    """Loadings of the first PC of the five-factor residuals."""
    data = loadings.sort_values()
    fig, ax = plt.subplots(figsize=(12, 4.5))
    colors = np.where(data > 0, ORANGE, BLUE)
    ax.bar(range(len(data)), data, color=colors)
    ax.set_xticks(range(len(data)), data.index, rotation=90, fontsize=7)
    ax.axhline(0, color="#999999", lw=0.8)
    label_axes(ax, f"First PC of the five-factor residuals ({share:.1%} of residual variance)",
               "Industry", "Eigenvector loading (unitless)")
    return save_figure(fig, "h2_residual_pc1_loadings")


# ---- Main ------------------------------------------------------------------
def main():
    utils.set_plot_style()
    Y, X = utils.split_panel(utils.load_panel())
    X3 = X[utils.FACTORS_3]
    ff3_official = utils.load_ff3_official()[utils.FACTORS_3]
    n, m = Y.shape
    S = Y.cov().to_numpy()                                    # S: 49 x 49 sample covariance

    # 1. Five-factor multivariate regression
    fit5 = fit_ols(Y, X)
    exposures = exposure_table(fit5)
    utils.save_table(exposures, "factor_exposures")
    plot_exposures(exposures, utils.FACTORS)

    # 2. Rebuild the covariance and compare with S
    fit3 = fit_ols(Y, X3)
    fit3_official = fit_ols(Y, ff3_official)
    models = {
        "FF5": factor_model_cov(fit5, X),
        "FF3 (nested, from 5-factor file)": factor_model_cov(fit3, X3),
        "FF3 (official 3-factor file)": factor_model_cov(fit3_official, ff3_official),
        "PCA5": pca_model_cov(S, 5),
        "PCA3": pca_model_cov(S, 3),
    }
    cov_fit = pd.DataFrame({name: cov_fit_metrics(cov, S) for name, cov in models.items()}).T
    cov_fit.index.name = "model"
    utils.save_table(cov_fit, "h2_cov_fit")

    sample_corr = Y.corr()
    order = utils.cluster_order(sample_corr)
    residual_corr = np.corrcoef(fit5["resid"], rowvar=False)
    plot_corr_comparison(sample_corr, utils.cov_to_corr(models["FF5"]), residual_corr, order)

    # 3. Three-factor vs. five-factor (nested)
    F_stat, p_values, f_df = partial_f_tests(fit3, fit5)
    alpha_bonf = ALPHA / m
    r2_table = pd.DataFrame({
        "r2_3f": fit3["r2"], "r2_5f": fit5["r2"],
        "adj_r2_3f": fit3["adj_r2"], "adj_r2_5f": fit5["adj_r2"],
        "r2_3f_official": fit3_official["r2"],
        "partial_f": F_stat, "partial_f_p": p_values,
    }, index=pd.Index(Y.columns, name="industry"))
    utils.save_table(r2_table, "h2_r2_comparison")
    plot_r2_comparison(r2_table, alpha_bonf)
    lrt = multivariate_lrt(fit3, fit5)

    # 4. The 2 x 2 table: {PCA, Fama-French} x {3, 5 factors}
    two_by_two = cov_fit.loc[["PCA3", "PCA5", "FF3 (nested, from 5-factor file)", "FF5"]].copy()
    two_by_two.insert(0, "family", ["PCA", "PCA", "Fama-French", "Fama-French"])
    two_by_two.insert(1, "k", [3, 5, 3, 5])
    utils.save_table(two_by_two, "h2_cov_fit_2x2")

    # 5-7. Appendix: diagnostics, residual PCA, GRS
    by_r2 = r2_table["r2_5f"].sort_values()
    plot_residual_qq(fit5, [by_r2.index[-1], by_r2.index[0]])
    vif = vif_table(X)
    utils.save_table(vif.to_frame(), "h2_vif")
    nw = newey_west_comparison(Y, X)
    utils.save_table(nw, "h2_newey_west", index=False)
    nw_by_factor = nw.groupby("factor", sort=False)["se_ratio"].median()
    sig_usual = nw["p_usual"] < ALPHA
    sig_nw = nw["p_newey_west"] < ALPHA
    resid_share1, resid_share2, resid_loadings = residual_pca(fit5)
    utils.save_table(resid_loadings.to_frame(), "h2_residual_pc1")
    plot_residual_pc1(resid_loadings, resid_share1)
    grs5, grs3 = grs_test(fit5, X), grs_test(fit3, X3)
    tests = pd.DataFrame([
        {"test": "Multivariate LRT, 3F vs. 5F", "statistic": lrt["lrt_statistic"],
         "df": lrt["lrt_df"], "p_value": lrt["lrt_p_value"]},
        {"test": "GRS, 5-factor", "statistic": grs5["grs"],
         "df": f"({grs5['df1']}, {grs5['df2']})", "p_value": grs5["p_value"]},
        {"test": "GRS, 3-factor", "statistic": grs3["grs"],
         "df": f"({grs3['df1']}, {grs3['df2']})", "p_value": grs3["p_value"]},
    ])
    utils.save_table(tests, "h2_tests", index=False)

    numbers = {
        "mean_r2_5f": fit5["r2"].mean(),
        "median_r2_5f": np.median(fit5["r2"]),
        "min_r2_5f": fit5["r2"].min(),
        "min_r2_5f_industry": by_r2.index[0],
        "max_r2_5f": fit5["r2"].max(),
        "max_r2_5f_industry": by_r2.index[-1],
        "mean_adj_r2_5f": fit5["adj_r2"].mean(),
        "mean_r2_3f": fit3["r2"].mean(),
        "mean_r2_3f_official": fit3_official["r2"].mean(),
        "mean_r2_gain_5f_vs_3f": (fit5["r2"] - fit3["r2"]).mean(),
        "max_r2_gain_5f_vs_3f": (fit5["r2"] - fit3["r2"]).max(),
        "max_r2_gain_industry": (r2_table["r2_5f"] - r2_table["r2_3f"]).idxmax(),
        "median_market_beta": exposures["Mkt-RF"].median(),
        "market_betas_ci_excludes_zero": int((exposures["ci_low_Mkt-RF"] > 0).sum()),
        **cov_fit_numbers(cov_fit),
        "partial_f_df1": f_df[0],
        "partial_f_df2": f_df[1],
        "partial_f_significant_05": int((p_values < ALPHA).sum()),
        "partial_f_significant_bonferroni": int((p_values < alpha_bonf).sum()),
        "bonferroni_level": alpha_bonf,
        "lrt_statistic": lrt["lrt_statistic"],
        "lrt_df": lrt["lrt_df"],
        "lrt_p_value": lrt["lrt_p_value"],
        "log_wilks_lambda": lrt["log_wilks_lambda"],
        "grs_5f": grs5["grs"],
        "grs_5f_p": grs5["p_value"],
        "grs_3f": grs3["grs"],
        "grs_3f_p": grs3["p_value"],
        "grs_df1": grs5["df1"],
        "grs_df2_5f": grs5["df2"],
        "grs_df2_3f": grs3["df2"],
        "max_vif": vif.max(),
        "max_vif_factor": vif.idxmax(),
        **{f"nw_median_se_ratio_{factor}": nw_by_factor[factor] for factor in utils.FACTORS},
        "nw_betas_significant_usual": int(sig_usual.sum()),
        "nw_betas_significant_newey_west": int(sig_nw.sum()),
        "nw_betas_changing_significance": int((sig_usual != sig_nw).sum()),
        "residual_pc1_share": resid_share1,
        "residual_pc2_share": resid_share2,
        "residual_pc1_top_positive": ", ".join(resid_loadings.nlargest(4).index),
        "residual_pc1_top_negative": ", ".join(resid_loadings.nsmallest(4).index),
    }
    notes = [
        "Covariance-fit metrics use off-diagonal elements only.",
        "corr_implied_vs_sample: correlation between implied and sample correlations "
        "(1 is perfect). mae_corr: mean absolute error of the implied correlations. "
        "rel_frobenius_offdiag_cov: ||offdiag(Sigma_hat - S)|| / ||offdiag(S)||.",
        "PCA models match the diagonal of S exactly. Fama-French models match it up to "
        f"{cov_fit.loc[['FF5', 'FF3 (nested, from 5-factor file)'], 'max_rel_diag_error'].max():.2%} "
        "(D uses df n - r - 1, S uses n - 1).",
        "The official 3-factor file is not nested in the 5-factor model, so no partial "
        "F-test is run on it.",
    ]
    utils.save_key_numbers(numbers, "h2_key_numbers", "H2 key numbers (factor models)", notes)
    print(cov_fit.round(4).to_string())
    print(tests.to_string(index=False))
    print(pd.Series(numbers).to_string())
    return numbers


if __name__ == "__main__":
    main()
