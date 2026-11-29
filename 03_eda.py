"""Step 3: Exploratory data analysis (report section b).

Purpose
    Describe each variable's distribution (center, spread, skewness, tails) and the
    joint relationships between industries and factors, check normality and time
    dependence, and decide whether PCA should use the covariance or the
    correlation matrix. Supports all three hypotheses (H1-H3).

Inputs
    data/processed/monthly_panel.csv

Outputs
    figures/eda_*.png                    7 figures
    results/eda_summary_stats.csv        mean, SD, min, max, skewness, excess kurtosis
    results/eda_time_dependence.csv      lag-1 autocorrelations and Ljung-Box tests
    results/eda_key_numbers.csv / .md    key numbers

Run
    python 03_eda.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox

import utils
from utils import BLUE, DIVERGING, ORANGE, TEXT_SECONDARY, label_axes, save_figure

LJUNG_BOX_LAG = 12
PCT = 100  # figures show returns in % per month; all math stays in decimals


# ---- Tables ----------------------------------------------------------------
def summary_table(data):
    """Mean, SD, min, max, skewness, excess kurtosis, plus annualized mean and SD."""
    table = pd.DataFrame({
        "mean": data.mean(),
        "sd": data.std(ddof=1),
        "min": data.min(),
        "max": data.max(),
        "skewness": data.skew(),
        "excess_kurtosis": data.kurt(),  # pandas kurt() is already excess kurtosis
    })
    table["mean_annual"] = table["mean"] * 12
    table["sd_annual"] = table["sd"] * np.sqrt(12)
    return table


def pick_examples(sd):
    """Lowest-SD industry, highest-SD industry, and the two closest to the median SD."""
    by_sd = sd.sort_values()
    distance_to_median = (by_sd - by_sd.median()).abs().sort_values()
    typical = [name for name in distance_to_median.index
               if name not in (by_sd.index[0], by_sd.index[-1])][:2]
    return [by_sd.index[0], typical[0], typical[1], by_sd.index[-1]]


def time_dependence(Y):
    """Lag-1 autocorrelation of returns and squared returns, and Ljung-Box(12) p-values."""
    rows = []
    for name in Y.columns:
        r = Y[name]
        sq = (r - r.mean()) ** 2
        rows.append({
            "industry": name,
            "acf1_returns": r.autocorr(lag=1),
            "acf1_squared": sq.autocorr(lag=1),
            "ljung_box_p_returns": acorr_ljungbox(r, lags=[LJUNG_BOX_LAG])["lb_pvalue"].iloc[0],
            "ljung_box_p_squared": acorr_ljungbox(sq, lags=[LJUNG_BOX_LAG])["lb_pvalue"].iloc[0],
        })
    return pd.DataFrame(rows).set_index("industry")


def effective_sample_size(series):
    """Rough effective sample size under an AR(1) approximation: n (1 - rho) / (1 + rho)."""
    rho = series.autocorr(lag=1)
    return len(series) * (1 - rho) / (1 + rho), rho


def mahalanobis_squared(X):
    """Squared Mahalanobis distance of each month's factor vector from the mean."""
    centered = X - X.mean()
    S_inv = np.linalg.inv(X.cov().to_numpy())
    return np.einsum("ij,jk,ik->i", centered.to_numpy(), S_inv, centered.to_numpy())


# ---- Figures ---------------------------------------------------------------
def plot_boxplots(Y, sd):
    """Boxplots of all 49 industries, sorted from lowest to highest SD."""
    order = sd.sort_values().index
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.boxplot([Y[name] * PCT for name in order], tick_labels=order, widths=0.6,
               flierprops={"marker": ".", "markersize": 3, "alpha": 0.5},
               medianprops={"color": ORANGE}, patch_artist=True,
               boxprops={"facecolor": "#cce3fd", "edgecolor": BLUE})
    ax.tick_params(axis="x", rotation=90, labelsize=8)
    label_axes(ax, "Monthly excess returns of 49 industries, sorted by standard deviation",
               "Industry (lowest SD on the left)", "Excess return (% per month)")
    return save_figure(fig, "eda_boxplots_industries")


def plot_histograms(data, names):
    """Histograms with a fitted normal curve for the example series."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    for ax, name in zip(axes.flat, names):
        x = data[name] * PCT
        ax.hist(x, bins=40, density=True, color="#9dc8f7", edgecolor="white")
        grid = np.linspace(x.min(), x.max(), 200)
        ax.plot(grid, stats.norm.pdf(grid, x.mean(), x.std()), color=ORANGE, lw=2,
                label="Normal, same mean and SD")
        label_axes(ax, f"{name} (skew {x.skew():.2f}, ex. kurt {x.kurt():.1f})",
                   "Excess return (% per month)", "Density")
    axes.flat[0].legend(fontsize=8, loc="upper right")
    axes.flat[-1].axis("off")
    fig.suptitle("Distribution of monthly excess returns vs. a normal curve",
                 fontweight="bold")
    return save_figure(fig, "eda_histograms")


def plot_qq(data, names):
    """Normal Q-Q plots for the example series."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    for ax, name in zip(axes.flat, names):
        x = (data[name] - data[name].mean()) / data[name].std()
        theoretical, ordered = stats.probplot(x, dist="norm", fit=False)
        ax.scatter(theoretical, ordered, s=8, color=BLUE, alpha=0.6)
        limit = [theoretical.min(), theoretical.max()]
        ax.plot(limit, limit, color=ORANGE, lw=1.5)
        label_axes(ax, name, "Normal quantile (SD units)", "Sample quantile (SD units)")
    axes.flat[-1].axis("off")
    fig.suptitle("Normal Q-Q plots of standardized monthly excess returns",
                 fontweight="bold")
    return save_figure(fig, "eda_qq_plots")


def plot_chi_square(d2, p):
    """Chi-square plot of squared Mahalanobis distances (multivariate normality check)."""
    n = len(d2)
    ordered = np.sort(d2)
    quantiles = stats.chi2.ppf((np.arange(1, n + 1) - 0.5) / n, df=p)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(quantiles, ordered, s=10, color=BLUE, alpha=0.6)
    ax.plot([0, quantiles.max()], [0, quantiles.max()], color=ORANGE, lw=1.5,
            label="45-degree line (normal data)")
    ax.legend()
    label_axes(ax, "Chi-square plot of the five factors",
               f"Chi-square quantile (df = {p})",
               "Ordered squared Mahalanobis distance (unitless)")
    return save_figure(fig, "eda_chisq_plot_factors")


def plot_corr_heatmap(corr, title, name, annotate=False, figsize=(11, 9.5)):
    """Correlation heatmap with a fixed -1 to 1 diverging scale."""
    fig, ax = plt.subplots(figsize=figsize)
    image = ax.imshow(corr, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=7 if not annotate else 10)
    ax.set_yticks(range(len(corr)), corr.index, fontsize=7 if not annotate else 10)
    ax.grid(False)
    if annotate:
        for i in range(len(corr)):
            for j in range(len(corr)):
                ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", fontsize=10)
    fig.colorbar(image, ax=ax, shrink=0.8, label="Pearson correlation (unitless)")
    label_axes(ax, title, "", "")
    return save_figure(fig, name)


def plot_market_scatter(Y, market, names):
    """Scatterplots of example industries against Mkt-RF with OLS fitted lines."""
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), sharex=True, sharey=True)
    x = market * PCT
    for ax, name in zip(axes, names):
        y = Y[name] * PCT
        slope, intercept = np.polyfit(x, y, 1)
        ax.scatter(x, y, s=6, color=BLUE, alpha=0.4)
        grid = np.array([x.min(), x.max()])
        ax.plot(grid, intercept + slope * grid, color=ORANGE, lw=2)
        corr = np.corrcoef(x, y)[0, 1]
        label_axes(ax, f"{name}: slope {slope:.2f}, r = {corr:.2f}",
                   "Mkt-RF (% per month)", "")
    axes[0].set_ylabel("Industry excess return (% per month)")
    fig.suptitle("Industry excess returns against the market factor", fontweight="bold")
    return save_figure(fig, "eda_scatter_vs_market")


# ---- Main ------------------------------------------------------------------
def main():
    utils.set_plot_style()
    panel = utils.load_panel()
    Y, X = utils.split_panel(panel)
    n, m = Y.shape

    # Summary statistics for all 49 industries and 5 factors
    stats_table = summary_table(pd.concat([Y, X], axis=1))
    stats_table.insert(0, "type", ["industry"] * m + ["factor"] * X.shape[1])
    utils.save_table(stats_table.round(6), "eda_summary_stats")
    ind = stats_table.loc[Y.columns]

    # Distributions: boxplots, histograms, Q-Q plots
    sd = Y.std(ddof=1)
    examples = pick_examples(sd)
    plot_boxplots(Y, sd)
    data = pd.concat([Y, X], axis=1)
    plot_histograms(data, examples + ["Mkt-RF"])
    plot_qq(data, examples + ["Mkt-RF"])

    # Multivariate normality of the factors
    d2 = mahalanobis_squared(X)
    plot_chi_square(d2, p=X.shape[1])
    share_above_median = np.mean(d2 > stats.chi2.ppf(0.5, df=X.shape[1]))
    share_above_95 = np.mean(d2 > stats.chi2.ppf(0.95, df=X.shape[1]))

    # Joint relationships
    corr = Y.corr()
    order = utils.cluster_order(corr)
    plot_corr_heatmap(corr.loc[order, order],
                      "Correlations of 49 industry excess returns (clustered order)",
                      "eda_corr_heatmap_industries")
    plot_corr_heatmap(X.corr(), "Correlations of the five Fama-French factors",
                      "eda_corr_heatmap_factors", annotate=True, figsize=(6.5, 5.5))
    plot_market_scatter(Y, X["Mkt-RF"], examples)

    # Time dependence
    dependence = time_dependence(Y)
    utils.save_table(dependence.round(6), "eda_time_dependence")
    n_eff, rho_market = effective_sample_size(X["Mkt-RF"])

    corr_offdiag = utils.off_diagonal(corr)
    numbers = {
        "months": n,
        "industries": m,
        "sample_start": panel.index[0],
        "sample_end": panel.index[-1],
        "median_industry_mean_monthly": ind["mean"].median(),
        "median_industry_sd_monthly": ind["sd"].median(),
        "median_industry_skewness": ind["skewness"].median(),
        "median_industry_excess_kurtosis": ind["excess_kurtosis"].median(),
        "industries_negative_skew": int((ind["skewness"] < 0).sum()),
        "lowest_sd_industry": sd.idxmin(),
        "lowest_sd": sd.min(),
        "highest_sd_industry": sd.idxmax(),
        "highest_sd": sd.max(),
        "sd_ratio_max_to_min": sd.max() / sd.min(),
        "example_industries": ", ".join(examples),
        "market_mean_monthly": X["Mkt-RF"].mean(),
        "market_sd_monthly": X["Mkt-RF"].std(),
        "market_skewness": X["Mkt-RF"].skew(),
        "market_excess_kurtosis": X["Mkt-RF"].kurt(),
        "mean_industry_correlation": corr_offdiag.mean(),
        "min_industry_correlation": corr_offdiag.min(),
        "max_industry_correlation": corr_offdiag.max(),
        "median_corr_with_market": Y.corrwith(X["Mkt-RF"]).median(),
        "chisq_share_d2_above_median": share_above_median,
        "chisq_share_d2_above_95pct": share_above_95,
        "max_d2_factors": d2.max(),
        "median_acf1_returns": dependence["acf1_returns"].median(),
        "median_acf1_squared": dependence["acf1_squared"].median(),
        "industries_lb_returns_p_below_05": int((dependence["ljung_box_p_returns"] < 0.05).sum()),
        "industries_lb_squared_p_below_05": int((dependence["ljung_box_p_squared"] < 0.05).sum()),
        "median_lb_p_returns": dependence["ljung_box_p_returns"].median(),
        "median_lb_p_squared": dependence["ljung_box_p_squared"].median(),
        "market_acf1": rho_market,
        "market_effective_n": n_eff,
    }
    notes = [
        "Returns are monthly excess returns in decimals (0.01 = 1% per month).",
        "Excess kurtosis is 0 for a normal distribution.",
        "Effective sample size uses the AR(1) approximation n(1 - rho1)/(1 + rho1).",
        f"The largest industry SD is {numbers['sd_ratio_max_to_min']:.2f} times the smallest, "
        "so covariance PCA gives more weight to volatile industries. We keep covariance PCA "
        "as the main analysis (it measures risk in return units, which is what the client "
        "cares about) and use correlation PCA as a check.",
    ]
    utils.save_key_numbers(numbers, "eda_key_numbers", "EDA key numbers", notes)
    print(pd.Series(numbers).to_string())
    return numbers


if __name__ == "__main__":
    main()
