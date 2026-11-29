"""Step 3: PRELIMINARY feasibility checks (not the final analysis).

Input:   data/processed/monthly_panel.csv
Outputs: results/preliminary_results.txt  (all numbers)
         figures/fig1-fig5 *.png          (5 figures)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pingouin as pg
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from sklearn.decomposition import PCA
from statsmodels.multivariate.cancorr import CanCorr
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf

FACTORS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]
BLUE, ORANGE, INK = "#2a78d6", "#eb6834", "#52514e"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#e34948"])
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK, "axes.titleweight": "bold"})

panel = pd.read_csv("data/processed/monthly_panel.csv", index_col="date")
F = panel[FACTORS]
R = panel.drop(columns=FACTORS + ["RF", "USREC"])        # 49 industry excess returns
rec = panel["USREC"] == 1
T, N, L = len(R), R.shape[1], len(FACTORS)

out = open("results/preliminary_results.txt", "w")
def report(title, obj=""):
    text = f"\n=== {title} ===\n{obj}" if title else str(obj)
    print(text)
    out.write(text + "\n")

report("", "PRELIMINARY RESULTS - feasibility check only, not final analysis")

# ---- 1. Data overview ------------------------------------------------------
report("1. Data overview", pd.Series({
    "Sample period": f"{panel.index[0]} to {panel.index[-1]}",
    "Months (T)": T, "Industries (N)": N,
    "Recession months": int(rec.sum()), "Expansion months": int((~rec).sum())}).to_string())

# ---- 2. Summary statistics -------------------------------------------------
def describe(df):
    return pd.DataFrame({"mean_%": df.mean() * 100, "sd_%": df.std() * 100,
                         "skew": df.skew(), "excess_kurt": df.kurt()})

report("2a. Factor summary statistics (monthly, % per month; kurtosis is excess)",
       describe(F).round(3).to_string())
ind_stats = describe(R)
report("2b. Industry summary statistics across 49 industries (min / median / max)",
       ind_stats.agg(["min", "median", "max"]).round(3).to_string())
report("    Industry with min / max of each statistic",
       pd.DataFrame({"min": ind_stats.idxmin(), "max": ind_stats.idxmax()}).to_string())

# ---- 3. Time dependence ----------------------------------------------------
def acf12(x):
    return acf(x, nlags=12, fft=False)[1:]

def lb12_pvalue(x):
    return float(acorr_ljungbox(x, lags=[12])["lb_pvalue"].iloc[0])

mkt = F["Mkt-RF"]
mkt_acf, mkt_acf_sq = acf12(mkt), acf12(mkt ** 2)
report("3a. Market factor: autocorrelations, lags 1-12", pd.DataFrame(
    {"returns": mkt_acf, "squared returns": mkt_acf_sq}, index=range(1, 13)).round(3).to_string())
report("3b. Market factor: Ljung-Box test at lag 12", pd.DataFrame(
    {"Q": [acorr_ljungbox(mkt, lags=[12])["lb_stat"].iloc[0],
           acorr_ljungbox(mkt ** 2, lags=[12])["lb_stat"].iloc[0]],
     "p-value": [lb12_pvalue(mkt), lb12_pvalue(mkt ** 2)]},
    index=["returns", "squared returns"]).round(4).to_string())

ind_acf1 = pd.Series({c: acf12(R[c])[0] for c in R})
ind_acf1_sq = pd.Series({c: acf12(R[c] ** 2)[0] for c in R})
ind_lb = pd.Series({c: lb12_pvalue(R[c]) for c in R})
ind_lb_sq = pd.Series({c: lb12_pvalue(R[c] ** 2) for c in R})
report("3c. Industries (49): time dependence", pd.Series({
    "Median lag-1 autocorrelation, returns": round(ind_acf1.median(), 3),
    "Range of lag-1 autocorrelation, returns": f"{ind_acf1.min():.3f} to {ind_acf1.max():.3f}",
    "Median lag-1 autocorrelation, squared returns": round(ind_acf1_sq.median(), 3),
    "Industries with Ljung-Box(12) p < 0.05, returns": f"{(ind_lb < 0.05).sum()} of {N}",
    "Industries with Ljung-Box(12) p < 0.05, squared": f"{(ind_lb_sq < 0.05).sum()} of {N}",
}).to_string())

n_eff = T / (1 + 2 * mkt_acf.sum())
report("3d. Rough effective sample size, market factor",
       f"sum of lag 1-12 autocorrelations = {mkt_acf.sum():.3f}; "
       f"n_eff = {T} / (1 + 2 * {mkt_acf.sum():.3f}) = {n_eff:.0f}")

# ---- 4. H1: PCA on the covariance matrix ----------------------------------
pca = PCA().fit(R)                      # centers the data -> PCA of the covariance matrix
share = pca.explained_variance_ratio_
report("4. H1: PCA of 49 industry excess returns (covariance matrix)", pd.DataFrame(
    {"variance share %": share[:5] * 100, "cumulative %": share[:5].cumsum() * 100},
    index=[f"PC{i}" for i in range(1, 6)]).round(2).to_string())
scores = pd.DataFrame(pca.transform(R)[:, :5], index=R.index,
                      columns=[f"PC{i}" for i in range(1, 6)])

# ---- 5. H2: time-series regressions, B F B' + D, GRS -----------------------
X = np.column_stack([np.ones(T), F.values])
coef, *_ = np.linalg.lstsq(X, R.values, rcond=None)     # (1+L) x N
alpha, B = coef[0], coef[1:].T                           # alpha: N, B: N x L
resid = R.values - X @ coef
r2 = 1 - resid.var(axis=0) / R.values.var(axis=0)

S = np.cov(R.values, rowvar=False)                       # sample covariance (ddof=1)
F_cov = np.cov(F.values, rowvar=False)
D = np.diag(np.var(resid, axis=0, ddof=1))
Sigma_ff = B @ F_cov @ B.T + D
rel_frob = np.linalg.norm(S - Sigma_ff) / np.linalg.norm(S)
off = np.triu_indices(N, k=1)
off_corr = np.corrcoef(S[off], Sigma_ff[off])[0, 1]

# GRS (Gibbons, Ross & Shanken 1989), MLE covariances
Sigma_e = resid.T @ resid / T
mu_f = F.values.mean(axis=0)
Omega = (F.values - mu_f).T @ (F.values - mu_f) / T
grs = ((T - N - L) / N) * (alpha @ np.linalg.solve(Sigma_e, alpha)) \
      / (1 + mu_f @ np.linalg.solve(Omega, mu_f))
grs_p = stats.f.sf(grs, N, T - N - L)

report("5. H2: five-factor regressions of each industry", pd.Series({
    "R-squared min": f"{r2.min():.3f} ({R.columns[r2.argmin()]})",
    "R-squared median": f"{np.median(r2):.3f}",
    "R-squared max": f"{r2.max():.3f} ({R.columns[r2.argmax()]})",
    "Relative Frobenius error ||S - (BFB'+D)|| / ||S||": f"{rel_frob:.3f}",
    "Correlation of off-diagonal elements (1,176 pairs)": f"{off_corr:.3f}",
    "Mean |alpha| (% per month)": f"{np.abs(alpha).mean() * 100:.3f}",
    f"GRS statistic, F({N}, {T - N - L})": f"{grs:.3f}",
    "GRS p-value": f"{grs_p:.4g}",
}).to_string())

# ---- 6. H3: canonical correlations, PC1-PC5 vs five factors ---------------
cc = CanCorr(scores.values, F.values)
report("6. H3: canonical correlations, PC1-PC5 scores vs 5 factors",
       pd.Series(cc.cancorr, index=[f"CC{i}" for i in range(1, 6)]).round(3).to_string())

# ---- 7. H4: recession vs expansion factor covariance ----------------------
sd = pd.DataFrame({"recession": F[rec].std() * 100, "expansion": F[~rec].std() * 100})
report("7a. H4: factor SD (% per month) by regime", sd.round(3).to_string())
corr_rec, corr_exp = F[rec].corr(), F[~rec].corr()
report("7b. Factor correlations, recession months", corr_rec.round(2).to_string())
report("7c. Factor correlations, expansion months", corr_exp.round(2).to_string())
boxm = pg.box_m(panel.assign(regime=np.where(rec, "recession", "expansion")),
                dvs=FACTORS, group="regime")
report("7d. Box's M test (equal factor covariance matrices)", boxm.to_string())
n_episodes = int((rec & ~rec.shift(fill_value=False)).sum())   # separate recessions
report("7e. Recession sample size check",
       f"{int(rec.sum())} recession months for {L} variables "
       f"= {rec.sum() / L:.1f} months per variable; a 5x5 covariance has 15 parameters.\n"
       f"The recession months come from {n_episodes} separate NBER recessions.")
out.close()

# ---- Figures ---------------------------------------------------------------
def heatmap(ax, C, title):
    im = ax.imshow(C.values, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(L), C.columns, rotation=45, ha="right")
    ax.set_yticks(range(L), C.index)
    for i in range(L):
        for j in range(L):
            label = f"{C.iloc[i, j]:.2f}".replace("-0.00", "0.00")
            ax.text(j, i, label, ha="center", va="center", fontsize=9)
    ax.set_title(title)
    ax.set_xlabel("Factor")
    ax.set_ylabel("Factor")
    ax.spines[:].set_visible(False)
    return im

# Fig 1: scree plot
k = np.arange(1, 21)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(k, share[:20] * 100, color=BLUE, lw=2, marker="o", ms=5)
ax.set_title("PRELIMINARY - Scree plot: PCA of 49 industry excess returns")
ax.set_xlabel("Principal component number")
ax.set_ylabel("Share of total variance (%)")
ax.set_xticks(k)
ax.grid(axis="y", color="#e5e4df", lw=0.8)
fig.tight_layout()
fig.savefig("figures/fig1_scree_plot.png", dpi=150)

# Fig 2: factor correlation heatmap (full sample)
fig, ax = plt.subplots(figsize=(5.5, 4.8))
im = heatmap(ax, F.corr(), f"PRELIMINARY - Factor correlations\n({panel.index[0]} to {panel.index[-1]})")
fig.colorbar(im, ax=ax, label="Correlation (unitless)")
fig.tight_layout()
fig.savefig("figures/fig2_factor_correlation_heatmap.png", dpi=150)

# Fig 3: ACF of market returns and squared returns
band = 1.96 / np.sqrt(T)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for ax, vals, name in [(axes[0], mkt_acf, "Mkt-RF returns"),
                       (axes[1], mkt_acf_sq, "Mkt-RF squared returns")]:
    ax.bar(range(1, 13), vals, color=BLUE, width=0.6)
    ax.axhspan(-band, band, color="#e5e4df", zorder=0, label="±1.96/√T band")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_title(name, fontweight="normal")
    ax.set_xlabel("Lag (months)")
    ax.set_xticks(range(1, 13))
axes[0].set_ylabel("Autocorrelation (unitless)")
axes[0].legend(frameon=False, loc="upper right")
fig.suptitle("PRELIMINARY - Autocorrelation of the market factor", fontweight="bold")
fig.tight_layout()
fig.savefig("figures/fig3_market_acf.png", dpi=150)

# Fig 4: Q-Q plot of the market factor
(osm, osr), (slope, intercept, _) = stats.probplot(mkt * 100, dist="norm")
fig, ax = plt.subplots(figsize=(5.5, 4.8))
ax.scatter(osm, osr, s=12, color=BLUE, alpha=0.7, label="Monthly Mkt-RF")
ax.plot(osm, slope * osm + intercept, color=ORANGE, lw=2, label="Normal reference line")
ax.set_title("PRELIMINARY - Normal Q-Q plot of Mkt-RF")
ax.set_xlabel("Theoretical normal quantiles (z)")
ax.set_ylabel("Sample quantiles (% per month)")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig("figures/fig4_market_qq_plot.png", dpi=150)

# Fig 5: recession vs expansion factor correlations
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8))
heatmap(axes[0], corr_rec, f"Recession months (n = {int(rec.sum())})")
im = heatmap(axes[1], corr_exp, f"Expansion months (n = {int((~rec).sum())})")
axes[1].set_ylabel("")
fig.subplots_adjust(wspace=0.35)
fig.colorbar(im, ax=axes, label="Correlation (unitless)", shrink=0.85)
fig.suptitle("PRELIMINARY - Factor correlations by NBER regime", fontweight="bold")
fig.savefig("figures/fig5_recession_vs_expansion_correlations.png", dpi=150, bbox_inches="tight")
print("\nSaved results/preliminary_results.txt and 5 figures in figures/")
