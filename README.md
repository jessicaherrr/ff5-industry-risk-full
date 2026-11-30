# Do Five Factors Capture the Risk in U.S. Industry Returns?

Final project for STA 5650 (Multivariate Data Analysis). This is the full end-to-end version
of the analysis.

Risk managers rarely model every asset on its own. They assume a few common factors drive
returns and build the covariance matrix from those factors. We test how well this works for
49 U.S. industry portfolios and the Fama-French five factors.

## Business Problem

Our client is a **portfolio risk manager choosing a risk model**. A factor model is cheap,
stable and easy to explain, but only useful if the factors capture how industries move
together. If they miss something, the portfolio carries risk the model does not see.

**Question.** How well do the five Fama-French factors (Mkt-RF, SMB, HML, RMW, CMA) explain
the covariance structure of the 49 industries?

* **H1 (PCA).** A few principal components explain most of the variation, and PC1 acts like a
  market factor.
* **H2 (factor model).** The covariance rebuilt as Sigma = B F B' + D is close to the sample
  covariance, and the five-factor model beats the three-factor model.
* **H3 (clustering).** Industries with similar PCA loadings form clusters, and the clusters
  have similar factor exposures.

## Answers at a Glance

**H1. Supported.** PC1 explains 55.0% of the variance (95% block-bootstrap CI 50.5% to
59.9%), every industry loads positively on it, and its scores have correlation 0.955 with
Mkt-RF. Its share fell from 62.9% (1969-1998) to 50.5% (1998-2026).

**H2. Partly supported.** The five-factor covariance matches the sample correlations well
(correlation 0.944), and five factors clearly beat three (multivariate LRT 680.9 on 98 df;
37 of 49 industries significant after Bonferroni). But five economic factors fit only about as
well as three principal components, the residuals keep a commodity component (14.9% of
residual variance), and the GRS test rejects zero intercepts.

**H3. Partly supported.** Four clusters (defensive, resources, technology, everything else)
have clearly different factor betas, but the structure is weak (silhouette 0.408) and depends
on the clustering method (adjusted Rand index 0.213).

**In short:** one market-wide factor drives most industry risk; the five factors rebuild the
correlation structure well (r = 0.944) but miss a commodity component; and the two newer
factors improve on the three-factor model only modestly (average R-squared from 0.576 to
0.600). We recommend the five-factor model for measuring risk, with a commodity check and
regular re-estimation.

## Data

| Data | What it is | Source |
| --- | --- | --- |
| Fama/French 5 Factors (2x3) | Monthly market, size, value, profitability and investment factors, plus the risk-free rate | [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) |
| Fama/French 3 Factors | Official three-factor file, used only as a robustness check | same |
| 49 Industry Portfolios | Monthly value-weighted returns of 49 U.S. industries | same |
| USREC | Monthly NBER recession indicator (kept in the panel, not used in the final analysis) | [FRED](https://fred.stlouisfed.org/series/USREC) |

* **Sample:** July 1969 to September 2026, **687 months**. It starts in 1969 because
  Healthcare and Software have no earlier data.
* **Variables:** excess returns (industry return minus the risk-free rate) in decimals.
* **Cleaned files:** `data/processed/monthly_panel.csv` and `data/processed/ff3_official.csv`
  are committed, so you can start right away.

The Fama-French data is copyrighted by Eugene F. Fama and Kenneth R. French. Please cite the
original sources if you use it.

## Approach

| Step | Method | Why |
| --- | --- | --- |
| EDA | Summary statistics, boxplots, histograms, Q-Q and chi-square plots, clustered correlation heatmap, Ljung-Box tests | Check distributions, normality, joint structure and time dependence before modeling |
| H1 | PCA on the covariance matrix (main) and correlation matrix (check), moving-block bootstrap, split-half stability, ML factor analysis with varimax, canonical correlation | How many common dimensions are there, and is the first one the market? |
| H2 | Multivariate multiple regression, Sigma = B F B' + D, partial F-tests, multivariate LRT (Johnson & Wichern 7.7), GRS test, Newey-West SEs, residual PCA | How well do the economic factors rebuild the covariance, and is 5F better than 3F? |
| H3 | Ward clustering on correlation-PCA loadings, silhouette scores, adjusted Rand index, ANOVA and Kruskal-Wallis on betas | Do groups of industries share factor exposures? |

Covariance-fit metrics use **off-diagonal elements only**, because every model matches the
diagonal (almost) by construction. Random seed: 2026.

## Results and Interpretation

### H1: One factor dominates (supported)

PC1 explains **55.0%** of the total variance (bootstrap 95% CI 50.5% to 59.9%). PC2 and PC3
add only 6.4% and 4.0%, and the first five explain 72.2%. All 49 industries load positively
on PC1, and its scores have **correlation 0.955 with Mkt-RF**, so PC1 is the market factor.
The correlation-matrix PCA agrees (57.8%). PC2 is driven by Gold, Coal, Mines, Steel and Oil,
a commodity dimension that comes back in H2. The factor analysis keeps four factors (65.7% of
the variance): cyclical, defensive, resources and technology groups.

The market's hold has loosened over time: PC1 explained 62.9% of the variance in 1969-1998
but 50.5% in 1998-2026, although its loadings barely changed direction (cosine similarity 0.96).

| Scree plot | PC1 vs. PC2 loadings |
| --- | --- |
| ![Share of variance explained by the first 10 principal components](figures/h1_scree_plot.png) | ![PC1 vs. PC2 loadings, covariance PCA](figures/h1_loadings_pc1_pc2.png) |

### H2: The five factors capture most of the covariance, but not all (partly supported)

The regressions explain **60.0%** of an industry's variance on average, from 7.8% (Gold) to
87.2% (Business Services), and all 49 market betas are significantly positive (median 1.08).
The implied and sample correlations have **correlation 0.944**, with a mean absolute error of
0.037, and most residual correlations are near zero. However, the first principal component of
the residuals explains **14.9% of the residual variance** and contrasts Gold, Coal, Mines and
Steel with Retail, Banks, Apparel and Textiles. This is the commodity dimension from PC2, and
no Fama-French factor covers it.

![Sample, five-factor implied, and residual correlations (same industry order and color scale)](figures/h2_corr_sample_implied_residual.png)

| Model | Factors | Corr(implied, sample) | MAE of correlations |
| --- | --- | --- | --- |
| PCA | 3 | 0.950 | 0.033 |
| PCA | 5 | 0.977 | 0.023 |
| Fama-French | 3 | 0.916 | 0.048 |
| Fama-French | 5 | 0.944 | 0.037 |

The five factors fit about as well as three principal components (0.944 vs. 0.950) and below
five (0.977). This in-sample benchmark favors PCA by construction, but it shows that the
economic factors use their dimensions less efficiently than data-driven ones. The GRS test
rejects zero intercepts for both models (five-factor GRS = 2.29, p < 0.001; three-factor
GRS = 1.79, p = 0.001), so the factors explain risk better than they explain average returns.
Newey-West standard errors are 1.32 to 1.55 times the usual ones, and 18 of 245 betas change
significance, so tests of single betas need care.

**Three vs. five factors.** RMW and CMA matter statistically: the multivariate likelihood ratio
test gives chi-square = 680.9 on 98 df (p < 0.001), and the partial F-tests are significant for
44 of 49 industries at 0.05 and for 37 after the Bonferroni correction. The practical gain is
moderate: average R-squared rises from 0.576 to 0.600, and the correlation fit from 0.916 to
0.944. With 687 months, even small gains are significant. The gains concentrate in consumer
staples (Household goods +0.083, Food +0.082, Beer +0.081), the industries most exposed to
profitability and investment. The official three-factor file gives nearly identical results
(average R-squared 0.574).

<img src="figures/h2_r2_3f_vs_5f.png" alt="R-squared by industry, three- vs. five-factor model" width="520">

*Orange: partial F-test significant after Bonferroni.*

### H3: Four loose clusters with different exposures (partly supported)

Four clusters give the best silhouette score (0.408), matching the largest gap in the
dendrogram: **defensive** industries (Food, Soda, Beer, Smoke, Household goods, Medical
Equipment, Drugs, Utilities), **resources** (Steel, Fabricated Products, Machinery, Gold,
Mines, Coal, Oil), **technology** (Hardware, Software, Chips, Lab Equipment), and a **broad**
group of the other 30 industries.

![Ward dendrogram of the 49 industries, cut into four clusters](figures/h3_dendrogram.png)

| Cluster | Size | Mkt-RF | SMB | HML | RMW | CMA |
| --- | --- | --- | --- | --- | --- | --- |
| Defensive | 8 | 0.81 | -0.04 | -0.12 | 0.46 | 0.41 |
| Resources | 7 | 1.06 | 0.37 | 0.21 | 0.00 | 0.20 |
| Technology | 4 | 1.16 | 0.35 | -0.39 | -0.25 | -0.24 |
| Broad | 30 | 1.09 | 0.35 | 0.20 | 0.35 | 0.02 |

All five betas differ across clusters (ANOVA p < 0.005, confirmed by Kruskal-Wallis).
Defensive industries have the lowest market beta (0.81) and large positive RMW and CMA betas,
which is why the five-factor model helps them most. Technology has the highest market beta
(1.16) and negative HML, RMW and CMA betas, the profile of growth firms that invest
aggressively. The structure is weak, though: the alternative method puts 44 industries in one
group (adjusted Rand index 0.21), so we treat the clusters as exploratory.

### Answer to the research question

The five Fama-French factors capture **most, but not all**, of the covariance structure of
U.S. industry returns. They reproduce the dominant market factor and most pairwise
correlations, and they improve on the three-factor model, but they miss a commodity component
and fall short of a purely statistical model with the same number of factors.

Full numbers, verdict rules and a figure index are in
[`results/findings.md`](results/findings.md).

## Recommendations

1. **Use the five-factor model, not the three-factor model**, to build the industry covariance matrix.
2. **Treat the market as the main risk.** It drives about half of all industry variation, and diversifying across industries does not remove it.
3. **Add a commodity check.** Gold, Coal, Mines and Steel still move together after the five factors.
4. **Use the clusters as a diversification check:** holding many industries from one cluster concentrates the same factor bets.
5. **Re-estimate regularly**, because the market's share of variation and volatility change over time.
6. **Use the model for risk, not expected returns:** the GRS test rejects zero intercepts.

## Limitations

* All fits are in-sample; out-of-sample fit was not tested.
* Returns have heavy tails, so the normal-theory tests (F, LRT, GRS, Bartlett) are approximate.
* Volatility clusters in 47 of 49 industries, but the model uses one covariance matrix for 57 years.
* Betas are assumed constant over the whole sample.
* The clusters depend on the method, and the smallest cluster is too small for MANOVA.

## How to Run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

./run_all.sh        # steps 00 to 07 in order, about 10 seconds once the data is downloaded
```

You can also run one step, for example `python 04_pca_fa.py`. Steps 00 and 01 rebuild the
data from the original sources; steps 03 to 07 only read `data/processed/`.

| Step | Script | Main outputs |
| --- | --- | --- |
| 00 | `00_download_data.py` | `data/raw/` (not committed) |
| 01 | `01_clean_data.py` | `data/processed/monthly_panel.csv`, `data/processed/ff3_official.csv` |
| 02 | `02_preliminary_analysis.py` | team feasibility check: `figures/fig1-fig5`, `results/preliminary_results.txt` |
| 03 | `03_eda.py` | `figures/eda_*.png`, `results/eda_*.csv` |
| 04 | `04_pca_fa.py` | `figures/h1_*.png`, `results/pca_loadings_*.csv`, `results/pc_scores.csv`, `results/h1_*.csv` |
| 05 | `05_factor_models.py` | `figures/h2_*.png`, `results/factor_exposures.csv`, `results/h2_*.csv` |
| 06 | `06_clustering.py` | `figures/h3_*.png`, `results/h3_*.csv` |
| 07 | `07_summary.py` | `results/findings.md` |

Each step also writes a short `results/<part>_key_numbers.md` with its main numbers.

## Notebooks

* [`notebooks/full_analysis.ipynb`](notebooks/full_analysis.ipynb) walks through the whole
  project in order. It imports the functions from the step scripts, so its tables and figures
  are the same ones the scripts save.
* [`notebooks/standalone_analysis.ipynb`](notebooks/standalone_analysis.ipynb) has the same
  structure but all code is inside the notebook. It needs only standard packages and the two
  files in `data/processed/`; if they are missing, its first cell downloads and cleans the
  data. Download it and press Run All.

Both notebooks were run top to bottom and give the same key numbers as `results/findings.md`.
To rerun them:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/full_analysis.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/standalone_analysis.ipynb
```

## Repository Layout

```text
00_download_data.py ... 07_summary.py   one script per step
utils.py                  shared helpers: paths, constants, plot style, PCA, save functions
run_all.sh                runs steps 00 to 07 in order
data/raw/                 original downloads (not committed)
data/processed/           cleaned monthly data
figures/                  plots, named by part (eda_, h1_, h2_, h3_)
results/                  tables (CSV), key numbers (.md), findings.md
notebooks/                walkthrough and standalone notebooks
```
