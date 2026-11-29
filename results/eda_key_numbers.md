# EDA key numbers

| Key | Value |
| --- | --- |
| months | 687 |
| industries | 49 |
| sample_start | 1969-07 |
| sample_end | 2026-09 |
| median_industry_mean_monthly | 0.006625 |
| median_industry_sd_monthly | 0.06478 |
| median_industry_skewness | -0.1453 |
| median_industry_excess_kurtosis | 1.93 |
| industries_negative_skew | 36 |
| lowest_sd_industry | Util |
| lowest_sd | 0.04143 |
| highest_sd_industry | Coal |
| highest_sd | 0.1125 |
| sd_ratio_max_to_min | 2.715 |
| example_industries | Util, BldMt, Other, Coal |
| market_mean_monthly | 0.006101 |
| market_sd_monthly | 0.04571 |
| market_skewness | -0.4976 |
| market_excess_kurtosis | 1.646 |
| mean_industry_correlation | 0.555 |
| min_industry_correlation | 0.09424 |
| max_industry_correlation | 0.8613 |
| median_corr_with_market | 0.7533 |
| chisq_share_d2_above_median | 0.3523 |
| chisq_share_d2_above_95pct | 0.0917 |
| max_d2_factors | 95.2 |
| median_acf1_returns | 0.04779 |
| median_acf1_squared | 0.1277 |
| industries_lb_returns_p_below_05 | 10 |
| industries_lb_squared_p_below_05 | 47 |
| median_lb_p_returns | 0.2645 |
| median_lb_p_squared | 4.543e-10 |
| market_acf1 | 0.03833 |
| market_effective_n | 636.3 |

Notes:

- Returns are monthly excess returns in decimals (0.01 = 1% per month).
- Excess kurtosis is 0 for a normal distribution.
- Effective sample size uses the AR(1) approximation n(1 - rho1)/(1 + rho1).
- The largest industry SD is 2.71 times the smallest, so covariance PCA gives more weight to volatile industries. We keep covariance PCA as the main analysis (it measures risk in return units, which is what the client cares about) and use correlation PCA as a check.
