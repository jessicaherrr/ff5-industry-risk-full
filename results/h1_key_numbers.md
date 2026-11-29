# H1 key numbers (PCA and FA)

| Key | Value |
| --- | --- |
| pc1_share_cov | 0.5503 |
| pc2_share_cov | 0.06397 |
| pc3_share_cov | 0.04023 |
| cum_share_3_cov | 0.6545 |
| cum_share_5_cov | 0.7224 |
| cum_share_10_cov | 0.8048 |
| pc1_share_corr | 0.5783 |
| cum_share_3_corr | 0.6606 |
| cum_share_5_corr | 0.7086 |
| corr_eigenvalues_above_1 | 5 |
| pc1_loadings_all_positive | True |
| pc1_loading_min | 0.06575 |
| pc1_loading_max | 0.1973 |
| pc1_top_loading_industry | Softw |
| pc1_bottom_loading_industry | Util |
| corr_pc1_score_market | 0.9545 |
| bootstrap_pc1_share_ci_low | 0.505 |
| bootstrap_pc1_share_ci_high | 0.5988 |
| bootstrap_reps | 1000 |
| bootstrap_block_length | 12 |
| first_half | 1969-07 to 1998-01 |
| second_half | 1998-02 to 2026-09 |
| pc1_share_first_half | 0.6293 |
| pc1_share_second_half | 0.5047 |
| pc1_loading_cosine_halves | 0.9563 |
| fa_n_factors_chosen | 4 |
| fa_cumulative_variance | 0.6566 |
| fa_rmsr_offdiag | 0.02718 |
| fa_median_communality | 0.6837 |
| fa_lowest_communality_industry | Gold |
| fa_lowest_communality | 0.191 |
| fa_highest_communality_industry | Mach |
| fa_highest_communality | 0.886 |
| cancorr_1 | 0.9796 |
| cancorr_2 | 0.6874 |
| cancorr_3 | 0.4115 |
| cancorr_4 | 0.1345 |
| cancorr_5 | 0.05887 |
| bartlett_p_1 | 0 |
| bartlett_p_2 | 2.419e-112 |
| bartlett_p_3 | 6.29e-26 |
| bartlett_p_4 | 0.005174 |
| bartlett_p_5 | 0.1243 |

Notes:

- Shares are of total variance (trace of the covariance or correlation matrix).
- Eigenvector signs are fixed so each PC has a positive mean loading.
- Number of factors: largest k in [3, 4, 5] whose every rotated factor has a loading of at least 0.4; see h1_fa_choice.csv.
- Bartlett test k: H0 says canonical correlations k, k+1, ..., 5 are all zero.
