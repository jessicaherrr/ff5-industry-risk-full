# H3 key numbers (clustering)

| Key | Value |
| --- | --- |
| k_pcs_used | 4 |
| n_clusters | 4 |
| n_clusters_largest_height_gap | 4 |
| best_silhouette | 0.4083 |
| silhouette_3 | 0.3643 |
| silhouette_4 | 0.4083 |
| silhouette_5 | 0.3573 |
| silhouette_6 | 0.2558 |
| cluster_sizes | 8/7/4/30 |
| check_cluster_sizes | 2/44/2/1 |
| adjusted_rand_index | 0.213 |
| beta_test_used | per-beta ANOVA and Kruskal-Wallis |
| cluster_1_members | Food, Soda, Beer, Smoke, Hshld, MedEq, Drugs, Util |
| cluster_2_members | Steel, FabPr, Mach, Gold, Mines, Coal, Oil |
| cluster_3_members | Hardw, Softw, Chips, LabEq |
| cluster_4_members | Agric, Toys, Fun, Books, Clths, Hlth, Chems, Rubbr, Txtls, BldMt, Cnstr, ElcEq, Autos, Aero, Ships, Guns, Telcm, PerSv, BusSv, Paper, Boxes, Trans, Whlsl, Rtail, Meals, Banks, Insur, RlEst, Fin, Other |
| anova_p_Mkt-RF | 1.687e-05 |
| kruskal_p_Mkt-RF | 0.0008037 |
| anova_p_SMB | 0.004057 |
| kruskal_p_SMB | 0.003248 |
| anova_p_HML | 1.055e-05 |
| kruskal_p_HML | 0.0002347 |
| anova_p_RMW | 1.308e-05 |
| kruskal_p_RMW | 0.0003468 |
| anova_p_CMA | 9.294e-05 |
| kruskal_p_CMA | 0.0003013 |

Notes:

- Clustering uses the first 4 PCs of the correlation matrix (the k chosen in H1).
- Number of clusters: highest average silhouette score among 3 to 6.
- Smallest cluster has 4 industries; MANOVA needs at least 6 per cluster, so the test used is: per-beta ANOVA and Kruskal-Wallis.
- Betas are estimates, so the beta comparison is descriptive.
