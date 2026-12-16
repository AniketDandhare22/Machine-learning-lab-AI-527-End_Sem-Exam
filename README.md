# ML Laboratory Examination 2026 - Roll No. 26201303

M.Tech Artificial Intelligence, Centre for AI, NIT Jalandhar.

| Notebook | Dataset | Task | Headline result |
|---|---|---|---|
| `easy.ipynb` | Advertising (ad-click file, adapted) | Simple OLS + slope analysis | +10 min on site -> about +14.8 daily internet usage |
| `moderate.ipynb` | DS06 Heart Disease | Entropy vs Gini trees, `age x oldpeak`, depth tuning | Gini + interaction, depth 3: test recall 0.879, F1 0.829 |
| `hard.ipynb` | DS09 Red Wine Quality | K-Means, scaled vs PCA-90%, k = 2-6, stability | PCA-90%, k = 2 (silhouette 0.225); weak cluster structure |

## Datasets (not included in this repo)

| Notebook | File expected next to the notebook | Source |
|---|---|---|
| `easy.ipynb` | `Easy-advertising.csv` | Exam page: https://www.kaggle.com/datasets/tbyrnes/advertising (see Q1 note; supplied file is the ad-click data) |
| `moderate.ipynb` | `Moderate-heart.csv` | https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset (`heart.csv`) |
| `hard.ipynb` | `hard-winequality-red.csv` | https://www.kaggle.com/datasets/uciml/red-wine-quality-cortez-et-al-2009 (`winequality-red.csv`) |

To change a file name, edit the `DATA = "..."` line near the top of each notebook.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook          # open each notebook, Kernel > Restart & Run All
```

## Protocol followed (all notebooks)

- 80:20 split with `random_state=42`, stratified for classification (Q2). Clustering (Q3) uses all rows and no labels in fitting or selection.
- Model selection by cross-validation on the training set only. The test set is used once for reporting.
- Exact duplicate rows are removed **before** splitting and the decision is documented.
- Encoding is applied after the split, with test columns aligned to the training columns.
- Mandatory EDA in each notebook: overview, missingness chart, target analysis, univariate and bivariate plots, correlation heatmap, preprocessing justification.

---

## Q1 (Easy) - Simple OLS

**Important:** the exam specifies DS03 Advertising as TV/Radio/Newspaper/Sales. The file used here is the ad-click dataset (1000 users) with no TV or Sales column, so the same OLS design was applied to this file's strongest numeric pair: `Daily Internet Usage ~ Daily Time Spent on Site` (r = 0.52). "+10 units" means +10 minutes. Confirm with the examiner that this substitution is acceptable. If the original TV/Sales file is available, set `DATA` to it and adapt the column names.

**Data:** 1000 rows, no duplicates, no missing values. Identifier-like text columns (`ad_topic_line`, `city`, `country`, `timestamp`) and the outcome `clicked_on_ad` are not used.

**Results (test set, baseline = training mean):**

| Model | MAE | RMSE | R2 |
|---|---|---|---|
| OLS | 32.15 | 39.97 | 0.163 |
| Mean baseline | 38.61 | 44.35 | -0.031 |

- Fitted line: usage = 84.97 + 1.4816 x time_on_site.
- Slope: 1.48 per minute (95% CI 1.32 to 1.64, t = 18). Positive and statistically strong.
- +10 minutes -> about +14.8 (CI 13.2 to 16.4).
- The fit beats the baseline but explains little variance. Age and area income also matter, and the relationship is associational, not causal.

## Q2 (Moderate) - Heart Disease decision trees

**Task:** entropy and Gini trees for `target` (positive class = 1, disease), with `age x oldpeak`, depth tuned on validation.

**Data and preprocessing**
- 1025 rows contain 723 exact duplicates, so **302 unique patients** remain (test set = 61 rows).
- No missing values. `ca = 4` and `thal = 0` are outside documented ranges but rare, so they are kept as categories.
- Numeric outliers are plausible and kept (trees are robust). No scaling is needed.
- Nominal codes `cp, restecg, slope, ca, thal` are one-hot encoded.

**Tuning:** `max_depth` 1-10 by 5-fold stratified CV repeated 3 times (training set only), scored on F1. All four candidates chose **depth 3**.

**Selected (best CV F1 = 0.817):** Gini with `age x oldpeak`.

| Test metric | Value | Bootstrap 95% interval |
|---|---|---|
| Accuracy | 0.803 | 0.71 - 0.90 |
| Precision | 0.784 | - |
| Recall | 0.879 | 0.76 - 0.97 |
| F1 | 0.829 | 0.72 - 0.91 |
| ROC-AUC | 0.832 | - |

- The interaction raised CV F1 slightly (0.801 -> 0.817 for Gini) but did not change test F1 (0.829 either way). Entropy and Gini perform alike.
- The majority baseline has F1 0.702 only because it predicts disease for everyone; its accuracy is 0.541.
- Limitations: small test set, single split, not clinical evidence.

## Q3 (Hard) - K-Means on Red Wine

**Task:** K-Means on (a) all standardized chemical features and (b) PCA keeping 90% variance, k = 2-6, three seeds; silhouette and stability (mean pairwise ARI across seeds); `quality` described only after clustering.

**Data and preprocessing**
- 1599 rows, 240 duplicates dropped -> **1359 wines**; no missing values. `quality` is excluded from fitting, selection and EDA.
- Several features are right-skewed with outliers (chlorides, residual_sugar, sulphates, total SO2). They are real wines and kept. Standardization is required.
- PCA keeps 7 components (90.9% variance).

**Findings**
- All silhouettes are low (0.18 - 0.23), so wine chemistry has **weak, overlapping cluster structure**.
- Best by silhouette: PCA-90% with k = 2 (0.225; 0.206 in the common scaled space vs 0.205 for scaled features). The two representations are practically equivalent.
- Davies-Bouldin keeps improving up to k = 6, so it disagrees with silhouette: there is no sharp natural k.
- Stability is high (ARI > 0.97 for most k), except k = 4 (ARI about 0.72), where seeds find different splits.
- Robustness check: `log1p` on the five skewed features lowered silhouettes (0.15 - 0.22) but k = 2 still won, so the conclusion is not driven by outliers.
- The two clusters split mainly on acidity. Cluster 1 (543 wines) has higher fixed acidity, citric acid, density and sulphates and lower pH and volatile acidity. Its mean quality is slightly higher (5.86 vs 5.47), but ARI with quality is only 0.034, so **clusters are not quality classes**.
- Limitations: skewed features, the de-duplication assumption, K-Means assumes spherical clusters.

## Repository layout

```
26201303/
  easy.ipynb
  moderate.ipynb
  hard.ipynb
  README.md
  requirements.txt
```
"# 26201303_AI_527-Machine-learning-Lab-End_Sem-Exam" 
