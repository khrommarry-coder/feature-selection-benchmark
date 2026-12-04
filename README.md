# Feature Selection & Dimensionality Reduction Benchmark

## Project Overview
This project presents a comprehensive experimental benchmark evaluating **11 feature selection and dimensionality reduction methods** on a synthetic high-dimensional binary classification dataset (`make_classification`, 100 samples, 20 features). All techniques are evaluated against a 5-fold cross-validated **Logistic Regression** baseline (`0.8600` accuracy).

## Evaluated Techniques
1. **Filter Methods:**
   - **Correlation-Based Selection:** Prunes features with low target correlation ($|r| \leq 0.1$) and eliminates highly collinear duplicates ($|r| > 0.8$).
   - **VarianceThreshold:** Filters near-constant features based on variance thresholds.
   - **Mutual Information (`mutual_info_classif`):** Measures non-linear statistical dependency with the target.
   - **ANOVA F-Test (`SelectKBest` with `f_classif`):** Ranks univariate feature significance via F-statistics and p-values.
2. **Embedded Methods:**
   - **L1 Regularization (Lasso Logistic Regression):** Enforces sparsity via `SelectFromModel` to isolate core predictors.
   - **Random Forest Feature Importance:** Selects features exceeding mean tree-based Gini importance.
   - **Consensus Intersection (`L1 + Random Forest`):** Retains features selected by both linear and tree-based models.
3. **Wrapper Method:**
   - **Forward Sequential Feature Selection (`SequentialFeatureSelector`):** Greedily builds optimal feature subsets using 5-fold cross-validation.
4. **Dimensionality Reduction & Projections:**
   - **Principal Component Analysis (`PCA`):** Unsupervised orthogonal variance projection (5 components).
   - **Linear Discriminant Analysis (`LDA`):** Supervised class-separability projection (1 component).
   - **Neighborhood Components Analysis (`NCA`):** Supervised metric-learning projection (5 components).

## Benchmark Summary

| Method | Features / Components | Mean CV Accuracy | Delta vs. Baseline |
|--------|-----------------------|------------------|--------------------|
| **Baseline (All Features)** | 20 | 0.8600 | — |
| **Correlation Selection** | 9 | 0.9300 | +0.0700 |
| **VarianceThreshold** | 20 | 0.8600 | +0.0000 |
| **ANOVA `f_classif` (Top 5)** | 5 | 0.9300 | +0.0700 |
| **L1 Regularization (Lasso)** | 1 | 0.9300 | +0.0700 |
| **Random Forest Importance** | 3 | 0.9300 | +0.0700 |
| **`SequentialFeatureSelector`** | 5 | **0.9600** | **+0.1000** |
| **PCA** | 5 | 0.9500 | +0.0900 |
| **LDA** | 1 | 0.9400 | +0.0800 |
| **NCA** | 5 | 0.9400 | +0.0800 |

## Tech Stack
- **Language:** Python 3
- **Libraries:** `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`

## Repository Structure
- `feature_selection_benchmark.ipynb` — Complete Jupyter Notebook with experiments, correlation heatmaps, 2D projection plots, and benchmark comparisons.
- `README.md` — Project summary and benchmark results.
