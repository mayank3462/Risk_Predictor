# Risk_Predictor

Can six months of billing and repayment history help predict whether a credit card client will default next month? Risk_Predictor compares four classifiers on 30,000 clients from the [UCI Default of Credit Card Clients dataset](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) and uses SHAP to explain individual predictions.

## Results

Random Forest ranked first by mean ROC AUC across five training folds. At the selected threshold of **0.50**, it identified **781 of 1,327 defaults** on the test split and flagged 803 clients who did not default.

| Model | Mean CV ROC AUC | Test ROC AUC | Test average precision |
| --- | ---: | ---: | ---: |
| **Random Forest** | **0.7798** | **0.7738** | **0.5489** |
| LightGBM | 0.7678 | 0.7667 | 0.5373 |
| XGBoost | 0.7649 | 0.7658 | 0.5375 |
| Logistic Regression | 0.7602 | 0.7446 | 0.5007 |

![Precision and recall across thresholds for the selected model](reports/figures/09_threshold_analysis.png)

The project uses a stratified 80/20 split with seed 42. Each training fold fits its own imputation, outlier clipping, scaling and SMOTE steps. The modeling notebook chooses the threshold that maximizes F1 on out-of-fold training predictions.

The [saved metrics](models/evaluation_metrics.json) come from a previously reused test split. Independent validation requires fresh data. This historical analysis is for learning and experimentation. SHAP values describe model behavior and cannot establish causation.

## Run locally

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). From the project root, install dependencies, download the dataset and launch Jupyter.

```bash
uv sync
uv run python src/download_data.py
uv run jupyter lab
```

Run all cells in each notebook in order.

1. [Explore the data](notebooks/01_EDA.ipynb) to review default rates, distributions and repayment patterns.
2. [Train and evaluate](notebooks/02_Modeling.ipynb) to build nine additional features, compare models and save the fitted pipeline to `models/best_pipeline.pkl`.
3. [Explain predictions](notebooks/03_Interpretability.ipynb) to generate [global feature rankings](reports/figures/11_shap_bar.png) and an [individual prediction breakdown](reports/figures/13_shap_waterfall.png).

Raw data and fitted models stay local. Rerunning the notebooks replaces the saved figures and metrics. The `src/create*.py` scripts regenerate notebook source and overwrite manual notebook edits.

## Report and tests

Open the included [Spanish-language HTML report](reports/credit_risk_report.html) locally in a browser. The report can also be rebuilt directly from the saved metrics and figures.

```bash
uv run python src/generate_report.py
uv run python -m unittest discover -s tests -v
```
