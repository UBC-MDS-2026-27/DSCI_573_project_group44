# DSCI 573 Project — Home Credit Default Risk (Group 44)

**Team Members (Group 44):**
- Abhishek Sharma (`abhish17@ubc.ca`)
- Patrick (`patlipas@ubc.ca`)
- Arunark (`arunark3@ubc.ca`)

## Problem Description

This project builds a supervised binary classification pipeline to predict whether a loan applicant will experience payment difficulties (`TARGET = 1`) or repay on time (`TARGET = 0`) using the **Home Credit Default Risk** dataset.

## Project Summary

We predict whether a Home Credit loan applicant will have payment difficulties (`TARGET = 1`, ~8% of applicants) from application data. Models are compared with 5-fold stratified cross-validation on a 40,000-row stratified training subsample, using ROC AUC as the metric.

**Final model:** Optuna-tuned LightGBM (`is_unbalance=True`) with engineered features (credit/annuity-to-income ratios, employment-to-age ratio, external-score mean/min/std) and a 60% missingness filter.

| | ROC AUC |
|---|---|
| Mean CV score (train) | 0.747 (+/- 0.007) |
| Test score | 0.745 |

## Reproducing the Analysis

1. Set up the environment with `uv sync`. The pinned dependencies include `scikit-learn`, `lightgbm`, `optuna` and `shap`. (See below)
2. Place `application_train.csv` in `data/raw/` (see Data Acquisition above).
3. Run `uv run jupyter lab`, open `notebooks/milestone2.ipynb` from the `notebooks/` directory, and choose **Kernel > Restart Kernel and Run All Cells**. This notebook runs the full pipeline: Milestone 1 (Sections 1–9) followed by Milestone 2 (Sections 10–16). `notebooks/milestone1.ipynb` is kept unchanged as the Milestone 1 submission.

## Approximate Run Times

- Optuna study (Section 13, 20 trials × 5-fold CV): ~7 minutes
- SHAP explanations (Section 14, 2,000 rows): under 1 minute
- Full `milestone2.ipynb` run: ~15 minutes on a laptop CPU

## Environment Setup (`uv`)

1. Clone the repository:

   ```bash
   git clone https://github.ubc.ca/mds-2026-27/DSCI_573_project_group44.git
   cd DSCI_573_project_group44
   ```

2. Install pinned dependencies with `uv`:

   ```bash
   uv sync
   ```

3. Launch JupyterLab:

   ```bash
   uv run jupyter lab
   ```

## Data Acquisition & Subsampling

1. Log into Kaggle, visit the [Home Credit Default Risk Rules page](https://www.kaggle.com/competitions/home-credit-default-risk/rules), and accept the competition rules.
2. Download `application_train.csv` and place it at `data/raw/application_train.csv`.
3. Running Sections 1–2 in `notebooks/milestone1.ipynb` performs an 80/20 stratified train/test split (`RANDOM_STATE = 123`), saves the locked test set to `data/processed/test.csv`, and generates a stratified 40,000-row training subsample (`data/processed/train_subsample.csv`) used across Milestone 1 and Milestone 2.