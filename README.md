# DSCI 573 Project — Home Credit Default Risk (Group 44)

**Team Members (Group 44):**
- Abhishek Sharma (`abhish17@ubc.ca`)
- Patrick (`patlipas@ubc.ca`)
- Arunark (`arunark3@ubc.ca`)

## Problem Description

This project builds a supervised binary classification pipeline to predict whether a loan applicant will experience payment difficulties (`TARGET = 1`) or repay on time (`TARGET = 0`) using the **Home Credit Default Risk** dataset.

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

## Reproducing Milestone 1

Open `notebooks/milestone1.ipynb` in JupyterLab (from the `notebooks/` directory) and run **Kernel > Restart Kernel and Run All Cells**.
