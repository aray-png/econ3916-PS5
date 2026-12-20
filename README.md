# Econ 3916 PS5: Credit Default Model Evaluation

**Author:** Abigail Ray
**Notebook:** `PS5econ3916.ipynb` (Google Colab)

## Overview

This project acts as a model risk review of a credit scoring model before it goes into production. Using simulated loan applications, it asks whether a vendor's claimed 93% accuracy means anything, builds and compares several in-house models, picks a decision threshold based on business costs, checks that the model's probabilities can be trusted, and ends with a recommendation to the head of risk.

## Data

The data are 10,000 simulated loan applications with a binary `default` outcome. About 7% of applicants default.

| Type | Features |
|---|---|
| Real predictors (they affect default) | `income`, `debt_to_income`, `credit_history_years`, `prior_delinquencies`, `loan_amount` |
| Noise (no effect on default, by design) | `application_day_of_week`, `application_hour`, `referral_channel`, `device_type`, `vendor_score_x` |

Default was generated from a logistic model. Loan amount affects risk through the loan-to-income ratio. The data were split 70/30 into train (7,000) and test (3,000) before any analysis. The split is stratified, so both sets keep the 7% default rate. **Every reported number comes from the test set.** Thresholds and recalibration were tuned on cross-validated training predictions only.

**Files.** The first cell of the notebook generates these with a fixed seed (42), so every run produces the same data:
- `train.csv`, `test.csv`: the two data splits
- `data_generating_process.json`: the true coefficients, the intercept, and the lists of real and noise features

## Analysis Steps

1. **Data.** Simulate the applications, split train/test, and summarize the test set.
2. **Null baseline.** Predicting "no default" for everyone scores **92.93%** accuracy. This is the floor any model must beat.
3. **Penalised regression.** Fit logistic, LASSO and Ridge models, with the penalty strength chosen by 5-fold cross-validation. LASSO dropped 2 of the 5 noise features and kept all 5 real ones.
4. **Random forest.** 500 trees. Compares out-of-bag and test scores, and built-in (MDI) importance against permutation importance. Discusses why importance is not the same as effect, using `loan_amount` as the example.
5. **Classification metrics.** Confusion matrix, precision, recall, F1, ROC AUC and PR AUC. Explains why ROC AUC looks better than it is at 7% prevalence.
6. **Cost-based threshold.** A missed default costs 60% of principal. A wrongly declined good applicant costs 10% (8% lost margin plus 2% reputational cost). Builds the expected-cost curve and shows how the best threshold moves as the cost ratio changes.
7. **Model comparison (McNemar's test).** A paired test of the random forest against the penalised logistic model on the same test applicants.
8. **Calibration.** Reliability diagram, Brier score decomposition, Platt scaling and isotonic regression.
9. **Recommendation.** A memo to the head of risk.

## Key Results

| Model | Accuracy | ROC AUC | PR AUC |
|---|---|---|---|
| Null baseline | 92.93% | 0.500 | 0.071 |
| LASSO logistic | 93.10% | 0.792 | 0.301 |
| Random forest | 92.93% | 0.765 | — |

- **The forest does not beat the logistic model.** Its AUC is lower (95% bootstrap CI for the difference: −0.044 to −0.012), and McNemar's test finds no accuracy advantage (b = 1, c = 6, exact p = 0.125).
- **Cost-minimizing threshold: 0.129** instead of the default 0.5. This is close to the theoretical value C_FP / (C_FP + C_FN) = 0.143. At this threshold expected loss falls from 765 USD (approve everyone) to **542 USD per application**, and the model catches 105 of 212 defaulters.
- **Calibration:** the model's predicted probabilities match observed default rates (6.8% predicted vs 7.1% observed). Recalibration doesn't help, so the threshold is valid.

## Recommendation

Don't sign the vendor based on its 93% accuracy claim, because approving everyone already scores that well. Approve the in-house penalised logistic model, and decline applicants whose predicted default probability is above **13%**. The main caveat is that these results come from simulated data. The model has to be validated on real historical loans before it goes live.

## How to Run

Open `PS5econ3916.ipynb` in Google Colab and run the cells from top to bottom, using **Runtime → Restart session and run all**. You don't need to upload anything: the first cell simulates the data and writes the CSV files that the later cells read.

**Requirements:** Python 3, `numpy`, `pandas`, `scipy`, `scikit-learn`, `statsmodels`, `matplotlib`. All of these come preinstalled in Colab.
