# ECON 5200, Problem Set 5: The Model They Want to Act On

This folder holds my work for Problem Set 5. The notebook builds a simulated customer dataset, trains and evaluates a churn model, and shows why predicting who will churn is not the same as knowing who a discount will retain.

## What is in this folder

| File | What it is |
|---|---|
| `Econ_5200_PS5.ipynb` | The main notebook. It follows the assignment in order: Phase 1 (pipeline), Phase 2 (evaluation), Phase 3 (shipping the code), Phase 4 (AI-assisted uplift and the engagement memo), and a final "Truth and headline numbers" cell. |
| `src/churn_pipeline.py` | The reusable module from Phase 3. It builds the pipeline and includes a check that fails if preprocessing is fitted on the test rows. The notebook writes this file in its Phase 3 cell. |
| `ai-appendix.md` | The full record of my AI use in Phase 4: both prompt versions, the raw replies, what I rejected, and one line on every change I made. |

## What the notebook does

- **Data.** It simulates 10,000 customers in four segments with a fixed seed (42). The discount is given at random to half of them. The true effect of the discount on each customer is stored in the data, so the models can be scored against it.
- **Phase 1.** A pipeline where imputing, scaling and encoding happen inside cross-validation, a measurement of how much a leak inflates the score, and a comparison of penalised logistic regression with a random forest.
- **Phase 2.** The evaluation a decision-maker needs: precision-recall, calibration, top-decile lift, and expected revenue at several targeting depths. It then checks the churn model against the simulated truth.
- **Phase 4.** An uplift analysis (T-learner and S-learner, Qini curves) written with an AI assistant, and a short memo to the growth lead.

## Main findings

- The churn model ranks customers by risk reasonably well and is reasonably calibrated.
- Risk is almost unrelated to who responds to the discount, so targeting by risk loses money on the simulated truth.
- The uplift models do better than random targeting but only weakly, and their rankings are unstable when the training data is resampled.
- A randomised experiment is the way to get better evidence for a targeting model.

All numbers in the written sections come from the last code cell, "Truth and headline numbers".

## How to run

1. Open `Econ_5200_PS5.ipynb` in Google Colab or Jupyter.
2. Choose Runtime › Restart and run all. The notebook creates `src/churn_pipeline.py` itself and needs no input files.
3. Packages used: numpy, pandas, scipy, scikit-learn and matplotlib.

Everything is seeded, so the results are the same each time it is run.

## AI use

Phase 4 was written with an AI assistant using the P.R.I.M.E. framework. The exchange is in `ai-appendix.md`.
