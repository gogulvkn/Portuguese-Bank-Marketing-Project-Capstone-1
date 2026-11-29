# Portuguese Bank Marketing: Term Deposit Prediction (Capstone 1)

Predict which bank clients will subscribe to a term deposit after a marketing phone call, so the marketing team can call the most promising clients first.

**Project code:** PRCP-1000 · **Domain:** Finance / Banking · **Language:** Python (Google Colab / Jupyter)

---

## Table of contents
1. [Overview](#overview)
2. [Dataset](#dataset)
3. [Approach](#approach)
4. [Models and results](#models-and-results)
5. [Key findings and recommendations](#key-findings-and-recommendations)
6. [Repository contents](#repository-contents)
7. [How to run](#how-to-run)
8. [Using the saved model](#using-the-saved-model)
9. [Limitations](#limitations)
10. [Reference](#reference)

---

## Overview

The data comes from direct marketing campaigns (phone calls) of a Portuguese bank. Often more than one call to the same client was needed to find out whether the client would subscribe to a term deposit (`yes` / `no`).

The notebook covers every task of the project:

| Task | Where in the notebook |
|---|---|
| **Task 1:** data analysis report | Part A |
| **Task 2:** predictive model | Part B |
| Model comparison report (best model for production) | Part C |
| Report on challenges faced and techniques used | Part D |
| **Task 3:** suggestions to the marketing team | Part E |

## Dataset

- **File:** `bank-additional-full.csv`, 41,188 calls from May 2008 to November 2010 (41,176 after removing 12 duplicate rows).
- **Target:** `y`, whether the client subscribed. Only **11.3%** said yes, so the data is highly imbalanced.
- **20 input columns** in four groups:

| Group | Columns |
|---|---|
| Client | `age`, `job`, `marital`, `education`, `default`, `housing`, `loan` |
| Last contact | `contact`, `month`, `day_of_week`, `duration` |
| Campaign history | `campaign`, `pdays`, `previous`, `poutcome` |
| Economic context | `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`, `nr.employed` |

**Data quirks handled:**
- `unknown` values hide missing information (for example 20.9% of `default`) and are kept as their own category.
- `pdays = 999` means "never contacted before" (96.3% of rows) and becomes a flag.
- `duration` (call length) is only known **after** the call, so it is **excluded** from the model to avoid data leakage.

## Approach

1. **Clean and explore:** inspect quality, remove duplicates, study the subscription rate by every feature, and check correlations.
2. **Prepare features:** flag for `pdays = 999`, `log1p` on skewed count columns, one-hot encoding (`pd.get_dummies`) for text columns, and scaling for Logistic Regression only.
3. **Handle imbalance:** class weights, a stratified 80/20 split, and metrics that suit rare events (PR-AUC, recall, lift) instead of accuracy.
4. **Check for leakage:** LightGBM scores ROC-AUC 0.951 with `duration` but 0.810 without it, so the realistic model leaves it out.
5. **Compare and tune models:** four models with default settings, then the three tree models tuned with the same randomized search (3-fold cross-validation, scored on PR-AUC). The final model is chosen by cross-validated score, not by the test set.
6. **Choose a decision threshold:** 0.677, picked to maximise F1 on cross-validated training predictions.
7. **Evaluate:** classification report, threshold trade-off table, lift table, and feature importance.
8. **Check on future data:** train on the first 80% of calls and test on the latest 20%, because the data is in time order.

## Models and results

**Models:** Logistic Regression (baseline), Random Forest, XGBoost, LightGBM.

Without `duration`, on the 20% test set (8,236 calls, 928 subscribers):

| Model | Default ROC-AUC | Default PR-AUC | Tuned CV PR-AUC | Tuned test ROC-AUC | Tuned test PR-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.800 | 0.445 | not tuned | 0.800 | 0.445 |
| Random Forest | 0.801 | 0.477 | 0.465 | 0.816 | 0.497 |
| XGBoost | 0.807 | 0.477 | 0.464 | 0.814 | 0.485 |
| **LightGBM** | 0.807 | 0.486 | **0.468** | 0.813 | 0.484 |

**Final model: tuned LightGBM (without `duration`).** The three tree models are essentially tied in cross-validation. LightGBM was chosen for the highest CV score and because it is fast and small.

| Metric | Value |
|---|---|
| ROC-AUC | **0.813** |
| PR-AUC | **0.484** (a random model scores 0.113) |
| Threshold | 0.677 |
| "Yes" class precision / recall / F1 | 0.48 / 0.60 / 0.53 |
| Top 10% of clients ranked by the model | convert at **53.2%** (4.7 times the 11.3% average) |
| Top 20% of clients | contain **67.2%** of all subscribers |

> Accuracy (0.88) is not a useful metric here: predicting "no" for everyone already scores 88.7%.

**Check on future data:** on a time-based split the ROC-AUC falls to about **0.69 to 0.70** (0.685 with the economic columns, 0.699 without). The newest calls had a 30.8% subscription rate against 11.3% overall, so the random-split score of 0.813 should be seen as an upper bound and the model should be retrained for each new campaign.

## Key findings and recommendations

| Finding | Evidence |
|---|---|
| Past success is the strongest client signal | Previous campaign success converts at 65.1%; previously contacted clients 63.8% vs 9.3% |
| Cellular beats landline | 14.7% vs 5.2% |
| Repeated calls have diminishing returns | 13.0% at 1 contact, 6.3% at 6 to 10, 3.1% above 10 |
| Some segments respond far better | Students 31.4%, retired 25.3%, age 65 and over 46.9% |
| May is heavily used but weak | 13,767 calls converted at only 6.4% |
| Economic period matters | Euribor 1% or lower: 45.7%; above 4%: 4.8% (mostly two separate periods, not a proven cause) |

**Suggestions to the marketing team (summary):** call clients in order of model score, prefer cellular numbers, call earlier successes first, focus on the best-responding segments, cap attempts at about 3 to 5 per client, pick the call threshold from cost and capacity, and run an A/B pilot while retraining the model every campaign. The full list of ten suggestions is in Part E of the notebook.

## Repository contents

| File / folder | Description |
|---|---|
| `PRCP_1000_Portugese_Bank_Simple_final.ipynb` | Main notebook with the analysis, models and all reports (Parts A to E) |
| `Data/` | Dataset files |
| `bank_model.joblib` | Saved final model (see below) |
| `Project Documentation Term Deposit Prediction for a Portuguese Bank.pdf` | Full project documentation |
| `PRCP-1000-Portuges_Bank_datamites_intern.docx` | Original problem statement |
| `README.md` | This file |

## How to run

**In Google Colab (recommended)**
1. Upload `bank-additional-full.csv` to Google Drive (or place it in a `Data` folder).
2. In cell **A2**, set `DATA_DIR` to the folder that contains the file. If the file is inside a `bank-additional` subfolder, change the path to `f"{DATA_DIR}/bank-additional/bank-additional-full.csv"`.
3. Open the notebook in Colab and choose **Runtime → Restart and run all**. It takes about 7 minutes; cell B4 (tuning) is the slowest.

**Locally**
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm joblib jupyter
jupyter notebook PRCP_1000_Portugese_Bank_Simple_final.ipynb
```
Outside Colab the notebook reads from a local `Data/` folder. All random steps use seed 42, but scores can shift by a few thousandths between library versions.

## Using the saved model

`bank_model.joblib` is a dictionary with three entries: `model` (the tuned LightGBM), `threshold` (0.677) and `columns` (the column order used in training). Load it with the same scikit-learn and LightGBM versions used for training.

```python
import joblib, numpy as np, pandas as pd

saved = joblib.load("bank_model.joblib")

TEXT_COLS = ["job", "marital", "education", "default", "housing", "loan",
             "contact", "month", "day_of_week", "poutcome"]
NEEDED = ["age"] + TEXT_COLS[:] + ["campaign", "pdays", "previous",
          "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]

def predict_client(raw):
    missing = [f for f in NEEDED if f not in raw]
    if missing:
        raise ValueError(f"Missing fields: {missing}")
    for c in TEXT_COLS:
        if f"{c}_{raw[c]}" not in saved["columns"]:
            raise ValueError(f"'{raw[c]}' is not a valid value for {c}")
    row = pd.DataFrame([raw])
    row["was_contacted_before"] = (row["pdays"] != 999).astype(int)
    row["pdays"] = row["pdays"].replace(999, 0)
    for c in ["campaign", "previous", "pdays"]:
        row[c] = np.log1p(row[c])
    row = pd.get_dummies(row, dtype=int).reindex(columns=saved["columns"], fill_value=0)
    score = float(saved["model"].predict_proba(row)[0, 1])
    return ("Yes" if score >= saved["threshold"] else "No"), round(score, 3)

client = {"age": 67, "job": "retired", "marital": "married", "education": "university.degree",
          "default": "no", "housing": "yes", "loan": "no", "contact": "cellular", "month": "mar",
          "day_of_week": "thu", "campaign": 1, "pdays": 999, "previous": 0, "poutcome": "nonexistent",
          "emp.var.rate": -1.8, "cons.price.idx": 92.9, "cons.conf.idx": -46.2,
          "euribor3m": 1.3, "nr.employed": 5099.1}
print(predict_client(client))   # ('No', 0.593)
```

**Reading the score:** the model uses class weights, so the score ranks clients but is **not** a true probability. "Yes" means the score reaches the threshold. A "No" means lower priority, not that the client will never subscribe. Do not include `duration`; it is unknown before a call.

## Limitations

- Models were compared on the test set; a stricter design would use cross-validation only and keep the test set for one final check.
- The tuning search is small (10 combinations per model), and results come from one random seed. Differences of about 0.01 between the tree models are within normal variation.
- Headline scores use a random split of time-ordered data; the time-based check gives a more realistic estimate.
- The data covers 2008 to 2010 (including a financial crisis), so behaviour today may differ.
- The model uses `age` and `marital` status, which need a fairness and compliance review before real use.

## Reference

S. Moro, R. Laureano and P. Cortez. *Using Data Mining for Bank Direct Marketing: An Application of the CRISP-DM Methodology.* ESM'2011, pp. 117-121, Guimarães, Portugal, 2011.
