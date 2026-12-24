# FraudLens: card fraud detection with a decision layer

**Built by [Pratiksha Boro](https://github.com/Pratikshaboro25)**

FraudLens scores card transactions for fraud risk and routes each one to **approve**, **manual review** or **flag for potential rejection**. It runs on the public ULB/Worldline dataset of real (anonymised) European card transactions. Transactions are put in time order: models are trained on the earliest 60%, tuned on the next 20% and evaluated once on the last, untouched 20%. A Streamlit dashboard shows the results, explains individual scores and lets you test thresholds and cost assumptions.

**Live demo:** _link will be added after deployment to Streamlit Community Cloud_

![Executive risk overview](docs/screenshots/1_executive_overview.png)

## The business problem

A fraud team has to balance three costs. Fraud it misses becomes a loss. Legitimate customers it blocks get annoyed and may leave. Every case it sends to analysts takes their time. A model's score is only useful once it becomes a decision, so FraudLens goes past "model accuracy" and asks:

- How many frauds does the policy flag, and how many get through?
- How many legitimate customers get flagged?
- How many manual reviews does the policy create?
- How do these trade-offs move as the thresholds or cost assumptions change?

## Results (historical evaluation on the test period)

The test period is the last 20% of transactions in time order: 56,746 transactions over about 7.7 hours, of which **74 are frauds** (0.13%). Neither the models nor the thresholds saw it before the final evaluation.

| Model (chosen on validation) | Test Average Precision | Test ROC-AUC | Precision | Recall |
|---|---|---|---|---|
| **Random Forest + class weights** (selected) | **0.816** (95% bootstrap range 0.735–0.891) | 0.952 | 0.903 | 0.757 |
| Random Forest + SMOTE | 0.821 | 0.973 | 0.982 | 0.757 |
| Random Forest, no rebalancing | 0.796 | 0.950 | 0.915 | 0.730 |
| LightGBM | 0.787 | 0.971 | 0.900 | 0.730 |
| Logistic Regression + SMOTE | 0.754 | 0.982 | 0.980 | 0.676 |
| Logistic Regression + class weights | 0.746 | 0.983 | 0.961 | 0.662 |
| Logistic Regression, no rebalancing | 0.696 | 0.973 | 0.718 | 0.689 |
| Baseline (amount + hour only) | 0.003 | 0.632 | 0.000 | 0.000 |

Precision and recall use each model's F1-best threshold, which was chosen on validation and applied unchanged to test. Fraud prevalence in the test period is 0.13%, so a random ranking scores an Average Precision of about 0.0013 and a ROC-AUC of 0.5. The models output risk scores between 0 and 1. These scores rank transactions but were not calibrated, so they should not be read as the probability that a transaction is fraud. For example, the 17 test transactions the selected forest scored between 0.5 and 0.8 (average 0.68) were 94% fraud.

**The three-tier policy on the test period.** Review if score ≥ 0.033; flag for rejection if score ≥ 0.346. Both thresholds were chosen on validation.

| | Count |
|---|---|
| Frauds flagged (sent to review or rejection) | **63 of 74** (85%) |
| Frauds approved | 11 |
| Sent to manual review | 130 (123 legitimate) |
| Flagged for potential rejection | 62 (6 legitimate) |
| Legitimate transactions flagged in total | 129 of 56,672 (0.23%) |

These counts are historical: they show where the policy routed real frauds. How many frauds would actually be **prevented** depends on reviewers. Rejected frauds count as prevented; reviewed frauds are prevented at the reviewer catch rate, and the rest are missed along with the approved ones. At the default 100% catch rate, 63 would be prevented and 11 missed. At 50%, the simulator shows 59.5 expected prevented and 14.5 expected missed (56 + 0.5 × 7, and 11 + 0.5 × 7). With 74 test frauds, one case moves the rate by more than a percentage point; the bootstrap range for the share of frauds flagged is 77–93%.

### What the results do and don't show

- **The random forest with class weights was selected because it had the highest Average Precision on validation.** On test, the SMOTE forest scored marginally higher (0.821 vs 0.816). The paired bootstrap difference ranges from −0.022 to +0.008, so the test data cannot separate the two, and the model was not switched after looking at test.
- **LightGBM was tested but not selected.** It had the best validation ROC-AUC (0.982) but a lower validation Average Precision (0.752 vs 0.780), which is the metric that matters for a rare class. Its test AP is also lower, although that difference is not reliable either (−0.003 to +0.063).
- **Rebalancing helped logistic regression clearly** (validation AP 0.63 → 0.76–0.77). For the random forest it helped only a little: class weights gave 0.765 → 0.780, and SMOTE gave no gain (0.763).
- **Amount and time alone are weak predictors.** The baseline that sees only amount and hour reached a test AP of 0.0030, against a prevalence of 0.0013, and a ROC-AUC of 0.632. That is some signal, but far too little to act on: at its validation-chosen threshold it flagged none of the test frauds, and on validation it ranked no better than random (AP 0.0010, ROC-AUC 0.46). Nearly all the useful signal is in the anonymised V-components.
- **Precision-recall metrics say more than ROC-AUC here.** ROC-AUC does not change with the fraud rate; it measures how well frauds are ranked above legitimate transactions across all thresholds. With about 770 legitimate transactions per fraud in the test period, a false-positive rate that looks small on the ROC curve can still mean many false alarms for each fraud found. Every serious model has a ROC-AUC above 0.95, yet their precision-recall curves differ a lot. Accuracy is not reported at all: labelling everything "legitimate" is 99.87% accurate on test and catches nothing.
- **Some missed frauds are large.** The biggest fraud that got through was 1,097 units, scored at about 0 by the model. Fraud value is concentrated: the largest 10% of frauds carry 62% of all fraud amount.

## Hypothetical cost view (not measured business impact)

The dataset contains no review costs, chargeback data or customer-impact data. Any money figure is therefore an illustration under assumptions you can edit in the simulator:

| Default assumption | Value |
|---|---|
| Cost per manual review | 5 |
| Cost per legitimate transaction declined | 25 |
| Share of a missed fraud's amount that is lost | 100% |
| Share of reviewed frauds that reviewers catch | 100% |

Under these defaults the test-period policy has an estimated total of 3,162 units (fraud loss 2,362 + reviews 650 + false declines 150). Approving everything would cost 7,728 units (all fraud amount lost). These are illustrative outcomes, not savings. Amounts are in the dataset's own units; the currency is not published. The cost curve on test keeps falling for review thresholds a little above the validation-chosen one, so the policy is not optimal for this particular test window. Nothing was re-tuned on test.

![Threshold and cost simulator](docs/screenshots/5_threshold_cost_simulator.png)

## Methodology

**Data.** 284,807 transactions from two days in September 2013, with 492 frauds. Columns: `Time` (seconds since the first transaction), `Amount`, `Class` and `V1`–`V28`. The V-columns are principal components released by the data owner to protect confidentiality.

**Validation and cleaning.** The pipeline checks the file's MD5, the schema, missing values (none), negative amounts (none) and time ordering. It removes 1,081 exact duplicate rows, 19 of them frauds, so the same transaction cannot appear in both training and evaluation. 283,726 rows remain.

**Chronological split.** Transactions are ordered by `Time` and split 60/20/20 **by transaction count**, not by elapsed time. Because volume varies through the day, the periods differ in length: train covers hours 0–33.4, validation 33.4–40.3 and test 40.3–48.0. A random split would let the model learn from the future and inflate results.

**Features.** `V1`–`V28`, `log_amount = log(1 + Amount)` and `hour = (Time // 3600) % 24`. The hour is relative to the first transaction, not a clock hour. Raw `Time` is excluded, because it would only tell the model which split a row is in.

**Leakage controls.**
- Scaling is fitted inside each model pipeline on training data only.
- SMOTE runs inside an `imblearn` pipeline, so synthetic frauds are created only from training rows and never touch validation or test.
- Model choice, the F1 threshold and the review/reject thresholds are all fixed on validation before test is scored.
- Tests check these guards. For example, one test confirms SMOTE changes the training set only during `fit`.

**Models.**
- A baseline that sees only amount and hour.
- Logistic regression and a random forest, each with no rebalancing, with class weights and with SMOTE.
- LightGBM, included as a candidate to check whether boosting earns its complexity here. It did not beat the forest on validation.

**Selection and thresholds.**
- The model with the highest validation Average Precision is selected.
- The F1-best threshold is chosen on validation.
- The two policy thresholds minimise the hypothetical total cost on validation, under the default assumptions above.

**Uncertainty.** 1,000 bootstrap resamples of the test transactions, with a fixed seed, give 95% ranges for the selected model's metrics. Paired AP differences against every other model are computed on the same resamples. The resampling treats transactions as independent. The intervals therefore reflect sampling noise within this test window only. They do not capture drift over time, dependence between transactions of the same card, or how results would differ in another period.

**SQL analytics.** Fraud prevalence, the hourly pattern (with a 3-hour rolling window), amount bands and deciles, and fraud-value concentration are computed with DuckDB from [`sql/analytics.sql`](sql/analytics.sql), using CTEs, window functions, `NTILE` and quantiles.

**Explainability.**
- *Global:* permutation importance on validation, measured as the drop in Average Precision when a feature is shuffled. V14 and V4 matter most for the selected model.
- *Individual:* each transaction's score is broken into feature contributions.
  - Random forest: decision-path decomposition, in units of the forest's uncalibrated risk score.
  - LightGBM: TreeSHAP via `pred_contrib`.
  - Logistic regression: coefficient × standardised value.
  - Tests confirm that each method's contributions add up to the model's score.
- A separate SHAP library was not needed for this.
- *Limits:* the V-components are anonymised, so an explanation can say "V14 pushed this score up" but cannot say what V14 means in the real world. FraudLens does not guess.

![Model comparison](docs/screenshots/3_model_comparison.png)

## Dashboard

| Page | What it shows |
|---|---|
| Executive Risk Overview | Headline metrics, policy outcome on test, hourly volume and fraud, data splits |
| Transaction Analytics | Fraud rate by hour and amount band, amount profile by class, a filterable test-period transaction table |
| Model Comparison | All models on validation or test, bootstrap uncertainty, PR and ROC curves, class weights vs SMOTE, permutation importance |
| Fraud Risk Scoring | Historical evaluation using the saved test-period scores (not live scoring of new transactions): policy routing, filters, look-up by transaction id, top factors behind a chosen score |
| Threshold & Cost Simulator | Editable thresholds and cost assumptions; frauds flagged and approved (historical), expected frauds prevented and missed, legitimate customers flagged, review workload and hypothetical cost |

Every page labels its numbers as either **historical evaluation** (measured on labelled data) or **hypothetical** (dependent on assumptions). Tables can be downloaded as CSV.

<table><tr>
<td><img src="docs/screenshots/2_transaction_analytics.png" alt="Transaction analytics"></td>
<td><img src="docs/screenshots/4_fraud_risk_scoring.png" alt="Fraud risk scoring"></td>
</tr></table>

## Tech stack

Python 3.13 · pandas · scikit-learn · imbalanced-learn · LightGBM · DuckDB (SQL) · Streamlit · Plotly · pytest · Ruff · GitHub Actions

## Run it locally

```bash
git clone https://github.com/Pratikshaboro25/Credit-Card-Fraud-Detection.git
cd Credit-Card-Fraud-Detection
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

# Dashboard only (uses the committed results in data/processed)
streamlit run app/streamlit_app.py

# Full pipeline (needs the raw data, see below); takes about 20 minutes on 2 CPU cores
python -m fraudlens.pipeline

# Checks
ruff check .
python -m pytest            # add -m "not slow" to skip the end-to-end pipeline test
```

**Getting the raw data.** Download `creditcard.csv` (about 144 MB) from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it at `data/raw/creditcard.csv` (or keep the Kaggle zip as `data/raw/creditcardfraud.zip` and the pipeline will extract it). The raw file is not committed. The pipeline refuses to run unless its MD5 is `e90efcb83d69faf99fcab8b0255024de`. Results are reproducible: seed 42, pinned dependency versions and a deterministic split.

**Deploying.** On [Streamlit Community Cloud](https://share.streamlit.io), point a new app at this repository with main file `app/streamlit_app.py`. It installs `requirements.txt`, needs no secrets or paid APIs, and reads the committed results in `data/processed`.

## Project structure

```
fraudlens/     pipeline: data checks, features, models, evaluation, decision policy, explanations, bootstrap
sql/           DuckDB analytics queries
app/           Streamlit dashboard (5 pages)
data/processed small result files used by the dashboard (raw data is not committed)
tests/         pytest suite; uses synthetic fixtures, never the real data
```

## Limitations

- **Short, old window.** Two days of transactions from 2013, from one European card issuer. The test period is about 7.7 hours with 74 frauds, and covers only one part of the daily cycle. Fraud patterns drift, so these results do not show how a model would hold up over months.
- **Anonymised features.** V1–V28 have no published meaning, so explanations cannot be turned into business rules, and no merchant, card or customer history features can be engineered.
- **No real costs.** All money figures are hypothetical. The decision thresholds would need to be re-chosen with a real cost model and real reviewer capacity.
- **Labels as given.** Fraud labels come from the data owner. Fraud that was never detected would appear as legitimate.
- **Single split.** Each model was fitted once on one chronological split; there was no rolling or time-series cross-validation.

## Data source and licence

Dataset: *Credit Card Fraud Detection*, Machine Learning Group, Université Libre de Bruxelles, with Worldline. It is published on [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) under the [Database Contents License (DbCL) v1.0](https://opendatacommons.org/licenses/dbcl/1-0/).

Reference: A. Dal Pozzolo, O. Caelen, R. A. Johnson and G. Bontempi, "Calibrating Probability with Undersampling for Unbalanced Classification," *IEEE Symposium Series on Computational Intelligence and Data Mining (CIDM)*, 2015.
