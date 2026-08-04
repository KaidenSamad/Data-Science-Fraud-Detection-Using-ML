# Fraud Detection Using Machine Learning

An end-to-end machine learning project that flags fraudulent mobile-money transactions. It covers exploratory data analysis, feature selection, model training with a scikit-learn pipeline, threshold tuning, and a Streamlit web app for making predictions on individual transactions.

---

## Project Contents

| File | Description |
| --- | --- |
| [analysis_model.ipynb](analysis_model.ipynb) | Full analysis: EDA, feature engineering, model training, evaluation, and threshold tuning |
| [fraud_detection.py](fraud_detection.py) | Streamlit web app that loads the trained model and predicts on user-entered transactions |
| [fraud_detection_pipeline.pkl](fraud_detection_pipeline.pkl) | Serialized scikit-learn pipeline (preprocessing + classifier) |
| `AIML Dataset.csv` | Source dataset (~494 MB, not tracked in git) |

---

## Dataset

Simulated mobile-money transaction log with **6,362,620 rows** and 11 columns.

| Column | Meaning |
| --- | --- |
| `step` | Time unit (hours) since the start of the simulation |
| `type` | Transaction type: `PAYMENT`, `TRANSFER`, `CASH_OUT`, `CASH_IN`, `DEBIT` |
| `amount` | Transaction amount |
| `nameOrig` / `nameDest` | Sender and receiver account IDs |
| `oldbalanceOrg` / `newbalanceOrig` | Sender balance before / after the transaction |
| `oldbalanceDest` / `newbalanceDest` | Receiver balance before / after the transaction |
| `isFraud` | Target label — 1 if the transaction was fraudulent |
| `isFlaggedFraud` | Rule-based flag from the source system |

**Class imbalance:** only 8,213 of 6,362,620 transactions are fraud — **0.13%**. This imbalance drives most of the modeling decisions below.

The dataset is not committed to the repo because of its size. Place `AIML Dataset.csv` in the project root before running the notebook.

---

## Findings from the EDA

- Fraud occurs **only** in `TRANSFER` (0.77% fraud rate) and `CASH_OUT` (0.18%) transactions — the rate is exactly 0 for `PAYMENT`, `CASH_IN`, and `DEBIT`.
- Fraud is **not time-dependent**: the count of frauds per `step` shows no meaningful trend, so `step` was dropped from the feature set.
- Fraudulent transfers frequently drain the sender's account to exactly zero (`oldbalanceOrg > 0` and `newbalanceOrig == 0`).
- `oldbalanceOrg` and `newbalanceOrig` are almost perfectly correlated (0.999), as are the two destination balance columns (0.977).
- No missing values anywhere in the dataset.
- Transaction amounts are heavily right-skewed and need a log transform to be readable in a histogram.

---

## Modeling

**Features used:** `type` (categorical), `amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`.

**Dropped:** `nameOrig`, `nameDest` (high-cardinality IDs with no predictive signal), `isFlaggedFraud` (leakage from an existing rule), `step` (no time dependence).

**Pipeline:**

```
ColumnTransformer
  ├── StandardScaler        → numeric columns
  └── OneHotEncoder(drop='first') → type
        ↓
LogisticRegression(class_weight='balanced', max_iter=1000)
```

`class_weight='balanced'` compensates for the 0.13% fraud rate so the model doesn't simply learn to predict "not fraud" for everything.

**Split:** 70/30 train/test, stratified on `isFraud` to preserve the fraud ratio in both sets.

---

## Results

Evaluated on the 1,908,786-row test set (2,464 actual frauds).

### Default threshold (0.5)

| Class | Precision | Recall | F1 |
| --- | --- | --- | --- |
| Not fraud | 1.00 | 0.95 | 0.97 |
| **Fraud** | **0.02** | **0.95** | **0.04** |

Overall accuracy: **94.75%**

```
Confusion matrix
                 Predicted
                 No fraud    Fraud
Actual  No fraud  1,806,242  100,080
        Fraud           129    2,335
```

The model catches 95% of fraud but raises ~100,000 false alarms. Accuracy looks strong only because the negative class dominates — with a 0.13% fraud rate, predicting "not fraud" every time would score 99.87%. **Accuracy is the wrong metric here**; precision and recall on the fraud class are what matter.

### Tuned threshold (0.998)

Sweeping the decision threshold with a precision–recall curve and selecting the lowest threshold that reaches 50% precision:

| Class | Precision | Recall | F1 |
| --- | --- | --- | --- |
| Not fraud | 1.00 | 1.00 | 1.00 |
| **Fraud** | **0.50** | **0.54** | **0.52** |

```
Confusion matrix
                 Predicted
                 No fraud    Fraud
Actual  No fraud  1,904,982    1,340
        Fraud         1,124    1,340
```

False positives drop from 100,080 to 1,340 — a 98.7% reduction — at the cost of recall falling from 0.95 to 0.54. Which trade-off is right depends on the cost of a missed fraud versus the cost of investigating a false alarm.

---

## Running the Project

### Setup

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install pandas numpy matplotlib seaborn scikit-learn joblib streamlit
```

### Notebook

Put `AIML Dataset.csv` in the project root, then open [analysis_model.ipynb](analysis_model.ipynb) and run all cells. The final cells write `fraud_detection_pipeline.pkl`.

### Web app

```powershell
streamlit run fraud_detection.py
```

Opens a browser form where you enter a transaction type, amount, and the four balance fields, then press **Predict** to get a fraud / not-fraud verdict.

---

## Known Limitations

- **The app uses the default 0.5 threshold.** [fraud_detection.py:42](fraud_detection.py#L42) calls `model.predict()`, which applies the untuned cutoff — so it inherits the 2% fraud precision, not the tuned 50%. Switching to `model.predict_proba(input_data)[0][1] >= 0.998` would apply the tuned threshold.
- **Logistic regression only.** No tree-based baseline (random forest, gradient boosting) was trained for comparison, and these usually perform better on tabular fraud data.
- **No engineered features in the model.** `balanceDiffOrig` and `balanceDiffDest` are created during EDA but never passed to the pipeline, even though the balance-drains-to-zero pattern looked informative.
- **No cross-validation.** Results come from a single train/test split; `train_test_split` is called without `random_state`, so re-running the notebook produces slightly different numbers.
- **Simulated data.** The dataset is synthetic, so metrics won't transfer directly to real transaction streams.
