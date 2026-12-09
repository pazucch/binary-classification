# Binary Classification — Machine Learning

An end-to-end, modular machine learning pipeline in Python designed to train, compare, explain, and deploy binary classification models across three distinct real-world domains: **finance**, **healthcare**, and **communication**.

> The full technical report in PDF (methodology, threshold engineering, and detailed analysis) is available in the [`reports/`](reports/) folder.

---

## Project Architecture

```text
├── data/            # Raw and cleaned datasets (processed)
├── models/          # Serialized trained pipelines and validation artifacts (.joblib)
├── notebooks/       # End-to-end showcase notebook (pipeline_completo.ipynb)
├── outputs/         # Evaluation figures (.png), metrics (.csv), and test predictions (.csv)
├── reports/         # Complete technical report in PDF
├── src/             # Modular source code (data, preprocessing, models, evaluation, thresholds, explainability)
├── tests/           # Automated test suite with pytest
├── train.py         # Stage 1: preprocessing, hyperparameter tuning, and validation
└── evaluate.py      # Stage 2: final test evaluation, threshold policy, and SHAP analysis
```

---

## Methodology & Data Integrity

1. **Leakage-Free Splitting:** Each dataset is split using stratified sampling into **60% Train**, **20% Validation**, and **20% Test**. All transformers (imputation, scaling, encoding, and vectorization) are encapsulated within Scikit-learn `Pipeline` objects fitted strictly on training folds.
2. **Domain-Specific Preprocessing:**
   - **Finance (Credit Card Default):** One-Hot Encoding for categorical attributes (`SEX`, `EDUCATION`, `MARRIAGE`) and median imputation + `StandardScaler` for numeric features ($N = 30,000$; 22.12% default rate).
   - **Healthcare (Pima Indians Diabetes):** Biologically implausible zero values (`Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`) are treated as missing (`NaN`) and imputed via training-fold medians ($N = 768$; 34.90% positive rate).
   - **Communication (SMS Spam Collection):** Exact duplicate messages (403 redundant entries) are removed prior to data splitting to prevent memorization leakage ($N = 5,169$ unique messages; 12.63% spam rate), followed by TF-IDF vectorization.
3. **Hyperparameter Optimization:** 5-fold stratified `GridSearchCV` optimizing **Average Precision (AP)** for imbalanced domains (Finance, Communication) and **AUC-ROC** for clinical discrimination (Healthcare).

---

## Algorithm Selection: Rationale & Test Results

| Domain            | Dataset               | Selected Model          | Selection Rationale (Beyond Benchmark)                                                                                                                                                                 | Test AUC-ROC |  Test AP   |
| :---------------- | :-------------------- | :---------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :----------: | :--------: |
| **Finance**       | Credit Card Default   | **Random Forest**       | Captures non-linear interactions between payment delays (`PAY_0`) and credit limits (`LIMIT_BAL`), resists heavy-tailed outliers, and provides stable probability calibration for decision thresholds. |  **0.7737**  | **0.5555** |
| **Healthcare**    | Pima Indians Diabetes | **Random Forest**       | Models compound biological thresholds (e.g., `Glucose` $\times$ `BMI`) while bagging reduces variance and prevents overfitting on a small clinical sample ($N = 768$) compared to sequential boosting. |  **0.8226**  | **0.7083** |
| **Communication** | SMS Spam Collection   | **Logistic Regression** | TF-IDF representations create thousands of sparse, high-dimensional features where L2-regularized linear hyperplanes ($C = 10$) generalize cleanly without overfitting.                                |  **0.9881**  | **0.9600** |

---

## Three-Tier Operational Decision Policy

Instead of relying on an arbitrary `0.50` binary cutoff, predictions are routed into three actionable zones using thresholds ($t_1$ and $t_2$) calibrated strictly on the validation set:

- **Automatic Negative ($p < t_1$):** High-confidence negative predictions cleared automatically.
- **Manual Review ($t_1 \le p < t_2$):** Borderline cases routed to human analysts or clinicians.
- **Automatic Positive ($p \ge t_2$):** High-confidence positive predictions flagged or blocked immediately.

| Domain            | Thresholds ($t_1$ / $t_2$) | Total Automation | Manual Review  | Auto-Zone False Positives  |  Auto-Zone False Negatives   |
| :---------------- | :------------------------: | :--------------: | :------------: | :------------------------: | :--------------------------: |
| **Finance**       |      `0.15` / `0.70`       |    **52.60%**    | 47.40% (2,844) | 39 FP (0.83% of negatives) | 280 FN (21.10% of positives) |
| **Healthcare**    |      `0.15` / `0.70`       |    **40.91%**    |  59.09% (91)   | 5 FP (5.00% of negatives)  |  2 FN (3.70% of positives)   |
| **Communication** |      `0.10` / `0.90`       |    **92.65%**    |   7.35% (76)   |   **0 FP (0.00% error)**   |  9 FN (6.87% of positives)   |

---

## Visualizations & Model Explainability (Test Set)

### 1. Finance — Credit Card Default (`Random Forest`)

Recent delinquency status (`PAY_0`, `PAY_2`, `PAY_3`) drives default risk upward, while higher credit limits (`LIMIT_BAL`) and repayment amounts (`PAY_AMT1`–`PAY_AMT3`) mitigate predicted risk.

|                  ROC & Precision-Recall Curves                   |             Probability Distribution ($t_1, t_2$)              |
| :--------------------------------------------------------------: | :------------------------------------------------------------: |
| ![Finance ROC and PR](outputs/figures/curvas_teste_financas.png) | ![Finance Thresholds](outputs/figures/hist_teste_financas.png) |

|                  Confusion Matrix (Threshold = 0.50)                   |         SHAP Feature Importance (Beeswarm)         |
| :--------------------------------------------------------------------: | :------------------------------------------------: |
| ![Finance Confusion Matrix](outputs/figures/matriz_teste_financas.png) | ![Finance SHAP](outputs/figures/shap_financas.png) |

---

### 2. Healthcare — Diabetes Screening (`Random Forest`)

Plasma glucose concentration (`Glucose`) and body mass index (`BMI`) are the primary clinical drivers, followed by `Age` and `DiabetesPedigreeFunction`. Using $t_1 = 0.15$ limits automated false negatives to just 2 out of 54 diabetic patients in the test set.

|                  ROC & Precision-Recall Curves                   |             Probability Distribution ($t_1, t_2$)              |
| :--------------------------------------------------------------: | :------------------------------------------------------------: |
| ![Healthcare ROC and PR](outputs/figures/curvas_teste_saude.png) | ![Healthcare Thresholds](outputs/figures/hist_teste_saude.png) |

|                  Confusion Matrix (Threshold = 0.50)                   |         SHAP Feature Importance (Beeswarm)         |
| :--------------------------------------------------------------------: | :------------------------------------------------: |
| ![Healthcare Confusion Matrix](outputs/figures/matriz_teste_saude.png) | ![Healthcare SHAP](outputs/figures/shap_saude.png) |

---

### 3. Communication — SMS Spam Detection (`Logistic Regression`)

Action-oriented promotional triggers (`to`, `call`, `now`, `your`, `free`) push log-odds toward spam, whereas conversational terms (`my`, `me`, `that`, `it`, `can`) indicate legitimate messages. Setting $t_2 = 0.90$ achieves **100% precision** in the automatic spam zone (zero legitimate messages blocked).

|                       ROC & Precision-Recall Curves                       |                  Probability Distribution ($t_1, t_2$)                  |
| :-----------------------------------------------------------------------: | :---------------------------------------------------------------------: |
| ![Communication ROC and PR](outputs/figures/curvas_teste_comunicacao.png) | ![Communication Thresholds](outputs/figures/hist_teste_comunicacao.png) |

|                       Confusion Matrix (Threshold = 0.50)                       |             SHAP Feature Importance (Beeswarm)              |
| :-----------------------------------------------------------------------------: | :---------------------------------------------------------: |
| ![Communication Confusion Matrix](outputs/figures/matriz_teste_comunicacao.png) | ![Communication SHAP](outputs/figures/shap_comunicacao.png) |

---

## How to execute

1. **Clone the repository and install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run Stage 1 (preprocessing, training, and validation):**
   ```bash
   python train.py
   ```
3. _(Optional)_ Adjust decision thresholds `t1` and `t2` in `src/config.py` based on the validation artifacts generated in `outputs/`.
4. **Run Stage 2 (final test evaluation and SHAP explainability):**
   ```bash
   python evaluate.py
   ```
5. **Run the automated test suite:**
   ```bash
   python -m pytest
   ```

> You can also inspect the complete workflow interactively in [`notebooks/pipeline_completo.ipynb`](notebooks/pipeline_completo.ipynb).

---

## Technologies & Dataset Sources

- **Stack:** Python · Scikit-learn · Pandas · Matplotlib · SHAP · Pytest · Jupyter Notebook
- **Datasets:**
  - [Default of Credit Card Clients — Kaggle / UCI](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset)
  - [Pima Indians Diabetes — Kaggle / UCI](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)
  - [SMS Spam Collection — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
