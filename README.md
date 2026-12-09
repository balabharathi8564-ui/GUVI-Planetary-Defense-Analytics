# Planetary Defense Analytics | GUVI Mini Project 2

Two educational models on the asteroid catalog supplied by HCL GUVI: (1) classify the catalog PHA flag from orbital features; (2) estimate positive asteroid diameter in kilometres from brightness, reflectivity, and orbital features. A Streamlit app serves both pipelines and shows the evaluation.

**This is not an impact alert or a replacement for a catalog classification.** Hazard status is not a probability of hitting Earth. The dashboard's score can be poorly calibrated after class weighting or oversampling.

## Run in VS Code on Windows

Extract the ZIP, open the `planetary_defense` folder in VS Code, and open its PowerShell terminal.

Use Python 3.12. Open this folder and run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS/Linux replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`. Saved pipelines are already provided. Only load trusted joblib files.

To reproduce training, download [GUVI's official pha_dataset.csv](https://drive.google.com/file/d/1yiXEPQl7zGZ592AJT4Hm4cp3oW406dxV/view) (~437 MB) and place it in `data/`. The ZIP includes the trained models and reports. The raw CSV is only needed to rerun training.

```powershell
.\.venv\Scripts\python.exe train.py --data data/pha_dataset.csv
```

## Verify the project

Run these from the project folder after installing dependencies. The checks use the bundled models and reports.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe tests/smoke_app.py
.\.venv\Scripts\python.exe tests/verify_report.py
```

With the default form inputs, the expected results are **Not flagged**, **16.2% PHA model score**, and **0.745 km** estimated diameter. The form test also checks that a zero semi-major axis is rejected.

## What the pipeline does

- **Data quality:** Deduplicates on catalog object ID. Unsupported orbital values (including eccentricity outside the bound-orbit range) and invalid reflectivity values become missing; non-positive diameters are not used as regression labels. Filters missing labels per task instead of imputing them. Only predictors are imputed, within training folds. A compact whitelist excludes identifiers, uncertainty fields, redundant variables and catalog classes; no categorical predictors remain. Includes raw missingness and exploratory figures.
- **Feature engineering:** Wraps angles and encodes sine/cosine to keep 0° and 360° adjacent. Log transforms positive semi-major axis and albedo for skewness. Robust scaling reduces the influence of extremes on the linear and oversampling pipelines; physically possible large diameters are retained. Regressors use a log diameter target and return estimates in kilometres.
- **PHA leakage control:** Excludes MOID and H, the variables used to define the label, plus NEO, orbital class, diameter, and direct proximity or derived variables. Orbital features still encode genuine catalog correlations; performance on a new survey can differ.
- **Model comparison:** Seeded 80:20 held-out split, stratified for PHA. For efficiency, all classifiers use the same stratified maximum of 120,000 training rows; the entire test split is used. Compares unbalanced and class-weighted logistic regression, class-weighted random forest and histogram gradient boosting with SMOTE. SMOTE and univariate feature selection occur inside training folds; the untouched test set retains the original class ratio. Diameter compares linear regression, random forest, and histogram gradient boosting, with a median dummy baseline.
- **Selection:** Three-fold cross-validation selects classification by average precision and regression by MAE. Reported held-out classification metrics include accuracy, precision, recall, F1, ROC-AUC and average precision. Under imbalance, accuracy can look high even if all PHAs are missed; recall is useful when reviewing false negatives. Diameter reports R², RMSE, and MAE, limited to objects with measured/estimated diameters in the catalog. Permutation importance on held-out data is diagnostic only.

## Held-out results

- **PHA classification:** 67.3% recall, 16.5% precision, ROC-AUC 0.994.
- **Diameter prediction:** R² 0.840, MAE 0.451 km, RMSE 4.018 km.

See [measured results and interpretation](reports/SUMMARY.md), including test counts and limitations.

## Files

- `train.py`, `features.py`: preprocessing, feature selection, models, and reproducible evaluation.
- `app.py`: live inputs, two predictions, validation, evaluation, and exploratory charts.
- `artifacts/`: verified saved pipelines.
- `reports/`: held-out results, model tables, figures, and importance.
- `tests/`: pipeline and model smoke tests.

## Deploy

1. Put the project in a GitHub repo you control. Include the model artifacts, reports, and requirements. Do not add the raw CSV.
2. In [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy), create an app from that repository, set Python 3.12, and select `app.py`.
3. Open the deployed app, test an example, and add its live URL here. Then use your GUVI portal to submit the repository and live app links as required.

**Submission:** The ZIP contains the local Streamlit app, reproducible training code, saved models, reports, and checks. Use the GUVI portal to confirm which submission links it requires.

**Source:** [Official GUVI project brief](https://docs.google.com/document/d/1fpV8UbDqm_T4lk2mEEvO-KPsomaoKCwHT-weSca1dzM/edit?tab=t.0).
