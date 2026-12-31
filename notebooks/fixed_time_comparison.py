# %% [markdown]
# # LendWise: Actual signing time vs one fixed signing time
# The API scores every application with the same hour and weekday, so that the result does not depend on
# when the officer submits it. This file measures what that costs on the test years (2022-2023).
# It uses the EVALUATION model (trained on 2018-2021). Nothing is retrained.

# %% Cell 1 - Imports and settings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

pd.set_option("display.width", 200)

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
MODEL_DIR = ROOT / "models"
OUTPUT = MODEL_DIR / "fixed_time_comparison.csv"
HOUR, WEEKDAY = "ApplicationSignedHour", "ApplicationSignedWeekday"

# %% Cell 2 - Most common hour and weekday in the production training years
df = pd.read_pickle(ROOT / "data" / "stage_after_task12.pkl")
year = pd.to_datetime(df["LoanDate"]).dt.year
train = df[year.between(2018, 2023)]
for column in (HOUR, WEEKDAY):
    print(train[column].value_counts().head(3).rename(f"{column}, {len(train):,} loans"), "\n")
FIXED = {HOUR: int(train[HOUR].mode()[0]), WEEKDAY: int(train[WEEKDAY].mode()[0])}
print("Fixed time:", FIXED)

# %% Cell 3 - Score the test loans twice
artifact = joblib.load(MODEL_DIR / "lendwise_model.joblib")
limits = artifact["thresholds"]
test = df[year >= 2022]
y_test = test["target"].astype(int).to_numpy()


def predict_pd(loans: pd.DataFrame) -> np.ndarray:
    raw = artifact["model"].predict_proba(artifact["preprocessor"].transform(loans[artifact["features"]]))[:, 1]
    raw = np.clip(raw, 1e-6, 1 - 1e-6)
    return artifact["calibrator"].predict_proba(np.log(raw / (1 - raw)).reshape(-1, 1))[:, 1]


pds = {"Actual time": predict_pd(test), "Fixed time": predict_pd(test.assign(**FIXED))}

# %% Cell 4 - Compare
rows = []
for name, p in pds.items():
    approve, reject = p < limits["approve_below"], p >= limits["reject_at_or_above"]
    rows.append({
        "Version": name, "Loans": len(p), "ROC-AUC": roc_auc_score(y_test, p),
        "PR-AUC": average_precision_score(y_test, p), "Brier": brier_score_loss(y_test, p),
        "Mean PD": p.mean(), "Actual default rate": y_test.mean(),
        "Share approve": approve.mean(), "Share review": (~approve & ~reject).mean(), "Share reject": reject.mean(),
        "Default rate approve": y_test[approve].mean(), "Default rate review": y_test[~approve & ~reject].mean(),
        "Default rate reject": y_test[reject].mean(),
    })
result = pd.DataFrame(rows).set_index("Version").round(4)
print("Bands:", limits)
print(result.T)

# %% Cell 5 - Save
result.to_csv(OUTPUT)
print("Saved", OUTPUT.name)
