"""
================================================================================
STEP 4d -- SHAP importance of ALL predictors (supplements Figure 4)   step04d_shap_all.py

Self-contained. PyCharm: press Run after STEP 4.

Figure 4 of STEP 4 is a beeswarm of the continuous predictors only (categorical variables and
measurement indicators are not displayed). This script shows every predictor:
  * the T2 definition-A XGBoost model is refitted exactly as in STEP 4 (same data, settings and
    seed); its test predictions are compared with the saved STEP 4 predictions to confirm that it is
    the same model
  * SHAP values on the same 30,000 test encounters as STEP 4 (random_state 42)
  * one-hot columns are combined into their variable (SHAP values of the columns of one variable
    are SUMMED per encounter, then mean |SHAP| is taken -- the contribution of the variable as a whole)
  * output: a bar chart of mean |SHAP| for all predictors (variable type in the label), and a table
    with the grouped and the per-column values
Input   WORK/step03_A_2h.parquet, WORK/step04_pred_xgb_A_2h.parquet
Output  OUT/step04d/figure4b_shap_all_predictors.png, shap_importance_all.csv,
        shap_importance_columns.csv, step04d_log.txt                       aggregate only
================================================================================
"""
import os
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("STEP_ROOT", r"H:\phenotype3"))
WORK = ROOT / "work"
OUT = ROOT / "outputs" / "step04d"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
N_SHAP = 30000
# identical to STEP 4
FEATURES_CAT = ["gender", "race", "arrival_transport", "cc_system"]
FEATURES_NUM = [
    "age", "triage_acuity", "triage_pain", "pain_unscored",
    "sbp_min", "sbp_max", "heartrate_max", "resprate_max", "o2sat_min", "temperature_max",
    "wbc", "hb", "plt", "cr", "na", "k", "hco3", "lactate", "glucose",
    "wbc_measured", "hb_measured", "plt_measured", "cr_measured", "lactate_measured",
]
LABEL = {
    "age": "Age", "triage_acuity": "ESI acuity", "triage_pain": "Pain score", "pain_unscored": "Pain not scored (0/1)",
    "sbp_min": "Systolic BP, minimum", "sbp_max": "Systolic BP, maximum", "heartrate_max": "Heart rate, maximum",
    "resprate_max": "Respiratory rate, maximum", "o2sat_min": "SpO2, minimum", "temperature_max": "Temperature, maximum",
    "wbc": "WBC", "hb": "Hemoglobin", "plt": "Platelets", "cr": "Creatinine", "na": "Sodium", "k": "Potassium",
    "hco3": "Bicarbonate", "lactate": "Lactate", "glucose": "Glucose",
    "wbc_measured": "WBC measured (0/1)", "hb_measured": "Hemoglobin measured (0/1)",
    "plt_measured": "Platelets measured (0/1)", "cr_measured": "Creatinine measured (0/1)",
    "lactate_measured": "Lactate measured (0/1)",
    "gender": "Sex", "race": "Race", "arrival_transport": "Arrival transport", "cc_system": "CEDIS subgroup",
}
KIND = {**{c: "triage" for c in ["age", "triage_acuity", "triage_pain", "pain_unscored", "gender", "race",
                                 "arrival_transport", "cc_system"]},
        **{c: "vital sign" for c in ["sbp_min", "sbp_max", "heartrate_max", "resprate_max", "o2sat_min",
                                     "temperature_max"]},
        **{c: "laboratory" for c in ["wbc", "hb", "plt", "cr", "na", "k", "hco3", "lactate", "glucose"]},
        **{c: "measurement indicator" for c in FEATURES_NUM if c.endswith("_measured")}}
LOG = []


def log(m=""):
    print(m, flush=True)
    LOG.append(str(m))


def preprocessor():
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), FEATURES_NUM),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), FEATURES_CAT),
    ])


def make_xgb():
    return XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=6, min_child_weight=5,
                         subsample=0.8, colsample_bytree=0.8, random_state=SEED, eval_metric="logloss", n_jobs=-1)


log("STEP 4d -- SHAP importance of all predictors (T2, definition A, XGBoost)")
df = pl.read_parquet(WORK / "step03_A_2h.parquet").to_pandas()
for c in FEATURES_NUM:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df.loc[(df["triage_pain"] < 0) | (df["triage_pain"] > 10), "triage_pain"] = np.nan
tr, te = df[df["split"] == "train"], df[df["split"] == "test"]
model = Pipeline([("prep", preprocessor()), ("clf", make_xgb())])
model.fit(tr[FEATURES_NUM + FEATURES_CAT], tr["eci_24h"])
p = model.predict_proba(te[FEATURES_NUM + FEATURES_CAT])[:, 1]
saved = pl.read_parquet(WORK / "step04_pred_xgb_A_2h.parquet")
assert (saved["stay_id"].to_numpy() == te["stay_id"].to_numpy()).all(), "test order differs from STEP 4"
dmax = float(np.abs(saved["p_xgb"].to_numpy() - p).max())
log(f"refitted model vs STEP 4 predictions: largest absolute difference {dmax:.2e} "
    f"({'same model' if dmax < 1e-5 else 'NOT identical -- check versions/threads before using this figure'})")

import shap  # noqa: E402  (an opencv/NumPy warning printed here is harmless)

prep, clf = model.named_steps["prep"], model.named_steps["clf"]
Xp = prep.transform(te[FEATURES_NUM + FEATURES_CAT])
cols = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
Xs = pd.DataFrame(Xp, columns=cols).sample(n=min(N_SHAP, len(Xp)), random_state=SEED)
sv = shap.TreeExplainer(clf)(Xs).values

# per column
per_col = pd.DataFrame({"column": cols, "mean_abs_shap": np.abs(sv).mean(0)})


def parent(col):
    for c in FEATURES_CAT:
        if col.startswith(c + "_"):
            return c
    return col


per_col["variable"] = per_col["column"].map(parent)
per_col.sort_values("mean_abs_shap", ascending=False).to_csv(OUT / "shap_importance_columns.csv", index=False)
# per variable: sum SHAP of its columns per encounter, then mean |.|
groups = {}
for j, c in enumerate(cols):
    groups.setdefault(parent(c), []).append(j)
imp = pd.DataFrame([{"variable": v, "label": LABEL.get(v, v), "type": KIND.get(v, ""),
                     "n_columns": len(js), "mean_abs_shap": float(np.abs(sv[:, js].sum(1)).mean())}
                    for v, js in groups.items()]).sort_values("mean_abs_shap", ascending=False)
imp["rank"] = range(1, len(imp) + 1)
imp.to_csv(OUT / "shap_importance_all.csv", index=False)
log(f"SHAP sample {len(Xs):,} test encounters; {len(cols)} model columns -> {len(imp)} predictors")
log("mean |SHAP| by predictor (one-hot columns combined):")
for _, r in imp.iterrows():
    log(f"  {r['rank']:>2}. {r['label']:<30} {r['type']:<22} {r['mean_abs_shap']:.3f}")
top_cat = per_col[per_col["variable"].isin(FEATURES_CAT)].sort_values("mean_abs_shap", ascending=False).head(10)
log("largest single one-hot columns: " + ", ".join(f"{c} {v:.3f}" for c, v in zip(top_cat["column"],
                                                                                    top_cat["mean_abs_shap"])))

# ---- figure: all predictors, one colour, type written in the label -----------------------
d = imp.iloc[::-1]
fig, ax = plt.subplots(figsize=(8.5, 0.32 * len(d) + 1.4))
ax.barh(range(len(d)), d["mean_abs_shap"], color="#4a6fa5", height=0.7)
ax.set_yticks(range(len(d)))
ax.set_yticklabels([f"{l}  [{t}]" for l, t in zip(d["label"], d["type"])], fontsize=9)
for i, v in enumerate(d["mean_abs_shap"]):
    ax.text(v + d["mean_abs_shap"].max() * 0.01, i, f"{v:.3f}", va="center", fontsize=8)
ax.set_xlabel("Mean |SHAP value| (log-odds), T2.0 XGBoost, test set")
ax.set_xlim(0, d["mean_abs_shap"].max() * 1.15)
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("Importance of all predictors (categorical variables combined across categories)", fontsize=11)
plt.tight_layout()
plt.savefig(OUT / "figure4b_shap_all_predictors.png", dpi=300, bbox_inches="tight")
plt.close("all")
log("")
log("Figure 4b saved. Suggested caption: Mean absolute SHAP value of every predictor in the T2.0 XGBoost model "
    "(definition A, 30,000 test encounters). For categorical predictors the SHAP values of their categories "
    "are summed per encounter before averaging. Figure 4 (beeswarm) shows the continuous predictors only; "
    "categorical predictors and measurement indicators are shown here.")
(OUT / "step04d_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
print(f"\nsaved {OUT} (send step04d_log.txt, shap_importance_all.csv, figure4b_shap_all_predictors.png)")
