"""
================================================================================
STEP 4 -- prediction models (LR, RF, XGBoost)                    step04_models.py

Self-contained: no other project file is imported. PyCharm: press Run.
phenotype3 version (CEDIS mapping v2): only the project folder changed; models and settings unchanged.
The residual MLP (needs PyTorch/GPU) and the final Table 2 with DeLong tests are STEP 4b.

Model settings are those of the submitted manuscript (unchanged):
  XGBoost  n_estimators 300, learning_rate 0.05, max_depth 6, min_child_weight 5, subsample 0.8,
           colsample_bytree 0.8, random_state 42
  LR       L2, C 1.0, class_weight balanced, sigmoid calibration (5-fold, training set only)
  RF       300 trees, max_depth 15, class_weight balanced, isotonic calibration (5-fold)
           (for LR and RF the calibration folds are split by patient, and the preprocessing is
           refitted inside each calibration fold)
  preprocessing  numeric: median imputation + standardisation; categorical: 'Unknown' + one-hot;
                 fitted on the training set only (sklearn Pipeline)
  split    patient anchor_year <= 2180 training, > 2180 test (from STEP 1)
Predictors changed after STEP 3b (made in STEP 3): age at the ED visit instead of anchor_age; pain
scores that are not 0-10 are missing, and pain_unscored (1 = not recorded as a 0-10 score) is added
(set USE_PAIN_UNSCORED = False to fit the submitted predictor set). Implausible vital signs are
counted, not changed.

Experiments
  1. XGBoost at T0.5/T1/T2, definition A (primary) and B (sensitivity)   -> Table 3, Table S (B)
     + per-CEDIS-subgroup AUROC/AUPRC (input for the phenotype step)
  2. LR, RF, XGBoost at T2 (definition A)                               -> Table 2 (without ResMLP)
  3. global SHAP of the T2 XGBoost model                                -> Figure 4
Checks logged: no patient in both training and test sets, event rates, calibration
(intercept, slope, observed/expected) next to the Brier score.

Input   WORK/step03_{A,B}_{0.5h,1h,2h}.parquet
Output  WORK/step04_pred_xgb_{A,B}_{window}.parquet, WORK/step04_pred_models_A_2h.parquet  row-level
        OUT/step04/table3_xgb_windows.csv, table2_models_T2_partial.csv,
        subgroup_performance.csv, figure4_shap.png, step04_log.txt                      aggregate
================================================================================
"""
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------- settings
ROOT = Path(os.environ.get("STEP_ROOT", r"H:\phenotype3"))
WORK = ROOT / "work"
OUT = ROOT / "outputs" / "step04"
WINDOWS = ["0.5h", "1h", "2h"]
SEED = 42
RUN_SHAP = True
USE_PAIN_UNSCORED = True
MIN_SUBGROUP_N = 50
FEATURES_CAT = ["gender", "race", "arrival_transport", "cc_system"]
FEATURES_NUM = [
    "age", "triage_acuity", "triage_pain",
    "sbp_min", "sbp_max", "heartrate_max", "resprate_max", "o2sat_min", "temperature_max",
    "wbc", "hb", "plt", "cr", "na", "k", "hco3", "lactate", "glucose",
    "wbc_measured", "hb_measured", "plt_measured", "cr_measured", "lactate_measured",
]
if USE_PAIN_UNSCORED:
    FEATURES_NUM.insert(3, "pain_unscored")
# plausibility ranges -- only COUNTED in the log (values are not changed)
PLAUSIBLE = {"sbp_min": (30, 300), "sbp_max": (30, 300), "heartrate_max": (20, 300),
             "resprate_max": (4, 80), "o2sat_min": (50, 100), "temperature_max": (86, 113)}
# ----------------------------------------------------------------------------------------

OUT.mkdir(parents=True, exist_ok=True)
np.random.seed(SEED)
LOG = []
T0 = time.time()


def log(m=""):
    print(m, flush=True)
    LOG.append(str(m))


def save_log():
    (OUT / "step04_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")


def load(defn, win):
    df = pl.read_parquet(WORK / f"step03_{defn}_{win}.parquet").to_pandas()
    for c in FEATURES_NUM:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    bad = (df["triage_pain"] < 0) | (df["triage_pain"] > 10)
    df.loc[bad, "triage_pain"] = np.nan
    return df, int(bad.sum())


def preprocessor():
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), FEATURES_NUM),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), FEATURES_CAT),
    ])


def make_xgb():
    return XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=6, min_child_weight=5,
                         subsample=0.8, colsample_bytree=0.8, random_state=SEED, eval_metric="logloss", n_jobs=-1)


def spec_at_sens90(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return 1 - fpr[min(np.searchsorted(tpr, 0.90), len(fpr) - 1)]


def calibration(y, p):
    """Calibration intercept (calibration-in-the-large, slope fixed at 1) and slope, by Newton-Raphson."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p))
    a = 0.0
    for _ in range(50):                      # intercept with offset lp
        mu = 1 / (1 + np.exp(-(a + lp)))
        step = (y - mu).sum() / (mu * (1 - mu)).sum()
        a += step
        if abs(step) < 1e-10:
            break
    b = np.zeros(2)
    X = np.column_stack([np.ones_like(lp), lp])
    for _ in range(50):                      # logistic recalibration y ~ b0 + b1 * lp
        mu = 1 / (1 + np.exp(-X @ b))
        H = X.T @ (X * (mu * (1 - mu))[:, None])
        step = np.linalg.solve(H, X.T @ (y - mu))
        b += step
        if np.abs(step).max() < 1e-10:
            break
    return a, b[1], y.sum() / p.sum()


def perf(y, p):
    y = np.asarray(y, dtype=float)
    ci, cs, oe = calibration(y, p)
    return {"AUROC": roc_auc_score(y, p), "AUPRC": average_precision_score(y, p), "Brier": brier_score_loss(y, p),
            "Spec_at_Sens_90": spec_at_sens90(y, p), "Cal_intercept": ci, "Cal_slope": cs, "Obs_Exp": oe,
            "Mean_pred": float(np.mean(p))}


def fmt(r):
    return (f"AUROC {r['AUROC']:.4f} | AUPRC {r['AUPRC']:.4f} | Brier {r['Brier']:.4f} | Spec@Sens90 "
            f"{r['Spec_at_Sens_90']:.4f} | cal. intercept {r['Cal_intercept']:+.3f}, slope {r['Cal_slope']:.3f}, "
            f"O/E {r['Obs_Exp']:.3f}")


# ---- checks on the analysis table -------------------------------------------------------
log("STEP 4 -- LR, RF, XGBoost")
df, n_pain = load("A", "2h")
tr, te = df[df["split"] == "train"], df[df["split"] == "test"]
overlap = len(set(tr["subject_id"]) & set(te["subject_id"]))
log(f"training {len(tr):,} encounters / {tr['subject_id'].nunique():,} patients, events {int(tr['eci_24h'].sum()):,} "
    f"({tr['eci_24h'].mean():.2%})")
log(f"test     {len(te):,} encounters / {te['subject_id'].nunique():,} patients, events {int(te['eci_24h'].sum()):,} "
    f"({te['eci_24h'].mean():.2%})")
log(f"patients in both sets: {overlap}  (must be 0)")
if overlap:
    raise SystemExit("patient overlap between training and test sets")
log(f"pain score outside 0-10 set to missing: {n_pain:,}")
log("vital signs outside plausibility range (counted only, T2 definition A, all encounters):")
for c, (lo, hi) in PLAUSIBLE.items():
    v = df[c]
    log(f"  {c:<16} < {lo}: {int((v < lo).sum()):>5,}   > {hi}: {int((v > hi).sum()):>5,}   missing {v.isna().mean():.1%}")
log("missing (training set, T2 A): " + ", ".join(f"{c} {tr[c].isna().mean():.1%}" for c in FEATURES_NUM
                                                 if tr[c].isna().any()))
log("CEDIS subgroups (test set): " + ", ".join(f"{k} {v:,}" for k, v in te["cc_system"].value_counts().items()))

# ---- experiment 1: XGBoost by window, definitions A and B ------------------------------
log("")
log("Experiment 1 -- XGBoost by observation window")
rows, sub_rows = [], []
for defn in ("A", "B"):
    for w in WINDOWS:
        d, _ = load(defn, w)
        tr, te = d[d["split"] == "train"], d[d["split"] == "test"]
        model = Pipeline([("prep", preprocessor()), ("clf", make_xgb())])
        model.fit(tr[FEATURES_NUM + FEATURES_CAT], tr["eci_24h"])
        p = model.predict_proba(te[FEATURES_NUM + FEATURES_CAT])[:, 1]
        r = perf(te["eci_24h"], p)
        rows.append({"Definition": defn, "Window": w, "N_train": len(tr), "N_test": len(te),
                     "Events_test": int(te["eci_24h"].sum()), **r})
        log(f"  {defn} T{w:<4} {fmt(r)}   [{time.time() - T0:.0f}s]")
        pl.from_pandas(pd.DataFrame({"stay_id": te["stay_id"].to_numpy(), "subject_id": te["subject_id"].to_numpy(),
                                     "cc_system": te["cc_system"].astype(object).to_numpy(),
                                     "y": te["eci_24h"].to_numpy().astype(np.int8), "p_xgb": p})).write_parquet(WORK / f"step04_pred_xgb_{defn}_{w}.parquet")
        y = te["eci_24h"].values
        for s in sorted(te["cc_system"].dropna().unique()):
            m = (te["cc_system"] == s).values
            if m.sum() < MIN_SUBGROUP_N or len(np.unique(y[m])) < 2:
                continue
            sub_rows.append({"Definition": defn, "Window": w, "Subgroup": s, "N": int(m.sum()),
                             "Events": int(y[m].sum()), "AUROC": roc_auc_score(y[m], p[m]),
                             "AUPRC": average_precision_score(y[m], p[m])})
        if defn == "A" and w == "2h":
            xgb_2h, te_2h = model, te
t3 = pd.DataFrame(rows)
t3.to_csv(OUT / "table3_xgb_windows.csv", index=False)
sub = pd.DataFrame(sub_rows)
sub.to_csv(OUT / "subgroup_performance.csv", index=False)
save_log()

log("")
log("Subgroup AUROC / AUPRC, XGBoost, definition A (test set)")
sa = sub[sub["Definition"] == "A"]
wide = sa.pivot(index="Subgroup", columns="Window", values=["AUROC", "AUPRC"])
wide.columns = [f"{m}_{w}" for m, w in wide.columns]
wide = wide[[f"{m}_{w}" for m in ("AUROC", "AUPRC") for w in WINDOWS]]
wide.insert(0, "Events", sa[sa["Window"] == "2h"].set_index("Subgroup")["Events"])
wide.insert(0, "N", sa[sa["Window"] == "2h"].set_index("Subgroup")["N"])
wide["dAUROC_0.5to2"] = wide["AUROC_2h"] - wide["AUROC_0.5h"]
wide["dAUPRC_0.5to2"] = wide["AUPRC_2h"] - wide["AUPRC_0.5h"]
log(wide.round(4).to_string())

# ---- experiment 2: LR, RF, XGBoost at T2 -----------------------------------------------
log("")
log("Experiment 2 -- model comparison at T2 (definition A)")
d, _ = load("A", "2h")
tr, te = d[d["split"] == "train"], d[d["split"] == "test"]
# calibration folds are split by PATIENT (StratifiedGroupKFold on subject_id), and the
# preprocessing sits INSIDE the 5-fold calibration, so each calibration fold is imputed/scaled with
# the other folds only (submitted code: preprocessing fitted on the whole training set first)
cv_splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
                 .split(tr[FEATURES_NUM + FEATURES_CAT], tr["eci_24h"], groups=tr["subject_id"]))
sid = tr["subject_id"].to_numpy()
log("  calibration folds (patient-level): " + "; ".join(
    f"fold {k + 1} {len(va):,} enc., events {int(tr['eci_24h'].to_numpy()[va].sum()):,}, shared patients "
    f"{len(set(sid[fi]) & set(sid[va]))}" for k, (fi, va) in enumerate(cv_splits)))
models = {
    "Logistic Regression": CalibratedClassifierCV(
        Pipeline([("prep", preprocessor()), ("clf", LogisticRegression(
            penalty="l2", C=1.0, solver="lbfgs", max_iter=1000, class_weight="balanced", random_state=SEED))]),
        method="sigmoid", cv=cv_splits),
    "Random Forest": CalibratedClassifierCV(
        Pipeline([("prep", preprocessor()), ("clf", RandomForestClassifier(
            n_estimators=300, max_depth=15, class_weight="balanced", n_jobs=-1, random_state=SEED))]),
        method="isotonic", cv=cv_splits),
}
preds = {"stay_id": te["stay_id"].to_numpy(), "y": te["eci_24h"].to_numpy().astype(np.int8)}
rows = []
for name, clf in models.items():
    m = clf
    m.fit(tr[FEATURES_NUM + FEATURES_CAT], tr["eci_24h"])
    p = m.predict_proba(te[FEATURES_NUM + FEATURES_CAT])[:, 1]
    preds["p_" + name.split()[0].lower()] = p
    r = perf(te["eci_24h"], p)
    rows.append({"Model": name, **r})
    log(f"  {name:<20} {fmt(r)}   [{time.time() - T0:.0f}s]")
p = pl.read_parquet(WORK / "step04_pred_xgb_A_2h.parquet")
assert (p["stay_id"].to_numpy() == te["stay_id"].values).all()
preds["p_xgboost"] = p["p_xgb"].to_numpy()
r = perf(te["eci_24h"], preds["p_xgboost"])
rows.append({"Model": "XGBoost", **r})
log(f"  {'XGBoost':<20} {fmt(r)}")
pl.from_pandas(pd.DataFrame(preds)).write_parquet(WORK / "step04_pred_models_A_2h.parquet")
pd.DataFrame(rows).to_csv(OUT / "table2_models_T2_partial.csv", index=False)
save_log()

# ---- experiment 3: SHAP -----------------------------------------------------------------
if RUN_SHAP:
    log("")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import shap
        prep, clf = xgb_2h.named_steps["prep"], xgb_2h.named_steps["clf"]
        Xp = prep.transform(te_2h[FEATURES_NUM + FEATURES_CAT])
        names = list(prep.get_feature_names_out())
        names = [n.split("__", 1)[1] for n in names]
        Xs = pd.DataFrame(Xp, columns=names).sample(n=min(30000, len(Xp)), random_state=SEED)
        sv = shap.TreeExplainer(clf)(Xs)
        keep = [i for i, f in enumerate(names) if not f.startswith(("cc_system_", "race_", "gender_",
                                                                    "arrival_transport_")) and not f.endswith("_measured")]
        mean_abs = pd.Series(np.abs(sv.values).mean(0), index=names)
        log("Mean |SHAP|, top 15 (all features, T2 XGBoost): " +
            ", ".join(f"{k} {v:.3f}" for k, v in mean_abs.sort_values(ascending=False).head(15).items()))
        plt.figure(figsize=(12, 8))
        shap.plots.beeswarm(sv[:, keep], max_display=15, show=False, plot_size=(11, 8))
        plt.title("Global Feature Importance (SHAP)", fontsize=16, fontweight="bold", pad=20)
        plt.tight_layout()
        plt.savefig(OUT / "figure4_shap.png", dpi=300, bbox_inches="tight")
        plt.close("all")
        log("Figure 4 saved (caption: categorical variables and measurement indicators are not displayed; "
            "they are included in the model and in the mean |SHAP| list above)")
    except Exception as e:   # SHAP/XGBoost version clashes must not lose the model results
        log(f"SHAP skipped: {type(e).__name__}: {e}")

log(f"\ntotal time {time.time() - T0:.0f}s")
save_log()
print(f"\nsaved predictions (row-level) in {WORK} and aggregate files in {OUT} "
      f"(send step04_log.txt, table3_xgb_windows.csv, table2_models_T2_partial.csv, subgroup_performance.csv)")
