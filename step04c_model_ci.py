"""
================================================================================
STEP 4c -- patient-level bootstrap CIs for Table 2                step04c_model_ci.py

phenotype3 version (CEDIS mapping v2): only the project folder changed.
Self-contained, no refitting. PyCharm: press Run after STEP 4 and 4b.
The DeLong test (STEP 4b) treats encounters as independent; the test set has several encounters
per patient (counts in the log). Here the four models are compared on the same patient-level bootstrap
replicates (B = 2,000, seed 20261125 -- the same replicates as STEP 5, so the XGBoost rows agree
with the T2 row of Table 3):
  AUROC, AUPRC, Brier, Spec@Sens90 with 95% percentile CIs
  difference from XGBoost (AUROC, AUPRC) with 95% CI and a two-sided bootstrap p-value
Input   WORK/step04_pred_models_A_2h.parquet, WORK/step04b_pred_resmlp_A_2h.parquet,
        WORK/step04_pred_xgb_A_2h.parquet (subject_id)
Output  OUT/step04c/table2_CI.csv, step04c_log.txt                                aggregate only
================================================================================
"""
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

ROOT = Path(os.environ.get("STEP_ROOT", r"H:\phenotype3"))
WORK = ROOT / "work"
OUT = ROOT / "outputs" / "step04c"
OUT.mkdir(parents=True, exist_ok=True)
N_BOOT = int(os.environ.get("N_BOOT", 2000))
SEED = 20261125
LOG = []
T0 = time.time()


def log(m=""):
    print(m, flush=True)
    LOG.append(str(m))


def spec90(y, p, w=None):
    fpr, tpr, _ = roc_curve(y, p, sample_weight=w)
    return 1 - fpr[min(np.searchsorted(tpr, 0.90), len(fpr) - 1)]


METRICS = {"AUROC": lambda y, p, w: roc_auc_score(y, p, sample_weight=w),
           "AUPRC": lambda y, p, w: average_precision_score(y, p, sample_weight=w),
           "Brier": lambda y, p, w: np.average((p - y) ** 2, weights=w),
           "Spec90": spec90}


def ci(a):
    return np.percentile(a, 2.5), np.percentile(a, 97.5)


pm = pl.read_parquet(WORK / "step04_pred_models_A_2h.parquet").to_pandas()
mlp = pl.read_parquet(WORK / "step04b_pred_resmlp_A_2h.parquet").to_pandas()
sub = pl.read_parquet(WORK / "step04_pred_xgb_A_2h.parquet", columns=["stay_id", "subject_id"]).to_pandas()
assert (pm["stay_id"].to_numpy() == mlp["stay_id"].to_numpy()).all() and \
       (pm["stay_id"].to_numpy() == sub["stay_id"].to_numpy()).all(), "prediction files are not aligned"
y = pm["y"].to_numpy().astype(int)
P = {"Logistic Regression": pm["p_logistic"].to_numpy(), "Random Forest": pm["p_random"].to_numpy(),
     "ResMLP": mlp["p_resmlp"].to_numpy(), "XGBoost": pm["p_xgboost"].to_numpy()}
log("STEP 4c -- Table 2 with patient-level bootstrap CIs")
log(f"test encounters {len(y):,}, patients {sub['subject_id'].nunique():,}, events {y.sum():,}; "
    f"{N_BOOT} replicates, seed {SEED}")

point = {(m, k): f(y, p, None) for m, p in P.items() for k, f in METRICS.items()}
codes, idx = np.unique(sub["subject_id"].to_numpy(), return_inverse=True)
rng = np.random.default_rng(SEED)
reps = []
for b in range(N_BOOT):
    w = np.bincount(rng.integers(0, len(codes), len(codes)), minlength=len(codes))[idx].astype(float)
    reps.append({(m, k): f(y, p, w) for m, p in P.items() for k, f in METRICS.items()})
    if (b + 1) % 200 == 0:
        print(f"  bootstrap {b + 1}/{N_BOOT} ({(time.time() - T0) / 60:.1f} min)", flush=True)
R = pd.DataFrame(reps)

rows = []
for m in P:
    r = {"Model": m}
    for k in METRICS:
        lo, hi = ci(R[(m, k)])
        r[k], r[f"{k}_lo"], r[f"{k}_hi"] = point[(m, k)], lo, hi
    for k in ["AUROC", "AUPRC"]:
        if m == "XGBoost":
            continue
        d = R[(m, k)] - R[("XGBoost", k)]
        v = point[(m, k)] - point[("XGBoost", k)]
        lo, hi = ci(d)
        p_boot = min(1.0, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (N_BOOT + 1))
        r[f"d{k}_vs_XGB"], r[f"d{k}_lo"], r[f"d{k}_hi"], r[f"d{k}_p_boot"] = v, lo, hi, p_boot
    rows.append(r)
t = pd.DataFrame(rows)
t.to_csv(OUT / "table2_CI.csv", index=False)
log("")
for _, r in t.iterrows():
    s = " | ".join(f"{k} {r[k]:.4f} ({r[k + '_lo']:.4f} to {r[k + '_hi']:.4f})" for k in METRICS)
    log(f"  {r['Model']:<20} {s}")
log("")
log("Difference from XGBoost (patient-level bootstrap; p = two-sided bootstrap p-value "
    f"2 x (min count + 1) / (B + 1), smallest possible {2 / (N_BOOT + 1):.4f})")
for _, r in t[t["Model"] != "XGBoost"].iterrows():
    log("  {:<20} ".format(r["Model"]) + " | ".join(
        f"d{k} {r[f'd{k}_vs_XGB']:+.4f} ({r[f'd{k}_lo']:+.4f} to {r[f'd{k}_hi']:+.4f}), p {r[f'd{k}_p_boot']:.4f}"
        for k in ["AUROC", "AUPRC"]))
s2 = ROOT / "outputs" / "step04b" / "table2_models_T2.csv"
if s2.exists():
    d2 = pd.read_csv(s2).set_index("Model")
    log("")
    log("DeLong (encounter-level) vs bootstrap (patient-level) 95% CI of dAUROC:")
    for _, r in t[t["Model"] != "XGBoost"].iterrows():
        dd, se = d2.loc[r["Model"], "dAUROC_vs_XGB"], d2.loc[r["Model"], "DeLong_SE"]
        log(f"  {r['Model']:<20} DeLong {dd - 1.96 * se:+.4f} to {dd + 1.96 * se:+.4f} | bootstrap "
            f"{r['dAUROC_lo']:+.4f} to {r['dAUROC_hi']:+.4f}")
log(f"\ntotal time {(time.time() - T0) / 60:.1f} min")
(OUT / "step04c_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
print(f"\nsend {OUT / 'step04c_log.txt'} and table2_CI.csv")
