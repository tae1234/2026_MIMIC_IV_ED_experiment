"""
================================================================================
STEP 11 -- calibration by CEDIS subgroup   step11_subgroup_calibration.py

Self-contained, read-only (no refitting). PyCharm: press Run after STEP 4 (and STEP 5).
XGBoost test-set predictions of STEP 4, definition A, T0.5 and T2. Per CEDIS subgroup:
  N, events, observed rate, mean predicted risk, observed/expected ratio (O/E),
  calibration intercept (calibration-in-the-large, slope fixed at 1) and calibration slope
  (logistic recalibration on the logit of the predicted risk), Brier score,
  each with a 95% CI from the same patient-level bootstrap as STEP 5 (B = 2,000, seed 20261125).
Input   WORK/step04_pred_xgb_A_0.5h.parquet, WORK/step04_pred_xgb_A_2h.parquet
Output  OUT/step11/subgroup_calibration.csv, step11_log.txt              aggregate only
================================================================================
"""
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(os.environ.get("STEP_ROOT", r"H:\phenotype3"))
WORK = ROOT / "work"
OUT = ROOT / "outputs" / "step11"
OUT.mkdir(parents=True, exist_ok=True)
N_BOOT = int(os.environ.get("N_BOOT", 2000))
SEED_BOOT = 20261125
WINDOWS = ["0.5h", "2h"]
LOG = []


def log(m=""):
    print(m, flush=True)
    LOG.append(str(m))


def boot_weights(subject_ids, n_boot, seed):
    """identical to STEP 5: multinomial resampling of patients"""
    codes, idx = np.unique(subject_ids, return_inverse=True)
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, len(codes), len(codes)), minlength=len(codes))
        yield counts[idx].astype(float)


def calib(y, p, w=None):
    """weighted calibration intercept (offset logit p) and slope (logistic recalibration)."""
    w = np.ones_like(p) if w is None else w
    keep = w > 0
    y, p, w = y[keep], np.clip(p[keep], 1e-6, 1 - 1e-6), w[keep]
    lp = np.log(p / (1 - p))
    a = 0.0
    for _ in range(50):
        mu = 1 / (1 + np.exp(-(a + lp)))
        step = (w * (y - mu)).sum() / (w * mu * (1 - mu)).sum()
        a += step
        if abs(step) < 1e-10:
            break
    X = np.column_stack([np.ones_like(lp), lp])
    b = np.array([0.0, 1.0])
    for _ in range(50):
        mu = 1 / (1 + np.exp(-X @ b))
        H = X.T @ (X * (w * mu * (1 - mu))[:, None])
        try:
            step = np.linalg.solve(H, X.T @ (w * (y - mu)))
        except np.linalg.LinAlgError:
            return a, np.nan
        b += step
        if np.abs(step).max() < 1e-10:
            break
    return a, b[1]


def stats(y, p, w=None):
    w = np.ones_like(p) if w is None else w
    obs, exp = (w * y).sum(), (w * p).sum()
    a, s = calib(y, p, w)
    return {"oe": obs / exp if exp > 0 else np.nan, "int": a, "slope": s,
            "brier": np.average((p - y) ** 2, weights=w), "mean_p": exp / w.sum(), "rate": obs / w.sum()}


def ci(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) else (np.nan, np.nan)


T0 = time.time()
log("STEP 11 -- calibration by CEDIS subgroup (XGBoost, definition A, test set)")
rows = []
for win in WINDOWS:
    d = pl.read_parquet(WORK / f"step04_pred_xgb_A_{win}.parquet").to_pandas()
    y, p, g = d["y"].to_numpy().astype(float), d["p_xgb"].to_numpy(), d["cc_system"].to_numpy()
    groups = ["All"] + sorted(set(g))
    masks = {k: np.ones(len(d), bool) if k == "All" else g == k for k in groups}
    point = {k: stats(y[m], p[m]) for k, m in masks.items()}
    reps = {k: [] for k in groups}
    for b, w in enumerate(boot_weights(d["subject_id"].to_numpy(), N_BOOT, SEED_BOOT)):
        for k, m in masks.items():
            if (w[m] * y[m]).sum() > 0:
                reps[k].append(stats(y[m], p[m], w[m]))
        if (b + 1) % 500 == 0:
            print(f"  T{win} bootstrap {b + 1}/{N_BOOT}", flush=True)
    for k in groups:
        r = {"Window": win, "Subgroup": k, "N": int(masks[k].sum()), "Events": int(y[masks[k]].sum()),
             "Observed_rate": point[k]["rate"], "Mean_predicted": point[k]["mean_p"]}
        for key, name in [("oe", "O_E"), ("int", "Cal_intercept"), ("slope", "Cal_slope"), ("brier", "Brier")]:
            lo, hi = ci([x[key] for x in reps[k]])
            r[name], r[f"{name}_lo"], r[f"{name}_hi"] = point[k][key], lo, hi
        rows.append(r)
    log("")
    log(f"T{win}")
    log(f"{'subgroup':<22}{'N':>8}{'events':>8}{'obs':>8}{'pred':>8}  {'O/E (95% CI)':<22}{'intercept (95% CI)':<26}"
        f"{'slope (95% CI)':<22}")
    for r in rows:
        if r["Window"] != win:
            continue
        log(f"{r['Subgroup']:<22}{r['N']:>8,}{r['Events']:>8,}{r['Observed_rate']:>8.3f}{r['Mean_predicted']:>8.3f}  "
            f"{r['O_E']:.2f} ({r['O_E_lo']:.2f}-{r['O_E_hi']:.2f})     "
            f"{r['Cal_intercept']:+.2f} ({r['Cal_intercept_lo']:+.2f} to {r['Cal_intercept_hi']:+.2f})   "
            f"{r['Cal_slope']:.2f} ({r['Cal_slope_lo']:.2f}-{r['Cal_slope_hi']:.2f})")
pd.DataFrame(rows).to_csv(OUT / "subgroup_calibration.csv", index=False)
log(f"\ntotal time {(time.time() - T0) / 60:.1f} min")
(OUT / "step11_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
print(f"\nsaved {OUT} (send step11_log.txt and subgroup_calibration.csv)")
