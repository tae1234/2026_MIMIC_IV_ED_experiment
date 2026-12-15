"""
================================================================================
STEP 6 -- ablation: which information produces the T0.5 -> T2 gain?   step06_ablation.py

phenotype3 version (CEDIS mapping v2): only the project folder changed.
Self-contained: no other project file is imported. PyCharm: press Run after STEP 5.
Attribution of the gain to updated vital signs, laboratory values and measurement indicators.

Same XGBoost settings, preprocessing and patient-level split as STEP 4. Blocks taken from the
STEP 3 tables of the same definition:
  S static (always): age, ESI acuity, pain score, pain_unscored, sex, race, arrival mode, CEDIS
  V vital-sign min/max   L first laboratory values   I measurement indicators
  M0  T0.5 reference                         V@0.5h  L@0.5h  I@0.5h
  M1  + vital-sign updates                   V@2h    L@0.5h  I@0.5h
  M2  + vital updates + indicators only      V@2h    L@0.5h  I@2h
  M3  + vital updates + laboratory values    V@2h    L@2h    I@0.5h
  M4  T2 (vitals + values + indicators)      V@2h    L@2h    I@2h
  M5  laboratory values + indicators, no vital updates   V@0.5h  L@2h  I@2h
  (definition A: no laboratory data at T0.5, so L@0.5h / I@0.5h are empty / 0)
Contrasts (95% CI, patient-level bootstrap B = 2,000, seed 20261125 = same replicates as STEP 5):
  vital updates M1-M0 | indicators without values M2-M1 | laboratory values beyond vitals M3-M1 |
  indicators beyond values M4-M3 | total M4-M0 | laboratory without vital updates M5-M0 |
  laboratory block after vitals M4-M1 | vitals after laboratory block M4-M5 |
  order-independent (Shapley) split of M4-M0 between vital updates and the laboratory block
Overall and by CEDIS subgroup. M0 and M4 must reproduce STEP 4 (T0.5 and T2) -- checked in the log.

Input   WORK/step03_{A,B}_{0.5h,2h}.parquet, WORK/step04_pred_xgb_A_{0.5h,2h}.parquet (check)
Output  WORK/step06_pred_{A,B}.parquet                                           row-level
        OUT/step06/{A,B}_ablation.csv, {A,B}_ablation_subgroups.csv, step06_log.txt  aggregate
================================================================================
"""
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------- settings
ROOT = Path(os.environ.get("STEP_ROOT", r"H:\phenotype3"))
WORK = ROOT / "work"
OUT = ROOT / "outputs" / "step06"
SEED, SEED_BOOT = 42, 20261125
N_BOOT = int(os.environ.get("N_BOOT", 2000))
DEFINITIONS = ["A", "B"]
USE_PAIN_UNSCORED = True        # must match STEP 4
STATIC_NUM = ["age", "triage_acuity", "triage_pain"] + (["pain_unscored"] if USE_PAIN_UNSCORED else [])
STATIC_CAT = ["gender", "race", "arrival_transport", "cc_system"]
BLOCKS = {"V": ["sbp_min", "sbp_max", "heartrate_max", "resprate_max", "o2sat_min", "temperature_max"],
          "L": ["wbc", "hb", "plt", "cr", "na", "k", "hco3", "lactate", "glucose"],
          "I": ["wbc_measured", "hb_measured", "plt_measured", "cr_measured", "lactate_measured"]}
MODELS = [("M0", "T0.5 reference", {"V": "0.5h", "L": "0.5h", "I": "0.5h"}),
          ("M1", "+ vital-sign updates", {"V": "2h", "L": "0.5h", "I": "0.5h"}),
          ("M2", "+ vital updates + indicators only", {"V": "2h", "L": "0.5h", "I": "2h"}),
          ("M3", "+ vital updates + laboratory values", {"V": "2h", "L": "2h", "I": "0.5h"}),
          ("M4", "T2 (vitals + values + indicators)", {"V": "2h", "L": "2h", "I": "2h"}),
          ("M5", "laboratory values + indicators, no vital updates", {"V": "0.5h", "L": "2h", "I": "2h"})]
CONTRASTS = [("vital-sign updates", "M1", "M0"), ("indicators without values", "M2", "M1"),
             ("laboratory values beyond vitals", "M3", "M1"), ("indicators beyond values", "M4", "M3"),
             ("total T0.5 -> T2", "M4", "M0"), ("laboratory without vital updates", "M5", "M0"),
             ("laboratory block (values + indicators) after vital updates", "M4", "M1"),
             ("vital updates after laboratory block", "M4", "M5")]
# order-independent (Shapley) attribution of the total gain M4-M0 to the two blocks:
#   vitals = [(M1-M0) + (M4-M5)] / 2,  laboratory = [(M5-M0) + (M4-M1)] / 2  (sum = M4-M0)
# ----------------------------------------------------------------------------------------

OUT.mkdir(parents=True, exist_ok=True)
LOG = []
T0 = time.time()


def log(m=""):
    print(m, flush=True)
    LOG.append(str(m))


def save_log():
    (OUT / "step06_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")


def make_xgb():
    return XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=6, min_child_weight=5,
                         subsample=0.8, colsample_bytree=0.8, random_state=SEED, eval_metric="logloss", n_jobs=-1)


# ---- fast weighted AUROC / average precision (same definitions as sklearn) --------------
class Sorted:
    """Scores sorted once (descending); metrics for any weight vector in O(n)."""

    def __init__(self, y, p):
        o = np.argsort(-p, kind="mergesort")
        self.o, self.y = o, y[o].astype(float)
        ps = p[o]
        self.last = np.r_[np.flatnonzero(np.diff(ps) != 0), len(ps) - 1]   # last index of each tie group

    def metrics(self, w=None):
        w = np.ones(len(self.y)) if w is None else w[self.o]
        tp = np.cumsum(w * self.y)[self.last]
        fp = np.cumsum(w * (1 - self.y))[self.last]
        P, N = tp[-1], fp[-1]
        if P == 0 or N == 0:
            return np.nan, np.nan
        tp_prev = np.r_[0.0, tp[:-1]]
        auc = np.sum(np.diff(np.r_[0.0, fp]) * (tp_prev + 0.5 * (tp - tp_prev))) / (P * N)
        prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        ap = np.sum((tp - tp_prev) / P * prec)
        return auc, ap


def ci(a):
    a = np.asarray(a, dtype=float)
    a = a[~np.isnan(a)]
    return (np.percentile(a, 2.5), np.percentile(a, 97.5)) if len(a) else (np.nan, np.nan)


def fmt(v, lo, hi, d=4):
    return f"{v:+.{d}f} ({lo:+.{d}f} to {hi:+.{d}f})"


def load(defn):
    t = {w: pl.read_parquet(WORK / f"step03_{defn}_{w}.parquet").to_pandas() for w in ["0.5h", "2h"]}
    base = t["2h"][["stay_id", "subject_id", "split", "eci_24h"] + STATIC_NUM + STATIC_CAT].copy()
    for w, d in t.items():
        cols = [c for b in BLOCKS.values() for c in b]
        base = base.merge(d[["stay_id"] + cols].rename(columns={c: f"{c}@{w}" for c in cols}),
                          on="stay_id", how="left", validate="one_to_one")
    for c in base.columns:
        if c not in STATIC_CAT + ["stay_id", "subject_id", "split"]:
            base[c] = pd.to_numeric(base[c], errors="coerce")
    base.loc[(base["triage_pain"] < 0) | (base["triage_pain"] > 10), "triage_pain"] = np.nan
    return base


def run(defn):
    log(f"\n{'=' * 90}\nDefinition {defn}\n{'=' * 90}")
    d = load(defn)
    tr, te = d[d["split"] == "train"], d[d["split"] == "test"]
    y = te["eci_24h"].to_numpy().astype(int)
    preds = {"stay_id": te["stay_id"].to_numpy(), "subject_id": te["subject_id"].to_numpy(),
             "cc_system": te["cc_system"].astype(object).to_numpy(), "y": y.astype(np.int8)}
    for code, label, spec in MODELS:
        num = STATIC_NUM + [f"{c}@{spec[b]}" for b in "VLI" for c in BLOCKS[b]]
        num = [c for c in num if tr[c].notna().any()]          # empty blocks (L@0.5h under A) are dropped
        prep = ColumnTransformer([
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
                              ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), STATIC_CAT)])
        m = Pipeline([("prep", prep), ("clf", make_xgb())]).fit(tr[num + STATIC_CAT], tr["eci_24h"])
        preds[code] = m.predict_proba(te[num + STATIC_CAT])[:, 1]
        log(f"  {code} {label:<50} {len(num)} numeric predictors; AUROC {roc_auc_score(y, preds[code]):.4f}, "
            f"AUPRC {average_precision_score(y, preds[code]):.4f}   [{time.time() - T0:.0f}s]")
    P = pd.DataFrame(preds)
    pl.from_pandas(P).write_parquet(WORK / f"step06_pred_{defn}.parquet")
    if defn == "A":   # M0 / M4 must equal the STEP 4 models at T0.5 / T2
        for code, w in [("M0", "0.5h"), ("M4", "2h")]:
            f = WORK / f"step04_pred_xgb_A_{w}.parquet"
            if f.exists():
                s4 = pl.read_parquet(f).to_pandas()
                diff = np.abs(s4["p_xgb"].to_numpy() - P[code].to_numpy()).max() \
                    if (s4["stay_id"].to_numpy() == P["stay_id"].to_numpy()).all() else np.nan
                log(f"  check: {code} vs STEP 4 T{w} max |difference in predicted probability| {diff:.2e}")

    # ---- bootstrap ----------------------------------------------------------------------
    groups = {"ALL": np.arange(len(P))}
    groups.update({g: np.flatnonzero(P["cc_system"].to_numpy() == g) for g in sorted(P["cc_system"].unique())})
    S = {(g, c): Sorted(y[ix], P[c].to_numpy()[ix]) for g, ix in groups.items() for c, _, _ in MODELS}
    point = {(g, c, k): v for (g, c), s in S.items() for k, v in zip(("AUROC", "AUPRC"), s.metrics())}
    codes, idx = np.unique(P["subject_id"].to_numpy(), return_inverse=True)
    rng = np.random.default_rng(SEED_BOOT)
    reps = []
    for b in range(N_BOOT):
        w = np.bincount(rng.integers(0, len(codes), len(codes)), minlength=len(codes))[idx].astype(float)
        r = {}
        for (g, c), s in S.items():
            r[(g, c, "AUROC")], r[(g, c, "AUPRC")] = s.metrics(w[groups[g]])
        reps.append(r)
        if (b + 1) % 500 == 0:
            print(f"  bootstrap {b + 1}/{N_BOOT} ({(time.time() - T0) / 60:.1f} min)", flush=True)
    R = pd.DataFrame(reps)

    rows = []
    for code, label, _ in MODELS:
        row = {"Row": code, "Description": label}
        for k in ("AUROC", "AUPRC"):
            lo, hi = ci(R[("ALL", code, k)])
            row[k], row[f"{k}_CI"] = point[("ALL", code, k)], f"{point[('ALL', code, k)]:.4f} ({lo:.4f} to {hi:.4f})"
        rows.append(row)
    for label, a, b_ in CONTRASTS:
        row = {"Row": f"{a}-{b_}", "Description": label}
        for k in ("AUROC", "AUPRC"):
            v = point[("ALL", a, k)] - point[("ALL", b_, k)]
            row[k], row[f"{k}_CI"] = v, fmt(v, *ci(R[("ALL", a, k)] - R[("ALL", b_, k)]))
        rows.append(row)
    for label, blk in [("Shapley: vital-sign updates", "V"), ("Shapley: laboratory block", "L")]:
        row = {"Row": f"Shapley {blk}", "Description": label}
        for k in ("AUROC", "AUPRC"):
            def shap(src):
                a = (src[("ALL", "M1", k)] - src[("ALL", "M0", k)] + src[("ALL", "M4", k)] - src[("ALL", "M5", k)]) / 2
                l_ = (src[("ALL", "M5", k)] - src[("ALL", "M0", k)] + src[("ALL", "M4", k)] - src[("ALL", "M1", k)]) / 2
                tot = src[("ALL", "M4", k)] - src[("ALL", "M0", k)]
                return (a, a / tot) if blk == "V" else (l_, l_ / tot)
            v, sh = shap(point)
            vb, shb = shap(R)
            lo, hi = ci(vb)
            slo, shi = ci(shb)
            row[k] = v
            row[f"{k}_CI"] = f"{fmt(v, lo, hi)}; share {sh:.0%} ({slo:.0%} to {shi:.0%})"
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / f"{defn}_ablation.csv", index=False)
    log("\nOverall (95% CI)")
    log(t[["Row", "Description", "AUROC_CI", "AUPRC_CI"]].to_string(index=False))

    sub = []
    for g in groups:
        if g == "ALL":
            continue
        row = {"Subgroup": g, "N": len(groups[g]), "Events": int(y[groups[g]].sum())}
        for label, a, b_ in CONTRASTS:
            for k in ("AUROC", "AUPRC"):
                v = point[(g, a, k)] - point[(g, b_, k)]
                row[f"{a}-{b_} {k}"] = v
                row[f"{a}-{b_} {k}_CI"] = fmt(v, *ci(R[(g, a, k)] - R[(g, b_, k)]))
        sub.append(row)
    s = pd.DataFrame(sub)
    s.to_csv(OUT / f"{defn}_ablation_subgroups.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 40):
        for k in ("AUROC", "AUPRC"):
            log(f"\nBy subgroup, {k} contrasts (95% CI)")
            log(s[["Subgroup", "Events"] + [f"{a}-{b_} {k}_CI" for _, a, b_ in CONTRASTS if (a, b_) in
                                            [("M1", "M0"), ("M3", "M1"), ("M4", "M0"), ("M5", "M0")]]].to_string(index=False))
    save_log()


log("STEP 6 -- ablation")
for defn in DEFINITIONS:
    run(defn)
log(f"\ntotal time {(time.time() - T0) / 60:.1f} min")
save_log()
print(f"\nsend the files in {OUT}")
