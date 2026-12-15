"""
================================================================================
STEP 8 -- fairness audit of the T2 XGBoost model (Table S4)       step08_fairness.py

phenotype3 version: only the project folder changed.
Self-contained, no refitting. PyCharm: press Run after STEP 4 and STEP 5.
Uses the STEP 4 test-set predictions of the T2 model (definition A).

Strata (same groupings as the submitted Table S4; age now = age at the ED visit)
  age 18-39 / 40-64 / >= 65 | sex | race: White, Black, Hispanic, Asian, Other, and
  "Unknown / not reported" (reported separately; it was dropped in the submitted table).
  The MIMIC value "HISPANIC/LATINO - COLUMBIAN" (sic) is mapped to Hispanic; the submitted mapping
  listed only the spelling "COLOMBIAN", so these encounters were dropped from the race strata.
Per stratum: N, events, AUROC and AUPRC with 95% CI (patient-level bootstrap, B = 2,000,
seed 20261125 -- same replicates as STEP 5), observed/expected ratio with 95% CI, and sensitivity and
false-positive rate at the single threshold that gives 90% sensitivity in the whole test set
(descriptive equal-opportunity check; the threshold is not a recommended operating point).
Counts of 1-9 are shown as "<10" (PhysioNet DUA).

Input   WORK/step04_pred_xgb_A_2h.parquet, WORK/step03_A_2h.parquet
Output  OUT/step08/tableS4_fairness.csv, step08_log.txt                          aggregate only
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
OUT = ROOT / "outputs" / "step08"
OUT.mkdir(parents=True, exist_ok=True)
N_BOOT = int(os.environ.get("N_BOOT", 2000))
SEED_BOOT = 20261125
MIN_CELL = 10
RACE = {"WHITE": "White", "WHITE - OTHER EUROPEAN": "White", "WHITE - RUSSIAN": "White",
        "WHITE - EASTERN EUROPEAN": "White", "WHITE - BRAZILIAN": "White", "PORTUGUESE": "White",
        "BLACK/AFRICAN AMERICAN": "Black", "BLACK/AFRICAN": "Black", "BLACK/CAPE VERDEAN": "Black",
        "BLACK/CARIBBEAN ISLAND": "Black",
        "HISPANIC/LATINO - PUERTO RICAN": "Hispanic", "HISPANIC/LATINO - DOMINICAN": "Hispanic",
        "HISPANIC OR LATINO": "Hispanic", "HISPANIC/LATINO - GUATEMALAN": "Hispanic",
        "HISPANIC/LATINO - SALVADORAN": "Hispanic", "HISPANIC/LATINO - COLOMBIAN": "Hispanic",
        "HISPANIC/LATINO - COLUMBIAN": "Hispanic",   # MIMIC spelling; missed by the submitted mapping
        "HISPANIC/LATINO - CENTRAL AMERICAN": "Hispanic", "HISPANIC/LATINO - MEXICAN": "Hispanic",
        "HISPANIC/LATINO - HONDURAN": "Hispanic", "HISPANIC/LATINO - CUBAN": "Hispanic",
        "SOUTH AMERICAN": "Hispanic",
        "ASIAN": "Asian", "ASIAN - CHINESE": "Asian", "ASIAN - SOUTH EAST ASIAN": "Asian",
        "ASIAN - ASIAN INDIAN": "Asian", "ASIAN - KOREAN": "Asian",
        "OTHER": "Other", "AMERICAN INDIAN/ALASKA NATIVE": "Other",
        "NATIVE HAWAIIAN OR OTHER PACIFIC ISLANDER": "Other", "MULTIPLE RACE/ETHNICITY": "Other"}
LOG = []
T0 = time.time()


def log(m=""):
    print(m, flush=True)
    LOG.append(str(m))


class Sorted:
    """Scores sorted once (descending); weighted AUROC / average precision (sklearn definitions)."""

    def __init__(self, y, p):
        o = np.argsort(-p, kind="mergesort")
        self.o, self.y = o, y[o].astype(float)
        self.last = np.r_[np.flatnonzero(np.diff(p[o]) != 0), len(p) - 1]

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
        return auc, np.sum((tp - tp_prev) / P * prec)


def ci(a):
    a = np.asarray(a, dtype=float)
    a = a[~np.isnan(a)]
    return (np.percentile(a, 2.5), np.percentile(a, 97.5)) if len(a) else (np.nan, np.nan)


def cnt(n):
    return f"<{MIN_CELL}" if 0 < n < MIN_CELL else f"{n:,}"


log("STEP 8 -- fairness audit, T2 XGBoost (definition A), test set")
p = pl.read_parquet(WORK / "step04_pred_xgb_A_2h.parquet").to_pandas()
f = pl.read_parquet(WORK / "step03_A_2h.parquet", columns=["stay_id", "age", "gender", "race"]).to_pandas()
d = p.merge(f, on="stay_id", how="left", validate="one_to_one")
assert d["age"].notna().all(), "test predictions not matched to STEP 3"
d["Age group"] = pd.cut(d["age"], bins=[17, 39, 64, 200], labels=["18-39", "40-64", ">= 65"]).astype(str)
d["Sex"] = d["gender"].map({"F": "Female", "M": "Male"}).fillna("Unknown")
d["Race"] = d["race"].astype(str).str.upper().map(RACE).fillna("Unknown / not reported")
y = d["y"].to_numpy().astype(int)
pr = d["p_xgb"].to_numpy()
log(f"test encounters {len(d):,}, patients {d['subject_id'].nunique():,}, events {y.sum():,}")
# only the category names are logged: individual counts could be recovered from the stratum total
log("race values grouped as 'Unknown / not reported': " + ", ".join(
    sorted(d.loc[d["Race"] == "Unknown / not reported", "race"].astype(str).unique())))

# threshold giving 90% sensitivity in the whole test set
order = np.sort(pr[y == 1])[::-1]
thr = order[int(np.ceil(0.90 * len(order))) - 1]
log(f"threshold for 90% overall sensitivity: {thr:.4f} (sensitivity {np.mean(pr[y == 1] >= thr):.3f}, "
    f"false-positive rate {np.mean(pr[y == 0] >= thr):.3f})")

strata = [("Overall", "All", np.arange(len(d)))]
for cat, levels in [("Age group", ["18-39", "40-64", ">= 65"]), ("Sex", ["Female", "Male"]),
                    ("Race", ["White", "Black", "Hispanic", "Asian", "Other", "Unknown / not reported"])]:
    for lv in levels:
        ix = np.flatnonzero(d[cat].to_numpy() == lv)
        if len(ix):
            strata.append((cat, lv, ix))
S = {(c, lv): Sorted(y[ix], pr[ix]) for c, lv, ix in strata}
point = {k: s.metrics() for k, s in S.items()}
codes, idx = np.unique(d["subject_id"].to_numpy(), return_inverse=True)
rng = np.random.default_rng(SEED_BOOT)
R = {k: [] for k in S}
for b in range(N_BOOT):
    w = np.bincount(rng.integers(0, len(codes), len(codes)), minlength=len(codes))[idx].astype(float)
    for c, lv, ix in strata:
        wi = w[ix]
        oe = (wi * y[ix]).sum() / (wi * pr[ix]).sum() if wi.sum() > 0 else np.nan
        R[(c, lv)].append((*S[(c, lv)].metrics(wi), oe))
    if (b + 1) % 500 == 0:
        print(f"  bootstrap {b + 1}/{N_BOOT} ({(time.time() - T0) / 60:.1f} min)", flush=True)

rows = []
for c, lv, ix in strata:
    yy, pp = y[ix], pr[ix]
    ev = int(yy.sum())
    a = np.array(R[(c, lv)])
    (alo, ahi), (plo, phi), (olo, ohi) = ci(a[:, 0]), ci(a[:, 1]), ci(a[:, 2])
    au, ap = point[(c, lv)]
    small = ev < MIN_CELL or (len(yy) - ev) < MIN_CELL
    rows.append({"Category": c, "Subgroup": lv, "N": cnt(len(yy)), "Events": cnt(ev),
                 "Event rate": "" if small else f"{yy.mean():.2%}",
                 "AUROC (95% CI)": "" if small else f"{au:.4f} ({alo:.4f} to {ahi:.4f})",
                 "AUPRC (95% CI)": "" if small else f"{ap:.4f} ({plo:.4f} to {phi:.4f})",
                 "Observed/expected (95% CI)": "" if small else f"{yy.sum() / pp.sum():.2f} ({olo:.2f} to {ohi:.2f})",
                 "Sensitivity at overall 90% threshold": "" if small else f"{np.mean(pp[yy == 1] >= thr):.3f}",
                 "False-positive rate at that threshold": "" if small else f"{np.mean(pp[yy == 0] >= thr):.3f}"})
t = pd.DataFrame(rows)
t.to_csv(OUT / "tableS4_fairness.csv", index=False, encoding="utf-8-sig")
with pd.option_context("display.width", 250, "display.max_columns", 12, "display.max_colwidth", 40):
    log("")
    log(t.to_string(index=False))
log(f"\ntotal time {(time.time() - T0) / 60:.1f} min")
(OUT / "step08_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
print(f"\nsend the files in {OUT}")
