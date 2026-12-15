"""
================================================================================
STEP 9 -- sensitivity analyses of the primary model             step09_sensitivity.py

Self-contained: no other project file is imported. PyCharm: press Run after STEP 4.
phenotype3 version: project folder H:\\phenotype3; labevents/edstays parquet read from H:\\phenotype2\\work if
not in WORK (as in STEP 3); laboratory results follow the STEP 3 departure cutoff (stored by
min(arrival + T, ED departure)).
Same XGBoost settings, preprocessing and patient-level split as STEP 4 (definition A).

S1  central-laboratory analytes, blood-gas lactate retained: the whole-blood / blood-gas items of STEP 3 are
    removed
    (50811 Hb, 52024 Cr, 50824 Na, 50822 K, 50803 calculated HCO3, 50809 glucose). Lactate keeps
    50813 (blood gas), the only lactate item; the six measurement indicators are recomputed.
    T0.5 has no laboratory data under definition A, so the primary T0.5 model is reused.
S2  race removed from the predictors (STEP 8: "unknown / not reported" race had a 21.6 % event
    rate, so the race variable may act as a proxy for severity), T0.5 / T1 / T2 refitted.
For each: AUROC and AUPRC by window, the gain T0.5 -> T2, and the difference from the primary
analysis -- 95% CIs from the same patient-level bootstrap replicates as STEP 5 (B = 2,000, seed
20261125), so differences are paired. Subgroup gains and the primary-rule phenotype (0.04 / 0.07,
point estimates) are listed to show whether subgroup assignments change.

Input   WORK/step03_A_{0.5h,1h,2h}.parquet, WORK/step04_pred_xgb_A_{...}.parquet,
        WORK/labevents.parquet, WORK/edstays.parquet, WORK/step01_cohort.parquet, step02_outcomes
Output  OUT/step09/sensitivity_overall.csv, sensitivity_subgroups.csv, step09_log.txt  aggregate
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("STEP_ROOT", r"H:\phenotype3"))
REUSE_WORK = Path(os.environ.get("REUSE_WORK", str(ROOT / "work")))
WORK = ROOT / "work"
OUT = ROOT / "outputs" / "step09"
OUT.mkdir(parents=True, exist_ok=True)
SEED, SEED_BOOT = 42, 20261125
N_BOOT = int(os.environ.get("N_BOOT", 2000))
WINDOWS = {"0.5h": 0.5, "1h": 1.0, "2h": 2.0}
GRACE_MIN, N_BUCKETS = 15, 20
CUT_AUROC, CUT_AUPRC = 0.04, 0.07
USE_PAIN_UNSCORED = True        # must match STEP 4
CENTRAL_ITEMS = {"wbc": [51301], "hb": [51222], "plt": [51265], "cr": [50912], "na": [50983], "k": [50971],
                 "hco3": [50882], "lactate": [50813], "glucose": [50931]}
LABS = list(CENTRAL_ITEMS)
FLAGS = ["wbc", "hb", "plt", "cr", "lactate"]
FEATURES_CAT = ["gender", "race", "arrival_transport", "cc_system"]
FEATURES_NUM = ["age", "triage_acuity", "triage_pain"] + (["pain_unscored"] if USE_PAIN_UNSCORED else []) + [
    "sbp_min", "sbp_max", "heartrate_max", "resprate_max", "o2sat_min", "temperature_max"] + LABS + \
    [f"{t}_measured" for t in FLAGS]
LOG = []
T0 = time.time()


def log(m=""):
    print(m, flush=True)
    LOG.append(str(m))


def to_dt(c):
    return pl.col(c).cast(pl.String).str.to_datetime(strict=False).cast(pl.Datetime("us"))


def hours(c):
    return (pl.col(c) - pl.col("ed_intime")).dt.total_seconds() / 3600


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


def fit_predict(d, num, cat):
    tr, te = d[d["split"] == "train"], d[d["split"] == "test"]
    num = [c for c in num if tr[c].notna().any()]
    prep = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat)])
    clf = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=6, min_child_weight=5, subsample=0.8,
                        colsample_bytree=0.8, random_state=SEED, eval_metric="logloss", n_jobs=-1)
    m = Pipeline([("prep", prep), ("clf", clf)]).fit(tr[num + cat], tr["eci_24h"])
    return te["stay_id"].to_numpy(), m.predict_proba(te[num + cat])[:, 1]


def big(name):
    """WORK/<name>.parquet, or the copy converted in the previous run (as in STEP 3)"""
    p = WORK / f"{name}.parquet"
    return p if p.exists() or not (REUSE_WORK / f"{name}.parquet").exists() else REUSE_WORK / f"{name}.parquet"


def load(w):
    d = pl.read_parquet(WORK / f"step03_A_{w}.parquet").to_pandas()
    for c in FEATURES_NUM:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d.loc[(d["triage_pain"] < 0) | (d["triage_pain"] > 10), "triage_pain"] = np.nan
    return d


log("STEP 9 -- sensitivity analyses (definition A)")

# ---- S1: central-laboratory features ----------------------------------------------------
log("\n[S1] rebuilding laboratory features from central-laboratory analytes (blood-gas lactate 50813 retained: "
    "the only lactate item); a result counts at T only if drawn AND stored by T and before ED departure (STEP 3)")
lab_map = {i: t for t, ids in CENTRAL_ITEMS.items() for i in ids}
coh = (pl.read_parquet(WORK / "step01_cohort.parquet", columns=["subject_id", "stay_id", "ed_intime", "ed_outtime"])
       .join(pl.read_parquet(WORK / "step02_outcomes.parquet", columns=["stay_id", "landmark_ok"]), on="stay_id")
       .filter(pl.col("landmark_ok") == 1).drop("landmark_ok"))
all_stays = (pl.read_parquet(big("edstays"), columns=["subject_id", "stay_id", "intime"])
             .with_columns(to_dt("intime").alias("key")).drop("intime").sort("key"))
parts = []
for b in range(N_BUCKETS):
    lab = (pl.scan_parquet(big("labevents"))
           .filter((pl.col("subject_id") % N_BUCKETS == b) & pl.col("itemid").is_in(list(lab_map)))
           .select(["subject_id", "itemid", "charttime", "storetime", "valuenum"])
           .with_columns(pl.col("valuenum").cast(pl.Float64, strict=False)).filter(pl.col("valuenum").is_not_null())
           .join(coh.filter(pl.col("subject_id") % N_BUCKETS == b).select("subject_id").unique().lazy(),
                 on="subject_id", how="semi")
           .with_columns(to_dt("charttime").alias("ct"), to_dt("storetime").alias("st"))
           .drop(["charttime", "storetime"]).collect())
    if lab.is_empty():
        continue
    lab = (lab.with_columns((pl.col("ct") + pl.duration(minutes=GRACE_MIN)).alias("key")).sort("key")
           .join_asof(all_stays.filter(pl.col("subject_id") % N_BUCKETS == b), on="key", by="subject_id",
                      strategy="backward", check_sortedness=False)
           .join(coh.select(["stay_id", "ed_intime", "ed_outtime"]), on="stay_id", how="inner")
           .with_columns(hours("ct").alias("chart_h"), hours("st").alias("store_h"), hours("ed_outtime").alias("los_h"))
           .filter((pl.col("chart_h") >= -GRACE_MIN / 60) & (pl.col("chart_h") <= 2.0)
                   & (pl.col("chart_h") <= pl.col("los_h")))
           .select(["stay_id", "itemid", "valuenum", "chart_h", "store_h", "los_h"]))
    parts.append(lab)
    print(f"  laboratory bucket {b + 1}/{N_BUCKETS}: {lab.height:,}", flush=True)
labs = pl.concat(parts)
labs = labs.join(pl.DataFrame({"itemid": list(lab_map), "test": list(lab_map.values())})
                 .with_columns(pl.col("itemid").cast(labs["itemid"].dtype)), on="itemid", how="left")
CLIP_LACTATE = 30.0
FUTURE_CHECK = []


def central_labs(win_h):
    avail = labs.filter((pl.col("chart_h") <= win_h) & (pl.col("store_h") <= win_h)          # drawn AND stored by T
                        & (pl.col("chart_h") <= pl.col("los_h")) & (pl.col("store_h") <= pl.col("los_h")))  # STEP 3
    used = avail.sort(["chart_h", "store_h"]).group_by(["stay_id", "test"], maintain_order=True).first()
    n_future = int(((used["chart_h"] > win_h) | (used["store_h"] > win_h) | (used["store_h"] > used["los_h"])).sum())
    if n_future:
        raise SystemExit(f"S1 T{win_h}: {n_future} results drawn/stored after T or after departure were used")
    FUTURE_CHECK.append(win_h)
    first = (avail
             .sort(["chart_h", "store_h"])
             .group_by(["stay_id", "test"], maintain_order=True).agg(pl.col("valuenum").first()))
    wide = first.pivot(on="test", index="stay_id", values="valuenum")
    for t in LABS:
        if t not in wide.columns:
            wide = wide.with_columns(pl.lit(None, pl.Float64).alias(t))
    wide = wide.select(["stay_id"] + LABS).with_columns(
        pl.when(pl.col("lactate") > CLIP_LACTATE).then(CLIP_LACTATE).otherwise(pl.col("lactate")).alias("lactate"))
    return wide.to_pandas()


S1_pred, S2_pred, prim = {}, {}, {}
for w, h in WINDOWS.items():
    p = pl.read_parquet(WORK / f"step04_pred_xgb_A_{w}.parquet").to_pandas()
    prim[w] = p
    d = load(w)
    if w == "0.5h":
        S1_pred[w] = p["p_xgb"].to_numpy()          # no laboratory data at T0.5 under definition A
        log(f"  T{w}: primary model reused (no laboratory data)")
    else:
        old_any = d[LABS].notna().any(axis=1).mean()
        d1 = d.drop(columns=LABS + [f"{t}_measured" for t in FLAGS]).merge(central_labs(h), on="stay_id", how="left")
        for t in FLAGS:
            d1[f"{t}_measured"] = d1[t].notna().astype(np.int8)
        log(f"  T{w}: any laboratory result {old_any:.1%} (primary) -> {d1[LABS].notna().any(axis=1).mean():.1%} "
            f"(central only); " + ", ".join(f"{t} {d[t].notna().mean():.1%}->{d1[t].notna().mean():.1%}"
                                             for t in ["hb", "cr", "na", "k", "hco3", "glucose"]))
        sid, pr = fit_predict(d1, FEATURES_NUM, FEATURES_CAT)
        assert (sid == p["stay_id"].to_numpy()).all(), "test order differs from STEP 4"
        S1_pred[w] = pr
    sid, pr = fit_predict(d, FEATURES_NUM, [c for c in FEATURES_CAT if c != "race"])
    assert (sid == p["stay_id"].to_numpy()).all(), "test order differs from STEP 4"
    S2_pred[w] = pr
    print(f"  T{w} fitted [{time.time() - T0:.0f}s]", flush=True)

# ---- bootstrap --------------------------------------------------------------------------
base = prim["2h"]
y = base["y"].to_numpy().astype(int)
cc = base["cc_system"].to_numpy()
groups = {"ALL": np.arange(len(y))}
groups.update({g: np.flatnonzero(cc == g) for g in sorted(set(cc))})
analyses = {"Primary": {w: prim[w]["p_xgb"].to_numpy() for w in WINDOWS},
            "S1 central laboratory analytes (blood-gas lactate retained)": S1_pred, "S2 without race": S2_pred}
S = {(a, w, g): Sorted(y[ix], P[w][ix]) for a, P in analyses.items() for w in WINDOWS for g, ix in groups.items()}
point = {k: s.metrics() for k, s in S.items()}
codes, idx = np.unique(base["subject_id"].to_numpy(), return_inverse=True)
rng = np.random.default_rng(SEED_BOOT)
R = {k: [] for k in S}
for b in range(N_BOOT):
    wt = np.bincount(rng.integers(0, len(codes), len(codes)), minlength=len(codes))[idx].astype(float)
    for (a, w, g), s in S.items():
        R[(a, w, g)].append(s.metrics(wt[groups[g]]))
    if (b + 1) % 500 == 0:
        print(f"  bootstrap {b + 1}/{N_BOOT} ({(time.time() - T0) / 60:.1f} min)", flush=True)
R = {k: np.array(v) for k, v in R.items()}


def val(a, w, g, m):
    return point[(a, w, g)][m], R[(a, w, g)][:, m]


rows = []
for a in analyses:
    for k, m in (("AUROC", 0), ("AUPRC", 1)):
        r = {"Analysis": a, "Metric": k}
        for w in WINDOWS:
            v, bv = val(a, w, "ALL", m)
            r[f"T{w}"] = f"{v:.4f} ({ci(bv)[0]:.4f} to {ci(bv)[1]:.4f})"
        v2, b2 = val(a, "2h", "ALL", m)
        v0, b0 = val(a, "0.5h", "ALL", m)
        r["Gain T0.5->T2"] = f"{v2 - v0:+.4f} ({ci(b2 - b0)[0]:+.4f} to {ci(b2 - b0)[1]:+.4f})"
        if a != "Primary":
            p2, pb2 = val("Primary", "2h", "ALL", m)
            p0, pb0 = val("Primary", "0.5h", "ALL", m)
            r["T2 minus primary"] = f"{v2 - p2:+.4f} ({ci(b2 - pb2)[0]:+.4f} to {ci(b2 - pb2)[1]:+.4f})"
            dg, bg = (v2 - v0) - (p2 - p0), (b2 - b0) - (pb2 - pb0)
            r["Gain minus primary gain"] = f"{dg:+.4f} ({ci(bg)[0]:+.4f} to {ci(bg)[1]:+.4f})"
        rows.append(r)
t = pd.DataFrame(rows)
t.to_csv(OUT / "sensitivity_overall.csv", index=False)
with pd.option_context("display.width", 250, "display.max_columns", 12, "display.max_colwidth", 40):
    log("\nOverall (95% CI; differences from the primary analysis are paired)")
    log(t.fillna("").to_string(index=False))


def pheno(dr, dp):
    if np.isnan(dr) or np.isnan(dp):
        return "Not estimable"
    if dp >= CUT_AUPRC and dr >= CUT_AUROC:
        return "Information dependent"
    if dp >= CUT_AUPRC:
        return "Precision dependent"
    return "Triage sufficient" if dr < CUT_AUROC else "Unclassified"


sub = []
for g in groups:
    if g == "ALL":
        continue
    r = {"Subgroup": g, "Events": len(groups[g]) and int(y[groups[g]].sum())}
    if 0 < r["Events"] < 10:
        r["Events"] = "<10"
    for a in analyses:
        dr = point[(a, "2h", g)][0] - point[(a, "0.5h", g)][0]
        dp = point[(a, "2h", g)][1] - point[(a, "0.5h", g)][1]
        short = a.split()[0]
        r[f"{short} dAUROC"], r[f"{short} dAUPRC"], r[f"{short} phenotype*"] = round(dr, 4), round(dp, 4), pheno(dr, dp)
    sub.append(r)
s = pd.DataFrame(sub)
s.to_csv(OUT / "sensitivity_subgroups.csv", index=False)
with pd.option_context("display.width", 250, "display.max_columns", 15):
    log(f"\nS1 check: laboratory results drawn or stored after T (or after departure) used: 0 in windows "
        f"{sorted(set(FUTURE_CHECK))} (must be 0)")
    log("\nSubgroup gains T0.5 -> T2 and phenotype (*threshold-based classification only: point estimates, 0.04/0.07; "
        "the anomalous-trajectory rule is NOT assessed here)")
    log(s.to_string(index=False))
    changed = s[(s["Primary phenotype*"] != s["S1 phenotype*"]) | (s["Primary phenotype*"] != s["S2 phenotype*"])]
    log(f"\nsubgroups whose phenotype differs from the primary analysis: "
        f"{', '.join(changed['Subgroup']) if len(changed) else 'none'}")
log(f"\ntotal time {(time.time() - T0) / 60:.1f} min")
(OUT / "step09_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
print(f"\nsend the files in {OUT}")
