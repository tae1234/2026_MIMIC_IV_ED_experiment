"""
================================================================================
STEP 2d -- were the intubation markers real, and do they matter?   step02d_intubation_crosscheck.py

Self-contained, read-only (nothing in WORK is changed, no model is refitted). PyCharm: press Run.

STEP 2c found encounters with signs of intubation before the prediction time. The markers are
indirect: the ED pain field, the chief complaint, and the pyxis DISPENSING time of a neuromuscular
blocker (not the administration time). This script checks them against independent records and
previews their influence.

Marker groups (landmark cohort; same definitions as STEP 2c)
  airway at triage   pain entry 'ett', 'intub...', 'tubed', 'vent...', 'trach' or chief complaint
                     'intubat...', 'ett', 'tubed'  (documented at triage, i.e. before T0.5)
  blocker <= T       neuromuscular blocker (succinylcholine, rocuronium, vecuronium, cisatracurium)
                     first dispensed in the ED by T0.5 / T1 / T2
Independent records
  1. hosp/procedures_icd of the encounter's admission: endotracheal intubation or invasive
     ventilation (ICD-9 96.04, 96.70-96.72; ICD-10-PCS 0BH17EZ, 0BH18EZ, 5A1935Z, 5A1945Z, 5A1955Z),
     and whether its chartdate is on the ED arrival day or the day after
  2. icu/procedureevents: first 'Invasive Ventilation' (225792) or 'Intubation' (224385) of the
     admission, and whether it starts within 1 h of ICU arrival (= arrived in the ICU ventilated)
  3. time from the blocker dispensing to ICU arrival
  A marker counts as corroborated if 1 (dated by the next day) or 2 (ventilated on ICU arrival) holds.
Preview (no refitting): XGBoost test predictions of STEP 4 re-scored after removing the marker
encounters -- overall AUROC/AUPRC per window, subgroup gains T0.5 -> T2, point-estimate phenotypes.

Input   WORK/step01_cohort.parquet, step02_outcomes.parquet, step04_pred_xgb_A_*.parquet;
        MIMIC ed/pyxis, hosp/procedures_icd, icu/icustays, icu/procedureevents
Output  OUT/step02d/step02d_log.txt, preview_overall.csv, preview_subgroups.csv   aggregate only
================================================================================
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(os.environ.get("STEP_ROOT", r"H:\phenotype3"))
REUSE_WORK = Path(os.environ.get("REUSE_WORK", str(ROOT / "work")))
MIMIC = ROOT / "mimic"
WORK = ROOT / "work"
OUT = ROOT / "outputs" / "step02d"
OUT.mkdir(parents=True, exist_ok=True)
PAIN_RX = r"(?:^|[^a-z])(?:ett|intub\w*|tubed|vent\w*|trach\w*)(?:$|[^a-z])"
CC_RX = r"(?:^|[^a-z])(?:intubat\w*|ett|tubed)(?:$|[^a-z])"
NMB_RX = r"succinylcholine|rocuronium|vecuronium|cisatracurium"
ICD = {"9604", "9670", "9671", "9672", "0BH17EZ", "0BH18EZ", "5A1935Z", "5A1945Z", "5A1955Z"}
VENT_ITEMS = [225792, 224385]
WINDOWS = {"0.5h": 0.5, "1h": 1.0, "2h": 2.0}
CUT_AUROC, CUT_AUPRC = 0.04, 0.07
LOG = []


def log(m=""):
    print(m, flush=True)
    LOG.append(str(m))


def f(n):
    n = int(n)
    return "<10" if 0 < n < 10 else f"{n:,}"


def pct(k, n):
    return "" if (0 < k < 10) or n == 0 else f" ({k / n:.0%})"


def source(module, name):
    """parquet in WORK or in the previous run's WORK, else the MIMIC csv (read lazily)"""
    for p in (WORK / f"{name}.parquet", REUSE_WORK / f"{name}.parquet"):
        if p.exists():
            return pl.scan_parquet(p)
    for p in (MIMIC / module / f"{name}.csv.gz", MIMIC / module / f"{name}.csv"):
        if p.exists():
            return pl.scan_csv(p, infer_schema_length=10000)
    raise SystemExit(f"{name} not found (WORK, {REUSE_WORK}, {MIMIC / module})")


def to_dt(c):
    return pl.col(c).cast(pl.String).str.to_datetime(strict=False).cast(pl.Datetime("us"))


# ---------------------------------------------------------------------------- cohort + markers
coh = (pl.read_parquet(WORK / "step01_cohort.parquet",
                       columns=["stay_id", "subject_id", "hadm_id", "ed_intime", "pain", "chiefcomplaint_proc",
                                "split", "cc_system", "arrival_transport", "disposition"])
       .join(pl.read_parquet(WORK / "step02_outcomes.parquet",
                             columns=["stay_id", "eci_24h", "icu_h", "vent_h", "first_event_h", "landmark_ok"]),
             on="stay_id")
       .filter(pl.col("landmark_ok") == 1))
coh = coh.with_columns(
    (pl.col("pain").cast(pl.String).str.to_lowercase().str.strip_chars().str.contains(PAIN_RX).fill_null(False) |
     pl.col("chiefcomplaint_proc").cast(pl.String).str.to_lowercase().str.contains(CC_RX).fill_null(False))
    .alias("airway_triage"))
nmb = (source("ed", "pyxis").select(["stay_id", "charttime", "name"])
       .filter(pl.col("name").cast(pl.String).str.to_lowercase().str.contains(NMB_RX))
       .with_columns(to_dt("charttime").alias("ct"))
       .join(coh.select(["stay_id", "ed_intime"]).lazy(), on="stay_id")
       .with_columns(((pl.col("ct") - pl.col("ed_intime")).dt.total_seconds() / 3600).alias("h"))
       .group_by("stay_id").agg(pl.col("h").min().alias("nmb_h")).collect())
coh = coh.join(nmb, on="stay_id", how="left")
for w, h in WINDOWS.items():
    coh = coh.with_columns((pl.col("nmb_h") <= h).fill_null(False).alias(f"nmb_{w}"))
coh = coh.with_columns((pl.col("airway_triage") | pl.col("nmb_2h")).alias("any_by_2h"))

# ---------------------------------------------------------------------------- independent records
hadm = coh.filter(pl.col("hadm_id").is_not_null()).select(["stay_id", "hadm_id", "ed_intime"])
icd = (source("hosp", "procedures_icd").select(["hadm_id", "icd_code", "chartdate"])
       .with_columns(pl.col("icd_code").cast(pl.String).str.replace_all(r"\.", "").str.strip_chars())
       .filter(pl.col("icd_code").is_in(list(ICD)))
       .with_columns(pl.col("chartdate").cast(pl.String).str.slice(0, 10).str.to_date(strict=False).alias("d"))
       .group_by("hadm_id").agg(pl.col("d").min().alias("icd_date")).collect())
icu = (source("icu", "icustays").select(["hadm_id", "intime"]).with_columns(to_dt("intime").alias("icu_in"))
       .select(["hadm_id", "icu_in"]).collect())
pe = (source("icu", "procedureevents").select(["hadm_id", "itemid", "starttime"])
      .filter(pl.col("itemid").is_in(VENT_ITEMS)).with_columns(to_dt("starttime").alias("st"))
      .group_by("hadm_id").agg(pl.col("st").min().alias("vent_st")).collect())
hadm = hadm.with_columns(pl.col("hadm_id").cast(pl.Int64))
first_icu = (hadm.join(icu.with_columns(pl.col("hadm_id").cast(pl.Int64)), on="hadm_id")
             .filter(pl.col("icu_in") >= pl.col("ed_intime"))
             .group_by("stay_id").agg(pl.col("icu_in").min()))
rec = (hadm.join(icd.with_columns(pl.col("hadm_id").cast(pl.Int64)), on="hadm_id", how="left")
       .join(pe.with_columns(pl.col("hadm_id").cast(pl.Int64)), on="hadm_id", how="left")
       .join(first_icu, on="stay_id", how="left")
       .with_columns(
           pl.col("icd_date").is_not_null().alias("icd_any"),
           ((pl.col("icd_date") - pl.col("ed_intime").dt.date()).dt.total_days() <= 1).fill_null(False).alias("icd_early"),
           ((pl.col("icu_in") - pl.col("ed_intime")).dt.total_seconds() / 3600).alias("icu_in_h"),
           ((pl.col("vent_st") - pl.col("icu_in")).dt.total_seconds() / 3600).alias("vent_after_icu_h"))
       .with_columns(((pl.col("vent_after_icu_h") <= 1).fill_null(False)).alias("vent_on_icu_arrival"))
       .select(["stay_id", "icd_any", "icd_early", "icu_in_h", "vent_after_icu_h", "vent_on_icu_arrival"]))
coh = (coh.join(rec, on="stay_id", how="left")
       .with_columns([pl.col(c).fill_null(False) for c in ("icd_any", "icd_early", "vent_on_icu_arrival")])
       .with_columns((pl.col("icd_early") | pl.col("vent_on_icu_arrival")).alias("corroborated")))

log("STEP 2d -- intubation markers checked against independent records (landmark cohort)")
log(f"landmark cohort {len(coh):,}; events {coh['eci_24h'].sum():,}")
groups = [("airway documented at triage", pl.col("airway_triage"))] + \
         [(f"blocker dispensed by T{w}", pl.col(f"nmb_{w}")) for w in WINDOWS] + \
         [("any marker by T2 (triage airway or blocker <= T2)", pl.col("any_by_2h")),
          ("reference: ECI-positive encounters without any marker", ~pl.col("any_by_2h") & (pl.col("eci_24h") == 1))]
rows = []
for name, cond in groups:
    g = coh.filter(cond)
    n = len(g)
    r = {"group": name, "n": n, "eci": int(g["eci_24h"].sum()), "icd_any": int(g["icd_any"].sum()),
         "icd_by_next_day": int(g["icd_early"].sum()), "icu_within_24h": int(g["icu_h"].is_not_null().sum()),
         "vent_on_icu_arrival": int(g["vent_on_icu_arrival"].sum()), "corroborated": int(g["corroborated"].sum())}
    rows.append(r)
    log("")
    log(f"{name}: {f(n)} encounters, ECI {f(r['eci'])}{pct(r['eci'], n)}")
    log(f"  ICD intubation/ventilation code on the admission {f(r['icd_any'])}{pct(r['icd_any'], n)}; "
        f"dated by the day after arrival {f(r['icd_by_next_day'])}{pct(r['icd_by_next_day'], n)}")
    log(f"  ICU admission within 24 h {f(r['icu_within_24h'])}{pct(r['icu_within_24h'], n)}; ventilation charted "
        f"within 1 h of ICU arrival {f(r['vent_on_icu_arrival'])}{pct(r['vent_on_icu_arrival'], n)}")
    log(f"  corroborated (ICD by next day or ventilated on ICU arrival) {f(r['corroborated'])}{pct(r['corroborated'], n)}")
    if n >= 10 and "blocker" in name:
        k = g.filter(pl.col("icu_in_h").is_not_null())
        if len(k) >= 10:
            gap = (k["icu_in_h"] - k["nmb_h"])
            log(f"  hours from blocker dispensing to ICU arrival: median {gap.median():.1f} "
                f"(IQR {gap.quantile(0.25):.1f}-{gap.quantile(0.75):.1f})")
    if n >= 10 and not name.startswith("reference"):
        te = g.filter(pl.col("split") == "test")
        log(f"  train / test {f(n - len(te))} / {f(len(te))}; test events {f(te['eci_24h'].sum())}")
        log("  arrival transport: " + ", ".join(f"{k} {f(v)}" for k, v in
                                               g.group_by("arrival_transport").len().sort("len", descending=True).iter_rows()))
pd.DataFrame(rows).assign(**{c: lambda d, c=c: d[c].where(~d[c].between(1, 9), np.nan)
                             for c in ["n", "eci", "icd_any", "icd_by_next_day", "icu_within_24h",
                                       "vent_on_icu_arrival", "corroborated"]}
                          ).to_csv(OUT / "marker_crosscheck.csv", index=False)

# ---------------------------------------------------------------------------- preview without refitting
log("")
log("=" * 90)
log("Preview: STEP 4 XGBoost test predictions (definition A) re-scored without marker encounters (no refitting)")
log("=" * 90)
preds = {w: pl.read_parquet(WORK / f"step04_pred_xgb_A_{w}.parquet").to_pandas() for w in WINDOWS}
flags = coh.select(["stay_id", "airway_triage", "any_by_2h", "corroborated"]).to_pandas()
flags["corroborated_by_2h"] = flags["any_by_2h"] & flags["corroborated"]
scen = {"all (as analysed)": None, "without airway at triage": "airway_triage",
        "without corroborated markers by T2": "corroborated_by_2h", "without any marker by T2": "any_by_2h"}
ov, sg = [], []
for sname, col in scen.items():
    base = preds["0.5h"][["stay_id", "cc_system", "y"]].merge(flags, on="stay_id", how="left").fillna(False)
    keep = np.ones(len(base), bool) if col is None else ~base[col].astype(bool).to_numpy()
    res = {}
    for w in WINDOWS:
        d = preds[w].set_index("stay_id").loc[base["stay_id"]]
        y, p = d["y"].to_numpy()[keep], d["p_xgb"].to_numpy()[keep]
        res[w] = (y, p, base["cc_system"].to_numpy()[keep])
        ov.append({"scenario": sname, "window": w, "N": int(keep.sum()), "events": int(y.sum()),
                   "AUROC": roc_auc_score(y, p), "AUPRC": average_precision_score(y, p)})
    log(f"\n{sname}: N {int(keep.sum()):,}, test events {int(res['2h'][0].sum()):,}")
    log("  " + " | ".join(f"T{r['window']} AUROC {r['AUROC']:.4f} AUPRC {r['AUPRC']:.4f}" for r in ov[-3:]))
    for g in sorted(set(res["2h"][2])):
        m = {w: res[w][2] == g for w in WINDOWS}
        if len(set(res["2h"][0][m["2h"]])) < 2:
            continue
        a = {w: roc_auc_score(res[w][0][m[w]], res[w][1][m[w]]) for w in WINDOWS}
        pr = {w: average_precision_score(res[w][0][m[w]], res[w][1][m[w]]) for w in WINDOWS}
        da, dp = a["2h"] - a["0.5h"], pr["2h"] - pr["0.5h"]
        fall = (a["1h"] < a["0.5h"]) or (a["2h"] < a["1h"])
        ph = ("Anomalous trajectory" if fall else
              "Information dependent" if (dp >= CUT_AUPRC and da >= CUT_AUROC) else
              "Precision dependent" if dp >= CUT_AUPRC else
              "Triage sufficient" if da < CUT_AUROC else "Unclassified")
        ev = int(res["2h"][0][m["2h"]].sum())
        sg.append({"scenario": sname, "subgroup": g, "events": ev, "dAUROC": da, "dAUPRC": dp,
                   "point_rule_phenotype": ph, "threshold_only_phenotype": (
                       "Information dependent" if (dp >= CUT_AUPRC and da >= CUT_AUROC) else
                       "Precision dependent" if dp >= CUT_AUPRC else
                       "Triage sufficient" if da < CUT_AUROC else "Unclassified")})
ovd, sgd = pd.DataFrame(ov), pd.DataFrame(sg)
ovd.to_csv(OUT / "preview_overall.csv", index=False)
sgd.to_csv(OUT / "preview_subgroups.csv", index=False)
ref = sgd[sgd["scenario"] == "all (as analysed)"].set_index("subgroup")
log("")
log("subgroups whose phenotype changes (point-estimate rule / threshold-only rule) vs all encounters:")
for sname in list(scen)[1:]:
    s = sgd[sgd["scenario"] == sname].set_index("subgroup")
    s = s[s.index.isin(ref.index)]
    ch = [f"{g}: {ref.loc[g, 'point_rule_phenotype']} -> {s.loc[g, 'point_rule_phenotype']}"
          for g in s.index if s.loc[g, "point_rule_phenotype"] != ref.loc[g, "point_rule_phenotype"]]
    ch2 = [f"{g}: {ref.loc[g, 'threshold_only_phenotype']} -> {s.loc[g, 'threshold_only_phenotype']}"
           for g in s.index if s.loc[g, "threshold_only_phenotype"] != ref.loc[g, "threshold_only_phenotype"]]
    log(f"  {sname}: point rule {'; '.join(ch) or 'none'} | threshold only {'; '.join(ch2) or 'none'}")
    dmax = (s[["dAUROC", "dAUPRC"]] - ref[["dAUROC", "dAUPRC"]]).abs().max()
    log(f"    largest change in a subgroup gain: dAUROC {dmax['dAUROC']:.4f}, dAUPRC {dmax['dAUPRC']:.4f}")

(OUT / "step02d_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
print(f"\nsaved {OUT} (send step02d_log.txt, marker_crosscheck.csv, preview_overall.csv, preview_subgroups.csv)")
