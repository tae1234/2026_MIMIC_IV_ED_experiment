"""
================================================================================
STEP 3 -- predictors for the three observation windows        step03_features.py

Self-contained: no other project file is imported. PyCharm: press Run.
phenotype3 version (CEDIS mapping v2). Rules of the revision run + departure cutoff (see below). Large MIMIC tables that were
already converted to parquet in H:\\phenotype2\\work (labevents, vitalsign, d_labitems) are read from there
instead of being converted again (same MIMIC-IV v2.2 files; read-only).

Changes from the submitted code, following STEP 3a
  * laboratory tests are selected by itemid (blood only), not by a substring of the label:
    the submitted rule also picked up lactate dehydrogenase, urine and body-fluid tests,
    HbA1c, carboxy- and methaemoglobin
  * a result counts as available at time T only if it was STORED (storetime) by T; the
    submitted code used the specimen time (charttime), although 29.5 % of results drawn in the
    first 2 h (93.6 % of those drawn in the first 30 min) were stored only after the window
  * measurement indicators are explicit 0/1 (1 = at least one result of that test available by T)

Definition A (primary)
  T0.5 : demographics, mode of arrival, ESI acuity, pain score, CEDIS subgroup and the vital
         signs recorded at triage (triage table); no laboratory results
  T1.0, T2.0 : T0.5 + minimum/maximum of the triage and charted vital signs (vitalsign.charttime
         from 15 min before arrival to T) + the first result of each test that was available by T
         (specimen from 15 min before arrival) + measurement indicators
Definition B (sensitivity analysis, time-based)
  every window: charted vital signs (vitalsign table only) and laboratory results available by T,
  including T0.5
Each laboratory result is attached to the ED stay (any stay in edstays) whose arrival is the latest at or
before specimen time + 15 min (as-of join), and used only if that stay is a landmark encounter and the
specimen was taken before ED departure. (labevents.hadm_id is missing for 51 % of results of admitted
encounters, so hadm_id cannot be used for linkage; STEP 3b found no result with a conflicting hadm_id.)
Revision after the P1 audit (2026-12-07): a result counts at T only if it was stored by T AND its
  specimen was drawn by T (16 results had storetime < charttime; < 10 encounters affected at T1).
Revision after STEP 3c (2026-12-07): information cutoff = min(ED arrival + T, ED departure)
  The aim is early risk prediction IN the ED, so information recorded after the patient left the ED is not
  used, even if it was recorded before T:
  * charted vital signs: charttime <= cutoff
  * laboratory results: specimen before ED departure AND storetime <= cutoff
  * definition A T0.5 is unchanged (triage information only, no laboratory results)
  * encounters that left the ED before T stay in the cohort; their features stop at departure
  The log compares the previous rule (cutoff = arrival + T) with the new rule: availability before/after,
  encounters whose features changed, and a check that no used row was recorded after ED departure.
Revision after STEP 3b
  * age = anchor_age + (year of ED arrival - anchor_year), top-coded at 91 (anchor_age is the age in
    anchor_year; it differed by 1-12 years in 57 % of encounters). The >= 18 criterion is unaffected.
  * pain: 0-10 kept; range entries ('6-7') -> midpoint; everything else -> missing and pain_unscored = 1
    ('unable', 'UTA', 'critical', and 13, an undocumented value given 6,568 times)

Input   WORK/step01_cohort.parquet, WORK/step02_outcomes.parquet (landmark cohort only),
        WORK/triage, vitalsign, labevents, d_labitems, edstays .parquet (vitalsign is converted from
        MIMIC/ed/vitalsign.csv.gz on first use; the others already exist from STEP 1 and 3a)
Output  WORK/step03_A_{0.5h,1h,2h}.parquet, WORK/step03_B_{...}.parquet   row-level, never share
        OUT/step03/step03_log.txt, OUT/step03/feature_summary.csv           aggregate, send these
================================================================================
"""
import os
from pathlib import Path

import polars as pl

# ----------------------------------------------------------------------------- settings
ROOT = Path(os.environ.get("STEP_ROOT", r"H:\phenotype3"))
REUSE_WORK = Path(os.environ.get("REUSE_WORK", str(ROOT / "work")))   # parquet conversions from the previous run (read only); None to disable
WORK = ROOT / "work"
MIMIC = ROOT / "mimic"
OUT = ROOT / "outputs" / "step03"
WINDOWS = {"0.5h": 0.5, "1h": 1.0, "2h": 2.0}
GRACE_MIN = 15
CUTOFF_AT_DEPARTURE = True   # cutoff = min(arrival + T, ED departure); False = previous rule (arrival + T)
N_BUCKETS = 20
# test -> itemids (blood). Central-laboratory item first, then whole-blood / blood-gas item of the
# same analyte (point-of-care results are usually available earlier).
LAB_ITEMS = {
    "wbc":     [51301],          # White Blood Cells (Hematology)
    "hb":      [51222, 50811],   # Hemoglobin (Hematology), Hemoglobin (Blood Gas)
    "plt":     [51265],          # Platelet Count
    "cr":      [50912, 52024],   # Creatinine, Creatinine Whole Blood
    "na":      [50983, 50824],   # Sodium, Sodium Whole Blood
    "k":       [50971, 50822],   # Potassium, Potassium Whole Blood
    "hco3":    [50882, 50803],   # Bicarbonate, Calculated Bicarbonate Whole Blood
    "lactate": [50813],          # Lactate (Blood Gas)
    "glucose": [50931, 50809],   # Glucose (Chemistry), Glucose (Blood Gas)
}
FLAGS = ["wbc", "hb", "plt", "cr", "lactate"]   # measurement indicators of the submitted model
VITALS = ["temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp"]
VITAL_FEATURES = [("sbp", "min"), ("sbp", "max"), ("heartrate", "max"), ("resprate", "max"),
                  ("o2sat", "min"), ("temperature", "max")]
CLIP = {"lactate": 30.0, "heartrate_max": 300.0}  # same plausibility limits as the submitted code
# ----------------------------------------------------------------------------------------

OUT.mkdir(parents=True, exist_ok=True)
LOG, SUMMARY = [], []


def log(m=""):
    print(m, flush=True)
    LOG.append(str(m))


def table(name, infer=10000):
    """WORK/<name>.parquet, converted once from MIMIC/<module>/<name>.csv(.gz)."""
    pq = WORK / f"{name}.parquet"
    if not pq.exists() and REUSE_WORK is not None and (REUSE_WORK / f"{name}.parquet").exists():
        print(f"using {REUSE_WORK / f'{name}.parquet'} (converted in the previous run)")
        return REUSE_WORK / f"{name}.parquet"
    if not pq.exists():
        src = [p for m in ("ed", "hosp", "icu") for p in (MIMIC / m / f"{name}.csv.gz", MIMIC / m / f"{name}.csv")
               if p.exists()]
        if not src:
            raise SystemExit(f"{name}.csv(.gz) not found under {MIMIC}")
        print(f"converting {src[0]} -> {pq}")
        pl.scan_csv(src[0], infer_schema_length=infer, null_values=["", "NA", "NaN"]).sink_parquet(pq)
    return pq


def to_dt(c):
    return pl.col(c).cast(pl.String).str.to_datetime(strict=False).cast(pl.Datetime("us"))


def hours(c):
    return (pl.col(c) - pl.col("ed_intime")).dt.total_seconds() / 3600


log("STEP 3 -- predictors")
coh = (pl.read_parquet(WORK / "step01_cohort.parquet")
       .join(pl.read_parquet(WORK / "step02_outcomes.parquet",
                             columns=["stay_id", "eci_24h", "landmark_ok", "first_event_h"]), on="stay_id")
       .filter(pl.col("landmark_ok") == 1).drop("landmark_ok"))
# pain: 0-10 scores kept; ranges such as '6-7' -> midpoint; anything else (e.g. 'unable', 'UTA', 'critical',
# the undocumented value 13) -> missing, with pain_unscored = 1 ("pain not recorded as a 0-10 score")
raw = pl.col("pain").cast(pl.String).str.strip_chars()
rng = raw.str.extract_groups(r"^(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)$")
coh = coh.with_columns(raw.cast(pl.Float64, strict=False).alias("_num"),
                       ((rng.struct.field("1").cast(pl.Float64) + rng.struct.field("2").cast(pl.Float64)) / 2).alias("_mid"))
coh = coh.with_columns(pl.when(pl.col("_num").is_between(0, 10)).then(pl.col("_num"))
                       .when(pl.col("_num").is_null() & pl.col("_mid").is_between(0, 10)).then(pl.col("_mid"))
                       .otherwise(None).alias("triage_pain"),
                       pl.col("acuity").cast(pl.Float64, strict=False).alias("triage_acuity"))
coh = coh.with_columns(pl.col("triage_pain").is_null().cast(pl.Int8).alias("pain_unscored"))
log(f"landmark cohort {len(coh):,} encounters ({int(coh['eci_24h'].sum()):,} events)")
log(f"pain: 0-10 score {int(coh['_num'].is_between(0, 10).sum()):,}; range entry -> midpoint "
    f"{int((coh['_num'].is_null() & coh['_mid'].is_between(0, 10)).sum()):,}; not a 0-10 score (pain_unscored = 1) "
    f"{int(coh['pain_unscored'].sum()):,}, of which numeric out of range {int((coh['_num'].is_not_null() & ~coh['_num'].is_between(0, 10)).sum()):,}")
log("  outcome rate: pain_unscored 0 {:.2%}, 1 {:.2%}".format(
    *[coh.filter(pl.col("pain_unscored") == k)["eci_24h"].mean() or 0.0 for k in (0, 1)]))
coh = coh.drop(["_num", "_mid"])
# age at the ED visit (anchor_age is the age in anchor_year); top-coded at 91 like anchor_age
coh = coh.with_columns(pl.min_horizontal(pl.col("anchor_age") + pl.col("ed_intime").dt.year() - pl.col("anchor_year"),
                                         pl.lit(91)).alias("age"))
log(f"age at visit: differs from anchor_age in {int((coh['age'] != coh['anchor_age']).sum()):,} encounters; "
    f"median {coh['age'].median()} (anchor_age {coh['anchor_age'].median()}); minimum {coh['age'].min()}")
coh = coh.with_columns(hours("ed_outtime").alias("los_h"))
n_los_null = int(coh["los_h"].is_null().sum())
log(f"ED departure time missing: {n_los_null:,}; departure at or before arrival: {int((coh['los_h'] <= 0).sum()):,}")
for w, h in WINDOWS.items():
    left = coh.filter(pl.col("los_h") < h)
    log(f"  left the ED before T{w}: {len(left):,} ({len(left) / len(coh):.2%}) -- kept; features stop at departure")
LOS = coh.select(["stay_id", pl.col("los_h").fill_null(float("inf"))])   # missing departure: no departure limit
BASE_COLS = ["stay_id", "subject_id", "split", "eci_24h", "cc_system", "age", "anchor_age", "gender", "race",
             "arrival_transport", "triage_acuity", "triage_pain", "pain_unscored"]

# ---- vital signs ------------------------------------------------------------------------
tri = (pl.read_parquet(table("triage"), columns=["stay_id"] + VITALS)
       .with_columns([pl.col(v).cast(pl.Float64, strict=False) for v in VITALS]))
vs = (pl.scan_parquet(table("vitalsign", infer=None)).select(["stay_id", "charttime"] + VITALS)
      .with_columns([pl.col(v).cast(pl.Float64, strict=False) for v in VITALS] + [to_dt("charttime").alias("ct")])
      .join(coh.select(["stay_id", "ed_intime"]).lazy(), on="stay_id", how="inner")
      .with_columns(hours("ct").alias("h")).drop(["charttime", "ct", "ed_intime"]).collect()
      .join(LOS, on="stay_id", how="left"))
log(f"charted vital-sign rows for the cohort: {len(vs):,}; recorded before arrival - 15 min (not used): "
    f"{int((vs['h'] < -GRACE_MIN / 60).sum()):,}")


def vital_features(win_h, use_triage, use_charted, at_departure):
    """returns (features, charted rows used that were recorded after ED departure)"""
    rows, n_post = [], 0
    if use_triage:
        rows.append(tri.join(coh.select("stay_id"), on="stay_id"))
    if use_charted and win_h is not None:
        keep = (pl.col("h") >= -GRACE_MIN / 60) & (pl.col("h") <= win_h)
        if at_departure:
            keep = keep & (pl.col("h") <= pl.col("los_h"))
        used = vs.filter(keep)
        n_post = int((used["h"] > used["los_h"]).sum())
        rows.append(used.drop(["h", "los_h"]))
    allv = pl.concat(rows, how="diagonal")
    agg = [getattr(pl.col(v), f)().alias(f"{v}_{f}") for v, f in VITAL_FEATURES]
    return allv.group_by("stay_id").agg(agg), n_post


# ---- laboratory results (bucketed as-of join) -------------------------------------------
lab_map = {iid: test for test, ids in LAB_ITEMS.items() for iid in ids}
labels = pl.read_parquet(table("d_labitems")).filter(pl.col("itemid").is_in(list(lab_map)))
lab_name = {r["itemid"]: f"{r['label']} [{r.get('fluid', '')}]" for r in labels.to_dicts()}
log("laboratory items used (itemid label [fluid]):")
for t, ids in LAB_ITEMS.items():
    log(f"  {t:<8} " + "; ".join(f"{i} {lab_name.get(i, 'NOT IN d_labitems')}" for i in ids))
LABS_PQ = table("labevents")
# reference for the as-of join = ALL ED stays (STEP 3b: linking to landmark-cohort stays only attached results of
# 10 encounters to the wrong visit); results are then kept for landmark encounters only
all_stays = (pl.read_parquet(table("edstays"), columns=["subject_id", "stay_id", "intime"])
             .with_columns(to_dt("intime").alias("key")).drop("intime").sort("key"))
lm_times = coh.select(["stay_id", "ed_intime", "ed_outtime"])
parts, n_post = [], 0
for b in range(N_BUCKETS):
    sub = all_stays.filter(pl.col("subject_id") % N_BUCKETS == b)
    lab = (pl.scan_parquet(LABS_PQ)
           .filter((pl.col("subject_id") % N_BUCKETS == b) & pl.col("itemid").is_in(list(lab_map)))
           .select(["subject_id", "itemid", "charttime", "storetime", "valuenum"])
           .with_columns(pl.col("valuenum").cast(pl.Float64, strict=False))
           .filter(pl.col("valuenum").is_not_null())
           .join(coh.filter(pl.col("subject_id") % N_BUCKETS == b).select("subject_id").unique().lazy(),
                 on="subject_id", how="semi")
           .with_columns(to_dt("charttime").alias("ct"), to_dt("storetime").alias("st"))
           .drop(["charttime", "storetime"]).collect())
    if lab.is_empty():
        continue
    lab = (lab.with_columns((pl.col("ct") + pl.duration(minutes=GRACE_MIN)).alias("key")).sort("key")
           .join_asof(sub, on="key", by="subject_id", strategy="backward", check_sortedness=False)
           .join(lm_times, on="stay_id", how="inner")
           .with_columns(hours("ct").alias("chart_h"), hours("st").alias("store_h"),
                         hours("ed_outtime").alias("los_h"))
           .filter((pl.col("chart_h") >= -GRACE_MIN / 60) & (pl.col("chart_h") <= max(WINDOWS.values()))))
    n_post += int((lab["chart_h"] > lab["los_h"]).sum())
    lab = lab.filter(pl.col("chart_h") <= pl.col("los_h")).select(["stay_id", "itemid", "valuenum", "chart_h", "store_h",
                                                                    "los_h"])
    parts.append(lab)
    print(f"  laboratory bucket {b + 1}/{N_BUCKETS}: {lab.height:,} results", flush=True)
log(f"laboratory results with specimen taken after ED departure (not used): {n_post:,}")
labs = pl.concat(parts)
labs = labs.join(pl.DataFrame({"itemid": list(lab_map), "test": list(lab_map.values())})
                 .with_columns(pl.col("itemid").cast(labs["itemid"].dtype)), on="itemid", how="left")
log(f"laboratory results with specimen time in [-15 min, 2 h]: {len(labs):,} for {labs['stay_id'].n_unique():,} "
    f"encounters; storetime missing {labs['store_h'].is_null().sum():,}")


def lab_features(win_h, at_departure):
    """returns (features, results used that were stored after ED departure)"""
    keep = (pl.col("store_h") <= win_h) & (pl.col("chart_h") <= win_h)   # stored AND drawn by T (audit P1-C)
    if at_departure:
        keep = keep & (pl.col("store_h") <= pl.col("los_h").fill_null(float("inf")))
    avail = labs.filter(keep)
    first = (avail.sort(["chart_h", "store_h"]).group_by(["stay_id", "test"], maintain_order=True)
             .agg(pl.col("valuenum").first()))
    wide = first.pivot(on="test", index="stay_id", values="valuenum")
    for t in LAB_ITEMS:
        if t not in wide.columns:
            wide = wide.with_columns(pl.lit(None, pl.Float64).alias(t))
    # results actually used (first per test) that were stored after departure
    used = avail.sort(["chart_h", "store_h"]).group_by(["stay_id", "test"], maintain_order=True).first()
    n_post = int((used["store_h"] > used["los_h"].fill_null(float("inf"))).sum())
    n_future = int((used["chart_h"] > win_h).sum() + (used["store_h"] > win_h).sum())
    if n_future:
        raise SystemExit(f"T{win_h}: {n_future} results drawn or stored after T were used")
    return wide.select(["stay_id"] + list(LAB_ITEMS)), n_post


FEATS = [f"{v}_{f}" for v, f in VITAL_FEATURES] + list(LAB_ITEMS)
CHANGE = []


def make(defn, win, win_h, at_departure):
    """feature table for one definition/window; returns (table, clipped, post-departure rows used)"""
    base = coh.select(BASE_COLS)
    if defn == "A":
        v, nv = vital_features(None if win == "0.5h" else win_h, use_triage=True, use_charted=(win != "0.5h"),
                               at_departure=at_departure)
    else:
        v, nv = vital_features(win_h, use_triage=False, use_charted=True, at_departure=at_departure)
    df = base.join(v, on="stay_id", how="left")
    nl = 0
    if defn == "A" and win == "0.5h":
        df = df.with_columns([pl.lit(None, pl.Float64).alias(t) for t in LAB_ITEMS])
    else:
        lf, nl = lab_features(win_h, at_departure)
        df = df.join(lf, on="stay_id", how="left")
    df = df.with_columns([pl.col(t).is_not_null().cast(pl.Int8).alias(f"{t}_measured") for t in FLAGS])
    clipped = {c: int((df[c] > lim).sum()) for c, lim in CLIP.items()}
    df = df.with_columns([pl.when(pl.col(c) > lim).then(lim).otherwise(pl.col(c)).alias(c) for c, lim in CLIP.items()])
    return df, clipped, nv, nl


def build(defn, win, win_h):
    df, clipped, nv, nl = make(defn, win, win_h, CUTOFF_AT_DEPARTURE)
    if CUTOFF_AT_DEPARTURE:
        if nv or nl:
            raise SystemExit(f"{defn} {win}: post-departure information used (vitals {nv}, labs {nl})")
        old, _, ov, ol = make(defn, win, win_h, False)
        j = df.select(["stay_id"] + FEATS).join(old.select(["stay_id"] + FEATS), on="stay_id", suffix="_old")
        diff = {c: int(j.select(pl.col(c).ne_missing(pl.col(f"{c}_old")).sum()).item()) for c in FEATS}
        changed = int(j.select(pl.any_horizontal([pl.col(c).ne_missing(pl.col(f"{c}_old")) for c in FEATS]).sum()).item())
        lost_lab = int(j.select((pl.any_horizontal([pl.col(f"{t}_old").is_not_null() for t in LAB_ITEMS]) &
                                ~pl.any_horizontal([pl.col(t).is_not_null() for t in LAB_ITEMS])).sum()).item())
        r = {"definition": defn, "window": win, "N": len(df), "encounters_changed": changed,
             "encounters_lost_all_labs": lost_lab,
             "post_departure_used_before_vital_rows": ov, "post_departure_used_before_lab_results": ol,
             "post_departure_used_after_vital_rows": nv, "post_departure_used_after_lab_results": nl}
        for t in LAB_ITEMS:
            r[f"{t}_avail_before"] = round(old[t].is_not_null().mean(), 4)
            r[f"{t}_avail_after"] = round(df[t].is_not_null().mean(), 4)
        r["any_lab_before"] = round(old.select(pl.any_horizontal([pl.col(t).is_not_null() for t in LAB_ITEMS]).mean()).item(), 4)
        r["any_lab_after"] = round(df.select(pl.any_horizontal([pl.col(t).is_not_null() for t in LAB_ITEMS]).mean()).item(), 4)
        r.update({f"{c}_changed": n for c, n in diff.items()})
        CHANGE.append(r)
        log(f"  {defn} {win:>4}: encounters with any feature changed by the departure cutoff {changed:,} "
            f"({changed / len(df):.2%}); lost every laboratory result {lost_lab:,}; post-departure rows used "
            f"before: vitals {ov:,}, labs {ol:,} -> after: vitals {nv}, labs {nl}")
    df.write_parquet(WORK / f"step03_{defn}_{win}.parquet")
    any_lab = df.select(pl.any_horizontal([pl.col(t).is_not_null() for t in LAB_ITEMS]).mean()).item()
    any_vit = df.select(pl.any_horizontal([pl.col(f"{v}_{f}").is_not_null() for v, f in VITAL_FEATURES]).mean()).item()
    log(f"  {defn} {win:>4}: N {len(df):,}; vital signs {any_vit:.1%}; any laboratory result {any_lab:.1%}; "
        f"clipped {clipped}")
    row = {"definition": defn, "window": win, "N": len(df), "any_vital": round(any_vit, 4), "any_lab": round(any_lab, 4)}
    for t in LAB_ITEMS:
        row[f"{t}_available"] = round(df[t].is_not_null().mean(), 4)
        row[f"{t}_median"] = df[t].median()
    for v, f in VITAL_FEATURES:
        row[f"{v}_{f}_median"] = df[f"{v}_{f}"].median()
    bad = sum(int((df[f"{t}_measured"] != df[t].is_not_null().cast(pl.Int8)).sum()) for t in FLAGS)
    row["flag_value_mismatch"] = bad
    SUMMARY.append(row)


log("")
log("Feature tables")
for defn in ("A", "B"):
    for win, win_h in WINDOWS.items():
        build(defn, win, win_h)

summ = pl.DataFrame(SUMMARY)
summ.write_csv(OUT / "feature_summary.csv")
if CHANGE:
    ch = pl.DataFrame(CHANGE)
    ch.write_csv(OUT / "feature_cutoff_change.csv")
    log("")
    log("Departure cutoff: laboratory availability before -> after (any result)")
    for r in CHANGE:
        log(f"  {r['definition']} {r['window']:>4}: {r['any_lab_before']:.2%} -> {r['any_lab_after']:.2%}")
    log("  post-departure information used with the new rule: "
        f"{sum(r['post_departure_used_after_vital_rows'] + r['post_departure_used_after_lab_results'] for r in CHANGE)} "
        "(must be 0)")
    log("  laboratory results drawn or stored after T that were used: 0 in every window (checked; must be 0)")
log("")
log("Availability and medians (definition A)")
with pl.Config(tbl_rows=10, tbl_cols=60, tbl_width_chars=250):
    show = summ.filter(pl.col("definition") == "A").select(
        ["window", "any_lab"] + [f"{t}_available" for t in LAB_ITEMS] + ["flag_value_mismatch"])
    log(str(show))
    log(str(summ.filter(pl.col("definition") == "A").select(["window"] + [f"{t}_median" for t in LAB_ITEMS])))
    log(str(summ.filter(pl.col("definition") == "A").select(["window"] + [f"{v}_{f}_median" for v, f in VITAL_FEATURES])))
log("")
log("Leakage check: results that a specimen-time rule would have used but that were not yet available")
for win, win_h in WINDOWS.items():
    drawn = labs.filter(pl.col("chart_h") <= win_h)
    log(f"  T{win}: drawn {len(drawn):,}; stored after T {int((drawn['store_h'] > win_h).sum()):,} "
        f"({(drawn['store_h'] > win_h).mean():.1%})")
(OUT / "step03_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
print(f"\nsaved step03_A_*/step03_B_* (row-level) and {OUT} "
      f"(send step03_log.txt, feature_summary.csv, feature_cutoff_change.csv)")
