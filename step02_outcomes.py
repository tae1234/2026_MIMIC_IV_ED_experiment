"""
================================================================================
STEP 2 -- outcome with event times and the 2-h landmark       step02_outcomes.py

Self-contained: no other project file is imported. PyCharm: press Run.
phenotype3 version (CEDIS mapping v2). Unchanged rules; counts of 1-9 are shown as "<10" in the log.

Input
  WORK/step01_cohort.parquet (STEP 1)
  MIMIC icu/icustays, icu/procedureevents, icu/inputevents, hosp/admissions (parquet in WORK)
Output
  WORK/step02_outcomes.parquet   row-level, never share: one row per box-3 encounter
  OUT/step02/step02_log.txt      aggregate, send this file

Outcome (eci_24h): any of the following within 24 h of ED arrival (time 0 = ED intime)
  ICU admission            icustays.intime, same hospital admission (hadm_id) as the ED stay
  invasive ventilation     procedureevents itemid 225792, starttime, same hadm_id
  vasopressor              inputevents (itemids below), starttime, same hadm_id
  death                    hospital death (admissions.deathtime; dischtime if deathtime is
                           missing) of the same hadm_id, or death in the ED (disposition EXPIRED,
                           time = ED departure)
Events are linked through hadm_id. The submitted code linked ventilation and vasopressors by
subject_id only; the log compares both linkages.
first_event_h = hours from arrival to the earliest component within 24 h.
Landmark: encounters with first_event_h <= 2 are excluded from the analysis (landmark_ok = 0),
so that every observation window precedes the outcome.
Landmark, arrival intubated (revision 2026-12-07, INTUBATION_LANDMARK = True): invasive ventilation is an
outcome component but is only recorded in the ICU, so a patient who ARRIVED intubated was dated by
the later ICU record. Encounters with an endotracheal tube documented at triage (pain entry 'ett',
'intub...', 'tubed', 'vent...', 'trach'; chief complaint 'intubat...', 'ett', 'tubed') already had
the outcome component before the prediction time and are excluded by the same landmark rule
(intubated_at_arrival = 1 -> landmark_ok = 0). Only this direct documentation is used; intubation
in the ED with an uncertain start time is not inferred. The outcome definition is unchanged.
submitted_outcome = outcome of the submitted manuscript (ICU / ventilation / vasopressor within
24 h, or in-hospital death at any time), kept only for the comparison in the response letter.
Death time: the earliest valid (>= arrival) of the hospital death time and the ED death time.
Audits at the end of the log (reported only, nothing is changed): (a) what dobutamine alone
contributes; (b) whether one hospital admission (and so one event) is linked to two ED stays.
================================================================================
"""
import os
from pathlib import Path

import polars as pl

# ----------------------------------------------------------------------------- settings
ROOT = Path(os.environ.get("STEP_ROOT", r"H:\phenotype3"))
MIMIC = ROOT / "mimic"
WORK = ROOT / "work"
OUT = ROOT / "outputs" / "step02"
HORIZON_H = 24.0
LANDMARK_H = 2.0
INTUBATION_LANDMARK = True                    # exclude encounters that arrived intubated (see above)
PAIN_RX = r"(?:^|[^a-z])(?:ett|intub\w*|tubed|vent\w*|trach\w*)(?:$|[^a-z])"
CC_RX = r"(?:^|[^a-z])(?:intubat\w*|ett|tubed)(?:$|[^a-z])"
VENT_ITEMIDS = [225792]                       # invasive ventilation (non-invasive 225794 not included)
PRESSOR_ITEMIDS = {221906: "norepinephrine", 221289: "epinephrine", 221749: "phenylephrine",
                   221662: "dopamine", 222315: "vasopressin", 221653: "dobutamine"}  # as in the submission
# first revision run with the old CEDIS mapping (phenotype2, 2026-11-25; comparison only)
PREVIOUS = {"eci_24h": 13_571, "submitted_outcome": 14_410, "first_event_le_2h": 626,
            "landmark_N": 262_610, "landmark_events": 12_945}
CORE = ['GI/Abdominal', 'Cardiac', 'Neurological', 'Trauma/Injury', 'Respiratory', 'Musculoskeletal',
        'Psychiatric/MH', 'Infectious', 'Genitourinary', 'Substance/Tox', 'Dermatological',
        'Endocrine/Metabolic', 'Hematology/Oncology']
# ----------------------------------------------------------------------------------------

OUT.mkdir(parents=True, exist_ok=True)
LOG = []


def log(m=""):
    print(m, flush=True)
    LOG.append(str(m))


def f(n):
    """count for the log: 1-9 -> '<10'"""
    n = int(n)
    return "<10" if 0 < n < 10 else f"{n:,}"


def table(name):
    pq = WORK / f"{name}.parquet"
    if not pq.exists():
        src = [p for m in ("ed", "hosp", "icu") for p in (MIMIC / m / f"{name}.csv.gz", MIMIC / m / f"{name}.csv")
               if p.exists()]
        if not src:
            raise SystemExit(f"{name}.csv(.gz) not found under {MIMIC}")
        print(f"converting {src[0]} -> {pq}")
        pl.scan_csv(src[0], infer_schema_length=10000, null_values=["", "NA", "NaN"]).sink_parquet(pq)
    return pq


def to_dt(c):
    return pl.col(c).cast(pl.String).str.to_datetime(strict=False).cast(pl.Datetime("us"))


def hours(c):
    return (pl.col(c) - pl.col("ed_intime")).dt.total_seconds() / 3600


def cmp(label, n, key):
    p = PREVIOUS.get(key)
    log(f"  {label:<58} {n:>8,}" + ("" if p is None else f"   previous {p:,} ({n - p:+,})"))


log("STEP 2 -- outcome with event times")
coh = pl.read_parquet(WORK / "step01_cohort.parquet",
                      columns=["subject_id", "hadm_id", "stay_id", "ed_intime", "ed_outtime", "disposition", "split",
                               "cc_system", "pain", "chiefcomplaint_proc"])
N = len(coh)
log(f"box-3 encounters: {N:,}; with a hospital admission (hadm_id): {coh['hadm_id'].is_not_null().sum():,}")

icu = (pl.scan_parquet(table("icustays")).select(["subject_id", "hadm_id", pl.col("stay_id").alias("icu_stay_id"),
                                                  to_dt("intime").alias("t")]).collect())
vent = (pl.scan_parquet(table("procedureevents"))
        .filter(pl.col("itemid").cast(pl.Int64, strict=False).is_in(VENT_ITEMIDS))
        .select(["subject_id", "hadm_id", to_dt("starttime").alias("t")]).collect())
press = (pl.scan_parquet(table("inputevents"))
         .with_columns(pl.col("itemid").cast(pl.Int64, strict=False))
         .filter(pl.col("itemid").is_in(list(PRESSOR_ITEMIDS)))
         .select(["subject_id", "hadm_id", "itemid", to_dt("starttime").alias("t")]).collect())
adm = (pl.read_parquet(table("admissions"), columns=["hadm_id", "hospital_expire_flag", "deathtime", "dischtime"])
       .with_columns(to_dt("deathtime"), to_dt("dischtime"),
                     pl.col("hospital_expire_flag").cast(pl.Int64, strict=False)))


def first_event(ev, key, name):
    """earliest event time (h from arrival) in [0, 24] h, linked by `key`; plus events before arrival."""
    j = (coh.select(["stay_id", key, "ed_intime"]).filter(pl.col(key).is_not_null())
         .join(ev.select([key, "t"]), on=key, how="inner").with_columns(hours("t").alias("h")))
    within = j.filter((pl.col("h") >= 0) & (pl.col("h") <= HORIZON_H)).group_by("stay_id").agg(
        pl.col("h").min().alias(f"{name}_h"))
    before = j.filter((pl.col("h") < 0) & (pl.col("h") >= -HORIZON_H))["stay_id"].n_unique()
    return within, before


d = coh
log("")
log("Components within 24 h (linked by hadm_id)")
for ev, name in [(icu, "icu"), (vent, "vent"), (press, "pressor")]:
    w, before = first_event(ev, "hadm_id", name)
    d = d.join(w, on="stay_id", how="left")
    log(f"  {name:<8} {w.height:>8,} encounters   (event in the 24 h before arrival, not counted: {f(before)})")

# linkage check: subject_id-only linkage (submitted code) vs hadm_id linkage
log("")
log("Linkage check: ventilation / vasopressor linked by subject_id only (submitted code)")
for ev, name in [(vent, "vent"), (press, "pressor")]:
    ws, _ = first_event(ev, "subject_id", f"{name}_subj")
    both = ws.join(d.select(["stay_id", f"{name}_h"]), on="stay_id", how="left")
    only_subj = both.filter(pl.col(f"{name}_h").is_null()).height
    log(f"  {name:<8} subject_id linkage {ws.height:,}; hadm_id linkage {d[f'{name}_h'].is_not_null().sum():,}; "
        f"found only by subject_id {f(only_subj)}")
log("  vasopressor encounters by drug (first 24 h, hadm_id linkage):")
pj = (coh.select(["stay_id", "hadm_id", "ed_intime"]).filter(pl.col("hadm_id").is_not_null())
      .join(press, on="hadm_id").with_columns(hours("t").alias("h"))
      .filter((pl.col("h") >= 0) & (pl.col("h") <= HORIZON_H)))
for iid, n in pj.group_by("itemid").agg(pl.col("stay_id").n_unique()).sort("stay_id", descending=True).iter_rows():
    log(f"    {PRESSOR_ITEMIDS[iid]:<15} {f(n):>7}")
only_dob = pj.group_by("stay_id").agg((pl.col("itemid") == 221653).all().alias("x")).filter(pl.col("x")).height
log(f"    encounters whose only vasopressor was dobutamine (an inotrope): {f(only_dob)}")

# deaths
d = (d.join(adm, on="hadm_id", how="left")
     .with_columns((pl.col("hospital_expire_flag") == 1).fill_null(False).alias("death_hosp"),
                   (pl.col("disposition").cast(pl.String).str.to_uppercase() == "EXPIRED").fill_null(False)
                   .alias("ed_death"))
     # earliest valid (>= arrival) of the hospital death time and the ED death time (revision 2026-12-07;
     # previously the hospital time was preferred when both were recorded, < 10 encounters)
     .with_columns(pl.when(pl.col("death_hosp")).then(hours("deathtime").fill_null(hours("dischtime")))
                   .alias("_h_hosp"),
                   pl.when(pl.col("ed_death")).then(hours("ed_outtime")).alias("_h_ed"))
     .with_columns(pl.coalesce(pl.min_horizontal([pl.when(pl.col(c) >= 0).then(pl.col(c)) for c in ("_h_hosp", "_h_ed")]),
                               pl.min_horizontal(["_h_hosp", "_h_ed"])).alias("death_h"))
     .drop(["_h_hosp", "_h_ed"]))
log("")
log(f"Deaths: in hospital {f(d['death_hosp'].sum())} (deathtime missing, dischtime used: "
    f"{f((d['death_hosp'] & d['deathtime'].is_null()).sum())}); in the ED {f(d['ed_death'].sum())} "
    f"(of which also an in-hospital death {f((d['ed_death'] & d['death_hosp']).sum())})")
log(f"  death within 24 h {f(((d['death_h'] >= 0) & (d['death_h'] <= HORIZON_H)).sum())}; after 24 h {f((d['death_h'] > HORIZON_H).sum())}; "
    f"death time before arrival {f((d['death_h'] < 0).sum())}")

d = d.with_columns(
    pl.col("icu_h").is_not_null().cast(pl.Int8).alias("icu_24h"),
    pl.col("vent_h").is_not_null().cast(pl.Int8).alias("vent_24h"),
    pl.col("pressor_h").is_not_null().cast(pl.Int8).alias("pressor_24h"),
    ((pl.col("death_h") >= 0) & (pl.col("death_h") <= HORIZON_H)).fill_null(False).cast(pl.Int8).alias("death_24h"),
).with_columns(
    pl.max_horizontal(["icu_24h", "vent_24h", "pressor_24h", "death_24h"]).alias("eci_24h"),
    pl.min_horizontal([pl.col("icu_h"), pl.col("vent_h"), pl.col("pressor_h"),
                       pl.when(pl.col("death_24h") == 1).then(pl.col("death_h"))]).alias("first_event_h"),
    pl.max_horizontal(["icu_24h", "vent_24h", "pressor_24h", pl.col("death_hosp").cast(pl.Int8)])
    .alias("submitted_outcome"),
).with_columns(
    (pl.col("first_event_h").is_null() | (pl.col("first_event_h") > LANDMARK_H)).cast(pl.Int8).alias("landmark_ok"))

# arrived intubated: endotracheal tube documented at triage (direct documentation only)
d = (d.join(coh.select(["stay_id", "pain", "chiefcomplaint_proc"]), on="stay_id", how="left")
     .with_columns(
         (pl.col("pain").cast(pl.String).str.to_lowercase().str.strip_chars().str.contains(PAIN_RX).fill_null(False) |
          pl.col("chiefcomplaint_proc").cast(pl.String).str.to_lowercase().str.contains(CC_RX).fill_null(False))
         .cast(pl.Int8).alias("intubated_at_arrival"))
     .drop(["pain", "chiefcomplaint_proc"]))
only_intub = d.filter((pl.col("landmark_ok") == 1) & (pl.col("intubated_at_arrival") == 1))
landmark_before = int((d["landmark_ok"] == 1).sum()), int(d.filter(pl.col("landmark_ok") == 1)["eci_24h"].sum())
if INTUBATION_LANDMARK:
    d = d.with_columns(pl.when(pl.col("intubated_at_arrival") == 1).then(0).otherwise(pl.col("landmark_ok"))
                       .cast(pl.Int8).alias("landmark_ok"))

log("")
log("Outcome")
cmp("eci_24h (all box-3 encounters)", int(d["eci_24h"].sum()), "eci_24h")
for c in ["icu_24h", "vent_24h", "pressor_24h", "death_24h"]:
    log(f"    {c:<14} {f(d[c].sum()):>8}")
log(f"    vent or vasopressor without ICU admission within 24 h: "
    f"{f(((d['vent_24h'] + d['pressor_24h'] > 0) & (d['icu_24h'] == 0)).sum())}")
cmp("submitted outcome (in-hospital death at any time)", int(d["submitted_outcome"].sum()), "submitted_outcome")
log(f"    positive only in the submitted outcome (death after 24 h, no other event): "
    f"{f(((d['submitted_outcome'] == 1) & (d['eci_24h'] == 0)).sum())}")
log(f"    positive only in eci_24h (ED death without in-hospital death): "
    f"{f(((d['eci_24h'] == 1) & (d['submitted_outcome'] == 0)).sum())}")
for h in (0.5, 1.0, 2.0):
    n = int((d["first_event_h"] <= h).sum())
    if h == 2.0:
        cmp(f"first event at or before {h:g} h", n, "first_event_le_2h")
    else:
        log(f"  first event at or before {h:g} h{'':<36} {f(n):>8}")

lm = d.filter(pl.col("landmark_ok") == 1)
log("")
log(f"Arrived intubated (tube documented at triage; INTUBATION_LANDMARK = {INTUBATION_LANDMARK})")
log(f"  box-3 encounters: {f(d['intubated_at_arrival'].sum())}")
log(f"  of these, not already excluded by an event <= 2 h: {f(len(only_intub))} encounters, "
    f"ECI {f(only_intub['eci_24h'].sum())}; train / test {f((only_intub['split'] == 'train').sum())} / "
    f"{f((only_intub['split'] == 'test').sum())}")
log(f"  landmark cohort without this rule: {landmark_before[0]:,} encounters, {landmark_before[1]:,} events")
log("")
log("Landmark cohort (no event within 2 h" + (", not intubated on arrival)" if INTUBATION_LANDMARK else ")"))
cmp("encounters", len(lm), "landmark_N")
cmp("events (eci_24h)", int(lm["eci_24h"].sum()), "landmark_events")
for s in ("train", "test"):
    sub = lm.filter(pl.col("split") == s)
    log(f"  {s:<5} {len(sub):>8,} encounters, {int(sub['eci_24h'].sum()):>6,} events ({sub['eci_24h'].mean():.2%})")

log("")
log(f"{'subgroup (landmark cohort)':<26}{'train N':>9}{'events':>8}{'test N':>8}{'events':>8}{'rate':>7}")
for c in CORE:
    tr = lm.filter((pl.col("cc_system") == c) & (pl.col("split") == "train"))
    te = lm.filter((pl.col("cc_system") == c) & (pl.col("split") == "test"))
    log(f"{c:<26}{len(tr):>9,}{f(tr['eci_24h'].sum()):>8}{len(te):>8,}{f(te['eci_24h'].sum()):>8}"
        f"{(lm.filter(pl.col('cc_system') == c)['eci_24h'].mean() or 0):>7.1%}")
log("  (test-set event counts are for review only; published tables use complementary suppression)")

# ----------------------------------------------------------------------------- audits (no definition changes)
# (a) dobutamine (an inotrope) is in the vasopressor list as in the submission. Does it change anything?
nd = (pj.filter(pl.col("itemid") != 221653).group_by("stay_id").agg(pl.col("h").min().alias("pressor_nodob_h")))
a = (d.join(nd, on="stay_id", how="left")
     .with_columns(pl.min_horizontal([pl.col("icu_h"), pl.col("vent_h"), pl.col("pressor_nodob_h"),
                                      pl.when(pl.col("death_24h") == 1).then(pl.col("death_h"))]).alias("fe_nodob"))
     .with_columns(((pl.col("fe_nodob").is_null() | (pl.col("fe_nodob") > LANDMARK_H)) &
                    ~((pl.col("intubated_at_arrival") == 1) & INTUBATION_LANDMARK)).cast(pl.Int8).alias("lm_nodob")))
earlier = a.filter(pl.col("fe_nodob").is_null() | (pl.col("first_event_h") < pl.col("fe_nodob")))
log("")
log("Audit (a): dobutamine (reported only; the outcome definition is not changed)")
log(f"  encounters with eci_24h = 1 only because of dobutamine:          {f(a.filter((pl.col('eci_24h') == 1) & pl.col('fe_nodob').is_null()).height)}")
log(f"  encounters whose first event time is set by dobutamine:          {f(earlier.filter(pl.col('eci_24h') == 1).height)}")
log(f"  landmark status changed by dobutamine (excluded <-> kept):        {f((a['landmark_ok'] != a['lm_nodob']).sum())}")

# (b) can one event be attributed to two ED encounters?
# Events are linked by hadm_id, so this happens only if two ED stays carry the same hadm_id.
log("")
log("Audit (b): repeat ED visits")
dup = (d.filter(pl.col("hadm_id").is_not_null()).group_by("hadm_id")
       .agg(pl.len().alias("n_stays"), pl.col("eci_24h").sum().alias("n_pos"),
            pl.col("ed_intime").min().alias("t0"), pl.col("ed_intime").max().alias("t1")))
dup2 = dup.filter(pl.col("n_stays") > 1)
log(f"  hospital admissions (hadm_id) linked to more than one ED stay:   {f(dup2.height)}")
log(f"    ... and with eci_24h = 1 on more than one of those ED stays:   {f(dup2.filter(pl.col('n_pos') > 1).height)}")
log(f"    ED stays involved (all / eci_24h = 1):                         "
    f"{f(dup2['n_stays'].sum())} / {f(dup2['n_pos'].sum())}")
lm_dup = (d.filter(pl.col("hadm_id").is_in(dup2.filter(pl.col("n_pos") > 1)["hadm_id"].implode()) &
                   (pl.col("landmark_ok") == 1) & (pl.col("eci_24h") == 1)))
log(f"    eci_24h = 1 ED stays from such admissions in the landmark cohort: {f(lm_dup.height)}")
rep = (d.filter(pl.col("eci_24h") == 1).sort(["subject_id", "ed_intime"])
       .with_columns((pl.col("ed_intime").diff().over("subject_id").dt.total_seconds() / 3600).alias("gap_h")))
log(f"  eci_24h = 1 ED stays that arrived < 24 h after an earlier eci_24h = 1 ED stay of the same patient: "
    f"{f((rep['gap_h'] < 24).sum())}")
log("    (arrival-time gap only; this is not evidence of a shared event -- see the hadm_id check above)")

(d.select(["stay_id", "subject_id", "split", "icu_24h", "vent_24h", "pressor_24h", "death_24h", "eci_24h",
           "icu_h", "vent_h", "pressor_h", "death_h", "first_event_h", "landmark_ok", "death_hosp", "ed_death",
           "submitted_outcome", "intubated_at_arrival"])
 .write_parquet(WORK / "step02_outcomes.parquet"))
(OUT / "step02_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
print(f"\nsaved {WORK / 'step02_outcomes.parquet'} (row-level) and {OUT / 'step02_log.txt'} (send this)")
