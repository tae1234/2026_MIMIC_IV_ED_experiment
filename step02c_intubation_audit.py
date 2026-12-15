"""
================================================================================
STEP 2c -- intubated before the prediction time?          step02c_intubation_audit.py

Self-contained, read-only (nothing in WORK is changed). PyCharm: press Run.

Why: in STEP 3d, encounters whose triage pain entry was 'ETT' were all ECI positive. If a patient
already had an endotracheal tube at triage (or was intubated in the ED), invasive ventilation -- an
outcome component -- existed BEFORE the prediction time. The outcome only sees ventilation that was
charted in the ICU (procedureevents), so the recorded event time is the later ICU start, and these
encounters pass the 2-h landmark.

Three independent markers of intubation, all counted in the landmark (analysis) cohort:
  a. triage pain entry suggesting an airway: 'ett', 'intub...', 'tubed', 'vent...', 'trach'
  b. chief complaint text mentioning intubation: 'intubat...', 'ett', 'tubed'
  c. a neuromuscular blocker dispensed in the ED (ed/pyxis: succinylcholine, rocuronium, vecuronium,
     cisatracurium) -- a strong sign of rapid-sequence intubation -- with its dispensing time
     relative to arrival (before T0.5 / T1 / T2, after T2)
For each: encounters, ECI rate, which outcome component came first and when (median, IQR),
ventilation within 24 h, train/test, CEDIS subgroups (test), and the overlap between markers.
Nothing is changed; the result decides whether a correction is needed.

Input   WORK/step01_cohort.parquet, WORK/step02_outcomes.parquet, pyxis (WORK parquet or MIMIC/ed csv)
Output  OUT/step02c/step02c_log.txt          aggregate only; counts 1-9 shown as "<10"
================================================================================
"""
import os
from pathlib import Path

import polars as pl

ROOT = Path(os.environ.get("STEP_ROOT", r"H:\phenotype3"))
REUSE_WORK = Path(os.environ.get("REUSE_WORK", str(ROOT / "work")))
MIMIC = ROOT / "mimic"
WORK = ROOT / "work"
OUT = ROOT / "outputs" / "step02c"
OUT.mkdir(parents=True, exist_ok=True)
PAIN_RX = r"(?:^|[^a-z])(?:ett|intub\w*|tubed|vent\w*|trach\w*)(?:$|[^a-z])"
CC_RX = r"(?:^|[^a-z])(?:intubat\w*|ett|tubed)(?:$|[^a-z])"
NMB_RX = r"succinylcholine|rocuronium|vecuronium|cisatracurium"
WINDOWS = {"0.5h": 0.5, "1h": 1.0, "2h": 2.0}
LOG = []


def log(m=""):
    print(m, flush=True)
    LOG.append(str(m))


def f(n):
    n = int(n)
    return "<10" if 0 < n < 10 else f"{n:,}"


def rate(ev, n):
    return "" if (0 < ev < 10) or n == 0 else f" ({ev / n:.1%})"


def table(name):
    pq = WORK / f"{name}.parquet"
    if pq.exists():
        return pq
    if (REUSE_WORK / f"{name}.parquet").exists():
        return REUSE_WORK / f"{name}.parquet"
    src = [p for p in (MIMIC / "ed" / f"{name}.csv.gz", MIMIC / "ed" / f"{name}.csv") if p.exists()]
    if not src:
        raise SystemExit(f"{name} not found in {WORK}, {REUSE_WORK} or {MIMIC / 'ed'}")
    print(f"converting {src[0]} -> {pq}")
    pl.scan_csv(src[0], infer_schema_length=10000).sink_parquet(pq)
    return pq


def to_dt(c):
    return pl.col(c).cast(pl.String).str.to_datetime(strict=False).cast(pl.Datetime("us"))


coh = (pl.read_parquet(WORK / "step01_cohort.parquet",
                       columns=["stay_id", "subject_id", "ed_intime", "ed_outtime", "pain", "chiefcomplaint_proc",
                                "split", "cc_system"])
       .join(pl.read_parquet(WORK / "step02_outcomes.parquet",
                             columns=["stay_id", "eci_24h", "icu_h", "vent_h", "pressor_h", "death_h", "death_24h",
                                      "first_event_h", "landmark_ok"]), on="stay_id")
       .filter(pl.col("landmark_ok") == 1))
coh = coh.with_columns(
    pl.when(pl.col("first_event_h").is_null()).then(pl.lit("none"))
    .when(pl.col("first_event_h") == pl.col("icu_h")).then(pl.lit("ICU admission"))
    .when(pl.col("first_event_h") == pl.col("vent_h")).then(pl.lit("ventilation"))
    .when(pl.col("first_event_h") == pl.col("pressor_h")).then(pl.lit("vasopressor"))
    .otherwise(pl.lit("death")).alias("first_component"))
log("STEP 2c -- intubation before the prediction time (landmark cohort)")
log(f"landmark cohort {len(coh):,}; events {coh['eci_24h'].sum():,} ({coh['eci_24h'].mean():.2%})")

# ---- markers -----------------------------------------------------------------------------
pain_lc = pl.col("pain").cast(pl.String).str.to_lowercase().str.strip_chars()
cc_lc = pl.col("chiefcomplaint_proc").cast(pl.String).str.to_lowercase()
coh = coh.with_columns(pain_lc.str.contains(PAIN_RX).fill_null(False).alias("m_pain"),
                       cc_lc.str.contains(CC_RX).fill_null(False).alias("m_cc"))

px = (pl.scan_parquet(table("pyxis")).select(["stay_id", "charttime", "name"])
      .filter(pl.col("name").cast(pl.String).str.to_lowercase().str.contains(NMB_RX))
      .with_columns(to_dt("charttime").alias("ct"))
      .join(coh.select(["stay_id", "ed_intime"]).lazy(), on="stay_id", how="inner")
      .with_columns(((pl.col("ct") - pl.col("ed_intime")).dt.total_seconds() / 3600).alias("h"))
      .group_by("stay_id").agg(pl.col("h").min().alias("nmb_h"),
                               pl.col("name").cast(pl.String).str.to_lowercase().first().alias("nmb_name"))
      .collect())
coh = coh.join(px, on="stay_id", how="left").with_columns(pl.col("nmb_h").is_not_null().alias("m_nmb"))


def describe(g, title):
    n, ev = len(g), int(g["eci_24h"].sum())
    log("")
    log(f"{title}: {f(n)} encounters; ECI {f(ev)}{rate(ev, n)}")
    if n == 0:
        return
    log(f"  train / test: {f((g['split'] == 'train').sum())} / {f((g['split'] == 'test').sum())}")
    pos = g.filter(pl.col("eci_24h") == 1)
    if len(pos):
        comp = pos.group_by("first_component").len().sort("len", descending=True)
        log("  first outcome component: " + ", ".join(f"{k} {f(v)}" for k, v in comp.iter_rows()))
        log(f"  ventilation recorded within 24 h: {f(pos['vent_h'].is_not_null().sum())}; "
            f"ICU admission within 24 h: {f(pos['icu_h'].is_not_null().sum())}")
        if len(pos) >= 10:
            q = pos["first_event_h"]
            log(f"  hours from arrival to the recorded first event: median {q.median():.1f} "
                f"(IQR {q.quantile(0.25):.1f}-{q.quantile(0.75):.1f})")
    te = g.filter(pl.col("split") == "test")
    if len(te):
        log("  test-set subgroups: " + ", ".join(
            f"{k} {f(v)}" for k, v in te.group_by("cc_system").len().sort("len", descending=True).iter_rows()))


log("")
log("a. triage pain entry suggesting an airway (entries used by >= 10 encounters)")
pe = (coh.filter(pl.col("m_pain")).with_columns(pain_lc.alias("entry"))
      .group_by("entry").agg(pl.len().alias("n"), pl.col("eci_24h").sum().alias("ev")).sort("n", descending=True))
for e, n, ev in pe.iter_rows():
    if n >= 10:
        log(f"   '{e}': {n:,} encounters, ECI {f(ev)}{rate(ev, n)}")
small = pe.filter(pl.col("n") < 10)
if len(small):
    log(f"   other entries (each < 10 encounters): {small.height} entries, {f(small['n'].sum())} encounters")
describe(coh.filter(pl.col("m_pain")), "a. airway pain entry, all")
describe(coh.filter(pl.col("m_cc")), "b. chief complaint mentioning intubation")
nmb = coh.filter(pl.col("m_nmb"))
describe(nmb, "c. neuromuscular blocker dispensed in the ED (any time)")
if len(nmb):
    log("  first dispensing time relative to arrival:")
    bins = [("up to T0.5h (incl. before arrival)", -1e9, 0.5), ("T0.5h to T1h", 0.5, 1.0),
            ("T1h to T2h", 1.0, 2.0), ("after T2h", 2.0, 1e9)]
    for lab, lo, hi in bins:
        k = nmb.filter((pl.col("nmb_h") > lo) & (pl.col("nmb_h") <= hi))
        ev = int(k["eci_24h"].sum())
        log(f"    {lab:<36} {f(len(k)):>6} encounters, ECI {f(ev)}{rate(ev, len(k))}")
    log("  drugs: " + ", ".join(f"{k} {f(v)}" for k, v in nmb.group_by("nmb_name").len().sort("len", descending=True).iter_rows()))
    for w, h in WINDOWS.items():
        k = nmb.filter(pl.col("nmb_h") <= h)
        later = k.filter(pl.col("eci_24h") == 1)
        log(f"  dispensed by T{w}: {f(len(k))}; of these ECI positive {f(len(later))}, i.e. the recorded first "
            f"event comes after a likely intubation that preceded T{w}")

log("")
log("overlap of the markers")
any_m = coh.filter(pl.col("m_pain") | pl.col("m_cc") | pl.col("m_nmb"))
log(f"  any marker {f(len(any_m))}; pain & blocker {f((coh['m_pain'] & coh['m_nmb']).sum())}; "
    f"complaint & blocker {f((coh['m_cc'] & coh['m_nmb']).sum())}; pain & complaint {f((coh['m_pain'] & coh['m_cc']).sum())}")
ev_any, ev_all = int(any_m["eci_24h"].sum()), int(coh["eci_24h"].sum())
log(f"  ECI events among encounters with any marker: {f(ev_any)} of {ev_all:,}"
    f"{'' if 0 < ev_any < 10 else f' ({ev_any / ev_all:.2%})'}")
for s in ("train", "test"):
    k = any_m.filter(pl.col("split") == s)
    log(f"    {s}: {f(len(k))} encounters, ECI {f(k['eci_24h'].sum())}")

(OUT / "step02c_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
print(f"\nsaved {OUT / 'step02c_log.txt'} (send this)")
