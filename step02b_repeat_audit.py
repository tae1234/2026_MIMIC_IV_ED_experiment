"""
================================================================================
STEP 2b -- can one event be counted for two ED visits?      step02b_repeat_audit.py

Self-contained, read-only (nothing in WORK is changed). PyCharm: press Run after STEP 2.

Why: events (ICU admission, ventilation, vasopressor, death) are linked to an ED visit through
hadm_id. If two ED visits carry the same hadm_id, an event can lie within 24 h of BOTH arrivals and
then counts for both. Each visit's own window (arrival to +24 h) is respected, so this is not a
violation of the definition, but the earlier visit then carries an event that happened only
after the patient had come back to the ED.

What is counted (per ED visit with eci_24h = 1 in an admission with more than one ED visit):
  next ED arrival  the next ED visit of the same admission (ALL ED visits in edstays, also those
                   outside the analysis cohort)
  own event        first event before the next ED arrival -> the event belongs to this visit
  shared event     first event at or after the next ED arrival -> the earlier visit is positive only
                   because of something that happened after the patient's next ED arrival
                   (first_event_h is the EARLIEST event, so there is no earlier event of its own)
  overlapping      next ED arrival before this visit's ED departure (two open ED visits at once)
"Effect if re-attributed" = what would change if a shared event counted only for the later visit.
This is reported only; the outcome definition is not changed.

Input   WORK/step01_cohort.parquet, WORK/step02_outcomes.parquet, edstays (parquet in WORK)
Output  OUT/step02b/step02b_log.txt     aggregate only; counts 1-9 shown as "<10"
================================================================================
"""
import os
from pathlib import Path

import polars as pl

# ----------------------------------------------------------------------------- settings
ROOT = Path(os.environ.get("STEP_ROOT", r"H:\phenotype3"))
MIMIC = ROOT / "mimic"
WORK = ROOT / "work"
OUT = ROOT / "outputs" / "step02b"
# ----------------------------------------------------------------------------------------

OUT.mkdir(parents=True, exist_ok=True)
LOG = []


def log(m=""):
    print(m, flush=True)
    LOG.append(str(m))


def f(n):
    n = int(n)
    return "<10" if 0 < n < 10 else f"{n:,}"


def table(name):
    pq = WORK / f"{name}.parquet"
    if not pq.exists():
        src = [p for p in (MIMIC / "ed" / f"{name}.csv.gz", MIMIC / "ed" / f"{name}.csv") if p.exists()]
        if not src:
            raise SystemExit(f"{name} not found in {WORK} or {MIMIC / 'ed'}")
        pl.scan_csv(src[0], infer_schema_length=10000).sink_parquet(pq)
    return pq


def pct(n, d):
    """share for the log; hidden when the count is 1-9 (it would reveal the count)"""
    return "" if 0 < n < 10 else f" ({n / max(d, 1):.2%})"


def to_dt(c):
    return pl.col(c).cast(pl.String).str.to_datetime(strict=False).cast(pl.Datetime("us"))


log("STEP 2b -- one event counted for two ED visits?")
coh = pl.read_parquet(WORK / "step01_cohort.parquet",
                      columns=["stay_id", "hadm_id", "ed_intime", "ed_outtime", "cc_system"])
out = pl.read_parquet(WORK / "step02_outcomes.parquet",
                      columns=["stay_id", "split", "eci_24h", "first_event_h", "landmark_ok"])
d = coh.join(out, on="stay_id", how="inner")
assert d.height == coh.height == out.height, "STEP 1 and STEP 2 outputs do not match"

# all ED visits (edstays), ordered within each hospital admission
ed = (pl.read_parquet(table("edstays"), columns=["hadm_id", "stay_id", "intime", "outtime"])
      .filter(pl.col("hadm_id").is_not_null())
      .with_columns(to_dt("intime"), to_dt("outtime"))
      .sort(["hadm_id", "intime", "stay_id"])
      .with_columns(pl.len().over("hadm_id").alias("n_ed"),
                    pl.col("intime").shift(-1).over("hadm_id").alias("next_in"))
      .select(["hadm_id", "stay_id", "n_ed", "next_in"]))
log(f"hospital admissions with more than one ED visit (all of edstays): "
    f"{f(ed.filter(pl.col('n_ed') > 1)['hadm_id'].n_unique())}")

a = (d.join(ed.drop("hadm_id"), on="stay_id", how="left")
     .filter(pl.col("n_ed") > 1)
     .with_columns((pl.col("ed_intime") + pl.duration(microseconds=(pl.col("first_event_h") * 3.6e9).round()
                                                       .cast(pl.Int64))).alias("t_event")))
log(f"analysis-cohort ED visits in such admissions: {f(a.height)} "
    f"(admissions {f(a['hadm_id'].n_unique())}); with eci_24h = 1: {f((a['eci_24h'] == 1).sum())}")

pos = a.filter(pl.col("eci_24h") == 1)
has_next = pos.filter(pl.col("next_in").is_not_null())
log("")
log("ED visits with eci_24h = 1 in an admission with more than one ED visit")
log(f"  last ED visit of the admission (no later ED arrival; nothing to share): "
    f"{f(pos.height - has_next.height)}")
log(f"  with a later ED arrival in the same admission:                       {f(has_next.height)}")
own = has_next.filter(pl.col("t_event") < pl.col("next_in"))
shared = has_next.filter(pl.col("t_event") >= pl.col("next_in"))
log(f"    first event BEFORE the next ED arrival (own event):                 {f(own.height)}")
log(f"    first event AT/AFTER the next ED arrival (shared with a later visit): {f(shared.height)}")
ovl = shared.filter(pl.col("next_in") < pl.col("ed_outtime"))
log(f"      of which the next ED visit began before this visit's departure "
    f"(overlapping visits): {f(ovl.height)}")
log(f"      of which this visit had left the ED before the next arrival:      {f(shared.height - ovl.height)}")
if shared.height >= 10:
    gap = ((shared["next_in"] - shared["ed_intime"]).dt.total_seconds() / 3600)
    lag = ((shared["t_event"] - shared["next_in"]).dt.total_seconds() / 3600)
    log(f"      hours from this arrival to the next arrival: median {gap.median():.1f} "
        f"(IQR {gap.quantile(0.25):.1f}-{gap.quantile(0.75):.1f})")
    log(f"      hours from the next arrival to the event:     median {lag.median():.1f} "
        f"(IQR {lag.quantile(0.25):.1f}-{lag.quantile(0.75):.1f})")

log("")
log("Effect if a shared event counted only for the later visit (NOT applied)")
lm = shared.filter(pl.col("landmark_ok") == 1)
all_lm = d.filter(pl.col("landmark_ok") == 1)
log(f"  encounters that would change from eci_24h = 1 to 0, all box-3:        {f(shared.height)}")
log(f"  ... in the landmark (analysis) cohort:                                {f(lm.height)} "
    f"of {all_lm['eci_24h'].sum():,} events{pct(lm.height, all_lm['eci_24h'].sum())}")
for s in ("train", "test"):
    n_s = lm.filter(pl.col("split") == s).height
    ev = all_lm.filter(pl.col("split") == s)["eci_24h"].sum()
    log(f"    {s:<5} {f(n_s):>6} of {ev:,} events{pct(n_s, ev)}")
log("  test-set subgroups affected: " + (", ".join(
    f"{k} {f(v)}" for k, v in lm.filter(pl.col("split") == "test").group_by("cc_system").len()
    .sort("len", descending=True).iter_rows()) or "none"))

(OUT / "step02b_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
print(f"\nsaved {OUT / 'step02b_log.txt'} (send this)")
