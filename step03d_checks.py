"""
================================================================================
STEP 3d -- pain entries that are not a 0-10 score; ED stays of 0 minutes   step03d_checks.py

Self-contained, read-only (nothing in WORK is changed). PyCharm: press Run after STEP 3.

1. pain_unscored = 1 (the triage pain entry is not a 0-10 score and not a range such as '6-7'):
   the raw entries grouped as
     numeric, out of range   by value (e.g. 13, 20, 100)
     text                    lower-cased, by entry (e.g. 'unable', 'uta', 'critical')
     empty                   no entry
   with the number of encounters and the ECI rate of each. Entries used by fewer than 10 encounters
   are pooled ("other ..."), so no rare free text is printed.
2. ED departure at or before arrival: exact zero vs negative length of stay, outcome, split, and
   whether any laboratory result is left for them under the departure cutoff.
Input   WORK/step01_cohort.parquet, WORK/step02_outcomes.parquet, WORK/step03_A_2h.parquet
Output  OUT/step03d/step03d_log.txt, pain_unscored_values.csv     aggregate only
================================================================================
"""
import os
from pathlib import Path

import polars as pl

ROOT = Path(os.environ.get("STEP_ROOT", r"H:\phenotype3"))
WORK = ROOT / "work"
OUT = ROOT / "outputs" / "step03d"
OUT.mkdir(parents=True, exist_ok=True)
MIN_SHOW = 10
LOG = []


def log(m=""):
    print(m, flush=True)
    LOG.append(str(m))


def f(n):
    n = int(n)
    return "<10" if 0 < n < 10 else f"{n:,}"


coh = (pl.read_parquet(WORK / "step01_cohort.parquet",
                       columns=["stay_id", "pain", "ed_intime", "ed_outtime", "split"])
       .join(pl.read_parquet(WORK / "step02_outcomes.parquet", columns=["stay_id", "eci_24h", "landmark_ok"]),
             on="stay_id")
       .filter(pl.col("landmark_ok") == 1)
       .join(pl.read_parquet(WORK / "step03_A_2h.parquet", columns=["stay_id", "pain_unscored", "triage_pain"]),
             on="stay_id", how="inner"))
log("STEP 3d -- checks before STEP 4")
log(f"landmark cohort {len(coh):,}; ECI rate {coh['eci_24h'].mean():.2%}")

# ---- 1. pain entries --------------------------------------------------------------------
u = coh.filter(pl.col("pain_unscored") == 1)
raw = pl.col("pain").cast(pl.String).str.strip_chars()
u = u.with_columns(raw.alias("raw"), raw.cast(pl.Float64, strict=False).alias("num"))
u = u.with_columns(
    pl.when(pl.col("raw").is_null() | (pl.col("raw") == "")).then(pl.lit("empty"))
    .when(pl.col("num").is_not_null()).then(pl.lit("numeric, out of range"))
    .otherwise(pl.lit("text")).alias("kind"),
    pl.when(pl.col("raw").is_null() | (pl.col("raw") == "")).then(pl.lit("(empty)"))
    .when(pl.col("num").is_not_null())
    .then(pl.col("num").map_elements(lambda x: f"{x:g}", return_dtype=pl.String))
    .otherwise(pl.col("raw").str.to_lowercase()).alias("value"))
log("")
log(f"1. pain_unscored = 1: {len(u):,} encounters, ECI rate {u['eci_24h'].mean():.2%} "
    f"(scored 0-10: {coh.filter(pl.col('pain_unscored') == 0)['eci_24h'].mean():.2%})")
kinds = u.group_by("kind").agg(pl.len().alias("n"), pl.col("eci_24h").mean().alias("rate")).sort("n", descending=True)
for k, n, r in kinds.iter_rows():
    log(f"   {k:<24} {n:>8,}   ECI {r:.2%}")

vals = (u.group_by(["kind", "value"]).agg(pl.len().alias("n"), pl.col("eci_24h").sum().alias("events"))
        .with_columns(pl.when(pl.col("n") >= MIN_SHOW).then(pl.col("value"))
                      .otherwise(pl.lit("other (each < 10 encounters)")).alias("value"))
        .group_by(["kind", "value"]).agg(pl.col("n").sum(), pl.col("events").sum(), pl.len().alias("n_entries"))
        .with_columns((pl.col("events") / pl.col("n")).alias("eci_rate"))
        .sort(["kind", "n"], descending=[False, True]))
log("")
log("   entries (each shown entry used by >= 10 encounters; events < 10 shown as '<10')")
for kind in ("numeric, out of range", "text", "empty"):
    part = vals.filter(pl.col("kind") == kind)
    if part.is_empty():
        continue
    log(f"   {kind}")
    for _, v, n, ev, ne, rt in part.head(25).iter_rows():
        extra = f" [{ne:,} distinct entries]" if v.startswith("other") else ""
        rate = f"{rt:.1%}" if not (0 < ev < 10) else "-"
        log(f"     {v[:40]:<42} {n:>7,}  events {f(ev):>6}  ECI {rate}{extra}")
    if part.height > 25:
        rest = part.slice(25)
        log(f"     ... {rest.height} more entries, {int(rest['n'].sum()):,} encounters")
vals.with_columns(pl.when((pl.col("events") > 0) & (pl.col("events") < 10)).then(None)
                  .otherwise(pl.col("events")).alias("events"),
                  pl.when((pl.col("events") > 0) & (pl.col("events") < 10)).then(None)
                  .otherwise(pl.col("eci_rate")).alias("eci_rate")
                  ).write_csv(OUT / "pain_unscored_values.csv")

# ---- 2. ED departure at or before arrival -----------------------------------------------
los_min = (pl.col("ed_outtime") - pl.col("ed_intime")).dt.total_seconds() / 60
z = coh.with_columns(los_min.alias("los_min")).filter(pl.col("los_min") <= 0)
log("")
log(f"2. ED departure at or before arrival: {f(len(z))}")
log(f"   length of stay exactly 0 min: {f((z['los_min'] == 0).sum())}; negative: {f((z['los_min'] < 0).sum())}")
if (z["los_min"] < 0).any():
    neg = z.filter(pl.col("los_min") < 0)["los_min"]
    log(f"   negative stays: minimum {neg.min():.0f} min, maximum {neg.max():.0f} min")
log(f"   train / test: {f((z['split'] == 'train').sum())} / {f((z['split'] == 'test').sum())}; "
    f"ECI events {f(z['eci_24h'].sum())}")
log("   under the departure cutoff their features are triage information plus anything recorded from 15 min "
    "before arrival to departure")
x = pl.read_parquet(WORK / "step03_A_2h.parquet").join(z.select("stay_id"), on="stay_id")
labs = ["wbc", "hb", "plt", "cr", "na", "k", "hco3", "lactate", "glucose"]
if len(x):
    log(f"   check (definition A, T2): any laboratory result {f(x.select(pl.any_horizontal([pl.col(t).is_not_null() for t in labs]).sum()).item())}")

(OUT / "step03d_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
print(f"\nsaved {OUT} (send step03d_log.txt and pain_unscored_values.csv)")
