"""
================================================================================
STEP 3c -- information recorded after ED departure              step03c_checks.py

Self-contained, read-only. PyCharm: press Run after STEP 3 (can run while STEP 4 runs).
phenotype3 version: H:\\phenotype3; labevents/vitalsign parquet are read from H:\\phenotype2\\work
if they are not in H:\\phenotype3\\work (as in STEP 3). Counts of 1-9 are shown as "<10".

STEP 3 uses a laboratory result at time T if the specimen was taken before ED departure and the
result was stored by T. This counts how many of the results actually used were STORED after ED
departure (specimen in the ED, result after the patient had left), and how many charted vital signs
used were recorded after ED departure, for each window. It also counts encounters that left the ED
before T (their prediction at T is made after departure).
Output (aggregate only): OUT/step03c/step03c_log.txt
================================================================================
"""
import os
from pathlib import Path

import polars as pl

ROOT = Path(os.environ.get("STEP_ROOT", r"H:\phenotype3"))
WORK = ROOT / "work"
REUSE_WORK = Path(os.environ.get("REUSE_WORK", str(ROOT / "work")))   # large tables converted in the previous run (same MIMIC-IV files)
OUT = ROOT / "outputs" / "step03c"
OUT.mkdir(parents=True, exist_ok=True)
WINDOWS = {"0.5h": 0.5, "1h": 1.0, "2h": 2.0}
GRACE_MIN = 15
N_BUCKETS = 20
TEST = {51301: "wbc", 51222: "hb", 50811: "hb", 51265: "plt", 50912: "cr", 52024: "cr", 50983: "na",
        50824: "na", 50971: "k", 50822: "k", 50882: "hco3", 50803: "hco3", 50813: "lactate", 50931: "glucose",
        50809: "glucose"}
LOG = []


def log(m=""):
    print(m, flush=True)
    LOG.append(str(m))


def big(name):
    """WORK/<name>.parquet, or the copy converted in the previous run (as in STEP 3)"""
    p = WORK / f"{name}.parquet"
    if not p.exists() and (REUSE_WORK / f"{name}.parquet").exists():
        return REUSE_WORK / f"{name}.parquet"
    return p


def f(n):
    n = int(n)
    return "<10" if 0 < n < 10 else f"{n:,}"


def to_dt(c):
    return pl.col(c).cast(pl.String).str.to_datetime(strict=False).cast(pl.Datetime("us"))


def hours(c):
    return (pl.col(c) - pl.col("ed_intime")).dt.total_seconds() / 3600


def pct(a, b):
    if 0 < a < 10:
        return f"<10 / {b:,}"
    return f"{a:,} / {b:,} ({a / b:.2%})" if b else f"{a:,} / 0"


log("STEP 3c -- information recorded after ED departure")
coh = (pl.read_parquet(WORK / "step01_cohort.parquet", columns=["subject_id", "stay_id", "ed_intime", "ed_outtime"])
       .join(pl.read_parquet(WORK / "step02_outcomes.parquet", columns=["stay_id", "landmark_ok", "eci_24h"]), on="stay_id")
       .filter(pl.col("landmark_ok") == 1).with_columns(hours("ed_outtime").alias("los_h")))
log(f"landmark cohort {len(coh):,}")
for w, h in WINDOWS.items():
    left = coh.filter(pl.col("los_h") < h)
    log(f"  left the ED before T{w}: {pct(len(left), len(coh))}; ECI among them {left['eci_24h'].mean() if len(left) else 0:.2%}")

# vital signs ------------------------------------------------------------------------------
vs = (pl.scan_parquet(big("vitalsign")).select(["stay_id", "charttime"])
      .with_columns(to_dt("charttime").alias("ct"))
      .join(coh.select(["stay_id", "ed_intime", "los_h"]).lazy(), on="stay_id", how="inner")
      .with_columns(hours("ct").alias("h")).collect())
log("")
log("charted vital signs (vitalsign table) recorded after ED departure")
for w, h in WINDOWS.items():
    used = vs.filter(pl.col("h").is_between(-GRACE_MIN / 60, h))
    post = used.filter(pl.col("h") > pl.col("los_h"))
    log(f"  T{w}: {pct(len(post), len(used))} rows; encounters {f(post['stay_id'].n_unique())}")

# laboratory -------------------------------------------------------------------------------
all_stays = (pl.read_parquet(big("edstays"), columns=["subject_id", "stay_id", "intime"])
             .with_columns(to_dt("intime").alias("key")).drop("intime").sort("key"))
lm = coh.select(["stay_id", "ed_intime", "los_h"])
parts = []
for b in range(N_BUCKETS):
    lab = (pl.scan_parquet(big("labevents"))
           .filter((pl.col("subject_id") % N_BUCKETS == b) & pl.col("itemid").is_in(list(TEST)))
           .select(["subject_id", "itemid", "charttime", "storetime", "valuenum"])
           .filter(pl.col("valuenum").cast(pl.Float64, strict=False).is_not_null())
           .join(coh.filter(pl.col("subject_id") % N_BUCKETS == b).select("subject_id").unique().lazy(),
                 on="subject_id", how="semi")
           .with_columns(to_dt("charttime").alias("ct"), to_dt("storetime").alias("st"))
           .drop(["charttime", "storetime"]).collect())
    if lab.is_empty():
        continue
    lab = (lab.with_columns((pl.col("ct") + pl.duration(minutes=GRACE_MIN)).alias("key")).sort("key")
           .join_asof(all_stays.filter(pl.col("subject_id") % N_BUCKETS == b), on="key", by="subject_id",
                      strategy="backward", check_sortedness=False)
           .join(lm, on="stay_id", how="inner")
           .with_columns(hours("ct").alias("chart_h"), hours("st").alias("store_h"))
           .filter(pl.col("chart_h").is_between(-GRACE_MIN / 60, 2.0) & (pl.col("chart_h") <= pl.col("los_h")))
           .select(["stay_id", "itemid", "chart_h", "store_h", "los_h"]))
    parts.append(lab)
    print(f"  bucket {b + 1}/{N_BUCKETS}: {lab.height:,}", flush=True)
L = pl.concat(parts).join(pl.DataFrame({"itemid": list(TEST), "test": list(TEST.values())})
                          .with_columns(pl.col("itemid").cast(pl.concat(parts)["itemid"].dtype)), on="itemid", how="left")
log("")
log("laboratory results used by STEP 3 (first available per test) that were STORED after ED departure")
for w, h in WINDOWS.items():
    first = (L.filter(pl.col("store_h") <= h).sort(["chart_h", "store_h"])
             .group_by(["stay_id", "test"], maintain_order=True).first())
    post = first.filter(pl.col("store_h") > pl.col("los_h"))
    enc_lab = first["stay_id"].n_unique()
    log(f"  T{w}: results {pct(len(post), len(first))}; encounters with at least one such result "
        f"{pct(post['stay_id'].n_unique(), enc_lab)} of encounters with any laboratory result")
    if len(post):
        log("        by test: " + ", ".join(f"{t} {f(n)}" for t, n in post.group_by("test").len().sort("len", descending=True).iter_rows()))
(OUT / "step03c_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
print(f"\nsaved {OUT / 'step03c_log.txt'} (send this)")
