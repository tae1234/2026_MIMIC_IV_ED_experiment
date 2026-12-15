"""
================================================================================
STEP 1 -- cohort selection (Fig. 1)                        step01_cohort.py

Self-contained: no other project file is imported. PyCharm: press Run.
phenotype3 version: uses the CEDIS mapping v2 from STEP 1a (encounter-first).

Input
  WORK/cedis_v2.parquet                                   CEDIS mapping v2 (STEP 1a; hash checked against
                                                          outputs/step01a/mapping_manifest.json)
  MIMIC/ed/edstays, MIMIC/ed/triage, MIMIC/hosp/patients  (csv or csv.gz under H:\\phenotype3\\mimic;
                                                           converted to parquet in WORK on first use)
Output
  WORK/step01_cohort.parquet        row-level, never share
  OUT/step01/cohort_flow.csv        aggregate (Fig. 1 counts)
  OUT/step01/step01_log.txt         aggregate, send this file

Rules, in this order (an encounter is counted under the first rule it fails)
  universe : triage rows with a chief complaint (= rows of the CEDIS file)
  1. matching ED stay (same subject_id and stay_id)
  2. ED arrival time present
  3. ED departure present and not before arrival
  4. matching patients record
  5. age >= 18 years
  6. ESI acuity and pain score present                   -> box 2
  7. chief complaint mapped to one of 13 CEDIS subgroups  -> box 3
The 2-h landmark exclusion needs event times and is applied in STEP 2.
================================================================================
"""
import os
from pathlib import Path

import polars as pl

# ----------------------------------------------------------------------------- settings
ROOT = Path(os.environ.get("STEP_ROOT", r"H:\phenotype3"))
MIMIC = ROOT / "mimic"
WORK = ROOT / "work"
OUT = ROOT / "outputs" / "step01"
CEDIS_FILE = WORK / "cedis_v2.parquet"
CEDIS_MANIFEST = ROOT / "outputs" / "step01a" / "mapping_manifest.json"   # written by STEP 1a (version, sha256)
CORE = ['GI/Abdominal', 'Cardiac', 'Neurological', 'Trauma/Injury', 'Respiratory', 'Musculoskeletal',
        'Psychiatric/MH', 'Infectious', 'Genitourinary', 'Substance/Tox', 'Dermatological',
        'Endocrine/Metabolic', 'Hematology/Oncology']
MIN_AGE = 18
SPLIT_YEAR = 2180
# first revision run with the old mapping (phenotype2, 2026-11-25; comparison only)
PREVIOUS = {"box2": 411_923, "excluded_cc": 148_687, "box3": 263_236}
# box 3 with mapping cedis_v2_2026-12-07d (before the trauma-mechanism rule; comparison only)
PREV_V2D = {"GI/Abdominal": 64_208, "Neurological": 54_712, "Trauma/Injury": 44_363, "Musculoskeletal": 40_156,
            "Cardiac": 37_162, "Respiratory": 27_377, "Infectious": 15_714, "Genitourinary": 15_136,
            "Psychiatric/MH": 14_806, "Substance/Tox": 10_219, "Dermatological": 5_861,
            "Endocrine/Metabolic": 3_189, "Hematology/Oncology": 1_334}
# ----------------------------------------------------------------------------------------

WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
LOG, FLOW = [], []


def log(m=""):
    print(m, flush=True)
    LOG.append(str(m))


def table(name):
    """WORK/<name>.parquet, converted once from MIMIC/<module>/<name>.csv(.gz)."""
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


def step(label, n, previous=None):
    FLOW.append({"step": label, "n": n, "previous_run": previous,
                 "difference": None if previous is None else n - previous})
    tail = "" if previous is None else f"   previous {previous:,} ({n - previous:+,})"
    log(f"  {label:<60} {n:>9,}{tail}")


log("STEP 1 -- cohort selection")
if not CEDIS_FILE.exists():
    raise SystemExit(f"{CEDIS_FILE} not found: run step01a_cedis_mapping.py first")
import hashlib  # noqa: E402

h = hashlib.sha256()
with open(CEDIS_FILE, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
import json  # noqa: E402

man = json.loads(CEDIS_MANIFEST.read_text(encoding="utf-8"))
ok = h.hexdigest() == man["sha256"]
log(f"CEDIS mapping file SHA-256 {h.hexdigest()[:16]}... {'matches' if ok else 'DIFFERS FROM'} the STEP 1a "
    f"manifest ({man['mapping_version']})")
if not ok:
    raise SystemExit("cedis_v2.parquet does not match the STEP 1a manifest; rerun step01a_cedis_mapping.py")

cedis = pl.read_parquet(CEDIS_FILE, columns=["subject_id", "stay_id", "cc_system", "cc_source", "cc_ambiguous",
                                             "cc_categories", "cc_system_old", "cc_topic", "chiefcomplaint_proc", "mapping_version"])
log(f"mapping version: {cedis['mapping_version'][0]}")
ed = pl.read_parquet(table("edstays"), columns=["subject_id", "hadm_id", "stay_id", "intime", "outtime",
                                                "disposition", "gender", "race", "arrival_transport"])
pat = pl.read_parquet(table("patients"), columns=["subject_id", "anchor_age", "anchor_year"])
tri = pl.read_parquet(table("triage"), columns=["stay_id", "acuity", "pain"])

d = (cedis
     .join(ed.rename({"subject_id": "ed_subject_id"}), on="stay_id", how="left")
     .with_columns(to_dt("intime").alias("t_in"), to_dt("outtime").alias("t_out"))
     .join(pat, on="subject_id", how="left")
     .join(tri, on="stay_id", how="left"))
assert d["stay_id"].n_unique() == len(d), "duplicate stay_id after the joins"

rules = [
    ("(-) no matching ED stay", pl.col("ed_subject_id").is_null() | (pl.col("ed_subject_id") != pl.col("subject_id"))),
    ("(-) ED arrival time missing", pl.col("t_in").is_null()),
    ("(-) ED departure missing or before arrival", pl.col("t_out").is_null() | (pl.col("t_out") < pl.col("t_in"))),
    ("(-) no patients record", pl.col("anchor_age").is_null()),
    (f"(-) age < {MIN_AGE} years", pl.col("anchor_age") < MIN_AGE),
    ("(-) ESI acuity or pain score missing", pl.col("acuity").is_null() | pl.col("pain").is_null()),
]
step("universe: triage rows with a chief complaint", len(d))
rem = d
for label, cond in rules:
    bad = rem.filter(cond)
    step(label, len(bad))
    if label.startswith("(-) ED departure") and len(bad):
        neg = bad.filter(pl.col("t_out").is_not_null())
        if len(neg):
            mins = (neg["t_out"] - neg["t_in"]).dt.total_minutes()
            log(f"      departure before arrival: {len(neg)} stays, by {mins.min()} to {mins.max()} min")
    rem = rem.filter(~cond)
step("= box 2: after cohort selection", len(rem), PREVIOUS["box2"])

core = pl.col("cc_system").is_in(CORE)
exc = rem.filter(~core)
step("(-) chief complaint not mapped to a 13-subgroup CEDIS category", len(exc), PREVIOUS["excluded_cc"])
reason = (pl.when((pl.col("cc_system") == "Unmapped") & (pl.col("cc_topic") == -1))
          .then(pl.lit("no dictionary term; HDBSCAN noise"))
          .when(pl.col("cc_system") == "Unmapped").then(pl.lit("no dictionary term; topic without a majority label"))
          .otherwise(pl.concat_str([pl.lit("category not analysed: "), "cc_system"])))
for r, n in exc.group_by(reason.alias("r")).agg(pl.len()).sort("len", descending=True).iter_rows():
    step(f"      of which {r}", n)
box3 = rem.filter(core)
step("= box 3: analytic cohort before the 2-h landmark exclusion", len(box3), PREVIOUS["box3"])

# how box 3 was reached by the mapping (needed for the Methods text)
log("")
log("CEDIS assignment route within box 3")
for r, n in box3.group_by("cc_source").agg(pl.len()).sort("len", descending=True).iter_rows():
    log(f"  {r:<55} {n:>9,} ({n / len(box3):.1%})")
n_noise = box3.filter(pl.col("cc_topic") == -1).height
n_amb = box3.filter(pl.col("cc_ambiguous")).height
log(f"  HDBSCAN noise encounters in box 3: {n_noise:,} ({n_noise / len(box3):.1%})")
log(f"  complaints matching 2+ categories (precedence decided): {n_amb:,} ({n_amb / len(box3):.1%})")
NONCLIN = ["Transfer/Admin", "Abnormal test result"]     # same definition as STEP 1a
n_amb_clin = box3.filter(pl.col("cc_categories").str.split("|").list.set_difference(NONCLIN)
                         .list.len() >= 2).height
log(f"    of which 2+ clinical categories (ignoring Transfer/Admin and Abnormal test result): "
    f"{n_amb_clin:,} ({n_amb_clin / len(box3):.1%})")
old_in = rem.filter(pl.col("cc_system_old").is_in(CORE)).height
kept = box3.filter(pl.col("cc_system_old") == pl.col("cc_system")).height
log(f"  for comparison, the old mapping put {old_in:,} of box 2 in the 13 subgroups; "
    f"{kept:,} of box 3 keep their old subgroup")

split = pl.when(pl.col("anchor_year") <= SPLIT_YEAR).then(pl.lit("train")).otherwise(pl.lit("test"))
box3 = box3.with_columns(split.alias("split"))
log("")
for s in ("train", "test"):
    sub = box3.filter(pl.col("split") == s)
    log(f"{s}: {len(sub):,} encounters, {sub['subject_id'].n_unique():,} patients")
both = set(box3.filter(pl.col("split") == "train")["subject_id"]) & set(box3.filter(pl.col("split") == "test")["subject_id"])
log(f"patients in both training and test: {len(both)} (expected 0: the split is by patient anchor year)")
log("")
log(f"{'subgroup':<22}{'box 3':>9}{'train':>9}{'test':>9}{'v2d':>9}{'change':>8}")
for k, n in box3.group_by("cc_system").agg(pl.len()).sort("len", descending=True).iter_rows():
    tr_ = box3.filter((pl.col("cc_system") == k) & (pl.col("split") == "train")).height
    p = PREV_V2D.get(k, 0)
    log(f"{k:<22}{n:>9,}{tr_:>9,}{n - tr_:>9,}{p:>9,}{n - p:>+8,}")
log(f"{'total':<22}{len(box3):>9,}{'':>18}{sum(PREV_V2D.values()):>9,}{len(box3) - sum(PREV_V2D.values()):>+8,}")

(box3.select(["subject_id", "hadm_id", "stay_id", "t_in", "t_out", "disposition", "gender", "race",
              "arrival_transport", "anchor_age", "anchor_year", "split", "acuity", "pain", "cc_system",
              "cc_source", "cc_ambiguous", "cc_topic", "chiefcomplaint_proc"])
 .rename({"t_in": "ed_intime", "t_out": "ed_outtime"})
 .write_parquet(WORK / "step01_cohort.parquet"))
pl.DataFrame(FLOW).write_csv(OUT / "cohort_flow.csv")
(OUT / "step01_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
print(f"\nsaved {WORK / 'step01_cohort.parquet'} (row-level) and {OUT / 'step01_log.txt'} (send this)")
