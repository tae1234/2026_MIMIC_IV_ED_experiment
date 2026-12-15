"""
================================================================================
STEP 7 -- Table 1 and the encounters excluded at CEDIS mapping   step07_tables.py

Self-contained: no other project file is imported. PyCharm: press Run after STEP 3.
phenotype3 version: CEDIS mapping v2 (WORK/cedis_v2.parquet, STEP 1a); exclusion reasons as in STEP 1;
the landmark rule includes 'arrived intubated' (tube documented at triage), as in STEP 2.

Part 1  Table 1 -- landmark analytic cohort (STEP 3 table, definition A, T2), critical vs
        non-critical (eci_24h), plus all / training / test columns. Continuous: median [IQR],
        Mann-Whitney U, SMD after winsorising at the pooled 1st/99th percentile; categorical: n (%),
        chi-square; laboratory values among encounters with
        a result available by T2, with the share measured. Age = age at the ED visit.
Part 2  Encounters excluded at CEDIS mapping (box 2 minus box 3)
        box 2 is rebuilt with the STEP 1 rules; the outcome is computed for every box-2 encounter
        with the STEP 2 definitions (ICU / invasive ventilation / vasopressor or inotrope / death,
        within 24 h, linked by hadm_id). The included rows are checked against STEP 2.
        S5  included vs excluded: demographics, triage, disposition, outcome, SMD
        S6  why excluded, and the most frequent processed chief complaints among the excluded
            Small cells (PhysioNet DUA): counts of 1-9 are shown as "<10" in every table (in Table 1 the
            partner cell of a suppressed cell is suppressed too, so it cannot be recovered from the
            "All" column), complaint
            strings with < 10 encounters are not listed, and event rates based on < 10 events are
            suppressed (they would reveal the count).

Input   WORK/step03_A_2h.parquet, WORK/step02_outcomes.parquet, frozen CEDIS file, edstays,
        triage, patients, icustays, procedureevents, inputevents, admissions (.parquet in WORK)
Output  OUT/step07/table1.csv, S5_included_vs_excluded.csv, S6_excluded_reasons.csv,
        S6_excluded_top_complaints.csv, step07_log.txt                         aggregate only
================================================================================
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats

ROOT = Path(os.environ.get("STEP_ROOT", r"H:\phenotype3"))
WORK = ROOT / "work"
OUT = ROOT / "outputs" / "step07"
OUT.mkdir(parents=True, exist_ok=True)
CEDIS_FILE = WORK / "cedis_v2.parquet"
CORE = ['GI/Abdominal', 'Cardiac', 'Neurological', 'Trauma/Injury', 'Respiratory', 'Musculoskeletal',
        'Psychiatric/MH', 'Infectious', 'Genitourinary', 'Substance/Tox', 'Dermatological',
        'Endocrine/Metabolic', 'Hematology/Oncology']
MIN_AGE, HORIZON_H, LANDMARK_H = 18, 24.0, 2.0
VENT_ITEMIDS = [225792]
PRESSOR_ITEMIDS = [221906, 221289, 221749, 221662, 222315, 221653]
MIN_CELL = 10
PAIN_RX = r"(?:^|[^a-z])(?:ett|intub\w*|tubed|vent\w*|trach\w*)(?:$|[^a-z])"   # as in STEP 2
CC_RX = r"(?:^|[^a-z])(?:intubat\w*|ett|tubed)(?:$|[^a-z])"
TOP_N = 20
LOG = []


def log(m=""):
    print(m, flush=True)
    LOG.append(str(m))


def to_dt(c):
    return pl.col(c).cast(pl.String).str.to_datetime(strict=False).cast(pl.Datetime("us"))


def q(s, d=1):
    s = pd.to_numeric(s, errors="coerce").dropna()
    return f"{s.median():.{d}f} [{s.quantile(.25):.{d}f}-{s.quantile(.75):.{d}f}]" if len(s) else "-"


def npct(m):
    """n (%); counts 1-9 are shown as '<10' (small-cell suppression, PhysioNet DUA)."""
    n = int(m.sum())
    return f"<{MIN_CELL}" if 0 < n < MIN_CELL else f"{n:,} ({100 * m.mean():.1f}%)"


def rate(n_events, n):
    return f"suppressed (<{MIN_CELL} events)" if 0 < n_events < MIN_CELL else f"{100 * n_events / n:.2f}%"


def smd_cont(a, b):
    """SMD after winsorising both groups at the pooled 1st / 99th percentile, so that a few implausible
    recordings (e.g. SBP 0, SpO2 < 50) do not inflate the standard deviation."""
    a, b = pd.to_numeric(a, errors="coerce").dropna(), pd.to_numeric(b, errors="coerce").dropna()
    if not len(a) or not len(b):
        return np.nan
    lo, hi = np.percentile(np.r_[a, b], [1, 99])
    a, b = a.clip(lo, hi), b.clip(lo, hi)
    sd = np.sqrt((a.var() + b.var()) / 2)
    return abs(a.mean() - b.mean()) / sd if sd > 0 else 0.0


def fmt_p(p):
    return "" if pd.isna(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


def smd_bin(a, b):
    p1, p2 = a.mean(), b.mean()
    den = np.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / 2)
    return abs(p1 - p2) / den if den > 0 else 0.0


# =========================================================================== Part 1
log("STEP 7 -- Table 1 and excluded encounters")
log("\n[1] Table 1 (landmark analytic cohort, definition A, T2)")
d = pl.read_parquet(WORK / "step03_A_2h.parquet").to_pandas()
y = d["eci_24h"] == 1
groups = {"All": d, "Critical": d[y], "Non-critical": d[~y], "Training": d[d["split"] == "train"],
          "Test": d[d["split"] == "test"]}
rows = []


def cont(label, col, d_=1, lab=False):
    r = {"Variable": label}
    for k, g in groups.items():
        r[k] = q(g[col], d_) + (f"; measured {g[col].notna().mean():.1%}" if lab else "")
    a, b = pd.to_numeric(groups["Critical"][col], errors="coerce").dropna(), \
        pd.to_numeric(groups["Non-critical"][col], errors="coerce").dropna()
    r["P (critical vs non-critical)"] = stats.mannwhitneyu(a, b).pvalue if len(a) and len(b) else np.nan
    r["SMD"] = smd_cont(a, b)
    rows.append(r)


def binary(label, f):
    r = {"Variable": label}
    for k, g in groups.items():
        r[k] = npct(f(g))
    # complementary suppression: All = Critical + Non-critical = Training + Test, so if one cell of a
    # pair is suppressed, its partner would reveal it -> suppress the partner as well
    for a, b_ in [("Critical", "Non-critical"), ("Training", "Test")]:
        if r[a].startswith("<") and not r[b_].startswith("<"):
            r[b_] = "suppressed (complementary)"
        elif r[b_].startswith("<") and not r[a].startswith("<"):
            r[a] = "suppressed (complementary)"
    m1, m0 = f(groups["Critical"]), f(groups["Non-critical"])
    r["P (critical vs non-critical)"] = stats.chi2_contingency([[m1.sum(), (~m1).sum()], [m0.sum(), (~m0).sum()]])[1]
    r["SMD"] = smd_bin(m1, m0)
    rows.append(r)


rows.append({"Variable": "N", **{k: f"{len(g):,}" for k, g in groups.items()}})
cont("Age at ED visit, years", "age")
binary("Sex: male", lambda g: g["gender"] == "M")
binary("Arrival by ambulance", lambda g: g["arrival_transport"] == "AMBULANCE")
# ESI 3-5 are combined: the critical group has < 10 encounters at ESI 4-5, and with ESI 1-5 listed
# separately that count could be recovered from the column total (ESI levels sum to N)
binary("ESI level 1", lambda g: g["triage_acuity"] == 1)
binary("ESI level 2", lambda g: g["triage_acuity"] == 2)
binary("ESI level 3-5", lambda g: g["triage_acuity"] >= 3)
cont("Pain score (0-10)", "triage_pain")
binary("Pain not recorded as a 0-10 score", lambda g: g["pain_unscored"] == 1)
cont("Maximum heart rate, /min", "heartrate_max")
cont("Maximum respiratory rate, /min", "resprate_max")
cont("Minimum oxygen saturation, %", "o2sat_min")
cont("Minimum systolic blood pressure, mmHg", "sbp_min")
cont("Maximum temperature, F", "temperature_max")
for lab, col, dd in [("White blood cells, x10^3/uL", "wbc", 1), ("Hemoglobin, g/dL", "hb", 1),
                     ("Platelets, x10^3/uL", "plt", 0), ("Creatinine, mg/dL", "cr", 1), ("Sodium, mmol/L", "na", 0),
                     ("Potassium, mmol/L", "k", 1), ("Bicarbonate, mmol/L", "hco3", 0), ("Lactate, mmol/L", "lactate", 1),
                     ("Glucose, mg/dL", "glucose", 0)]:
    cont(f"{lab} (available by 2 h)", col, dd, lab=True)
binary("Any laboratory result available by 2 h", lambda g: g[["wbc", "hb", "plt", "cr", "na", "k", "hco3",
                                                              "lactate", "glucose"]].notna().any(axis=1))
for s in CORE:
    binary(f"CEDIS: {s}", lambda g, s=s: g["cc_system"] == s)
rows.append({"Variable": "Note: SMD for continuous variables computed after winsorising both groups at the pooled "
                         "1st/99th percentile; medians [IQR] and P values use the unmodified data. ESI 3-5 combined "
                         "(small-cell rule). Counts of 1-9 shown as <10."})
t1 = pd.DataFrame(rows)
t1["P (critical vs non-critical)"] = t1["P (critical vs non-critical)"].map(fmt_p)
t1["SMD"] = t1["SMD"].map(lambda v: "" if pd.isna(v) else f"{v:.2f}")
t1.to_csv(OUT / "table1.csv", index=False, encoding="utf-8-sig")
with pd.option_context("display.width", 250, "display.max_columns", 10, "display.max_colwidth", 45):
    log(t1.to_string(index=False))

# =========================================================================== Part 2
log("\n[2] Box 2 rebuilt with the STEP 1 rules")
cedis = pl.read_parquet(CEDIS_FILE, columns=["subject_id", "stay_id", "cc_system", "cc_topic", "chiefcomplaint_proc"])
ed = pl.read_parquet(WORK / "edstays.parquet", columns=["subject_id", "hadm_id", "stay_id", "intime", "outtime",
                                                        "disposition", "gender", "arrival_transport"])
pat = pl.read_parquet(WORK / "patients.parquet", columns=["subject_id", "anchor_age", "anchor_year"])
tri = pl.read_parquet(WORK / "triage.parquet", columns=["stay_id", "acuity", "pain", "heartrate", "resprate",
                                                        "o2sat", "sbp", "temperature"])
b = (cedis.join(ed.rename({"subject_id": "ed_subject_id"}), on="stay_id", how="left")
     .with_columns(to_dt("intime").alias("ed_intime"), to_dt("outtime").alias("ed_outtime"))
     .join(pat, on="subject_id", how="left").join(tri, on="stay_id", how="left"))
b = b.filter(~(pl.col("ed_subject_id").is_null() | (pl.col("ed_subject_id") != pl.col("subject_id")))
             & pl.col("ed_intime").is_not_null()
             & ~(pl.col("ed_outtime").is_null() | (pl.col("ed_outtime") < pl.col("ed_intime")))
             & pl.col("anchor_age").is_not_null() & (pl.col("anchor_age") >= MIN_AGE)
             & pl.col("acuity").is_not_null() & pl.col("pain").is_not_null())
b = b.with_columns(pl.col("cc_system").is_in(CORE).alias("included"))
log(f"  box 2 {len(b):,}; included (box 3) {int(b['included'].sum()):,}; excluded {int((~b['included']).sum()):,} "
    f"({(~b['included']).mean():.1%})")

# outcome for every box-2 encounter (STEP 2 definitions)
icu = pl.read_parquet(WORK / "icustays.parquet", columns=["hadm_id", "intime"]).select(["hadm_id", to_dt("intime").alias("t")])
vent = (pl.scan_parquet(WORK / "procedureevents.parquet")
        .filter(pl.col("itemid").cast(pl.Int64, strict=False).is_in(VENT_ITEMIDS))
        .select(["hadm_id", to_dt("starttime").alias("t")]).collect())
press = (pl.scan_parquet(WORK / "inputevents.parquet")
         .filter(pl.col("itemid").cast(pl.Int64, strict=False).is_in(PRESSOR_ITEMIDS))
         .select(["hadm_id", to_dt("starttime").alias("t")]).collect())
adm = (pl.read_parquet(WORK / "admissions.parquet", columns=["hadm_id", "hospital_expire_flag", "deathtime", "dischtime"])
       .with_columns(to_dt("deathtime"), to_dt("dischtime"), pl.col("hospital_expire_flag").cast(pl.Int64, strict=False)))


def first_h(ev, name):
    j = (b.select(["stay_id", "hadm_id", "ed_intime"]).filter(pl.col("hadm_id").is_not_null())
         .join(ev, on="hadm_id").with_columns(((pl.col("t") - pl.col("ed_intime")).dt.total_seconds() / 3600).alias("h"))
         .filter((pl.col("h") >= 0) & (pl.col("h") <= HORIZON_H)))
    return j.group_by("stay_id").agg(pl.col("h").min().alias(f"{name}_h"))


for ev, name in [(icu, "icu"), (vent, "vent"), (press, "pressor")]:
    b = b.join(first_h(ev, name), on="stay_id", how="left")
b = (b.join(adm, on="hadm_id", how="left")
     .with_columns((pl.col("hospital_expire_flag") == 1).fill_null(False).alias("death_hosp"),
                   (pl.col("disposition").cast(pl.String).str.to_uppercase() == "EXPIRED").fill_null(False).alias("ed_death"))
     .with_columns(pl.when(pl.col("death_hosp")).then(pl.coalesce(["deathtime", "dischtime"])).alias("_t_hosp"),
                   pl.when(pl.col("ed_death")).then(pl.col("ed_outtime")).alias("_t_ed"))
     .with_columns([((pl.col(c) - pl.col("ed_intime")).dt.total_seconds() / 3600).alias(c + "_h")
                    for c in ("_t_hosp", "_t_ed")])
     .with_columns(pl.coalesce(pl.min_horizontal([pl.when(pl.col(c) >= 0).then(pl.col(c))
                                                  for c in ("_t_hosp_h", "_t_ed_h")]),
                               pl.min_horizontal(["_t_hosp_h", "_t_ed_h"])).alias("death_h"))  # as in STEP 2
     .with_columns(((pl.col("death_h") >= 0) & (pl.col("death_h") <= HORIZON_H)).fill_null(False).alias("death_24h"))
     .with_columns(pl.min_horizontal([pl.col("icu_h"), pl.col("vent_h"), pl.col("pressor_h"),
                                      pl.when(pl.col("death_24h")).then(pl.col("death_h"))]).alias("first_event_h"))
     .with_columns(pl.col("first_event_h").is_not_null().cast(pl.Int8).alias("eci_24h"),
                   (pl.col("pain").cast(pl.String).str.to_lowercase().str.strip_chars().str.contains(PAIN_RX).fill_null(False)
                    | pl.col("chiefcomplaint_proc").cast(pl.String).str.to_lowercase().str.contains(CC_RX).fill_null(False))
                   .alias("intubated_at_arrival"))
     .with_columns(((pl.col("first_event_h").is_null() | (pl.col("first_event_h") > LANDMARK_H))
                    & ~pl.col("intubated_at_arrival")).alias("landmark_ok")))
s2 = pl.read_parquet(WORK / "step02_outcomes.parquet", columns=["stay_id", "eci_24h", "landmark_ok"])
chk = b.filter(pl.col("included")).select(["stay_id", "eci_24h", "landmark_ok"]).join(s2, on="stay_id", how="full",
                                                                                     suffix="_s2")
mism = chk.filter(pl.col("stay_id").is_null() | pl.col("stay_id_s2").is_null()
                  | (pl.col("eci_24h") != pl.col("eci_24h_s2"))
                  | (pl.col("landmark_ok").cast(pl.Int8) != pl.col("landmark_ok_s2")))
log(f"  check against STEP 2 (included encounters): {len(s2):,} in STEP 2, {int(b['included'].sum()):,} here, "
    f"rows differing {len(mism)} (must be 0)")
if len(mism):
    (OUT / "step07_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
    raise RuntimeError(f"STEP 2 and STEP 7 disagree on {len(mism)} encounters (eci_24h / landmark_ok); stopped")

B = b.to_pandas()
inc, exc = B[B["included"]], B[~B["included"]]
for c in ["acuity", "pain", "heartrate", "resprate", "o2sat", "sbp", "temperature"]:
    B[c] = pd.to_numeric(B[c], errors="coerce")
inc, exc = B[B["included"]], B[~B["included"]]
rows = []


def row(label, f, kind):
    a, e = f(inc), f(exc)
    if kind == "bin":
        rows.append({"Variable": label, "Included (box 3)": npct(a), "Excluded": npct(e), "SMD": smd_bin(a, e)})
    else:
        rows.append({"Variable": label, "Included (box 3)": q(a), "Excluded": q(e), "SMD": smd_cont(a, e)})


rows.append({"Variable": "N", "Included (box 3)": f"{len(inc):,}", "Excluded": f"{len(exc):,}"})
row("Age at ED visit, years (top-coded at 91 as in STEP 3)",
    lambda g: (g["anchor_age"] + g["ed_intime"].dt.year - g["anchor_year"]).clip(upper=91), "cont")
row("Sex: male", lambda g: g["gender"] == "M", "bin")
row("Arrival by ambulance", lambda g: g["arrival_transport"] == "AMBULANCE", "bin")
for lvl in (1, 2, 3, 4, 5):
    row(f"ESI level {lvl}", lambda g, lvl=lvl: g["acuity"] == lvl, "bin")
row("Triage heart rate, /min", lambda g: g["heartrate"], "cont")
row("Triage respiratory rate, /min", lambda g: g["resprate"], "cont")
row("Triage oxygen saturation, %", lambda g: g["o2sat"], "cont")
row("Triage systolic blood pressure, mmHg", lambda g: g["sbp"], "cont")
row("Admitted (ED disposition ADMITTED)", lambda g: g["disposition"].astype(str).str.upper() == "ADMITTED", "bin")
row("Early critical illness within 24 h (eci_24h)", lambda g: g["eci_24h"] == 1, "bin")
row("  ICU admission within 24 h", lambda g: g["icu_h"].notna(), "bin")
row("  invasive ventilation within 24 h", lambda g: g["vent_h"].notna(), "bin")
row("  vasopressor or inotrope within 24 h", lambda g: g["pressor_h"].notna(), "bin")
row("  death within 24 h", lambda g: g["death_24h"], "bin")
row("Arrived intubated (tube documented at triage)", lambda g: g["intubated_at_arrival"], "bin")
row("Landmark exclusion (first event within 2 h or arrived intubated)", lambda g: ~g["landmark_ok"], "bin")
lm_i, lm_e = inc[inc["landmark_ok"]], exc[exc["landmark_ok"]]
rows.append({"Variable": "eci_24h among landmark-eligible encounters (denominator = landmark-eligible N)",
             "Included (box 3)": f"{npct(lm_i['eci_24h'] == 1)} of {len(lm_i):,}",
             "Excluded": f"{npct(lm_e['eci_24h'] == 1)} of {len(lm_e):,}",
             "SMD": smd_bin(lm_i["eci_24h"] == 1, lm_e["eci_24h"] == 1)})
s5 = pd.DataFrame(rows)
s5["SMD"] = s5["SMD"].map(lambda v: "" if pd.isna(v) else f"{v:.2f}")
s5.to_csv(OUT / "S5_included_vs_excluded.csv", index=False, encoding="utf-8-sig")
log("\n[3] S5 -- included vs excluded at CEDIS mapping")
with pd.option_context("display.width", 200, "display.max_colwidth", 50):
    log(s5.to_string(index=False))

# S6 -- reasons and top complaints
reason = np.where((exc["cc_system"] == "Unmapped") & (exc["cc_topic"] == -1), "no dictionary term; HDBSCAN noise",
                  np.where(exc["cc_system"] == "Unmapped", "no dictionary term; topic without a majority label",
                           "category not analysed: " + exc["cc_system"].astype(str)))
exc = exc.assign(reason=reason)
rs = (exc.groupby("reason").agg(N=("stay_id", "size"), events=("eci_24h", "sum"))
      .sort_values("N", ascending=False).reset_index())
rs["eci_24h"] = [rate(e, n) for e, n in zip(rs["events"], rs["N"])]
rs["share_of_excluded"] = (rs["N"] / len(exc)).map("{:.1%}".format)
rs = rs.drop(columns="events")
rs.to_csv(OUT / "S6_excluded_reasons.csv", index=False)
log("\n[4] S6 -- why excluded")
log(rs.to_string(index=False))
cc = (exc.assign(cc=exc["chiefcomplaint_proc"].astype(str).str.strip().str.lower())
      .groupby("cc").agg(N=("stay_id", "size"), events=("eci_24h", "sum"),
                         reason=("reason", lambda s: s.value_counts().index[0]))
      .sort_values("N", ascending=False).reset_index())
cc = cc[cc["N"] >= MIN_CELL]
top = cc.head(TOP_N).copy()
cover = int(top["N"].sum())
top["eci_24h"] = [rate(e, n) for e, n in zip(top["events"], top["N"])]
top["share_of_excluded"] = (top["N"] / len(exc)).map("{:.1%}".format)
top = top.drop(columns="events")[["cc", "N", "eci_24h", "reason", "share_of_excluded"]]
top.to_csv(OUT / "S6_excluded_top_complaints.csv", index=False)
log(f"\n  {TOP_N} most frequent processed chief complaints among the excluded (strings with < {MIN_CELL} "
    f"encounters not listed; event rates based on < {MIN_CELL} events suppressed); together {cover:,} "
    f"({cover / len(exc):.1%} of the excluded)")
log(top.to_string(index=False))
(OUT / "step07_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
print(f"\nsend the files in {OUT}")
