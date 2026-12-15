"""
================================================================================
P1 audit -- three edge cases found in the code review            audit_p1_checks.py

Self-contained, READ-ONLY: nothing in WORK is changed, no model is refitted. PyCharm: press Run.
Reports only how many encounters each edge case affects; the decision comes afterwards.

A. STEP 2 'arrived intubated' regular expression may also match tracheostomy, 'ventral', negated or
   historical mentions. Every flagged box-3 encounter is classified by source (pain field / chief
   complaint) and by what matched:
     airway now      ett, intub..., tubed, vent / vented / ventilat...   (not negated, not historical)
     trach only      trach... and nothing from 'airway now'
     negated / hx    the airway word is preceded in its clause by a negation or history cue
     other word      vent... that is not about ventilation (e.g. ventral)
   and the number of landmark exclusions that a rule restricted to 'airway now' would undo.
B. STEP 1a: a historical injury mechanism ("hx of fall") is ignored only inside the trauma-mechanism
   rule; when the mechanism term itself wins ("r hip pain, hx of fall") the complaint stays
   Trauma/Injury. The mapping is recomputed with historical (and negated) mechanism hits removed BEFORE
   precedence -- dictionary, rules and topic fallback otherwise unchanged (taken from
   step01a_cedis_mapping.py itself) -- and compared with cedis_v2.parquet.
C. STEP 3: a laboratory result counts at time T if stored by T. If storetime < charttime occurs, a
   specimen drawn after T could count. Counts such records, and per window the first-available
   results (STEP 3 rule incl. the departure cutoff) whose specimen time is after T.

Input   WORK/cedis_v2.parquet, step01_cohort.parquet, step02_outcomes.parquet, labevents, edstays,
        step01a_cedis_mapping.py (same folder as this script; only its definitions are executed)
D. (minor) ED death and in-hospital death both recorded: does the choice of time matter?
Output  OUT/audit_p1/audit_p1_log.txt            aggregate only; 1-9 -> "<10"; phrases >= 10 encounters
================================================================================
"""
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import polars as pl

ROOT = Path(os.environ.get("STEP_ROOT", r"H:\phenotype3"))
REUSE_WORK = Path(os.environ.get("REUSE_WORK", str(ROOT / "work")))
WORK = ROOT / "work"
OUT = ROOT / "outputs" / "audit_p1"
OUT.mkdir(parents=True, exist_ok=True)
STEP01A = Path(__file__).with_name("step01a_cedis_mapping.py")
WINDOWS = {"0.5h": 0.5, "1h": 1.0, "2h": 2.0}
GRACE_MIN, N_BUCKETS, MIN_CELL = 15, 8, 10
LANDMARK_H = 2.0
TEST = {51301: "wbc", 51222: "hb", 50811: "hb", 51265: "plt", 50912: "cr", 52024: "cr", 50983: "na",
        50824: "na", 50971: "k", 50822: "k", 50882: "hco3", 50803: "hco3", 50813: "lactate", 50931: "glucose",
        50809: "glucose"}
LOG = []


def log(m=""):
    print(m, flush=True)
    LOG.append(str(m))


def f(n):
    n = int(n)
    return "<10" if 0 < n < 10 else f"{n:,}"


def big(name):
    p = WORK / f"{name}.parquet"
    return p if p.exists() or not (REUSE_WORK / f"{name}.parquet").exists() else REUSE_WORK / f"{name}.parquet"


def to_dt(c):
    return pl.col(c).cast(pl.String).str.to_datetime(strict=False).cast(pl.Datetime("us"))


def hours(c):
    return (pl.col(c) - pl.col("ed_intime")).dt.total_seconds() / 3600


coh = (pl.read_parquet(WORK / "step01_cohort.parquet",
                       columns=["subject_id", "stay_id", "ed_intime", "ed_outtime", "pain", "chiefcomplaint_proc",
                                "split", "cc_system"])
       .join(pl.read_parquet(WORK / "step02_outcomes.parquet"), on=["stay_id"], how="inner", suffix="_o"))

# =========================================================================== A
log("=" * 90)
log("A. 'arrived intubated' (STEP 2) -- what matched")
log("=" * 90)
NEG = re.compile(r"(?<![a-z0-9])(no|not|non|denies|denied|denying|without|w/o|negative|neg)(?![a-z0-9])")
HIST = re.compile(r"(?<![a-z0-9])(history of|h/o|hx of|hx|prior|previous|old)(?![a-z0-9])")
CLAUSE = re.compile(r"[,;.]")
WORD = re.compile(r"(?<![a-z])(ett|intub\w*|tubed|vent\w*|trach\w*)(?![a-z])")


def classify(text):
    """-> (category, tokens) for one field; category None if nothing matched"""
    if not text:
        return None, []
    t = str(text).lower().strip()
    bounds = [0] + [m.end() for m in CLAUSE.finditer(t)]
    cats, toks = set(), []
    for m in WORD.finditer(t):
        w = m.group(1)
        toks.append(w)
        cs = max(b for b in bounds if b <= m.start())
        if w.startswith("vent") and not (w in ("vent", "vented", "vents") or w.startswith("ventil")):
            cats.add("other word")
        elif NEG.search(t, cs, m.start()) or HIST.search(t, cs, m.start()):
            cats.add("negated / hx")
        elif w.startswith("trach"):
            cats.add("trach only")
        else:
            cats.add("airway now")
    for c in ("airway now", "trach only", "negated / hx", "other word"):
        if c in cats:
            return c, toks
    return None, toks


flag = coh.filter(pl.col("intubated_at_arrival") == 1)
rows, tok_count = [], Counter()
for r in flag.select(["stay_id", "pain", "chiefcomplaint_proc", "first_event_h", "eci_24h", "split"]).iter_rows(named=True):
    cp, tp = classify(r["pain"])
    cc_, tc = classify(r["chiefcomplaint_proc"])
    tok_count.update(set(tp + tc))
    order = ["airway now", "trach only", "negated / hx", "other word"]
    best = min([c for c in (cp, cc_) if c], key=order.index)
    src = "pain" if cp and not cc_ else "complaint" if cc_ and not cp else "both"
    only_intub = r["first_event_h"] is None or r["first_event_h"] > LANDMARK_H
    rows.append({"cat": best, "src": src, "only_intub": only_intub, "eci": r["eci_24h"], "split": r["split"]})
A = pl.DataFrame(rows) if rows else pl.DataFrame(schema={"cat": pl.String, "src": pl.String, "only_intub": pl.Boolean,
                                                         "eci": pl.Int8, "split": pl.String})
log(f"box-3 encounters flagged: {f(len(A))}; of these excluded ONLY by this rule (no event <= 2 h): "
    f"{f(A['only_intub'].sum())}")
log("matched words (encounters): " + ", ".join(f"{w} {f(n)}" for w, n in tok_count.most_common()))
log(f"{'category':<16}{'source':<11}{'flagged':>9}{'excluded only by rule':>23}{'ECI among them':>16}")
for (c, s), g in sorted(A.group_by(["cat", "src"]), key=lambda x: (str(x[0][0]), str(x[0][1]))):
    ex = g.filter(pl.col("only_intub"))
    log(f"{c:<16}{s:<11}{f(len(g)):>9}{f(len(ex)):>23}{f(ex['eci'].sum()):>16}")
undo = A.filter(pl.col("only_intub") & (pl.col("cat") != "airway now"))
log(f"restricting the rule to 'airway now' would return {f(len(undo))} encounters to the landmark cohort "
    f"(ECI {f(undo['eci'].sum())}; test {f((undo['split'] == 'test').sum())})")

# =========================================================================== B
log("")
log("=" * 90)
log("B. historical / negated injury mechanism (STEP 1a)")
log("=" * 90)
src = STEP01A.read_text(encoding="utf-8")
cut = src.index("# ============================================================================= unit tests")
ns = {}
exec(compile(src[:cut], str(STEP01A), "exec"), ns)          # definitions only (dictionary, analyse)
TERMS, N_PRIORITY, MECH = ns["TERMS"], ns["N_PRIORITY"], ns["MECHANISM"]
HISTORY, NEG1, CL1 = ns["HISTORY"], ns["NEG"], ns["CLAUSE"]
UNMAPPED = ns.get("UNMAPPED", "Unmapped")


def analyse_fixed(text):
    """step01a analyse() with historical/negated MECHANISM hits removed before precedence."""
    if not text:
        return None, None, False
    t = text.lower()
    bounds = [0] + [m.end() for m in CL1.finditer(t)]
    hits = [(m.start(), m.end(), term, cat, rk) for rx, term, cat, rk in TERMS for m in rx.finditer(t)]
    if not hits:
        return None, None, False
    keep, negated = [], False
    for h in hits:
        cs = max(b for b in bounds if b <= h[0])
        if NEG1.search(t, cs, h[0]):
            negated = True
        elif h[2] in MECH and HISTORY.search(t, cs, h[0]):
            continue                                            # the change being audited
        else:
            keep.append(h)
    hits = [h for h in keep if not any(o[0] <= h[0] and h[1] <= o[1] and (o[1] - o[0]) > (h[1] - h[0])
                                       for o in keep)]
    if not hits:
        return None, None, negated
    best = min(hits, key=lambda h: h[4])
    if best[3] == "Musculoskeletal":
        for h in sorted(hits, key=lambda h: h[4]):
            if h[2] in MECH:
                return "Trauma/Injury", "trauma-mechanism rule", negated
    return best[3], ("priority marker" if best[4] < N_PRIORITY else "dictionary term"), negated


assert analyse_fixed("r hip pain, hx of fall")[0] != "Trauma/Injury", "audit function check"
assert analyse_fixed("hip pain, status post fall")[0] == "Trauma/Injury", "audit function check"
v2 = pl.read_parquet(WORK / "cedis_v2.parquet", columns=["stay_id", "cc_topic", "chiefcomplaint_proc", "cc_system"])
texts, topics = v2["chiefcomplaint_proc"].to_list(), v2["cc_topic"].to_list()


def label_all(fn):
    """per-encounter labels with the STEP 1a topic fallback (strict majority, no fallback for negated-only)"""
    cache = {x: fn(x) for x in dict.fromkeys(texts)}
    tc = defaultdict(Counter)
    for t, x in zip(topics, texts):
        if t != -1:
            tc[t][cache[x][0] or "none"] += 1
    tlabel = {}
    for t, c in tc.items():
        n = sum(c.values())
        lab, k = next(((l, k) for l, k in c.most_common() if l != "none"), (None, 0))
        tlabel[t] = lab if lab and k / n > 0.50 else None
    out = []
    for t, x in zip(topics, texts):
        lab, ng = cache[x][0], cache[x][-1]
        if lab is None and not ng and t != -1 and tlabel.get(t):
            lab = tlabel[t]
        out.append(lab or UNMAPPED)
    return out


base = label_all(ns["analyse"])                     # STEP 1a as run
new = label_all(analyse_fixed)
rep = sum(a == b for a, b in zip(base, v2["cc_system"].to_list()))
log(f"check: STEP 1a definitions reproduce cedis_v2.parquet for {rep:,} of {len(v2):,} rows (must be all)")
cmp_ = (v2.with_columns(pl.Series("cc_base", base), pl.Series("cc_new", new))
        .filter(pl.col("cc_base") != pl.col("cc_new")).with_columns(pl.col("cc_base").alias("cc_system")))
log(f"triage rows whose label would change: {f(len(cmp_))} of {len(v2):,}")
for (a, b), n in Counter(zip(cmp_["cc_system"], cmp_["cc_new"])).most_common(12):
    log(f"  {a} -> {b}: {f(n)}")
ph = Counter(x.lower() for x in cmp_["chiefcomplaint_proc"].to_list() if x)
shown = [(p, n) for p, n in ph.most_common(15) if n >= MIN_CELL]
log("  changed complaints used by >= 10 encounters: " + ("; ".join(f"'{p}' {n:,}" for p, n in shown) or "none"))
inl = cmp_.join(coh.select(["stay_id", "landmark_ok", "split", "eci_24h"]), on="stay_id", how="inner")
lm = inl.filter(pl.col("landmark_ok") == 1)
log(f"  of these in the analysis (landmark) cohort: {f(len(lm))}; test {f((lm['split'] == 'test').sum())}; "
    f"ECI {f(lm['eci_24h'].sum())}")
moved_out = lm.filter(~pl.col("cc_new").is_in(list(ns["CORE13"])))
log(f"  would leave the 13 subgroups (no longer analysed): {f(len(moved_out))}")

# =========================================================================== C
log("")
log("=" * 90)
log("C. laboratory time order (STEP 3)")
log("=" * 90)
lmc = coh.filter(pl.col("landmark_ok") == 1).with_columns(hours("ed_outtime").alias("los_h"))
all_stays = (pl.read_parquet(big("edstays"), columns=["subject_id", "stay_id", "intime"])
             .with_columns(to_dt("intime").alias("key")).drop("intime").sort("key"))
parts = []
for b in range(N_BUCKETS):
    lab = (pl.scan_parquet(big("labevents"))
           .filter((pl.col("subject_id") % N_BUCKETS == b) & pl.col("itemid").is_in(list(TEST)))
           .select(["subject_id", "itemid", "charttime", "storetime", "valuenum"])
           .filter(pl.col("valuenum").cast(pl.Float64, strict=False).is_not_null())
           .join(lmc.filter(pl.col("subject_id") % N_BUCKETS == b).select("subject_id").unique().lazy(),
                 on="subject_id", how="semi")
           .with_columns(to_dt("charttime").alias("ct"), to_dt("storetime").alias("st"))
           .drop(["charttime", "storetime"]).collect())
    if lab.is_empty():
        continue
    lab = (lab.with_columns((pl.col("ct") + pl.duration(minutes=GRACE_MIN)).alias("key")).sort("key")
           .join_asof(all_stays.filter(pl.col("subject_id") % N_BUCKETS == b), on="key", by="subject_id",
                      strategy="backward", check_sortedness=False)
           .join(lmc.select(["stay_id", "ed_intime", "los_h"]), on="stay_id", how="inner")
           .with_columns(hours("ct").alias("chart_h"), hours("st").alias("store_h"))
           .filter(pl.col("chart_h").is_between(-GRACE_MIN / 60, 2.0) & (pl.col("chart_h") <= pl.col("los_h")))
           .select(["stay_id", "itemid", "chart_h", "store_h", "los_h"]))
    parts.append(lab)
    print(f"  bucket {b + 1}/{N_BUCKETS}: {lab.height:,}", flush=True)
L = pl.concat(parts)
L = L.join(pl.DataFrame({"itemid": list(TEST), "test": list(TEST.values())})
           .with_columns(pl.col("itemid").cast(L["itemid"].dtype)), on="itemid", how="left")
rev = L.filter(pl.col("store_h") < pl.col("chart_h"))
log(f"laboratory results considered by STEP 3 (specimen in [-15 min, 2 h], before departure): {len(L):,}")
log(f"  storetime earlier than charttime: {f(len(rev))} results in {f(rev['stay_id'].n_unique())} encounters")
for w, h in WINDOWS.items():
    if w == "0.5h":
        log("  T0.5h: definition A uses no laboratory data; definition B checked below")
    avail = L.filter((pl.col("store_h") <= h) & (pl.col("store_h") <= pl.col("los_h")))
    first = avail.sort(["chart_h", "store_h"]).group_by(["stay_id", "test"], maintain_order=True).first()
    bad = first.filter(pl.col("chart_h") > h)
    strict = (avail.filter(pl.col("chart_h") <= h).sort(["chart_h", "store_h"])
              .group_by(["stay_id", "test"], maintain_order=True).first())
    j = first.join(strict, on=["stay_id", "test"], how="full", suffix="_s")
    changed = j.filter(pl.col("chart_h").is_null() | pl.col("chart_h_s").is_null()
                       | (pl.col("chart_h") != pl.col("chart_h_s")) | (pl.col("store_h") != pl.col("store_h_s")))
    log(f"  T{w}: first-available results with specimen AFTER T: {f(len(bad))} "
        f"(encounters {f(bad['stay_id'].n_unique())}); results that would differ if specimen <= T were also "
        f"required: {f(len(changed))} (encounters {f(changed.select(pl.coalesce('stay_id', 'stay_id_s')).n_unique())})")

# =========================================================================== D (minor)
log("")
log("=" * 90)
log("D. ED death and in-hospital death both recorded (STEP 2 uses the hospital death time)")
log("=" * 90)
both = (coh.filter(pl.col("death_hosp").cast(pl.Boolean) & pl.col("ed_death").cast(pl.Boolean))
        .with_columns(hours("ed_outtime").alias("ed_out_h")))
log(f"box-3 encounters with both: {f(len(both))}")
if len(both):
    diff24 = both.filter((pl.col("ed_out_h") <= 24) != (pl.col("death_h").is_between(0, 24)).fill_null(False))
    earlier = both.filter(pl.col("ed_out_h") < pl.col("death_h"))
    lm_change = both.filter((pl.col("ed_out_h") <= LANDMARK_H) & (pl.col("landmark_ok") == 1))
    log(f"  ED departure earlier than the hospital death time: {f(len(earlier))}; 24-h status would differ: "
        f"{f(len(diff24))}; would be excluded by the 2-h landmark if the ED time were used: {f(len(lm_change))}")

(OUT / "audit_p1_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
print(f"\nsaved {OUT / 'audit_p1_log.txt'} (send this)")
