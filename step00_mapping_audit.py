"""
================================================================================
STEP 0 -- audit of the old CEDIS mapping (read-only)        step00_mapping_audit.py

PyCharm: press Run. Self-contained (no other project file is imported).
Nothing is changed: the two frozen input files are copied once into
H:\\phenotype3\\work\\frozen (read-only) and every output is aggregate.

What it does
  A. Manifest   : SHA-256, rows, unique stay_id, columns, topic count and noise ratio
                  (by encounter and by unique complaint text) of the BERTopic output.
  B. Reproduce  : re-runs the old reassignment (03_reassign_cedis.py, copied verbatim
                  below) on ed_triage_with_topics_v5.parquet and checks that it gives
                  exactly the cc_system of ed_triage_with_topics_v5_fixed.parquet.
  C. Topic audit: for every topic, which rule fired on the concatenated top-10 text,
                  which phrase carried it, and what label the topic's own phrases give
                  when each phrase is labelled by itself and weighted by its frequency.
  D. Encounter  : each encounter's own complaint labelled by itself (word-boundary
                  rules) vs the label it received; multi-category complaints;
                  substring false matches ("ili" in "facility", "uti" in "routine" ...).
  E. Coverage   : HDBSCAN-noise encounters left unmapped and what their own text says.
  F. Psych/MH   : composition of the Psychiatric/MH group.

Outputs (OUT = H:\\phenotype3\\outputs\\step00) -- aggregate only, counts 1-9 shown as "<10",
complaint phrases shown only when used by >= 10 encounters. Send the whole folder.
  step00_log.txt, manifest.json, topic_audit.csv, topic_top10.csv, final_vs_own.csv,
  conflict_examples.csv, multi_match.csv, substring_only.csv, noise_coverage.csv,
  psych_composition.csv, psych_no_mh_term_examples.csv
================================================================================
"""
import hashlib
import json
import os
import re
import shutil
import stat
import time
from collections import Counter, defaultdict
from pathlib import Path

import polars as pl

# ----------------------------------------------------------------------------- settings
ROOT = Path(os.environ.get("STEP_ROOT", r"H:\phenotype3"))
SRC_V5 = Path(os.environ.get("SRC_V5", str(ROOT / "work" / "ed_triage_with_topics_v5.parquet")))          # BERTopic output
SRC_FIXED = Path(os.environ.get("SRC_FIXED", str(ROOT / "work" / "ed_triage_with_topics_v5_fixed.parquet")))  # old mapping
FROZEN = ROOT / "work" / "frozen"
OUT = ROOT / "outputs" / "step00"
MIN_CELL = 10            # counts 1..9 -> "<10"; phrases used by < 10 encounters are not printed
AUDIT_TOPICS = [88, 103, 117]
# ----------------------------------------------------------------------------------------

OUT.mkdir(parents=True, exist_ok=True)
FROZEN.mkdir(parents=True, exist_ok=True)
LOG = []


def log(m=""):
    print(m, flush=True)
    LOG.append(str(m))


def sup(n):
    n = int(n)
    return f"<{MIN_CELL}" if 0 < n < MIN_CELL else str(n)


def phrase(txt, n):
    if n < MIN_CELL:
        return f"<phrase used by <{MIN_CELL}>"
    return (txt or "")[:80]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def find_candidates():
    hits = []
    for base in (SRC_FIXED.parent, SRC_FIXED.parent.parent):
        if base.exists():
            hits += [p for p in base.rglob("ed_triage_with_topics*.parquet")]
    return sorted(set(hits))


def freeze(src, required=True):
    dst = FROZEN / src.name
    if not dst.exists():
        if not src.exists():
            if not required:
                return None
            log(f"not found: {src}")
            for p in find_candidates():
                log(f"   found: {p}  ({p.stat().st_size / 1e6:.1f} MB)")
            raise SystemExit("edit SRC_V5 / SRC_FIXED at the top of this script")
        shutil.copy2(src, dst)
        os.chmod(dst, stat.S_IREAD)
        log(f"copied {src} -> {dst} (read-only)")
    return dst


# ============================================================================= old rules (verbatim)
# Copied from 03_reassign_cedis.py ("02b_reassign_cedis_v2.py"), which produced
# ed_triage_with_topics_v5_fixed.parquet. Do not edit: section B checks the copy.
CEDIS_SYSTEM_RULES_V4 = [
    ("Psychiatric/MH", ["suicidal ideation", "suicidal", "homicidal ideation", "homicidal", "psychosis", "psychotic",
                        "depression", "depressive", "hallucination", "hallucinating", "panic attack", "anxiety",
                        "psychiatric", "mental health crisis"]),
    ("Substance/Tox", ["alcohol intoxication", "alcohol", "etoh", "drug overdose", "overdose", "toxic ingestion",
                       "intoxication", "withdrawal"]),
    ("Endocrine/Metabolic", ["hyperglycemia", "hypoglycemia", "diabetic ketoacidosis", "dka", "dehydration",
                             "electrolyte", "thyroid", "adrenal"]),
    ("Hematology/Oncology", ["anemia", "anaemia", "abnormal laboratory result", "abnormal labs", "coagulation",
                             "transfusion", "thrombosis", "chemotherapy", "chemo", "neutropenic"]),
    ("Cardiac", ["chest pain", "chest pressure", "chest tightness", "chest discomfort", "palpitation", "palpitations",
                 "cardiac arrest", "cardiac", "angina", "myocardial", "atrial fibrillation", "afib", "arrhythmia",
                 "bradycardia", "tachycardia", "tachy", "heart failure", "chf"]),
    ("Respiratory", ["shortness of breath", "shortness breath", "breath shortness", "breathing", "breathe", "dyspnea",
                     "sob", "cough", "wheezing", "asthma", "pneumonia", "chronic obstructive pulmonary disease", "copd",
                     "respiratory distress", "hypoxia", "hypoxemia", "hemoptysis"]),
    ("Neurological", ["headache", "migraine", "seizure", "stroke", "stroke symptoms", "cva", "subarachnoid hemorrhage",
                      "sah", "subdural hematoma", "sdh", "transient ischemic attack", "tia", "dizziness", "vertigo",
                      "dizzy", "lightheaded", "altered mental status", "ams", "confusion", "loss of consciousness",
                      "loc", "syncope", "presyncope", "weakness", "numbness", "facial droop", "slurred speech"]),
    ("Trauma/Injury", ["fall", "motor vehicle accident", "mvc", "mva", "pedestrian struck", "laceration",
                       "wound evaluation", "fracture", "fx", "head injury", "trauma", "assault", "contusion", "sprain",
                       "burn", "burns", "bite"]),
    ("GI/Abdominal", ["abdominal pain", "abd pain", "nausea vomiting", "nausea", "vomiting", "diarrhea", "constipation",
                      "rectal", "bowel", "right lower quadrant", "left lower quadrant", "right upper quadrant",
                      "left upper quadrant", "epigastric pain", "epigastric", "gastrointestinal bleeding", "gi bleed",
                      "jaundice", "hepatic", "gallbladder", "ercp"]),
    ("Genitourinary", ["flank pain", "flank", "hematuria", "urinary tract infection", "uti", "urinary retention",
                       "vaginal bleeding", "vaginal", "pelvic pain", "pelvic", "testicular", "kidney", "bladder",
                       "dysuria"]),
    ("Infectious", ["fever", "sepsis", "influenza like illness", "ili", "skin infection", "cellulitis", "abscess",
                    "myalgia"]),
    ("Musculoskeletal", ["back pain", "low back pain", "lbp", "neck pain", "knee pain", "shoulder pain", "hip pain",
                         "leg pain", "arm pain", "foot pain", "hand pain", "wrist pain", "ankle pain", "rib pain",
                         "elbow pain", "joint pain", "lower extremity pain", "upper extremity pain", "musculoskeletal"]),
    ("ENT/Eye", ["eye pain", "visual changes", "vision loss", "ear pain", "hearing", "sore throat", "throat",
                 "nosebleed", "epistaxis", "dental", "tooth pain", "toothache", "sinus pain", "sinusitis"]),
    ("Dermatological", ["rash", "allergic reaction", "anaphylaxis", "hives", "pruritus", "itching", "ulcer"]),
    ("Constitutional", ["fatigue", "malaise", "weakness generalized", "failure to thrive", "weight loss",
                        "unresponsive", "lethargy"]),
    ("Transfer/Admin", ["transfer", "medication refill", "follow up", "referral", "catheter", "tube", "foley"]),
]
HARD_OVERRIDE_PATTERNS = [
    (r"\bchest pain\b", "Cardiac"), (r"\bchest pressure\b", "Cardiac"),
    (r"\bshortness of breath\b", "Respiratory"), (r"\bshortness breath\b", "Respiratory"),
    (r"\bbreath shortness\b", "Respiratory"), (r"\bdyspnea\b", "Respiratory"),
    (r"\bsuicidal ideation\b", "Psychiatric/MH"), (r"\bhomicidal ideation\b", "Psychiatric/MH"),
    (r"\babdominal pain\b", "GI/Abdominal"), (r"\babd pain\b", "GI/Abdominal"),
    (r"\bback pain\b", "Musculoskeletal"), (r"\bheadache\b", "Neurological"), (r"\bseizure\b", "Neurological"),
    (r"\bstroke\b", "Neurological"), (r"\bsyncope\b", "Neurological"), (r"\bdizziness\b", "Neurological"),
    (r"\baltered mental status\b", "Neurological"), (r"\bsubdural hematoma\b", "Neurological"),
    (r"\bfall\b", "Trauma/Injury"), (r"\bmotor vehicle accident\b", "Trauma/Injury"),
    (r"\bgastrointestinal bleeding\b", "GI/Abdominal"), (r"\bvaginal bleeding\b", "Genitourinary"),
    (r"\bflank pain\b", "Genitourinary"), (r"\bhematuria\b", "Genitourinary"),
    (r"\burinary tract infection\b", "Genitourinary"), (r"\bhyperglycemia\b", "Endocrine/Metabolic"),
    (r"\bhypoglycemia\b", "Endocrine/Metabolic"), (r"\bdiabetic ketoacidosis\b", "Endocrine/Metabolic"),
    (r"\banemia\b", "Hematology/Oncology"), (r"\balcohol intoxication\b", "Substance/Tox"),
    (r"\bdrug overdose\b", "Substance/Tox"), (r"\bfever\b", "Infectious"), (r"\brash\b", "Dermatological"),
    (r"\ballergic reaction\b", "Dermatological"),
]
OTHER = "Other/Unclassified"
CORE13 = ["GI/Abdominal", "Cardiac", "Neurological", "Trauma/Injury", "Respiratory", "Musculoskeletal",
          "Psychiatric/MH", "Infectious", "Genitourinary", "Substance/Tox", "Dermatological",
          "Endocrine/Metabolic", "Hematology/Oncology"]
HARD = [(re.compile(p, re.IGNORECASE), lab, p) for p, lab in HARD_OVERRIDE_PATTERNS]


def old_rules(text):                      # apply_cedis_rules: plain substring, first rule in list order
    if not text:
        return None, None
    for label, pats in CEDIS_SYSTEM_RULES_V4:
        for p in pats:
            if p in text:
                return label, p
    return None, None


def old_hard(text):                       # apply_hard_override: first pattern in list order
    if not text:
        return None, None
    for rx, label, p in HARD:
        if rx.search(text):
            return label, p
    return None, None


# word-boundary versions (used only to describe the complaints, not to reproduce the old mapping)
# a pattern must start and end at a word boundary; a plural "s"/"es" is allowed
# ("hallucinations" matches "hallucination", "facility" does not match "ili")
def wb(p):
    return r"(?<![a-z0-9])" + re.escape(p) + r"(?:e?s)?(?![a-z0-9])"


WB = [(label, [re.compile(wb(p)) for p in pats], pats) for label, pats in CEDIS_SYSTEM_RULES_V4]
WB_CAT = [(label, re.compile("|".join(wb(p) for p in pats))) for label, pats in CEDIS_SYSTEM_RULES_V4]


def own_label_wb(text):
    """The encounter's own complaint, labelled by itself: hard markers first, then the
    rule list with word boundaries (same order as the old code)."""
    if not text:
        return None
    lab, _ = old_hard(text)
    if lab:
        return lab
    t = text.lower()
    for label, rx in WB_CAT:
        if rx.search(t):
            return label
    return None


def categories_wb(text):
    if not text:
        return set()
    t = text.lower()
    s = {label for label, rx in WB_CAT if rx.search(t)}
    s |= {lab for rx, lab, _ in HARD if rx.search(text)}
    return s


# ============================================================================= A. manifest
t0 = time.time()
fx_path = freeze(SRC_FIXED)
v5_path = freeze(SRC_V5, required=False)
if v5_path is None:
    # the fixed file carries the BERTopic columns unchanged (cc_topic, chiefcomplaint_proc), so the
    # audit can run from it alone; the v5 file is only needed to show the two files agree
    log(f"note: {SRC_V5.name} not found; topics and complaint texts are read from {SRC_FIXED.name}")
    v5_path = fx_path
log("=" * 78)
log("STEP 0  audit of the old CEDIS mapping (read-only)")
log("=" * 78)
manifest = {}
for p in dict.fromkeys([v5_path, fx_path]):
    sch = pl.read_parquet_schema(p)
    n = pl.scan_parquet(p).select(pl.len()).collect().item()
    nu = pl.scan_parquet(p).select(pl.col("stay_id").n_unique()).collect().item()
    manifest[p.name] = {"sha256": sha256(p), "bytes": p.stat().st_size, "rows": n, "unique_stay_id": nu,
                        "columns": {k: str(v) for k, v in sch.items()}}
    log(f"{p.name}: {n:,} rows, {nu:,} unique stay_id, sha256 {manifest[p.name]['sha256'][:16]}...")
    log(f"   columns: {', '.join(sch.keys())}")
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")

v5 = pl.read_parquet(v5_path, columns=["stay_id", "cc_topic", "chiefcomplaint_proc"])
fx = pl.read_parquet(fx_path, columns=["stay_id", "cc_topic", "cc_system", "cc_system_orig", "cc_system_confidence"])
assert v5["stay_id"].n_unique() == len(v5), "duplicate stay_id in v5"
assert fx["stay_id"].n_unique() == len(fx), "duplicate stay_id in fixed"

topics = v5["cc_topic"].to_list()
texts = v5["chiefcomplaint_proc"].to_list()
N = len(v5)
n_topics = len(set(topics) - {-1})
noise_rows = sum(1 for t in topics if t == -1)
uniq = {}
for t, x in zip(topics, texts):
    uniq.setdefault(x, t)
noise_uniq = sum(1 for t in uniq.values() if t == -1)
log("")
log(f"BERTopic output: {n_topics} topics (excluding -1)")
log(f"  noise by encounter        : {noise_rows:,}/{N:,} = {noise_rows / N:.4f}")
log(f"  noise by unique text      : {noise_uniq:,}/{len(uniq):,} = {noise_uniq / len(uniq):.4f}")
log(f"  null complaint text       : {sum(1 for x in texts if x is None):,}")
log("  (for Table S2 / Methods: the grid search reported 169 topics and noise ratio 0.4674 for the")
log("   selected configuration; the Methods state 102 topics and 65.4% noise)")

# ============================================================================= B. reproduce
log("")
log("-" * 78)
log("B. Reproduce the old mapping")
counters = defaultdict(Counter)                 # insertion order = row order, as in the old code
for t, x in zip(topics, texts):
    if t != -1:
        counters[t][x] += 1
topic_label, topic_conf, topic_fire = {-1: OTHER}, {-1: "noise"}, {}
for tid in sorted(counters):
    top = counters[tid].most_common(10)
    rep = " | ".join(c for c, _ in top).lower()
    lab, pat = old_hard(rep)
    stage = "hard override on concatenated top-10"
    if lab is None:
        lab, pat = old_rules(rep)
        stage = "rule list on concatenated top-10"
    if lab is None:
        topic_label[tid], topic_conf[tid] = OTHER, "low"
        topic_fire[tid] = ("no rule matched", None, None, None)
        continue
    topic_label[tid] = lab
    topic_conf[tid] = "high" if stage.startswith("hard") else "medium"
    rank = None
    for i, (c, k) in enumerate(top, 1):                   # which phrase carried the matching pattern
        c_l = (c or "").lower()
        hit = re.search(pat, c_l, re.IGNORECASE) if stage.startswith("hard") else (pat in c_l)
        if hit:
            rank = (i, c, k)
            break
    topic_fire[tid] = (stage, pat, rank, top)

old_final, old_conf = [], []
for t, x in zip(topics, texts):
    tl = topic_label.get(t, OTHER)
    h, _ = old_hard(x) if isinstance(x, str) else (None, None)
    old_final.append(h if h else tl)
    old_conf.append(topic_conf.get(t, "low"))
rep = v5.select("stay_id").with_columns(pl.Series("repro", old_final), pl.Series("repro_conf", old_conf))
cmp_ = fx.join(rep, on="stay_id", how="inner")
agree = (cmp_["cc_system"] == cmp_["repro"]).sum()
agree_c = (cmp_["cc_system_confidence"] == cmp_["repro_conf"]).sum()
log(f"rows joined: {len(cmp_):,} of {len(fx):,}")
log(f"cc_system reproduced          : {agree:,}/{len(cmp_):,} ({agree / len(cmp_):.4%})")
log(f"cc_system_confidence reproduced: {agree_c:,}/{len(cmp_):,} ({agree_c / len(cmp_):.4%})")
if agree != len(cmp_):
    log("  WARNING: the verbatim copy does not reproduce the fixed file exactly; the fixed file was made")
    log("  by a different version of the code. The audit below still describes the fixed file's labels.")
    diff = cmp_.filter(pl.col("cc_system") != pl.col("repro")).group_by(["cc_system", "repro"]).len().sort("len", descending=True)
    for a, b, n in diff.head(15).iter_rows():
        log(f"    fixed {a:<22} reproduced {b:<22} {sup(n)}")

# ============================================================================= C. topic audit
log("")
log("-" * 78)
log("C. Topic audit")
own_cache = {}
for x in uniq:
    own_cache[x] = own_label_wb(x)
final_by_topic = defaultdict(Counter)
fx_map = dict(zip(fx["stay_id"].to_list(), fx["cc_system"].to_list()))
for sid, t in zip(v5["stay_id"].to_list(), topics):
    final_by_topic[t][fx_map.get(sid)] += 1

rows_t, rows_p = [], []
for tid in sorted(counters):
    cnt = counters[tid]
    n = sum(cnt.values())
    top = cnt.most_common(10)
    stage, pat, rank, _ = topic_fire[tid]
    w = Counter()
    for x, k in cnt.items():
        w[own_cache.get(x) or "no rule match"] += k
    plur, plur_n = w.most_common(1)[0]
    top1, top1_n = top[0]
    top1_lab = own_cache.get(top1) or "no rule match"
    agree_n = w.get(topic_label[tid], 0)
    fin = ", ".join(f"{k} {v / n:.0%}" for k, v in final_by_topic[tid].most_common(3))
    rows_t.append({
        "topic": tid, "n": n, "old_topic_label": topic_label[tid], "old_confidence": topic_conf[tid],
        "fired_by": stage, "fired_pattern": pat or "",
        "carrier_rank": rank[0] if rank else "", "carrier_phrase": phrase(rank[1], rank[2]) if rank else "",
        "carrier_n": sup(rank[2]) if rank else "", "carrier_share": round(rank[2] / n, 4) if rank else "",
        "top1_phrase": phrase(top1, top1_n), "top1_share": round(top1_n / n, 4), "top1_own_label": top1_lab,
        "top10_share": round(sum(k for _, k in top) / n, 4),
        "weighted_plurality_label": plur, "weighted_plurality_share": round(plur_n / n, 4),
        "share_own_label_equals_topic_label": round(agree_n / n, 4),
        "share_no_rule_match": round(w.get("no rule match", 0) / n, 4),
        "final_label_top3": fin,
        "FLAG_dominant_phrase_disagrees": (top1_n / n >= 0.8 and top1_lab not in ("no rule match", topic_label[tid])),
        "FLAG_plurality_disagrees": (plur != "no rule match" and plur != topic_label[tid]),
    })
    for i, (c, k) in enumerate(top, 1):
        rows_p.append({"topic": tid, "rank": i, "phrase": phrase(c, k), "n": sup(k), "share": round(k / n, 4),
                       "own_label": own_cache.get(c) or "no rule match",
                       "carried_the_topic_label": bool(rank and rank[0] == i)})
ta = pl.DataFrame(rows_t)
ta.write_csv(OUT / "topic_audit.csv")
pl.DataFrame(rows_p).write_csv(OUT / "topic_top10.csv")
n_flag1 = ta.filter(pl.col("FLAG_dominant_phrase_disagrees"))
n_flag2 = ta.filter(pl.col("FLAG_plurality_disagrees"))
log(f"topics: {len(ta)}")
log(f"  dominant phrase (>=80% of topic) labels differently from the topic : {len(n_flag1)} topics, "
    f"{n_flag1['n'].sum():,} encounters")
log(f"  frequency-weighted plurality label differs from the topic label   : {len(n_flag2)} topics, "
    f"{n_flag2['n'].sum():,} encounters")
log("  topic label by where it came from:")
for k, n in ta.group_by("fired_by").agg(pl.col("n").sum()).sort("n", descending=True).iter_rows():
    log(f"    {k:<40} {n:>9,} encounters")
car = ta.filter(pl.col("carrier_rank").cast(pl.Utf8).is_in(["2", "3", "4", "5", "6", "7", "8", "9", "10"]))
log(f"  topic label carried by a phrase that is NOT the topic's most frequent: {len(car)} topics, "
    f"{car['n'].sum():,} encounters")
for tid in AUDIT_TOPICS:
    r = ta.filter(pl.col("topic") == tid)
    if len(r) == 0:
        log(f"  topic {tid}: not present")
        continue
    r = r.row(0, named=True)
    log(f"  topic {tid}: n={r['n']:,}; topic label {r['old_topic_label']} ({r['fired_by']}, pattern "
        f"'{r['fired_pattern']}', carried by rank {r['carrier_rank']} phrase, share {r['carrier_share']}); "
        f"top phrase '{r['top1_phrase']}' {r['top1_share']:.1%} -> own label {r['top1_own_label']}")

# ============================================================================= D. encounters
log("")
log("-" * 78)
log("D. Each encounter's own complaint vs the label it received (fixed file)")
own_df = pl.DataFrame({"chiefcomplaint_proc": [k for k in own_cache if k is not None],
                       "own": [own_cache[k] for k in own_cache if k is not None]},
                      schema={"chiefcomplaint_proc": pl.Utf8, "own": pl.Utf8})
d = (v5.join(fx.select(["stay_id", "cc_system", "cc_system_confidence"]), on="stay_id", how="inner")
     .join(own_df, on="chiefcomplaint_proc", how="left")
     .with_columns(pl.col("own").fill_null("no rule match")))
x = d.group_by(["cc_system", "own"]).len()
x.with_columns(pl.col("len").map_elements(sup, return_dtype=pl.Utf8).alias("n")).drop("len") \
 .sort(["cc_system", "own"]).write_csv(OUT / "final_vs_own.csv")
log(f"{'received label':<22} {'n':>9} {'own=received':>13} {'own=other cat':>14} {'no rule match':>14}")
for cat in CORE13 + ["ENT/Eye", "Constitutional", "Transfer/Admin", OTHER]:
    s = x.filter(pl.col("cc_system") == cat)
    n = s["len"].sum()
    if n == 0:
        log(f"{cat:<22} {0:>9}")
        continue
    same = s.filter(pl.col("own") == cat)["len"].sum()
    nom = s.filter(pl.col("own") == "no rule match")["len"].sum()
    log(f"{cat:<22} {n:>9,} {same / n:>13.1%} {(n - same - nom) / n:>14.1%} {nom / n:>14.1%}")

ex = []
for cat in CORE13:
    s = (d.filter((pl.col("cc_system") == cat) & (pl.col("own") != cat) & (pl.col("own") != "no rule match"))
         .group_by(["chiefcomplaint_proc", "own"]).len().sort("len", descending=True).head(15))
    for txt, own, n in s.iter_rows():
        if n >= MIN_CELL:
            ex.append({"received": cat, "own_label": own, "phrase": phrase(txt, n), "n": n})
pl.DataFrame(ex).write_csv(OUT / "conflict_examples.csv")

# multi-category complaints
mm = Counter()
pairs = Counter()
cnt_text = Counter(texts)
for txt, k in cnt_text.items():
    s = categories_wb(txt)
    mm[len(s)] += k
    if len(s) >= 2:
        pairs[" + ".join(sorted(s))] += k
log("")
log("complaints matching several categories (word-boundary rules, all 16 categories):")
for m_, k in sorted(mm.items()):
    log(f"  {m_} categories: {k:,} encounters ({k / N:.1%})")
pl.DataFrame([{"categories": p, "n": sup(k)} for p, k in pairs.most_common(40)]).write_csv(OUT / "multi_match.csv")

# substring false matches
sub_rows = []
tok_re = re.compile(r"[a-z0-9]+")
for label, rxs, pats in WB:
    for rx, p in zip(rxs, pats):
        n_sub, hosts = 0, Counter()
        for txt, k in cnt_text.items():
            if not txt:
                continue
            t = txt.lower()
            if p in t and not rx.search(t):
                n_sub += k
                for tok in tok_re.findall(t):
                    if p in tok and tok != p:
                        hosts[tok] += k
        if n_sub:
            sub_rows.append({"category": label, "pattern": p, "encounters_substring_only": sup(n_sub),
                             "host_words": "; ".join(f"{w} ({sup(c)})" for w, c in hosts.most_common(5)),
                             "_n": n_sub})
sub_df = (pl.DataFrame(sub_rows).sort("_n", descending=True) if sub_rows
          else pl.DataFrame(schema={"category": pl.Utf8, "pattern": pl.Utf8, "encounters_substring_only": pl.Utf8,
                                    "host_words": pl.Utf8, "_n": pl.Int64}))
sub_df.drop("_n").write_csv(OUT / "substring_only.csv")
log("")
log("patterns that match inside another word (old substring rule), top 12:")
for r in sub_df.head(12).iter_rows(named=True):
    log(f"  {r['category']:<20} '{r['pattern']}': {r['_n']:,} encounters  e.g. {r['host_words'][:70]}")

# ============================================================================= E. noise coverage
log("")
log("-" * 78)
log("E. HDBSCAN noise")
nz = d.filter(pl.col("cc_topic") == -1)
assigned = nz.filter(pl.col("cc_system").is_in(CORE13))
left = nz.filter(~pl.col("cc_system").is_in(CORE13))
log(f"noise encounters: {len(nz):,}; assigned to a 13-group by the hard override: {len(assigned):,}; "
    f"left unmapped: {len(left):,}")
log("own label of the unmapped noise encounters under the word-boundary rule list:")
for own, n in left.group_by("own").len().sort("len", descending=True).iter_rows():
    log(f"  {own:<22} {n:>9,} ({n / len(left):.1%})")
top_noise = left.group_by(["chiefcomplaint_proc", "own"]).len().sort("len", descending=True).head(60)
pl.DataFrame([{"phrase": phrase(t, n), "own_label": o, "n": sup(n)} for t, o, n in top_noise.iter_rows()]) \
  .write_csv(OUT / "noise_coverage.csv")

# ============================================================================= F. Psych/MH
log("")
log("-" * 78)
log("F. Composition of the Psychiatric/MH group (fixed file)")
FLAGS = {
    "suicidal": r"suicid|\bsi\b",
    "homicidal": r"homicid|\bhi\b",
    "self_harm": r"self[ -]?harm|self[ -]?inflict|\bcutting\b",
    "overdose_ingestion": r"overdose|\bod\b|ingest",
    "mental_health_term": r"depress|anxi|psych|halluc|paranoi|bipolar|schizo|mania|manic|agitat|panic|behavio|"
                          r"mental|catatoni|delusion|ptsd|\bmh\b",
}
ps = d.filter(pl.col("cc_system") == "Psychiatric/MH").with_columns(
    [pl.col("chiefcomplaint_proc").str.to_lowercase().str.contains(rx).fill_null(False).alias(k)
     for k, rx in FLAGS.items()])
comb = ps.group_by(list(FLAGS)).len().sort("len", descending=True)
comb.with_columns(pl.col("len").map_elements(sup, return_dtype=pl.Utf8).alias("n")).drop("len") \
    .write_csv(OUT / "psych_composition.csv")
none = ps.filter(~pl.any_horizontal(list(FLAGS)))
log(f"Psychiatric/MH encounters: {len(ps):,}")
for k in FLAGS:
    log(f"  {k:<20} {ps[k].sum():>8,} ({ps[k].mean():.1%})")
log(f"  none of these terms  {len(none):>8,} ({len(none) / max(len(ps), 1):.1%})")
tn = none.group_by(["chiefcomplaint_proc", "own"]).len().sort("len", descending=True).head(30)
pl.DataFrame([{"phrase": phrase(t, n), "own_label": o, "n": sup(n)} for t, o, n in tn.iter_rows()]) \
  .write_csv(OUT / "psych_no_mh_term_examples.csv")

log("")
log(f"done in {time.time() - t0:.0f} s. Send the folder {OUT} (aggregate only).")
(OUT / "step00_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
