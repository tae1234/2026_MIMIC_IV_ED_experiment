"""
================================================================================
STEP 1a -- CEDIS mapping v2 (encounter-first)                 step01a_cedis_mapping.py

PyCharm: press Run. Self-contained. Uses no outcome, model or test-set information.
The unit tests at the top run first; the script stops if any of them fails.

Rule (candidate B, decided 2026-12-07; revised after review the same day)
  1. Each encounter's own complaint (chiefcomplaint_proc) is matched against the CEDIS
     dictionary of the original pipeline (03_reassign_cedis.py): same terms, same order,
     word boundaries (a plural s/es is allowed).
  2. Negation: a term is ignored when a negation cue (no, not, non, denies, denied,
     without, w/o, negative, neg) precedes it in the same clause (clauses are split at
     , ; .). "dysuria without fever" -> Genitourinary; "no suicidal ideation" -> none.
  3. Longest match: a term lying inside a longer matched term is ignored
     ("weakness" inside "weakness generalized" -> Constitutional, not Neurological).
  4. Precedence among the remaining terms (unchanged from the original code): the 34
     priority markers in their list order, then the categories in their list order.
     All categories matched are stored; 2+ categories = ambiguous (frequency reported).
  4b. Trauma-mechanism rule (only resolves Musculoskeletal vs Trauma/Injury): if precedence
     gives Musculoskeletal and the complaint also names a current injury mechanism (fall,
     motor vehicle accident/collision, mvc, mva, pedestrian struck, assault) that is neither
     negated nor marked as history (history of, h/o, hx, prior, previous), the encounter is
     Trauma/Injury ("back pain, status post fall" -> Trauma/Injury, as "hip pain, status post
     fall" already was). Any other winning category is left unchanged. A mechanism marked as
     history is also dropped before precedence ("r hip pain, hx of fall" -> Musculoskeletal);
     added after the code audit of 2026-12-07, it changes 0 of 425,065 labels in MIMIC-IV-ED.
  5. Added terms: spelling and abbreviation variants of dictionary terms only, each placed
     directly after the term it varies (same category, same precedence). No new clinical
     concept is added.
  5b. Moved terms: "abnormal laboratory result" and "abnormal labs" (with their variants) are
     moved from Hematology/Oncology to a non-analysed category "Abnormal test result",
     placed last in precedence, so that any clinical term in the same complaint decides
     ("abnormal labs, anemia" -> Hematology/Oncology; "abnormal labs" alone -> not analysed).
     An abnormal result is a reason for referral, not a haematological or oncological complaint.
  6. If no term matches, the encounter takes its BERTopic topic's label: the
     frequency-weighted plurality of the members' own labels if it covers MORE than 50% of
     the topic (strict majority, so ties cannot occur). Noise (-1) has no topic label.
     Topic labels use the text of all encounters (as the unsupervised topic model did);
     no outcome or split information is used. A complaint whose only dictionary terms were
     negated does not take a topic label (it stays unmapped).
  7. Otherwise unmapped. ENT/Eye, Constitutional, Transfer/Admin and Abnormal test result are
     mapped but are not among the 13 analysed subgroups.

Input : H:\\phenotype3\\work\\frozen\\ed_triage_with_topics_v5_fixed.parquet (unchanged, read-only)
Output: WORK/cedis_v2.parquet  (row-level, never share). Columns: subject_id, stay_id, cc_topic,
        chiefcomplaint_proc, cc_system, cc_source, cc_term, cc_categories, cc_n_categories,
        cc_ambiguous, cc_negation, cc_system_old, mapping_version
        docs/cedis_codebook_v2.md (shareable)
        OUT/step01a/ aggregate, for internal review (1-9 -> "<10"; phrases only if used by
        >= 10 encounters). Tables for publication get complementary suppression in STEP 7.
================================================================================
"""
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
import os
from pathlib import Path

import polars as pl

# ----------------------------------------------------------------------------- settings
ROOT = Path(os.environ.get("STEP_ROOT", r"H:\phenotype3"))
FIXED = ROOT / "work" / "frozen" / "ed_triage_with_topics_v5_fixed.parquet"
WORK = ROOT / "work"
DOCS = ROOT / "docs"
OUT = ROOT / "outputs" / "step01a"
MAPPING_VERSION = "cedis_v2_2026-12-07e"
TOPIC_MIN_SHARE = 0.50       # strict: share must be > 0.50
MIN_CELL = 10
# ----------------------------------------------------------------------------------------
LOG = []


def log(m=""):
    print(m, flush=True)
    LOG.append(str(m))


def sup(n):
    n = int(n)
    return f"<{MIN_CELL}" if 0 < n < MIN_CELL else str(n)


# ============================================================================= dictionary
# Terms and order identical to 03_reassign_cedis.py (CEDIS_SYSTEM_RULES_V4, HARD_OVERRIDE_PATTERNS).
RULES = [
    ("Psychiatric/MH", ["suicidal ideation", "suicidal", "homicidal ideation", "homicidal", "psychosis", "psychotic",
                        "depression", "depressive", "hallucination", "hallucinating", "panic attack", "anxiety",
                        "psychiatric", "mental health crisis"]),
    ("Substance/Tox", ["alcohol intoxication", "alcohol", "etoh", "drug overdose", "overdose", "toxic ingestion",
                       "intoxication", "withdrawal"]),
    ("Endocrine/Metabolic", ["hyperglycemia", "hypoglycemia", "diabetic ketoacidosis", "dka", "dehydration",
                             "electrolyte", "thyroid", "adrenal"]),
    ("Hematology/Oncology", ["anemia", "anaemia", "coagulation",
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
    # moved here from Hematology/Oncology in v2 (not analysed; last in precedence)
    ("Abnormal test result", ["abnormal laboratory result", "abnormal labs"]),
]
MOVED_TERMS = {"abnormal laboratory result": "Hematology/Oncology", "abnormal labs": "Hematology/Oncology"}
PRIORITY = [("chest pain", "Cardiac"), ("chest pressure", "Cardiac"), ("shortness of breath", "Respiratory"),
            ("shortness breath", "Respiratory"), ("breath shortness", "Respiratory"), ("dyspnea", "Respiratory"),
            ("suicidal ideation", "Psychiatric/MH"), ("homicidal ideation", "Psychiatric/MH"),
            ("abdominal pain", "GI/Abdominal"), ("abd pain", "GI/Abdominal"), ("back pain", "Musculoskeletal"),
            ("headache", "Neurological"), ("seizure", "Neurological"), ("stroke", "Neurological"),
            ("syncope", "Neurological"), ("dizziness", "Neurological"), ("altered mental status", "Neurological"),
            ("subdural hematoma", "Neurological"), ("fall", "Trauma/Injury"),
            ("motor vehicle accident", "Trauma/Injury"), ("gastrointestinal bleeding", "GI/Abdominal"),
            ("vaginal bleeding", "Genitourinary"), ("flank pain", "Genitourinary"), ("hematuria", "Genitourinary"),
            ("urinary tract infection", "Genitourinary"), ("hyperglycemia", "Endocrine/Metabolic"),
            ("hypoglycemia", "Endocrine/Metabolic"), ("diabetic ketoacidosis", "Endocrine/Metabolic"),
            ("anemia", "Hematology/Oncology"), ("alcohol intoxication", "Substance/Tox"),
            ("drug overdose", "Substance/Tox"), ("fever", "Infectious"), ("rash", "Dermatological"),
            ("allergic reaction", "Dermatological")]

# Added terms (from the STEP 0b list of frequent unmatched phrases), keyed by the dictionary
# term they vary. Each takes that term's place: same category, and in the priority list if it is.
SPELLING_VARIANTS = {        # same term, different spelling, abbreviation or abbreviation expansion
    "motor vehicle accident": ["motor vehicle collision"],
    "pedestrian struck": ["ped struck"],
    "psychiatric": ["psych"],
    "gastrointestinal bleeding": ["gastrointestinal bleed"],
    "abd pain": ["abdo pain"],
    "altered mental status": ["altered ms", "ms changes", "mental status changes"],
    "dizziness": ["dizzyness"],
    "lightheaded": ["lightheadedness"],
    "chest pain": ["c/p"],
    "palpitations": ["palpatations"],
    "respiratory distress": ["resp distress"],
    "abscess": ["abcess"],
    "allergic reaction": ["allergic rxn"],
    "vaginal bleeding": ["vag bleeding"],
    "abnormal labs": ["abnl labs", "abnormal lab values"],
    "weakness generalized": ["generalized weakness", "general weakness"],
    "visual changes": ["vision changes"],
    "cva": ["cerebrovascular accident"],
}
# Not added (narrower or lay terms, i.e. different clinical concepts; they stay unmapped unless
# their topic has a label): brbpr, melena, hematemesis, coffee ground emesis, stemi, nstemi,
# hyperkalemia, hyponatremia, passed out, altered level of consciousness, blurred vision.
CORE13 = ["GI/Abdominal", "Cardiac", "Neurological", "Trauma/Injury", "Respiratory", "Musculoskeletal",
          "Psychiatric/MH", "Infectious", "Genitourinary", "Substance/Tox", "Dermatological",
          "Endocrine/Metabolic", "Hematology/Oncology"]
UNMAPPED = "Unmapped"
ALL_TERMS = {t for _, ts in RULES for t in ts}
bad = [k for k in SPELLING_VARIANTS if k not in ALL_TERMS]
assert not bad, f"keys not in the dictionary: {bad}"
ADDED = {k: SPELLING_VARIANTS.get(k, []) for k in ALL_TERMS}
VARIANT_OF = {v: k for k, vs in ADDED.items() for v in vs}


def expand(terms):
    out = []
    for t in terms:
        out += [t] + ADDED.get(t, [])
    return out


def wb(p):
    return re.compile(r"(?<![a-z0-9])" + re.escape(p) + r"(?:e?s)?(?![a-z0-9])")


# (regex, term, category, rank); rank orders precedence: priority markers first, then categories
TERMS = []
rank = 0
for t, cat in PRIORITY:
    for v in [t] + ADDED.get(t, []):
        TERMS.append((wb(v), v, cat, rank))
        rank += 1
for cat, terms in RULES:
    for v in expand(terms):
        TERMS.append((wb(v), v, cat, rank))
        rank += 1
N_PRIORITY = sum(1 + len(ADDED.get(p, [])) for p, _ in PRIORITY)
MECHANISM = {"fall", "motor vehicle accident", "motor vehicle collision", "mvc", "mva", "pedestrian struck",
             "ped struck", "assault"}
HISTORY = re.compile(r"(?<![a-z0-9])(history of|h/o|hx of|hx|prior|previous)(?![a-z0-9])")
NEG = re.compile(r"(?<![a-z0-9])(no|not|non|denies|denied|denying|without|w/o|negative|neg)(?![a-z0-9])")
CLAUSE = re.compile(r"[,;.]")


def analyse(text, use_negation=True, use_mechanism_rule=True):
    """Returns (category, source, term, categories, negated_any)."""
    if not text:
        return None, None, None, (), False
    t = text.lower()
    bounds = [0] + [m.end() for m in CLAUSE.finditer(t)]
    hits = []
    for rx, term, cat, rk in TERMS:
        for m in rx.finditer(t):
            hits.append((m.start(), m.end(), term, cat, rk))
    if not hits:
        return None, None, None, (), False
    negated = False
    if use_negation:
        keep = []
        for h in hits:
            cs = max(b for b in bounds if b <= h[0])
            if NEG.search(t, cs, h[0]):
                negated = True
            elif use_mechanism_rule and h[2] in MECHANISM and HISTORY.search(t, cs, h[0]):
                continue    # historical injury mechanism ("hx of fall") is not a current mechanism (audit P1-B)
            else:
                keep.append(h)
        hits = keep
    # longest match: drop a hit lying inside a longer hit
    hits = [h for h in hits if not any(o[0] <= h[0] and h[1] <= o[1] and (o[1] - o[0]) > (h[1] - h[0])
                                       for o in hits)]
    if not hits:
        return None, None, None, (), negated
    best = min(hits, key=lambda h: h[4])
    src = "priority marker" if best[4] < N_PRIORITY else "dictionary term"
    cats_ = tuple(sorted({h[3] for h in hits}))
    if use_mechanism_rule and best[3] == "Musculoskeletal":
        for h in sorted(hits, key=lambda h: h[4]):
            if h[2] in MECHANISM:
                cs = max(b for b in bounds if b <= h[0])
                if not HISTORY.search(t, cs, h[0]):
                    return "Trauma/Injury", "trauma-mechanism rule", h[2], cats_, negated
    return best[3], src, best[2], cats_, negated


# ============================================================================= unit tests
TESTS = [  # (complaint, expected cc_system; None = unmapped by its own text)
    ("no suicidal ideation", None),                 # negation
    ("denies chest pain", None),
    ("no fever", None),
    ("denies depression, laceration", "Trauma/Injury"),
    ("dysuria without fever", "Genitourinary"),
    ("dysuria w/o fever", "Genitourinary"),
    ("head injury, no loc", "Trauma/Injury"),
    ("generalized weakness", "Constitutional"),     # longest match
    ("weakness generalized", "Constitutional"),
    ("general weakness", "Constitutional"),
    ("weakness", "Neurological"),
    ("laceration", "Trauma/Injury"),                # old topic-propagation errors
    ("l shoulder pain", "Musculoskeletal"),
    ("r hip pain", "Musculoskeletal"),
    ("anxiety", "Psychiatric/MH"),
    ("suicidal ideation, chest pain", "Cardiac"),   # precedence: priority-marker order
    ("chest pain, suicidal ideation", "Cardiac"),
    ("drug overdose, suicidal ideation", "Psychiatric/MH"),
    ("l knee pain, status post fall", "Trauma/Injury"),
    ("periumbilical pain", None),                   # word boundaries: 'ili'
    ("l shoulder dislocation", None),               # 'loc'
    ("heartburn", None),                            # 'burn'
    ("car crash", None),                            # 'rash'
    ("noncardiac chest pain", "Cardiac"),
    ("hallucinations", "Psychiatric/MH"),           # plural
    ("presyncope", "Neurological"),
    ("nausea and vomiting", "GI/Abdominal"),
    ("motor vehicle collision", "Trauma/Injury"),   # spelling/abbreviation variants
    ("ped struck", "Trauma/Injury"),
    ("psych evaluation", "Psychiatric/MH"),
    ("c/p, dyspnea", "Cardiac"),
    ("rule out cerebrovascular accident", "Neurological"),
    ("abnormal labs", "Abnormal test result"),      # moved out of Hematology/Oncology
    ("abnl labs", "Abnormal test result"),
    ("abnormal labs, anemia", "Hematology/Oncology"),
    ("abnormal labs, nausea and vomiting", "GI/Abdominal"),
    ("abdominal pain, transfer", "GI/Abdominal"),
    ("back pain, status post fall", "Trauma/Injury"),          # trauma-mechanism rule
    ("lower back pain, status post fall", "Trauma/Injury"),
    ("back pain, motor vehicle collision", "Trauma/Injury"),
    ("back pain, assault", "Trauma/Injury"),
    ("back pain", "Musculoskeletal"),
    ("l hip pain", "Musculoskeletal"),
    ("back pain, no fall", "Musculoskeletal"),                 # negated mechanism
    ("back pain, hx of fall", "Musculoskeletal"),              # historical mechanism
    ("back pain, history of falls", "Musculoskeletal"),
    ("r hip pain, hx of fall", "Musculoskeletal"),             # historical mechanism removed before precedence
    ("hip pain, status post fall", "Trauma/Injury"),
    ("chest pain, back pain, status post fall", "Cardiac"),    # other winning category untouched
    ("suicidal ideation, back pain, status post fall", "Psychiatric/MH"),
    ("headache, status post fall", "Neurological"),
    ("status post fall, syncope", "Neurological"),
    ("brbpr", None),                                # different concepts: not added
    ("hyperkalemia", None),
    ("stemi", None),
]
fails = []
for txt, exp in TESTS:
    got = analyse(txt)[0]
    if got != exp:
        fails.append(f"  '{txt}': got {got}, expected {exp}")
log("=" * 78)
log(f"STEP 1a  CEDIS mapping {MAPPING_VERSION}")
log("=" * 78)
log(f"unit tests: {len(TESTS) - len(fails)}/{len(TESTS)} passed")
if fails:
    for f in fails:
        log(f)
    raise SystemExit("unit test failure; nothing written")

# ============================================================================= map
for d in (OUT, DOCS):
    d.mkdir(parents=True, exist_ok=True)
for f in OUT.glob("*"):            # outputs of earlier versions of this script
    if f.is_file():
        f.unlink()
t0 = time.time()
df = pl.read_parquet(FIXED, columns=["subject_id", "stay_id", "cc_topic", "chiefcomplaint_proc", "cc_system"])
assert df["stay_id"].n_unique() == len(df), "duplicate stay_id"
N = len(df)
texts, topics = df["chiefcomplaint_proc"].to_list(), df["cc_topic"].to_list()
oldn = [o if o != "Other/Unclassified" else UNMAPPED for o in df["cc_system"].to_list()]
uniq = list(dict.fromkeys(texts))
cache = {x: analyse(x) for x in uniq}
cache_noneg = {x: analyse(x, use_negation=False)[0] for x in uniq}
log(f"{N:,} encounters, {len(uniq):,} unique complaint texts")

tc = defaultdict(Counter)
for t, x in zip(topics, texts):
    if t != -1:
        tc[t][cache[x][0] or "none"] += 1
tlabel, tshare = {}, {}
for t, c in tc.items():
    n = sum(c.values())
    lab, k = next(((l, k) for l, k in c.most_common() if l != "none"), (None, 0))
    tlabel[t] = lab if lab and k / n > TOPIC_MIN_SHARE else None
    tshare[t] = k / n
log(f"topic labels: {sum(v is not None for v in tlabel.values())}/{len(tlabel)} topics with a strict majority "
    f"(> {TOPIC_MIN_SHARE:.0%}); purity of labelled topics: min "
    f"{min(tshare[t] for t in tlabel if tlabel[t]):.2f}, median "
    f"{sorted(tshare[t] for t in tlabel if tlabel[t])[sum(v is not None for v in tlabel.values()) // 2]:.2f}")

cc, src, term, cats, neg = [], [], [], [], []
for t, x in zip(topics, texts):
    lab, s, tm, cs, ng = cache[x]
    if lab is None and not ng and t != -1 and tlabel.get(t):
        lab, s, tm, cs = tlabel[t], "topic label", f"topic {t}", (tlabel[t],)
    cc.append(lab or UNMAPPED)
    src.append(s or "unmapped")
    term.append(tm)
    cats.append("|".join(cs))
    neg.append(ng)
n_cat = [len(c.split("|")) if c else 0 for c in cats]

out = df.select(["subject_id", "stay_id", "cc_topic", "chiefcomplaint_proc"]).with_columns(
    pl.Series("cc_system", cc), pl.Series("cc_source", src), pl.Series("cc_term", term),
    pl.Series("cc_categories", cats), pl.Series("cc_n_categories", n_cat, dtype=pl.Int8),
    pl.Series("cc_ambiguous", [k >= 2 for k in n_cat]), pl.Series("cc_negation", neg),
    pl.Series("cc_system_old", oldn),
    pl.lit(MAPPING_VERSION).alias("mapping_version"))
dst = WORK / "cedis_v2.parquet"
out.write_parquet(dst)
h = hashlib.sha256(dst.read_bytes()).hexdigest()
log(f"saved {dst}  sha256 {h}")

# ============================================================================= summaries
log("")
log(f"{'category':<22}{'old':>10}{'v2':>10}{'change':>9}")
rows = []
co, cn = Counter(oldn), Counter(cc)
for c in CORE13 + ["ENT/Eye", "Constitutional", "Transfer/Admin", "Abnormal test result", UNMAPPED]:
    rows.append({"category": c, "old": sup(co[c]), "v2": sup(cn[c])})
    ch = f"{(cn[c] - co[c]) / co[c]:+.0%}" if co[c] else ""
    log(f"{c:<22}{co[c]:>10,}{cn[c]:>10,}{ch:>9}")
t_old, t_new = sum(co[c] for c in CORE13), sum(cn[c] for c in CORE13)
log(f"{'13 subgroups':<22}{t_old:>10,}{t_new:>10,}{(t_new - t_old) / t_old:>+9.0%}")
log(f"{'  share of rows':<22}{t_old / N:>10.1%}{t_new / N:>10.1%}")
pl.DataFrame(rows).write_csv(OUT / "category_counts.csv")

tr = Counter(zip(oldn, cc))
pl.DataFrame([{"old": a, "v2": b, "n": sup(n)} for (a, b), n in sorted(tr.items())]) \
  .write_csv(OUT / "transitions_old_to_v2.csv")
kept = sum(n for (a, b), n in tr.items() if a in CORE13 and a == b)
log(f"old 13-subgroup encounters keeping their subgroup: {kept:,}/{t_old:,} ({kept / t_old:.1%})")

log("")
log("source of the label (13 subgroups)")
sc = Counter((c, s) for c, s in zip(cc, src) if c in CORE13)
srows = []
for c in CORE13:
    tot = sum(v for (a, _), v in sc.items() if a == c)
    srows.append({"category": c, "n": tot, **{s: sup(sc[(c, s)]) for s in
                                               ("priority marker", "dictionary term", "trauma-mechanism rule", "topic label")}})
pl.DataFrame(srows).write_csv(OUT / "mapping_source.csv")
for s in ("priority marker", "dictionary term", "trauma-mechanism rule", "topic label"):
    k = sum(v for (a, b), v in sc.items() if b == s)
    log(f"  {s:<20} {k:>9,} ({k / t_new:.1%})")
log(f"  HDBSCAN noise encounters in the 13 subgroups: "
    f"{sum(1 for t, c in zip(topics, cc) if t == -1 and c in CORE13):,}")

# negation
log("")
nneg = sum(neg)
chg = Counter()
for x, t in zip(texts, topics):
    if x and cache[x][4] and cache[x][0] != cache_noneg[x]:
        chg[(cache_noneg[x] or UNMAPPED, cache[x][0] or UNMAPPED)] += 1
log(f"negation: {nneg:,} encounters ({nneg / N:.2%}) contain a negated dictionary term; "
    f"label changed for {sum(chg.values()):,}")
for (a, b), n in chg.most_common(8):
    log(f"    without negation {a:<20} -> with negation {b:<20} {sup(n):>7}")
negp = Counter(x for x in texts if x and cache[x][4])
pl.DataFrame([{"phrase": x[:80], "n": n, "label": cache[x][0] or UNMAPPED,
               "label_ignoring_negation": cache_noneg[x] or UNMAPPED}
              for x, n in negp.most_common(40) if n >= MIN_CELL]).write_csv(OUT / "negation_examples.csv")

# longest-match effect (generalized weakness)
gw = sum(1 for x in texts if x and cache[x][0] == "Constitutional" and "weakness" in x.lower())
log(f"generalized-weakness phrases now Constitutional (previously Neurological): {gw:,}")
norule = {x: analyse(x, use_mechanism_rule=False)[0] for x in uniq}
moved = Counter((norule[x] or UNMAPPED, cache[x][0] or UNMAPPED) for x in texts if x and norule[x] != cache[x][0])
log(f"trauma-mechanism rule: {sum(moved.values()):,} encounters changed")
for (a, b), n in moved.most_common():
    log(f"    {a:<22} -> {b:<22} {sup(n):>8}")
assert set(moved) <= {("Musculoskeletal", "Trauma/Injury")}, "the trauma-mechanism rule moved other categories"
log("    check: only Musculoskeletal -> Trauma/Injury (OK)")
mrow = Counter(x for x in texts if x and norule[x] != cache[x][0])
pl.DataFrame([{"phrase": x[:80], "n": n} for x, n in mrow.most_common(30) if n >= MIN_CELL]) \
  .write_csv(OUT / "trauma_rule_examples.csv")
nab = sum(1 for c in cc if c == "Abnormal test result")
log(f"abnormal-result complaints now not analysed (previously Hematology/Oncology): {nab:,}")
nfb = sum(1 for x, t in zip(texts, topics) if x and cache[x][0] is None and cache[x][4] and t != -1 and tlabel.get(t))
log(f"negated-only complaints kept out of the topic fallback: {nfb:,}")

# ambiguity (frequency only; precedence decides)
log("")
log("ambiguous complaints (2+ categories after negation and longest match; precedence decides)")
arows = []
for c in CORE13:
    idx = [i for i, x in enumerate(cc) if x == c]
    amb = [i for i in idx if n_cat[i] >= 2]
    top = Counter(cats[i] for i in amb).most_common(3)
    arows.append({"category": c, "n": len(idx), "ambiguous": sup(len(amb)),
                  "share": round(len(amb) / len(idx), 4) if idx else "",
                  "top_combinations": "; ".join(f"{k.replace('|', ' + ')} ({sup(v)})" for k, v in top)})
    log(f"  {c:<22} {len(amb) / max(len(idx), 1):>6.1%}   e.g. {top[0][0].replace('|', ' + ') if top else ''}")
pl.DataFrame(arows).write_csv(OUT / "ambiguity.csv")
amb13 = sum(1 for c, k in zip(cc, n_cat) if c in CORE13 and k >= 2)
log(f"  all 13 subgroups: {amb13:,}/{t_new:,} ({amb13 / t_new:.1%})")

# clinical conflicts: 2+ categories other than Transfer/Admin and Abnormal test result
NONCLIN = {"Transfer/Admin", "Abnormal test result"}
clin = [tuple(sorted(set(k.split("|")) - NONCLIN)) if k else () for k in cats]
cl13 = [i for i, c in enumerate(cc) if c in CORE13 and len(clin[i]) >= 2]
log(f"  of which 2+ clinical categories (ignoring Transfer/Admin, Abnormal test result): "
    f"{len(cl13):,} ({len(cl13) / t_new:.1%})")
crow = []
for c in CORE13:
    idx = [i for i, x in enumerate(cc) if x == c]
    k = sum(1 for i in idx if len(clin[i]) >= 2)
    log(f"    {c:<22} {k / max(len(idx), 1):>6.1%}")
combo = Counter((clin[i], cc[i]) for i in cl13)
for (cmb, lab), n in combo.most_common(30):
    ex = Counter(texts[i] for i in cl13 if clin[i] == cmb and cc[i] == lab).most_common(3)
    crow.append({"categories": " + ".join(cmb), "assigned": lab, "n": sup(n),
                 "examples": "; ".join(f"{x[:50]} ({sup(m)})" for x, m in ex if m >= MIN_CELL)})
pl.DataFrame(crow).write_csv(OUT / "ambiguity_clinical_examples.csv")

prow = []
for c in CORE13:
    cnt = Counter(x for x, y in zip(texts, cc) if y == c)
    for x, n in cnt.most_common(15):
        if n >= MIN_CELL:
            prow.append({"category": c, "phrase": x[:80], "n": n, "source": cache[x][1] or "topic label"})
pl.DataFrame(prow).write_csv(OUT / "top_phrases_by_category.csv")

decided = Counter(cache[x][2] for x in texts if x and cache[x][2] in VARIANT_OF)
pl.DataFrame([{"added_term": v, "term_it_varies": VARIANT_OF[v], "decided_label_n": sup(decided[v])}
              for v in VARIANT_OF]).write_csv(OUT / "added_term_effect.csv")
log(f"encounters labelled by a spelling/abbreviation variant: {sum(decided.values()):,}")

# ============================================================================= codebook
def tag(t):
    v = SPELLING_VARIANTS.get(t, [])
    return t + (" [" + ", ".join(v) + "]" if v else "")


md = [f"# CEDIS mapping {MAPPING_VERSION}", "",
      "Matching: each encounter's chief complaint (after abbreviation expansion), lower case, word boundaries, "
      "a plural s/es allowed. A term preceded in the same clause (clauses split at , ; .) by no, not, non, "
      "denies, denied, without, w/o, negative or neg is ignored. A term lying inside a longer matched term is "
      "ignored. Precedence among the remaining terms: the priority markers in the order listed, then the "
      "categories in the order listed (the order of the original pipeline). Terms in brackets were added in the "
      "revision: spelling and abbreviation variants of the term they follow, which they replace in "
      "category and precedence; no new clinical concept was added. If no term matches, the encounter "
      f"takes its BERTopic topic's label: the frequency-weighted plurality of the members' own labels when it "
      f"covers more than {TOPIC_MIN_SHARE:.0%} of the topic; HDBSCAN noise has no topic label. ENT/Eye, "
      "Constitutional, Transfer/Admin and Abnormal test result are mapped but not analysed; a complaint whose "
      "only dictionary terms were negated does not take a topic label.", "",
      "## Priority markers (in order)", ""]
md += [f"- {tag(t)} -> {cat}" for t, cat in PRIORITY]
md += ["", "## Categories (in order)", ""]
md += [f"- **{cat}**: " + ", ".join(tag(t) for t in terms) for cat, terms in RULES]
md += ["", "## Trauma-mechanism rule (Musculoskeletal vs Trauma/Injury only)", "",
       "If precedence gives Musculoskeletal and the complaint also names a current injury mechanism ("
       + ", ".join(sorted(MECHANISM)) + ") that is not negated and not preceded in its clause by history of, h/o, "
       "hx, prior or previous, the encounter is Trauma/Injury. No other category is affected."]
md += ["", "## Moved in v2", ""]
md += [f"- {t} [{', '.join(SPELLING_VARIANTS.get(t, []))}]: from {frm} to Abnormal test result (not analysed)"
       for t, frm in MOVED_TERMS.items()]
md += ["", "## Not added (different clinical concepts)", "",
       "brbpr, melena, hematemesis, coffee ground emesis, stemi, nstemi, hyperkalemia, hyponatremia, passed out, "
       "altered level of consciousness, blurred vision"]
(DOCS / "cedis_codebook_v2.md").write_text("\n".join(md) + "\n", encoding="utf-8")
json.dump({"mapping_version": MAPPING_VERSION, "sha256": h, "rows": N, "topic_min_share_strict": TOPIC_MIN_SHARE,
           "input": str(FIXED)}, open(OUT / "mapping_manifest.json", "w"), indent=1)

log("")
log(f"done in {time.time() - t0:.0f} s. Send the folder {OUT} and docs/cedis_codebook_v2.md.")
(OUT / "step01a_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
