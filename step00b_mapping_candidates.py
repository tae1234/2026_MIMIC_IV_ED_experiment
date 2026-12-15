"""
================================================================================
STEP 0b -- candidate CEDIS mappings, compared without outcomes   step00b_mapping_candidates.py

PyCharm: press Run. Self-contained. Reads only the frozen mapping file from STEP 0;
no outcome, model or test-set information is used, so the choice of mapping cannot be
tuned to results.

Rule dictionary: the old rule list and the old 34 high-acuity markers, unchanged in content
and order, but matched with word boundaries (plural s/es allowed), so that "loc" no longer
matches "dislocation", "ili" no longer matches "biliary", "burn" no longer matches
"heartburn", "rash" no longer matches "crash", and so on.

Candidates (all use the same dictionary and the same precedence: high-acuity markers in their
list order first, then the rule list in its order):
  A  minimal fix     : topic label = frequency-weighted plurality of the members' own labels
                       (assigned only if it covers >= 50% of the topic); an encounter's own
                       text overrides it only through the 34 high-acuity markers; HDBSCAN noise
                       is mapped only through the 34 markers (as before).
  B  encounter-first : every encounter is labelled by its own text with the full rule list;
                       the topic label (as in A) is used only when the text matches no rule;
                       noise with no rule match stays unmapped.
  B+ B with a DRAFT list of added terms (common expanded complaints that no rule matches,
     e.g. "motor vehicle collision", "brbpr", "psych evaluation"). Shown only to size the
     effect; the list must be reviewed by a clinician before it is used.

Outputs (OUT = H:\\phenotype3\\outputs\\step00b; aggregate, 1-9 -> "<10"):
  step00b_log.txt, category_counts.csv, transitions_A.csv, transitions_B.csv,
  transitions_Bplus.csv, topic_labels.csv, residual_conflicts.csv,
  codebook_additions_template.csv  (for clinician review)
Row-level (never share): WORK/step00b_candidates.parquet
================================================================================
"""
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
OUT = ROOT / "outputs" / "step00b"
MIN_CELL = 10
TOPIC_MIN_SHARE = 0.50      # a topic gets a label only if one category covers >= 50% of its members
TEMPLATE_MIN_N = 50         # unmatched phrases used by >= 50 encounters go to the clinician template
# ----------------------------------------------------------------------------------------
OUT.mkdir(parents=True, exist_ok=True)
LOG = []


def log(m=""):
    print(m, flush=True)
    LOG.append(str(m))


def sup(n):
    n = int(n)
    return f"<{MIN_CELL}" if 0 < n < MIN_CELL else str(n)


# ============================================================================= dictionary
# content and order identical to 03_reassign_cedis.py (CEDIS_SYSTEM_RULES_V4, HARD_OVERRIDE_PATTERNS)
RULES = [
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
HARD = [("chest pain", "Cardiac"), ("chest pressure", "Cardiac"), ("shortness of breath", "Respiratory"),
        ("shortness breath", "Respiratory"), ("breath shortness", "Respiratory"), ("dyspnea", "Respiratory"),
        ("suicidal ideation", "Psychiatric/MH"), ("homicidal ideation", "Psychiatric/MH"),
        ("abdominal pain", "GI/Abdominal"), ("abd pain", "GI/Abdominal"), ("back pain", "Musculoskeletal"),
        ("headache", "Neurological"), ("seizure", "Neurological"), ("stroke", "Neurological"),
        ("syncope", "Neurological"), ("dizziness", "Neurological"), ("altered mental status", "Neurological"),
        ("subdural hematoma", "Neurological"), ("fall", "Trauma/Injury"), ("motor vehicle accident", "Trauma/Injury"),
        ("gastrointestinal bleeding", "GI/Abdominal"), ("vaginal bleeding", "Genitourinary"),
        ("flank pain", "Genitourinary"), ("hematuria", "Genitourinary"), ("urinary tract infection", "Genitourinary"),
        ("hyperglycemia", "Endocrine/Metabolic"), ("hypoglycemia", "Endocrine/Metabolic"),
        ("diabetic ketoacidosis", "Endocrine/Metabolic"), ("anemia", "Hematology/Oncology"),
        ("alcohol intoxication", "Substance/Tox"), ("drug overdose", "Substance/Tox"), ("fever", "Infectious"),
        ("rash", "Dermatological"), ("allergic reaction", "Dermatological")]

# DRAFT additions for candidate B+ only (sizes the effect; not a decision). Each goes to the end of
# its category's list, so the category precedence is unchanged. To be reviewed by a clinician.
DRAFT_ADDITIONS = {
    "Psychiatric/MH": ["psych", "psych evaluation", "agitation", "mania"],
    "Substance/Tox": ["substance use", "substance misuse", "ingestion"],
    "Endocrine/Metabolic": ["hyperkalemia", "hyponatremia", "hypokalemia", "hypernatremia", "high blood sugar",
                            "elevated blood sugar"],
    "Hematology/Oncology": ["low hct", "elevated inr", "low platelets", "elevated wbc"],
    "Cardiac": ["hypertension", "hypotension", "elevated trop"],
    "Neurological": ["lightheadedness", "dizzyness"],
    "Trauma/Injury": ["motor vehicle collision", "ped struck", "injury", "mcc"],
    "GI/Abdominal": ["brbpr", "melena", "hematemesis", "abdominal distention", "sbo", "constipated"],
    "Genitourinary": ["urinary frequency"],
    "Musculoskeletal": ["toe pain"],
}
CORE13 = ["GI/Abdominal", "Cardiac", "Neurological", "Trauma/Injury", "Respiratory", "Musculoskeletal",
          "Psychiatric/MH", "Infectious", "Genitourinary", "Substance/Tox", "Dermatological",
          "Endocrine/Metabolic", "Hematology/Oncology"]
UNMAPPED = "Unmapped"


def wb(p):
    return r"(?<![a-z0-9])" + re.escape(p) + r"(?:e?s)?(?![a-z0-9])"


def compile_dict(additions=None):
    rules = []
    for cat, pats in RULES:
        pats = pats + (additions or {}).get(cat, [])
        rules.append((cat, re.compile("|".join(wb(p) for p in pats))))
    hard = [(re.compile(wb(p)), cat) for p, cat in HARD]
    return rules, hard


def labeller(rules, hard):
    def own(text):
        """(full-rule label, high-acuity-marker label, number of categories matched)"""
        if not text:
            return None, None, 0
        t = text.lower()
        h = next((cat for rx, cat in hard if rx.search(t)), None)
        cats = {cat for cat, rx in rules if rx.search(t)} | {cat for rx, cat in hard if rx.search(t)}
        full = h or next((cat for cat, rx in rules if rx.search(t)), None)
        return full, h, len(cats)
    return own


# ============================================================================= data
t0 = time.time()
df = pl.read_parquet(FIXED, columns=["stay_id", "cc_topic", "chiefcomplaint_proc", "cc_system"])
N = len(df)
texts = df["chiefcomplaint_proc"].to_list()
topics = df["cc_topic"].to_list()
old = df["cc_system"].to_list()
uniq = list(dict.fromkeys(texts))
log("=" * 78)
log(f"STEP 0b  candidate mappings  ({N:,} encounters, {len(uniq):,} unique complaint texts)")
log("=" * 78)


def build(additions):
    rules, hard = compile_dict(additions)
    own = labeller(rules, hard)
    cache = {x: own(x) for x in uniq}
    full = [cache[x][0] for x in texts]
    hardl = [cache[x][1] for x in texts]
    ncat = [cache[x][2] for x in texts]
    # topic labels: weighted plurality of members' own full labels
    tc = defaultdict(Counter)
    for t, f in zip(topics, full):
        if t != -1:
            tc[t][f or "no rule match"] += 1
    tlabel, tinfo = {}, {}
    for t, c in tc.items():
        n = sum(c.values())
        lab, k = next(((l, k) for l, k in c.most_common() if l != "no rule match"), (None, 0))
        ok = lab is not None and k / n >= TOPIC_MIN_SHARE
        tlabel[t] = lab if ok else None
        tinfo[t] = (n, lab, k / n if n else 0, ok)
    A = [(h or tlabel.get(t) if t != -1 else h) or UNMAPPED for t, h in zip(topics, hardl)]
    Bc = [(f or (tlabel.get(t) if t != -1 else None)) or UNMAPPED for t, f in zip(topics, full)]
    src = ["own text" if f else ("topic label" if (t != -1 and tlabel.get(t)) else "unmapped")
           for t, f in zip(topics, full)]
    return full, hardl, ncat, tlabel, tinfo, A, Bc, src


full0, hard0, ncat0, tlab0, tinfo0, A, B, srcB = build(None)
full1, _, ncat1, tlab1, tinfo1, _, Bp, srcBp = build(DRAFT_ADDITIONS)

oldn = [o if o != "Other/Unclassified" else UNMAPPED for o in old]
cand = {"old": oldn, "A": A, "B": B, "B+": Bp}

# ============================================================================= counts
log("")
log(f"Encounters per category (all {N:,} triage rows; age, ESI and pain criteria not yet applied)")
cats = CORE13 + ["ENT/Eye", "Constitutional", "Transfer/Admin", UNMAPPED]
rows = []
hdr = f"{'category':<22}" + "".join(f"{k:>11}" for k in cand)
log(hdr)
for c in cats:
    vals = {k: sum(1 for x in v if x == c) for k, v in cand.items()}
    rows.append({"category": c, **{k: sup(v) for k, v in vals.items()}})
    log(f"{c:<22}" + "".join(f"{vals[k]:>11,}" for k in cand))
tot13 = {k: sum(1 for x in v if x in CORE13) for k, v in cand.items()}
rows.append({"category": "13 subgroups, total", **{k: str(v) for k, v in tot13.items()}})
log(f"{'13 subgroups, total':<22}" + "".join(f"{tot13[k]:>11,}" for k in cand))
log(f"{'  share of all rows':<22}" + "".join(f"{tot13[k] / N:>11.1%}" for k in cand))
pl.DataFrame(rows).write_csv(OUT / "category_counts.csv")

# ============================================================================= transitions
for name in ("A", "B", "B+"):
    c = Counter(zip(oldn, cand[name]))
    tr = pl.DataFrame([{"old": a, "new": b, "n": sup(n)} for (a, b), n in sorted(c.items())])
    tr.write_csv(OUT / f"transitions_{name.replace('+', 'plus')}.csv")
    same = sum(n for (a, b), n in c.items() if a == b)
    in13_old = sum(n for (a, b), n in c.items() if a in CORE13)
    stay13 = sum(n for (a, b), n in c.items() if a in CORE13 and a == b)
    log("")
    log(f"old -> {name}: unchanged {same:,} ({same / N:.1%}); of the old 13-subgroup encounters "
        f"{stay13:,}/{in13_old:,} ({stay13 / in13_old:.1%}) keep their subgroup")
    moved = sorted(((n, a, b) for (a, b), n in c.items() if a != b), reverse=True)[:12]
    for n, a, b in moved:
        log(f"    {a:<22} -> {b:<22} {n:>8,}")

# ============================================================================= topics
log("")
log("Topic labels (weighted plurality, >= 50% of members)")
trows = []
for t in sorted(tinfo0):
    n, lab, sh, ok = tinfo0[t]
    n1, lab1, sh1, ok1 = tinfo1[t]
    trows.append({"topic": t, "n": n, "plurality_label": lab or "", "plurality_share": round(sh, 4),
                  "labelled": ok, "plurality_label_Bplus": lab1 or "", "plurality_share_Bplus": round(sh1, 4),
                  "labelled_Bplus": ok1})
tdf = pl.DataFrame(trows)
tdf.write_csv(OUT / "topic_labels.csv")
lab_n = tdf.filter(pl.col("labelled"))
log(f"  topics labelled: {len(lab_n)}/{len(tdf)} ({lab_n['n'].sum():,} encounters); "
    f"unlabelled (mixed or no rule match): {len(tdf) - len(lab_n)} ({tdf.filter(~pl.col('labelled'))['n'].sum():,})")
lab_p = tdf.filter(pl.col("labelled_Bplus"))
log(f"  with the draft additions: {len(lab_p)}/{len(tdf)} labelled")

# ============================================================================= residual conflicts
log("")
log("Residual conflicts: encounters whose own text matches a different category than the one assigned")
res = []
for name in ("old", "A", "B", "B+"):
    f = full1 if name == "B+" else full0
    lab = cand[name]
    cnt = Counter()
    tot = Counter()
    for o, a in zip(f, lab):
        if a in CORE13:
            tot[a] += 1
            if o and o != a:
                cnt[a] += 1
    allc = sum(cnt.values())
    allt = sum(tot.values())
    log(f"  {name:<3}: {allc:,}/{allt:,} ({allc / allt:.1%}) of 13-subgroup encounters")
    for c in CORE13:
        res.append({"candidate": name, "category": c, "n": tot[c], "own_text_other_category": sup(cnt[c]),
                    "share": round(cnt[c] / tot[c], 4) if tot[c] else ""})
pl.DataFrame(res).write_csv(OUT / "residual_conflicts.csv")

# ============================================================================= sources, ambiguity
log("")
for name, src in (("B", srcB), ("B+", srcBp)):
    c = Counter(src)
    log(f"{name}: label from own text {c['own text']:,}; from topic label {c['topic label']:,}; "
        f"unmapped {c['unmapped']:,}")
amb = sum(1 for b, k in zip(B, ncat0) if b in CORE13 and k >= 2)
log(f"B: 13-subgroup encounters whose text matches >= 2 categories (precedence decides): "
    f"{amb:,} ({amb / tot13['B']:.1%})")
nz = [i for i, t in enumerate(topics) if t == -1]
for name in ("old", "A", "B", "B+"):
    k = sum(1 for i in nz if cand[name][i] in CORE13)
    log(f"HDBSCAN noise mapped to a 13 subgroup, {name:<3}: {k:,}/{len(nz):,} ({k / len(nz):.1%})")

# ============================================================================= Psych composition under B
ps = [texts[i].lower() for i in range(N) if B[i] == "Psychiatric/MH"]
si = sum(1 for t in ps if re.search(r"suicid|\bsi\b", t))
log("")
log(f"B: Psychiatric/MH {len(ps):,}; with a suicidal term {si:,} ({si / max(len(ps), 1):.1%})")

# ============================================================================= clinician template
cnt_unmatched = Counter(x for x, f in zip(texts, full0) if f is None and x)
noise_cnt = Counter(x for x, t in zip(texts, topics) if t == -1)
rules1, hard1 = compile_dict(DRAFT_ADDITIONS)
own1 = labeller(rules1, hard1)
tmpl = []
for x, n in cnt_unmatched.most_common():
    if n < TEMPLATE_MIN_N:
        break
    tmpl.append({"phrase": x[:80], "n": n, "in_noise_share": round(noise_cnt[x] / n, 3),
                 "draft_category": own1(x)[0] or "", "clinician_category": "", "comment": ""})
pl.DataFrame(tmpl).write_csv(OUT / "codebook_additions_template.csv")
log("")
log(f"clinician template: {len(tmpl)} unmatched phrases used by >= {TEMPLATE_MIN_N} encounters "
    f"({sum(r['n'] for r in tmpl):,} encounters)")

# ============================================================================= save
pl.DataFrame({"stay_id": df["stay_id"], "cc_old": oldn, "cc_A": A, "cc_B": B, "cc_Bplus": Bp,
              "n_categories": ncat0}).write_parquet(WORK / "step00b_candidates.parquet")
log(f"done in {time.time() - t0:.0f} s. Send the folder {OUT}.")
(OUT / "step00b_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
