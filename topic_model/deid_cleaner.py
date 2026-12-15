"""
================================================================================
deid_cleaner.py -- removal of de-identification placeholders from clinical text
================================================================================
MIMIC-IV masks protected health information (HIPAA Safe Harbor) with
placeholders such as "___". Left in place, these tokens distort sentence
embeddings and c-TF-IDF keywords, so they are replaced by a space before topic
modelling. SentenceTransformer has no stop-word option, so the cleaning has to
happen at the text level.

Supported patterns:
    1. MIMIC-IV style      "___"            (two or more underscores)
    2. MIMIC-III style     "[**...**]"
    3. X masks             "XXX", "XXXXX"   (three or more X)
    4. redaction tags      "[REDACTED]", "[DEIDENTIFIED]"
    5. category tags       "[NAME]", "[DATE]", "[AGE]", ...

Usage:
    from deid_cleaner import clean_deid_tokens, clean_deid_batch, clean_keyword_string
    clean_deid_tokens("chest pain ___ year old male")   # -> "chest pain year old male"
    clean_keyword_string("___, chest pain, year")       # -> "chest pain, year"
================================================================================
"""

from __future__ import annotations

import re
from typing import Iterable


# =============================================================================
# § 1. De-identification patterns (compiled once)
# =============================================================================
# Patterns cover markers observed in MIMIC-IV/III and the HIPAA Safe Harbor
# identifier categories. Order matters: complex patterns (MIMIC-III "[**...**]")
# are applied before simple ones ("___") to avoid partial matches.

DEID_PATTERN_RULES = [
    # (1) MIMIC-III style, e.g. "[**Hospital1**]", "[**2150-01-01**]" (applied first)
    (r"\[\*\*[^\]]*\*\*\]",                 "MIMIC-III bracket"),

    # (2) Category tags (case-insensitive), e.g. "[NAME]", "[DATE OF BIRTH]"
    (r"\[(?:NAME|DATE|AGE|HOSPITAL|LOCATION|PHONE|"
     r"EMAIL|MRN|ID|SSN|ADDRESS|CITY|STATE|ZIP|"
     r"DOCTOR|PROVIDER|FACILITY|ORGANIZATION)"
     r"(?:\s+[A-Z]+)?\]",                    "category bracket"),

    # (3) Explicit redaction tags
    (r"\[REDACTED\]",                        "redaction tag"),
    (r"\[DEIDENTIFIED\]",                    "deid tag"),
    (r"\[DEID\]",                            "deid short tag"),
    (r"\[ANONYMIZED\]",                      "anon tag"),
    (r"\[XXX+\]",                            "X-bracket tag"),

    # (4) MIMIC-IV style: two or more underscores (most common); single '_' is kept
    (r"_{2,}",                               "underscore mask"),

    # (5) Tokens made of three or more X (word boundaries avoid false positives)
    (r"\bX{3,}\b",                           "X mask"),

    # (6) Two or more asterisks (a single '*' is kept)
    (r"\*{2,}",                              "asterisk mask"),

    # (7) Hash masks, e.g. "###-###-####", "##/##/####"
    (r"#{2,}(?:[-/.\s]#{2,})*",              "hash mask"),
]

# Compile all patterns once
COMPILED_DEID_PATTERNS = [
    (re.compile(pat, re.IGNORECASE), label)
    for pat, label in DEID_PATTERN_RULES
]

# Collapse repeated whitespace
_MULTI_SPACE_PATTERN = re.compile(r"\s+")
# Strip leading/trailing punctuation left after cleaning (e.g. ", , chest pain")
_TRAILING_PUNCT_PATTERN = re.compile(r"^[\s,.\-;:]+|[\s,.\-;:]+$")
# Empty tokens in comma-separated strings
_EMPTY_TOKEN_PATTERN = re.compile(r",\s*,+")
# Remove space before punctuation ("pain since , no fever" -> "pain since, no fever")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:!?])")
# Collapse repeated punctuation (", ," -> ",")
_REPEATED_PUNCT = re.compile(r"([,.;:])\s*\1+")


# =============================================================================
# § 2. Single text
# =============================================================================

def clean_deid_tokens(text: str | None) -> str:
    """
    Replace all de-identification markers in one text by a space and tidy up.

    Markers are replaced by " " rather than "" so that neighbouring words are not
    joined ("chest___pain" -> "chest pain", not "chestpain").

    Returns "" for None/non-string input or when nothing is left.

        >>> clean_deid_tokens("chest pain ___ year old male")
        'chest pain year old male'
        >>> clean_deid_tokens("[**Patient Name**] presents with dyspnea")
        'presents with dyspnea'
        >>> clean_deid_tokens("___, headache")
        'headache'
    """
    if not isinstance(text, str):
        return ""

    # Replace de-identification markers with a space
    cleaned = text
    for pattern, _label in COMPILED_DEID_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)

    # Collapse whitespace
    cleaned = _MULTI_SPACE_PATTERN.sub(" ", cleaned)

    # Punctuation left over after marker removal:
    #   "pain since , fever" -> "pain since, fever"
    #   ", , chest pain"     -> ", chest pain"
    #   ", chest pain"       -> "chest pain"
    cleaned = _SPACE_BEFORE_PUNCT.sub(r"\1", cleaned)
    cleaned = _REPEATED_PUNCT.sub(r"\1", cleaned)

    # Strip leading/trailing punctuation
    cleaned = _TRAILING_PUNCT_PATTERN.sub("", cleaned)

    return cleaned.strip()


# =============================================================================
# § 3. Comma-separated keyword strings (cc_keywords)
# =============================================================================

def clean_keyword_string(kw_str: str | None) -> str:
    """
    Clean a comma-separated keyword string (cc_keywords column) keyword by keyword;
    keywords consisting only of markers are dropped.

        "chest pain, ___, year"        -> "chest pain, year"
        "___, ___"                     -> ""
        "headache, ___ pain, dyspnea"  -> "headache, pain, dyspnea"
    """
    if not isinstance(kw_str, str) or not kw_str.strip():
        return ""

    # Clean each comma-separated keyword
    keywords = [k.strip() for k in kw_str.split(",")]

    cleaned_keywords = []
    for kw in keywords:
        cleaned_kw = clean_deid_tokens(kw)
        # Drop keywords that are empty or shorter than 2 characters after cleaning
        if cleaned_kw and len(cleaned_kw) >= 2:
            cleaned_keywords.append(cleaned_kw)

    return ", ".join(cleaned_keywords)


# =============================================================================
# § 4. Batch cleaning with summary statistics
# =============================================================================

def clean_deid_batch(texts: Iterable[str | None],
                      verbose: bool = False) -> list[str]:
    """
    Clean a list of texts (order preserved). With verbose=True, prints the number
    of texts changed, texts that became empty, and matches per pattern.
    """
    text_list = list(texts)
    n_total = len(text_list)
    n_changed = 0
    n_empty_after = 0
    pattern_hit_counts = {label: 0 for _, label in DEID_PATTERN_RULES}

    cleaned_list = []
    for original in text_list:
        if not isinstance(original, str):
            cleaned_list.append("")
            continue

        # Count which patterns matched
        cleaned = original
        for pattern, label in COMPILED_DEID_PATTERNS:
            if pattern.search(cleaned):
                pattern_hit_counts[label] += 1
            cleaned = pattern.sub(" ", cleaned)

        cleaned = _MULTI_SPACE_PATTERN.sub(" ", cleaned)
        cleaned = _TRAILING_PUNCT_PATTERN.sub("", cleaned).strip()

        if cleaned != original.strip():
            n_changed += 1
        if not cleaned:
            n_empty_after += 1

        cleaned_list.append(cleaned)

    if verbose:
        print(f"\n  [De-identification token cleaning]")
        print(f"    input texts           : {n_total:>10,}")
        print(f"    changed by cleaning   : {n_changed:>10,} "
              f"({n_changed/n_total*100:.2f}%)" if n_total > 0 else "")
        print(f"    empty after cleaning  : {n_empty_after:>10,} "
              f"({n_empty_after/n_total*100:.2f}%)" if n_total > 0 else "")
        print(f"    matches per pattern:")
        for label, count in pattern_hit_counts.items():
            if count > 0:
                print(f"      - {label:<25}: {count:>8,}")
        if n_empty_after > 0:
            print(f"    note: {n_empty_after} texts became empty after cleaning; "
                  "consider replacing them with 'unknown'.")

    return cleaned_list


# =============================================================================
# § 5. Self-test
# =============================================================================

def _self_test():
    """Sanity check of the cleaning rules."""
    test_cases = [
        # (input, expected output, description)
        ("chest pain ___ year old male",
         "chest pain year old male",
         "MIMIC-IV underscore"),
        ("[**Patient Name**] presents with dyspnea",
         "presents with dyspnea",
         "MIMIC-III bracket"),
        ("___, headache",
         "headache",
         "leading mask + comma"),
        ("XXX YYY chest pain",
         "YYY chest pain",
         "X-mask only (YYY preserved as it's not a deid pattern)"),
        ("chest pain *** abdominal pain",
         "chest pain abdominal pain",
         "asterisk mask"),
        ("[NAME] visited [DATE]",
         "visited",
         "category bracket"),
        # punctuation clean-up
        ("abdominal pain since ___, no fever",
         "abdominal pain since, no fever",
         "space before comma cleanup"),
        ("chest pain ___, ___, ___",
         "chest pain",
         "trailing comma cleanup"),
        ("",                "", "empty input"),
        (None,              "", "None input"),
        ("normal chest pain", "normal chest pain", "no mask present"),
    ]

    failures = []
    for inp, expected, desc in test_cases:
        actual = clean_deid_tokens(inp)
        if actual != expected:
            failures.append(f"  ❌ [{desc}] '{inp}' → got '{actual}', "
                            f"expected '{expected}'")

    if failures:
        print("Self-test FAILED:")
        for f in failures:
            print(f)
    else:
        print(f"deid_cleaner.py self-test passed ({len(test_cases)} cases)")

    # keyword cleaning
    kw_cases = [
        ("chest pain, ___, year",     "chest pain, year"),
        ("___, ___",                   ""),
        ("headache, ___ pain, dyspnea", "headache, pain, dyspnea"),
        ("",                            ""),
    ]
    kw_failures = []
    for inp, expected in kw_cases:
        actual = clean_keyword_string(inp)
        if actual != expected:
            kw_failures.append(f"  ❌ keyword: '{inp}' → got '{actual}', "
                                f"expected '{expected}'")

    if kw_failures:
        print("Keyword test FAILED:")
        for f in kw_failures:
            print(f)
    else:
        print(f"clean_keyword_string self-test passed ({len(kw_cases)} cases)")


if __name__ == "__main__":
    _self_test()
