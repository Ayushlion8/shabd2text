"""
q2_number_normalization.py
──────────────────────────
Converts spoken Hindi number-words inside an ASR transcript to their
digit equivalents.

Design principles:
  1. Single-word numbers (दो → 2, सौ → 100) are converted unconditionally.
  2. Multi-word compound numbers are matched greedily left-to-right.
  3. IDIOM GUARD: phrases like "दो-चार" (a few), "एक-दो" (one or two),
     "पाँच-सात" (handful) are NOT converted — these are idiomatic
     approximations, not exact quantities.
  4. Ordinal suffixes (पहला, दूसरा, …) are preserved as-is.
  5. Time expressions (तीन बजे) are kept as words.
"""

import re
from typing import List, Tuple

# ──────────────────────────────────────────────────────────────────────────────
# Hindi numeral lexicon
# ──────────────────────────────────────────────────────────────────────────────

# Ones (1-19 irregular)
ONES = {
    "एक": 1, "दो": 2, "तीन": 3, "चार": 4, "पाँच": 5, "पांच": 5,
    "छह": 6, "छः": 6, "सात": 7, "आठ": 8, "नौ": 9, "दस": 10,
    "ग्यारह": 11, "बारह": 12, "तेरह": 13, "चौदह": 14, "पंद्रह": 15,
    "सोलह": 16, "सत्रह": 17, "अठारह": 18, "उन्नीस": 19,
}

# Tens
TENS = {
    "बीस": 20, "इक्कीस": 21, "बाईस": 22, "तेईस": 23, "चौबीस": 24,
    "पच्चीस": 25, "छब्बीस": 26, "सत्ताईस": 27, "अट्ठाईस": 28, "उनतीस": 29,
    "तीस": 30, "इकतीस": 31, "बत्तीस": 32, "तैंतीस": 33, "चौंतीस": 34,
    "पैंतीस": 35, "छत्तीस": 36, "सैंतीस": 37, "अड़तीस": 38, "उनतालीस": 39,
    "चालीस": 40, "इकतालीस": 41, "बयालीस": 42, "तैंतालीस": 43, "चवालीस": 44,
    "पैंतालीस": 45, "छियालीस": 46, "सैंतालीस": 47, "अड़तालीस": 48, "उनचास": 49,
    "पचास": 50, "इक्यावन": 51, "बावन": 52, "तिरपन": 53, "चौवन": 54,
    "पचपन": 55, "छप्पन": 56, "सत्तावन": 57, "अट्ठावन": 58, "उनसठ": 59,
    "साठ": 60, "इकसठ": 61, "बासठ": 62, "तिरसठ": 63, "चौंसठ": 64,
    "पैंसठ": 65, "छियासठ": 66, "सड़सठ": 67, "अड़सठ": 68, "उनहत्तर": 69,
    "सत्तर": 70, "इकहत्तर": 71, "बहत्तर": 72, "तिहत्तर": 73, "चौहत्तर": 74,
    "पचहत्तर": 75, "छिहत्तर": 76, "सतहत्तर": 77, "अठहत्तर": 78, "उनासी": 79,
    "अस्सी": 80, "इक्यासी": 81, "बयासी": 82, "तिरासी": 83, "चौरासी": 84,
    "पचासी": 85, "छियासी": 86, "सत्तासी": 87, "अट्ठासी": 88, "नवासी": 89,
    "नब्बे": 90, "इक्यानवे": 91, "बानवे": 92, "तिरानवे": 93, "चौरानवे": 94,
    "पचानवे": 95, "छियानवे": 96, "सत्तानवे": 97, "अट्ठानवे": 98, "निन्यानवे": 99,
}

# Multipliers
MULTIPLIERS = {
    "सौ":    100,
    "हज़ार":  1_000, "हजार": 1_000,
    "लाख":   100_000,
    "करोड़":  10_000_000, "करोड": 10_000_000,
    "अरब":   1_000_000_000,
}

# Combine all
ALL_NUMBER_WORDS = {**ONES, **TENS, **MULTIPLIERS}
ALL_NUMBER_WORDS["शून्य"] = 0
ALL_NUMBER_WORDS["आधा"]   = None   # "half" — don't convert

# ──────────────────────────────────────────────────────────────────────────────
# Idiom guard — these should NOT be converted
# ──────────────────────────────────────────────────────────────────────────────

IDIOM_PATTERNS: List[re.Pattern] = [
    # Approximate ranges like दो-चार, पाँच-दस
    re.compile(
        r"\b(?:" + "|".join(re.escape(w) for w in ALL_NUMBER_WORDS if w != "शून्य") +
        r")-(?:" + "|".join(re.escape(w) for w in ALL_NUMBER_WORDS if w != "शून्य") + r")\b"
    ),
    # Time expressions: तीन बजे, साढ़े चार बजे
    re.compile(r"\b(?:" + "|".join(re.escape(w) for w in ALL_NUMBER_WORDS) + r")\s+बजे\b"),
    # Ordinal indicators
    re.compile(r"\b(?:पहल[ेा]|दूसर[ेा]|तीसर[ेा]|चौथ[ेा]|पाँचव[ेाीं])\b"),
    # "दो-चार बातें" type: <numword>-<numword>
    re.compile(r"\b(\w+)-(\w+)\b"),
]

def is_idiom(span: str) -> bool:
    """Return True if span looks like an idiom (not a pure number)."""
    for pat in IDIOM_PATTERNS[:-1]:     # skip generic hyphen check for single words
        if pat.search(span):
            return True
    return False

# ──────────────────────────────────────────────────────────────────────────────
# Parser: convert a sequence of Hindi number words → integer
# ──────────────────────────────────────────────────────────────────────────────

def words_to_int(words: List[str]) -> int:
    """
    Convert a list of Hindi number words to an integer.
    Grammar (simplified):
      number := [multiplier_chain] [base]
      multiplier_chain := base × (सौ | हज़ार | लाख | करोड़) …
      base := ones | tens
    """
    total   = 0
    current = 0

    for w in words:
        if w in ONES or w in TENS:
            val = ALL_NUMBER_WORDS[w]
            current += val
        elif w in MULTIPLIERS:
            mult = MULTIPLIERS[w]
            if current == 0:
                current = 1
            if mult >= 1_000:
                total   += current * mult
                current  = 0
            else:                   # सौ — stays in current
                current *= mult
        elif w == "शून्य":
            pass                    # zero contributes 0

    total += current
    return total

# ──────────────────────────────────────────────────────────────────────────────
# Greedy tokenizer: find maximal number-word runs
# ──────────────────────────────────────────────────────────────────────────────

# Build a word-boundary regex for each known number word (longest first)
_SORTED_WORDS = sorted(ALL_NUMBER_WORDS.keys(), key=lambda x: -len(x))
_NUM_TOKEN_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(w) for w in _SORTED_WORDS) + r")\b"
)

def normalize_numbers(text: str) -> Tuple[str, List[dict]]:
    """
    Replace Hindi number-word runs in `text` with digit equivalents.

    Returns:
        (normalised_text, list_of_conversion_log_dicts)
    """
    log = []
    result_parts = []
    cursor = 0

    # Find all number-word positions
    matches = list(_NUM_TOKEN_RE.finditer(text))

    i = 0
    while i < len(matches):
        m = matches[i]

        # Append text between previous match and this one
        result_parts.append(text[cursor: m.start()])

        # Greedily extend: collect contiguous number-word tokens
        run    = [m.group()]
        run_end = m.end()
        j = i + 1
        while j < len(matches):
            gap_text  = text[run_end: matches[j].start()]
            gap_clean = gap_text.strip()
            if gap_clean == "":
                # adjacent or whitespace only — extend run
                run.append(matches[j].group())
                run_end = matches[j].end()
                j += 1
            else:
                break

        span = text[m.start(): run_end]

        # Idiom guard
        if is_idiom(span):
            result_parts.append(span)
            log.append({"span": span, "action": "kept_idiom", "reason": "idiomatic usage"})
        elif ALL_NUMBER_WORDS.get(run[0]) is None:
            # e.g. "आधा" — skip
            result_parts.append(span)
        else:
            try:
                value = words_to_int(run)
                result_parts.append(str(value))
                log.append({"span": span, "converted_to": value, "action": "converted"})
            except Exception as e:
                result_parts.append(span)
                log.append({"span": span, "action": "error", "reason": str(e)})

        cursor = run_end
        i = j

    result_parts.append(text[cursor:])
    return "".join(result_parts), log

# ──────────────────────────────────────────────────────────────────────────────
# Demo / edge-case showcase
# ──────────────────────────────────────────────────────────────────────────────

EXAMPLES = [
    # (input, expected_digit_form, note)
    ("मैंने दो किताबें खरीदीं",           "मैंने 2 किताबें खरीदीं",           "simple"),
    ("वह दस साल पहले आया था",             "वह 10 साल पहले आया था",             "simple"),
    ("उसके पास एक हज़ार रुपये थे",         "उसके पास 1000 रुपये थे",            "compound"),
    ("तीन सौ चौवन लोग थे",                "तीन सौ चौवन लोग थे → 354",          "compound"),
    ("पच्चीस प्रतिशत छूट मिलेगी",         "25 प्रतिशत छूट मिलेगी",            "compound 2-digit"),
    # Edge cases
    ("दो-चार बातें करनी हैं",             "दो-चार बातें करनी हैं",             "idiom — keep"),
    ("साढ़े तीन बजे मिलते हैं",            "साढ़े तीन बजे मिलते हैं",           "time expr — keep"),
    ("पहले आओ, फिर बात करते हैं",          "पहले आओ, फिर बात करते हैं",         "ordinal — keep"),
]


def run_demo():
    print("=" * 70)
    print("NUMBER NORMALISATION — DEMO")
    print("=" * 70)
    for inp, expected, note in EXAMPLES:
        out, log = normalize_numbers(inp)
        print(f"\n[{note}]")
        print(f"  IN : {inp}")
        print(f"  OUT: {out}")
        if log:
            for entry in log:
                if entry["action"] == "converted":
                    print(f"  LOG: '{entry['span']}' → {entry['converted_to']}")
                elif entry["action"] == "kept_idiom":
                    print(f"  LOG: '{entry['span']}' kept (idiom)")


if __name__ == "__main__":
    run_demo()
