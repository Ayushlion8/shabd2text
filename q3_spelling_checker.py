"""
q3_spelling_checker.py
──────────────────────
Classifies ~1,77,000 unique Hindi words from the transcription dataset as:
  - correct_spelling
  - incorrect_spelling

Each word also gets a confidence score (high / medium / low) + reason.

Approach (multi-stage):
  Stage 1: Script / character validity check
           – Contains only valid Unicode Devanagari code-points?
  Stage 2: Dictionary lookup
           – Check against Indic NLP Library's Hindi wordlist and/or a
             downloaded Hindi dictionary.
  Stage 3: Morphological plausibility
           – Valid suffix / prefix patterns (postpositions, vibhakti, etc.)
  Stage 4: Character n-gram LM scoring
           – Words not in dict but phonologically plausible → medium confidence.
  Stage 5: Loanword / Devanagari-English passthrough
           – Known loanword patterns are treated as correctly spelled.

Outputs:
  outputs/spelling_results.csv   (word, label, confidence, reason)
  outputs/low_confidence_review.csv  (40-50 manual review cases)

Run:
    python q3_spelling_checker.py --wordlist data/unique_words.txt
"""

import argparse
import math
import os
import re
import unicodedata
import urllib.request
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import pandas as pd
from tqdm import tqdm

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ──────────────────────────────────────────────────────────────────────────────
# Devanagari loanword lexicon (English words written in Devanagari)
# ──────────────────────────────────────────────────────────────────────────────

DEVANAGARI_LOANWORDS = {
    "इंटरव्यू", "इंटरव्यूव", "जॉब", "कंप्यूटर", "कम्प्यूटर", "मोबाइल",
    "फोन", "इंटरनेट", "ऐप", "एप", "ऑनलाइन", "ऑफलाइन", "ऑफिस",
    "मैनेजर", "टीम", "प्रोजेक्ट", "प्रॉब्लम", "सॉल्यूशन", "सॉफ्टवेयर",
    "हार्डवेयर", "वेबसाइट", "ईमेल", "मेल", "लैपटॉप", "टैबलेट",
    "स्क्रीन", "कीबोर्ड", "माउस", "प्रिंटर", "स्कैनर", "फाइल",
    "फ़ाइल", "फोल्डर", "ब्राउज़र", "डाउनलोड", "अपलोड", "वीडियो",
    "फोटो", "फ़ोटो", "सेल्फी", "चार्जर", "बैटरी", "सिम",
    "बैंक", "लोन", "इन्वेस्टमेंट", "इन्वेस्ट", "पर्सेंट", "परसेंट",
    "टैक्स", "बिल", "बजट", "कॉलेज", "यूनिवर्सिटी", "डिग्री",
    "कोर्स", "क्लास", "एग्जाम", "असाइनमेंट", "प्रोफेसर", "लेक्चर",
    "नोट्स", "बस", "ट्रेन", "फ्लाइट", "टिकट", "स्टेशन", "एयरपोर्ट",
    "कॉफी", "चॉकलेट", "पिज्जा", "बर्गर", "रेस्टोरेंट", "होटल",
    "शॉपिंग", "मॉल", "फिटनेस", "जिम", "योगा", "ओके", "थैंक्यू",
    "सॉरी", "प्लीज़", "प्लीज", "हेलो", "हाय", "बाय",
    "रिज्यूमे", "सीवी", "सैलरी", "ऑफर", "लेटर", "रोल", "पोस्ट",
    "पोजिशन", "इंटर्न", "इंटर्नशिप", "फ्रेशर",
}

# Phonological clusters rare in native Hindi but common in English loanwords
LOANWORD_CLUSTER_PATTERNS = [
    re.compile(r"[बफ][्][लर]"),       # bl, br, fl, fr
    re.compile(r"[कगड][्][र]"),        # cr, gr, dr
    re.compile(r"[टडप][्][र]"),        # tr, dr, pr
    re.compile(r"ऑ"),                    # ɔ vowel — almost exclusively English
    re.compile(r"[क][्][स]"),           # ks cluster (tax → टैक्स)
    re.compile(r"ज़"),                    # z — not native to Hindi
]

def phonological_loanword_score(word: str) -> float:
    score = 0.0
    for pat in LOANWORD_CLUSTER_PATTERNS:
        if pat.search(word):
            score += 0.25
    return min(score, 1.0)

# ──────────────────────────────────────────────────────────────────────────────
# Devanagari character validation
# ──────────────────────────────────────────────────────────────────────────────

VALID_DEVANAGARI = re.compile(
    r"^[\u0900-\u097F\u200C\u200D\u0020a-zA-Z]*$"
)

INVALID_SEQUENCES = [
    re.compile(r"[\u0900-\u0902][\u0900-\u0902]"),  # two consecutive vowel signs
    re.compile(r"[\u093E-\u094F]{3,}"),              # 3+ matras in a row
    re.compile(r"\u094D\u094D"),                     # double halant
    re.compile(r"^\u094D"),                          # starts with halant
    re.compile(r"\u094D$"),                          # ends with halant
]

def has_invalid_sequence(word: str) -> bool:
    for pat in INVALID_SEQUENCES:
        if pat.search(word):
            return True
    return False

# ──────────────────────────────────────────────────────────────────────────────
# Hindi dictionary loader
# ──────────────────────────────────────────────────────────────────────────────

def load_hindi_dictionary() -> set:
    dict_path = os.path.join("data", "hindi_dictionary.txt")
    if os.path.exists(dict_path):
        print(f"  Loading dictionary from {dict_path} …")
        with open(dict_path, encoding="utf-8") as f:
            return {w.strip() for w in f if w.strip()}

    # Try to download a public Hindi wordlist
    url = ("https://raw.githubusercontent.com/iamsile/"
           "hindi-words/master/hindi_words.txt")
    try:
        print(f"  Downloading Hindi wordlist from GitHub …")
        with urllib.request.urlopen(url, timeout=30) as resp:
            words = {line.decode("utf-8").strip() for line in resp}
        os.makedirs("data", exist_ok=True)
        with open(dict_path, "w", encoding="utf-8") as f:
            f.write("\n".join(sorted(words)))
        print(f"  Downloaded {len(words):,} words.")
        return words
    except Exception as e:
        print(f"  [WARN] Could not download dictionary: {e}")
        print("  Continuing with morphology + LM checks only.")
        return set()

# ──────────────────────────────────────────────────────────────────────────────
# Morphological suffix/prefix patterns for Hindi
# ──────────────────────────────────────────────────────────────────────────────

VALID_SUFFIXES = [
    "ों", "ने", "को", "से", "में", "पर", "का", "की", "के", "ना",
    "ता", "ती", "ते", "या", "यी", "ये", "ओ", "आ", "इ", "ई", "उ",
    "कर", "गा", "गी", "गे", "वाला", "वाली", "वाले",
    "दार", "बाज़", "बाज", "गार", "कार", "नुमा", "ज़दा",
]
VALID_PREFIXES = [
    "अ", "अन", "नि", "वि", "सु", "दु", "प्र", "परि", "अति",
    "अभि", "सम", "उप", "आ", "अव", "उत", "अंत", "अनु",
]

def has_valid_morphology(word: str) -> bool:
    for sfx in VALID_SUFFIXES:
        if word.endswith(sfx) and len(word) > len(sfx) + 1:
            return True
    for pfx in VALID_PREFIXES:
        if word.startswith(pfx) and len(word) > len(pfx) + 1:
            return True
    return False

# ──────────────────────────────────────────────────────────────────────────────
# Character n-gram Language Model
# ──────────────────────────────────────────────────────────────────────────────

class CharNgramLM:
    def __init__(self, n: int = 4):
        self.n = n
        self.counts = defaultdict(Counter)
        self.vocab_size = 0

    def train(self, words: List[str]):
        all_chars = set()
        for word in words:
            padded = "^" * (self.n - 1) + word + "$"
            for i in range(len(padded) - self.n + 1):
                ctx  = padded[i: i + self.n - 1]
                char = padded[i + self.n - 1]
                self.counts[ctx][char] += 1
                all_chars.add(char)
        self.vocab_size = len(all_chars) + 1

    def log_prob(self, word: str) -> float:
        padded = "^" * (self.n - 1) + word + "$"
        lp = 0.0
        for i in range(len(padded) - self.n + 1):
            ctx   = padded[i: i + self.n - 1]
            char  = padded[i + self.n - 1]
            cnt   = self.counts[ctx].get(char, 0) + 1
            total = sum(self.counts[ctx].values()) + self.vocab_size
            lp   += math.log(cnt / total)
        return lp

    def perplexity(self, word: str) -> float:
        n_chars = max(len(word), 1)
        return math.exp(-self.log_prob(word) / n_chars)


LM: CharNgramLM = None

def get_lm(dictionary: set) -> CharNgramLM:
    global LM
    if LM is None:
        LM = CharNgramLM(n=4)
        training_words = list(dictionary)[:50_000]
        LM.train(training_words)
        print(f"  LM trained on {len(training_words):,} words.")
    return LM

# ──────────────────────────────────────────────────────────────────────────────
# Core classification function
# ──────────────────────────────────────────────────────────────────────────────

CONF_HIGH   = "high"
CONF_MEDIUM = "medium"
CONF_LOW    = "low"

LABEL_CORRECT   = "correct_spelling"
LABEL_INCORRECT = "incorrect_spelling"


def classify_word(word: str, dictionary: set, lm: CharNgramLM) -> dict:
    """
    Returns {"word", "label", "confidence", "reason"}.
    """
    word = word.strip()

    # ── 1. Empty / too short ──────────────────────────────────────────────────
    if not word or len(word) < 2:
        return {"word": word, "label": LABEL_INCORRECT,
                "confidence": CONF_HIGH, "reason": "too short or empty"}

    # ── 2. Non-Devanagari / mixed script ────────────────────────────────────
    if not VALID_DEVANAGARI.match(word):
        return {"word": word, "label": LABEL_INCORRECT,
                "confidence": CONF_HIGH, "reason": "contains invalid characters"}

    # ── 3. Invalid internal sequences ────────────────────────────────────────
    if has_invalid_sequence(word):
        return {"word": word, "label": LABEL_INCORRECT,
                "confidence": CONF_HIGH, "reason": "invalid Devanagari sequence"}

    # ── 4. Devanagari loanword passthrough ───────────────────────────────────
    if word in DEVANAGARI_LOANWORDS or phonological_loanword_score(word) >= 0.5:
        return {"word": word, "label": LABEL_CORRECT,
                "confidence": CONF_MEDIUM,
                "reason": "Devanagari loanword (English word in Devanagari script)"}

    # ── 5. Dictionary exact match ─────────────────────────────────────────────
    if word in dictionary:
        return {"word": word, "label": LABEL_CORRECT,
                "confidence": CONF_HIGH, "reason": "exact dictionary match"}

    # ── 6. Morphological plausibility + LM perplexity ────────────────────────
    morph_ok = has_valid_morphology(word)
    ppl      = lm.perplexity(word)

    PPL_GOOD = 8.0
    PPL_MED  = 20.0

    if ppl <= PPL_GOOD:
        if morph_ok:
            return {"word": word, "label": LABEL_CORRECT,
                    "confidence": CONF_MEDIUM,
                    "reason": f"not in dict but low LM-PPL ({ppl:.1f}) + valid morphology"}
        else:
            return {"word": word, "label": LABEL_CORRECT,
                    "confidence": CONF_LOW,
                    "reason": f"not in dict but low LM-PPL ({ppl:.1f})"}

    elif ppl <= PPL_MED:
        if morph_ok:
            return {"word": word, "label": LABEL_CORRECT,
                    "confidence": CONF_LOW,
                    "reason": f"medium LM-PPL ({ppl:.1f}) + valid morphology; possible OOV"}
        else:
            return {"word": word, "label": LABEL_INCORRECT,
                    "confidence": CONF_LOW,
                    "reason": f"medium LM-PPL ({ppl:.1f}); likely misspelling or OOV"}

    else:
        return {"word": word, "label": LABEL_INCORRECT,
                "confidence": CONF_HIGH if ppl > 50 else CONF_MEDIUM,
                "reason": f"high LM-PPL ({ppl:.1f}); likely misspelling"}

# ──────────────────────────────────────────────────────────────────────────────
# Batch processing
# ──────────────────────────────────────────────────────────────────────────────

def process_wordlist(words: List[str], dictionary: set) -> pd.DataFrame:
    lm = get_lm(dictionary)
    rows = []
    for word in tqdm(words, desc="Classifying words"):
        rows.append(classify_word(word, dictionary, lm))
    return pd.DataFrame(rows)


def analyse_low_confidence(df: pd.DataFrame, n: int = 50) -> pd.DataFrame:
    """Sample n words from the low-confidence bucket for manual review."""
    low = df[df["confidence"] == CONF_LOW].copy()

    lc = low[low["label"] == LABEL_CORRECT].sample(
        min(n // 2, len(low[low["label"] == LABEL_CORRECT])), random_state=42)
    li = low[low["label"] == LABEL_INCORRECT].sample(
        min(n - len(lc), len(low[low["label"] == LABEL_INCORRECT])), random_state=42)

    sample = pd.concat([lc, li]).reset_index(drop=True)
    sample["manual_review_verdict"] = ""   # fill this in manually
    return sample


def print_summary(df: pd.DataFrame):
    total   = len(df)
    correct = (df["label"] == LABEL_CORRECT).sum()
    incor   = (df["label"] == LABEL_INCORRECT).sum()

    print("\n" + "=" * 60)
    print(f"  Total unique words classified : {total:,}")
    print(f"  Correct spelling              : {correct:,}  ({100*correct/total:.1f}%)")
    print(f"  Incorrect spelling            : {incor:,}  ({100*incor/total:.1f}%)")
    print("\n  Confidence breakdown:")
    for conf in [CONF_HIGH, CONF_MEDIUM, CONF_LOW]:
        cnt = (df["confidence"] == conf).sum()
        print(f"    {conf:8s}: {cnt:,}")
    print("=" * 60)

    print("\n── Known Unreliable Categories ──────────────────────────")
    print("  1. OOV proper nouns (person/place names):")
    print("     LM-PPL is high but the word is correctly spelled.")
    print("     System over-labels these as errors.")
    print("  2. Devanagari-transcribed English loanwords not in lexicon:")
    print("     Novel loanwords may be missed by phonological heuristic.")
    print("  3. Compound words / sandhi formations:")
    print("     Not in dictionary but valid Hindi — flagged as errors.")

# ──────────────────────────────────────────────────────────────────────────────
# Save outputs
# ──────────────────────────────────────────────────────────────────────────────

def save_results(df: pd.DataFrame, low_conf_df: pd.DataFrame):
    full_path = os.path.join(OUTPUT_DIR, "q3_spelling_results.csv")
    rev_path  = os.path.join(OUTPUT_DIR, "q3_low_confidence_review.csv")

    df[["word", "label", "confidence", "reason"]].to_csv(
        full_path, index=False, encoding="utf-8-sig"
    )
    low_conf_df.to_csv(rev_path, index=False, encoding="utf-8-sig")

    print(f"\nFull results saved    → {full_path}")
    print(f"Low-conf review saved → {rev_path}")
    print(f"Correct word count    → {(df['label'] == LABEL_CORRECT).sum():,}")

# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main(wordlist_path: str):
    print(f"Loading wordlist: {wordlist_path}")
    with open(wordlist_path, encoding="utf-8") as f:
        words = [w.strip() for w in f if w.strip()]
    print(f"  {len(words):,} unique words loaded.")

    print("Loading Hindi dictionary …")
    dictionary = load_hindi_dictionary()
    print(f"  {len(dictionary):,} dictionary entries.")

    df          = process_wordlist(words, dictionary)
    print_summary(df)

    low_conf_df = analyse_low_confidence(df)
    save_results(df, low_conf_df)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hindi spelling checker for Q3")
    parser.add_argument("--wordlist", required=True,
                        help="Text file with one unique word per line")
    args = parser.parse_args()
    main(args.wordlist)