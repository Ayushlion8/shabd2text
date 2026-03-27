"""
q2_english_detection.py
───────────────────────
Identifies English loanwords / code-switched words in Hindi ASR transcripts.

Two operating modes:
  A) ROMAN script detection  — trivial: find [a-zA-Z]+ tokens
  B) DEVANAGARI loanword detection — harder: English words written in
     Devanagari (e.g. इंटरव्यू, जॉब, कंप्यूटर)

Strategy for (B):
  1. Maintain a curated Devanagari loanword lexicon (common Hinglish words).
  2. Use a phonological heuristic: words containing clusters like
     ट्ट, ड्ड, ब्ल, फ्र, ड्र, क्स that are rare in native Hindi are
     flagged as probable loanwords.
  3. Use character n-gram perplexity: train a simple character LM on
     native Hindi vocabulary and flag tokens above a perplexity threshold.
  4. Optionally, back-translate via a phonetic mapping and check against
     an English wordlist.

Output format example:
  Input:  "मेरा इंटरव्यू बहुत अच्छा गया"
  Output: "मेरा [EN]इंटरव्यू[/EN] बहुत अच्छा गया"
"""

import re
import unicodedata
from typing import List, Tuple, Set
import math
from collections import defaultdict

# ──────────────────────────────────────────────────────────────────────────────
# A) Roman-script English detection
# ──────────────────────────────────────────────────────────────────────────────

ROMAN_TOKEN = re.compile(r"\b[a-zA-Z]+(?:[''][a-zA-Z]+)?\b")

def tag_roman_english(text: str) -> str:
    """Wrap any Latin-script words with [EN]…[/EN] tags."""
    def replace(m):
        return f"[EN]{m.group()}[/EN]"
    return ROMAN_TOKEN.sub(replace, text)

# ──────────────────────────────────────────────────────────────────────────────
# B) Devanagari loanword lexicon
# ──────────────────────────────────────────────────────────────────────────────

# Curated list of common English loanwords written in Devanagari
# (far from exhaustive; extend with domain vocabulary)
DEVANAGARI_LOANWORDS: Set[str] = {
    # Tech / workplace
    "इंटरव्यू", "इंटरव्यूव", "जॉब", "कंप्यूटर", "कम्प्यूटर", "मोबाइल",
    "फोन", "इंटरनेट", "ऐप", "एप", "ऑनलाइन", "ऑफलाइन", "ऑफिस",
    "मैनेजर", "टीम", "प्रोजेक्ट", "प्रॉब्लम", "सॉल्यूशन", "सॉफ्टवेयर",
    "हार्डवेयर", "वेबसाइट", "ईमेल", "मेल", "लैपटॉप", "टैबलेट",
    "स्क्रीन", "कीबोर्ड", "माउस", "प्रिंटर", "स्कैनर", "फाइल",
    "फ़ाइल", "फोल्डर", "ब्राउज़र", "डाउनलोड", "अपलोड", "वीडियो",
    "फोटो", "फ़ोटो", "सेल्फी", "चार्जर", "बैटरी", "सिम",
    # Finance / commerce
    "बैंक", "लोन", "ईएमआई", "ईएमआई", "इन्वेस्टमेंट", "इन्वेस्ट",
    "पर्सेंट", "परसेंट", "टैक्स", "बिल", "बजट",
    # Education
    "कॉलेज", "यूनिवर्सिटी", "डिग्री", "कोर्स", "क्लास", "एग्जाम",
    "असाइनमेंट", "प्रोफेसर", "लेक्चर", "नोट्स",
    # Transport
    "बस", "ट्रेन", "फ्लाइट", "टिकट", "स्टेशन", "एयरपोर्ट",
    # Lifestyle
    "कॉफी", "चॉकलेट", "पिज्जा", "बर्गर", "रेस्टोरेंट", "होटल",
    "शॉपिंग", "मॉल", "फिटनेस", "जिम", "योगा",
    # Common verbs/expressions
    "ओके", "ओk", "हाँ ओके", "नो", "यस", "थैंक्यू", "सॉरी",
    "प्लीज़", "प्लीज", "हेलो", "हाय", "बाय",
    # Job-related
    "रिज्यूमे", "सीवी", "जॉब", "सैलरी", "ऑफर", "लेटर", "रोल",
    "पोस्ट", "पोजिशन", "इंटर्न", "इंटर्नशिप", "फ्रेशर",
}

# Phonological clusters rare in native Sanskrit-origin Hindi but common in English loanwords
LOANWORD_CLUSTER_PATTERNS = [
    re.compile(r"[बफ][्][लर]"),          # bl, br, fl, fr
    re.compile(r"[कगड][्][र]"),           # cr, gr, dr
    re.compile(r"[टडप][्][र]"),           # tr, dr, pr
    re.compile(r"ऑ"),                       # ɔ vowel — almost exclusively English
    re.compile(r"ऐ[^ं]"),                  # æ vowel (not nasalised)
    re.compile(r"[क][्][स]"),              # ks cluster  (tax → टैक्स)
    re.compile(r"ज़"),                       # z — not native to Hindi
    re.compile(r"ड़|ढ़"),                  # retroflex flap — rare mid-word in loanwords
]

def phonological_loanword_score(word: str) -> float:
    """Return 0.0 (native) .. 1.0 (likely loanword) based on phonological cues."""
    score = 0.0
    for pat in LOANWORD_CLUSTER_PATTERNS:
        if pat.search(word):
            score += 0.25
    return min(score, 1.0)

# ──────────────────────────────────────────────────────────────────────────────
# C) Character n-gram language model (naive Bayes)
# ──────────────────────────────────────────────────────────────────────────────

class HindiCharLM:
    """
    Tiny trigram character LM trained on a native Hindi word list.
    Used to estimate perplexity of a token; high perplexity → likely loanword.
    """

    def __init__(self, n: int = 3):
        self.n       = n
        self.counts  = defaultdict(lambda: defaultdict(int))
        self.totals  = defaultdict(int)
        self.vocab   = set()

    def train(self, words: List[str]):
        for word in words:
            padded = "^" * (self.n - 1) + word + "$"
            for i in range(len(padded) - self.n + 1):
                context = padded[i: i + self.n - 1]
                char    = padded[i + self.n - 1]
                self.counts[context][char] += 1
                self.totals[context]       += 1
                self.vocab.add(char)

    def log_prob(self, word: str) -> float:
        padded = "^" * (self.n - 1) + word + "$"
        lp = 0.0
        V  = len(self.vocab) + 1       # add-1 smoothing
        for i in range(len(padded) - self.n + 1):
            context = padded[i: i + self.n - 1]
            char    = padded[i + self.n - 1]
            count   = self.counts[context].get(char, 0) + 1
            total   = self.totals.get(context, 0) + V
            lp     += math.log(count / total)
        return lp

    def perplexity(self, word: str) -> float:
        if len(word) == 0:
            return float("inf")
        lp = self.log_prob(word)
        return math.exp(-lp / max(len(word), 1))

# Pre-built LM from a small embedded native Hindi wordlist
_NATIVE_HINDI_SAMPLE = [
    "आज","कल","परसों","नहीं","हाँ","बहुत","अच्छा","बुरा","बड़ा","छोटा",
    "घर","बाहर","आना","जाना","खाना","पीना","सोना","उठना","बैठना","चलना",
    "पानी","दूध","रोटी","दाल","चावल","सब्जी","फल","फूल","पत्ता","पेड़",
    "माँ","बाप","भाई","बहन","दोस्त","यार","लोग","आदमी","औरत","बच्चा",
    "देश","शहर","गाँव","रास्ता","सड़क","नदी","पहाड़","समुद्र","जंगल",
    "काम","धंधा","पैसा","रुपया","समय","दिन","रात","सुबह","शाम","साल",
    "पढ़ना","लिखना","बोलना","सुनना","देखना","समझना","जानना","मानना",
    "मेरा","तेरा","उसका","हमारा","तुम्हारा","आपका","यह","वह","यहाँ",
    "वहाँ","कहाँ","कब","क्यों","कैसे","क्या","कौन","किसका","जब","तब",
    "अगर","तो","लेकिन","और","या","भी","ही","तो","नहीं","बिल्कुल",
]

_CHAR_LM = HindiCharLM(n=3)
_CHAR_LM.train(_NATIVE_HINDI_SAMPLE)

PERPLEXITY_THRESHOLD = 15.0   # tune this

# ──────────────────────────────────────────────────────────────────────────────
# D) Combined detector
# ──────────────────────────────────────────────────────────────────────────────

DEVANAGARI_RANGE = re.compile(r"[\u0900-\u097F]")
WORD_SEP         = re.compile(r"(\s+|[।॥,।\!\?\.])")   # tokenise on whitespace + punct


def is_english_devanagari(word: str, perplexity_threshold: float = PERPLEXITY_THRESHOLD) -> bool:
    """
    Return True if `word` (in Devanagari) is likely an English loanword.
    Three-stage check:
      1. Exact lexicon match → True
      2. Phonological heuristic score ≥ 0.5 → True
      3. Char-LM perplexity > threshold → True
    """
    clean = word.strip()
    if not DEVANAGARI_RANGE.search(clean):
        return False
    if clean in DEVANAGARI_LOANWORDS:
        return True
    if phonological_loanword_score(clean) >= 0.5:
        return True
    ppl = _CHAR_LM.perplexity(clean)
    return ppl > perplexity_threshold


def tag_devanagari_english(text: str, threshold: float = PERPLEXITY_THRESHOLD) -> Tuple[str, List[str]]:
    """
    Tag English loanwords in a Devanagari transcript.
    Returns (tagged_text, list_of_detected_loanwords).
    """
    tokens = WORD_SEP.split(text)
    tagged_tokens = []
    detected = []

    for tok in tokens:
        if WORD_SEP.fullmatch(tok) or tok.strip() == "":
            tagged_tokens.append(tok)
            continue
        if is_english_devanagari(tok.strip(), threshold):
            tagged_tokens.append(f"[EN]{tok}[/EN]")
            detected.append(tok.strip())
        else:
            tagged_tokens.append(tok)

    return "".join(tagged_tokens), detected


def tag_transcript(text: str) -> Tuple[str, List[str]]:
    """
    Full pipeline:
      1. Tag Roman-script English tokens
      2. Tag Devanagari loanwords
    Returns (fully_tagged_text, all_detected_english_words).
    """
    # Step 1 — Roman script
    text_r, roman_words = text, []
    roman_matches = list(ROMAN_TOKEN.finditer(text))
    if roman_matches:
        text_r     = tag_roman_english(text)
        roman_words = [m.group() for m in roman_matches]

    # Step 2 — Devanagari loanwords (only on un-tagged portions)
    text_d, deva_words = tag_devanagari_english(text_r)

    return text_d, roman_words + deva_words

# ──────────────────────────────────────────────────────────────────────────────
# Demo
# ──────────────────────────────────────────────────────────────────────────────

DEMO_SENTENCES = [
    "मेरा इंटरव्यू बहुत अच्छा गया और मुझे जॉब मिल गई",
    "यह problem solve नहीं हो रहा",
    "मैंने कंप्यूटर पर काम किया",
    "उसका interview अगले हफ्ते है",
    "बैंक से लोन लेना होगा",
    "ऑनलाइन शॉपिंग बहुत आसान है",
    "वह बाज़ार गया था",          # native Hindi — no English
    "आज सुबह बहुत ठंड थी",       # native Hindi — no English
]

def run_demo():
    print("=" * 70)
    print("ENGLISH WORD DETECTION — DEMO")
    print("=" * 70)
    for sent in DEMO_SENTENCES:
        tagged, detected = tag_transcript(sent)
        print(f"\nIN : {sent}")
        print(f"OUT: {tagged}")
        if detected:
            print(f"EN : {detected}")

if __name__ == "__main__":
    run_demo()
