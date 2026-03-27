"""
q4_lattice_wer.py
─────────────────
Implements a lattice-based WER evaluation that:
  1. Constructs a lattice from N model outputs (captures valid alternatives).
  2. Handles insertions, deletions, and substitutions without penalising
     models when the reference is wrong.
  3. Trusts model agreement over a potentially erroneous reference.
  4. Reports standard WER and lattice-WER for each model.

Alignment unit: WORD  (justified below)

Justification for word-level alignment:
  – Hindi is an agglutinative but not heavily fusional language; word boundaries
    are clear even without spaces in some scripts.
  – Sub-word units (BPE) don't map cleanly to perceptible pronunciation units.
  – Phrase-level alignment would mask individual word errors.
  – Word-level WER is the standard in ASR evaluation and most interpretable.

Run:
    python q4_lattice_wer.py --input data/asr_outputs.json
    python q4_lattice_wer.py --demo
"""

import argparse
import json
import os
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import pandas as pd
import numpy as np

from config import OUTPUT_DIR

# ──────────────────────────────────────────────────────────────────────────────
# Data types
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class LatticeBin:
    """One temporal alignment bin in the lattice."""
    position: int
    alternatives: List[str] = field(default_factory=list)   # all valid words at this position
    is_insertion: bool = False    # bin created from model insertions (no ref word)
    is_deletion:  bool = False    # bin where ref has a word but all models deleted it


@dataclass
class Lattice:
    bins: List[LatticeBin]
    metadata: dict = field(default_factory=dict)


# ──────────────────────────────────────────────────────────────────────────────
# Alignment (word-level DTW / edit distance with traceback)
# ──────────────────────────────────────────────────────────────────────────────

def edit_distance_matrix(ref: List[str], hyp: List[str]) -> np.ndarray:
    """Standard Levenshtein distance matrix."""
    m, n = len(ref), len(hyp)
    D = np.zeros((m + 1, n + 1), dtype=int)
    for i in range(m + 1):
        D[i, 0] = i
    for j in range(n + 1):
        D[0, j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            D[i, j] = min(
                D[i - 1, j] + 1,       # deletion
                D[i, j - 1] + 1,       # insertion
                D[i - 1, j - 1] + cost  # substitution / match
            )
    return D


def align(ref: List[str], hyp: List[str]) -> List[Tuple[str, str]]:
    """
    Return aligned pairs (ref_word_or_EPS, hyp_word_or_EPS).
    EPS = "" represents insertion or deletion.
    """
    D = edit_distance_matrix(ref, hyp)
    i, j = len(ref), len(hyp)
    pairs = []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (0 if ref[i-1] == hyp[j-1] else 1):
            pairs.append((ref[i - 1], hyp[j - 1]))
            i -= 1; j -= 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            pairs.append((ref[i - 1], ""))   # deletion
            i -= 1
        else:
            pairs.append(("", hyp[j - 1]))   # insertion
            j -= 1
    return list(reversed(pairs))

# ──────────────────────────────────────────────────────────────────────────────
# Lattice construction
# ──────────────────────────────────────────────────────────────────────────────

AGREEMENT_THRESHOLD = 0.5   # fraction of models that must agree for model-consensus to override ref

def build_lattice(
    reference:    List[str],
    model_outputs: Dict[str, List[str]],
    agreement_threshold: float = AGREEMENT_THRESHOLD,
) -> Lattice:
    """
    Build a lattice by:
      1. Aligning each model output to the reference.
      2. Collecting all alternatives per alignment position.
      3. For positions where ≥ agreement_threshold models agree on a word
         that differs from the reference, add that word to the lattice bin
         (possibly replacing the reference as the "correct" form).

    Returns a Lattice whose bins span the reference positions
    (plus insertion bins for model-only insertions).
    """
    model_names  = list(model_outputs.keys())
    n_models     = len(model_names)

    # Align every model to reference
    all_alignments: Dict[str, List[Tuple[str, str]]] = {}
    for name, hyp in model_outputs.items():
        all_alignments[name] = align(reference, hyp)

    # Find max alignment length
    max_len = max(len(a) for a in all_alignments.values())

    # Pad shorter alignments with ("", "") at the end
    padded: Dict[str, List[Tuple[str, str]]] = {}
    for name, aln in all_alignments.items():
        padded[name] = aln + [("", "")] * (max_len - len(aln))

    # Build bins
    bins: List[LatticeBin] = []
    bin_idx = 0

    col_idx = 0
    while col_idx < max_len:
        # Collect ref and hyp words at this column across models
        ref_words_at_col = [padded[m][col_idx][0] for m in model_names]
        hyp_words_at_col = [padded[m][col_idx][1] for m in model_names]

        ref_word = next((w for w in ref_words_at_col if w), "")

        # Count what models say at this position
        hyp_counter = Counter(w for w in hyp_words_at_col if w)
        most_common, mc_count = hyp_counter.most_common(1)[0] if hyp_counter else ("", 0)

        lb = LatticeBin(position=bin_idx)

        # Add reference word as primary alternative (if exists)
        if ref_word:
            lb.alternatives.append(ref_word)

        # Model consensus override
        if mc_count / n_models >= agreement_threshold and most_common != ref_word:
            # Models agree on something different from the reference
            # → add to alternatives (lattice accepts both)
            if most_common not in lb.alternatives:
                lb.alternatives.append(most_common)
            # If model consensus > threshold, mark reference as potentially wrong
            lb.metadata_note = (
                f"MODEL_CONSENSUS: {mc_count}/{n_models} models say '{most_common}'"
            )

        # Also add other model alternatives that appear ≥ 2 times (valid variants)
        for word, count in hyp_counter.items():
            if count >= 2 and word not in lb.alternatives:
                lb.alternatives.append(word)

        # Pure insertion bin (no ref word, but models insert something)
        if not ref_word and hyp_counter:
            lb.is_insertion = True
            lb.alternatives = list(hyp_counter.keys())

        # Pure deletion (ref has word, all models delete it)
        if ref_word and not any(hyp_words_at_col):
            lb.is_deletion = True

        if lb.alternatives or lb.is_deletion:
            bins.append(lb)
        bin_idx += 1
        col_idx += 1

    return Lattice(bins=bins, metadata={
        "n_models": n_models,
        "ref_len":  len(reference),
        "agreement_threshold": agreement_threshold,
    })

# ──────────────────────────────────────────────────────────────────────────────
# Lattice-WER computation
# ──────────────────────────────────────────────────────────────────────────────

def lattice_wer_for_model(
    lattice:    Lattice,
    hyp_words:  List[str],
) -> Tuple[float, int, int, int, int]:
    """
    Compute WER between `hyp_words` and the lattice.
    For each position in the lattice, the hypothesis word is "correct"
    if it matches ANY alternative in the lattice bin.

    Returns (wer, substitutions, deletions, insertions, ref_length).
    """
    # Re-align hypothesis to lattice bins
    # Lattice bins define the reference sequence
    lattice_ref = [
        b.alternatives[0] if b.alternatives else ""
        for b in lattice.bins
        if not b.is_insertion
    ]

    alignment = align(lattice_ref, hyp_words)

    # Build position → alternatives map for the lattice
    lat_alts: List[List[str]] = [
        b.alternatives for b in lattice.bins if not b.is_insertion
    ]

    S = D = I = 0
    ref_pos = 0

    for ref_w, hyp_w in alignment:
        if ref_w and hyp_w:
            # Substitution or match?
            if ref_pos < len(lat_alts):
                if hyp_w in lat_alts[ref_pos]:
                    pass   # correct — matches a lattice alternative
                else:
                    S += 1
                ref_pos += 1
            else:
                if ref_w != hyp_w:
                    S += 1
                ref_pos += 1
        elif ref_w and not hyp_w:
            # Deletion — but if this is a "deletion bin", don't penalise
            if ref_pos < len(lattice.bins) and lattice.bins[ref_pos].is_deletion:
                pass   # all models deleted it; don't penalise
            else:
                D += 1
            ref_pos += 1
        elif not ref_w and hyp_w:
            I += 1

    N   = max(len(lattice_ref), 1)
    wer = (S + D + I) / N
    return wer, S, D, I, N


def standard_wer(ref: List[str], hyp: List[str]) -> float:
    """Plain edit-distance WER."""
    if not ref:
        return 1.0 if hyp else 0.0
    D = edit_distance_matrix(ref, hyp)
    return D[len(ref)][len(hyp)] / len(ref)

# ──────────────────────────────────────────────────────────────────────────────
# Full evaluation run
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_all_models(
    reference:    str,
    model_outputs: Dict[str, str],
) -> pd.DataFrame:
    """
    Given reference text and dict of {model_name: hypothesis_text},
    return a DataFrame comparing standard WER vs. lattice WER.
    """
    ref_words = reference.lower().split()
    hyp_words_map = {name: hyp.lower().split() for name, hyp in model_outputs.items()}

    lattice = build_lattice(ref_words, hyp_words_map)

    rows = []
    for name, hyp_words in hyp_words_map.items():
        std_wer  = standard_wer(ref_words, hyp_words)
        lat_wer, S, D, I, N = lattice_wer_for_model(lattice, hyp_words)
        rows.append({
            "Model":            name,
            "Standard WER (%)": round(std_wer * 100, 2),
            "Lattice WER (%)":  round(lat_wer * 100, 2),
            "Delta (%)":        round((lat_wer - std_wer) * 100, 2),
            "S": S, "D": D, "I": I, "N": N,
            "Note": (
                "Penalised reduced" if lat_wer < std_wer else
                "Unchanged" if lat_wer == std_wer else
                "WER increased (true errors)"
            ),
        })

    df = pd.DataFrame(rows)
    return df, lattice


def print_lattice(lattice: Lattice):
    print("\n── Lattice Structure ──────────────────────────────────")
    for b in lattice.bins:
        flag = " [INS]" if b.is_insertion else " [DEL]" if b.is_deletion else ""
        note = getattr(b, "metadata_note", "")
        alts_str = " | ".join(b.alternatives) if b.alternatives else "ε"
        print(f"  Bin {b.position:2d}{flag}: [{alts_str}]  {note}")

# ──────────────────────────────────────────────────────────────────────────────
# Demo with the example from the question
# ──────────────────────────────────────────────────────────────────────────────

DEMO_REFERENCE = "उसने चौदह किताबें खरीदीं"

DEMO_MODEL_OUTPUTS = {
    "Model-A": "उसने 14 किताबें खरीदीं",           # number in digit — should be OK
    "Model-B": "उसने चौदह किताबे खरीदी",            # slight morphology variation
    "Model-C": "उसने चौदह पुस्तकें खरीदीं",         # synonym पुस्तकें = किताबें
    "Model-D": "उसने चौदह किताबें खरीदी",           # gender agreement variant
    "Model-E": "उसने चौदह किताबें खरीदा",           # clear error on verb agreement
}


def run_demo():
    print("=" * 70)
    print("LATTICE-BASED WER — DEMO")
    print("=" * 70)
    print(f"\nReference: {DEMO_REFERENCE}")
    print("\nModel outputs:")
    for name, hyp in DEMO_MODEL_OUTPUTS.items():
        print(f"  {name}: {hyp}")

    df, lattice = evaluate_all_models(DEMO_REFERENCE, DEMO_MODEL_OUTPUTS)
    print_lattice(lattice)

    print("\n── WER Comparison ─────────────────────────────────────")
    print(df[["Model", "Standard WER (%)", "Lattice WER (%)", "Delta (%)", "Note"]].to_string(index=False))

    # Save
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, "q4_lattice_wer.csv")
    df.to_csv(out_path, index=False)
    print(f"\nResults saved → {out_path}")


# ──────────────────────────────────────────────────────────────────────────────
# CLI — batch mode from JSON
# ──────────────────────────────────────────────────────────────────────────────

def run_from_file(input_path: str):
    """
    Input JSON schema:
    [
      {
        "id": "utt_001",
        "reference": "...",
        "models": {
          "Model-A": "...",
          "Model-B": "...",
          ...
        }
      },
      ...
    ]
    """
    with open(input_path, encoding="utf-8") as f:
        data = json.load(f)

    all_rows = []
    for item in data:
        df, _ = evaluate_all_models(item["reference"], item["models"])
        df.insert(0, "id", item["id"])
        all_rows.append(df)

    combined = pd.concat(all_rows, ignore_index=True)

    print("\n── Aggregate Results ──────────────────────────────────")
    agg = combined.groupby("Model")[["Standard WER (%)", "Lattice WER (%)"]].mean().round(2)
    print(agg.to_string())

    out_path = os.path.join(OUTPUT_DIR, "q4_lattice_wer_batch.csv")
    combined.to_csv(out_path, index=False)
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lattice-based WER")
    parser.add_argument("--demo",  action="store_true", help="Run built-in demo")
    parser.add_argument("--input", default=None, help="JSON file with model outputs")
    args = parser.parse_args()

    if args.demo or args.input is None:
        run_demo()
    else:
        run_from_file(args.input)
