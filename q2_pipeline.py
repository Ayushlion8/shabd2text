"""
q2_pipeline.py
──────────────
End-to-end ASR cleanup pipeline:
  1. Run pretrained Whisper-small on audio to get raw ASR transcripts
  2. Apply number normalisation
  3. Apply English word tagging
  4. Measure WER before/after normalisation

Run:
    python q2_pipeline.py --dataset data/processed/hf_dataset --n_samples 200
"""

import argparse
import json
import os
from typing import List, Tuple

import pandas as pd
import torch
from datasets import load_from_disk, Audio
from tqdm import tqdm
import evaluate

from config import WHISPER_BASE_MODEL, SAMPLE_RATE, OUTPUT_DIR, LANGUAGE, TASK
from q2_number_normalization import normalize_numbers
from q2_english_detection import tag_transcript

wer_metric = evaluate.load("wer")

# ──────────────────────────────────────────────────────────────────────────────
# Step 1: Generate raw Whisper-small transcripts
# ──────────────────────────────────────────────────────────────────────────────

def generate_raw_transcripts(dataset, n_samples: int = 200) -> List[dict]:
    """Transcribe n_samples utterances with the pretrained baseline model."""
    from transformers import pipeline as hf_pipeline

    device = 0 if torch.cuda.is_available() else -1

    print(f"Loading {WHISPER_BASE_MODEL} for raw transcription …")
    asr = hf_pipeline(
        task="automatic-speech-recognition",
        model=WHISPER_BASE_MODEL,
        generate_kwargs={"language": LANGUAGE, "task": TASK},
        device=device,
        chunk_length_s=30,
    )

    # Take n_samples from validation split (or train if validation absent)
    split = dataset.get("validation", dataset.get("train"))
    samples = list(split.select(range(min(n_samples, len(split)))))

    results = []
    for sample in tqdm(samples, desc="Transcribing"):
        audio_array = sample["audio"]["array"]
        raw_pred    = asr(audio_array)["text"].strip()
        reference   = sample["sentence"]
        results.append({
            "id":        sample.get("recording_id", ""),
            "reference": reference,
            "raw_asr":   raw_pred,
        })

    return results

# ──────────────────────────────────────────────────────────────────────────────
# Step 2+3: Apply cleanup
# ──────────────────────────────────────────────────────────────────────────────

def run_cleanup_pipeline(raw_results: List[dict]) -> List[dict]:
    enriched = []
    for r in tqdm(raw_results, desc="Cleanup pipeline"):
        asr_text = r["raw_asr"]

        # Number normalisation
        normalised_text, num_log = normalize_numbers(asr_text)

        # English tagging (on normalised text)
        tagged_text, english_words = tag_transcript(normalised_text)

        enriched.append({
            **r,
            "normalised": normalised_text,
            "tagged":     tagged_text,
            "en_words":   english_words,
            "num_log":    num_log,
        })
    return enriched

# ──────────────────────────────────────────────────────────────────────────────
# Step 4: WER before / after
# ──────────────────────────────────────────────────────────────────────────────

def compute_wer_comparison(results: List[dict]) -> pd.DataFrame:
    refs = [r["reference"] for r in results]

    raw_preds   = [r["raw_asr"]    for r in results]
    norm_preds  = [r["normalised"] for r in results]

    # Filter non-empty refs
    def _wer(preds, refs_):
        pairs = [(p, r) for p, r in zip(preds, refs_) if len(r.strip()) > 0]
        if not pairs:
            return float("nan")
        ps, rs = zip(*pairs)
        return round(wer_metric.compute(predictions=list(ps), references=list(rs)) * 100, 2)

    wer_raw  = _wer(raw_preds,  refs)
    wer_norm = _wer(norm_preds, refs)

    table = pd.DataFrame([
        {"Pipeline Stage":    "Raw Whisper-small output", "WER (%)": wer_raw},
        {"Pipeline Stage":    "After number normalisation", "WER (%)": wer_norm},
        {"Pipeline Stage":    "Delta",  "WER (%)": round(wer_norm - wer_raw, 2)},
    ])

    print("\n── WER Comparison ─────────────────────────────")
    print(table.to_string(index=False))

    return table

# ──────────────────────────────────────────────────────────────────────────────
# Save outputs
# ──────────────────────────────────────────────────────────────────────────────

def save_outputs(results: List[dict], wer_table: pd.DataFrame):
    out_path  = os.path.join(OUTPUT_DIR, "q2_pipeline_output.csv")
    wer_path  = os.path.join(OUTPUT_DIR, "q2_wer_comparison.csv")

    df = pd.DataFrame(results)
    # Serialise list columns
    df["en_words"] = df["en_words"].apply(lambda x: ", ".join(x) if x else "")
    df["num_log"]  = df["num_log"].apply(json.dumps)
    df.to_csv(out_path, index=False, encoding="utf-8-sig")

    wer_table.to_csv(wer_path, index=False)

    print(f"\nPipeline output saved → {out_path}")
    print(f"WER comparison saved  → {wer_path}")

    # Print a few illustrative examples
    print("\n── Example conversions ────────────────────────")
    for r in results[:10]:
        if r["num_log"]:
            print(f"\n  REF : {r['reference']}")
            print(f"  RAW : {r['raw_asr']}")
            print(f"  NORM: {r['normalised']}")
            if r["en_words"]:
                print(f"  EN  : {r['en_words']}")

# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main(dataset_path: str, n_samples: int = 200):
    ds = load_from_disk(dataset_path)

    raw_results     = generate_raw_transcripts(ds, n_samples)
    cleaned_results = run_cleanup_pipeline(raw_results)
    wer_table       = compute_wer_comparison(cleaned_results)
    save_outputs(cleaned_results, wer_table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Q2 ASR cleanup pipeline")
    parser.add_argument("--dataset",   default="data/processed/hf_dataset")
    parser.add_argument("--n_samples", type=int, default=200)
    args = parser.parse_args()
    main(args.dataset, args.n_samples)
