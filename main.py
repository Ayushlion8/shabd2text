"""
main.py
───────
Orchestrator for the Josh Talks AI Researcher Intern assignment.

Usage:
    # Run everything
    python main.py --manifest data/manifest.csv --wordlist data/unique_words.txt

    # Run individual questions
    python main.py --q1_only --manifest data/manifest.csv
    python main.py --q2_only --manifest data/manifest.csv
    python main.py --q3_only --wordlist data/unique_words.txt
    python main.py --q4_demo

    # Skip training (use existing fine-tuned model)
    python main.py --manifest data/manifest.csv --skip_train
"""

import argparse
import os
import sys

from config import FINETUNED_MODEL_DIR, PROCESSED_DIR, OUTPUT_DIR


def run_q1(manifest: str, skip_train: bool = False):
    print("\n" + "=" * 70)
    print("QUESTION 1 — Whisper Fine-Tuning & Evaluation")
    print("=" * 70)

    # Step 1a: Preprocess
    from q1_preprocess import process_manifest
    ds = process_manifest(manifest)

    if not skip_train:
        # Step 1b: Fine-tune
        from q1_finetune import finetune
        finetune(os.path.join(PROCESSED_DIR, "hf_dataset"))
    else:
        print("[INFO] Skipping fine-tuning (--skip_train set).")

    # Step 1c-g: Evaluate, error analysis, taxonomy
    from q1_evaluate import main as eval_main
    eval_main(run_baseline=True)


def run_q2(manifest: str):
    print("\n" + "=" * 70)
    print("QUESTION 2 — ASR Cleanup Pipeline")
    print("=" * 70)

    ds_path = os.path.join(PROCESSED_DIR, "hf_dataset")
    if not os.path.isdir(ds_path):
        print(f"[ERROR] Dataset not found at {ds_path}. Run Q1 preprocessing first.")
        sys.exit(1)

    # Demo mode
    print("\n── Number Normalisation Demo ──")
    from q2_number_normalization import run_demo as num_demo
    num_demo()

    print("\n── English Detection Demo ──")
    from q2_english_detection import run_demo as en_demo
    en_demo()

    # Full pipeline with WER
    from q2_pipeline import main as pipeline_main
    pipeline_main(ds_path, n_samples=200)


def run_q3(wordlist: str):
    print("\n" + "=" * 70)
    print("QUESTION 3 — Hindi Spelling Checker")
    print("=" * 70)
    from q3_spelling_checker import main as spell_main
    spell_main(wordlist)


def run_q4():
    print("\n" + "=" * 70)
    print("QUESTION 4 — Lattice-Based WER")
    print("=" * 70)
    from q4_lattice_wer import run_demo
    run_demo()


def main():
    parser = argparse.ArgumentParser(
        description="Josh Talks AI Researcher Intern Assignment — Full Pipeline"
    )
    parser.add_argument("--manifest",   default=None,
                        help="CSV manifest (user_id, recording_id) for Q1/Q2")
    parser.add_argument("--wordlist",   default=None,
                        help="Unique words text file for Q3")
    parser.add_argument("--skip_train", action="store_true",
                        help="Skip Whisper fine-tuning in Q1")
    parser.add_argument("--q1_only",    action="store_true")
    parser.add_argument("--q2_only",    action="store_true")
    parser.add_argument("--q3_only",    action="store_true")
    parser.add_argument("--q4_demo",    action="store_true")

    args = parser.parse_args()

    if args.q4_demo:
        run_q4()
        return

    if args.q1_only:
        if not args.manifest:
            parser.error("--manifest required for Q1")
        run_q1(args.manifest, args.skip_train)
        return

    if args.q2_only:
        if not args.manifest:
            parser.error("--manifest required for Q2")
        run_q2(args.manifest)
        return

    if args.q3_only:
        if not args.wordlist:
            parser.error("--wordlist required for Q3")
        run_q3(args.wordlist)
        return

    # ── Run everything ────────────────────────────────────────────────────────
    if not args.manifest:
        parser.error("--manifest required (or use --q3_only / --q4_demo)")
    if not args.wordlist:
        print("[WARN] --wordlist not provided; Q3 will be skipped.")

    run_q1(args.manifest, args.skip_train)
    run_q2(args.manifest)
    if args.wordlist:
        run_q3(args.wordlist)
    run_q4()

    print("\n" + "=" * 70)
    print(f"All outputs saved to: {OUTPUT_DIR}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
