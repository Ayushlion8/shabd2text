# Josh Talks — AI Researcher Intern Assignment
## Hindi ASR: Fine-tuning, Cleanup, Spelling & Lattice WER

---

## Project Structure

```
josh_talks_asr/
├── config.py                   # All paths, constants, hyperparameters
├── requirements.txt
├── main.py                     # Single entry point for everything
│
├── q1_preprocess.py            # Q1-a: Download + preprocess dataset
├── q1_finetune.py              # Q1-b: Fine-tune Whisper-small
├── q1_evaluate.py              # Q1-c/d/e/f/g: Evaluate + error analysis
│
├── q2_number_normalization.py  # Q2-a: Hindi number-word → digit
├── q2_english_detection.py     # Q2-b: English word tagging
├── q2_pipeline.py              # Q2: Full cleanup pipeline + WER comparison
│
├── q3_spelling_checker.py      # Q3: Hindi spelling classifier
│
└── q4_lattice_wer.py           # Q4: Lattice construction + lattice-WER
```

---

## Setup

```bash
pip install -r requirements.txt

# If using CUDA GPU (recommended for training):
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

---

## Data Preparation

### Manifest CSV
Create `data/manifest.csv` with columns:

```
user_id,recording_id,language,duration
967179,825780,hi,12.4
967179,825781,hi,8.7
...
```

The scripts auto-build the GCS URLs:
- Audio:          `https://storage.googleapis.com/upload_goai/{user_id}/{recording_id}.wav`
- Transcription:  `https://storage.googleapis.com/upload_goai/{user_id}/{recording_id}_transcription.json`
- Metadata:       `https://storage.googleapis.com/upload_goai/{user_id}/{recording_id}_metadata.json`

### Unique wordlist (for Q3)
Place the ~177k-word file at `data/unique_words.txt` (one word per line).

---

## Running

### Run everything
```bash
python main.py \
    --manifest data/manifest.csv \
    --wordlist data/unique_words.txt
```

### Run Q1 only (fine-tuning takes ~4–8h on A100)
```bash
python main.py --q1_only --manifest data/manifest.csv

# Skip training if model already exists:
python main.py --q1_only --manifest data/manifest.csv --skip_train
```

### Run Q2 only (cleanup pipeline)
```bash
python main.py --q2_only --manifest data/manifest.csv

# Or run demos standalone:
python q2_number_normalization.py
python q2_english_detection.py
```

### Run Q3 only (spelling check)
```bash
python main.py --q3_only --wordlist data/unique_words.txt
```

### Run Q4 demo
```bash
python main.py --q4_demo
# Or:
python q4_lattice_wer.py --demo

# Batch mode with your own JSON:
python q4_lattice_wer.py --input data/asr_outputs.json
```

---

## Outputs

All results go to `outputs/`:

| File | Contents |
|------|----------|
| `wer_table.csv` | Baseline vs fine-tuned WER on FLEURS |
| `error_samples.csv` | ≥25 systematically sampled error utterances |
| `error_taxonomy.md` | Error categories + examples + proposed fixes |
| `q2_pipeline_output.csv` | Raw ASR → normalised → tagged transcript |
| `q2_wer_comparison.csv` | WER before/after number normalisation |
| `q3_spelling_results.csv` | word, label, confidence, reason |
| `q3_low_confidence_review.csv` | 40-50 low-confidence words for manual review |
| `q4_lattice_wer.csv` | Standard vs lattice WER per model |

---

## Design Decisions

### Q1 — Preprocessing Steps
1. Download audio + JSON transcriptions from GCS
2. Resample to 16 kHz mono float32
3. Trim leading/trailing silence (librosa, top_db=30)
4. RMS normalise to 0.05
5. Filter: 0.5s ≤ duration ≤ 30s (Whisper hard limit)
6. Normalise text: NFC, remove dandas, collapse spaces
7. 90/10 train/validation split

### Q2 — Number Normalisation Edge Cases
- `दो-चार बातें` → **kept** (idiomatic "a few things")
- `तीन बजे` → **kept** (time expression)
- `पहले आओ` → **kept** (ordinal, not cardinal)
- `एक हज़ार` → `1000` (compound, converted)

### Q3 — Spelling Classification Pipeline
1. Character validity (valid Devanagari code-points only)
2. Invalid internal sequences (double halant, consecutive vowel signs)
3. Devanagari loanword passthrough (English words transcribed in Devanagari)
4. Dictionary exact match (high confidence correct)
5. Morphological suffix/prefix plausibility
6. Character 4-gram LM perplexity threshold

### Q4 — Lattice WER Algorithm
- **Alignment unit:** Word (clear boundaries, standard in ASR literature)
- **Lattice construction:** Align each model to reference; collect all alternatives per bin
- **Model consensus:** If ≥50% of models agree on a word different from reference, both are accepted
- **Insertion bins:** Created for positions where models insert words not in reference
- **Deletion bins:** Marked when all models delete a reference word (likely reference error)
- **WER computation:** Match against ANY lattice alternative; insertions into deletion bins not penalised

---

## Implemented Fix (Q1-g)

**Fix: Forced decoder language tokens**

Added `forced_decoder_ids` during fine-tuning to lock the model to Hindi
transcription mode, preventing mid-utterance language switches.

```python
model.generation_config.forced_decoder_ids = \
    processor.get_decoder_prompt_ids(language="hi", task="transcribe")
```

**Before:** `मैं कल आऊंगा I will come tomorrow`  (language switch hallucination)
**After:**  `मैं कल आऊंगा`  ✓
