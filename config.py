# config.py — Central configuration for all modules

import os

# ─────────────────────────────────────────────
# GCS URL patterns
# ─────────────────────────────────────────────
GCS_BASE = "https://storage.googleapis.com/upload_goai"

def build_transcription_url(user_id: str, recording_id: str) -> str:
    return f"{GCS_BASE}/{user_id}/{recording_id}_transcription.json"

def build_recording_url(user_id: str, recording_id: str) -> str:
    return f"{GCS_BASE}/{user_id}/{recording_id}.wav"

def build_metadata_url(user_id: str, recording_id: str) -> str:
    return f"{GCS_BASE}/{user_id}/{recording_id}_metadata.json"

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
DATA_DIR        = "data"
AUDIO_DIR       = os.path.join(DATA_DIR, "audio")
TRANS_DIR       = os.path.join(DATA_DIR, "transcriptions")
META_DIR        = os.path.join(DATA_DIR, "metadata")
PROCESSED_DIR   = os.path.join(DATA_DIR, "processed")
OUTPUT_DIR      = "outputs"

for d in [DATA_DIR, AUDIO_DIR, TRANS_DIR, META_DIR, PROCESSED_DIR, OUTPUT_DIR]:
    os.makedirs(d, exist_ok=True)

# ─────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────
WHISPER_BASE_MODEL  = "openai/whisper-small"
FINETUNED_MODEL_DIR = "outputs/whisper-small-hindi-finetuned"
LANGUAGE            = "hi"
TASK                = "transcribe"
SAMPLE_RATE         = 16_000

# ─────────────────────────────────────────────
# Training hyperparams
# ─────────────────────────────────────────────
TRAIN_BATCH_SIZE    = 8
EVAL_BATCH_SIZE     = 8
GRADIENT_ACCUM      = 2
LR                  = 1e-5
MAX_STEPS           = 4000
WARMUP_STEPS        = 500
EVAL_STEPS          = 500
SAVE_STEPS          = 500
MAX_AUDIO_DURATION  = 30.0   # seconds – Whisper hard limit
MIN_AUDIO_DURATION  = 0.5

# ─────────────────────────────────────────────
# FLEURS
# ─────────────────────────────────────────────
FLEURS_DATASET      = "google/fleurs"
FLEURS_LANG         = "hi_in"
FLEURS_SPLIT        = "test"
