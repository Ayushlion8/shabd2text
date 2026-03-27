"""
q1_preprocess.py
────────────────
Downloads audio + transcriptions from GCS, resamples, normalises text,
and writes a HuggingFace-compatible dataset to disk.

Run:
    python q1_preprocess.py --manifest data/manifest.csv
"""

import argparse
import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import pandas as pd
import requests
import soundfile as sf
from datasets import Audio, Dataset, DatasetDict
from tqdm import tqdm

from config import (
    AUDIO_DIR, TRANS_DIR, META_DIR, PROCESSED_DIR,
    SAMPLE_RATE, MIN_AUDIO_DURATION, MAX_AUDIO_DURATION,
    build_transcription_url, build_recording_url, build_metadata_url,
)

# ──────────────────────────────────────────────────────────────────────────────
# Download helpers
# ──────────────────────────────────────────────────────────────────────────────

def safe_get(url: str, timeout: int = 30) -> Optional[requests.Response]:
    try:
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        return r
    except Exception as e:
        print(f"  [WARN] fetch failed: {url}  → {e}")
        return None


def download_audio(user_id: str, recording_id: str) -> Optional[str]:
    """Download wav and return local path, or None on failure."""
    url = build_recording_url(user_id, recording_id)
    local = os.path.join(AUDIO_DIR, f"{recording_id}.wav")
    if os.path.exists(local):
        return local
    r = safe_get(url)
    if r is None:
        return None
    with open(local, "wb") as f:
        f.write(r.content)
    return local


def download_transcription(user_id: str, recording_id: str) -> Optional[dict]:
    url = build_transcription_url(user_id, recording_id)
    local = os.path.join(TRANS_DIR, f"{recording_id}_transcription.json")
    if os.path.exists(local):
        return json.load(open(local, encoding="utf-8"))
    r = safe_get(url)
    if r is None:
        return None
    data = r.json()
    json.dump(data, open(local, "w", encoding="utf-8"), ensure_ascii=False)
    return data


def download_metadata(user_id: str, recording_id: str) -> Optional[dict]:
    url = build_metadata_url(user_id, recording_id)
    local = os.path.join(META_DIR, f"{recording_id}_metadata.json")
    if os.path.exists(local):
        return json.load(open(local, encoding="utf-8"))
    r = safe_get(url)
    if r is None:
        return None
    data = r.json()
    json.dump(data, open(local, "w", encoding="utf-8"), ensure_ascii=False)
    return data

# ──────────────────────────────────────────────────────────────────────────────
# Audio processing
# ──────────────────────────────────────────────────────────────────────────────

def load_resample(path: str, target_sr: int = SAMPLE_RATE) -> Optional[np.ndarray]:
    """Load audio, resample to target_sr, convert to mono float32."""
    try:
        audio, sr = librosa.load(path, sr=target_sr, mono=True)
        return audio.astype(np.float32)
    except Exception as e:
        print(f"  [WARN] audio load error: {path} → {e}")
        return None


def rms_normalize(audio: np.ndarray, target_rms: float = 0.05) -> np.ndarray:
    rms = np.sqrt(np.mean(audio ** 2))
    if rms < 1e-9:
        return audio
    return audio * (target_rms / rms)


def trim_silence(audio: np.ndarray, sr: int = SAMPLE_RATE,
                  top_db: float = 30.0) -> np.ndarray:
    trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
    return trimmed

# ──────────────────────────────────────────────────────────────────────────────
# Text normalisation
# ──────────────────────────────────────────────────────────────────────────────

DEVANAGARI_PUNCT = re.compile(r"[।॥]")          # Danda / double danda
NON_DEVANAGARI   = re.compile(                    # keep Devanagari, ASCII alphanum, space
    r"[^\u0900-\u097F\u0020a-zA-Z0-9\u200C\u200D]"
)
MULTI_SPACE      = re.compile(r"\s{2,}")

DEVANAGARI_NUKTA_MAP = {                          # common nukta normalisation
    "\u0928\u093C": "\u0929",   # ऩ → ण
    "\u0930\u093C": "\u0931",   # ऱ
    "\u0915\u093C": "\u0958",   # क़
    "\u0916\u093C": "\u0959",   # ख़
    "\u0917\u093C": "\u095A",   # ग़
    "\u091C\u093C": "\u095B",   # ज़
    "\u0921\u093C": "\u095C",   # ड़
    "\u0922\u093C": "\u095D",   # ढ़
    "\u092B\u093C": "\u095E",   # फ़
    "\u092F\u093C": "\u095F",   # य़
}


def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    # NFC normalisation
    text = unicodedata.normalize("NFC", text)
    # Replace dandas with space
    text = DEVANAGARI_PUNCT.sub(" ", text)
    # Apply nukta map
    for src, tgt in DEVANAGARI_NUKTA_MAP.items():
        text = text.replace(src, tgt)
    # Remove remaining unwanted characters
    text = NON_DEVANAGARI.sub(" ", text)
    # Collapse spaces
    text = MULTI_SPACE.sub(" ", text).strip()
    return text


def extract_transcript(trans_json: dict) -> str:
    """Pull the transcript string from various possible JSON shapes."""
    for key in ("transcript", "text", "transcription", "sentence"):
        if key in trans_json and isinstance(trans_json[key], str):
            return trans_json[key]
    # Nested {"data": {"transcript": ...}}
    if "data" in trans_json:
        return extract_transcript(trans_json["data"])
    return ""

# ──────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ──────────────────────────────────────────────────────────────────────────────

def process_manifest(manifest_path: str) -> DatasetDict:
    """
    manifest CSV must have columns: user_id, recording_id
    (other columns like language/duration are optional but used for filtering)
    """
    df = pd.read_csv(manifest_path)
    required = {"user_id", "recording_id"}
    assert required.issubset(df.columns), f"Manifest missing columns: {required - set(df.columns)}"

    # Optional: filter to Hindi only
    if "language" in df.columns:
        df = df[df["language"] == "hi"].reset_index(drop=True)

    print(f"Total recordings in manifest: {len(df)}")

    records = []
    skipped = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Downloading & preprocessing"):
        uid = str(row["user_id"])
        rid = str(row["recording_id"])

        # ── Audio ──────────────────────────────────────────────────────────
        audio_path = download_audio(uid, rid)
        if audio_path is None:
            skipped += 1
            continue

        audio = load_resample(audio_path)
        if audio is None:
            skipped += 1
            continue

        duration = len(audio) / SAMPLE_RATE
        if not (MIN_AUDIO_DURATION <= duration <= MAX_AUDIO_DURATION):
            skipped += 1
            continue

        audio = trim_silence(audio)
        audio = rms_normalize(audio)

        # Save processed wav
        proc_path = os.path.join(PROCESSED_DIR, f"{rid}.wav")
        sf.write(proc_path, audio, SAMPLE_RATE)

        # ── Transcription ─────────────────────────────────────────────────
        trans_json = download_transcription(uid, rid)
        if trans_json is None:
            skipped += 1
            continue

        raw_text = extract_transcript(trans_json)
        text = normalize_text(raw_text)
        if len(text) < 2:
            skipped += 1
            continue

        records.append({
            "recording_id":  rid,
            "user_id":       uid,
            "audio":         proc_path,
            "sentence":      text,
            "duration":      round(duration, 3),
        })

    print(f"Kept {len(records)} samples, skipped {skipped}.")

    # ── Build HuggingFace Dataset ──────────────────────────────────────────
    raw_df   = pd.DataFrame(records)
    hf_ds    = Dataset.from_pandas(raw_df).cast_column("audio", Audio(sampling_rate=SAMPLE_RATE))

    # 90/10 train-test split (use the 10% as local val; FLEURS is the real test)
    split = hf_ds.train_test_split(test_size=0.1, seed=42)
    ds = DatasetDict({"train": split["train"], "validation": split["test"]})

    ds.save_to_disk(os.path.join(PROCESSED_DIR, "hf_dataset"))
    print(f"Dataset saved → {PROCESSED_DIR}/hf_dataset")
    print(ds)
    return ds


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess Hindi ASR dataset")
    parser.add_argument("--manifest", required=True,
                        help="CSV with columns user_id, recording_id")
    args = parser.parse_args()
    process_manifest(args.manifest)
