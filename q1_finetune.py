"""
q1_finetune.py
──────────────
Fine-tunes openai/whisper-small on the preprocessed Hindi dataset.

Run:
    python q1_finetune.py --dataset data/processed/hf_dataset
"""

import argparse
import os

import torch
from datasets import DatasetDict, load_from_disk
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperFeatureExtractor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
    WhisperTokenizer,
    EarlyStoppingCallback,
)
from transformers.models.whisper.english_normalizer import BasicTextNormalizer
import evaluate

from dataclasses import dataclass
from typing import Any, Dict, List, Union
import numpy as np

from config import (
    WHISPER_BASE_MODEL, FINETUNED_MODEL_DIR, LANGUAGE, TASK,
    SAMPLE_RATE, TRAIN_BATCH_SIZE, EVAL_BATCH_SIZE,
    GRADIENT_ACCUM, LR, MAX_STEPS, WARMUP_STEPS,
    EVAL_STEPS, SAVE_STEPS,
)

# ──────────────────────────────────────────────────────────────────────────────
# Processor / Feature extractor
# ──────────────────────────────────────────────────────────────────────────────

def load_processor():
    feature_extractor = WhisperFeatureExtractor.from_pretrained(WHISPER_BASE_MODEL)
    tokenizer = WhisperTokenizer.from_pretrained(
        WHISPER_BASE_MODEL, language=LANGUAGE, task=TASK
    )
    processor = WhisperProcessor.from_pretrained(
        WHISPER_BASE_MODEL, language=LANGUAGE, task=TASK
    )
    return feature_extractor, tokenizer, processor

# ──────────────────────────────────────────────────────────────────────────────
# Dataset preparation
# ──────────────────────────────────────────────────────────────────────────────

def prepare_dataset(batch, feature_extractor, tokenizer):
    """Map function: audio → features, text → token ids."""
    audio = batch["audio"]
    # Feature extraction
    batch["input_features"] = feature_extractor(
        audio["array"],
        sampling_rate=audio["sampling_rate"],
        return_tensors="pt",
    ).input_features[0]
    # Tokenize
    batch["labels"] = tokenizer(batch["sentence"]).input_ids
    return batch

# ──────────────────────────────────────────────────────────────────────────────
# Data collator (dynamic padding)
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        # Input features (mel spectrograms) — already fixed length from Whisper
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        # Labels
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch   = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        # Replace padding token with -100 to ignore in loss
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        # Remove BOS if already prepended
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch

# ──────────────────────────────────────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────────────────────────────────────

def build_compute_metrics(tokenizer):
    wer_metric  = evaluate.load("wer")
    normalizer  = BasicTextNormalizer()

    def compute_metrics(pred):
        pred_ids   = pred.predictions
        label_ids  = pred.label_ids
        label_ids[label_ids == -100] = tokenizer.pad_token_id

        pred_str  = tokenizer.batch_decode(pred_ids,  skip_special_tokens=True)
        label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        # Normalise before WER
        pred_str_norm  = [normalizer(p) for p in pred_str]
        label_str_norm = [normalizer(l) for l in label_str]

        # Filter empty references
        filtered = [(p, l) for p, l in zip(pred_str_norm, label_str_norm) if len(l.strip()) > 0]
        if not filtered:
            return {"wer": 1.0}
        preds, refs = zip(*filtered)
        wer = wer_metric.compute(predictions=list(preds), references=list(refs))
        return {"wer": round(100 * wer, 2)}

    return compute_metrics

# ──────────────────────────────────────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────────────────────────────────────

def finetune(dataset_path: str):
    print("Loading processor …")
    feature_extractor, tokenizer, processor = load_processor()

    print("Loading dataset …")
    ds = load_from_disk(dataset_path)

    print("Preparing dataset …")
    ds = ds.map(
        lambda b: prepare_dataset(b, feature_extractor, tokenizer),
        remove_columns=ds["train"].column_names,
        num_proc=4,
        desc="Preprocessing",
    )

    print("Loading model …")
    model = WhisperForConditionalGeneration.from_pretrained(WHISPER_BASE_MODEL)
    model.generation_config.language = LANGUAGE
    model.generation_config.task     = TASK
    model.generation_config.forced_decoder_ids = None

    collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )
    compute_metrics = build_compute_metrics(tokenizer)

    training_args = Seq2SeqTrainingArguments(
        output_dir=FINETUNED_MODEL_DIR,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUM,
        learning_rate=LR,
        warmup_steps=WARMUP_STEPS,
        max_steps=MAX_STEPS,
        gradient_checkpointing=True,
        fp16=torch.cuda.is_available(),
        evaluation_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_steps=SAVE_STEPS,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        predict_with_generate=True,
        generation_max_length=225,
        report_to=["tensorboard"],
        logging_steps=25,
        push_to_hub=False,
        remove_unused_columns=False,
        label_names=["labels"],
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        data_collator=collator,
        compute_metrics=compute_metrics,
        tokenizer=processor.feature_extractor,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    print("Starting training …")
    trainer.train()
    trainer.save_model(FINETUNED_MODEL_DIR)
    processor.save_pretrained(FINETUNED_MODEL_DIR)
    print(f"Model saved → {FINETUNED_MODEL_DIR}")

# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune Whisper-small on Hindi ASR")
    parser.add_argument("--dataset", default="data/processed/hf_dataset",
                        help="Path to HuggingFace dataset saved by q1_preprocess.py")
    args = parser.parse_args()
    finetune(args.dataset)
