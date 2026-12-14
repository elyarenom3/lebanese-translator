# ──────────────────────────────────────────────────────────────────────────────
# 1. Environment setup
# ──────────────────────────────────────────────────────────────────────────────

from google.colab import files

uploaded = files.upload()

from google.colab import drive

drive.mount("/content/drive")

import subprocess, sys

subprocess.check_call(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "transformers",
        "datasets",
        "evaluate",
        "sacrebleu",
        "accelerate",
        "sentencepiece",
        "pandas",
        "scikit-learn",
    ]
)

# ──────────────────────────────────────────────────────────────────────────────
# 2. Imports
# ──────────────────────────────────────────────────────────────────────────────

import os
import shutil
import inspect
import numpy as np
import pandas as pd
import torch
import evaluate

from sklearn.model_selection import train_test_split
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    set_seed,
)

# ──────────────────────────────────────────────────────────────────────────────
# 3. Configuration
# ──────────────────────────────────────────────────────────────────────────────

MODEL_NAME = "facebook/nllb-200-distilled-600M"

SRC_LANG = "eng_Latn"
TGT_LANG = "arb_Arab"
SOURCE_COLUMN = "english"
TARGET_COLUMN = "arabic"

DATA_FILENAME = next(iter(uploaded))
DATA_PATH = f"/content/{DATA_FILENAME}"

BASE_OUTPUT_DIR = "/content/drive/MyDrive/COLAB"
OUTPUT_SUBDIR = "nllb_en_to_lebanese_ar"
ARCHIVE_NAME = "nllb_en_to_lebanese_ar"

MAX_SOURCE_LENGTH = 128
MAX_TARGET_LENGTH = 128

BATCH_SIZE = 4
GRAD_ACCUM = 4
NUM_EPOCHS = 4
LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.01
NUM_BEAMS = 4
SEED = 42

EXAMPLES = [
    "I want to call my mother tonight.",
    "She cannot fix the phone in the morning.",
    "We are going to the university tomorrow.",
]

set_seed(SEED)
OUTPUT_DIR = os.path.join(BASE_OUTPUT_DIR, OUTPUT_SUBDIR)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ──────────────────────────────────────────────────────────────────────────────
# 4. Data loading and cleaning
# ──────────────────────────────────────────────────────────────────────────────

df = pd.read_csv(DATA_PATH)

print("Columns:", df.columns.tolist())
print(df.head())

df = df[[SOURCE_COLUMN, TARGET_COLUMN]].dropna().copy()
df[SOURCE_COLUMN] = df[SOURCE_COLUMN].astype(str).str.strip()
df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(str).str.strip()
df = df[(df[SOURCE_COLUMN] != "") & (df[TARGET_COLUMN] != "")]
df = df.drop_duplicates().reset_index(drop=True)

print("Rows after cleaning:", len(df))

# ──────────────────────────────────────────────────────────────────────────────
# 5. Train / validation / test split
# ──────────────────────────────────────────────────────────────────────────────

train_df, temp_df = train_test_split(df, test_size=0.2, random_state=SEED)
val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=SEED)

print(f"train: {len(train_df)}  |  validation: {len(val_df)}  |  test: {len(test_df)}")

dataset = DatasetDict(
    {
        "train": Dataset.from_pandas(
            train_df[[SOURCE_COLUMN, TARGET_COLUMN]].reset_index(drop=True),
            preserve_index=False,
        ),
        "validation": Dataset.from_pandas(
            val_df[[SOURCE_COLUMN, TARGET_COLUMN]].reset_index(drop=True),
            preserve_index=False,
        ),
        "test": Dataset.from_pandas(
            test_df[[SOURCE_COLUMN, TARGET_COLUMN]].reset_index(drop=True),
            preserve_index=False,
        ),
    }
)

# ──────────────────────────────────────────────────────────────────────────────
# 6. Tokenizer and model
# ──────────────────────────────────────────────────────────────────────────────

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    src_lang=SRC_LANG,
    tgt_lang=TGT_LANG,
)

model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

# ──────────────────────────────────────────────────────────────────────────────
# 7. Preprocessing
# ──────────────────────────────────────────────────────────────────────────────


def preprocess_function(batch):
    tokenizer.src_lang = SRC_LANG

    model_inputs = tokenizer(
        batch[SOURCE_COLUMN],
        max_length=MAX_SOURCE_LENGTH,
        truncation=True,
    )

    labels = tokenizer(
        text_target=batch[TARGET_COLUMN],
        max_length=MAX_TARGET_LENGTH,
        truncation=True,
    )

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


tokenized_dataset = dataset.map(
    preprocess_function,
    batched=True,
    remove_columns=dataset["train"].column_names,
)

data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

# ──────────────────────────────────────────────────────────────────────────────
# 8. Metrics
# ──────────────────────────────────────────────────────────────────────────────

bleu_metric = evaluate.load("sacrebleu")
chrf_metric = evaluate.load("chrf")


def compute_metrics(eval_pred):
    preds, labels = eval_pred

    if isinstance(preds, tuple):
        preds = preds[0]

    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)

    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    decoded_preds = [x.strip() for x in decoded_preds]
    decoded_labels = [x.strip() for x in decoded_labels]

    bleu = bleu_metric.compute(
        predictions=decoded_preds,
        references=[[x] for x in decoded_labels],
    )["score"]

    chrf = chrf_metric.compute(
        predictions=decoded_preds,
        references=decoded_labels,
    )["score"]

    exact = sum(p == l for p, l in zip(decoded_preds, decoded_labels)) / max(
        1, len(decoded_preds)
    )

    return {"bleu": bleu, "chrf": chrf, "exact_match": exact}


# ──────────────────────────────────────────────────────────────────────────────
# 9. Training arguments
# ──────────────────────────────────────────────────────────────────────────────

use_fp16 = torch.cuda.is_available()

training_kwargs = dict(
    output_dir=OUTPUT_DIR,
    save_strategy="epoch",
    logging_strategy="steps",
    logging_steps=100,
    learning_rate=LEARNING_RATE,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    num_train_epochs=NUM_EPOCHS,
    weight_decay=WEIGHT_DECAY,
    predict_with_generate=True,
    generation_max_length=MAX_TARGET_LENGTH,
    generation_num_beams=NUM_BEAMS,
    fp16=use_fp16,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="chrf",
    greater_is_better=True,
    report_to="none",
)

sig = inspect.signature(Seq2SeqTrainingArguments.__init__)
if "eval_strategy" in sig.parameters:
    training_kwargs["eval_strategy"] = "epoch"
else:
    training_kwargs["evaluation_strategy"] = "epoch"

training_args = Seq2SeqTrainingArguments(**training_kwargs)

# ──────────────────────────────────────────────────────────────────────────────
# 10. Trainer
# ──────────────────────────────────────────────────────────────────────────────

trainer_kwargs = dict(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["validation"],
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

trainer_sig = inspect.signature(Seq2SeqTrainer.__init__)
if "processing_class" in trainer_sig.parameters:
    trainer_kwargs["processing_class"] = tokenizer
elif "tokenizer" in trainer_sig.parameters:
    trainer_kwargs["tokenizer"] = tokenizer

trainer = Seq2SeqTrainer(**trainer_kwargs)

# ──────────────────────────────────────────────────────────────────────────────
# 11. Train and evaluate
# ──────────────────────────────────────────────────────────────────────────────

trainer.train()

test_metrics = trainer.evaluate(tokenized_dataset["test"], metric_key_prefix="test")
print("\n===== Test metrics =====")
print(test_metrics)

# ──────────────────────────────────────────────────────────────────────────────
# 12. Save model
# ──────────────────────────────────────────────────────────────────────────────

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print(f"\nSaved files in {OUTPUT_DIR}:")
for name in sorted(os.listdir(OUTPUT_DIR)):
    print(f"  {name}")

# ──────────────────────────────────────────────────────────────────────────────
# 13. Verify with manual inference
# ──────────────────────────────────────────────────────────────────────────────


def get_forced_bos_token_id(tok, tgt):
    if hasattr(tok, "lang_code_to_id") and tgt in tok.lang_code_to_id:
        return tok.lang_code_to_id[tgt]
    return tok.convert_tokens_to_ids(tgt)


reloaded_tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR)
reloaded_model = AutoModelForSeq2SeqLM.from_pretrained(OUTPUT_DIR)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
reloaded_model.to(device)
reloaded_model.eval()

print(f"\nManual inference — English → Lebanese Arabic ({OUTPUT_DIR})")
for text in EXAMPLES:
    reloaded_tokenizer.src_lang = SRC_LANG
    encoded = reloaded_tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_SOURCE_LENGTH,
    )
    encoded = {k: v.to(device) for k, v in encoded.items()}

    forced_bos = get_forced_bos_token_id(reloaded_tokenizer, TGT_LANG)

    with torch.no_grad():
        generated = reloaded_model.generate(
            **encoded,
            forced_bos_token_id=forced_bos,
            num_beams=NUM_BEAMS,
            max_length=MAX_TARGET_LENGTH,
        )

    translation = reloaded_tokenizer.batch_decode(generated, skip_special_tokens=True)[
        0
    ]
    print(f"  SRC: {text}")
    print(f"  TGT: {translation}\n")

# ──────────────────────────────────────────────────────────────────────────────
# 14. Zip archive
# ──────────────────────────────────────────────────────────────────────────────

archive_base = os.path.join(BASE_OUTPUT_DIR, ARCHIVE_NAME)
zip_path = shutil.make_archive(archive_base, "zip", OUTPUT_DIR)
print(f"Zip saved to: {zip_path}")

# ──────────────────────────────────────────────────────────────────────────────
# 15. Cleanup
# ──────────────────────────────────────────────────────────────────────────────

del trainer, model, tokenizer, reloaded_model, reloaded_tokenizer
if torch.cuda.is_available():
    torch.cuda.empty_cache()

print("\n✓ English → Lebanese Arabic training complete.")
from google.colab import runtime

runtime.unassign()
