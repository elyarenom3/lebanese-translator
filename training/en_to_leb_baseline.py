import os
import sys
import subprocess
import inspect
import numpy as np
import pandas as pd
import torch

try:
    import evaluate
except ImportError:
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
            "sentencepiece",
            "pandas",
            "scikit-learn",
        ]
    )
    import evaluate

from sklearn.model_selection import train_test_split
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, set_seed

MODEL_NAME = "facebook/nllb-200-distilled-600M"
SRC_LANG = "eng_Latn"
TGT_LANG = "arb_Arab"
SOURCE_COLUMN = "english"
TARGET_COLUMN = "arabic"

MAX_SOURCE_LENGTH = 128
MAX_TARGET_LENGTH = 128
BATCH_SIZE = 8
NUM_BEAMS = 4
SEED = 42

EXAMPLES = [
    "I want to call my mother tonight.",
    "She cannot fix the phone in the morning.",
    "We are going to the university tomorrow.",
]

set_seed(SEED)

if "DATA_PATH" in globals() and os.path.exists(DATA_PATH):
    baseline_data_path = DATA_PATH
elif "uploaded" in globals() and len(uploaded) > 0:
    baseline_filename = next(iter(uploaded))
    baseline_data_path = f"/content/{baseline_filename}"
else:
    from google.colab import files

    uploaded_baseline = files.upload()
    baseline_filename = next(iter(uploaded_baseline))
    baseline_data_path = f"/content/{baseline_filename}"

print(f"Using data file: {baseline_data_path}")

df = pd.read_csv(baseline_data_path)

print("\nColumns:", df.columns.tolist())
print(df.head())

df = df[[SOURCE_COLUMN, TARGET_COLUMN]].dropna().copy()
df[SOURCE_COLUMN] = df[SOURCE_COLUMN].astype(str).str.strip()
df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(str).str.strip()
df = df[(df[SOURCE_COLUMN] != "") & (df[TARGET_COLUMN] != "")]
df = df.drop_duplicates().reset_index(drop=True)

print(f"\nRows after cleaning: {len(df)}")

train_df, temp_df = train_test_split(df, test_size=0.2, random_state=SEED)
val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=SEED)

print(f"train: {len(train_df)}  |  validation: {len(val_df)}  |  test: {len(test_df)}")

test_dataset = Dataset.from_pandas(
    test_df[[SOURCE_COLUMN, TARGET_COLUMN]].reset_index(drop=True),
    preserve_index=False,
)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    src_lang=SRC_LANG,
    tgt_lang=TGT_LANG,
)

model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

bleu_metric = evaluate.load("sacrebleu")
chrf_metric = evaluate.load("chrf")


def get_forced_bos_token_id(tok, tgt):
    if hasattr(tok, "lang_code_to_id") and tgt in tok.lang_code_to_id:
        return tok.lang_code_to_id[tgt]
    return tok.convert_tokens_to_ids(tgt)


forced_bos = get_forced_bos_token_id(tokenizer, TGT_LANG)

all_predictions = []
all_references = []

for start_idx in range(0, len(test_dataset), BATCH_SIZE):
    batch = test_dataset[start_idx : start_idx + BATCH_SIZE]
    src_texts = batch[SOURCE_COLUMN]
    tgt_texts = batch[TARGET_COLUMN]

    tokenizer.src_lang = SRC_LANG
    encoded = tokenizer(
        src_texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_SOURCE_LENGTH,
    )
    encoded = {k: v.to(device) for k, v in encoded.items()}

    with torch.no_grad():
        generated = model.generate(
            **encoded,
            forced_bos_token_id=forced_bos,
            num_beams=NUM_BEAMS,
            max_length=MAX_TARGET_LENGTH,
        )

    decoded_preds = tokenizer.batch_decode(generated, skip_special_tokens=True)
    decoded_preds = [x.strip() for x in decoded_preds]
    tgt_texts = [str(x).strip() for x in tgt_texts]

    all_predictions.extend(decoded_preds)
    all_references.extend(tgt_texts)

bleu = bleu_metric.compute(
    predictions=all_predictions,
    references=[[x] for x in all_references],
)["score"]

chrf = chrf_metric.compute(
    predictions=all_predictions,
    references=all_references,
)["score"]

exact = sum(p == r for p, r in zip(all_predictions, all_references)) / max(
    1, len(all_predictions)
)

print("\n===== Pretrained NLLB baseline on test split =====")
print(f"BLEU:        {bleu:.4f}")
print(f"ChrF:        {chrf:.4f}")
print(f"Exact match: {exact:.4f}")
print(f"Test size:   {len(all_predictions)}")

predictions_df = pd.DataFrame(
    {
        "english": test_df[SOURCE_COLUMN].reset_index(drop=True),
        "reference_arabic": test_df[TARGET_COLUMN].reset_index(drop=True),
        "baseline_prediction": all_predictions,
    }
)

print("\n===== Sample test predictions =====")
for i in range(min(10, len(predictions_df))):
    print(f"\n[{i+1}]")
    print("SRC :", predictions_df.loc[i, "english"])
    print("REF :", predictions_df.loc[i, "reference_arabic"])
    print("PRED:", predictions_df.loc[i, "baseline_prediction"])

print("\n===== Manual inference with pretrained baseline =====")
for text in EXAMPLES:
    tokenizer.src_lang = SRC_LANG
    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_SOURCE_LENGTH,
    )
    encoded = {k: v.to(device) for k, v in encoded.items()}

    with torch.no_grad():
        generated = model.generate(
            **encoded,
            forced_bos_token_id=forced_bos,
            num_beams=NUM_BEAMS,
            max_length=MAX_TARGET_LENGTH,
        )

    translation = tokenizer.batch_decode(generated, skip_special_tokens=True)[0].strip()
    print(f"\nSRC:  {text}")
    print(f"PRED: {translation}")

baseline_results = {
    "model_name": MODEL_NAME,
    "split_seed": SEED,
    "test_size": len(all_predictions),
    "bleu": float(bleu),
    "chrf": float(chrf),
    "exact_match": float(exact),
}

print("\n===== Baseline results dict =====")
print(baseline_results)
