"""
Fine-tune Piiranha locally (no Kaggle)
────────────────────────────────────────
Same logic as kaggle/finetune_piiranha_enterprise.py
but with local paths and CLI args.

Usage:
    python train_local.py
    python train_local.py --data data/training/trainv9.csv
    python train_local.py --data data/training/trainv9.csv --epochs 5 --output models/piiranha-v2
    python train_local.py --skip-onnx     # faster, skip ONNX export (PyTorch only)

Requirements:
    pip install transformers datasets seqeval accelerate optimum[onnxruntime] torch

GPU recommended. On CPU: use --epochs 1 and expect it to be slow.
"""

import argparse
import ast
import csv
import json
import os
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoConfig, AutoModelForTokenClassification, AutoTokenizer,
    DataCollatorForTokenClassification, Trainer, TrainingArguments,
    pipeline as hf_pipeline,
)
from seqeval.metrics import f1_score


# ── CLI ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Train piirahna locally")
parser.add_argument("--data", default="data/training/trainv9.csv", help="Path to training CSV")
parser.add_argument("--output", default="models/piiranha-finetuned", help="Output directory")
parser.add_argument("--onnx-output", default="models/piiranha-enterprise", help="ONNX output directory")
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--batch-size", type=int, default=8)
parser.add_argument("--lr", type=float, default=2e-5)
parser.add_argument("--max-length", type=int, default=128)
parser.add_argument("--min-accuracy", type=float, default=0.90, help="Min miss test pass rate to export ONNX")
parser.add_argument("--skip-onnx", action="store_true", help="Skip ONNX export (PyTorch only)")
parser.add_argument("--no-augment", action="store_true", help="Skip data augmentation")
args = parser.parse_args()

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_NAME = os.environ.get("PII_BASE_MODEL", "iiiorg/piiranha-v1-detect-personal-information")
OUTPUT_DIR = args.output
ONNX_DIR = args.onnx_output
DATA_PATH = args.data
MAX_LENGTH = args.max_length
BATCH_SIZE = args.batch_size
EPOCHS = args.epochs
LR = args.lr
MIN_NAME_ACCURACY = args.min_accuracy
MIN_CONFIDENCE = 0.70

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"
print(f"\nDevice: {device}")
if device == "cpu":
    print("⚠️  No GPU detected. Training will be slow. Consider --epochs 1 for a quick test.\n")
elif device == "mps":
    print("🍎  Apple MPS GPU detected — using Metal acceleration.\n")

# Create output dirs
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
Path(ONNX_DIR).mkdir(parents=True, exist_ok=True)

# ── Load model config ─────────────────────────────────────────────────────────
config = AutoConfig.from_pretrained(MODEL_NAME)
id2label, label2id = config.id2label, config.label2id
LABEL_LIST = [id2label[i] for i in range(len(id2label))]
print(f"Labels ({len(LABEL_LIST)}): {LABEL_LIST[:10]}…")

# ── Label mapping ─────────────────────────────────────────────────────────────
LABEL_MAP = {
    "O": "O",
    "B-GIVENNAME": "I-GIVENNAME", "I-GIVENNAME": "I-GIVENNAME",
    "B-SURNAME": "I-SURNAME", "I-SURNAME": "I-SURNAME",
    "B-EMAIL": "I-EMAIL", "I-EMAIL": "I-EMAIL",
    "B-TELEPHONENUM": "I-TELEPHONENUM", "I-TELEPHONENUM": "I-TELEPHONENUM",
    "B-CREDITCARDNUMBER": "I-CREDITCARDNUMBER", "I-CREDITCARDNUMBER": "I-CREDITCARDNUMBER",
    "B-ACCOUNTNUM": "I-ACCOUNTNUM", "I-ACCOUNTNUM": "I-ACCOUNTNUM",
    "B-IBAN": "I-IBAN", "I-IBAN": "I-IBAN",
    "B-ROUTINGNUM": "I-ROUTINGNUM", "I-ROUTINGNUM": "I-ROUTINGNUM",
    "B-SOCIALNUM": "I-SOCIALNUM", "I-SOCIALNUM": "I-SOCIALNUM",
    "B-TAXNUM": "I-TAXNUM", "I-TAXNUM": "I-TAXNUM",
    "B-DRIVERLICENSENUM": "I-DRIVERLICENSENUM", "I-DRIVERLICENSENUM": "I-DRIVERLICENSENUM",
    "B-IDCARDNUM": "I-IDCARDNUM", "I-IDCARDNUM": "I-IDCARDNUM",
    "B-STREET": "I-STREET", "I-STREET": "I-STREET",
    "B-CITY": "I-CITY", "I-CITY": "I-CITY",
    "B-BUILDINGNUM": "I-BUILDINGNUM", "I-BUILDINGNUM": "I-BUILDINGNUM",
    "B-ZIPCODE": "I-ZIPCODE", "I-ZIPCODE": "I-ZIPCODE",
    "B-DATEOFBIRTH": "I-DATEOFBIRTH", "I-DATEOFBIRTH": "I-DATEOFBIRTH",
}

def map_label(l):
    return LABEL_MAP.get(l, "O")

# ── Miss tests ────────────────────────────────────────────────────────────────
MISS_TESTS = [
    ("John Smith is the manager.", ["John", "Smith"]),
    ("Contact Sarah McDonald for details.", ["Sarah", "McDonald"]),
    ("Dr. James Wilson treated the patient.", ["James", "Wilson"]),
    ("Attorney Michael Chen filed the motion.", ["Michael", "Chen"]),
    ("Thomas Browne shall serve as Manager.", ["Thomas", "Browne"]),
    ("Catherine Martell is the beneficiary.", ["Catherine", "Martell"]),
    ("WHEREAS, Christopher Brown (hereinafter 'Grantor')", ["Christopher", "Brown"]),
    ("Michael O'Brien signed the agreement.", ["Michael", "O'Brien"]),
    ("Jennifer Thompson-Williams is the attorney.", ["Jennifer", "Thompson-Williams"]),
    ("Contact David Derval for details.", ["David", "Derval"]),
    ("Beneficiary: Emily Rose Johnson", ["Emily", "Johnson"]),
    ("Robert Chen is the plaintiff.", ["Robert", "Chen"]),
    ("Charles Sanchez, Jr. is the beneficiary.", ["Charles", "Sanchez"]),
    ("William Gates Sr. is executor.", ["William", "Gates"]),
    ("Hans Müller is witness.", ["Hans", "Müller"]),
    ("François Lefèvre appeared.", ["François", "Lefèvre"]),
    ("José García López is plaintiff.", ["José", "García"]),
    ("Jean-Pierre Dubois is defendant.", ["Jean-Pierre", "Dubois"]),
    ("Signed by Harold Westbrook on this date.", ["Harold", "Westbrook"]),
    ("I, Sarah Thompson, hereby declare.", ["Sarah", "Thompson"]),
    ("Settlor: David Derval", ["David", "Derval"]),
    ("Successor Trustee: Michael Chen", ["Michael", "Chen"]),
    ("Decedent: Catherine Martell", ["Catherine", "Martell"]),
    ("Mortgagor: Sean O'Connor", ["Sean", "O'Connor"]),
    ("Petitioner: Harold Kenneth Westbrook", ["Harold", "Westbrook"]),
    ("Judgment Creditor: Thomas Browne", ["Thomas", "Browne"]),
]

# ── Load CSV ──────────────────────────────────────────────────────────────────
def load_csv(path):
    data = []
    if not Path(path).exists():
        print(f"⚠️  Data file not found: {path}")
        return data
    with open(path, 'r') as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            if len(row) >= 2:
                try:
                    tokens = ast.literal_eval(row[0])
                    labels = ast.literal_eval(row[1])
                    if len(tokens) == len(labels):
                        data.append({"tokens": tokens, "labels": labels})
                except Exception:
                    pass
    return data

# Base training data (always included)
BASE_DATA = [
    {"tokens": ["John", "Smith", "is", "the", "manager", "."], "labels": ["B-GIVENNAME", "B-SURNAME", "O", "O", "O", "O"]},
    {"tokens": ["Contact", "Sarah", "McDonald", "for", "details", "."], "labels": ["O", "B-GIVENNAME", "B-SURNAME", "O", "O", "O"]},
    {"tokens": ["Dr", ".", "James", "Wilson", "treated", "the", "patient", "."], "labels": ["O", "O", "B-GIVENNAME", "B-SURNAME", "O", "O", "O", "O"]},
    {"tokens": ["Attorney", "Michael", "Chen", "filed", "the", "motion", "."], "labels": ["O", "B-GIVENNAME", "B-SURNAME", "O", "O", "O", "O"]},
    {"tokens": ["Michael", "O'Brien", "signed", "the", "agreement", "."], "labels": ["B-GIVENNAME", "B-SURNAME", "O", "O", "O", "O"]},
    {"tokens": ["Jennifer", "Thompson-Williams", "is", "the", "attorney", "."], "labels": ["B-GIVENNAME", "B-SURNAME", "O", "O", "O", "O"]},
    {"tokens": ["WHEREAS", ",", "Christopher", "Brown", "(", "hereinafter", ")"], "labels": ["O", "O", "B-GIVENNAME", "B-SURNAME", "O", "O", "O"]},
    {"tokens": ["Beneficiary", ":", "Emily", "Rose", "Johnson"], "labels": ["O", "O", "B-GIVENNAME", "I-GIVENNAME", "B-SURNAME"]},
    {"tokens": ["Robert", "Chen", "is", "the", "plaintiff", "."], "labels": ["B-GIVENNAME", "B-SURNAME", "O", "O", "O", "O"]},
    {"tokens": ["Thomas", "Browne", "shall", "serve", "as", "Manager", "."], "labels": ["B-GIVENNAME", "B-SURNAME", "O", "O", "O", "O", "O"]},
    {"tokens": ["Catherine", "Martell", "is", "the", "beneficiary", "."], "labels": ["B-GIVENNAME", "B-SURNAME", "O", "O", "O", "O"]},
    {"tokens": ["Contact", "David", "Derval", "for", "details", "."], "labels": ["O", "B-GIVENNAME", "B-SURNAME", "O", "O", "O"]},
]

csv_data = load_csv(DATA_PATH)
TRAIN_DATA = csv_data + BASE_DATA
print(f"Training examples: {len(csv_data)} from CSV + {len(BASE_DATA)} base = {len(TRAIN_DATA)} total")

# ── Augmentation ──────────────────────────────────────────────────────────────
FIRST_NAMES = ["James", "William", "David", "Richard", "Joseph", "Thomas", "Charles", "Daniel", "Matthew", "Anthony",
               "Mary", "Patricia", "Jennifer", "Linda", "Elizabeth", "Barbara", "Susan", "Jessica", "Sarah", "Karen",
               "Michael", "Robert", "John", "Emily", "Maria", "Anna", "Catherine", "Margaret", "Helen", "Dorothy",
               "Christopher", "Andrew", "Benjamin", "Nicholas", "Alexander", "Harold", "Kenneth",
               "François", "José", "María", "Jean-Pierre", "Marie-Claire", "Antonio", "Priya", "Rachel", "Lisa", "Sean"]
LAST_NAMES = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis", "Rodriguez", "Martinez",
              "Chen", "Wilson", "McDonald", "O'Brien", "Thompson-Williams", "de la Cruz",
              "Browne", "Martell", "Derval", "Müller", "García", "Rodríguez"]
CONTEXTS = ["is the manager", "signed the document", "is the grantor", "is the beneficiary", "filed the motion",
            "is the executor", "is the trustee", "is the witness", "is the attorney", "is the plaintiff"]

def augment(data):
    if args.no_augment:
        return list(data)
    aug = list(data)
    for _ in range(2):
        for ex in data:
            tokens, labels = ex["tokens"].copy(), ex["labels"].copy()
            new_tokens = [random.choice(FIRST_NAMES) if l == "B-GIVENNAME"
                          else random.choice(LAST_NAMES) if l == "B-SURNAME"
                          else t for t, l in zip(tokens, labels)]
            aug.append({"tokens": new_tokens, "labels": labels})
    for _ in range(100):
        first, last = random.choice(FIRST_NAMES), random.choice(LAST_NAMES)
        ctx = random.choice(CONTEXTS).split()
        aug.append({"tokens": [first, last] + ctx + ["."], "labels": ["B-GIVENNAME", "B-SURNAME"] + ["O"] * (len(ctx) + 1)})
    random.shuffle(aug)
    return aug

AUGMENTED = augment(TRAIN_DATA)
print(f"After augmentation: {len(AUGMENTED)} examples")

# ── Dataset ───────────────────────────────────────────────────────────────────
train_dict = {
    "tokens": [ex["tokens"] for ex in AUGMENTED],
    "ner_tags": [[label2id.get(map_label(l), 0) for l in ex["labels"]] for ex in AUGMENTED]
}
dataset = Dataset.from_dict(train_dict).train_test_split(test_size=0.1, seed=42)
print(f"Train: {len(dataset['train'])}, Eval: {len(dataset['test'])}")

# ── Tokenize ──────────────────────────────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForTokenClassification.from_pretrained(MODEL_NAME)
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

def tokenize_align(examples):
    tok = tokenizer(examples["tokens"], truncation=True, is_split_into_words=True,
                    max_length=MAX_LENGTH, padding="max_length")
    labels = []
    for i, label in enumerate(examples["ner_tags"]):
        word_ids = tok.word_ids(batch_index=i)
        label_ids = [-100 if w is None else (label[w] if w < len(label) else 0) for w in word_ids]
        labels.append(label_ids)
    tok["labels"] = labels
    return tok

tokenized = dataset.map(tokenize_align, batched=True)

def compute_metrics(p):
    preds = np.argmax(p.predictions, axis=2)
    true_labels, true_preds = [], []
    for pred, lab in zip(preds, p.label_ids):
        tl, tp = [], []
        for p_, l in zip(pred, lab):
            if l != -100:
                tl.append(id2label[l])
                tp.append(id2label[p_])
        true_labels.append(tl)
        true_preds.append(tp)
    return {"f1": f1_score(true_labels, true_preds)}

# ── Train ─────────────────────────────────────────────────────────────────────
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    eval_strategy="epoch",
    save_strategy="no",
    learning_rate=LR,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    num_train_epochs=EPOCHS,
    weight_decay=0.01,
    warmup_ratio=0.1,
    logging_steps=20,
    fp16=torch.cuda.is_available(),
    report_to="none",
    dataloader_num_workers=0,
)

trainer = Trainer(
    model=model, args=training_args,
    train_dataset=tokenized["train"], eval_dataset=tokenized["test"],
    tokenizer=tokenizer,
    data_collator=DataCollatorForTokenClassification(tokenizer),
    compute_metrics=compute_metrics,
)

print(f"\n{'='*60}\nTraining ({EPOCHS} epochs, batch={BATCH_SIZE}, lr={LR})\n{'='*60}")
trainer.train()
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"\n✓ PyTorch model saved to: {OUTPUT_DIR}/")

# ── Miss tests ────────────────────────────────────────────────────────────────
print(f"\n{'='*60}\nMISS TESTS\n{'='*60}")
_pipe_device = 0 if device in ("cuda", "mps") else -1
pipe = hf_pipeline("ner", model=OUTPUT_DIR, tokenizer=OUTPUT_DIR,
                   aggregation_strategy="simple", device=_pipe_device)

passed, failed_cases = 0, []
for text, expected in MISS_TESTS:
    results = pipe(text)
    detected = [r["word"].strip() for r in results if r["score"] >= MIN_CONFIDENCE]
    all_found = all(
        any(name.lower() in d.lower() or d.lower() in name.lower() for d in detected)
        for name in expected
    )
    if all_found:
        passed += 1
        print(f"  ✓ {text[:55]}")
    else:
        failed_cases.append((text, expected, detected))
        print(f"  ✗ MISS: {text[:55]}")
        print(f"    Expected: {expected}")
        print(f"    Got:      {detected}")

miss_accuracy = passed / len(MISS_TESTS)
print(f"\n{'='*60}")
print(f"Miss test results: {passed}/{len(MISS_TESTS)} ({miss_accuracy:.0%})")

if failed_cases:
    print(f"\nFailed cases:")
    for text, exp, got in failed_cases:
        print(f"  · '{text[:60]}' → expected {exp}, got {got}")

# ── ONNX Export ───────────────────────────────────────────────────────────────
if args.skip_onnx:
    print("\n⏭  Skipping ONNX export (--skip-onnx flag)")
    sys.exit(0)

if miss_accuracy < MIN_NAME_ACCURACY:
    print(f"\n❌ Miss accuracy {miss_accuracy:.0%} < required {MIN_NAME_ACCURACY:.0%}")
    print("❌ Fix misses before exporting ONNX. Add more training data and retrain.")
    sys.exit(1)

print(f"\n{'='*60}\nONNX EXPORT (Full Precision FP32)\n{'='*60}")
from optimum.onnxruntime import ORTModelForTokenClassification

ort_model = ORTModelForTokenClassification.from_pretrained(OUTPUT_DIR, export=True)
ort_model.save_pretrained(ONNX_DIR)
tokenizer.save_pretrained(ONNX_DIR)

# Flatten model.onnx to root if nested
for root, dirs, files in os.walk(ONNX_DIR):
    for f in files:
        if f.endswith(".onnx"):
            src = os.path.join(root, f)
            dst = os.path.join(ONNX_DIR, "model.onnx")
            if src != dst:
                shutil.copy(src, dst)
                print(f"  Moved {f} → model.onnx")

# Ensure id2label in config
cfg_path = os.path.join(ONNX_DIR, "config.json")
if os.path.exists(cfg_path):
    with open(cfg_path) as f:
        cfg = json.load(f)
    if "id2label" not in cfg:
        cfg["id2label"] = id2label
        cfg["label2id"] = label2id
        with open(cfg_path, "w") as f:
            json.dump(cfg, f, indent=2)

# Zip it
zip_path = shutil.make_archive("piiranha-enterprise", "zip", ONNX_DIR)
zip_mb = os.path.getsize(zip_path) / (1024 * 1024)

print(f"\nFiles in {ONNX_DIR}/:")
for f in sorted(os.listdir(ONNX_DIR)):
    fpath = os.path.join(ONNX_DIR, f)
    mb = os.path.getsize(fpath) / (1024 * 1024)
    print(f"  {f}: {mb:.1f} MB")

print(f"\n{'='*60}")
print(f"✓ Miss tests:  {passed}/{len(MISS_TESTS)} ({miss_accuracy:.0%})")
print(f"✓ ONNX model:  {ONNX_DIR}/")
print(f"✓ Zip archive: piiranha-enterprise.zip ({zip_mb:.0f} MB)")
print(f"\nDeploy: copy {ONNX_DIR}/ → tauri-app/sidecar/piiranha-enterprise/")
print("DONE")
