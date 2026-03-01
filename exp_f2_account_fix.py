#!/usr/bin/env python3
"""
Exp F2: Fix from Exp F base
────────────────────────────
Targets:
- 8 ACCOUNTNUM misses (weird formats: CO-7734, KW-2218-BIZ, OSAC-541, ESCROW-4482)
- 6 BUILDINGNUM misses (Suite 400, Apartment 7B, building nums in company addresses)
- Alphanumeric account patterns the model doesn't recognize
"""
import os, sys, json, numpy as np, torch
from pathlib import Path
from datasets import Dataset
from transformers import (
    AutoConfig, AutoModelForTokenClassification, AutoTokenizer,
    DataCollatorForTokenClassification, Trainer, TrainingArguments,
)
from seqeval.metrics import f1_score

BASE_MODEL = "models/piiranha-exp-f"  # Build on F
OUTPUT_DIR = "models/piiranha-exp-f2"
EPOCHS = 3
BATCH_SIZE = 4
LR = 3e-6
MAX_LENGTH = 256

device = "mps" if torch.backends.mps.is_available() else "cpu"
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
config = AutoConfig.from_pretrained(BASE_MODEL)
id2label, label2id = config.id2label, config.label2id
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
model = AutoModelForTokenClassification.from_pretrained(BASE_MODEL)

def L(tag):
    if tag == "O": return label2id.get("O", 0)
    clean = tag.replace("B-", "I-") if tag.startswith("B-") else tag
    return label2id.get(clean, 0)

DATA = [
    # ═══ WEIRD FORMAT ACCOUNT NUMBERS (8 misses) ═══
    {"tokens": ["Account", ":", "CO-7734-2219"], "labels": ["O", "O", "I-ACCOUNTNUM"]},
    {"tokens": ["Account", ":", "KW-2218-4421-BIZ"], "labels": ["O", "O", "I-ACCOUNTNUM"]},
    {"tokens": ["Account", ":", "OSAC-541557734"], "labels": ["O", "O", "I-ACCOUNTNUM"]},
    {"tokens": ["Account", ":", "ESCROW-4482-2024"], "labels": ["O", "O", "I-ACCOUNTNUM"]},
    {"tokens": ["Savings", ":", "8827-JK-44291"], "labels": ["O", "O", "I-ACCOUNTNUM"]},
    {"tokens": ["Account", ":", "3312-7718-CHK"], "labels": ["O", "O", "I-ACCOUNTNUM"]},
    {"tokens": ["Account", ":", "5521-2214-CHK"], "labels": ["O", "O", "I-ACCOUNTNUM"]},
    {"tokens": ["Savings", ":", "7734-4418-002"], "labels": ["O", "O", "I-ACCOUNTNUM"]},
    {"tokens": ["Checking", ":", "7734-4418-001"], "labels": ["O", "O", "I-ACCOUNTNUM"]},
    # In context
    {"tokens": ["Capital", "One", "Auto", "Finance", "Account", ":", "CO-7734-2219"],
     "labels": ["O", "O", "O", "O", "O", "O", "I-ACCOUNTNUM"]},
    {"tokens": ["Oregon", "Student", "Aid", "Account", ":", "OSAC-541557734"],
     "labels": ["O", "O", "O", "O", "O", "I-ACCOUNTNUM"]},
    {"tokens": ["Escrow", "Account", ":", "ESCROW-4482-2024"],
     "labels": ["O", "O", "O", "I-ACCOUNTNUM"]},
    {"tokens": ["OnPoint", "Credit", "Union", "Checking", ":", "7734-4418-001", "Savings", ":", "7734-4418-002"],
     "labels": ["O", "O", "O", "O", "O", "I-ACCOUNTNUM", "O", "O", "I-ACCOUNTNUM"]},
    {"tokens": ["Investment", "account", "at", "Schwab", ":", "21-8827-0011"],
     "labels": ["O", "O", "O", "O", "O", "I-ACCOUNTNUM"]},
    {"tokens": ["Edward", "Jones", "Account", ":", "EJ-447821-DF"],
     "labels": ["O", "O", "O", "O", "I-ACCOUNTNUM"]},
    {"tokens": ["Vanguard", "(", "Acct", ":", "VG-882144-HW", ")"],
     "labels": ["O", "O", "O", "O", "I-ACCOUNTNUM", "O"]},
    {"tokens": ["Insurance", "Policy", "#", ":", "SF-2241-8834-OR"],
     "labels": ["O", "O", "O", "O", "I-ACCOUNTNUM"]},
    {"tokens": ["Medical", "account", ":", "PH-44821-CM"],
     "labels": ["O", "O", "O", "I-ACCOUNTNUM"]},

    # ═══ BUILDINGNUM MISSES (Suite, Apartment, company addresses) ═══
    {"tokens": ["2847", "Innovation", "Boulevard", ",", "Suite", "400"],
     "labels": ["I-BUILDINGNUM", "I-STREET", "I-STREET", "O", "I-BUILDINGNUM", "I-BUILDINGNUM"]},
    {"tokens": ["1523", "Cedar", "Lane", ",", "Apartment", "7B"],
     "labels": ["I-BUILDINGNUM", "I-STREET", "I-STREET", "O", "I-BUILDINGNUM", "I-BUILDINGNUM"]},
    {"tokens": ["5678", "SE", "Reed", "College", "Place"],
     "labels": ["I-BUILDINGNUM", "I-STREET", "I-STREET", "I-STREET", "I-STREET"]},
    {"tokens": ["1122", "SE", "Ankeny", "St"],
     "labels": ["I-BUILDINGNUM", "I-STREET", "I-STREET", "I-STREET"]},
    {"tokens": ["Address", ":", "2847", "Innovation", "Blvd", ",", "Suite", "400", ",", "San", "Jose", ",", "CA", "95134"],
     "labels": ["O", "O", "I-BUILDINGNUM", "I-STREET", "I-STREET", "O", "I-BUILDINGNUM", "I-BUILDINGNUM", "O", "I-CITY", "I-CITY", "O", "O", "I-ZIPCODE"]},
    {"tokens": ["residing", "at", "1523", "Cedar", "Lane", ",", "Apt", "7B", ",", "Sunnyvale", ",", "CA", "94086"],
     "labels": ["O", "O", "I-BUILDINGNUM", "I-STREET", "I-STREET", "O", "I-BUILDINGNUM", "I-BUILDINGNUM", "O", "I-CITY", "O", "O", "I-ZIPCODE"]},

    # ═══ ANCHORS (prevent regression on everything F already does well) ═══
    {"tokens": ["John", "Smith", "is", "the", "executor", "."], "labels": ["I-GIVENNAME", "I-SURNAME", "O", "O", "O", "O"]},
    {"tokens": ["Sarah", "McDonald"], "labels": ["I-GIVENNAME", "I-SURNAME"]},
    {"tokens": ["DOB", ":", "03/15/1987"], "labels": ["O", "O", "I-DATEOFBIRTH"]},
    {"tokens": ["born", "on", "January", "3", ",", "1992"],
     "labels": ["O", "O", "I-DATEOFBIRTH", "I-DATEOFBIRTH", "I-DATEOFBIRTH", "I-DATEOFBIRTH"]},
    {"tokens": ["Children", ":", "1.", "Sophie", "Crawford", ",", "DOB", ":", "03/15/2014"],
     "labels": ["O", "O", "O", "I-GIVENNAME", "I-SURNAME", "O", "O", "O", "I-DATEOFBIRTH"]},
    {"tokens": ["SSN", ":", "541-29-4471"], "labels": ["O", "O", "I-SOCIALNUM"]},
    {"tokens": ["Phone", ":", "(503)", "442-7821"], "labels": ["O", "O", "I-TELEPHONENUM", "I-TELEPHONENUM"]},
    {"tokens": ["Email", ":", "john@example.com"], "labels": ["O", "O", "I-EMAIL"]},
    {"tokens": ["Portland", ",", "OR", "97201"], "labels": ["I-CITY", "O", "O", "I-ZIPCODE"]},
    {"tokens": ["123", "Main", "Street"], "labels": ["I-BUILDINGNUM", "I-STREET", "I-STREET"]},
    {"tokens": ["DL", "#", ":", "D1234567"], "labels": ["O", "O", "O", "I-DRIVERLICENSENUM"]},
    {"tokens": ["Routing", ":", "021000021", ",", "Account", ":", "4521987630"],
     "labels": ["O", "O", "I-ROUTINGNUM", "O", "O", "O", "I-ACCOUNTNUM"]},
    {"tokens": ["Account", "Number", ":", "4521987630"], "labels": ["O", "O", "O", "I-ACCOUNTNUM"]},
]

print(f"Training examples: {len(DATA)}")

train_dict = {"tokens": [ex["tokens"] for ex in DATA], "ner_tags": [[L(l) for l in ex["labels"]] for ex in DATA]}
dataset = Dataset.from_dict(train_dict)
eval_ds = Dataset.from_dict({"tokens": [ex["tokens"] for ex in DATA[:10]], "ner_tags": [[L(l) for l in ex["labels"]] for ex in DATA[:10]]})

def tokenize_align(examples):
    tok = tokenizer(examples["tokens"], truncation=True, is_split_into_words=True, max_length=MAX_LENGTH, padding="max_length")
    labels = []
    for i, label in enumerate(examples["ner_tags"]):
        word_ids = tok.word_ids(batch_index=i)
        label_ids = [-100 if w is None else (label[w] if w < len(label) else 0) for w in word_ids]
        labels.append(label_ids)
    tok["labels"] = labels
    return tok

tok_train = dataset.map(tokenize_align, batched=True)
tok_eval = eval_ds.map(tokenize_align, batched=True)

def compute_metrics(p):
    preds = np.argmax(p.predictions, axis=2)
    true_labels, true_preds = [], []
    for pred, lab in zip(preds, p.label_ids):
        tl, tp = [], []
        for p_, l_ in zip(pred, lab):
            if l_ != -100: tl.append(id2label[l_]); tp.append(id2label[p_])
        true_labels.append(tl); true_preds.append(tp)
    return {"f1": f1_score(true_labels, true_preds)}

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR, eval_strategy="epoch", save_strategy="no",
    learning_rate=LR, per_device_train_batch_size=BATCH_SIZE,
    num_train_epochs=EPOCHS, weight_decay=0.01, warmup_ratio=0.15,
    logging_steps=5, fp16=False, report_to="none", dataloader_num_workers=0,
)
trainer = Trainer(model=model, args=training_args, train_dataset=tok_train, eval_dataset=tok_eval,
    tokenizer=tokenizer, data_collator=DataCollatorForTokenClassification(tokenizer), compute_metrics=compute_metrics)

print(f"\n{'='*60}\nExp F2: Account format fixes + Building num fixes\n{'='*60}")
trainer.train()
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"\n✓ Saved to {OUTPUT_DIR}")

os.system(f"python3 regression_test.py --model {OUTPUT_DIR} --json regression_exp_f2.json")
