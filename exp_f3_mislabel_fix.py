#!/usr/bin/env python3
"""
Exp F3: Fix mislabels from Exp F base
──────────────────────────────────────
Targets:
- NPI (1447882190, 1882441209, 1334821447) getting labeled as SOCIALNUM/DRIVERLICENSENUM
  → These should be O (not PII) or at least not confused with SSN/DL
- EIN (93-2241887, 112-447-821) getting labeled as DRIVERLICENSENUM/TELEPHONENUM
  → Should be TAXNUM or O
- Medicare ID (1TK8-FG2-VN41) getting labeled as DRIVERLICENSENUM
  → Should be IDCARDNUM
- Account-like numbers (445-882-2190) getting labeled as TAXNUM
  → Should be ACCOUNTNUM
"""
import os, sys, json, numpy as np, torch
from pathlib import Path
from datasets import Dataset
from transformers import (
    AutoConfig, AutoModelForTokenClassification, AutoTokenizer,
    DataCollatorForTokenClassification, Trainer, TrainingArguments,
)
from seqeval.metrics import f1_score

BASE_MODEL = "models/piiranha-exp-f"
OUTPUT_DIR = "models/piiranha-exp-f3"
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
    # ═══ NPI numbers — NOT SSN, NOT DL (10-digit medical IDs) ═══
    # NPI is technically an ID but not personal PII — label as O to avoid confusion
    {"tokens": ["NPI", ":", "1447882190"], "labels": ["O", "O", "O"]},
    {"tokens": ["NPI", ":", "1882441209"], "labels": ["O", "O", "O"]},
    {"tokens": ["NPI", ":", "1334821447"], "labels": ["O", "O", "O"]},
    {"tokens": ["NPI", "#", ":", "1234567890"], "labels": ["O", "O", "O", "O"]},
    {"tokens": ["National", "Provider", "Identifier", ":", "1447882190"], "labels": ["O", "O", "O", "O", "O"]},
    # Contrast: SSN looks different (XXX-XX-XXXX)
    {"tokens": ["SSN", ":", "541-29-4471"], "labels": ["O", "O", "I-SOCIALNUM"]},
    {"tokens": ["SSN", ":", "987-65-4321"], "labels": ["O", "O", "I-SOCIALNUM"]},
    {"tokens": ["Social", "Security", ":", "540-44-7721"], "labels": ["O", "O", "O", "I-SOCIALNUM"]},

    # ═══ EIN — should be TAXNUM ═══
    {"tokens": ["EIN", ":", "93-4482217"], "labels": ["O", "O", "I-TAXNUM"]},
    {"tokens": ["EIN", ":", "93-2241887"], "labels": ["O", "O", "I-TAXNUM"]},
    {"tokens": ["Tax", "ID", ":", "93-4482217"], "labels": ["O", "O", "O", "I-TAXNUM"]},
    {"tokens": ["Oregon", "LLC", "#", ":", "112-447-821"], "labels": ["O", "O", "O", "O", "I-TAXNUM"]},
    {"tokens": ["Federal", "Tax", "ID", ":", "93-2241887"], "labels": ["O", "O", "O", "O", "I-TAXNUM"]},
    # Contrast: DL looks different
    {"tokens": ["DL", "#", ":", "D1234567"], "labels": ["O", "O", "O", "I-DRIVERLICENSENUM"]},
    {"tokens": ["Driver", "License", ":", "R7724489"], "labels": ["O", "O", "O", "I-DRIVERLICENSENUM"]},

    # ═══ Medicare/Health IDs — should be IDCARDNUM ═══
    {"tokens": ["Medicare", "ID", ":", "1TK8-FG2-VN41"], "labels": ["O", "O", "O", "I-IDCARDNUM"]},
    {"tokens": ["Medicare", "#", ":", "1EG4-TE5-MK72"], "labels": ["O", "O", "O", "I-IDCARDNUM"]},
    {"tokens": ["Oregon", "Health", "Plan", "ID", ":", "ZBH882241"], "labels": ["O", "O", "O", "O", "O", "I-IDCARDNUM"]},
    {"tokens": ["Medical", "ID", ":", "PH-44821-CM"], "labels": ["O", "O", "O", "I-IDCARDNUM"]},
    {"tokens": ["Insurance", "Policy", ":", "HC-884421-OR"], "labels": ["O", "O", "O", "I-IDCARDNUM"]},

    # ═══ Bank account numbers that look like phone/tax (dashes) ═══
    {"tokens": ["Account", ":", "445-882-2190"], "labels": ["O", "O", "I-ACCOUNTNUM"]},
    {"tokens": ["Account", ":", "445-882-2191"], "labels": ["O", "O", "I-ACCOUNTNUM"]},
    {"tokens": ["Checking", ":", "7734-4418-001"], "labels": ["O", "O", "I-ACCOUNTNUM"]},
    {"tokens": ["Savings", ":", "7734-4418-002"], "labels": ["O", "O", "I-ACCOUNTNUM"]},
    # Contrast: Phone has area code pattern
    {"tokens": ["Phone", ":", "(503)", "442-7821"], "labels": ["O", "O", "I-TELEPHONENUM", "I-TELEPHONENUM"]},
    {"tokens": ["Phone", ":", "(650)", "555-8834"], "labels": ["O", "O", "I-TELEPHONENUM", "I-TELEPHONENUM"]},

    # ═══ ANCHORS ═══
    {"tokens": ["John", "Smith", "is", "the", "executor", "."], "labels": ["I-GIVENNAME", "I-SURNAME", "O", "O", "O", "O"]},
    {"tokens": ["DOB", ":", "03/15/1987"], "labels": ["O", "O", "I-DATEOFBIRTH"]},
    {"tokens": ["born", "January", "3", ",", "1992"],
     "labels": ["O", "I-DATEOFBIRTH", "I-DATEOFBIRTH", "I-DATEOFBIRTH", "I-DATEOFBIRTH"]},
    {"tokens": ["Portland", ",", "OR", "97201"], "labels": ["I-CITY", "O", "O", "I-ZIPCODE"]},
    {"tokens": ["123", "Main", "Street"], "labels": ["I-BUILDINGNUM", "I-STREET", "I-STREET"]},
    {"tokens": ["Email", ":", "john@example.com"], "labels": ["O", "O", "I-EMAIL"]},
    {"tokens": ["Routing", ":", "021000021", ",", "Account", ":", "4521987630"],
     "labels": ["O", "O", "I-ROUTINGNUM", "O", "O", "O", "I-ACCOUNTNUM"]},
    {"tokens": ["Children", ":", "1.", "Sophie", "Crawford", ",", "DOB", ":", "03/15/2014"],
     "labels": ["O", "O", "O", "I-GIVENNAME", "I-SURNAME", "O", "O", "O", "I-DATEOFBIRTH"]},
    {"tokens": ["PETITIONER", ":", "Amanda", "Jean", "Crawford"],
     "labels": ["O", "O", "I-GIVENNAME", "I-GIVENNAME", "I-SURNAME"]},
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

print(f"\n{'='*60}\nExp F3: Mislabel fixes (NPI, EIN, Medicare, account formats)\n{'='*60}")
trainer.train()
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"\n✓ Saved to {OUTPUT_DIR}")

os.system(f"python3 regression_test.py --model {OUTPUT_DIR} --json regression_exp_f3.json")
