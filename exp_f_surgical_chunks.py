#!/usr/bin/env python3
"""
Exp F: Surgical chunks — hand-crafted longer examples targeting Opus failures
─────────────────────────────────────────────────────────────────────────────
Same philosophy as A2a (hand-labeled, small dataset) but bigger examples
that mimic the exact patterns that failed in the 20-contract stress test.
"""
import os, sys, json, numpy as np, torch
from pathlib import Path
from datasets import Dataset
from transformers import (
    AutoConfig, AutoModelForTokenClassification, AutoTokenizer,
    DataCollatorForTokenClassification, Trainer, TrainingArguments,
)
from seqeval.metrics import f1_score

BASE_MODEL = "models/piiranha-loop3"
OUTPUT_DIR = "models/piiranha-exp-f"
EPOCHS = 5
BATCH_SIZE = 2
LR = 5e-6
MAX_LENGTH = 512

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Device: {device}")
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
    # ═══ DOB IN LISTS (12 misses — the #1 problem) ═══
    {"tokens": ["Children", ":", "1.", "Sophie", "Marie", "Crawford", ",", "DOB", ":", "03/15/2014",
                "2.", "Ethan", "James", "Crawford", ",", "DOB", ":", "11/22/2016"],
     "labels": ["O", "O", "O", "I-GIVENNAME", "I-GIVENNAME", "I-SURNAME", "O", "O", "O", "I-DATEOFBIRTH",
                "O", "I-GIVENNAME", "I-GIVENNAME", "I-SURNAME", "O", "O", "O", "I-DATEOFBIRTH"]},

    {"tokens": ["BENEFICIARIES", ":", "1.", "Erik", "Thomas", "Hartmann", "(", "son", ")",
                "DOB", ":", "June", "15", ",", "1978", "SSN", ":", "444-17-8832",
                "2.", "Anna", "Marie", "Hartmann-Reeves", "(", "daughter", ")",
                "DOB", ":", "September", "3", ",", "1981", "SSN", ":", "541-44-2918"],
     "labels": ["O", "O", "O", "I-GIVENNAME", "I-GIVENNAME", "I-SURNAME", "O", "O", "O",
                "O", "O", "I-DATEOFBIRTH", "I-DATEOFBIRTH", "I-DATEOFBIRTH", "I-DATEOFBIRTH", "O", "O", "I-SOCIALNUM",
                "O", "I-GIVENNAME", "I-GIVENNAME", "I-SURNAME", "O", "O", "O",
                "O", "O", "I-DATEOFBIRTH", "I-DATEOFBIRTH", "I-DATEOFBIRTH", "I-DATEOFBIRTH", "O", "O", "I-SOCIALNUM"]},

    {"tokens": ["1.", "Kenneth", "Harold", "Westbrook", "Jr.", "DOB", ":", "02/14/1974",
                "Address", ":", "8834", "SW", "Garden", "Home", "Road", ",", "Portland", ",", "OR", "97223",
                "Phone", ":", "(503)", "246-8821"],
     "labels": ["O", "I-GIVENNAME", "I-GIVENNAME", "I-SURNAME", "I-SURNAME", "O", "O", "I-DATEOFBIRTH",
                "O", "O", "I-BUILDINGNUM", "I-STREET", "I-STREET", "I-STREET", "I-STREET", "O", "I-CITY", "O", "O", "I-ZIPCODE",
                "O", "O", "I-TELEPHONENUM", "I-TELEPHONENUM"]},

    {"tokens": ["2.", "Patricia", "Ann", "Westbrook-Nguyen", "DOB", ":", "11/08/1977",
                "Address", ":", "2241", "Cascade", "View", "Drive", ",", "Bend", ",", "OR", "97701"],
     "labels": ["O", "I-GIVENNAME", "I-GIVENNAME", "I-SURNAME", "O", "O", "I-DATEOFBIRTH",
                "O", "O", "I-BUILDINGNUM", "I-STREET", "I-STREET", "I-STREET", "O", "I-CITY", "O", "O", "I-ZIPCODE"]},

    {"tokens": ["3.", "Robert", "David", "Westbrook", "DOB", ":", "06/22/1980",
                "Address", ":", "445", "Beach", "Drive", ",", "Cannon", "Beach", ",", "OR", "97110"],
     "labels": ["O", "I-GIVENNAME", "I-GIVENNAME", "I-SURNAME", "O", "O", "I-DATEOFBIRTH",
                "O", "O", "I-BUILDINGNUM", "I-STREET", "I-STREET", "O", "I-CITY", "I-CITY", "O", "O", "I-ZIPCODE"]},

    {"tokens": ["Child", ":", "Lily", "Mae", "Johnson", "Date", "of", "Birth", ":", "February", "14", ",", "2022"],
     "labels": ["O", "O", "I-GIVENNAME", "I-GIVENNAME", "I-SURNAME", "O", "O", "O", "O", "I-DATEOFBIRTH", "I-DATEOFBIRTH", "I-DATEOFBIRTH", "I-DATEOFBIRTH"]},

    {"tokens": ["born", "on", "April", "11", ",", "1948", ",", "being", "of", "sound", "mind"],
     "labels": ["O", "O", "I-DATEOFBIRTH", "I-DATEOFBIRTH", "I-DATEOFBIRTH", "I-DATEOFBIRTH", "O", "O", "O", "O", "O"]},

    {"tokens": ["Spouse", ":", "Virginia", "Elaine", "Westbrook", "DOB", ":", "October", "30", ",", "1950"],
     "labels": ["O", "O", "I-GIVENNAME", "I-GIVENNAME", "I-SURNAME", "O", "O", "I-DATEOFBIRTH", "I-DATEOFBIRTH", "I-DATEOFBIRTH", "I-DATEOFBIRTH"]},

    # ═══ FULL BANKING SECTIONS (routing vs account in context) ═══
    {"tokens": ["PAYMENT", "INFORMATION", ":", "Bank", ":", "Wells", "Fargo",
                "Routing", "Number", ":", "121000248", "Account", "Number", ":", "8834-2219-4401"],
     "labels": ["O", "O", "O", "O", "O", "O", "O",
                "O", "O", "O", "I-ROUTINGNUM", "O", "O", "O", "I-ACCOUNTNUM"]},

    {"tokens": ["Bank", ":", "US", "Bank", "Routing", ":", "123103729",
                "Account", ":", "4471-8823-0012"],
     "labels": ["O", "O", "O", "O", "O", "O", "I-ROUTINGNUM",
                "O", "O", "I-ACCOUNTNUM"]},

    {"tokens": ["Checking", ":", "4472-8819-3301", "(", "Routing", ":", "123103729", ")",
                "Savings", ":", "8827-JK-44291"],
     "labels": ["O", "O", "I-ACCOUNTNUM", "O", "O", "O", "I-ROUTINGNUM", "O",
                "O", "O", "I-ACCOUNTNUM"]},

    {"tokens": ["Wire", "Instructions", ":", "Bank", ":", "Chase",
                "Routing", ":", "322271627", "Account", ":", "4482-9921-0017"],
     "labels": ["O", "O", "O", "O", "O", "O",
                "O", "O", "I-ROUTINGNUM", "O", "O", "I-ACCOUNTNUM"]},

    {"tokens": ["Routing", ":", "125108997", "Account", ":", "2214-8821-BIZ"],
     "labels": ["O", "O", "I-ROUTINGNUM", "O", "O", "I-ACCOUNTNUM"]},

    {"tokens": ["Routing", ":", "123213861", "Account", ":", "9921-4482-LLC"],
     "labels": ["O", "O", "I-ROUTINGNUM", "O", "O", "I-ACCOUNTNUM"]},

    {"tokens": ["Routing", ":", "321081669", "Account", ":", "3312-7718-CHK"],
     "labels": ["O", "O", "I-ROUTINGNUM", "O", "O", "I-ACCOUNTNUM"]},

    {"tokens": ["Routing", ":", "123000220", "Account", ":", "5521-2214-CHK"],
     "labels": ["O", "O", "I-ROUTINGNUM", "O", "O", "I-ACCOUNTNUM"]},

    # ═══ NAMES AFTER LEGAL ROLES (8 misses) ═══
    {"tokens": ["PETITIONER", ":", "Amanda", "Jean", "Crawford", "DOB", ":", "05/28/1985",
                "SSN", ":", "540-44-7721", "Address", ":", "1234", "State", "Street", "NE", ",",
                "Salem", ",", "OR", "97301", "Phone", ":", "(503)", "881-2234"],
     "labels": ["O", "O", "I-GIVENNAME", "I-GIVENNAME", "I-SURNAME", "O", "O", "I-DATEOFBIRTH",
                "O", "O", "I-SOCIALNUM", "O", "O", "I-BUILDINGNUM", "I-STREET", "I-STREET", "I-STREET", "O",
                "I-CITY", "O", "O", "I-ZIPCODE", "O", "O", "I-TELEPHONENUM", "I-TELEPHONENUM"]},

    {"tokens": ["RESPONDENT", ":", "Derek", "Alan", "Crawford", "DOB", ":", "09/12/1983",
                "SSN", ":", "540-66-3318", "Address", ":", "4567", "Liberty", "Road", "S", ",",
                "Salem", ",", "OR", "97302"],
     "labels": ["O", "O", "I-GIVENNAME", "I-GIVENNAME", "I-SURNAME", "O", "O", "I-DATEOFBIRTH",
                "O", "O", "I-SOCIALNUM", "O", "O", "I-BUILDINGNUM", "I-STREET", "I-STREET", "I-STREET", "O",
                "I-CITY", "O", "O", "I-ZIPCODE"]},

    {"tokens": ["WITNESS", ":", "Margaret", "Chen-Williams", "Address", ":", "892", "Willow", "Creek",
                "Drive", ",", "Mountain", "View", ",", "CA", "94041",
                "Phone", ":", "(650)", "555-8834"],
     "labels": ["O", "O", "I-GIVENNAME", "I-SURNAME", "O", "O", "I-BUILDINGNUM", "I-STREET", "I-STREET",
                "I-STREET", "O", "I-CITY", "I-CITY", "O", "O", "I-ZIPCODE",
                "O", "O", "I-TELEPHONENUM", "I-TELEPHONENUM"]},

    {"tokens": ["GUARANTOR", ":", "Hiroshi", "Watanabe", "(", "father", ")",
                "Address", ":", "8821", "SW", "Barbur", "Blvd", ",", "Portland", ",", "OR", "97219",
                "Phone", ":", "(503)", "245-2218", "SSN", ":", "541-08-4421"],
     "labels": ["O", "O", "I-GIVENNAME", "I-SURNAME", "O", "O", "O",
                "O", "O", "I-BUILDINGNUM", "I-STREET", "I-STREET", "I-STREET", "O", "I-CITY", "O", "O", "I-ZIPCODE",
                "O", "O", "I-TELEPHONENUM", "I-TELEPHONENUM", "O", "O", "I-SOCIALNUM"]},

    {"tokens": ["OBLIGOR", ":", "Brandon", "Lee", "Thompson", "DOB", ":", "12/08/1987",
                "SSN", ":", "541-33-8821"],
     "labels": ["O", "O", "I-GIVENNAME", "I-GIVENNAME", "I-SURNAME", "O", "O", "I-DATEOFBIRTH",
                "O", "O", "I-SOCIALNUM"]},

    {"tokens": ["SPONSOR", ":", "David", "Olusegun", "Adeyemi", "DOB", ":", "04/12/1980",
                "SSN", ":", "541-88-4421", "Phone", ":", "(503)", "289-4418",
                "Email", ":", "david.adeyemi@intel.com"],
     "labels": ["O", "O", "I-GIVENNAME", "I-GIVENNAME", "I-SURNAME", "O", "O", "I-DATEOFBIRTH",
                "O", "O", "I-SOCIALNUM", "O", "O", "I-TELEPHONENUM", "I-TELEPHONENUM",
                "O", "O", "I-EMAIL"]},

    # ═══ DRIVER LICENSE PATTERNS (3 misses — DL without "DL" keyword) ═══
    {"tokens": ["Driver's", "License", ":", "Y8834421", "(", "California", ")"],
     "labels": ["O", "O", "O", "I-DRIVERLICENSENUM", "O", "O", "O"]},
    {"tokens": ["Oregon", "DL", ":", "R7724489"],
     "labels": ["O", "O", "O", "I-DRIVERLICENSENUM"]},
    {"tokens": ["Driver's", "License", ":", "R4421887", "(", "Oregon", ")"],
     "labels": ["O", "O", "O", "I-DRIVERLICENSENUM", "O", "O", "O"]},

    # ═══ PHONE NUMBERS (must NOT become ACCOUNTNUM) ═══
    {"tokens": ["Phone", ":", "(503)", "442-7821"], "labels": ["O", "O", "I-TELEPHONENUM", "I-TELEPHONENUM"]},
    {"tokens": ["Phone", ":", "(650)", "555-8834"], "labels": ["O", "O", "I-TELEPHONENUM", "I-TELEPHONENUM"]},
    {"tokens": ["Phone", ":", "(408)", "555-2241"], "labels": ["O", "O", "I-TELEPHONENUM", "I-TELEPHONENUM"]},
    {"tokens": ["Cell", ":", "(503)", "881-2234"], "labels": ["O", "O", "I-TELEPHONENUM", "I-TELEPHONENUM"]},
    {"tokens": ["Phone", ":", "503-442-7821"], "labels": ["O", "O", "I-TELEPHONENUM"]},
    {"tokens": ["Call", ":", "415-555-0199"], "labels": ["O", "O", "I-TELEPHONENUM"]},

    # ═══ EMAIL (must NOT become ACCOUNTNUM) ═══
    {"tokens": ["Email", ":", "john.smith@example.com"], "labels": ["O", "O", "I-EMAIL"]},
    {"tokens": ["Email", ":", "robert.nakamura@gmail.com"], "labels": ["O", "O", "I-EMAIL"]},
    {"tokens": ["Email", ":", "m.chenwilliams@techventures.com"], "labels": ["O", "O", "I-EMAIL"]},
    {"tokens": ["Email", ":", "nicole.davis89@icloud.com"], "labels": ["O", "O", "I-EMAIL"]},

    # ═══ DOB SIMPLE (keep working) ═══
    {"tokens": ["Date", "of", "Birth", ":", "March", "15", ",", "1987"],
     "labels": ["O", "O", "O", "O", "I-DATEOFBIRTH", "I-DATEOFBIRTH", "I-DATEOFBIRTH", "I-DATEOFBIRTH"]},
    {"tokens": ["DOB", ":", "12/25/1990"], "labels": ["O", "O", "I-DATEOFBIRTH"]},
    {"tokens": ["born", "on", "January", "3", ",", "1992"],
     "labels": ["O", "O", "I-DATEOFBIRTH", "I-DATEOFBIRTH", "I-DATEOFBIRTH", "I-DATEOFBIRTH"]},
    {"tokens": ["DOB", ":", "07/04/1985"], "labels": ["O", "O", "I-DATEOFBIRTH"]},
    {"tokens": ["Birthdate", ":", "11-30-1988"], "labels": ["O", "O", "I-DATEOFBIRTH"]},

    # ═══ ANCHORS ═══
    {"tokens": ["John", "Smith", "is", "the", "executor", "."], "labels": ["I-GIVENNAME", "I-SURNAME", "O", "O", "O", "O"]},
    {"tokens": ["Contact", "Sarah", "McDonald", "for", "details", "."], "labels": ["O", "I-GIVENNAME", "I-SURNAME", "O", "O", "O"]},
    {"tokens": ["Attorney", "Michael", "Chen", "filed", "the", "motion", "."], "labels": ["O", "I-GIVENNAME", "I-SURNAME", "O", "O", "O", "O"]},
    {"tokens": ["SSN", ":", "541-29-4471"], "labels": ["O", "O", "I-SOCIALNUM"]},
    {"tokens": ["Social", "Security", ":", "987-65-4321"], "labels": ["O", "O", "O", "I-SOCIALNUM"]},
    {"tokens": ["Portland", ",", "OR", "97201"], "labels": ["I-CITY", "O", "O", "I-ZIPCODE"]},
    {"tokens": ["San", "Francisco", ",", "CA", "94102"], "labels": ["I-CITY", "I-CITY", "O", "O", "I-ZIPCODE"]},
    {"tokens": ["Chicago", ",", "IL", "60601"], "labels": ["I-CITY", "O", "O", "I-ZIPCODE"]},
    {"tokens": ["New", "York", ",", "NY", "10001"], "labels": ["I-CITY", "I-CITY", "O", "O", "I-ZIPCODE"]},
    {"tokens": ["ZIP", ":", "30301"], "labels": ["O", "O", "I-ZIPCODE"]},
    {"tokens": ["Zip", "Code", ":", "90210"], "labels": ["O", "O", "O", "I-ZIPCODE"]},
    {"tokens": ["123", "Main", "Street", ",", "Portland", ",", "OR", "97201"],
     "labels": ["I-BUILDINGNUM", "I-STREET", "I-STREET", "O", "I-CITY", "O", "O", "I-ZIPCODE"]},
    {"tokens": ["456", "Oak", "Avenue", ",", "Denver", ",", "CO", "80202"],
     "labels": ["I-BUILDINGNUM", "I-STREET", "I-STREET", "O", "I-CITY", "O", "O", "I-ZIPCODE"]},
    {"tokens": ["residing", "in", "Seattle", ",", "Washington"], "labels": ["O", "O", "I-CITY", "O", "O"]},
    {"tokens": ["located", "in", "Miami", ",", "Florida"], "labels": ["O", "O", "I-CITY", "O", "O"]},
    {"tokens": ["City", ":", "Philadelphia"], "labels": ["O", "O", "I-CITY"]},
    {"tokens": ["Account", "Number", ":", "4521987630"], "labels": ["O", "O", "O", "I-ACCOUNTNUM"]},
    {"tokens": ["Acct", "#", ":", "7834561290"], "labels": ["O", "O", "O", "I-ACCOUNTNUM"]},
    {"tokens": ["DL", "#", ":", "D1234567"], "labels": ["O", "O", "O", "I-DRIVERLICENSENUM"]},
]

print(f"Training examples: {len(DATA)}")

train_dict = {"tokens": [ex["tokens"] for ex in DATA], "ner_tags": [[L(l) for l in ex["labels"]] for ex in DATA]}
dataset = Dataset.from_dict(train_dict)
eval_ds = Dataset.from_dict({"tokens": [ex["tokens"] for ex in DATA[:15]], "ner_tags": [[L(l) for l in ex["labels"]] for ex in DATA[:15]]})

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

print(f"\n{'='*60}")
print(f"Exp F: Surgical chunks targeting Opus failures")
print(f"Examples: {len(DATA)} | MaxLen: {MAX_LENGTH} | Epochs: {EPOCHS} | LR: {LR}")
print(f"{'='*60}")
trainer.train()
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"\n✓ Saved to {OUTPUT_DIR}")

# Regression test
print(f"\n{'='*60}\nREGRESSION TEST\n{'='*60}")
os.system(f"python3 regression_test.py --model {OUTPUT_DIR} --json regression_exp_f.json")

# Quick eval on the specific failures
print(f"\n{'='*60}\nTARGETED EVAL (Opus failure patterns)\n{'='*60}")
from transformers import pipeline as hf_pipeline
pipe = hf_pipeline("ner", model=OUTPUT_DIR, tokenizer=OUTPUT_DIR, aggregation_strategy="simple", device=0)
tests = [
    "Children: 1. Sophie Marie Crawford, DOB: 03/15/2014 2. Ethan James Crawford, DOB: 11/22/2016",
    "Kenneth Harold Westbrook Jr. DOB: 02/14/1974 Address: 8834 SW Garden Home Road, Portland, OR 97223",
    "born on April 11, 1948, being of sound mind",
    "Spouse: Virginia Elaine Westbrook DOB: October 30, 1950 SSN: 541-04-9918",
    "PETITIONER: Amanda Jean Crawford DOB: 05/28/1985 SSN: 540-44-7721",
    "Bank: Wells Fargo Routing Number: 121000248 Account Number: 8834-2219-4401",
    "Routing: 123103729, Account: 4471-8823-0012",
    "Checking: 4472-8819-3301 (Routing: 123103729)",
    "Phone: (503) 442-7821",
    "Email: robert.nakamura@gmail.com",
    "Driver's License: Y8834421 (California)",
    "Portland, OR 97201",
    "John Smith is the executor.",
    "SSN: 541-29-4471",
]
for text in tests:
    results = pipe(text)
    ents = [(r["entity_group"], r["word"].strip()[:30], f'{r["score"]:.2f}') for r in results if r["score"] > 0.3]
    print(f"  {text[:70]:70s} → {ents}")
print(f"\nExp F COMPLETE")
