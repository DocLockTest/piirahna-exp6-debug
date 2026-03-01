#!/usr/bin/env python3
"""Test EXP6 postprocessor + piiranha model on the aircraft management doc."""

import json
import sys
import os

# First, let's do a manual PII audit of what SHOULD be detected
GROUND_TRUTH = {
    "GIVENNAME": [
        "Ahmad", "Rashid", "Jonathan", "Edward", "Marcus", "Priya", "Nair",
        "Elena", "Vasquez", "David", "Fatima", "Khalid", "Charles",
        "Sarah", "Lukas", "Robert", "James", "Ayesha", "Begum"
    ],
    "SURNAME": [
        "Al-Mansouri", "Whitfield-Clarke", "Johansson", "Krishnamurthy",
        "Rodriguez", "Chen", "Al-Hashemi", "Beaumont-Ashworth", "Mitchell",
        "Brenner", "MacPherson", "Siddiqui"
    ],
    "EMAIL": [
        "operations@skyvault-aviation.ae", "legal@meridian-holdings.co.uk",
        "a.almansouri@skyvault-aviation.ae", "j.whitfield-clarke@meridian-holdings.co.uk",
        "m.johansson@skyvault-aviation.ae", "p.krishnamurthy@skyvault-aviation.ae",
        "e.rodriguez@skyvault-aviation.ae", "david.chen@wtwco.com",
        "f.alhashemi@alhashemilaw.ae", "cba@beaumont-ashworth.co.uk",
        "dpo@skyvault-aviation.ae", "l.brenner@skyvault-aviation.ae",
        "r.macpherson@gmail.com", "ayesha.siddiqui@outlook.com",
        "finance@skyvault-aviation.ae"
    ],
    "TELEPHONENUM": [
        "+971-4-355-8821", "+971-4-355-8822", "+44-20-7946-0958",
        "+971-50-441-7823", "+44-7700-900-482", "+971-55-287-4412",
        "+971-56-993-1187", "+971-52-661-8934", "+44-20-3124-6000",
        "+971-4-329-7100", "+44-20-7583-0816", "+971-4-355-8825",
        "+971-50-112-3344", "+44-7911-123456", "+971-4-355-8830"
    ],
    "PASSPORTNUM": [
        "P4872163", "543298176", "SE7841562", "T8294715", "PAA481937",
        "761283945", "BR9281746"
    ],
    "SOCIALNUM": [
        "QQ 12 34 56 C"  # UK National Insurance Number
    ],
    "DRIVERLICENSENUM": [
        "WHITF807156JE9AB 12"
    ],
    "IDNUM": [
        "784-1985-1234567-3",  # Emirates ID
        "GCAA-ATPL-2847", "GCAA-ATPL-3391", "GCAA-CPL-5567", "GCAA-CC-8841",  # Pilot/crew licenses
        "DJA/2015/4872", "87429",  # Bar registrations
        "201/2024/1847562",  # UAE Visa
        "BNRPK8294F",  # PAN number
    ],
    "ACCOUNTNUM": [
        "GB82 WEST 1234 5698 7654 32",  # IBAN
        "AE07 0331 0000 1019 8765 432",  # IBAN
        "12345698", "1019876543",  # Account numbers
        "40-47-84",  # Sort code
        "AV-2025-GLB-00482",  # Insurance policy
    ],
    "STREET": [
        "144th Floor, Emirates Financial Tower, DIFC",
        "27 Knightsbridge Court",
        "Suite 1204, Gate Village Building 4, DIFC",
        "4 Paper Buildings, Temple",
        "Apartment 1402, Marina Residences Tower B, Dubai Marina",
        "Flat 7B, Kensington Palace Gardens",
    ],
    "CITY": [
        "Dubai", "London"
    ],
    "ZIPCODE": [
        "SW1X 7LY", "EC4Y 7EX", "W8 4QP", "PO Box 32072"
    ],
}

# Count totals
total = sum(len(v) for v in GROUND_TRUTH.values())
print(f"=== GROUND TRUTH: {total} PII entities across {len(GROUND_TRUTH)} categories ===\n")
for cat, items in sorted(GROUND_TRUTH.items()):
    print(f"  {cat}: {len(items)}")

print(f"\n{'='*60}")
print("Now testing with piiranha model...")
print('='*60)

# Try to load and run piiranha if available
try:
    from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification
    import torch
    
    model_name = "iiiorg/piiranha-v1-detect-personal-information"
    print(f"\nLoading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(model_name)
    ner = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")
    
    with open("test_aircraft.txt") as f:
        text = f.read()
    
    print("Running inference...")
    results = ner(text)
    
    print(f"\nPiiranha detected {len(results)} entities:\n")
    
    # Group by entity type
    from collections import defaultdict
    by_type = defaultdict(list)
    for r in results:
        label = r['entity_group']
        word = r['word'].strip()
        score = r['score']
        by_type[label].append((word, score))
    
    for label in sorted(by_type.keys()):
        items = by_type[label]
        print(f"\n  {label} ({len(items)} detected):")
        for word, score in items:
            print(f"    - {word[:60]:60s} ({score:.3f})")
    
    # Now run through postprocessor
    print(f"\n{'='*60}")
    print("Running EXP6 postprocessor...")
    print('='*60)
    
    from postprocessor import postprocess_entities
    
    # Convert pipeline output to the format postprocessor expects
    entities = []
    for r in results:
        entities.append({
            "text": r['word'].strip(),
            "label": r['entity_group'],
            "start": r['start'],
            "end": r['end'],
            "score": r['score']
        })
    
    processed = postprocess_entities(entities, text)
    
    print(f"\nAfter postprocessing: {len(processed)} entities\n")
    by_type_pp = defaultdict(list)
    for e in processed:
        by_type_pp[e['label']].append(e['text'])
    
    for label in sorted(by_type_pp.keys()):
        items = by_type_pp[label]
        print(f"  {label} ({len(items)}): {items[:5]}{'...' if len(items) > 5 else ''}")

except ImportError as e:
    print(f"\nCannot run piiranha model: {e}")
    print("Dependencies not installed. Install with: pip install transformers torch")
except Exception as e:
    print(f"\nError: {e}")
    import traceback
    traceback.print_exc()
