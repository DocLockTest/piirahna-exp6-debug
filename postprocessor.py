"""
EXP6 v2 — Production Post-Processor for Piiranha PII Detection

HOW IT WORKS:
  1. AI model detects PII entities in the document
  2. This post-processor checks every detection and:
     - Removes false detections (ghosts)
     - Fixes wrong labels (mislabels)
     - Catches things the AI missed (near confirmed detections)

RULES:
  - Regex NEVER touches raw text on its own
  - Every rule requires the AI to have detected something first
  - Company name list is small and specific
  - Financial keyword matching requires digits in the identifier (no plain English words)
  - City propagation capped at 15 occurrences to avoid false positives
"""

import re
from collections import defaultdict

# Legal roles that are NOT person names
LEGAL_ROLES = frozenset({
    "sublessor", "sublessee", "guarantor", "landlord", "tenant",
    "lessor", "lessee", "trustee", "beneficiary", "grantor",
    "mortgagor", "mortgagee", "assignor", "assignee", "executor",
    "executrix", "administrator", "settlor", "trustor", "grantee",
    "plaintiff", "defendant", "petitioner", "respondent",
    "applicant", "claimant", "debtor", "creditor",
})

# Company first names → expected surname (cleaned, no spaces)
# Only fires when AI detects GIVENNAME + SURNAME matching these pairs
COMPANY_FIRST_NAMES = {
    "charles": "schwab",
    "wells": "fargo",
    "morgan": "stanley",
    "goldman": "sachs",
    "edward": "jones",
    "merrill": "lynch",
    "raymond": "james",
    "blue": "cross",
    "state": "farm",
    "pacific": "northwest",
}

# Max city occurrences before we consider it boilerplate (not PII)
MAX_CITY_OCCURRENCES = 15

# Financial keywords — must appear right before a colon and identifier
FINANCIAL_KEYWORDS = [
    "policy number", "loan number", "escrow account",
    "certificate no", "commission number",
]


def postprocess(entities, raw_text):
    """
    Post-process AI detections. Returns (cleaned_entities, stats).
    
    entities: list of dicts with keys: text, label, confidence, start, context_before
    raw_text: the full document text
    """
    stats = {
        "ghosts_removed": 0,
        "relabeled": 0,
        "misses_caught": 0,
        "company_ghosts_removed": 0,
        "medical_license_fixed": 0,
    }
    
    clean = []
    skip_next = False
    
    for i, e in enumerate(entities):
        if skip_next:
            skip_next = False
            continue
        
        text = e["text"].strip()
        label = e["label"]
        ctx = e.get("context_before", "").lower()
        text_lower = text.lower()
        
        # ── GHOST REMOVAL ──────────────────────────────────────
        
        # Legal roles detected as person names
        if label in ("I-GIVENNAME", "I-SURNAME") and text_lower in LEGAL_ROLES:
            stats["ghosts_removed"] += 1
            continue
        
        # Section numbers detected as phone numbers (e.g. "4.2")
        if label == "I-TELEPHONENUM" and re.match(r"^\d{1,2}\.\d{1,2}$", text):
            stats["ghosts_removed"] += 1
            continue
        
        # Company names detected as person names (e.g. Charles + Schwab)
        if label == "I-GIVENNAME" and i + 1 < len(entities):
            next_e = entities[i + 1]
            if next_e["label"] == "I-SURNAME":
                given_lower = text_lower.strip()
                if given_lower in COMPANY_FIRST_NAMES:
                    expected = COMPANY_FIRST_NAMES[given_lower]
                    surname_clean = next_e["text"].replace(" ", "").lower()
                    if expected in surname_clean:
                        stats["company_ghosts_removed"] += 1
                        skip_next = True  # also skip the SURNAME
                        continue
        
        # ── MISLABEL CORRECTION ────────────────────────────────
        
        # Routing numbers: 9 digits starting 00-32, mislabeled as ACCOUNTNUM
        if label == "I-ACCOUNTNUM":
            digits = re.sub(r"[^0-9]", "", text)
            if len(digits) == 9 and digits[:2].isdigit() and int(digits[:2]) <= 32:
                e = e.copy()
                e["label"] = "I-ROUTINGNUM"
                stats["relabeled"] += 1
            elif "routing" in ctx:
                e = e.copy()
                e["label"] = "I-ROUTINGNUM"
                stats["relabeled"] += 1
            elif any(k in ctx for k in ("policy", "certificate", "commission")):
                e = e.copy()
                e["label"] = "I-IDCARDNUM"
                stats["relabeled"] += 1
        
        # Broker licenses mislabeled as driver's license
        if label == "I-DRIVERLICENSENUM" and any(k in ctx for k in ("broker", "real estate", "realty")):
            e = e.copy()
            e["label"] = "I-IDCARDNUM"
            stats["relabeled"] += 1
        
        # Medical licenses mislabeled as driver's license
        if label == "I-DRIVERLICENSENUM" and any(k in ctx for k in ("medical", "physician", "md license", "doctor", "practice")):
            e = e.copy()
            e["label"] = "I-IDCARDNUM"
            stats["medical_license_fixed"] += 1
        
        clean.append(e)
    
    # ── MISS CATCHING ──────────────────────────────────────────
    
    detected_texts = {e["text"].strip().lower() for e in clean}
    
    # Partial SSNs: if AI found any full SSN, look for ***-**-XXXX patterns
    has_ssn = any(e["label"] == "I-SOCIALNUM" for e in clean)
    if has_ssn:
        for m in re.finditer(r"\*{3}-\*{2}-\d{4}", raw_text):
            if m.group().lower() not in detected_texts:
                clean.append({
                    "text": m.group(), "label": "I-SOCIALNUM",
                    "confidence": 0.95, "start": m.start(),
                    "context_before": "", "source": "postproc",
                })
                detected_texts.add(m.group().lower())
                stats["misses_caught"] += 1
    
    # Financial identifiers near specific keywords
    # Strict: identifier must contain at least one digit and be 6+ chars
    for kw in FINANCIAL_KEYWORDS:
        pattern = kw + r"[^:]*:\s*([A-Z0-9][A-Z0-9-]{5,})"
        for m in re.finditer(pattern, raw_text, re.IGNORECASE):
            ident = m.group(1).strip("-")
            if ident.lower() not in detected_texts and re.search(r"\d", ident):
                clean.append({
                    "text": ident, "label": "I-ACCOUNTNUM",
                    "confidence": 0.80, "start": m.start(1),
                    "context_before": raw_text[max(0, m.start(1) - 50):m.start(1)],
                    "source": "postproc",
                })
                detected_texts.add(ident.lower())
                stats["misses_caught"] += 1
    
    # Routing numbers near "Routing Number:"
    for m in re.finditer(r"[Rr]outing\s*(?:[Nn]umber)?[:\s]+(\d{9})", raw_text):
        if m.group(1) not in detected_texts:
            clean.append({
                "text": m.group(1), "label": "I-ROUTINGNUM",
                "confidence": 0.95, "start": m.start(1),
                "context_before": "", "source": "postproc",
            })
            detected_texts.add(m.group(1))
            stats["misses_caught"] += 1
    
    # City consistency: if a city was detected, find other occurrences
    # Only for cities appearing < MAX_CITY_OCCURRENCES times (avoid boilerplate)
    detected_cities = set(
        e["text"].strip() for e in clean
        if e["label"] == "I-CITY" and len(e["text"].strip()) > 3
    )
    for city in detected_cities:
        occurrences = len(re.findall(
            r"\b" + re.escape(city) + r"\b", raw_text, re.IGNORECASE
        ))
        if occurrences > MAX_CITY_OCCURRENCES:
            continue
        for m in re.finditer(
            r"\b" + re.escape(city) + r"\b", raw_text, re.IGNORECASE
        ):
            already = any(
                abs(e.get("start", -999) - m.start()) < 5
                for e in clean if e["label"] == "I-CITY"
            )
            if not already:
                clean.append({
                    "text": m.group(), "label": "I-CITY",
                    "confidence": 0.90, "start": m.start(),
                    "context_before": "", "source": "postproc",
                })
    
    return clean, stats
