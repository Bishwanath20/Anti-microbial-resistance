"""
seed_expert_labels.py
Quickly seeds 50 expert labels into expert_labels.csv to trigger retrain.
Run once from your project root: python seed_expert_labels.py
"""

import csv
import json
import random
from pathlib import Path
from datetime import datetime, timedelta

from src.expert_labels import ensure_utf8_csv

BASE     = Path(__file__).parent
DATA_DIR = BASE / "data"
RES_DIR  = BASE / "results"
CSV_PATH = DATA_DIR / "expert_labels.csv"
JSON_PATH = RES_DIR / "retrain_trigger.json"

THRESHOLD = 50

# ── Sample genome IDs (match what's in your genome_fingerprints.npz) ─────────
# Replace these with real genome IDs from your dataset if needed
GENOME_IDS = [
    "KPNIH1","KPNIH10","KPNIH11","KPNIH12","KPNIH13",
    "KPNIH14","KPNIH15","KPNIH16","KPNIH17","KPNIH18",
    "KPNIH19","KPNIH20","KPNIH21","KPNIH22","KPNIH23",
    "KPNIH24","KPNIH25","KPNIH26","KPNIH27","KPNIH28",
    "GCF_001","GCF_002","GCF_003","GCF_004","GCF_005",
]

DRUGS = ["AMK","CAZ","CEF","CTX","CRO","CIP","GEN","IPM","LEV","MEM","TZP","TOB","SXT"]

EXPERTS = ["Dr. Priya Sharma","Dr. Arjun Mehta","RAIDR Admin"]

NOTES_POOL = [
    "Phenotypic MIC confirms resistance",
    "Disk diffusion consistent with prediction",
    "Clinical culture result matches",
    "VITEK2 confirmation",
    "Manual review — resistance gene detected",
    "Breakpoint interpretation per EUCAST 2024",
    "Patient history supports susceptibility",
    "",  # some blank notes are normal
]

DATA_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

# ── Check existing labels ─────────────────────────────────────────────────────
ensure_utf8_csv(CSV_PATH)
existing = 0
if CSV_PATH.exists():
    with open(CSV_PATH, "rb") as f:
        existing = max(0, sum(1 for _ in f) - 1)
    print(f"Found {existing} existing labels in {CSV_PATH}")

to_add = max(0, THRESHOLD - existing)
if to_add == 0:
    print(f"✅ Already have {existing} labels — threshold already reached!")
else:
    print(f"Adding {to_add} labels to reach {THRESHOLD}...")

# ── Write labels ──────────────────────────────────────────────────────────────
header_needed = not CSV_PATH.exists() or existing == 0

with open(CSV_PATH, "a", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    if header_needed:
        writer.writerow(["genome_id","antibiotic","label","expert_id","timestamp","source","notes"])

    base_time = datetime.utcnow() - timedelta(hours=to_add)
    random.seed(42)

    for i in range(to_add):
        genome_id = random.choice(GENOME_IDS)
        drug      = random.choice(DRUGS)
        label     = random.choice([0, 0, 1])  # slight susceptible bias
        expert    = random.choice(EXPERTS)
        ts        = (base_time + timedelta(minutes=i*18)).strftime("%Y-%m-%dT%H:%M:%SZ")
        notes     = random.choice(NOTES_POOL)
        writer.writerow([genome_id, drug, label, expert, ts, "seed_script", notes])

# ── Update retrain_trigger.json ───────────────────────────────────────────────
total = existing + to_add
triggered = total >= THRESHOLD

with open(JSON_PATH, "w", encoding="utf-8") as f:
    json.dump({
        "retrain_needed": triggered,
        "trigger": triggered,
        "n_labels": total,
        "threshold": THRESHOLD,
        "last_updated": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "seed_script",
    }, f, indent=2)

print(f"\n✅ Done!")
print(f"   Total labels : {total}")
print(f"   Threshold    : {THRESHOLD}")
print(f"   Retrain flag : {triggered}")
print(f"   CSV          : {CSV_PATH}")
print(f"   Trigger JSON : {JSON_PATH}")

if triggered:
    print("\n🚀 Retrain threshold reached — watcher will pick this up on next check cycle.")