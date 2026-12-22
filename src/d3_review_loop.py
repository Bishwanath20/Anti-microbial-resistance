"""
Day 3 — Expert review loop + retraining trigger.

Flow:
  1. Load "Abstain" cases from day2_predictions.csv.
  2. Expose a CLI to review and label them (or batch-import from CSV).
  3. Append confirmed labels to expert_labels.csv  (AUTO-SAVED after every label).
  4. When expert_labels.csv has >= NEW_LABEL_THRESHOLD rows since last retrain,
     write retrain_trigger.json  → n8n Cloud picks this up via /retrain_status.
  5. Default run (no flags): simulates 60 expert labels to test the pipeline.

Usage:
  python src/day3_review_loop.py                         # demo simulation
  python src/day3_review_loop.py --interactive           # CLI review of Abstain cases
  python src/day3_review_loop.py --import batch.csv      # bulk label import
  python src/day3_review_loop.py --status                # show current label count

n8n integration:
  Flask API (/retrain_status) returns the trigger JSON.
  n8n Cloud polls it every 5 min; when trigger=true it calls /trigger_retrain.
"""

import os, sys, json, argparse, csv
from datetime import datetime
from pathlib import Path

import pandas as pd
from expert_labels import ensure_utf8_csv, read_expert_labels as read_labels_csv

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE  = Path(__file__).parent.parent          # D:\MAJOR PROJECT
DATA  = BASE / "data"
RES   = BASE / "results"

PRED_FILE    = RES  / "day2_predictions.csv"
EXPERT_CSV   = DATA / "expert_labels.csv"
TRIGGER_JSON = RES  / "retrain_trigger.json"

NEW_LABEL_THRESHOLD = 50   # fire retrain after this many new expert labels

VALID_VERDICTS = {"0": 0, "1": 1, "s": 0, "r": 1, "skip": None}


# ── Helpers ────────────────────────────────────────────────────────────────────

def read_expert_labels() -> pd.DataFrame:
    """Read labels while migrating legacy Windows-1252 files to UTF-8."""
    return read_labels_csv(EXPERT_CSV)


def load_or_create_expert_df() -> pd.DataFrame:
    if EXPERT_CSV.exists():
        return read_expert_labels()
    cols = ["genome_id", "antibiotic", "label", "expert_id",
            "timestamp", "source", "notes"]
    return pd.DataFrame(columns=cols)


def save_label(genome_id: str, drug: str, label: int,
               expert_id: str = "expert",
               notes: str = "",
               source: str = "interactive") -> int:
    """
    Append ONE label to expert_labels.csv immediately and update the trigger.
    Returns the new total label count.
    AUTO-SAVES — no need to call .to_csv() separately.
    """
    DATA.mkdir(parents=True, exist_ok=True)
    ensure_utf8_csv(EXPERT_CSV)
    header_needed = not EXPERT_CSV.exists()
    with open(EXPERT_CSV, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if header_needed:
            writer.writerow(["genome_id", "antibiotic", "label", "expert_id",
                             "timestamp", "source", "notes"])
        ts = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
        writer.writerow([genome_id, drug, label, expert_id, ts, source, notes])

    # Count rows (minus header)
    with open(EXPERT_CSV, "rb") as f:
        n = sum(1 for _ in f) - 1

    update_trigger(n)
    return n


def update_trigger(n_labels: int):
    """Write / update retrain_trigger.json. The Flask API also calls this."""
    triggered = n_labels >= NEW_LABEL_THRESHOLD
    RES.mkdir(parents=True, exist_ok=True)
    data = {
        "trigger":    triggered,
        "retrain_needed": triggered,
        "n_labels":   n_labels,
        "threshold":  NEW_LABEL_THRESHOLD,
        "updated_at": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    with open(TRIGGER_JSON, "w") as f:
        json.dump(data, f, indent=2)
    return triggered


def show_status():
    n = 0
    if EXPERT_CSV.exists():
        with open(EXPERT_CSV, "rb") as f:
            n = sum(1 for _ in f) - 1
    trigger = {}
    if TRIGGER_JSON.exists():
        with open(TRIGGER_JSON) as f:
            trigger = json.load(f)

    print(f"\n  Expert labels collected : {n}")
    print(f"  Retrain threshold       : {NEW_LABEL_THRESHOLD}")
    print(f"  Trigger                 : {trigger.get('trigger', False)}")
    if trigger.get("trigger"):
        print("  ⚡ Retrain is PENDING — n8n should pick this up within 5 min")
    else:
        remaining = max(0, NEW_LABEL_THRESHOLD - n)
        print(f"  Labels until retrain    : {remaining}")
    print()


# ── Interactive review ─────────────────────────────────────────────────────────

def interactive_review():
    if not PRED_FILE.exists():
        print(f"No predictions file found: {PRED_FILE}")
        print("Run day2_conformal_abstention.py first.")
        return

    preds   = pd.read_csv(PRED_FILE)
    abstain = preds[preds["verdict"] == "Abstain"].copy()
    print(f"\n  Abstain cases to review: {len(abstain)}")

    # Which (genome_id, antibiotic) pairs already have expert labels?
    reviewed = set()
    if EXPERT_CSV.exists():
        edf = read_expert_labels()
        reviewed = set(zip(edf["genome_id"].astype(str), edf["antibiotic"]))

    new_count = 0
    for _, row in abstain.iterrows():
        gid  = str(row["genome_id"])
        drug = str(row["antibiotic"])
        if (gid, drug) in reviewed:
            continue

        proba_col = "proba_R" if "proba_R" in row else "confidence"
        print(f"\n  Genome : {gid}   Drug: {drug}")
        print(f"  Model  : proba(R)={row.get(proba_col, '?'):.3f}   True label={row.get('true_label', '?')}")
        ans = input("  Label (0=S/Works, 1=R/Won'tWork, skip): ").strip().lower()

        if ans not in VALID_VERDICTS or VALID_VERDICTS[ans] is None:
            print("  Skipped.")
            continue

        label = VALID_VERDICTS[ans]
        notes = input("  Notes (optional, Enter to skip): ").strip()

        n_total = save_label(gid, drug, label, notes=notes, source="interactive")
        new_count += 1
        reviewed.add((gid, drug))
        print(f"  ✓ Saved  (total labels: {n_total})")

        if n_total >= NEW_LABEL_THRESHOLD:
            print(f"\n  ⚡ RETRAIN TRIGGERED  ({n_total} labels — n8n will pick this up)")

    print(f"\n  {new_count} new labels saved  →  {EXPERT_CSV}")
    show_status()


# ── Batch import ───────────────────────────────────────────────────────────────

def batch_import(import_file: str, expert_id: str = "batch_import"):
    """
    CSV must have columns: genome_id, antibiotic, label
    Optional columns: notes
    Labels are AUTO-SAVED row by row (safe against interruption).
    """
    imp = pd.read_csv(import_file)
    required = {"genome_id", "antibiotic", "label"}
    if not required.issubset(imp.columns):
        print(f"Import CSV must contain: {required}")
        sys.exit(1)

    n_added = 0
    for _, row in imp.iterrows():
        lbl = int(row["label"])
        if lbl not in (0, 1):
            continue
        notes = str(row.get("notes", "")) if "notes" in row else ""
        n_total = save_label(
            str(row["genome_id"]), str(row["antibiotic"]),
            lbl, expert_id=expert_id, notes=notes, source="batch"
        )
        n_added += 1

    print(f"  Batch import complete: {n_added} labels added  →  {EXPERT_CSV}")
    show_status()


# ── Demo simulation (default run) ─────────────────────────────────────────────

def demo_simulation():
    """
    Simulates 60 expert labels from Abstain cases to demonstrate the full
    Day 3 → n8n retrain loop.  Labels are written one-by-one (auto-save).
    """
    print("=" * 55)
    print("  Day 3: Expert Review Loop  —  Demo Simulation")
    print("=" * 55)

    if not PRED_FILE.exists():
        print(f"\n  ERROR: {PRED_FILE} not found. Run day2 first.\n")
        return

    preds   = pd.read_csv(PRED_FILE)
    abstain = preds[preds["verdict"] == "Abstain"].head(60).copy()
    print(f"\n  Simulating expert review of {len(abstain)} Abstain cases …")

    import random
    random.seed(42)

    for i, (_, row) in enumerate(abstain.iterrows(), 1):
        proba_col = "proba_R" if "proba_R" in row else "confidence"
        p = float(row.get(proba_col, 0.5))
        label = 1 if p > 0.5 else 0
        # 10 % flip rate — realistic disagreement
        if random.random() < 0.10:
            label = 1 - label

        n_total = save_label(
            str(row["genome_id"]), str(row["antibiotic"]),
            label, expert_id="simulated_expert", source="demo_simulation"
        )

        if i % 10 == 0 or n_total >= NEW_LABEL_THRESHOLD:
            status_str = "⚡ TRIGGERED" if n_total >= NEW_LABEL_THRESHOLD else f"{NEW_LABEL_THRESHOLD - n_total} to go"
            print(f"  [{i:2d}/60]  total={n_total:3d}  {status_str}")

    # Summary
    edf = read_expert_labels()
    print(f"\n  Labels saved          : {len(edf)}")
    print(f"  Label distribution    :")
    vc = edf["label"].value_counts()
    print(f"    Works (0)           : {vc.get(0, 0)}")
    print(f"    Won't Work (1)      : {vc.get(1, 0)}")

    with open(TRIGGER_JSON) as f:
        trig = json.load(f)
    print(f"\n  retrain_trigger.json  : trigger={trig['trigger']}  n_labels={trig['n_labels']}")

    if trig["trigger"]:
        print("\n  ⚡ n8n will detect this within 5 minutes and call /trigger_retrain")
        print("     Make sure:  ngrok http 5050  →  set RAIDR_API_URL in n8n variables")

    print(f"\n  Day 3 complete.\n")


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="RAIDR Expert Review Loop")
    parser.add_argument("--interactive", action="store_true",
                        help="CLI review of Abstain cases")
    parser.add_argument("--import",      dest="import_file", default=None,
                        help="CSV file to batch-import expert labels")
    parser.add_argument("--status",      action="store_true",
                        help="Show current label count and trigger state")
    parser.add_argument("--expert-id",   default="expert",
                        help="Expert ID tag for batch import")
    args = parser.parse_args()

    if args.status:
        show_status()
    elif args.import_file:
        batch_import(args.import_file, expert_id=args.expert_id)
    elif args.interactive:
        interactive_review()
    else:
        # Default: run demo simulation to populate expert_labels.csv
        demo_simulation()


if __name__ == "__main__":
    main()
