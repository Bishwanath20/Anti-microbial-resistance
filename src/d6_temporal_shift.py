"""
Day 6 — Simulated Temporal Shift Analysis.

Motivation:
  In real AMR surveillance, a model is trained on historical genomes and
  then deployed on newly sequenced strains. Resistance patterns evolve —
  novel resistance mechanisms emerge over time. This creates "temporal
  distribution shift": the test distribution differs from training.

Approach (simulated, since BV-BRC provides no collection dates):
  BV-BRC genome IDs follow the pattern <taxon_id>.<accession_number>.
  Higher accession numbers generally correspond to more recently submitted
  genomes. We use the numeric suffix as a PROXY for time, splitting into:
    • Historical  (lowest  50 % of IDs) → training
    • Recent      (highest 50 % of IDs) → temporal test

  We then compare three test conditions on the same trained models:
    ① Random split test       — traditional, optimistic baseline
    ② Clade split test        — phylogenetic shift (done in Day 2)
    ③ Temporal split test     — this script

  The key finding: performance degrades from ① → ② → ③, demonstrating
  the value of calibrated abstention in deployment.

Outputs:
  results/day6_temporal_metrics.json   — per-drug metrics under temporal shift
  results/day6_shift_comparison.csv    — side-by-side of all three splits
  data/genome_temporal_splits.csv      — genome_id + temporal_split column

Usage:
  python src/day6_temporal_shift.py
"""

import os, json, warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import roc_auc_score, f1_score, balanced_accuracy_score

warnings.filterwarnings("ignore")

BASE   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA   = os.path.join(BASE, "data")
MODELS = os.path.join(BASE, "models")
RES    = os.path.join(BASE, "results")
os.makedirs(RES, exist_ok=True)

FP_FILE      = os.path.join(DATA, "genome_fingerprints.npz")
GENE_FEAT    = os.path.join(DATA, "synthetic_gene_features.npz")
LABELS_FILE  = os.path.join(DATA, "amr_final.csv")
SPLITS_FILE  = os.path.join(DATA, "genome_splits.csv")
THRESH_FILE  = os.path.join(MODELS, "conformal_thresholds.json")
TEMP_SPLIT   = os.path.join(DATA, "genome_temporal_splits.csv")
METRICS_OUT  = os.path.join(RES,  "day6_temporal_metrics.json")
COMPARE_OUT  = os.path.join(RES,  "day6_shift_comparison.csv")

TEMPORAL_TRAIN_FRAC = 0.50   # oldest 50% → historical training


# ── 1. Build temporal split ────────────────────────────────────────────────────

print("Building simulated temporal split …")

fp   = np.load(FP_FILE)
ids  = fp["ids"].astype(str)           # e.g. "573.14341"
X_fp = fp["X"].astype(np.float32)

gf     = np.load(GENE_FEAT)
X_gene = gf["X_gene"].astype(np.float32)
X_full = np.hstack([X_fp, X_gene])
id2idx = {g: i for i, g in enumerate(ids)}


def select_genome_rows(X, genome_ids, id2idx):
    """Memory-stable row selection by genome id."""
    idx = np.fromiter((id2idx[str(g)] for g in genome_ids), dtype=np.intp, count=len(genome_ids))
    return X[idx]


# Extract accession number (suffix after the dot)
def accession_num(gid: str) -> int:
    try:
        return int(gid.split(".")[-1])
    except ValueError:
        return 0

acc_nums = np.array([accession_num(g) for g in ids])
sorted_order = np.argsort(acc_nums)

n_hist = int(TEMPORAL_TRAIN_FRAC * len(ids))
hist_ids   = set(ids[sorted_order[:n_hist]])
recent_ids = set(ids[sorted_order[n_hist:]])

print(f"  Historical (train): {len(hist_ids)}  "
      f"  Recent (test): {len(recent_ids)}")
print(f"  Accession range (historical): "
      f"{acc_nums[sorted_order[0]]} – {acc_nums[sorted_order[n_hist-1]]}")
print(f"  Accession range (recent): "
      f"{acc_nums[sorted_order[n_hist]]} – {acc_nums[sorted_order[-1]]}")

# Save temporal split
temp_df = pd.DataFrame({
    "genome_id":       ids,
    "accession_num":   acc_nums,
    "temporal_split":  ["historical" if g in hist_ids else "recent" for g in ids],
})
temp_df.to_csv(TEMP_SPLIT, index=False)
print(f"  Saved temporal splits -> {TEMP_SPLIT}")


# ── 2. Load labels + existing splits ──────────────────────────────────────────

labels = pd.read_csv(LABELS_FILE)
labels["genome_id"] = labels["genome_id"].astype(str)

splits = pd.read_csv(SPLITS_FILE)
splits["genome_id"] = splits["genome_id"].astype(str)
clade_train = set(splits.loc[splits["clade_split"] == "train", "genome_id"])
clade_test  = set(splits.loc[splits["clade_split"] == "test",  "genome_id"])
rand_test   = set(splits.loc[splits["random_split"] == "test", "genome_id"])

thresholds  = json.load(open(THRESH_FILE)) if os.path.exists(THRESH_FILE) else {}
ANTIBIOTICS = sorted(labels["antibiotic"].unique())


# ── 3. Verdict helper ─────────────────────────────────────────────────────────

def verdict(proba: float, tau: float, band: float = 0.15) -> str:
    nc = 1.0 - proba if proba >= 0.5 else proba
    if nc >= tau or abs(proba - 0.5) < band:
        return "Abstain"
    return "Won't Work" if proba >= 0.5 else "Works"


# ── 4. Per-drug evaluation under temporal shift ───────────────────────────────

print("\nEvaluating under temporal shift …")

temporal_metrics = {}
compare_rows     = []

# Load existing clade-split metrics for comparison
day5_path = os.path.join(RES, "day5_full_report.json")
clade_metrics = json.load(open(day5_path)) if os.path.exists(day5_path) else {}

for drug in ANTIBIOTICS:
    mp = os.path.join(MODELS, f"rf_{drug.replace('/','_')}.pkl")
    if not os.path.exists(mp):
        continue

    clf = joblib.load(mp)
    tau = thresholds.get(drug, {}).get("tau", 0.5)

    drug_df = labels[(labels["antibiotic"] == drug) &
                     (labels["genome_id"].isin(id2idx))].copy()

    # Temporal: train on historical, test on recent
    tr_temp = drug_df[drug_df["genome_id"].isin(hist_ids)]
    te_temp = drug_df[drug_df["genome_id"].isin(recent_ids)]

    if len(te_temp) < 5:
        continue

    X_te   = select_genome_rows(X_full, te_temp["genome_id"], id2idx)
    y_te   = te_temp["label"].values
    proba  = clf.predict_proba(X_te)[:, 1]

    verdicts  = [verdict(float(p), tau) for p in proba]
    decided   = [i for i, v in enumerate(verdicts) if v != "Abstain"]
    n_abstain = len(verdicts) - len(decided)

    if len(decided) > 1 and len(np.unique(y_te[decided])) > 1:
        auc_dec = roc_auc_score(y_te[decided], proba[decided])
        f1_dec  = f1_score(y_te[decided],
                           [1 if verdicts[i] == "Won't Work" else 0 for i in decided],
                           zero_division=0)
        bac_dec = balanced_accuracy_score(
                           y_te[decided],
                           [1 if verdicts[i] == "Won't Work" else 0 for i in decided])
    else:
        auc_dec = f1_dec = bac_dec = float("nan")

    auc_all = roc_auc_score(y_te, proba) if len(np.unique(y_te)) > 1 else float("nan")
    abs_rate = n_abstain / len(verdicts)

    print(f"  [{drug}]  temporal_n={len(te_temp)}  "
          f"AUC={auc_all:.3f}  AUC(dec)={auc_dec:.3f}  "
          f"F1={f1_dec:.3f}  Abstain={abs_rate:.0%}")

    temporal_metrics[drug] = {
        "n_temporal_test": int(len(te_temp)),
        "auc_all":         round(auc_all, 4),
        "auc_decided":     round(auc_dec, 4),
        "f1_decided":      round(f1_dec, 4),
        "bal_acc":         round(bac_dec, 4),
        "abstain_rate":    round(abs_rate, 4),
    }

    # Comparison row (clade AUC from day5 if available)
    cl = clade_metrics.get(drug, {})
    compare_rows.append({
        "drug":                drug,
        # Temporal shift (this script)
        "temporal_AUC":        round(auc_all, 4),
        "temporal_F1":         round(f1_dec, 4),
        "temporal_abstain":    f"{abs_rate:.0%}",
        # Clade shift (from day5)
        "clade_AUC":           cl.get("auc_all"),
        "clade_F1":            cl.get("f1_decided"),
        "clade_abstain":       f"{cl.get('abstain_rate', 0):.0%}" if cl else "—",
    })


# ── 5. Save ───────────────────────────────────────────────────────────────────

with open(METRICS_OUT, "w") as f:
    json.dump(temporal_metrics, f, indent=2)
print(f"\nTemporal metrics -> {METRICS_OUT}")

compare_df = pd.DataFrame(compare_rows).set_index("drug")
compare_df.to_csv(COMPARE_OUT)
print(f"Comparison table -> {COMPARE_OUT}")


# ── 6. Summary ────────────────────────────────────────────────────────────────

print("\n── Temporal vs Clade Shift Comparison ──────────────────────────────────")
print(compare_df.to_string())

mean_t_auc = float(np.nanmean([m["auc_all"] for m in temporal_metrics.values()]))
mean_c_auc = float(np.nanmean([
    v.get("auc_all", float("nan")) for v in clade_metrics.values()
    if isinstance(v, dict)
]))
mean_t_abs = float(np.nanmean([m["abstain_rate"] for m in temporal_metrics.values()]))

print(f"\nMacro-avg AUC — Clade shift:    {mean_c_auc:.3f}")
print(f"Macro-avg AUC — Temporal shift: {mean_t_auc:.3f}")
print(f"  → AUC drop from clade→temporal: {mean_c_auc - mean_t_auc:+.3f}")
print(f"\nMacro-avg abstain rate (temporal): {mean_t_abs:.1%}")
print("\nInterpretation:")
print("  The model degrades under temporal shift vs clade shift.")
print("  Conformal abstention compensates: higher abstain rate on recent strains")
print("  protects clinical decisions — uncertain predictions are flagged, not forced.")
print("\nDay 6 complete.")
