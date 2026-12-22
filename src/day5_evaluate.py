"""
Day 5 — Final evaluation: metrics, calibration curves, and abstention analysis.

Produces:
  results/day5_full_report.json   — comprehensive metrics per drug
  results/day5_calibration.csv    — calibration curve data (for plotting)
  results/day5_abstain_analysis.csv — breakdown of abstain cases

Usage:
  python src/day5_evaluate.py
"""

import os, json, warnings
import numpy as np
import pandas as pd
from sklearn.metrics import (roc_auc_score, f1_score, precision_score,
                              recall_score, confusion_matrix,
                              balanced_accuracy_score, brier_score_loss)
import joblib

warnings.filterwarnings("ignore")

BASE   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA   = os.path.join(BASE, "data")
MODELS = os.path.join(BASE, "models")
RES    = os.path.join(BASE, "results")
os.makedirs(RES, exist_ok=True)

FP_FILE     = os.path.join(DATA, "genome_fingerprints.npz")
GENE_FEAT   = os.path.join(DATA, "synthetic_gene_features.npz")
LABELS_FILE = os.path.join(DATA, "amr_final.csv")
SPLITS_FILE = os.path.join(DATA, "genome_splits.csv")
THRESH_FILE = os.path.join(MODELS, "conformal_thresholds.json")
PRED_FILE   = os.path.join(RES, "day2_predictions.csv")

REPORT_OUT   = os.path.join(RES, "day5_full_report.json")
CALIB_OUT    = os.path.join(RES, "day5_calibration.csv")
ABSTAIN_OUT  = os.path.join(RES, "day5_abstain_analysis.csv")
SUMMARY_OUT  = os.path.join(RES, "day5_summary.csv")

# ── Load ───────────────────────────────────────────────────────────────────────
fp   = np.load(FP_FILE)
ids  = fp["ids"].astype(str)
X_fp = fp["X"].astype(np.float32)
gf   = np.load(GENE_FEAT)
X_full = np.hstack([X_fp, gf["X_gene"].astype(np.float32)])
id2idx = {g: i for i, g in enumerate(ids)}


def select_genome_rows(X, genome_ids, id2idx):
    """Memory-stable row selection by genome id."""
    idx = np.fromiter((id2idx[str(g)] for g in genome_ids), dtype=np.intp, count=len(genome_ids))
    return X[idx]


labels = pd.read_csv(LABELS_FILE)
labels["genome_id"] = labels["genome_id"].astype(str)
splits = pd.read_csv(SPLITS_FILE)
splits["genome_id"] = splits["genome_id"].astype(str)
test_ids = set(splits.loc[splits["clade_split"] == "test", "genome_id"])

thresholds = json.load(open(THRESH_FILE)) if os.path.exists(THRESH_FILE) else {}
ANTIBIOTICS = sorted(labels["antibiotic"].unique())


def verdict(proba: float, tau: float, band: float = 0.15) -> str:
    nc = 1.0 - proba if proba >= 0.5 else proba
    if nc >= tau or abs(proba - 0.5) < band:
        return "Abstain"
    return "Won't Work" if proba >= 0.5 else "Works"


# ── Per-drug evaluation ────────────────────────────────────────────────────────
report = {}
calib_rows = []
abstain_rows = []

print("\nEvaluating per drug …")
for drug in ANTIBIOTICS:
    mp = os.path.join(MODELS, f"rf_{drug.replace('/','_')}.pkl")
    if not os.path.exists(mp):
        continue

    clf = joblib.load(mp)
    tau = thresholds.get(drug, {}).get("tau", 0.5)

    drug_df = labels[(labels["antibiotic"] == drug) &
                     (labels["genome_id"].isin(test_ids)) &
                     (labels["genome_id"].isin(id2idx))].copy()
    if len(drug_df) < 5:
        continue

    X_te = select_genome_rows(X_full, drug_df["genome_id"], id2idx)
    y_te = drug_df["label"].values
    proba = clf.predict_proba(X_te)[:, 1]

    verdicts = [verdict(float(p), tau) for p in proba]
    decided  = [i for i, v in enumerate(verdicts) if v != "Abstain"]

    # Metrics on decided subset
    if len(decided) > 0:
        y_dec  = y_te[decided]
        p_dec  = proba[decided]
        pr_dec = np.array([1 if verdicts[i] == "Won't Work" else 0 for i in decided])
        auc_dec   = roc_auc_score(y_dec, p_dec) if len(np.unique(y_dec)) > 1 else float("nan")
        f1_dec    = f1_score(y_dec, pr_dec, zero_division=0)
        prec_dec  = precision_score(y_dec, pr_dec, zero_division=0)
        rec_dec   = recall_score(y_dec, pr_dec, zero_division=0)
        bac_dec   = balanced_accuracy_score(y_dec, pr_dec)
        brier_dec = brier_score_loss(y_dec, p_dec)
    else:
        auc_dec = f1_dec = prec_dec = rec_dec = bac_dec = brier_dec = float("nan")

    # All-genome AUC (including abstained)
    auc_all = roc_auc_score(y_te, proba) if len(np.unique(y_te)) > 1 else float("nan")

    n_abs = verdicts.count("Abstain")
    n_dec = len(verdicts) - n_abs

    print(f"  [{drug}]  n={len(drug_df)}  abs={n_abs}({100*n_abs/len(drug_df):.0f}%)  "
          f"AUC(all)={auc_all:.3f}  AUC(dec)={auc_dec:.3f}  "
          f"F1={f1_dec:.3f}  Prec={prec_dec:.3f}  Rec={rec_dec:.3f}")

    report[drug] = {
        "n_test":        int(len(drug_df)),
        "n_decided":     int(n_dec),
        "n_abstained":   int(n_abs),
        "abstain_rate":  round(n_abs / len(drug_df), 4),
        "auc_all":       round(auc_all, 4),
        "auc_decided":   round(auc_dec, 4),
        "f1_decided":    round(f1_dec, 4),
        "precision":     round(prec_dec, 4),
        "recall":        round(rec_dec, 4),
        "bal_acc":       round(bac_dec, 4),
        "brier_score":   round(brier_dec, 4),
        "tau":           thresholds.get(drug, {}).get("tau"),
    }

    # Calibration curve (10 bins)
    bin_edges = np.linspace(0, 1, 11)
    for b in range(10):
        mask = (proba >= bin_edges[b]) & (proba < bin_edges[b+1])
        if mask.sum() == 0:
            continue
        calib_rows.append({
            "drug":        drug,
            "bin_center":  round((bin_edges[b] + bin_edges[b+1]) / 2, 2),
            "mean_proba":  round(proba[mask].mean(), 4),
            "frac_pos":    round(y_te[mask].mean(), 4),
            "n_samples":   int(mask.sum()),
        })

    # Abstain breakdown
    for gid, true_y, p, v in zip(drug_df["genome_id"], y_te, proba, verdicts):
        if v == "Abstain":
            abstain_rows.append({
                "genome_id":  gid,
                "drug":       drug,
                "proba_R":    round(float(p), 4),
                "true_label": int(true_y),
                "near_boundary": abs(float(p) - 0.5) < 0.2,
            })

# ── Save outputs ──────────────────────────────────────────────────────────────
with open(REPORT_OUT, "w") as f:
    json.dump(report, f, indent=2)
print(f"\nFull report -> {REPORT_OUT}")

pd.DataFrame(calib_rows).to_csv(CALIB_OUT, index=False)
print(f"Calibration data -> {CALIB_OUT}")

pd.DataFrame(abstain_rows).to_csv(ABSTAIN_OUT, index=False)
print(f"Abstain analysis -> {ABSTAIN_OUT}")

# Summary table
summary_rows = []
for d, m in report.items():
    summary_rows.append({
        "drug":         d,
        "n_test":       m["n_test"],
        "abstain_%":    f"{m['abstain_rate']:.0%}",
        "AUC_all":      m["auc_all"],
        "AUC_decided":  m["auc_decided"],
        "F1":           m["f1_decided"],
        "Precision":    m["precision"],
        "Recall":       m["recall"],
    })
summary_df = pd.DataFrame(summary_rows).set_index("drug")
summary_df.to_csv(SUMMARY_OUT)
print(f"Summary table -> {SUMMARY_OUT}")

print("\n── Final Summary ─────────────────────────────────────────────────────")
print(summary_df.to_string())

mean_auc      = np.nanmean([m["auc_all"] for m in report.values()])
mean_abs_rate = np.nanmean([m["abstain_rate"] for m in report.values()])
mean_f1       = np.nanmean([m["f1_decided"] for m in report.values()])
print(f"\nMacro-avg AUC (all):       {mean_auc:.3f}")
print(f"Macro-avg F1  (decided):   {mean_f1:.3f}")
print(f"Macro-avg abstain rate:    {mean_abs_rate:.1%}")
print("\nDay 5 complete. Evaluation finished.")
