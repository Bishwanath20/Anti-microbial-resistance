"""
Day 2 — Conformal Prediction with calibrated abstention.

Core concept: "Knowing When Not to Prescribe"
  • Works      — model is confident the drug will work (predict Susceptible with high confidence)
  • Won't Work — model is confident the drug will fail (predict Resistant with high confidence)
  • Abstain    — model is uncertain; flag for expert human review

Implementation:
  1. Load calibration split from clade-held-out test genomes.
  2. Compute nonconformity scores on a calibration set (80% of test).
  3. Determine coverage thresholds at desired confidence level (α = 0.10 → 90% coverage).
  4. Apply to evaluation set (remaining 20% of test).
  5. Assign verdict: Works / Won't Work / Abstain.
  6. Save calibrated thresholds, predictions, and metrics.

Usage:
  python src/day2_conformal_abstention.py
"""

import os, json, warnings
import numpy as np
import pandas as pd
import joblib

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA   = os.path.join(BASE, "data")
MODELS = os.path.join(BASE, "models")
RES    = os.path.join(BASE, "results")
os.makedirs(RES, exist_ok=True)

FP_FILE     = os.path.join(DATA, "genome_fingerprints.npz")
GENE_FEAT   = os.path.join(DATA, "synthetic_gene_features.npz")
LABELS_FILE = os.path.join(DATA, "amr_final.csv")
SPLITS_FILE = os.path.join(DATA, "genome_splits.csv")
META_FILE   = os.path.join(DATA, "feature_meta.json")

CONF_OUT    = os.path.join(MODELS, "conformal_thresholds.json")
PRED_OUT    = os.path.join(RES,    "day2_predictions.csv")
METRICS_OUT = os.path.join(RES,    "day2_metrics.json")

# Confidence level: 1 - α
ALPHA = 0.10  # 90% marginal coverage guarantee


# ── Helpers ────────────────────────────────────────────────────────────────────

def nonconformity_score(proba_pos: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Standard RAPS-style nonconformity score:
      s_i = 1 - proba(true class)
    """
    scores = np.where(y == 1, 1.0 - proba_pos, proba_pos)
    return scores.astype(np.float64)


def calibrate_threshold(cal_scores: np.ndarray, alpha: float = 0.10) -> float:
    """
    Conformal prediction quantile: q = ceil((n+1)(1-α))/n  quantile of cal_scores.
    Returns the threshold τ.
    """
    n   = len(cal_scores)
    lvl = np.ceil((n + 1) * (1.0 - alpha)) / n
    lvl = min(lvl, 1.0)
    tau = float(np.quantile(cal_scores, lvl))
    return tau


def verdict(proba_pos: float, tau: float,
            abstain_band: float = 0.15) -> str:
    """
    Decision rule:
      nonconformity < τ → prediction set is a singleton → confident
        proba ≥ 0.5  → Won't Work (Resistant)
        proba < 0.5  → Works (Susceptible)
      nonconformity ≥ τ → uncertain → Abstain
    Additionally, proba in (0.5±abstain_band) → Abstain regardless.
    """
    nc = 1.0 - proba_pos if proba_pos >= 0.5 else proba_pos
    if nc >= tau or abs(proba_pos - 0.5) < abstain_band:
        return "Abstain"
    return "Won't Work" if proba_pos >= 0.5 else "Works"


# ── Load features ──────────────────────────────────────────────────────────────
print("Loading features …")
fp   = np.load(FP_FILE)
ids_fp = fp["ids"].astype(str)
X_fp   = fp["X"].astype(np.float32)

gf     = np.load(GENE_FEAT)
X_gene = gf["X_gene"].astype(np.float32)

X_full = np.hstack([X_fp, X_gene])
id2idx = {gid: i for i, gid in enumerate(ids_fp)}
print(f"  Features: {X_full.shape}")

# ── Load labels + splits ───────────────────────────────────────────────────────
labels = pd.read_csv(LABELS_FILE)
labels["genome_id"] = labels["genome_id"].astype(str)

splits = pd.read_csv(SPLITS_FILE)
splits["genome_id"] = splits["genome_id"].astype(str)
test_ids = set(splits.loc[splits["clade_split"] == "test", "genome_id"])


def select_genome_rows(X, genome_ids, id2idx):
    """Memory-stable row selection by genome id."""
    idx = np.fromiter((id2idx[str(g)] for g in genome_ids), dtype=np.intp, count=len(genome_ids))
    return X[idx]


ANTIBIOTICS = sorted(labels["antibiotic"].unique())

# ── Per-drug conformal calibration + evaluation ────────────────────────────────
all_thresholds = {}
all_preds      = []
all_metrics    = {}

for drug in ANTIBIOTICS:
    model_path = os.path.join(MODELS, f"rf_{drug.replace('/','_')}.pkl")
    if not os.path.exists(model_path):
        continue

    clf = joblib.load(model_path)

    drug_df = labels[(labels["antibiotic"] == drug) &
                     (labels["genome_id"].isin(test_ids)) &
                     (labels["genome_id"].isin(id2idx))].copy()
    if len(drug_df) < 10:
        continue

    # Shuffle and split test set → 80% calibration, 20% evaluation
    drug_df = drug_df.sample(frac=1, random_state=42)
    n_cal   = int(0.80 * len(drug_df))
    cal_df  = drug_df.iloc[:n_cal]
    eval_df = drug_df.iloc[n_cal:]

    X_cal = select_genome_rows(X_full, cal_df["genome_id"], id2idx)
    y_cal = cal_df["label"].values
    X_ev  = select_genome_rows(X_full, eval_df["genome_id"], id2idx)
    y_ev  = eval_df["label"].values

    # Calibrate
    proba_cal = clf.predict_proba(X_cal)[:, 1]
    nc_cal    = nonconformity_score(proba_cal, y_cal)
    tau       = calibrate_threshold(nc_cal, ALPHA)
    all_thresholds[drug] = {"tau": tau, "alpha": ALPHA, "n_cal": int(n_cal)}

    # Evaluate
    proba_ev = clf.predict_proba(X_ev)[:, 1]

    verdicts = [verdict(float(p), tau) for p in proba_ev]
    preds    = [1 if v == "Won't Work" else 0 for v in verdicts]

    n_works    = verdicts.count("Works")
    n_wontwk   = verdicts.count("Won't Work")
    n_abstain  = verdicts.count("Abstain")
    abstain_rt = n_abstain / len(verdicts)

    # Coverage: among non-abstained, how often is the true label in the prediction set?
    decided_mask = np.array([v != "Abstain" for v in verdicts])
    if decided_mask.sum() > 0:
        correct = sum(
            (verdicts[i] == "Works"      and y_ev[i] == 0) or
            (verdicts[i] == "Won't Work" and y_ev[i] == 1)
            for i in range(len(verdicts)) if verdicts[i] != "Abstain"
        )
        coverage = correct / decided_mask.sum()
    else:
        coverage = float("nan")

    print(f"  [{drug}]  τ={tau:.3f}  "
          f"Works={n_works} Won'tWork={n_wontwk} Abstain={n_abstain} ({abstain_rt:.0%})  "
          f"Coverage={coverage:.3f}")

    for gid, true_y, pred_proba, v in zip(
            eval_df["genome_id"], y_ev, proba_ev, verdicts):
        all_preds.append({
            "genome_id":    gid,
            "antibiotic":   drug,
            "true_label":   int(true_y),
            "proba_R":      round(float(pred_proba), 4),
            "verdict":      v,
        })

    all_metrics[drug] = {
        "tau":           round(tau, 4),
        "n_cal":         int(n_cal),
        "n_eval":        int(len(eval_df)),
        "n_works":       n_works,
        "n_wont_work":   n_wontwk,
        "n_abstain":     n_abstain,
        "abstain_rate":  round(abstain_rt, 4),
        "coverage":      round(coverage, 4) if not np.isnan(coverage) else None,
    }

# ── Save outputs ──────────────────────────────────────────────────────────────
with open(CONF_OUT, "w") as f:
    json.dump(all_thresholds, f, indent=2)
print(f"\nConformal thresholds -> {CONF_OUT}")

pred_df = pd.DataFrame(all_preds)
pred_df.to_csv(PRED_OUT, index=False)
print(f"Predictions -> {PRED_OUT}")

with open(METRICS_OUT, "w") as f:
    json.dump(all_metrics, f, indent=2)
print(f"Metrics -> {METRICS_OUT}")

# ── Summary ────────────────────────────────────────────────────────────────────
print("\n── Conformal Abstention Summary ──────────────────────────────────────")
rows = []
for d, m in all_metrics.items():
    rows.append({
        "drug":          d,
        "tau":           m["tau"],
        "abstain_rate":  f"{m['abstain_rate']:.0%}",
        "coverage":      m.get("coverage"),
        "n_eval":        m["n_eval"],
    })
print(pd.DataFrame(rows).set_index("drug").to_string())
print("\nDay 2 complete. Core abstention logic ready.")


# ── Inference helper (used by Day 3 & n8n) ────────────────────────────────────

def predict_single(genome_id: str, drug: str,
                   X_full: np.ndarray, id2idx: dict,
                   models_dir: str = MODELS) -> dict:
    """
    Public API: given a genome_id and drug name, return verdict + probability.
    Returns dict: {genome_id, drug, proba_R, verdict, confidence}
    """
    model_path = os.path.join(models_dir, f"rf_{drug.replace('/','_')}.pkl")
    thresh_path = os.path.join(models_dir, "conformal_thresholds.json")

    if not os.path.exists(model_path) or genome_id not in id2idx:
        return {"genome_id": genome_id, "drug": drug,
                "proba_R": None, "verdict": "Abstain",
                "confidence": 0.0, "reason": "model or genome not found"}

    clf     = joblib.load(model_path)
    thresholds = json.load(open(thresh_path))
    tau     = thresholds.get(drug, {}).get("tau", 0.5)

    x   = X_full[id2idx[genome_id]].reshape(1, -1)
    p   = float(clf.predict_proba(x)[0, 1])
    v   = verdict(p, tau)
    conf = abs(p - 0.5) * 2     # 0=max uncertainty, 1=max confidence

    return {"genome_id": genome_id, "drug": drug,
            "proba_R": round(p, 4), "verdict": v,
            "confidence": round(conf, 4)}
