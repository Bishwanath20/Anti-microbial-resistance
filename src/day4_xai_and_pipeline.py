"""
Day 4 — XAI attribution + full end-to-end inference pipeline.

Steps:
  1. SHAP feature importance for each drug model.
  2. Map top k-mer features back to nucleotide patterns.
  3. Map top gene features to resistance gene names.
  4. Build a single-genome inference function: genome_id → full report.
  5. Batch inference demo on all test genomes.

Usage:
  python src/day4_xai_and_pipeline.py
"""

import os, sys, json, warnings, time
import numpy as np
import pandas as pd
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
XAI_OUT     = os.path.join(RES, "day4_xai_importance.json")
BATCH_OUT   = os.path.join(RES, "day4_batch_predictions.csv")


# ── k-mer index → nucleotide sequence ─────────────────────────────────────────
K = 6
BASES = "ACGT"

def idx_to_kmer(idx: int, k: int = K) -> str:
    seq = []
    for _ in range(k):
        seq.append(BASES[idx % 4])
        idx //= 4
    return "".join(reversed(seq))

# Build reverse map once
KMER_STRINGS = [idx_to_kmer(i) for i in range(4**K)]


# ── Load data ──────────────────────────────────────────────────────────────────
print("Loading features …")
fp   = np.load(FP_FILE)
ids  = fp["ids"].astype(str)
X_fp = fp["X"].astype(np.float32)

gf      = np.load(GENE_FEAT)
X_gene  = gf["X_gene"].astype(np.float32)
gene_names = list(gf["genes"].astype(str))

id2idx = {gid: i for i, gid in enumerate(ids)}

labels = pd.read_csv(LABELS_FILE)
labels["genome_id"] = labels["genome_id"].astype(str)

splits = pd.read_csv(SPLITS_FILE)
splits["genome_id"] = splits["genome_id"].astype(str)
test_ids = set(splits.loc[splits["clade_split"] == "test", "genome_id"])

if os.path.exists(THRESH_FILE):
    with open(THRESH_FILE) as f:
        thresholds = json.load(f)
else:
    thresholds = {}

ANTIBIOTICS = sorted(labels["antibiotic"].unique())

# Feature names list
feat_names = KMER_STRINGS + gene_names   # length 4126


# ── SHAP importance (tree-based, fast) ────────────────────────────────────────

_MODEL_CACHE_DRUG = None
_MODEL_CACHE = None
_IMPORTANCE_CACHE = {}


def load_model(drug: str):
    """Keep only the currently used model resident during batch inference."""
    global _MODEL_CACHE_DRUG, _MODEL_CACHE
    if _MODEL_CACHE_DRUG != drug:
        mp = os.path.join(MODELS, f"rf_{drug.replace('/','_')}.pkl")
        for attempt in range(4):
            try:
                _MODEL_CACHE = joblib.load(mp)
                break
            except PermissionError as exc:
                if attempt == 3:
                    raise PermissionError(
                        f"Cannot read model file {mp!r}. Check that it is not "
                        "being replaced by another process and that this account "
                        "has read permission."
                    ) from exc
                time.sleep(0.5 * (attempt + 1))
        _MODEL_CACHE_DRUG = drug
    return _MODEL_CACHE


def streaming_feature_importances(clf):
    """Average tree importances without allocating a trees-by-features array."""
    trees = [tree for tree in clf.estimators_ if tree.tree_.node_count > 1]
    if not trees:
        return np.zeros(clf.n_features_in_, dtype=np.float64)

    mean_importances = np.zeros(clf.n_features_in_, dtype=np.float64)
    for tree in trees:
        mean_importances += tree.tree_.compute_feature_importances(normalize=True)
    mean_importances /= len(trees)
    total = mean_importances.sum()
    if total:
        mean_importances /= total
    return mean_importances


def get_feature_importance(imp: np.ndarray, top_n: int = 20):
    """Returns (feature_idx, importance) sorted descending."""
    top = np.argsort(imp)[::-1][:top_n]
    return [(int(i), float(imp[i])) for i in top]


def importance_to_human(ranked: list) -> list:
    """Converts (idx, score) pairs to human-readable labels."""
    out = []
    for idx, score in ranked:
        if idx < len(KMER_STRINGS):
            label = f"kmer:{KMER_STRINGS[idx]}"
            kind  = "k-mer"
        else:
            g_idx = idx - len(KMER_STRINGS)
            label = f"gene:{gene_names[g_idx]}" if g_idx < len(gene_names) else f"feat_{idx}"
            kind  = "resistance_gene"
        out.append({"feature": label, "kind": kind, "importance": round(score, 6)})
    return out


print("\nComputing feature importance per drug …")
xai_all = {}
for drug in ANTIBIOTICS:
    mp = os.path.join(MODELS, f"rf_{drug.replace('/','_')}.pkl")
    if not os.path.exists(mp):
        continue
    clf     = load_model(drug)
    importance = streaming_feature_importances(clf)
    _IMPORTANCE_CACHE[drug] = importance
    ranked  = get_feature_importance(importance, top_n=20)
    human   = importance_to_human(ranked)
    xai_all[drug] = human

    top3 = ", ".join(h["feature"] for h in human[:3])
    print(f"  [{drug}] top features: {top3}")

with open(XAI_OUT, "w") as f:
    json.dump(xai_all, f, indent=2)
print(f"\nXAI importance saved -> {XAI_OUT}")


# ── Full inference function ────────────────────────────────────────────────────

def infer_genome(genome_id: str, drug: str,
                 X_fp: np.ndarray = X_fp,
                 X_gene: np.ndarray = X_gene,
                 id2idx: dict       = id2idx,
                 top_features: int  = 5) -> dict:
    """
    Single-genome, single-drug inference with explanation.

    Returns:
      genome_id, drug, proba_R, verdict, confidence,
      top_features: [{ feature, kind, importance }],
      explanation: human-readable string
    """
    mp = os.path.join(MODELS, f"rf_{drug.replace('/','_')}.pkl")
    if not os.path.exists(mp) or genome_id not in id2idx:
        return {
            "genome_id": genome_id, "drug": drug,
            "verdict": "Abstain", "proba_R": None,
            "confidence": 0.0, "reason": "model or genome not found",
            "top_features": []
        }

    clf = load_model(drug)
    tau = thresholds.get(drug, {}).get("tau", 0.5)

    genome_idx = id2idx[genome_id]
    x_flat = np.hstack((X_fp[genome_idx], X_gene[genome_idx]))
    x      = x_flat.reshape(1, -1)
    proba  = float(clf.predict_proba(x)[0, 1])
    nc     = 1.0 - proba if proba >= 0.5 else proba
    conf   = abs(proba - 0.5) * 2

    ABSTAIN_BAND = 0.15
    if nc >= tau or abs(proba - 0.5) < ABSTAIN_BAND:
        v = "Abstain"
    else:
        v = "Won't Work" if proba >= 0.5 else "Works"

    # Feature attribution: use model importance weighted by genome's feature values
    imp     = _IMPORTANCE_CACHE.get(drug)
    if imp is None:
        imp = streaming_feature_importances(clf)
        _IMPORTANCE_CACHE[drug] = imp
    weighted = imp * x_flat
    top_idx  = np.argsort(weighted)[::-1][:top_features]
    top_feat = importance_to_human([(i, float(weighted[i])) for i in top_idx])

    # Human explanation
    if v == "Works":
        expl = (f"The model predicts this strain is SUSCEPTIBLE to {drug} "
                f"(p(R)={proba:.2f}). Key drivers: {', '.join(h['feature'] for h in top_feat[:3])}.")
    elif v == "Won't Work":
        expl = (f"The model predicts RESISTANCE to {drug} "
                f"(p(R)={proba:.2f}). Key resistance indicators: "
                f"{', '.join(h['feature'] for h in top_feat[:3])}.")
    else:
        expl = (f"The model is uncertain about {drug} (p(R)={proba:.2f}, confidence={conf:.2f}). "
                f"Flagged for expert review.")

    return {
        "genome_id":    genome_id,
        "drug":         drug,
        "proba_R":      round(proba, 4),
        "verdict":      v,
        "confidence":   round(conf, 4),
        "top_features": top_feat,
        "explanation":  expl,
    }


# ── Batch inference on test set ───────────────────────────────────────────────

print("\nRunning batch inference on test genomes …")
test_genome_list = sorted(test_ids & id2idx.keys())[:50]  # demo: first 50 (fast)

rows = []
for drug in ANTIBIOTICS:
    for gid in test_genome_list:
        res = infer_genome(gid, drug)
        rows.append({
            "genome_id":  res["genome_id"],
            "antibiotic": res["drug"],
            "proba_R":    res["proba_R"],
            "verdict":    res["verdict"],
            "confidence": res["confidence"],
        })

batch_df = pd.DataFrame(rows)
batch_df.to_csv(BATCH_OUT, index=False)
print(f"Batch predictions saved -> {BATCH_OUT}")

# Verdict distribution
print("\nVerdict distribution across all drug/genome pairs:")
print(batch_df["verdict"].value_counts().to_string())
print(f"\nAbstain rate: {(batch_df['verdict']=='Abstain').mean():.1%}")

# Demo single-genome report
demo_gid = test_genome_list[0]
print(f"\n-- Demo report for {demo_gid} ------------------------------------------")
for drug in ANTIBIOTICS[:4]:
    r = infer_genome(demo_gid, drug)
    print(f"  {drug:35s}  [{r['verdict']:12s}]  p(R)={r.get('proba_R','?')}  "
          f"conf={r['confidence']}  |  {r['explanation'][:80]}…")

print("\nDay 4 complete.")
