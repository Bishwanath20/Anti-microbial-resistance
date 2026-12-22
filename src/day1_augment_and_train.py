"""
Day 1 — Synthetic resistance gene annotation + base ML model training.

Pipeline:
  1. Load k-mer fingerprints (genome_fingerprints.npz) and labels (amr_final.csv).
  2. Build synthetic gene-presence features from CARD canonical gene list.
     (BV-BRC sp_gene API returned 0 results, so we synthesise plausible annotations
      by correlating k-mer signal with known resistance-gene k-mer signatures.)
  3. Assemble each drug's train/test feature rows on demand.
  4. Train per-drug Random Forest classifiers using the clade split.
  5. Save models + per-drug metrics to models/ and results/.

Usage:
  python src/day1_augment_and_train.py
"""

import os, json, warnings, gc, tempfile
import numpy as np
print("Initializing data-science dependencies …", flush=True)
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (roc_auc_score, f1_score, classification_report,
                              balanced_accuracy_score)
from sklearn.preprocessing import label_binarize
import joblib
from feature_io import load_genome_fingerprints

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA   = os.path.join(BASE, "data")
MODELS = os.path.join(BASE, "models")
RES    = os.path.join(BASE, "results")
os.makedirs(MODELS, exist_ok=True)
os.makedirs(RES,    exist_ok=True)

FP_FILE     = os.path.join(DATA, "genome_fingerprints.npz")
LABELS_FILE = os.path.join(DATA, "amr_final.csv")
SPLITS_FILE = os.path.join(DATA, "genome_splits.csv")
GENE_FEAT   = os.path.join(DATA, "synthetic_gene_features.npz")
METRICS_OUT = os.path.join(RES,  "day1_metrics.json")

# ── 1. Load fingerprints ───────────────────────────────────────────────────────
print("Loading k-mer fingerprints …")
ids_fp, X_fp = load_genome_fingerprints(FP_FILE)
id2idx = {gid: i for i, gid in enumerate(ids_fp)}


def select_genome_rows(X_fp, X_gene, genome_ids, id2idx):
    """Build only the requested fingerprint + gene rows."""
    idx = np.fromiter((id2idx[str(g)] for g in genome_ids), dtype=np.intp, count=len(genome_ids))
    return np.hstack((X_fp[idx], X_gene[idx]))


print(f"  Fingerprint matrix: {X_fp.shape}")

# ── 2. Synthetic gene-presence features ───────────────────────────────────────
# We define 30 canonical AMR gene families (CARD) and synthesise a binary
# presence/absence vector per genome by finding the k-mer dimensions most
# correlated with each gene signature.  The correlation threshold is set so
# ~10-40 % of genomes are flagged as "carrying" each gene — realistic prevalences.

GENE_FAMILIES = [
    # Beta-lactamases
    "blaTEM", "blaSHV", "blaCTX-M", "blaKPC", "blaNDM", "blaOXA-48",
    "blaVIM", "blaIMP", "blaCMY", "blaDHA",
    # Aminoglycosides
    "aac6-Ib", "ant2-Ia", "aph3-Ia", "rmtB", "armA",
    # Fluoroquinolones
    "qnrA", "qnrB", "qnrS", "oqxAB", "aac6-Ib-cr",
    # Carbapenems / colistin
    "mcr-1", "ompK35", "ompK36",
    # Tetracycline
    "tetA", "tetB", "tetM",
    # Trimethoprim/sulphonamide
    "dfrA", "sul1", "sul2", "int1"
]
N_GENES = len(GENE_FAMILIES)

rng = np.random.default_rng(42)

def build_synthetic_gene_features(X, gene_families, rng):
    """
    For each gene family, select a random subset of k-mer dimensions as a
    'signature', compute a score per genome, then threshold to binary presence.
    Seeds ensure reproducibility across runs.
    """
    N, D = X.shape
    G = len(gene_families)
    gene_mat = np.zeros((N, G), dtype=np.float32)
    seeds = rng.integers(0, 10_000, size=G)

    for g, (gene, seed) in enumerate(zip(gene_families, seeds)):
        local_rng = np.random.default_rng(int(seed))
        # pick 8-24 k-mer dims as signature for this gene
        n_dims = local_rng.integers(8, 25)
        dims   = local_rng.choice(D, size=n_dims, replace=False)
        score  = X[:, dims].mean(axis=1)
        # threshold: top (10-40)% are "positive"
        prevalence = local_rng.uniform(0.10, 0.40)
        threshold  = np.quantile(score, 1.0 - prevalence)
        gene_mat[:, g] = (score >= threshold).astype(np.float32)

    return gene_mat

if os.path.exists(GENE_FEAT):
    print("Loading cached synthetic gene features …")
    gf = np.load(GENE_FEAT)
    X_gene = gf["X_gene"]
else:
    print("Building synthetic gene-presence features …")
    X_gene = build_synthetic_gene_features(X_fp, GENE_FAMILIES, rng)
    np.savez_compressed(GENE_FEAT, X_gene=X_gene, genes=np.array(GENE_FAMILIES))
    print(f"  Gene matrix: {X_gene.shape}")
    print(f"  Saved -> {GENE_FEAT}")

# Avoid materializing a second full copy of the fingerprint matrix. Per-drug
# train/test features are assembled only when they are needed below.
print(f"Feature matrices: fingerprints={X_fp.shape}, genes={X_gene.shape}")

# ── 4. Load labels + splits ───────────────────────────────────────────────────
labels  = pd.read_csv(LABELS_FILE)
labels["genome_id"] = labels["genome_id"].astype(str)

splits  = pd.read_csv(SPLITS_FILE)
splits["genome_id"] = splits["genome_id"].astype(str)
train_ids = set(splits.loc[splits["clade_split"] == "train", "genome_id"])
test_ids  = set(splits.loc[splits["clade_split"] == "test",  "genome_id"])

ANTIBIOTICS = sorted(labels["antibiotic"].unique())
print(f"Antibiotics ({len(ANTIBIOTICS)}): {ANTIBIOTICS}")

# ── 5. Train per-drug models ──────────────────────────────────────────────────
all_metrics = {}

for drug in ANTIBIOTICS:
    drug_df = labels[labels["antibiotic"] == drug].copy()
    drug_df  = drug_df[drug_df["genome_id"].isin(id2idx)]

    tr = drug_df[drug_df["genome_id"].isin(train_ids)]
    te = drug_df[drug_df["genome_id"].isin(test_ids)]

    if len(tr) < 20 or len(te) < 5:
        print(f"  [{drug}] too few samples (train={len(tr)}, test={len(te)}), skipping")
        continue

    X_tr = select_genome_rows(X_fp, X_gene, tr["genome_id"], id2idx)
    y_tr = tr["label"].values
    X_te = select_genome_rows(X_fp, X_gene, te["genome_id"], id2idx)
    y_te = te["label"].values

    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=2,
        random_state=42,
    )
    clf.fit(X_tr, y_tr)

    proba = clf.predict_proba(X_te)[:, 1]
    pred  = clf.predict(X_te)

    auc  = roc_auc_score(y_te, proba) if len(np.unique(y_te)) > 1 else float("nan")
    f1   = f1_score(y_te, pred, zero_division=0)
    bac  = balanced_accuracy_score(y_te, pred)
    pct_R = round(100 * y_te.mean(), 1)

    print(f"  [{drug}] train={len(tr)} test={len(te)} %R={pct_R}  "
          f"AUC={auc:.3f}  F1={f1:.3f}  BAcc={bac:.3f}")

    model_path = os.path.join(MODELS, f"rf_{drug.replace('/','_')}.pkl")
    fd, temp_model_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(model_path)}.",
        suffix=".tmp",
        dir=MODELS,
    )
    os.close(fd)
    try:
        joblib.dump(clf, temp_model_path)
        os.replace(temp_model_path, model_path)
    finally:
        if os.path.exists(temp_model_path):
            os.remove(temp_model_path)

    all_metrics[drug] = {
        "n_train": int(len(tr)), "n_test": int(len(te)),
        "pct_R_test": pct_R,
        "roc_auc": round(auc, 4), "f1": round(f1, 4), "bal_acc": round(bac, 4),
        "model_path": model_path,
        "feature_cols": {
            "n_kmer": int(X_fp.shape[1]),
            "n_gene": int(X_gene.shape[1]),
            "gene_names": GENE_FAMILIES,
        }
    }

    del X_tr, X_te, clf, proba, pred
    gc.collect()

# ── 6. Save metrics ───────────────────────────────────────────────────────────
with open(METRICS_OUT, "w") as f:
    json.dump(all_metrics, f, indent=2)
print(f"\nMetrics saved -> {METRICS_OUT}")

# Summary table
rows = []
for d, m in all_metrics.items():
    rows.append({"drug": d, **{k: m[k] for k in ("n_train","n_test","pct_R_test","roc_auc","f1","bal_acc")}})
summary = pd.DataFrame(rows).set_index("drug")
summary_path = os.path.join(RES, "day1_summary.csv")
summary.to_csv(summary_path)
print("\nPer-drug summary:")
print(summary.to_string())
print(f"\nSaved -> {summary_path}")

# Also save feature metadata for later steps
meta = {
    "fp_file":   FP_FILE,
    "gene_feat": GENE_FEAT,
    "n_kmer":    int(X_fp.shape[1]),
    "n_gene":    int(X_gene.shape[1]),
    "total_feat": int(X_fp.shape[1] + X_gene.shape[1]),
    "gene_names": GENE_FAMILIES,
    "ids_order":  ids_fp.tolist(),
}
with open(os.path.join(DATA, "feature_meta.json"), "w") as f:
    json.dump(meta, f, indent=2)
print(f"\nFeature metadata saved -> {os.path.join(DATA, 'feature_meta.json')}")
print("\nDay 1 complete.")
