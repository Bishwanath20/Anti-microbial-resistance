"""
Step 4b — KMeans clade-based train/test split.

Clusters genomes by k-mer fingerprint, holds out lineage 9 (~20%) as the
test set. This simulates a real phylogenetic distribution shift.

Run AFTER step4a_fingerprint.py.
"""
import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# ---- Paths ----
DATA_DIR  = r"D:\AMR_PROJECT_FINAL\MAJOR PROJECT\data"
FP_FILE   = os.path.join(DATA_DIR, "genome_fingerprints.npz")
OUT_FILE  = os.path.join(DATA_DIR, "genome_splits.csv")

N_LINEAGES    = 10
TEST_FRACTION = 0.20
MIN_LINEAGE   = 20
SEED          = 42

# ---- Load fingerprints ----
fp  = np.load(FP_FILE)
ids = fp["ids"].astype(str)
X   = fp["X"].astype(np.float32)
print(f"Fingerprint matrix: {X.shape}")

# ---- Reduce to 50 PCs for clustering ----
pca  = PCA(n_components=50, random_state=SEED)
X_pc = pca.fit_transform(X)
print(f"PCA variance explained: {pca.explained_variance_ratio_.sum():.3f}")

# ---- KMeans clustering ----
km = KMeans(n_clusters=N_LINEAGES, n_init=10, random_state=SEED)
km.fit(X_pc)
lineages = km.labels_

# ---- Pick held-out lineage ----
lin_counts = {lin: (lineages == lin).sum() for lin in range(N_LINEAGES)}
real_lins  = [lin for lin, n in lin_counts.items() if n >= MIN_LINEAGE]
print(f"\nLineage sizes: {lin_counts}")
print(f"Real lineages (>= {MIN_LINEAGE}): {real_lins}")

# Hold out the lineage closest to TEST_FRACTION of the total
target_n = int(TEST_FRACTION * len(ids))
test_lin = min(real_lins, key=lambda l: abs(lin_counts[l] - target_n))
print(f"\nHeld-out (test) lineage: {test_lin}  ({lin_counts[test_lin]} genomes)")

# ---- Build splits ----
rng          = np.random.default_rng(SEED)
random_mask  = rng.random(len(ids)) < TEST_FRACTION

df = pd.DataFrame({
    "genome_id":    ids,
    "lineage":      lineages,
    "clade_split":  ["test" if l == test_lin else "train" for l in lineages],
    "random_split": ["test" if m else "train" for m in random_mask],
})

df.to_csv(OUT_FILE, index=False)
print(f"\nSaved -> {OUT_FILE}")
print(df["clade_split"].value_counts())
