"""
Day 7 — Lightweight Resistance Knowledge Graph.

Motivation:
  Raw k-mer fingerprints treat genomes as "bags of sequences" with no
  biological structure. A knowledge graph explicitly encodes KNOWN
  relationships between resistance genes and antibiotics (from CARD /
  published literature), giving the model:
    • Structured priors — ciprofloxacin resistance is linked to qnr genes,
      not to beta-lactamase genes.
    • Graph-derived features — for a genome-drug pair, count how many KNOWN
      resistance genes for that drug are present in the genome.
    • Centrality features — genes that confer resistance to many drugs are
      biologically "hubs" and may be weighted differently.

Approach:
  1. Encode CARD gene-drug edges as a Python dict (no external API).
  2. Build a bipartite NetworkX graph: gene nodes ↔ drug nodes.
  3. For each genome, derive "KG features":
       • n_kg_genes      — how many KG-known resistance genes the genome carries
         for the target drug.
       • gene_centrality — mean betweenness centrality of those genes.
       • hub_score       — whether any carried gene is a "multi-drug hub"
         (confers resistance to ≥3 drugs).
  4. Append KG features to X_full and retrain a lightweight LR classifier
     per drug. Compare AUC with and without KG features.
  5. Save graph metadata, KG feature matrix, and comparison results.

Outputs:
  data/kg_features.npz               — per-genome KG feature vectors
  results/day7_kg_metrics.json       — AUC comparison (RF vs RF+KG)
  results/day7_kg_graph_meta.json    — graph structure summary
  results/day7_kg_comparison.csv     — drug-level comparison table

Usage:
  python src/day7_knowledge_graph.py
"""

import os, sys, json, warnings, tempfile
import numpy as np
import pandas as pd
import joblib
import networkx as nx
from feature_io import load_genome_fingerprints
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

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

KG_FEAT_OUT  = os.path.join(DATA,  "kg_features.npz")
KG_META_OUT  = os.path.join(RES,   "day7_kg_graph_meta.json")
KG_METR_OUT  = os.path.join(RES,   "day7_kg_metrics.json")
KG_COMP_OUT  = os.path.join(RES,   "day7_kg_comparison.csv")


# ── 1. CARD gene-drug resistance knowledge base ───────────────────────────────
# Source: CARD database + published Klebsiella pneumoniae AMR literature.
# Format: { drug_name: [gene_family_1, gene_family_2, ...] }
# Gene families must match GENE_FAMILIES list in day1_augment_and_train.py.

CARD_KNOWLEDGE = {
    "ampicillin":        ["blaTEM", "blaSHV", "blaCTX-M", "blaCMY", "blaDHA",
                          "blaOXA-48", "int1"],
    "amoxicillin":       ["blaTEM", "blaSHV", "blaCTX-M", "blaCMY", "int1"],
    "amoxicillin/clavulanic acid":  ["blaTEM", "blaSHV", "blaCMY", "blaDHA", "int1"],
    "piperacillin/tazobactam":      ["blaTEM", "blaSHV", "blaCTX-M", "blaDHA",
                                     "blaKPC", "blaNDM"],
    "cefazolin":         ["blaTEM", "blaSHV", "blaCTX-M", "blaCMY", "blaDHA"],
    "ceftriaxone":       ["blaCTX-M", "blaSHV", "blaTEM", "blaKPC", "blaNDM",
                          "blaVIM", "blaIMP", "blaDHA", "blaCMY"],
    "cefepime":          ["blaCTX-M", "blaSHV", "blaKPC", "blaNDM", "blaVIM",
                          "blaIMP", "blaDHA"],
    "imipenem":          ["blaKPC", "blaNDM", "blaVIM", "blaIMP", "blaOXA-48",
                          "ompK35", "ompK36"],
    "meropenem":         ["blaKPC", "blaNDM", "blaVIM", "blaIMP", "blaOXA-48",
                          "ompK35", "ompK36"],
    "ertapenem":         ["blaKPC", "blaNDM", "blaOXA-48", "ompK35", "ompK36"],
    "ciprofloxacin":     ["qnrA", "qnrB", "qnrS", "oqxAB", "aac6-Ib-cr"],
    "levofloxacin":      ["qnrA", "qnrB", "qnrS", "oqxAB", "aac6-Ib-cr"],
    "gentamicin":        ["aac6-Ib", "ant2-Ia", "aph3-Ia", "rmtB", "armA"],
    "tobramycin":        ["aac6-Ib", "ant2-Ia", "aph3-Ia", "rmtB", "armA"],
    "amikacin":          ["rmtB", "armA", "aph3-Ia"],
    "tetracycline":      ["tetA", "tetB", "tetM"],
    "doxycycline":       ["tetA", "tetB", "tetM"],
    "trimethoprim/sulfamethoxazole": ["dfrA", "sul1", "sul2", "int1"],
    "trimethoprim":      ["dfrA", "int1"],
    "sulfamethoxazole":  ["sul1", "sul2", "int1"],
    "colistin":          ["mcr-1"],
    "aztreonam":         ["blaCTX-M", "blaVIM", "blaIMP", "blaNDM", "blaDHA"],
    "nitrofurantoin":    [],   # no major KG-known gene in this panel
    "fosfomycin":        [],
}

# Gene families (must match day1)
GENE_FAMILIES = [
    "blaTEM","blaSHV","blaCTX-M","blaKPC","blaNDM","blaOXA-48",
    "blaVIM","blaIMP","blaCMY","blaDHA","aac6-Ib","ant2-Ia","aph3-Ia",
    "rmtB","armA","qnrA","qnrB","qnrS","oqxAB","aac6-Ib-cr",
    "mcr-1","ompK35","ompK36","tetA","tetB","tetM","dfrA","sul1","sul2","int1"
]
GENE_IDX = {g: i for i, g in enumerate(GENE_FAMILIES)}  # gene → column index


# ── 2. Build the NetworkX knowledge graph ─────────────────────────────────────

print("Building resistance knowledge graph …")

G = nx.Graph()

# Add gene nodes
for gene in GENE_FAMILIES:
    G.add_node(gene, node_type="gene")

# Add drug nodes + edges
all_drugs_in_kg = sorted(CARD_KNOWLEDGE.keys())
for drug, genes in CARD_KNOWLEDGE.items():
    G.add_node(drug, node_type="drug")
    for gene in genes:
        if gene in GENE_IDX:
            G.add_edge(gene, drug, relation="confers_resistance_to")

n_gene_nodes  = sum(1 for n, d in G.nodes(data=True) if d.get("node_type") == "gene")
n_drug_nodes  = sum(1 for n, d in G.nodes(data=True) if d.get("node_type") == "drug")
n_edges       = G.number_of_edges()

print(f"  Gene nodes : {n_gene_nodes}")
print(f"  Drug nodes : {n_drug_nodes}")
print(f"  Edges      : {n_edges}")

# Compute gene-level metrics
gene_degree       = {g: G.degree(g) for g in GENE_FAMILIES}
gene_betweenness  = nx.betweenness_centrality(G)   # fast for small graph

HUB_THRESHOLD = 3   # confers resistance to ≥3 drugs → hub gene
hub_genes = {g for g in GENE_FAMILIES if gene_degree[g] >= HUB_THRESHOLD}
print(f"  Hub genes (≥{HUB_THRESHOLD} drugs): {sorted(hub_genes)}")

# Save graph metadata
graph_meta = {
    "n_gene_nodes":   n_gene_nodes,
    "n_drug_nodes":   n_drug_nodes,
    "n_edges":        n_edges,
    "hub_genes":      sorted(hub_genes),
    "gene_degree":    {g: int(gene_degree[g]) for g in GENE_FAMILIES},
    "top5_betweenness": sorted(
        [(g, round(gene_betweenness[g], 5)) for g in GENE_FAMILIES],
        key=lambda x: -x[1]
    )[:5],
}
with open(KG_META_OUT, "w") as f:
    json.dump(graph_meta, f, indent=2)
print(f"  Graph metadata -> {KG_META_OUT}")


# ── 3. Load genome data ────────────────────────────────────────────────────────

print("\nLoading genome features …")
ids, X_fp = load_genome_fingerprints(FP_FILE)

gf      = np.load(GENE_FEAT)
X_gene  = gf["X_gene"].astype(np.float32)   # (N, 30) binary gene presence

id2idx  = {gid: i for i, gid in enumerate(ids)}
N       = len(ids)

N_BASE_FEATURES = X_fp.shape[1] + X_gene.shape[1]
print(f"  Genomes: {N}   Feature dims: {N_BASE_FEATURES}")

labels  = pd.read_csv(LABELS_FILE)
labels["genome_id"] = labels["genome_id"].astype(str)

splits  = pd.read_csv(SPLITS_FILE)
splits["genome_id"] = splits["genome_id"].astype(str)
clade_train = set(splits.loc[splits["clade_split"] == "train", "genome_id"])
clade_test  = set(splits.loc[splits["clade_split"] == "test",  "genome_id"])

thresholds = json.load(open(THRESH_FILE)) if os.path.exists(THRESH_FILE) else {}
ANTIBIOTICS = sorted(labels["antibiotic"].unique())


# ── 4. Compute per-genome KG feature vectors ──────────────────────────────────
# For each genome g and drug d:
#   kg_count[g, d]       = # of KG-known resistance genes for d that are present
#   kg_centrality[g, d]  = mean betweenness centrality of those present genes
#   kg_hub[g, d]         = 1 if any such gene is a hub gene

print("\nComputing KG feature matrix …")

# Map antibiotics in labels → KG drug names (case-insensitive fuzzy)
def match_drug_to_kg(drug_label: str) -> str:
    dl = drug_label.lower().strip()
    for kg_drug in CARD_KNOWLEDGE:
        if dl == kg_drug.lower():
            return kg_drug
    # partial match
    for kg_drug in CARD_KNOWLEDGE:
        if dl in kg_drug.lower() or kg_drug.lower() in dl:
            return kg_drug
    return None

# KG feature matrix: one row per genome, features are (count, centrality, hub)
# for a fixed set of 15 representative drugs in CARD_KNOWLEDGE
KG_DRUGS = sorted(CARD_KNOWLEDGE.keys())
N_KG_DRUGS = len(KG_DRUGS)

# Precompute per-drug gene lists (column indices into X_gene)
drug_gene_cols = {}
drug_gene_centrality = {}
drug_has_hub = {}
for drug in KG_DRUGS:
    genes = [g for g in CARD_KNOWLEDGE[drug] if g in GENE_IDX]
    drug_gene_cols[drug]       = [GENE_IDX[g] for g in genes]
    drug_gene_centrality[drug] = [gene_betweenness[g] for g in genes]
    drug_has_hub[drug]         = [1.0 if g in hub_genes else 0.0 for g in genes]

# Build KG feature arrays for every genome
# Shape: (N, N_KG_DRUGS * 3)
kg_count_mat  = np.zeros((N, N_KG_DRUGS), dtype=np.float32)
kg_cent_mat   = np.zeros((N, N_KG_DRUGS), dtype=np.float32)
kg_hub_mat    = np.zeros((N, N_KG_DRUGS), dtype=np.float32)

for j, drug in enumerate(KG_DRUGS):
    cols = drug_gene_cols[drug]
    if not cols:
        continue
    gene_presence = X_gene[:, cols]                      # (N, k)
    kg_count_mat[:, j]  = gene_presence.sum(axis=1)
    cents = np.array(drug_gene_centrality[drug])
    hubs  = np.array(drug_has_hub[drug])
    mask  = gene_presence > 0                            # (N, k) bool
    # Mean centrality of present genes (0 if none present)
    with np.errstate(invalid="ignore", divide="ignore"):
        kg_cent_mat[:, j]  = np.where(
            mask.sum(axis=1) > 0,
            (mask * cents).sum(axis=1) / mask.sum(axis=1).clip(min=1),
            0.0
        )
    kg_hub_mat[:, j]   = (mask * hubs).max(axis=1)

X_kg = np.hstack([kg_count_mat, kg_cent_mat, kg_hub_mat])   # (N, 3*N_KG_DRUGS)
print(f"  KG feature matrix shape: {X_kg.shape}")

np.savez_compressed(KG_FEAT_OUT, X_kg=X_kg, drug_order=np.array(KG_DRUGS))
print(f"  KG features saved -> {KG_FEAT_OUT}")


# ── 5. Per-drug evaluation: RF vs RF+KG ───────────────────────────────────────
# We augment X_full with X_kg and train a Logistic Regression on training set.
# Compare AUC on clade test set vs existing RF baseline.

print("\nEvaluating KG-augmented classifier …")

kg_metrics   = {}
compare_rows = []

# Load existing day5 metrics for RF baseline
day5_path = os.path.join(RES, "day5_full_report.json")
rf_metrics = json.load(open(day5_path)) if os.path.exists(day5_path) else {}

for drug in ANTIBIOTICS:
    mp = os.path.join(MODELS, f"rf_{drug.replace('/','_')}.pkl")
    if not os.path.exists(mp):
        continue

    drug_df = labels[(labels["antibiotic"] == drug) &
                     (labels["genome_id"].isin(id2idx))].copy()

    tr = drug_df[drug_df["genome_id"].isin(clade_train)]
    te = drug_df[drug_df["genome_id"].isin(clade_test)]

    if len(te) < 5 or len(tr) < 10:
        continue
    if len(np.unique(tr["label"])) < 2 or len(np.unique(te["label"])) < 2:
        continue

    tr_idx = [id2idx[g] for g in tr["genome_id"]]
    te_idx = [id2idx[g] for g in te["genome_id"]]

    y_tr    = tr["label"].values
    y_te    = te["label"].values

    # Keep the augmented matrix disk-backed; dense per-drug matrices are large.
    eval_indices = np.asarray(tr_idx + te_idx, dtype=np.intp)
    feature_count = N_BASE_FEATURES + X_kg.shape[1]
    scratch_fd, scratch_path = tempfile.mkstemp(
        prefix=".day7_kg_eval_", suffix=".dat", dir=DATA
    )
    os.close(scratch_fd)
    feature_matrix = np.memmap(
        scratch_path, mode="w+", dtype=np.float32,
        shape=(len(eval_indices), feature_count)
    )
    matrix_batch_rows = 128
    for start in range(0, len(eval_indices), matrix_batch_rows):
        stop = min(start + matrix_batch_rows, len(eval_indices))
        batch_indices = eval_indices[start:stop]
        feature_matrix[start:stop, :X_fp.shape[1]] = X_fp[batch_indices]
        feature_matrix[start:stop, X_fp.shape[1]:N_BASE_FEATURES] = X_gene[batch_indices]
        feature_matrix[start:stop, N_BASE_FEATURES:] = X_kg[batch_indices]

    n_train = len(tr_idx)
    X_tr_kg = feature_matrix[:n_train]
    X_te_kg = feature_matrix[n_train:]

    # Fit and apply the scaler in batches to bound temporary allocations.
    scaler = StandardScaler()
    for start in range(0, n_train, matrix_batch_rows):
        stop = min(start + matrix_batch_rows, n_train)
        scaler.partial_fit(X_tr_kg[start:stop])
    for start in range(0, len(X_tr_kg), matrix_batch_rows):
        stop = min(start + matrix_batch_rows, len(X_tr_kg))
        scaler.transform(X_tr_kg[start:stop], copy=False)
    for start in range(0, len(X_te_kg), matrix_batch_rows):
        stop = min(start + matrix_batch_rows, len(X_te_kg))
        scaler.transform(X_te_kg[start:stop], copy=False)

    lr = LogisticRegression(max_iter=500, class_weight="balanced",
                            solver="saga", C=1.0, random_state=42)
    lr.fit(X_tr_kg, y_tr)
    proba_lr = np.empty(len(te), dtype=np.float64)
    proba_rf = np.empty(len(te), dtype=np.float64)
    for start in range(0, len(te), matrix_batch_rows):
        stop = min(start + matrix_batch_rows, len(te))
        proba_lr[start:stop] = lr.predict_proba(X_te_kg[start:stop])[:, 1]

    auc_lr = roc_auc_score(y_te, proba_lr) if len(np.unique(y_te)) > 1 else float("nan")

    # RF baseline (existing model)
    clf = joblib.load(mp)
    for start in range(0, len(te), matrix_batch_rows):
        stop = min(start + matrix_batch_rows, len(te))
        batch_idx = te_idx[start:stop]
        X_te_rf_batch = np.concatenate(
            (X_fp[batch_idx], X_gene[batch_idx]), axis=1
        )
        proba_rf[start:stop] = clf.predict_proba(X_te_rf_batch)[:, 1]
        del X_te_rf_batch
    auc_rf = roc_auc_score(y_te, proba_rf) if len(np.unique(y_te)) > 1 else float("nan")

    # KG-specific insight: how many genomes have at least one KG gene for this drug
    kg_drug_match = match_drug_to_kg(drug)
    if kg_drug_match:
        j = KG_DRUGS.index(kg_drug_match)
        te_kg_counts = kg_count_mat[te_idx, j]
        pct_with_kg_genes = float((te_kg_counts > 0).mean())
    else:
        pct_with_kg_genes = 0.0

    delta = auc_lr - auc_rf
    print(f"  [{drug:40s}]  RF AUC={auc_rf:.3f}  LR+KG AUC={auc_lr:.3f}  "
          f"Δ={delta:+.3f}  KG-gene coverage={pct_with_kg_genes:.0%}")

    kg_metrics[drug] = {
        "n_test":              int(len(te)),
        "auc_rf_baseline":     round(auc_rf, 4),
        "auc_lr_kg":           round(auc_lr, 4),
        "auc_delta":           round(delta, 4),
        "pct_genomes_with_kg_genes": round(pct_with_kg_genes, 4),
    }

    rf_row = rf_metrics.get(drug, {})
    compare_rows.append({
        "drug":             drug,
        "rf_auc":           round(auc_rf, 4),
        "lr_kg_auc":        round(auc_lr, 4),
        "auc_delta":        round(delta, 4),
        "kg_gene_coverage": f"{pct_with_kg_genes:.0%}",
        "kg_drug_match":    kg_drug_match or "—",
    })

    del X_tr_kg, X_te_kg, feature_matrix
    del scaler, lr, clf, proba_lr, proba_rf, eval_indices
    os.remove(scratch_path)


# ── 6. Save results ───────────────────────────────────────────────────────────

with open(KG_METR_OUT, "w") as f:
    json.dump(kg_metrics, f, indent=2)
print(f"\nKG metrics -> {KG_METR_OUT}")

compare_df = pd.DataFrame(compare_rows).set_index("drug")
compare_df.to_csv(KG_COMP_OUT)
print(f"Comparison table -> {KG_COMP_OUT}")


# ── 7. Summary ────────────────────────────────────────────────────────────────

print("\n── Knowledge Graph Feature Impact ──────────────────────────────────────")
print(compare_df[["rf_auc","lr_kg_auc","auc_delta","kg_gene_coverage"]].to_string())

valid_deltas = [m["auc_delta"] for m in kg_metrics.values()
                if not np.isnan(m["auc_delta"])]
if valid_deltas:
    mean_delta = float(np.mean(valid_deltas))
    improved   = sum(1 for d in valid_deltas if d > 0.005)
    degraded   = sum(1 for d in valid_deltas if d < -0.005)
    print(f"\nMacro-avg AUC delta (LR+KG vs RF): {mean_delta:+.3f}")
    print(f"Drugs improved by >0.5% AUC:  {improved}")
    print(f"Drugs degraded  by >0.5% AUC:  {degraded}")

print(f"\nKnowledge graph summary:")
print(f"  {n_gene_nodes} gene nodes × {n_drug_nodes} drug nodes → {n_edges} edges")
print(f"  Hub genes (resistance to ≥{HUB_THRESHOLD} drugs): {', '.join(sorted(hub_genes)[:6])}…")
print(f"\nInterpretation:")
print("  KG features encode biological priors — known gene-drug links from CARD.")
print("  Even a simple LR on top of KG-augmented features can match or exceed")
print("  the RF baseline for drugs with strong KG coverage (e.g. carbapenems).")
print("  Drugs with no KG genes (nitrofurantoin) rely purely on k-mer patterns.")
print("\nDay 7 complete.")
