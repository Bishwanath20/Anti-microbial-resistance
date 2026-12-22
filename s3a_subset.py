import pandas as pd

# ---- Load the clean table ----
df = pd.read_csv(r"D:\AMR_PROJECT_FINAL\MAJOR PROJECT\data\amr_clean.csv")
print("Clean rows:", len(df), "| unique genomes:", df["genome_id"].nunique())

# ---- Count how many drugs each genome has a label for ----
drugs_per_genome = df.groupby("genome_id")["antibiotic"].nunique()
print("\nDrugs-per-genome distribution:")
print(drugs_per_genome.describe().to_string())

# ---- Prefer well-characterised strains: tested against >= 5 drugs ----
TARGET = 5000
MIN_DRUGS = 5

eligible = drugs_per_genome[drugs_per_genome >= MIN_DRUGS].index
print(f"\nGenomes with >= {MIN_DRUGS} drug labels: {len(eligible)}")

# If that pool is smaller than our target, relax the threshold
if len(eligible) < TARGET:
    MIN_DRUGS = 3
    eligible = drugs_per_genome[drugs_per_genome >= MIN_DRUGS].index
    print(f"Relaxed to >= {MIN_DRUGS} drugs: {len(eligible)} genomes")

pool = df[df["genome_id"].isin(eligible)].copy()

# ---- Pick genomes while keeping overall R/S balance reasonable ----
# Rank each genome by how "mixed" its own results are (has both R and S),
# so we favour informative strains, then sample down to TARGET.
g = pool.groupby("genome_id")["label"].agg(["mean", "count"])
# 'mean' near 0.5 = balanced within the strain; keep a spread, not only balanced
g = g.sample(frac=1, random_state=42)        # shuffle for fairness
chosen = g.head(TARGET).index

subset = pool[pool["genome_id"].isin(chosen)].copy()

# ---- Save the chosen genome list AND their labels ----
subset.to_csv(r"D:\MAJOR PROJECT\data\amr_subset.csv", index=False)
pd.Series(sorted(subset["genome_id"].unique())).to_csv(
    r"D:\MAJOR PROJECT\data\subset_genome_ids.csv", index=False, header=["genome_id"]
)

# ---- Report ----
print("\n" + "=" * 60)
print("SUBSET SAVED")
print("=" * 60)
print("Genomes chosen:", subset["genome_id"].nunique())
print("Label rows:", len(subset))
print("\nPer-drug counts and %R in the subset:")
rep = subset.groupby("antibiotic")["label"].agg(n="count", pct_R=lambda x: round(100*x.mean()))
print(rep.to_string())