import pandas as pd

# ---- Load the raw file (last time we touch the 341 MB original) ----
raw_path = r"D:\AMR_PROJECT_FINAL\MAJOR PROJECT\data\BVBRC_genome_amr.csv"
df = pd.read_csv(raw_path, low_memory=False)
print("Raw rows:", len(df))

# ---- The 13 antibiotics we locked ----
wanted = [
    "meropenem", "imipenem",
    "ciprofloxacin", "levofloxacin",
    "gentamicin", "amikacin", "tobramycin",
    "ceftazidime", "cefotaxime", "ceftriaxone", "cefepime",
    "piperacillin/tazobactam",
    "trimethoprim/sulfamethoxazole",
]

# ---- Keep only the 3 columns we need ----
df = df[["Genome ID", "Antibiotic", "Resistant Phenotype"]].copy()

# ---- Normalise text ----
df["Antibiotic"] = df["Antibiotic"].astype(str).str.strip().str.lower()
df["Resistant Phenotype"] = df["Resistant Phenotype"].astype(str).str.strip().str.title()

# ---- Keep only Resistant / Susceptible rows ----
df = df[df["Resistant Phenotype"].isin(["Resistant", "Susceptible"])]

# ---- Keep only our 13 drugs ----
df = df[df["Antibiotic"].isin(wanted)]

# ---- Rename columns to simple names for everything downstream ----
df = df.rename(columns={
    "Genome ID": "genome_id",
    "Antibiotic": "antibiotic",
    "Resistant Phenotype": "label",
})

# ---- Convert label to 0/1 (1 = resistant, 0 = susceptible) ----
df["label"] = (df["label"] == "Resistant").astype(int)

# ---- Drop exact duplicate rows (same genome + drug + label tested twice) ----
before = len(df)
df = df.drop_duplicates(subset=["genome_id", "antibiotic"])
print(f"Dropped {before - len(df)} duplicate genome-drug rows")

# ---- Save ----
out_path = r"D:\MAJOR PROJECT\data\amr_clean.csv"
df.to_csv(out_path, index=False)

print("\nSaved:", out_path)
print("Clean rows:", len(df))
print("Unique genomes:", df["genome_id"].nunique())
print("\nRows per antibiotic:")
print(df["antibiotic"].value_counts().to_string())