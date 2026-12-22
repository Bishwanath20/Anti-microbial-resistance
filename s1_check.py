import pandas as pd

# ---- Load ----
path = r"D:\AMR_PROJECT_FINAL\MAJOR PROJECT\data\BVBRC_genome_amr.csv"
df = pd.read_csv(path, low_memory=False)
print("Total rows in file:", len(df))

# ---- The antibiotics we want to consider (widened set) ----
wanted = [
    "meropenem", "imipenem",                          # carbapenems
    "ciprofloxacin", "levofloxacin",                  # fluoroquinolones
    "gentamicin", "amikacin", "tobramycin",           # aminoglycosides
    "ceftazidime", "cefotaxime", "ceftriaxone", "cefepime",  # cephalosporins
    "piperacillin/tazobactam",
    "trimethoprim/sulfamethoxazole",
]

# ---- Normalise text so matching is reliable ----
df["Antibiotic"] = df["Antibiotic"].astype(str).str.strip().str.lower()
df["Resistant Phenotype"] = df["Resistant Phenotype"].astype(str).str.strip().str.title()

# ---- Keep only Resistant / Susceptible (drop Intermediate, blanks, NaN) ----
df = df[df["Resistant Phenotype"].isin(["Resistant", "Susceptible"])]

# ---- Keep only our antibiotics ----
sub = df[df["Antibiotic"].isin(wanted)].copy()

# ---- Count per antibiotic: how many strains, and the R/S balance ----
print("\n" + "=" * 72)
print(f"{'Antibiotic':<32}{'Total':>8}{'Resist':>9}{'Suscept':>9}{'%R':>7}")
print("=" * 72)

summary = []
for ab in wanted:
    rows = sub[sub["Antibiotic"] == ab]
    total = len(rows)
    if total == 0:
        print(f"{ab:<32}{'0':>8}   (not found under this spelling)")
        continue
    r = (rows["Resistant Phenotype"] == "Resistant").sum()
    s = (rows["Resistant Phenotype"] == "Susceptible").sum()
    pct_r = 100 * r / total
    print(f"{ab:<32}{total:>8}{r:>9}{s:>9}{pct_r:>6.0f}%")
    summary.append((ab, total, r, s, pct_r))

print("=" * 72)

# ---- How many UNIQUE strains (genomes) are involved ----
print("\nUnique genomes across these antibiotics:", sub["Genome ID"].nunique())

# ---- Also list ALL antibiotic names present, in case spellings differ ----
print("\n(If any drug above says 'not found', check these actual names in the file:)")
all_abx = df["Antibiotic"].value_counts()
print("Top 30 antibiotic names in the file:")
print(all_abx.head(30).to_string())