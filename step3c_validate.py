"""
Step 3c — Validate downloaded genomes and align the label file to them.
1. Check every .fna is real FASTA (starts with '>', has sequence).
2. Keep only labels whose genome actually downloaded.
3. Save the aligned label file for all later steps.
"""
import os
import pandas as pd

GEN_DIR    = r"D:\AMR_PROJECT_FINAL\MAJOR PROJECT\data\genomes"
SUBSET_CSV = r"D:\AMR_PROJECT_FINAL\MAJOR PROJECT\data\amr_subset.csv"
OUT_CSV    = r"D:\AMR_PROJECT_FINAL\MAJOR PROJECT\data\amr_final.csv"
GOODIDS    = r"D:\AMR_PROJECT_FINAL\MAJOR PROJECT\data\genomes_valid.csv"

# ---- 1. Validate each .fna ----
files = [f for f in os.listdir(GEN_DIR) if f.endswith(".fna")]
print(f"Files on disk: {len(files)}")

valid_ids, bad = [], []
for f in files:
    path = os.path.join(GEN_DIR, f)
    gid = f[:-4]  # strip .fna
    try:
        if os.path.getsize(path) < 1000:
            bad.append((gid, "too small")); continue
        with open(path, "r", errors="ignore") as fh:
            first = fh.readline()
            # read a little of the body to confirm there's sequence
            body = fh.read(200)
        if not first.startswith(">") or len(body.strip()) < 50:
            bad.append((gid, "not valid FASTA")); continue
        valid_ids.append(gid)
    except Exception as e:
        bad.append((gid, str(e)))

print(f"Valid genomes: {len(valid_ids)}")
print(f"Bad/corrupt:   {len(bad)}")
if bad:
    print("  examples:", bad[:5])

# ---- 2. Align labels to genomes we actually have ----
df = pd.read_csv(SUBSET_CSV)
df["genome_id"] = df["genome_id"].astype(str)
valid_set = set(valid_ids)

before = df["genome_id"].nunique()
df = df[df["genome_id"].isin(valid_set)].copy()
after = df["genome_id"].nunique()

print(f"\nLabel genomes before align: {before}")
print(f"Label genomes after align:  {after}")
print(f"Label rows kept: {len(df)}")

# ---- 3. Save ----
df.to_csv(OUT_CSV, index=False)
pd.Series(sorted(valid_set)).to_csv(GOODIDS, index=False, header=["genome_id"])

print(f"\nSaved aligned labels -> {OUT_CSV}")
print(f"Saved valid ID list  -> {GOODIDS}")

print("\nPer-drug counts in final set:")
rep = df.groupby("antibiotic")["label"].agg(n="count", pct_R=lambda x: round(100*x.mean()))
print(rep.to_string())
