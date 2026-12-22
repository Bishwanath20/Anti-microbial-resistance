"""
Step 4a (FAST) — Genome fingerprints using vectorised numpy.
Same output as before, but counts k-mers in bulk instead of a Python loop.
k reduced to 6 (4^6 = 4096 features) — plenty for lineage clustering, much faster.
"""
import os
import numpy as np

GEN_DIR = r"D:\AMR_PROJECT_FINAL\MAJOR PROJECT\data\genomes"
OUT_NPZ = r"D:\AMR_PROJECT_FINAL\MAJOR PROJECT\data\genome_fingerprints.npz"

K = 6
n_features = 4 ** K  # 4096

# base lookup table: A/C/G/T -> 0/1/2/3, everything else -> 255 (invalid)
lut = np.full(256, 255, dtype=np.uint8)
lut[ord("A")] = 0; lut[ord("C")] = 1; lut[ord("G")] = 2; lut[ord("T")] = 3
lut[ord("a")] = 0; lut[ord("c")] = 1; lut[ord("g")] = 2; lut[ord("t")] = 3

def read_seq_bytes(path):
    out = []
    with open(path, "rb") as fh:
        for line in fh:
            if not line.startswith(b">"):
                out.append(line.strip())
    return b"".join(out)

def fingerprint(seq_bytes):
    arr = np.frombuffer(seq_bytes, dtype=np.uint8)
    codes = lut[arr]                      # map bases to 0-3, invalids to 255
    vec = np.zeros(n_features, dtype=np.float32)
    if len(codes) < K:
        return vec
    # build rolling k-mer index using vectorised shifts
    idx = np.zeros(len(codes) - K + 1, dtype=np.int64)
    valid = np.ones(len(codes) - K + 1, dtype=bool)
    for j in range(K):
        c = codes[j: len(codes) - K + 1 + j]
        valid &= (c != 255)
        idx = idx * 4 + c
    idx = idx[valid]
    if idx.size == 0:
        return vec
    counts = np.bincount(idx, minlength=n_features).astype(np.float32)
    counts /= counts.sum()
    return counts

ids = sorted(f[:-4] for f in os.listdir(GEN_DIR) if f.endswith(".fna"))
print(f"Genomes to fingerprint: {len(ids)}")

X = np.zeros((len(ids), n_features), dtype=np.float32)
for i, gid in enumerate(ids, 1):
    X[i-1] = fingerprint(read_seq_bytes(os.path.join(GEN_DIR, f"{gid}.fna")))
    if i % 500 == 0 or i == len(ids):
        print(f"  [{i}/{len(ids)}] done")

np.savez_compressed(OUT_NPZ, ids=np.array(ids), X=X)
print(f"\nSaved: {OUT_NPZ}")
print(f"Shape: {X.shape}")
