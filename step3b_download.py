"""
Step 3b — Download genome DNA (.fna) for the 5,000 subset strains.
Uses the BV-BRC data API (the route confirmed working).

Safe to stop and re-run: already-downloaded genomes are skipped.
One at a time, polite pause, retries on failure, logs any that fail.
"""

import os
import time
import pandas as pd
import urllib.request

# ---- Paths ----
ID_FILE  = r"D:\AMR_PROJECT_FINAL\MAJOR PROJECT\data\subset_genome_ids.csv"
OUT_DIR  = r"D:\AMR_PROJECT_FINAL\MAJOR PROJECT\data\genomes"
LOG_FILE = r"D:\AMR_PROJECT_FINAL\MAJOR PROJECT\data\download_failed.csv"
os.makedirs(OUT_DIR, exist_ok=True)

# ---- The working endpoint: BV-BRC data API, returns FASTA ----
API = ("https://www.bv-brc.org/api/genome_sequence/"
       "?eq(genome_id,{gid})&http_accept=application/dna+fasta&limit(10000)")

PAUSE = 0.5
MAX_RETRIES = 3

ids = pd.read_csv(ID_FILE)["genome_id"].astype(str).tolist()
print(f"Genomes to fetch: {len(ids)}")

def fetch(gid):
    url = API.format(gid=gid)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return r.read()

done = skipped = 0
failed = []

for i, gid in enumerate(ids, 1):
    out_path = os.path.join(OUT_DIR, f"{gid}.fna")

    # Resume: skip if already a valid, non-trivial file
    if os.path.exists(out_path) and os.path.getsize(out_path) > 1000:
        skipped += 1
        if i % 100 == 0 or i == len(ids):
            print(f"[{i}/{len(ids)}] downloaded={done} skipped={skipped} failed={len(failed)}")
        continue

    ok = False
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            data = fetch(gid)
            # valid FASTA = non-empty and starts with '>'
            if data and len(data) > 1000 and data[:1] == b">":
                tmp = out_path + ".part"
                with open(tmp, "wb") as f:
                    f.write(data)
                os.replace(tmp, out_path)
                ok = True
                break
            else:
                raise ValueError(f"empty/invalid ({len(data) if data else 0} bytes)")
        except Exception as e:
            last = str(e)
            if attempt < MAX_RETRIES:
                time.sleep(3 * attempt)   # back off and retry
    if ok:
        done += 1
    else:
        failed.append((gid, last))

    if i % 100 == 0 or i == len(ids):
        print(f"[{i}/{len(ids)}] downloaded={done} skipped={skipped} failed={len(failed)}")
    time.sleep(PAUSE)

# ---- Log failures for a later retry pass ----
if failed:
    pd.DataFrame(failed, columns=["genome_id", "error"]).to_csv(LOG_FILE, index=False)
    print(f"\n{len(failed)} failed — logged to {LOG_FILE}. Re-run this script to retry them.")
else:
    print("\nAll genomes downloaded, no failures.")

n = len([f for f in os.listdir(OUT_DIR) if f.endswith('.fna')])
print(f"Valid .fna files in {OUT_DIR}: {n}")
