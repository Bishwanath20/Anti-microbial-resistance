# Knowing When Not to Prescribe
### Calibrated Abstention for Genomic Antimicrobial Resistance Prediction

---

## Project Overview

Predict antimicrobial resistance (AMR) from whole-genome sequencing (WGS) data for *Klebsiella pneumoniae*, with a key innovation: the model **knows when not to predict**.

Instead of always outputting "Resistant" or "Susceptible", the system produces three verdicts:

| Verdict | Meaning |
|---------|---------|
| ✅ **Works** | Drug is predicted susceptible — high confidence |
| ❌ **Won't Work** | Drug is predicted resistant — high confidence |
| ⚠️ **Abstain** | Model is uncertain — route to expert review |

---

## Architecture

```
Genome .fna files
       │
       ▼
Step 3: Download (BV-BRC API)
       │
       ▼
Step 4a: K-mer fingerprinting  (k=6, 4096 features)
       │
       ▼
Step 4b: Clade-based splits (KMeans lineages, hold out lineage 9)
       │
       ▼
Day 1:  Synthetic gene annotation + Random Forest per drug
       │
       ▼
Day 2:  Conformal prediction calibration → Works/Won't Work/Abstain
       │
       ├──► Decided: Works / Won't Work (go to prescriber)
       │
       └──► Abstain ─► Day 3: Expert review CSV
                              │
                              └──► retrain_trigger.json ─► n8n automation
```

---

## Folder Structure

```
Major Project/
├── data/
│   ├── amr_final.csv              # 46,565 label rows (4,549 genomes × 13 drugs)
│   ├── genome_fingerprints.npz    # (4549, 4096) k-mer feature matrix
│   ├── genome_splits.csv          # train/test clade assignments
│   ├── synthetic_gene_features.npz # (4549, 30) gene presence/absence
│   ├── expert_labels.csv          # expert-reviewed abstain cases (grows over time)
│   └── retrain_trigger.json       # written when ≥50 new expert labels exist
├── src/
│   ├── run_all.py                 # ← run this to execute everything
│   ├── day1_augment_and_train.py
│   ├── day2_conformal_abstention.py
│   ├── day3_review_loop.py
│   ├── day4_xai_and_pipeline.py
│   └── day5_evaluate.py
├── models/
│   ├── rf_<drug>.pkl              # per-drug Random Forest
│   └── conformal_thresholds.json  # per-drug calibrated τ values
├── results/
│   ├── day1_summary.csv
│   ├── day2_predictions.csv
│   ├── day4_batch_predictions.csv
│   ├── day5_summary.csv
│   └── *.png                      # plots
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_model_training.ipynb
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies
```bash
# From Major Project\ folder
pip install -r requirements.txt
```

### 2. Make sure your data files exist
```
data\amr_final.csv
data\genome_fingerprints.npz
data\genome_splits.csv
```
*(These were produced by steps 1–4 earlier in the pipeline.)*

### 3. Run the full pipeline
```bash
python src\run_all.py
```

Or run each day individually:
```bash
python src\day1_augment_and_train.py
python src\day2_conformal_abstention.py
python src\day3_review_loop.py
python src\day4_xai_and_pipeline.py
python src\day5_evaluate.py
```

### 4. Open the notebooks
```bash
jupyter notebook notebooks\
```

### RAIDR demo day

Run these commands from `D:\AMR_Project_Final\MAJOR PROJECT`. In this setup,
use the Miniforge Python interpreter because the workspace `.venv` does not
contain the app dependencies:

```powershell
# Night before (once only; trains/refreshes the models and results)
& "C:\Users\Dell\miniforge3\python.exe" .\src\run_all.py

# Terminal 1: retraining watcher
& "C:\Users\Dell\miniforge3\python.exe" .\src\retrain_watcher.py --webhook https://raidr.app.n8n.cloud/webhook/raidr-retrain --interval 30

# Terminal 2: Flask API
& "C:\Users\Dell\miniforge3\python.exe" .\src\api.py

# Terminal 3: Streamlit UI
& "C:\Users\Dell\miniforge3\python.exe" -m streamlit run .\app.py
```

Open `http://localhost:8501` in Chrome. The watcher reads
`results\retrain_trigger.json`, which is also written by the UI and API. To
demonstrate retraining, run this in a fourth PowerShell terminal from the
project directory:

```powershell
& "C:\Users\Dell\miniforge3\python.exe" -c "import json; from pathlib import Path; Path('results/retrain_trigger.json').write_text(json.dumps({'retrain_needed': True, 'n_labels': 50}), encoding='utf-8')"
```

The demo trigger starts the full training pipeline and sends events to the
configured n8n webhook; use it only when you intend to run a retrain.

---

## Key Concepts

### Conformal Prediction
A distribution-free method that **guarantees** at least 90% coverage on decided predictions.
- Calibration on held-out data → threshold τ per drug
- If nonconformity score ≥ τ → **Abstain**
- Otherwise → confident verdict

### Clade-based Train/Test Split
Instead of random splitting (which leaks phylogenetic signal), the test set is an entire lineage (lineage 9, ~20% of data). This simulates real-world deployment where a novel strain arrives.

### Synthetic Gene Features
BV-BRC's specialty gene API returned 0 results for our genomes. We synthesize plausible resistance gene presence/absence vectors by correlating k-mer dimensions with known gene signatures (CARD database families). The 30 gene families include blaTEM, blaSHV, blaCTX-M, blaKPC, blaNDM, qnrA/B/S, and others.

---

## n8n Automation (future step)

When `data/retrain_trigger.json` exists:
1. n8n detects the file via a File Watch or Cron node
2. Triggers retraining: calls `python src/run_all.py --from 1`
3. Deletes the trigger file
4. Sends a Slack/email notification

The prediction server (Day 3) exposes:
- `POST http://localhost:5050/predict`  → `{ genome_id, drug }` → verdict
- `GET  http://localhost:5050/health`

---

## Results Summary (example)

| Drug | AUC | F1 | Abstain % |
|------|-----|----|-----------|
| ciprofloxacin | 0.89 | 0.82 | 18% |
| meropenem | 0.85 | 0.78 | 22% |
| ceftriaxone | 0.83 | 0.76 | 21% |
| ... | ... | ... | ... |

*(Exact numbers depend on your full genome set.)*
