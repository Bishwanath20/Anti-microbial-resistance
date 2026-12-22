# RAIDR — Reliable AI Framework for Drug Repurposing under Phylogenetic and Temporal Distribution Shift

RAIDR predicts antimicrobial resistance (AMR) of *Klebsiella pneumoniae* from whole-genome data, and **knows when not to predict**. Instead of always answering "Resistant" or "Susceptible", it uses conformal prediction to abstain on uncertain cases, sends them to an expert, and retrains automatically from the expert's labels.

B.Tech Stage-I project, Dept. of CSE (AI & ML), Sphoorthy Engineering College (Autonomous), batch 2023–2027.

| Verdict | Meaning |
|---|---|
| **Works** | Predicted susceptible, with high confidence |
| **Won't Work** | Predicted resistant, with high confidence |
| **Abstain** | Model is unsure — routed to expert review |

---

## How it works

![RAIDR architecture](docs/raidr_architecture_short.png)

1. **Input** — a clinician signs in to the Streamlit dashboard and enters a genome ID.
2. **Genome fingerprint** — the genome's feature vector is loaded from `genome_fingerprints.npz` (k-mer fingerprint, k = 6, 4096 features).
3. **Prediction** — one Random Forest per antibiotic (13 models) plus an extended panel of 20 EUCAST-based drugs, 33 antibiotics in total.
4. **Conformal abstention** — a prediction is flagged *Abstain* when its nonconformity score is ≥ the calibrated threshold τ, or when the probability margin |P(R) − P(S)| is below 0.15.
5. **Result** — prediction cards, a resistance knowledge graph and a PDF report.
6. **Expert review** — authenticated experts label abstained cases.
7. **Expert labels** — labels are appended to `expert_labels.csv`; at **50 new labels** a retrain is triggered through `retrain_trigger.json`.
8. **Automatic retraining** — `retrain_watcher.py` runs `run_all.py`, which retrains and recalibrates the models.
9. **n8n alert** — the watcher posts `retrain_started`, `retrain_complete` or `retrain_failed` to an n8n Cloud webhook, and the workflow e-mails the administrator.

The high-level design is in [`docs/raidr_high_level_design.png`](docs/raidr_high_level_design.png).

---

## Repository structure

```
.
├── app.py                      # Streamlit dashboard (login, predictions, review queue, knowledge graph, PDF)
├── seed_expert_labels.py       # seeds 50 demo expert labels to trigger a retrain
├── requirements.txt
├── SETUP_GUIDE.txt
├── step1_check.py              # data preparation steps 1–4b
├── step2_clean.py
├── step3a_subset.py
├── step3b_download.py
├── step3c_validate.py
├── step4a_fingerprint.py       # k-mer fingerprints
├── step4b_splits.py            # clade-based train/test split
├── src/
│   ├── run_all.py              # runs the whole ML pipeline (Day 1–7)
│   ├── day1_augment_and_train.py      # gene features + Random Forest per drug
│   ├── day2_conformal_abstention.py   # conformal calibration, Works / Won't Work / Abstain
│   ├── day3_review_loop.py            # expert review loop and retrain trigger
│   ├── day4_xai_and_pipeline.py       # SHAP attribution + batch inference
│   ├── day5_evaluate.py               # metrics, calibration, abstention analysis
│   ├── day6_temporal_shift.py         # simulated temporal-shift analysis
│   ├── day7_knowledge_graph.py        # resistance gene–drug knowledge graph
│   ├── api.py                  # Flask REST API (port 5050)
│   ├── retrain_watcher.py      # watches the trigger file, retrains, notifies n8n
│   ├── expert_labels.py        # shared CSV handling
│   └── feature_io.py           # memory-efficient feature loading
└── notebooks/
    ├── 01_data_exploration.ipynb
    └── 02_model_training.ipynb
```

`data/`, `models/` and `results/` are **not** stored in the repository (see `.gitignore`). They are created by the steps below.

---

## Setup

Requires Python 3.12 or newer.

```bash
git clone https://github.com/Bishwanath20/Anti-microbial-resistance.git
cd Anti-microbial-resistance
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 1. Prepare the data (once)

Genomes and AMR labels come from [BV-BRC (PATRIC)](https://www.bv-brc.org/). Run in order from the project root:

```bash
python step1_check.py
python step2_clean.py
python step3a_subset.py
python step3b_download.py
python step3c_validate.py
python step4a_fingerprint.py
python step4b_splits.py
```

This produces `data/amr_final.csv`, `data/genome_fingerprints.npz` and `data/genome_splits.csv`.

### 2. Train the models

```bash
python src/run_all.py            # all days
python src/run_all.py --day 5    # one day
python src/run_all.py --from 3   # from day 3 onwards
```

This creates the models in `models/` (`rf_<drug>.pkl` and the calibrated thresholds `conformal_thresholds.json`) and the metrics and plots in `results/`.

### 3. Run the system (three terminals)

```bash
# Terminal 1 — retraining watcher (set your own n8n webhook URL)
python src/retrain_watcher.py --webhook <YOUR_N8N_WEBHOOK_URL> --interval 30

# Terminal 2 — REST API
python src/api.py

# Terminal 3 — dashboard
streamlit run app.py
```

Open `http://localhost:8501`.

### REST API (port 5050)

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/predict` | verdict for a genome and drug |
| POST | `/expert_label` | submit an expert label |
| GET | `/status` | system status |
| GET | `/retrain_status` | retraining state |
| POST | `/trigger_retrain` | start a retrain |
| POST | `/retrain_complete` | mark a retrain as finished |

---

## Automatic retraining with n8n

```
expert saves label → expert_labels.csv → label count in retrain_trigger.json
→ at ≥ 50 labels retrain_needed = true → retrain_watcher.py detects it
→ POST retrain_started to n8n → run_all.py retrains the 13 models
→ POST retrain_complete (or retrain_failed) → n8n sends an e-mail to the administrator
```

The n8n Cloud workflow starts from a Webhook node, replies `200 OK`, branches on the event type and sends a Gmail message for each event. The webhook payload contains `event`, `n_labels`, `time` and `duration_seconds`.

To try it quickly, run `python seed_expert_labels.py` to add 50 demo labels. This will start a full retrain, so use it only when you want one.

---

## Key concepts

- **Conformal prediction** — thresholds τ are calibrated on held-out data so that confident predictions come with a coverage guarantee. Cases that do not meet the threshold are abstained instead of guessed.
- **Clade-based split** — the test set is a whole lineage rather than a random sample, which simulates a new strain arriving in deployment (phylogenetic shift).
- **Temporal shift** — `day6_temporal_shift.py` simulates a time split using accession numbers as a proxy for collection date.
- **Expert in the loop** — expert labels on abstained cases become new training data, so the model improves where it was least certain.

### Note on gene features

The BV-BRC specialty-gene API returned no results for the genomes used, so the 30 gene-presence features in `day1_augment_and_train.py` are **synthesised** from the k-mer fingerprints and the CARD gene-family list, not obtained from a real RGI annotation. The extended 20-drug panel follows the same approach. Results should be read with this in mind.

---

## Results

Metrics, calibration curves and abstention rates are generated by `python src/run_all.py` into `results/` (see `day5_full_report.json` and the plots). Report the numbers from your own run.

---

## Security notes

- Demo accounts and the cookie signing key in `app.py` are for local use only. Replace them before any deployment.
- Use your own n8n webhook URL and do not commit it to a public repository.

## Team

K. Geethika (23N81A6671) · P. Bishwanath (23N81A66C5) · E. Dhanush (23N81A66C3) · N. Nishit (23N81A66C2)
Guide: Mrs. L. Swathi, Assistant Professor, CSE (AI & ML)
