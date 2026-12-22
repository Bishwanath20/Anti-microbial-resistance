"""
api.py — RAIDR Flask API Server
Bridges Streamlit UI, n8n automation, and the trained RF models.

Endpoints:
  POST /predict           — genome_id + drug → verdict + confidence
  POST /expert_label      — save expert label for an abstain case
  GET  /status            — current model metrics + queue size
  GET  /retrain_status    — retrain trigger state  (n8n polls this)
  POST /trigger_retrain   — n8n Cloud calls this; spawns run_all.py locally
  POST /retrain_complete  — n8n Cloud calls this after /trigger_retrain finishes
"""

import os
import json
import csv
import pickle
import subprocess
import sys
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from expert_labels import ensure_utf8_csv

# ─── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("raidr-api")

# ─── Paths ─────────────────────────────────────────────────────────────────────
BASE      = Path(__file__).parent.parent          # D:\MAJOR PROJECT
DATA_DIR  = BASE / "data"
MODEL_DIR = BASE / "models"
RES_DIR   = BASE / "results"
SRC_DIR   = BASE / "src"

EXPERT_CSV      = DATA_DIR  / "expert_labels.csv"
TRIGGER_JSON    = RES_DIR   / "retrain_trigger.json"
THRESHOLDS_JSON = MODEL_DIR / "conformal_thresholds.json"
METRICS_JSON    = RES_DIR   / "day5_metrics.json"

RETRAIN_THRESHOLD = 50      # fire retrain after this many expert labels

# ─── App ───────────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)   # allow Streamlit (localhost:8501) to call this server

# ─── Model cache ───────────────────────────────────────────────────────────────
_model_cache   = {}
_thresh_cache  = {}

def load_model(drug: str):
    if drug not in _model_cache:
        path = MODEL_DIR / f"rf_{drug}.pkl"
        if path.exists():
            with open(path, "rb") as f:
                _model_cache[drug] = pickle.load(f)
            log.info(f"Loaded model: rf_{drug}.pkl")
        else:
            _model_cache[drug] = None
            log.warning(f"Model not found: rf_{drug}.pkl")
    return _model_cache[drug]

def load_thresholds():
    if not _thresh_cache:
        if THRESHOLDS_JSON.exists():
            with open(THRESHOLDS_JSON) as f:
                _thresh_cache.update(json.load(f))
    return _thresh_cache

def reload_models():
    """Called after retraining — clears cache so next predict loads fresh models."""
    _model_cache.clear()
    _thresh_cache.clear()
    log.info("Model cache cleared — fresh models will load on next predict.")

# ─── Feature helpers ───────────────────────────────────────────────────────────
def get_features(genome_id: str):
    """Return feature vector for a genome_id, or (None, error_str) if not found."""
    fp_path   = DATA_DIR / "genome_fingerprints.npz"
    gene_path = DATA_DIR / "synthetic_gene_features.npz"

    if not fp_path.exists():
        return None, "genome_fingerprints.npz not found"

    fp_data    = np.load(fp_path, allow_pickle=True)
    # Support both key names used across project versions
    if "ids" in fp_data:
        genome_ids = list(fp_data["ids"].astype(str))
    else:
        genome_ids = list(fp_data["genome_ids"].astype(str))

    if genome_id not in genome_ids:
        return None, f"Genome '{genome_id}' not in fingerprint database"

    idx  = genome_ids.index(genome_id)
    X_fp = fp_data["X"][idx : idx + 1].astype(np.float32)

    if gene_path.exists():
        gdata = np.load(gene_path, allow_pickle=True)
        g_ids = list(gdata["genome_ids"].astype(str)) if "genome_ids" in gdata else list(gdata["ids"].astype(str))
        if genome_id in g_ids:
            gi     = g_ids.index(genome_id)
            key    = "X_gene" if "X_gene" in gdata else "X"
            X_gene = gdata[key][gi : gi + 1].astype(np.float32)
            X      = np.hstack([X_fp, X_gene])
        else:
            X = X_fp
    else:
        X = X_fp

    return X, None

# ─── /predict ──────────────────────────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    """
    Request:  { "genome_id": "KP2020.01", "drug": "CIP" }
    Response: { "verdict": "Works"|"Won't Work"|"Abstain",
                "confidence": 0.87, "threshold": 0.55,
                "drug": "CIP", "genome_id": "KP2020.01", "error": null }
    """
    body = request.get_json(force=True, silent=True) or {}
    genome_id = body.get("genome_id", "").strip()
    drug      = body.get("drug", "").strip().upper()

    if not genome_id or not drug:
        return jsonify({"error": "genome_id and drug are required"}), 400

    X, err = get_features(genome_id)
    if X is None:
        return jsonify({"error": err, "genome_id": genome_id, "drug": drug}), 404

    model = load_model(drug)
    if model is None:
        return jsonify({"error": f"No model for drug '{drug}'"}), 404

    try:
        proba      = model.predict_proba(X)[0]
        conf       = float(max(proba))
        pred_class = int(np.argmax(proba))
        thresholds = load_thresholds()
        thresh     = thresholds.get(drug, 0.55)

        if conf < thresh:
            verdict = "Abstain"
        elif pred_class == 1:
            verdict = "Works"
        else:
            verdict = "Won't Work"

        log.info(f"Predict  genome={genome_id}  drug={drug}  verdict={verdict}  conf={conf:.3f}")

        return jsonify({
            "genome_id":  genome_id,
            "drug":       drug,
            "verdict":    verdict,
            "confidence": round(conf, 4),
            "threshold":  round(thresh, 4),
            "error":      None,
        })

    except Exception as e:
        log.error(f"Predict error: {e}")
        return jsonify({"error": str(e)}), 500


# ─── /expert_label ─────────────────────────────────────────────────────────────
@app.route("/expert_label", methods=["POST"])
def expert_label():
    """
    Request:  { "genome_id": "KP2020.01", "drug": "CIP", "label": 1 }
              label: 1 = Resistant (Won't Work), 0 = Susceptible (Works)
    Saves to expert_labels.csv and updates retrain_trigger.json.
    """
    body = request.get_json(force=True, silent=True) or {}
    genome_id = body.get("genome_id", "").strip()
    drug      = body.get("drug", "").strip().upper()
    label     = body.get("label")

    if not genome_id or not drug or label is None:
        return jsonify({"error": "genome_id, drug, and label are required"}), 400

    if int(label) not in (0, 1):
        return jsonify({"error": "label must be 0 or 1"}), 400

    label = int(label)

    # Append to expert_labels.csv
    ensure_utf8_csv(EXPERT_CSV)
    header_needed = not EXPERT_CSV.exists()
    with open(EXPERT_CSV, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if header_needed:
            writer.writerow(["genome_id", "antibiotic", "label", "expert_id",
                             "timestamp", "source", "notes"])
        ts = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
        writer.writerow([genome_id, drug, label, body.get("expert_id", "api"),
                         ts, "api", body.get("notes", "")])

    # Count total labels
    with open(EXPERT_CSV, "rb") as f:
        n_labels = sum(1 for line in f) - 1   # subtract header

    log.info(f"Expert label saved  genome={genome_id}  drug={drug}  label={label}  total={n_labels}")

    # Update retrain trigger
    triggered = n_labels >= RETRAIN_THRESHOLD
    trigger_data = {
        "trigger":        triggered,
        "retrain_needed": triggered,
        "n_labels":       n_labels,
        "threshold":      RETRAIN_THRESHOLD,
        "updated_at":     datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    RES_DIR.mkdir(parents=True, exist_ok=True)
    with open(TRIGGER_JSON, "w") as f:
        json.dump(trigger_data, f, indent=2)

    return jsonify({
        "saved":     True,
        "n_labels":  n_labels,
        "triggered": triggered,
        "message":   "Retrain triggered!" if triggered
                     else f"{RETRAIN_THRESHOLD - n_labels} more labels needed to trigger retrain",
    })


# ─── /status ───────────────────────────────────────────────────────────────────
@app.route("/status", methods=["GET"])
def status():
    """Returns current model metrics + queue size — Streamlit dashboard polls this."""
    metrics = {}
    if METRICS_JSON.exists():
        with open(METRICS_JSON) as f:
            metrics = json.load(f)

    # Count abstain cases from day2 predictions
    queue_size = 0
    pred_path  = RES_DIR / "day2_predictions.csv"
    if pred_path.exists():
        with open(pred_path) as f:
            lines = f.readlines()
        queue_size = sum(1 for l in lines[1:] if "Abstain" in l)

    # Count expert labels
    n_labels = 0
    if EXPERT_CSV.exists():
        with open(EXPERT_CSV, "rb") as f:
            n_labels = max(0, sum(1 for _ in f) - 1)

    trigger = {}
    if TRIGGER_JSON.exists():
        with open(TRIGGER_JSON) as f:
            trigger = json.load(f)

    return jsonify({
        "metrics":    metrics,
        "queue_size": queue_size,
        "n_labels":   n_labels,
        "trigger":    trigger,
        "api_status": "ok",
    })


# ─── /retrain_status ───────────────────────────────────────────────────────────
@app.route("/retrain_status", methods=["GET"])
def retrain_status():
    """n8n Cloud polls this to know when to fire retraining."""
    if TRIGGER_JSON.exists():
        with open(TRIGGER_JSON) as f:
            data = json.load(f)
        return jsonify(data)
    return jsonify({"trigger": False, "n_labels": 0})


# ─── /trigger_retrain ──────────────────────────────────────────────────────────
@app.route("/trigger_retrain", methods=["POST"])
def trigger_retrain():
    """
    n8n Cloud calls this endpoint (via ngrok public URL) to kick off retraining.
    The Flask server runs on YOUR PC, so it can launch run_all.py as a subprocess.

    n8n Cloud workflow:
      Poll /retrain_status → trigger==true → POST /trigger_retrain → wait →
      POST /retrain_complete
    """
    run_script = str(SRC_DIR / "run_all.py")
    if not Path(run_script).exists():
        return jsonify({"error": f"run_all.py not found at {run_script}"}), 500

    try:
        log.info("n8n Cloud → /trigger_retrain  Launching run_all.py ...")

        # Popen so the Flask response returns immediately; n8n polls for completion
        proc = subprocess.Popen(
            [sys.executable, run_script],
            cwd=str(BASE),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        # Mark that retraining is in-progress in the trigger file
        if TRIGGER_JSON.exists():
            with open(TRIGGER_JSON) as f:
                tdata = json.load(f)
        else:
            tdata = {}

        tdata["retrain_in_progress"] = True
        tdata["retrain_started_at"]  = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
        tdata["pid"]                 = proc.pid
        with open(TRIGGER_JSON, "w") as f:
            json.dump(tdata, f, indent=2)

        log.info(f"run_all.py started  PID={proc.pid}")
        return jsonify({
            "status":  "started",
            "pid":     proc.pid,
            "message": "Retraining pipeline launched. Call /retrain_complete when done.",
        })

    except Exception as e:
        log.error(f"/trigger_retrain error: {e}")
        return jsonify({"error": str(e)}), 500


# ─── /retrain_complete ─────────────────────────────────────────────────────────
@app.route("/retrain_complete", methods=["POST"])
def retrain_complete():
    """
    n8n Cloud calls this after it has confirmed run_all.py finished.
    Resets the trigger flag and reloads the model cache.
    """
    body   = request.get_json(force=True, silent=True) or {}
    status = body.get("status", "success")

    reload_models()

    # Reset trigger
    trigger_data = {
        "trigger":            False,
        "retrain_needed":     False,
        "n_labels":           0,
        "threshold":          RETRAIN_THRESHOLD,
        "last_retrain":       datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "last_retrain_status": status,
        "updated_at":         datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    with open(TRIGGER_JSON, "w") as f:
        json.dump(trigger_data, f, indent=2)

    # Archive expert_labels so we don't retrain on same data twice
    if EXPERT_CSV.exists():
        archive = DATA_DIR / f"expert_labels_archive_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.csv"
        EXPERT_CSV.rename(archive)
        log.info(f"Archived expert labels → {archive.name}")

    log.info(f"Retrain complete ({status}) — trigger reset, models reloaded.")
    return jsonify({"status": "ok", "message": "Retrain acknowledged. Models reloaded."})


# ─── Health check ──────────────────────────────────────────────────────────────
@app.route("/", methods=["GET"])
def health():
    return jsonify({
        "service": "RAIDR API",
        "status":  "running",
        "base":    str(BASE),
        "endpoints": [
            "POST /predict",
            "POST /expert_label",
            "GET  /status",
            "GET  /retrain_status",
            "POST /trigger_retrain",
            "POST /retrain_complete",
        ]
    })


# ─── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    log.info("=" * 55)
    log.info("  RAIDR Flask API  —  http://localhost:5050")
    log.info("  Expose publicly:  ngrok http 5050")
    log.info("=" * 55)
    app.run(host="0.0.0.0", port=5050, debug=False)
