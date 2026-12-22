"""
retrain_watcher.py  –  RAIDR Expert-Label Retrain Trigger Watcher
──────────────────────────────────────────────────────────────────
Polls retrain_trigger.json every CHECK_INTERVAL seconds.
When n_labels >= LABEL_THRESHOLD it:
  1. Notifies n8n  →  event: retrain_started
  2. Runs run_all.py
  3. Notifies n8n  →  event: retrain_complete  (success)
                   or  event: retrain_failed    (error)
  4. Archives expert_labels.csv + resets trigger file

Uses stdlib only (urllib, json, subprocess, shutil, pathlib).

Usage:
    python src/retrain_watcher.py \\
        --webhook https://raidr.app.n8n.cloud/webhook/raidr-retrain \\
        --interval 30
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR     = Path(__file__).resolve().parent.parent          # project root
TRIGGER_JSON = BASE_DIR / "results" / "retrain_trigger.json"
LABELS_CSV   = BASE_DIR / "data" / "expert_labels.csv"
ARCHIVE_DIR  = BASE_DIR / "data" / "expert_labels_archive"
RUN_ALL      = BASE_DIR / "src" / "run_all.py"

# ── Defaults ───────────────────────────────────────────────────────────────
DEFAULT_WEBHOOK  = "https://raidr.app.n8n.cloud/webhook/raidr-retrain"
LABEL_THRESHOLD  = 50
CHECK_INTERVAL   = 30          # seconds


# ────────────────────────────────────────────────────────────────────────────
# Helpers
# ────────────────────────────────────────────────────────────────────────────

def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}]  {msg}", flush=True)


def read_trigger() -> dict:
    """Return the parsed trigger JSON, or a safe default if missing/corrupt."""
    try:
        with open(TRIGGER_JSON, "r") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {"retrain_needed": False, "n_labels": 0}


def ping_n8n(webhook_url: str, event: str, n_labels: int, extra: dict | None = None) -> bool:
    """
    POST to n8n webhook.
    event must be one of: retrain_started | retrain_complete | retrain_failed
    Returns True on HTTP 2xx, False otherwise.
    """
    payload = {
        "event":    event,
        "n_labels": n_labels,
        "time":     datetime.now(timezone.utc).isoformat(),
        **(extra or {}),
    }
    data = json.dumps(payload).encode("utf-8")
    req  = urllib.request.Request(
        webhook_url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            status = resp.getcode()
            log(f"n8n notified  →  HTTP {status}  ({event})")
            return 200 <= status < 300
    except urllib.error.HTTPError as e:
        log(f"n8n HTTP error  {e.code}  ({event}):  {e.reason}")
        return False
    except Exception as e:
        log(f"n8n ping failed  ({event}):  {e}")
        return False


def archive_labels() -> None:
    """Move expert_labels.csv to archive with a timestamp suffix."""
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    if LABELS_CSV.exists():
        ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
        dest = ARCHIVE_DIR / f"expert_labels_{ts}.csv"
        shutil.move(str(LABELS_CSV), str(dest))
        log(f"Archived  →  {dest.name}")


def reset_trigger() -> None:
    """Write a fresh trigger JSON (retrain_needed=False, n_labels=0)."""
    with open(TRIGGER_JSON, "w") as f:
        json.dump({"retrain_needed": False, "trigger": False, "n_labels": 0}, f, indent=2)
    log("Trigger reset.")


def run_retrain(webhook_url: str, n_labels: int) -> None:
    """
    Core retrain sequence:
      1. Run run_all.py; it sends retrain_started after acquiring the pipeline lock.
      2. Notify n8n  →  retrain_complete  or  retrain_failed
      4. Archive labels + reset trigger
    """
    log(f"Trigger detected!  ({n_labels} expert labels)")

    # run_all.py sends retrain_started only once its pipeline lock is acquired.
    t0      = time.time()
    success = False
    try:
        log(f"Waiting for the pipeline lock before starting retrain …")
        result = subprocess.run(
            [
                sys.executable,
                str(RUN_ALL),
                "--wait-for-lock",
                "--started-webhook",
                webhook_url,
                "--labels",
                str(n_labels),
            ],
            cwd=str(BASE_DIR),
            capture_output=False,   # let output stream to this terminal
            text=True,
        )
        elapsed = round(time.time() - t0, 1)
        if result.returncode == 0:
            log(f"run_all.py finished successfully  ({elapsed}s)")
            success = True
        else:
            log(f"run_all.py exited with code {result.returncode}  ({elapsed}s)")
    except Exception as e:
        elapsed = round(time.time() - t0, 1)
        log(f"run_all.py raised an exception after {elapsed}s:  {e}")

    # Step 3 – notify outcome
    if success:
        ping_n8n(webhook_url, "retrain_complete", n_labels,
                 extra={"duration_seconds": elapsed})
    else:
        ping_n8n(webhook_url, "retrain_failed",   n_labels,
                 extra={"duration_seconds": elapsed})

    # Keep labels and the trigger so the next poll can retry after a failed run.
    if success:
        archive_labels()
        reset_trigger()
    else:
        log("Retrain failed; labels and trigger were preserved for retry.")


# ────────────────────────────────────────────────────────────────────────────
# Main loop
# ────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="RAIDR retrain watcher")
    parser.add_argument("--webhook",  default=DEFAULT_WEBHOOK,
                        help="n8n Cloud webhook URL")
    parser.add_argument("--interval", type=int, default=CHECK_INTERVAL,
                        help="Poll interval in seconds (default 30)")
    parser.add_argument("--threshold", type=int, default=LABEL_THRESHOLD,
                        help="Label count before retrain fires (default 50)")
    args = parser.parse_args()

    log(f"Watcher started  |  interval={args.interval}s  "
        f"threshold={args.threshold}  webhook={args.webhook}")

    while True:
        trigger = read_trigger()
        n = trigger.get("n_labels", trigger.get("total_labels", trigger.get("new_labels", 0)))
        retrain_requested = bool(
            trigger.get("retrain_needed", False) or trigger.get("trigger", False)
        )

        if retrain_requested and n >= args.threshold:
            run_retrain(args.webhook, n)
        else:
            log(f"Waiting …  ({n}/{args.threshold} labels so far; "
                f"trigger={'on' if retrain_requested else 'off'})")

        time.sleep(args.interval)


if __name__ == "__main__":
    main()