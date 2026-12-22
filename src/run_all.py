"""
run_all.py — Master pipeline runner.

Runs all 7 days in sequence:
  Day 1: Synthetic gene augmentation + base Random Forest models
  Day 2: Conformal prediction calibration + Works/Won't Work/Abstain verdicts
  Day 3: Expert review loop demo (simulates 60 labels → retrain trigger)
  Day 4: XAI attribution + batch inference
  Day 5: Final evaluation metrics
  Day 6: Simulated temporal shift analysis (accession number proxy)
  Day 7: Lightweight resistance knowledge graph (CARD gene-drug KG)

Usage:
  python src/run_all.py            # run all days
  python src/run_all.py --day 6    # run a specific day
  python src/run_all.py --from 5   # run from day 5 onwards
"""

import os, sys, time, argparse, subprocess, json, urllib.error, urllib.request
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC  = os.path.join(BASE, "src")
LOCK_FILE = Path(BASE) / "results" / ".pipeline.lock"

DAYS = {
    1: ("day1_augment_and_train.py",   "Synthetic gene augmentation + RF training"),
    2: ("day2_conformal_abstention.py","Conformal calibration + abstention"),
    3: ("day3_review_loop.py",          "Expert review loop demo"),
    4: ("day4_xai_and_pipeline.py",     "XAI attribution + batch inference"),
    5: ("day5_evaluate.py",             "Final evaluation"),
    6: ("day6_temporal_shift.py",       "Simulated temporal shift analysis"),
    7: ("day7_knowledge_graph.py",      "Resistance knowledge graph (CARD)"),
}


@contextmanager
def pipeline_lock(wait: bool = False):
    """Prevent concurrent pipeline runs from replacing/reading the same models."""
    LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    with LOCK_FILE.open("a+b") as lock_file:
        lock_file.seek(0, os.SEEK_END)
        if lock_file.tell() == 0:
            lock_file.write(b"\0")
            lock_file.flush()
        lock_file.seek(0)

        waiting_logged = False
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if not wait:
                    raise RuntimeError(
                        "Another pipeline run is already active. Wait for it to "
                        "finish before starting another run."
                    ) from exc
                if not waiting_logged:
                    print("Another pipeline run is active; waiting for its lock …",
                          flush=True)
                    waiting_logged = True
                time.sleep(1)
            except ImportError as exc:
                raise RuntimeError("Unable to load the platform file-locking API.") from exc

        try:
            yield
        finally:
            if os.name == "nt":
                import msvcrt
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def run_day(day_num: int):
    script, desc = DAYS[day_num]
    path = os.path.join(SRC, script)
    print(f"\n{'='*60}")
    print(f"  Day {day_num}: {desc}")
    print(f"{'='*60}")
    t0 = time.time()
    result = subprocess.run([sys.executable, path], cwd=BASE)
    elapsed = time.time() - t0
    if result.returncode != 0:
        print(f"\n[ERROR] Day {day_num} failed (exit code {result.returncode})")
        sys.exit(result.returncode)
    print(f"\n[OK] Day {day_num} completed in {elapsed:.1f}s")


def notify_retrain_started(webhook_url: str, n_labels: int) -> None:
    """Notify n8n only after this process has acquired the pipeline lock."""
    payload = json.dumps({
        "event": "retrain_started",
        "n_labels": n_labels,
        "time": datetime.now(timezone.utc).isoformat(),
    }).encode("utf-8")
    request = urllib.request.Request(
        webhook_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            print(
                f"n8n notified: HTTP {response.getcode()} (retrain_started)",
                flush=True,
            )
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"[WARNING] Could not notify n8n that retraining started: {exc}",
              file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--day",  type=int, default=None)
    parser.add_argument("--from", dest="from_day", type=int, default=1)
    parser.add_argument(
        "--wait-for-lock",
        action="store_true",
        help="Wait for another pipeline run to finish instead of exiting.",
    )
    parser.add_argument(
        "--started-webhook",
        help="Send retrain_started to this webhook after acquiring the pipeline lock.",
    )
    parser.add_argument(
        "--labels",
        type=int,
        help="Expert-label count to include with the retrain_started event.",
    )
    args = parser.parse_args()

    if args.started_webhook and args.labels is None:
        parser.error("--labels is required when --started-webhook is used")
    if args.labels is not None and args.labels < 0:
        parser.error("--labels must be non-negative")

    if args.day is not None and args.day not in DAYS:
        parser.error(f"--day must be between 1 and {len(DAYS)}")
    if not 1 <= args.from_day <= len(DAYS):
        parser.error(f"--from must be between 1 and {len(DAYS)}")

    try:
        with pipeline_lock(wait=args.wait_for_lock):
            if args.started_webhook:
                notify_retrain_started(args.started_webhook, args.labels)
            if args.day is not None:
                run_day(args.day)
            else:
                for d in range(args.from_day, len(DAYS) + 1):
                    run_day(d)
        print("\n All days complete.")
    except RuntimeError as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        print("\n[INTERRUPTED] Pipeline stopped by user.", file=sys.stderr)
        sys.exit(130)

if __name__ == "__main__":
    main()
