"""Memory-conscious loading helpers for the shared genome feature archive."""

import os
import shutil
import tempfile
import zipfile

import numpy as np


def load_genome_fingerprints(archive_path):
    """Return genome IDs and a read-only memmap of the archive's fingerprint matrix."""
    data_dir = os.path.dirname(archive_path)
    cache_path = os.path.join(data_dir, "genome_fingerprints_X.npy")

    with np.load(archive_path) as archive:
        ids = archive["ids"].astype(str)

    cache_is_current = (
        os.path.exists(cache_path)
        and os.path.getmtime(cache_path) >= os.path.getmtime(archive_path)
    )
    if not cache_is_current:
        fd, temp_path = tempfile.mkstemp(
            prefix=".genome_fingerprints_", suffix=".npy", dir=data_dir
        )
        try:
            with os.fdopen(fd, "wb") as target:
                with zipfile.ZipFile(archive_path) as archive:
                    with archive.open("X.npy") as source:
                        shutil.copyfileobj(source, target)
            os.replace(temp_path, cache_path)
        except Exception:
            if os.path.exists(temp_path):
                os.remove(temp_path)
            raise

    X_fp = np.load(cache_path, mmap_mode="r")
    if X_fp.ndim != 2 or X_fp.shape[0] != len(ids):
        raise ValueError(
            f"Fingerprint matrix shape {X_fp.shape} does not match "
            f"{len(ids)} genome IDs in {archive_path}"
        )
    return ids, X_fp
