"""Invoke compute_eer from the checksum-pinned ASVspoof 2019 release."""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np


ARCHIVE_URL = "https://www.asvspoof.org/asvspoof2019/tDCF_python_v1.zip"
ARCHIVE_SHA256 = "0e60f66ac297cf6bd49539af5e7650d799e1aedb7b50496450aa12d4eb4adbaa"
MODULE = "tDCF_python_v1/eval_metrics.py"
MODULE_SHA256 = "93ea505282d329ed14537d977a74b2d1a25d161ac6767a16e0216a1a18391049"


def data_directory():
    root = Path(os.environ.get("URFU_LOCAL_ROOT") or Path.home() / "master")
    return root / "datasets/ai/dls-speech-antispoof"


@lru_cache(maxsize=1)
def load_official_eer(path):
    if not path.is_file():
        raise FileNotFoundError(f"Place {ARCHIVE_URL} at {path}")
    raw_archive = path.read_bytes()
    if sha256(raw_archive).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("ASVspoof 2019 evaluation archive SHA-256 mismatch")
    with ZipFile(BytesIO(raw_archive)) as archive:
        source = archive.read(MODULE)
    if sha256(source).hexdigest() != MODULE_SHA256:
        raise ValueError("ASVspoof 2019 eval_metrics.py SHA-256 mismatch")
    namespace = {"__name__": "asvspoof2019_official_eval_metrics"}
    exec(compile(source, f"{path}!/{MODULE}", "exec"), namespace)
    return namespace["compute_eer"]


def official_eer(bonafide, spoof):
    genuine = np.asarray(bonafide, dtype=np.float64)
    fake = np.asarray(spoof, dtype=np.float64)
    if any(group.ndim != 1 or group.size == 0 or not np.isfinite(group).all() for group in (genuine, fake)):
        raise ValueError("Expected two non-empty one-dimensional arrays of finite scores")
    evaluate = load_official_eer(data_directory() / "tDCF_python_v1.zip")
    eer, threshold = evaluate(genuine, fake)
    return float(eer), float(threshold)
