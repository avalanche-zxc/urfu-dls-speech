"""Measure real 100 ms audio chunks and verify Golos prediction boundaries."""
import csv
from hashlib import sha256
from pathlib import Path

def read_predictions(csv_path):
    with csv_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["ID", "eou"]:
            raise ValueError("Expected prediction fields ID and eou")
        return list(reader)


def audio_chunk_count(samples, sample_rate, chunk_ms):
    if min(samples, sample_rate, chunk_ms) <= 0:
        raise ValueError("Expected nonempty audio and a positive sample rate and chunk duration")
    samples_scaled = samples * 1000
    chunk_scaled = sample_rate * chunk_ms
    return (samples_scaled + chunk_scaled - 1) // chunk_scaled


def verify_audio_boundaries(csv_path, dataset_root, chunk_ms=100, evidence=None):
    import soundfile as sf

    manifest = dataset_root / "dataset.tsv"
    with manifest.open(encoding="utf-8", newline="") as stream:
        reference = list(csv.DictReader(stream, delimiter="\t"))
    predictions = read_predictions(csv_path)
    ids = [row["ID"] for row in predictions]
    if ids != [row["hash_id"] for row in reference] or len(set(ids)) != len(ids):
        raise ValueError("CSV identifiers differ from the ordered test manifest")
    exact = 0
    maximum_overrun_ms = None
    mae_sum = 0.0
    for row, actual in zip(predictions, reference, strict=True):
        audio = sf.info(dataset_root / actual["path"])
        samples, rate = audio.frames, audio.samplerate
        endpoint = int(row["eou"])
        limit = audio_chunk_count(samples, rate, chunk_ms) * chunk_ms
        if endpoint <= 0 or endpoint % chunk_ms or endpoint > limit:
            raise ValueError(f"{row['ID']}: endpoint {endpoint} ms outside the real chunk grid ending at {limit} ms")
        at_boundary = (samples * 1000) % (rate * chunk_ms) == 0
        exact += at_boundary
        overrun = endpoint - limit
        maximum_overrun_ms = overrun if maximum_overrun_ms is None else max(maximum_overrun_ms, overrun)
        error = abs(endpoint - 1000 * float(actual["eou_target"]))
        mae_sum += error
        if evidence is not None:
            evidence.append(dict(id=row["ID"], last_chunk_ms=limit, exact=at_boundary, absolute_error_ms=error))
    return dict(rows=len(ids), wav_headers_checked=len(ids), exact_boundary_clips=exact,
                maximum_prediction_minus_last_chunk_ms=maximum_overrun_ms,
                mae_ms=mae_sum / len(ids),
                solution_sha256=sha256(csv_path.read_bytes()).hexdigest(),
                manifest_sha256=sha256(manifest.read_bytes()).hexdigest())


def verify_saved_boundaries(csv_path, receipt):
    from math import isfinite

    predictions = read_predictions(csv_path)
    summary = receipt["summary"]
    rows = receipt["records"]
    ids = [p["ID"] for p in predictions]
    if (len(ids) != summary["rows"] or len(set(ids)) != len(ids) or
            ids != [row["id"] for row in rows] or sha256(csv_path.read_bytes()).hexdigest() != summary["solution_sha256"]):
        raise ValueError("CSV identifiers or checksum differ from the checked predictions")
    overrun, errors = [], []
    for prediction, row in zip(predictions, rows, strict=True):
        endpoint, limit = int(prediction["eou"]), row["last_chunk_ms"]
        error = row["absolute_error_ms"]
        if not 0 < endpoint <= limit or endpoint % 100 or limit % 100 or not isfinite(error) or error < 0:
            raise ValueError(f"Invalid checked row: {prediction['ID']}")
        overrun.append(endpoint - limit)
        errors.append(error)
    if (sum(row["exact"] for row in rows) != summary["exact_boundary_clips"]
            or max(overrun) != summary["maximum_prediction_minus_last_chunk_ms"]
            or sum(errors) / len(rows) != summary["mae_ms"]):
        raise ValueError("The saved verification aggregates do not match the per-record evidence")
    return summary
