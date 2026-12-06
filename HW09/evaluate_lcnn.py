"""Re-evaluate saved LCNN weights on the full ASVspoof 2019 LA dev and eval protocols."""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sqlite3
from contextlib import closing

import torch
from torch.utils.data import DataLoader, Subset

from antispoof import LADataset, LCNN, bonafide_scores
from asvspoof2019_eer import ARCHIVE_SHA256, ARCHIVE_URL, MODULE_SHA256, data_directory, official_eer


@torch.inference_mode()
def score_batches(model, loader, device):
    model.eval()
    for features, target, clips in loader:
        values = bonafide_scores(model(features.to(device)))
        rows = []
        for clip, label, value in zip(clips, target.tolist(), values, strict=True):
            if label not in (0, 1):
                raise ValueError(f"Unexpected label {label} for {clip}")
            rows.append((clip, label, float(value)))
        yield rows


def evaluate_scores(rows):
    groups = {"bonafide": [], "spoof": []}
    for clip, label, value in rows:
        groups["bonafide" if label else "spoof"].append((clip, value))
    counts = {label: len(rows) for label, rows in groups.items()}
    genuine, fake = ([value for _, value in groups[label]] for label in ("bonafide", "spoof"))
    eer, threshold = official_eer(genuine, fake)
    return dict(examples=sum(counts.values()), class_counts=counts, eer=eer, threshold=threshold,
                metric="ASVspoof 2019 compute_eer", score="bonafide_logit - spoof_logit"), groups


def evaluate(model, loader, device, split=None):
    rows = []
    for index, batch in enumerate(score_batches(model, loader, device), 1):
        rows.extend(batch)
        if split and (index == 1 or index % 256 == 0):
            print(f"{split}: {index}/{len(loader)} batches scored", flush=True)
    return evaluate_scores(rows)


def initialize_progress(db, identity):
    db.execute("CREATE TABLE IF NOT EXISTS configuration (id INTEGER PRIMARY KEY, value TEXT NOT NULL)")
    db.execute("""CREATE TABLE IF NOT EXISTS scores (split TEXT, position INTEGER, clip TEXT, label INTEGER,
        score REAL NOT NULL, PRIMARY KEY (split, position), UNIQUE (split, clip))""")
    key = json.dumps(identity, sort_keys=True)
    stored = db.execute("SELECT value FROM configuration WHERE id=1").fetchone()
    if stored is None:
        db.execute("INSERT INTO configuration VALUES (1, ?)", (key,))
        db.commit()
    elif stored[0] != key:
        raise ValueError("Evaluation journal uses a different checkpoint or evaluation configuration")


def durable_scores(db, model, dataset, device, split, batch_size):
    expected = [(clip, label) for _, label, clip in dataset.rows]
    query = "SELECT position,clip,label,score FROM scores WHERE split=? ORDER BY position"
    stored = db.execute(query, (split,)).fetchall()
    for index, (position, clip, label, _) in enumerate(stored):
        if index >= len(expected) or position != index or expected[index] != (clip, label):
            raise ValueError(f"{split}: stored scores do not match a prefix of the official protocol")
    count = len(stored)
    print(f"{split}: {count}/{len(expected)} saved rows", flush=True)
    loader = DataLoader(Subset(dataset, range(count, len(expected))), batch_size=batch_size)
    pending = []
    for number, batch in enumerate(score_batches(model, loader, device), 1):
        for clip, label, score in batch:
            if expected[count] != (clip, label):
                raise ValueError(f"{split}: unexpected clip or label at row {count}")
            pending.append((split, count, clip, label, score))
            count += 1
        if number % 32 == 0 or count == len(expected):
            with db:
                db.executemany("INSERT INTO scores VALUES (?, ?, ?, ?, ?)", pending)
            pending.clear()
            print(f"{split}: {count}/{len(expected)} saved rows", flush=True)
    if count != len(expected):
        raise RuntimeError(f"{split}: incomplete scoring")
    return evaluate_scores((clip, label, score) for _, clip, label, score in db.execute(query, (split,)))


def write_scores(directory, groups):
    directory.mkdir()
    for label, rows in groups.items():
        with (directory / f"{label}.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["clip_id", "score"])
            writer.writerows(rows)


def atomic_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--archive", type=Path, default=data_directory() / "LA.zip")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2, help="Number of CPU inference threads")
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("--batch-size and --threads must be positive")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.25)
    checkpoint_bytes = args.checkpoint.read_bytes()
    checkpoint = torch.load(BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
    model = LCNN().to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    destination = args.output_dir / "evaluation.json"
    if destination.exists():
        parser.error("The final evaluation already exists")
    report = dict(
        checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=sha256(checkpoint_bytes).hexdigest(),
        selected_epoch=checkpoint["epoch"], archive=str(args.archive.resolve()),
        metrics_source=dict(url=ARCHIVE_URL, archive_sha256=ARCHIVE_SHA256, module_sha256=MODULE_SHA256),
        device=args.device, batch_size=args.batch_size, threads=args.threads, splits={},
    )
    stat = args.archive.stat()
    identity = dict(report, archive_bytes=stat.st_size, archive_mtime=stat.st_mtime_ns, format_version=1)
    with closing(sqlite3.connect(args.output_dir / "scores.progress.sqlite")) as db:
        initialize_progress(db, identity)
        for split in ("dev", "eval"):
            dataset = LADataset(args.archive, split)
            metrics, scores = durable_scores(db, model, dataset, device, split, args.batch_size)
            directory = args.output_dir / split
            directory.mkdir(exist_ok=True)
            for label, rows in scores.items():
                temp = directory / f"{label}.tmp"
                with temp.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["clip_id", "score"])
                    writer.writerows(rows)
                temp.replace(directory / f"{label}.csv")
            report["splits"][split] = metrics
            print(split, metrics, flush=True)
    atomic_json(destination, report)


if __name__ == "__main__":
    main()
