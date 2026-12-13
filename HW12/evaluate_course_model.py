"""Evaluate the course AudioLLM on the pinned MMLU-Speech psychology split."""
import argparse
from collections import Counter
from hashlib import file_digest, sha256
import io
import json
import re
from math import gcd, isfinite
from pathlib import Path

import local_runtime
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from filelock import FileLock
from scipy.signal import resample_poly

from audio_data import load_waveform
from audio_model import generate, score_multiple_choice
from mmlu_model_loader import course_architecture, load_mapped_model
from mmlu_protocol import (CATEGORY, CATEGORY_SHARD_ROWS, CHECKPOINT, CHECKPOINT_REVISION, CHECKPOINT_SHA256,
                           DATA_REVISION, DATASET, PROTOCOL, QWEN_REVISION, WHISPER_REVISION, psychology_rows)
from mmlu_progress import check_record, load_records, open_progress, save_record


def evaluate_rows(db, dataset_rows, score, limit=0, *, projection=None):
    saved = load_records(db, "benchmark")
    seen = set()
    results = []
    for shard, group, index, answer, audio in dataset_rows:
        key = f"{shard}:{group}:{index}"
        if key in seen:
            raise ValueError(f"Duplicate dataset row: {key}")
        seen.add(key)
        match = re.match(r"^([ABCD])\.\s", answer)
        raw = audio["bytes"]
        if match is None or not raw:
            raise ValueError(f"Unexpected benchmark row {key}")
        identity = dict(shard=shard, group=group, index=index, expected=match[1], audio_sha256=sha256(raw).hexdigest())
        record = saved.get(key)
        if record is None:
            probabilities, truncated = score(raw)
            if set(probabilities) != set("ABCD") or not all(isfinite(p) and 0 <= p <= 1 for p in probabilities.values()):
                raise ValueError(f"Invalid token probabilities for {key}")
            predicted = max("ABCD", key=probabilities.get)
            record = dict(**identity, predicted=predicted, probabilities=probabilities, truncated=truncated)
            if projection is not None:
                record["vocab_projection"] = projection
            save_record(db, "benchmark", key, record)
            print(f"{len(results)+1} {predicted} {match[1]}", flush=True)
        else:
            check_record(record, **identity)
        results.append(record)
        if limit and len(results) == limit:
            break
    if not results or saved.keys() - seen:
        raise ValueError("The pinned dataset did not yield all saved evaluation rows")
    return results


def verify_coverage(db, rows, limit):
    counts = dict(Counter(row["shard"] for row in rows))
    if limit:
        return dict(full_category=False, shard_counts=counts)
    expected_count = sum(CATEGORY_SHARD_ROWS.values())
    by_key = {f"{row['shard']}:{row['group']}:{row['index']}": row for row in rows}
    if len(rows) != expected_count or len(by_key) != expected_count or counts != CATEGORY_SHARD_ROWS:
        raise ValueError(f"Incomplete category: expected {CATEGORY_SHARD_ROWS}, observed {counts} ({len(by_key)} unique)")
    if load_records(db, "benchmark") != by_key:
        raise ValueError("The stored benchmark rows do not match the complete category results")
    return dict(full_category=True, shard_counts=counts)


def evaluate_candidate(raw, runtime, *, last_token_only=False):
    model, extractor = runtime()
    # Keep the original 30-second Whisper comparison window.
    with sf.SoundFile(io.BytesIO(raw)) as recording:
        rate = recording.samplerate
        truncated = recording.frames > 30 * rate
        waveform = recording.read(frames=30 * rate, dtype="float32", always_2d=True).mean(axis=1)
    divisor = gcd(rate, 16000)
    waveform = resample_poly(waveform, 16000 // divisor, rate // divisor)
    values = extractor(waveform, sampling_rate=16000, return_tensors="pt").input_features
    return score_multiple_choice(model, values, last_token_only=last_token_only), truncated


def load_course_runtime():
    checkpoint = hf_hub_download(
        CHECKPOINT, filename="model.ckpt", revision=CHECKPOINT_REVISION,
        cache_dir=local_runtime.local_path("models", "dls-speech-audiollm-course"),
    )
    with open(checkpoint, "rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("Course checkpoint SHA-256 mismatch")
    model, extractor = course_architecture()
    return load_mapped_model(model, checkpoint), extractor


def validated_projection_receipt(path, example_hashes):
    raw = path.read_bytes()
    proof = json.loads(raw)
    if (proof["checkpoint_sha256"] != CHECKPOINT_SHA256
            or example_hashes.get(proof["input"]) != proof["audio_sha256"]):
        raise ValueError("Projection proof does not match the official weights and saved audio")
    full, last = (proof["probabilities"][mode] for mode in ("full", "last_token"))
    if any(set(p) != set("ABCD") or not all(isfinite(v) and 0 <= v <= 1 for v in p.values())
           for p in (full, last)):
        raise ValueError("Invalid A–D probabilities in projection proof")
    delta = max(abs(full[key] - last[key]) for key in "ABCD")
    if (delta >= 1e-6 or delta != proof["max_option_probability_difference"]
            or max("ABCD", key=full.get) != max("ABCD", key=last.get)):
        raise ValueError("Projection parity did not pass")
    return sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0, help="Debug only. Zero evaluates the full category.")
    parser.add_argument("--example", type=Path, action="append", default=[], help="Optional local example audio.")
    parser.add_argument("--output", type=Path, help="Use another file for a separate run with different settings.")
    parser.add_argument("--threads", type=int, default=2, help="Number of CPU inference threads")
    parser.add_argument("--last-token-projection", action="store_true",
                        help="Project vocabulary logits only at the final position on a separate run")
    parser.add_argument("--verified-projection", type=Path,
                        help="Keep the existing benchmark journal after verified last-token parity")
    args = parser.parse_args()
    if args.verified_projection and not args.last_token_projection:
        parser.error("--verified-projection requires --last-token-projection")
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    example_hashes = {}
    for path in args.example:
        if path.name in example_hashes:
            parser.error("Example filenames must be unique")
        example_hashes[path.name] = sha256(path.read_bytes()).hexdigest()
    config = dict(dataset=DATASET, dataset_revision=DATA_REVISION, split="test", category=CATEGORY,
                  checkpoint=CHECKPOINT, checkpoint_revision=CHECKPOINT_REVISION, checkpoint_sha256=CHECKPOINT_SHA256,
                  whisper_revision=WHISPER_REVISION, qwen_revision=QWEN_REVISION, limit=args.limit,
                  protocol=PROTOCOL, example_sha256=example_hashes)
    suffix = f"-first-{args.limit}" if args.limit else ""
    projection = None
    if args.verified_projection:
        projection = dict(mode="last_token",
                          parity_receipt_sha256=validated_projection_receipt(args.verified_projection, example_hashes))
    elif args.last_token_projection:
        config["vocab_projection"] = "last_token"
        suffix += "-last-token"
    destination = (args.output or Path(__file__).with_name(f"mmlu-psychology{suffix}.json")).resolve()
    if destination.suffix != ".json":
        parser.error("--output must be a .json file")
    if args.limit and destination == Path(__file__).with_name("mmlu-psychology.json").resolve():
        parser.error("--limit requires a separate report from mmlu-psychology.json")
    progress = destination.with_suffix(".progress.sqlite")
    destination.parent.mkdir(parents=True, exist_ok=True)
    modules = None

    def runtime():
        nonlocal modules
        if modules is None:
            modules = load_course_runtime()
        return modules

    with FileLock(str(progress) + ".lock", timeout=0), open_progress(progress, config) as db:
        examples = []
        saved_examples = load_records(db, "generation")
        for path in args.example:
            identity = dict(audio=path.name, audio_sha256=example_hashes[path.name])
            if path.name in saved_examples:
                examples.append(check_record(saved_examples[path.name], **identity))
                continue
            model, extractor = runtime()
            values = extractor(load_waveform(path), sampling_rate=16000, return_tensors="pt").input_features
            item = dict(**identity, generated=generate(model, values, user_prompt="Answer the question on audio."))
            save_record(db, "generation", path.name, item)
            examples.append(item)

        rows = evaluate_rows(
            db, psychology_rows(),
            lambda raw: evaluate_candidate(raw, runtime, last_token_only=args.last_token_projection), args.limit,
            projection=projection,
        )
        coverage = verify_coverage(db, rows, args.limit)
        correct = sum(row["predicted"] == row["expected"] for row in rows)
        report = dict(**config, **coverage, cpu_threads=args.threads, correct=correct, count=len(rows),
                      accuracy=correct / len(rows), truncated=sum(row["truncated"] for row in rows),
                      generation_examples=examples, rows=rows)
        temp = destination.with_suffix(".tmp")
        temp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temp.replace(destination)


if __name__ == "__main__":
    main()
