"""Compare GigaAM-v3-ctc WER on paired full and EOU-cropped Golos recordings."""
import argparse
from contextlib import closing
import csv
from hashlib import file_digest
from importlib.metadata import version
from importlib.util import find_spec
import json
import os
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter
import unicodedata

from audio_boundary import audio_chunk_count, read_predictions


MODEL = "v3_ctc"
OFFICIAL_MD5 = "73413e7be9c6a5935827bfab5c0dd678"
MANIFEST_SHA256 = "fc400f359715403a7947dc8d5e518a89aa3ad46f002d7dd3f2a8dab9d10a4d20"
SOLUTION_SHA256 = "6f086ad133492ca75705cfdc9149b9d1923ba6dafa12ba0e8c11f79da09b23e8"
COUNTERS = ("substitutions", "deletions", "insertions")


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return file_digest(stream, algorithm).hexdigest()


def words(text):
    normalized = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    return re.findall(r"[^\W_]+", normalized)


def edit_counts(reference, hypothesis):
    """Minimum word edits. Break ties by substitution, deletion, insertion."""
    prev = [(0, 0, j) for j in range(len(hypothesis) + 1)]
    for i, word in enumerate(reference, 1):
        cur = [(0, i, 0)]
        for j, other in enumerate(hypothesis, 1):
            s, d, ins = prev[j-1]
            candidates = [(s + (word != other), d, ins)]
            s, d, ins = prev[j]
            candidates.append((s, d+1, ins))
            s, d, ins = cur[-1]
            candidates.append((s, d, ins+1))
            cur.append(min(candidates, key=sum))
        prev = cur
    return dict(zip(COUNTERS, prev[-1], strict=True))


def cut_frames(frames, rate, endpoint_ms):
    if endpoint_ms <= 0 or endpoint_ms % 100 or endpoint_ms > 100 * audio_chunk_count(frames, rate, 100):
        raise ValueError(f"EOU {endpoint_ms} ms is outside the valid chunk grid")
    return min(frames, endpoint_ms * rate // 1000)


def plan_rows(dataset, solution, limit, selected_ids=()):
    import soundfile as sf

    manifest = dataset / "dataset.tsv"
    if digest(manifest) != MANIFEST_SHA256 or digest(solution) != SOLUTION_SHA256:
        raise ValueError("Golos manifest or HW10 solution.csv differs from the verified test inputs")
    with manifest.open(encoding="utf-8", newline="") as stream:
        reference = list(csv.DictReader(stream, delimiter="\t"))
    predictions = read_predictions(solution)
    identifiers = [row["hash_id"] for row in reference]
    if len(identifiers) != 1835 or len(set(identifiers)) != 1835 or identifiers != [
            row["ID"] for row in predictions]:
        raise ValueError("Expected exactly the same 1,835 unique Golos IDs in both input files")
    pairs = dict(zip(identifiers, zip(reference, predictions, strict=True), strict=True))
    if selected_ids and (len(set(selected_ids)) != len(selected_ids) or not set(selected_ids) <= pairs.keys()):
        raise ValueError("Selection contains an unknown or repeated Golos ID")
    chosen = selected_ids or identifiers[:limit or None]
    result = []
    for ident in chosen:
        row, prediction = pairs[ident]
        path = (dataset / row["path"]).resolve(strict=True)
        ref = words(row["transcription"])
        if not path.is_relative_to(dataset) or not ref:
            raise ValueError(f"Invalid source or reference for {row['hash_id']}")
        info = sf.info(path)
        endpoint = int(prediction["eou"])
        frames = cut_frames(info.frames, info.samplerate, endpoint)
        if info.frames > 30 * info.samplerate:
            raise ValueError(f"{row['hash_id']} exceeds the short-audio inference limit")
        result.append(dict(id=row["hash_id"], path=path, reference=ref, target_seconds=float(row["eou_target"]),
                           source_frames=info.frames, rate=info.samplerate, endpoint_ms=endpoint, crop_frames=frames))
    return result


def asr_pair(row, transcribe, workdir):
    import soundfile as sf

    wave, rate = sf.read(row["path"], dtype="float32", always_2d=True)
    if row["source_frames"] != len(wave) or rate != row["rate"]:
        raise ValueError(f"{row['id']}: audio changed after the header check")
    full_path = workdir / "full.wav"
    sf.write(full_path, wave, rate, subtype="FLOAT")
    full = transcribe(full_path)
    if row["crop_frames"] == len(wave):
        # Both inputs would have identical samples and format. Reuse only here.
        return full, full
    crop_path = workdir / "crop.wav"
    sf.write(crop_path, wave[:row["crop_frames"]], rate, subtype="FLOAT")
    return full, transcribe(crop_path)


def coverage(rows):
    clipped = sum(row["crop_frames"] < row["source_frames"] for row in rows)
    return dict(recordings=len(rows), cropped=clipped, same_input=len(rows)-clipped, model_calls=len(rows)+clipped,
                cropped_before_target=sum(row["crop_frames"] < row["source_frames"]
                                          and row["crop_frames"] / row["rate"] < row["target_seconds"] for row in rows),
                eof_before_target=sum(row["crop_frames"] == row["source_frames"]
                                      and row["crop_frames"] / row["rate"] < row["target_seconds"] for row in rows),
                max_seconds=max(row["source_frames"] / row["rate"] for row in rows),
                inference_audio_seconds=sum((row["source_frames"] + (
                    row["crop_frames"] if row["crop_frames"] < row["source_frames"] else 0)) / row["rate"] for row in rows))


def score_row(row, transcribe, workdir):
    started = perf_counter()
    full, clipped = asr_pair(row, transcribe, workdir)
    return dict(id=row["id"], endpoint_ms=row["endpoint_ms"], source_frames=row["source_frames"],
                crop_frames=row["crop_frames"], sample_rate=row["rate"],
                asr_calls=1 + (row["crop_frames"] < row["source_frames"]),
                elapsed_seconds=perf_counter()-started, reference_words=len(row["reference"]),
                full=edit_counts(row["reference"], words(full)),
                cropped=edit_counts(row["reference"], words(clipped)))


def summarize_result(result):
    denominator = sum(row["reference_words"] for row in result)
    totals = {}
    for mode in ("full", "cropped"):
        counts = {key: sum(row[mode][key] for row in result) for key in COUNTERS}
        totals[mode] = dict(**counts, errors=sum(counts.values()), reference_words=denominator,
                            wer=sum(counts.values()) / denominator)
    return dict(totals=totals, rows=result,
                delta_wer=totals["cropped"]["wer"] - totals["full"]["wer"])


def score(rows, transcribe, workdir):
    return summarize_result([score_row(row, transcribe, workdir) for row in rows])


def score_resumable(journal, config, rows, transcribe, workdir):
    encoded = json.dumps(config, sort_keys=True, allow_nan=False)
    expected = {row["id"]: row for row in rows}
    with closing(sqlite3.connect(journal)) as db:
        db.execute("PRAGMA synchronous=FULL")
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY, json TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS scores (id TEXT PRIMARY KEY, audio_sha256 TEXT NOT NULL, json TEXT NOT NULL)")
            saved_config = db.execute("SELECT json FROM config WHERE id=1").fetchone()
            if saved_config is None:
                db.execute("INSERT INTO config VALUES (1, ?)", (encoded,))
            elif saved_config[0] != encoded:
                raise ValueError("Checkpoint, corpus, protocol or selected IDs changed; use a separate journal")
        saved = {}
        for ident, audio_sha, raw in db.execute("SELECT id,audio_sha256,json FROM scores"):
            if ident not in expected or digest(expected[ident]["path"]) != audio_sha:
                raise ValueError(f"Original audio or ID changed since saving: {ident}")
            saved[ident] = json.loads(raw)
            if saved[ident]["id"] != ident:
                raise ValueError("Score row ID differs from its journal key")
        print(f"resume={len(saved)}/{len(rows)}", flush=True)
        for pos, row in enumerate(rows, 1):
            ident = row["id"]
            if ident in saved:
                continue
            audio_sha = digest(row["path"])
            result = score_row(row, transcribe, workdir)
            if digest(row["path"]) != audio_sha:
                raise ValueError(f"Original audio changed during recognition: {ident}")
            with db:
                db.execute("INSERT INTO scores VALUES (?, ?, ?)",
                           (ident, audio_sha, json.dumps(result, allow_nan=False)))
            saved[ident] = result
            if len(saved) == 1 or pos % 25 == 0 or pos == len(rows):
                print(f"saved={len(saved)}/{len(rows)} id={ident}", flush=True)
        return summarize_result([saved[row["id"]] for row in rows])


def main():
    root = Path(os.environ.get("URFU_LOCAL_ROOT") or Path.home() / "master")
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=root/"datasets/ai/dls-speech-eou/golos_farfield_test")
    parser.add_argument("--solution", type=Path, default=here.parent/"results/solution.csv")
    parser.add_argument("--model-dir", type=Path, default=root/"models/ai/dls-speech-gigaam")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--id", action="append", default=[], help="Evaluate only this exact ID. Repeat to select several.")
    parser.add_argument("--inspect", action="store_true", help="Read the test inputs and headers without loading GigaAM")
    args = parser.parse_args()
    if args.limit < 0 or (not args.inspect and args.output is None):
        parser.error("Use a nonnegative --limit and give --output for ASR")
    if args.limit and args.id:
        parser.error("Choose either --limit or explicit --id values")
    if args.output and args.output.exists():
        parser.error("Choose a new report path")
    rows = plan_rows(args.dataset.resolve(strict=True), args.solution, args.limit, args.id)
    profile = coverage(rows)
    if args.inspect:
        print(json.dumps(profile, ensure_ascii=False))
        return
    weights = args.model_dir / (MODEL + ".ckpt")
    if not weights.is_file() or digest(weights, "md5") != OFFICIAL_MD5:
        raise FileNotFoundError(f"Place the verified official {MODEL}.ckpt in {args.model_dir}; no model download is performed")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
    from filelock import FileLock

    backend = find_spec("gigaam")
    if backend is None or backend.origin is None:
        raise ImportError("The GigaAM package is missing from the selected CPU environment")
    backend_info = {"gigaam_init_sha256": digest(Path(backend.origin)), "torch": version("torch")}
    model = None

    def transcribe(path):
        nonlocal model
        if model is None:
            import gigaam
            import torch

            torch.set_num_threads(1)
            model = gigaam.load_model(MODEL, device="cpu", fp16_encoder=False, download_root=str(args.model_dir))
        result = model.transcribe(str(path))
        return result if isinstance(result, str) else result.text

    args.output.parent.mkdir(parents=True, exist_ok=True)
    journal = args.output.with_suffix(".progress.sqlite")
    full = len(rows) == 1835 and not args.limit and not args.id
    settings = dict(model=MODEL, weights_sha256=digest(weights), backend=backend_info,
                    manifest_sha256=MANIFEST_SHA256, solution_sha256=SOLUTION_SHA256,
                    full_test=full, ordered_ids=[row["id"] for row in rows],
                    protocol="original-frame-prefix-float32-wav-cpu-1-v1",
                    evaluator_sha256=digest(Path(__file__)),
                    normalization="NFKC/casefold, ё→е, words of letters/digits, punctuation separates words")
    with FileLock(str(journal) + ".lock", timeout=0):
        if args.output.exists():
            parser.error("The finished report already exists")
        with TemporaryDirectory(prefix="eou-asr-") as temporary:
            result = score_resumable(journal, settings, rows, transcribe, Path(temporary))
        report = dict(**profile, **result, **settings,
                      elapsed_inference_seconds=sum(row["elapsed_seconds"] for row in result["rows"]))
        temporary_output = args.output.with_suffix(".tmp")
        temporary_output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        temporary_output.replace(args.output)
    print(json.dumps({key: report[key] for key in ("recordings", "totals", "delta_wer")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
