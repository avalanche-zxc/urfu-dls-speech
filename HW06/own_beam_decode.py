"""Tune n-best CTC rescoring on dev-clean and score the saved Conformer on test-clean."""
import argparse
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf
import torch

from asr import CTCModel, LibriSpeechProcessor, NGramRescorer, greedy_decode_ctc, prefix_beam_search, wer_counts


EXPECTED = {"train100": 28539, "dev": 2703, "test": 2620}
GRID = tuple(product((0., .25, .5, 1.), (0., .5)))


def libri_rows(root, split, columns, *, skip=0):
    files = sorted((root / split).glob("*.parquet"))
    shards_expected = 14 if split == "train100" else 1
    if len(files) != shards_expected:
        raise ValueError(f"{split}: expected {shards_expected} shards, found {len(files)}")
    shards = [pq.ParquetFile(path) for path in files]
    if sum(shard.metadata.num_rows for shard in shards) != EXPECTED[split]:
        raise ValueError(f"{split}: incorrect coverage for LibriSpeech-clean")
    for shard in shards:
        if skip >= shard.metadata.num_rows:
            skip -= shard.metadata.num_rows
            continue
        groups = list(range(shard.num_row_groups))
        while groups and skip >= shard.metadata.row_group(groups[0]).num_rows:
            skip -= shard.metadata.row_group(groups.pop(0)).num_rows
        for batch in shard.iter_batches(batch_size=8 if "audio" in columns else 1024,
                                        columns=columns, row_groups=groups):
            if skip >= batch.num_rows:
                skip -= batch.num_rows
                continue
            yield from batch.slice(skip).to_pylist()
            skip = 0


@torch.inference_mode()
def acoustic_scores(model, processor, audio):
    wave, rate = sf.read(BytesIO(audio["bytes"]), dtype="float32")
    if rate != 16000 or wave.ndim != 1 or not len(wave):
        raise ValueError("Expected a non-empty 16 kHz mono LibriSpeech recording")
    x = processor.audio_to_features(wave)
    logits, length = model(x[None], torch.tensor([len(x)]))
    return logits[0, :int(length[0])].log_softmax(-1)


def predictions(log_probs, processor, lm, beam_size, weights):
    greedy = processor.indices_to_text(greedy_decode_ctc(log_probs))
    candidates = [
        (processor.indices_to_text(ids), acoustic)
        for ids, acoustic in prefix_beam_search(log_probs, beam_size=beam_size)
    ]
    ranked = [(text, acoustic, lm.score(text), len(text.split())) for text, acoustic in candidates]
    result = {"greedy": greedy, "beam": candidates[0][0]}
    for alpha, beta in weights:
        result[f"ngram:{alpha}:{beta}"] = max(ranked, key=lambda row: row[1]+alpha*row[2]+beta*row[3])[0]
    return result


def save_json(path, payload):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def dataset_identity(root):
    result = {}
    for split in EXPECTED:
        source = []
        for shard in sorted((root / split).glob("*.parquet")):
            stat = shard.stat()
            source.append([shard.name, stat.st_size, stat.st_mtime_ns])
        result[split] = source
    return result


def evaluate_split(root, split, model, processor, lm, beam_size, weights, journal, identity):
    checkpoint = json.loads(journal.read_text(encoding="utf-8")) if journal.exists() else {}
    entry = checkpoint.get(split, {})
    if entry and (checkpoint.get("identity") != identity or entry["grid"] != [list(pair) for pair in weights]):
        raise RuntimeError(f"Saved {split} metrics belong to another benchmark configuration")
    checkpoint["identity"] = identity
    checkpoint[split] = entry
    errors = entry.get("errors", {})
    word_total = entry.get("word_total", 0)
    processed = entry.get("processed", 0)
    if not (0 <= processed <= EXPECTED[split]) or (processed and not word_total):
        raise RuntimeError(f"Invalid saved progress for {split}")
    if processed:
        print(f"{split}: resuming at {processed}/{EXPECTED[split]}", flush=True)
    for row in libri_rows(root, split, ["audio", "text"], skip=processed):
        lp = acoustic_scores(model, processor, row["audio"])
        hypotheses = predictions(lp, processor, lm, beam_size, weights)
        for key, hypothesis in hypotheses.items():
            error, words = wer_counts(row["text"], hypothesis)
            errors[key] = errors.get(key, 0) + error
        word_total += words
        processed += 1
        if processed % 100 == 0 or processed == EXPECTED[split]:
            checkpoint[split] = dict(grid=[list(pair) for pair in weights], errors=errors,
                                     processed=processed, word_total=word_total)
            save_json(journal, checkpoint)
            print(f"{split}: {processed}/{EXPECTED[split]}", flush=True)
    if processed != EXPECTED[split] or not word_total:
        raise RuntimeError(f"Incomplete {split} evaluation")
    return {key: dict(utterances=processed, word_errors=value, reference_words=word_total,
                      wer=value/word_total) for key, value in errors.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--beam-size", default=8, type=int)
    parser.add_argument("--threads", default=2, type=int, help="Number of CPU inference threads")
    args = parser.parse_args()
    if args.beam_size < 1 or args.threads < 1:
        parser.error("--beam-size and --threads must be positive")
    dev_path = args.output.with_suffix(".dev.json")
    journal = args.output.with_suffix(".progress.json")
    if args.output.exists():
        parser.error("The final benchmark already exists")
    if dev_path.exists() and not journal.exists():
        parser.error("Existing dev report has no matching progress journal; choose a separate output")
    torch.set_num_threads(args.threads)
    raw = args.checkpoint.read_bytes()
    identity = dict(checkpoint_sha256=sha256(raw).hexdigest(), data_root=str(args.data_dir.resolve()),
                    shards=dataset_identity(args.data_dir), beam_size=args.beam_size,
                    cpu_threads=args.threads, train_split="train-clean-100", metric_version=1)
    if journal.exists() and json.loads(journal.read_text(encoding="utf-8")).get("identity") != identity:
        parser.error("Saved progress uses different weights, data, decoder settings or CPU threads")
    checkpoint = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    model = CTCModel(d_model=128, n_layers=3).eval()
    model.load_state_dict(checkpoint["model"], strict=True)
    processor = LibriSpeechProcessor()
    lm = NGramRescorer(ngram_order=3)
    lm.train_lm(row["text"] for row in libri_rows(args.data_dir, "train100", ["text"]))

    dev = evaluate_split(args.data_dir, "dev", model, processor, lm, args.beam_size, GRID, journal, identity)
    if dataset_identity(args.data_dir) != identity["shards"]:
        raise RuntimeError("LibriSpeech files changed during evaluation")
    alpha, beta = min(GRID, key=lambda w: dev[f"ngram:{w[0]}:{w[1]}"]["word_errors"])
    report = dict(checkpoint_sha256=sha256(raw).hexdigest(), checkpoint_epoch=checkpoint["epoch"],
                  train_text_split="train-clean-100", train_transcripts=EXPECTED["train100"],
                  tuned_split="dev-clean", dev=dev, selected=dict(alpha=alpha, beta=beta),
                  decoder="character CTC prefix beam with word trigram n-best rescoring",
                  beam_size=args.beam_size, cpu_threads=args.threads)
    if dev_path.exists():
        if json.loads(dev_path.read_text(encoding="utf-8")) != report:
            raise RuntimeError("Saved dev result does not match the current tuning run")
    else:
        save_json(dev_path, report)
    report["test"] = evaluate_split(args.data_dir, "test", model, processor, lm, args.beam_size,
                                    [(alpha, beta)], journal, identity)
    if dataset_identity(args.data_dir) != identity["shards"]:
        raise RuntimeError("LibriSpeech files changed during evaluation")
    save_json(args.output, report)


if __name__ == "__main__":
    main()
