"""Check full and in-progress ASR evidence against the saved protocols."""
from collections import defaultdict
from hashlib import sha256
from itertools import islice, product
import json
from pathlib import Path

from medical_text import counts, spoken, standard


SPLITS = {"medical": 3619, "test": 2620}
METHODS = ("greedy", "beam", "ngram", "rnn")
NORMALIZERS = {"standard": standard, "spoken": spoken}
OWN_DEV_GRID = list(product((0., .25, .5, 1.), (0., .5)))


def load_medical_run(run, *, verify_progress=False, export_counts=None):
    run = Path(run)
    final = run / "metrics.json"
    path = final if final.is_file() else run / "progress.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    expected = sum(SPLITS.values())
    if report["config"]["diagnostic_limit_per_split"] != 0 or report["utterances_expected"] != expected:
        raise ValueError("Expected the complete medical and test-clean protocols")
    complete = path == final
    if not complete and not verify_progress and export_counts is None:
        return report, False
    recorded = report["utterances_complete"]
    if not 0 <= recorded <= expected or (complete and (report["stage"] != "complete" or recorded != expected)):
        raise ValueError("Report does not cover the stated protocol")
    if report["config"]["reference_used_in_decoding"] or report.get("reference_used_in_decoding", complete):
        raise ValueError("Decoding must not use references")

    observed = set()
    totals = defaultdict(lambda: [0, 0, 0])
    chunks = 0
    predictions = run / "predictions.jsonl"
    is_raw = predictions.is_file()
    if not is_raw and export_counts is not None:
        raise ValueError("Export requires the original predictions")
    journal = predictions if is_raw else run / "error-counts.jsonl"
    expected_keys = {f"{method}/{mode}" for method in METHODS for mode in NORMALIZERS}
    with journal.open(encoding="utf-8") as stream:
        # The active evaluator can append after it writes progress.json. Verify
        # exactly the prefix included in that atomic progress snapshot.
        rows = stream if complete else islice(stream, recorded)
        for line in rows:
            row = json.loads(line)
            split, index = row["split"], row["index"]
            if (split, index) in observed or not 0 <= index < SPLITS[split]:
                raise ValueError(f"Duplicated or out-of-range prediction: {split}:{index}")
            observed.add((split, index))
            chunks += int(row["chunked"])
            groups = [f"{split}_all"]
            if split == "medical":
                groups.append("medical_heldout_texts" if row["heldout_text"] else "medical_LM_training_texts")
            if is_raw:
                if set(row["predictions"]) != set(METHODS):
                    raise ValueError(f"Missing decoder output for {split}:{index}")
                error_counts = {
                    f"{method}/{mode}": counts(row["reference"], hypothesis, normalize)
                    for method, hypothesis in row["predictions"].items()
                    for mode, normalize in NORMALIZERS.items()
                }
            else:
                error_counts = row["error_counts"]
            if set(error_counts) != expected_keys:
                raise ValueError(f"Missing error counts for {split}:{index}")
            for method_and_mode, (errors, words) in error_counts.items():
                if not all(isinstance(value, int) and value >= 0 for value in (errors, words)):
                    raise ValueError(f"Invalid error counts for {split}:{index}")
                for group in groups:
                    value = totals[f"{group}/{method_and_mode}"]
                    value[0] += errors
                    value[1] += words
                    value[2] += 1
            if export_counts is not None:
                exported = dict(split=split, index=index, chunked=row["chunked"],
                                heldout_text=row.get("heldout_text"), error_counts=error_counts)
                export_counts.write(json.dumps(exported, separators=(",", ":")) + "\n")
    if len(observed) != recorded or (complete and chunks != report["chunked_utterances"]):
        raise ValueError("Predictions are missing or chunk metadata differs")
    computed = {
        name: dict(errors=e, words=w, utterances=n, wer=e/max(1,w))
        for name, (e,w,n) in totals.items()
    }
    if computed != report["totals"]:
        raise ValueError("WER totals do not match the saved predictions")
    return report, complete


def print_medical_run(run):
    report, complete = load_medical_run(run, verify_progress=True)
    source = ("предсказания и эталоны" if (Path(run) / "predictions.jsonl").is_file()
              else "сохранённые числа ошибок и слов для каждой записи")
    print(f"{'Полная оценка' if complete else 'Промежуточная оценка'}. Источник пересчёта: {source}.")
    print(f"Обработано записей: {report['utterances_complete']} / {report['utterances_expected']}")
    for split, expected in SPLITS.items():
        count = report["totals"].get(f"{split}_all/greedy/standard", {}).get("utterances", 0)
        coverage = "полная выборка" if count == expected else "частичная выборка"
        print(f"{split}: {count} / {expected}, {coverage}.")
    for group in ("medical_all", "medical_heldout_texts", "medical_LM_training_texts", "test_all"):
        for method in METHODS:
            values = [report["totals"].get(f"{group}/{method}/{mode}") for mode in NORMALIZERS]
            if not all(values):
                continue
            columns = " · ".join(f"{mode}: {m['errors']}/{m['words']} ({m['wer']:.2%})"
                                 for mode, m in zip(NORMALIZERS, values, strict=True))
            print(f"{group} · {method} · {values[0]['utterances']} записей · {columns}")
    return complete

def load_own_beam_run(files, *, recorded_checkpoint_sha256=None):
    files = Path(files)
    final = files / "own-conformer-beam.json"
    if not final.is_file():
        return None
    report = json.loads(final.read_text(encoding="utf-8"))
    frozen_dev = json.loads((files / "own-conformer-beam.dev.json").read_text(encoding="utf-8"))
    progress = json.loads((files / "own-conformer-beam.progress.json").read_text(encoding="utf-8"))
    if {key: value for key, value in report.items() if key != "test"} != frozen_dev:
        raise ValueError("The final report does not preserve the dev result set before test")
    checkpoint = (sha256((files / "ctc-full.pt").read_bytes()).hexdigest()
                  if recorded_checkpoint_sha256 is None else recorded_checkpoint_sha256)
    identity = progress["identity"]
    if (report["checkpoint_sha256"] != checkpoint or identity["checkpoint_sha256"] != checkpoint
            or report["tuned_split"] != "dev-clean" or report["train_transcripts"] != 28539
            or report["train_text_split"] != "train-clean-100"
            or identity["beam_size"] != report["beam_size"]
            or identity["cpu_threads"] != report["cpu_threads"]):
        raise ValueError("Beam report uses a different checkpoint, split or decoder configuration")

    if progress["dev"]["grid"] != [list(pair) for pair in OWN_DEV_GRID]:
        raise ValueError("Dev tuning grid differs from the recorded protocol")
    alpha, beta = min(OWN_DEV_GRID, key=lambda pair: report["dev"][f"ngram:{pair[0]}:{pair[1]}"]["word_errors"])
    if report["selected"] != {"alpha": alpha, "beta": beta} or progress["test"]["grid"] != [[alpha, beta]]:
        raise ValueError("Test must preserve the minimum-error parameters found on dev")
    for split, expected in (("dev", 2703), ("test", 2620)):
        summary = progress[split]
        words = summary["word_total"]
        expected_keys = {"greedy", "beam", *(f"ngram:{a}:{b}" for a, b in summary["grid"])}
        if (words <= 0 or summary["processed"] != expected or set(summary["errors"]) != expected_keys
                or not all(isinstance(errors, int) and errors >= 0 for errors in summary["errors"].values())):
            raise ValueError(f"Incomplete {split} beam evaluation")
        metrics = {
            key: dict(utterances=expected, word_errors=errors, reference_words=words, wer=errors / words)
            for key, errors in summary["errors"].items()
        }
        if metrics != report[split]:
            raise ValueError(f"Saved {split} beam totals differ from the report")
    return report


def print_own_beam_run(files, *, recorded_checkpoint_sha256=None):
    report = load_own_beam_run(files, recorded_checkpoint_sha256=recorded_checkpoint_sha256)
    if report is None:
        path = Path(files) / "own-conformer-beam.progress.json"
        if path.is_file():
            status = json.loads(path.read_text(encoding="utf-8"))
            for split, total in (("dev", 2703), ("test", 2620)):
                count = status.get(split, {}).get("processed", 0)
                print(f"{split}: {count} / {total} записей в журнале")
        print("Итоговая оценка лучевого поиска ожидается.")
        return False
    alpha, beta = report["selected"]["alpha"], report["selected"]["beta"]
    chosen = f"ngram:{alpha}:{beta}"
    print(f"Выбрано на dev-clean: alpha={alpha}, beta={beta}. На test-clean параметры фиксированы.")
    for split in ("dev", "test"):
        for method in ("greedy", "beam", chosen):
            metric = report[split][method]
            print(f"{split} · {method} · {metric['utterances']} записей · {metric['word_errors']}/"
                  f"{metric['reference_words']} слов · WER {metric['wer']:.2%}")
    return True
