"""Assemble AudioLLM evidence without rerunning inference or training."""
import argparse
import ast
from base64 import b64encode
from collections import Counter
from contextlib import closing
from hashlib import file_digest, sha256
from html import escape
import json
from math import isfinite
import os
from pathlib import Path
import re
import sqlite3
import sys
from tempfile import NamedTemporaryFile

import local_runtime
from mmlu_progress import load_records
from hw12_package import BASELINE_REPORT, MANIFEST, build_package, verify_package, verify_packaged_lineage
from mmlu_protocol import (CATEGORY, CATEGORY_SHARD_ROWS, CHECKPOINT, CHECKPOINT_REVISION, CHECKPOINT_SHA256,
                           DATA_REVISION, DATASET, PROTOCOL, QWEN_REVISION, WHISPER_REVISION, psychology_rows)


HERE = Path(__file__).resolve().parent
SOURCE_NAME = "AudioLLM.ipynb"
QA_SET = "overfit-reviewed-six.json"
QA_SHA256 = "e931fe05878793e8da50fa50ad8e00925d13e4d0f6697812f98b992f88a08738"
EXAMPLE_NAMES = {"gagarin_eng.mp3", "gagarin.mp3"}
SPLIT_SIZE = sum(CATEGORY_SHARD_ROWS.values())
DIGEST = re.compile(r"[0-9a-f]{64}")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def optional_json(path):
    return read_json(path) if path.is_file() else None


def file_sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_json(path, payload):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write((json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def row_key(item):
    return f"{item['shard']}:{item['group']}:{item['index']}"


def match_source_rows(benchmark, source_rows):
    seen = set()
    for shard, group, index, answer, audio in source_rows:
        key = f"{shard}:{group}:{index}"
        label = re.match(r"^([ABCD])\.\s", answer)
        raw = audio["bytes"]
        record = benchmark.get(key)
        if (key in seen or record is None or not raw or label is None
                or record["expected"] != label[1] or record["audio_sha256"] != sha256(raw).hexdigest()):
            raise ValueError(f"Pinned evaluation source does not match saved answer/audio for {key}")
        seen.add(key)
    if seen != benchmark.keys():
        raise ValueError("The saved benchmark contains keys outside the pinned category")


def validate_benchmark(files, benchmark):
    proof = files / "real-last-token-parity.json"
    proof_sha = file_sha(proof) if proof.is_file() else None
    counts = Counter()
    for key, record in benchmark.items():
        probabilities = record["probabilities"]
        if (key != row_key(record) or record["shard"] not in CATEGORY_SHARD_ROWS
                or any(type(record[field]) is not int or record[field] < 0 for field in ("group", "index"))
                or record["expected"] not in {"A", "B", "C", "D"}
                or not DIGEST.fullmatch(record["audio_sha256"]) or type(record["truncated"]) is not bool
                or set(probabilities) != set("ABCD")
                or not all(isfinite(value) and 0 <= value <= 1 for value in probabilities.values())
                or sum(probabilities.values()) > 1 + 1e-6
                or record["predicted"] != max("ABCD", key=probabilities.get)):
            raise ValueError(f"Invalid saved benchmark row: {key}")
        if "vocab_projection" in record and (not proof_sha or record["vocab_projection"] !=
                                            dict(mode="last_token", parity_receipt_sha256=proof_sha)):
            raise ValueError(f"Last-token row lacks its original parity proof: {key}")
        counts[record["shard"]] += 1
    if any(count > CATEGORY_SHARD_ROWS[shard] for shard, count in counts.items()):
        raise ValueError("A saved shard exceeds the pinned category size")
    return dict(counts)


def collect_mmlu(files, *, verify_source=False):
    manifest = read_json(files / "course-audio-examples.json")
    hashes = {item["filename"]: item["sha256"] for item in manifest}
    if len(manifest) != len(EXAMPLE_NAMES) or hashes.keys() != EXAMPLE_NAMES:
        raise ValueError("Expected exactly the two course audio examples")
    identity = dict(dataset=DATASET, dataset_revision=DATA_REVISION, split="test", category=CATEGORY,
                    checkpoint=CHECKPOINT, checkpoint_revision=CHECKPOINT_REVISION, checkpoint_sha256=CHECKPOINT_SHA256,
                    whisper_revision=WHISPER_REVISION, qwen_revision=QWEN_REVISION, limit=0, protocol=PROTOCOL,
                    example_sha256=hashes)
    journal = files / "mmlu-psychology.progress.sqlite"
    final = optional_json(files / "mmlu-psychology.json")
    config = None
    generation, benchmark = {}, {}
    if journal.is_file():
        with closing(sqlite3.connect(journal.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)) as db:
            db.execute("BEGIN")
            config = json.loads(db.execute("SELECT json FROM run_config WHERE singleton=1").fetchone()[0])
            generation, benchmark = load_records(db, "generation"), load_records(db, "benchmark")
    if config is not None and config != identity:
        raise ValueError("SQLite journal does not match the pinned full benchmark settings")
    if generation.keys() - hashes.keys():
        raise ValueError("Unexpected generation example in SQLite")
    directory = files / "course-audio"
    if not directory.is_dir():
        directory = local_runtime.local_path("datasets", "dls-speech-audiollm-examples")
    demos = []
    for item in manifest:
        name = item["filename"]
        if name not in generation:
            continue
        entry = generation[name]
        raw = (directory / name).read_bytes()
        if (len(raw) != item["size"] or sha256(raw).hexdigest() != item["sha256"]
                or entry["audio"] != name or entry["audio_sha256"] != item["sha256"]
                or not entry["generated"].strip()):
            raise ValueError(f"Saved answer and source audio do not match: {name}")
        demos.append((entry, raw))
    counts = validate_benchmark(files, benchmark)
    status = dict(rows=len(benchmark), expected=SPLIT_SIZE, shard_counts=counts, final=None)
    if final is None:
        return demos, status
    if config is None or any(final.get(key) != value for key, value in identity.items()):
        raise ValueError("Final JSON does not match the checkpoint, dataset and protocol")
    rows = final["rows"]
    if (final["full_category"] is not True or counts != CATEGORY_SHARD_ROWS
            or final["shard_counts"] != counts or final["count"] != SPLIT_SIZE or len(rows) != SPLIT_SIZE
            or {row_key(row): row for row in rows} != benchmark):
        raise ValueError("Final MMLU report does not have exact full coverage and SQLite parity")
    answers = final["generation_examples"]
    if len(answers) != len(EXAMPLE_NAMES) or len(demos) != len(EXAMPLE_NAMES) or {
            entry["audio"]: entry for entry in answers} != generation:
        raise ValueError("Final generation answers differ from the saved SQLite entries")
    correct = sum(row["predicted"] == row["expected"] for row in benchmark.values())
    cropped = sum(row["truncated"] for row in benchmark.values())
    accuracy = correct / SPLIT_SIZE
    if (final["correct"], final["accuracy"], final["truncated"]) != (correct, accuracy, cropped):
        raise ValueError("Final accuracy was not computed from the saved answers")
    if verify_source:
        match_source_rows(benchmark, psychology_rows())
    status["final"] = dict(correct=correct, accuracy=accuracy, truncated=cropped,
                           accuracy_above_04=accuracy > .4, accuracy_above_03=accuracy > .3,
                           exact_pinned_source_verified=verify_source)
    return demos, status


def check_history(report, epoch_limit):
    history = report["history"]
    if (report["dataset_sha256"] != QA_SHA256 or report["rows"] != 6
            or not isfinite(report["initial_loss"]) or report["initial_loss"] < 0
            or [row["epoch"] for row in history] != list(range(1, len(history) + 1))
            or len(history) > epoch_limit
            or any(not isfinite(row["training_loss"]) or row["training_loss"] < 0 for row in history)):
        raise ValueError("The overfit history does not match the six-example experiment")
    return history


def check_training_completion(history, epoch_limit, target, criterion_met):
    losses = [row["training_loss"] for row in history]
    if (not losses or any(loss < target for loss in losses[:-1])
            or criterion_met is not (losses[-1] < target)
            or (len(losses) != epoch_limit and criterion_met is False)):
        raise ValueError("Training stopped before its configured final epoch or early-stop criterion")
    return losses[-1]


def verify_trained_artifacts(files, report, progress, examples, *, extension_epoch_limit=None):
    baseline = local_runtime.local_path("models", "dls-speech-audiollm-overfit")
    directory = baseline if extension_epoch_limit is None else baseline / f"extension-to-{extension_epoch_limit}"
    if directory.resolve() != directory:
        raise ValueError("The continuation must be stored separately from the baseline")
    checkpoint = directory / f"checkpoint-{QA_SHA256}.pt"
    adapter_path = directory / f"adapter-{QA_SHA256[:12]}.pt"
    hashes = dict(training_checkpoint_sha256=file_sha(checkpoint), adapter_sha256=file_sha(adapter_path))
    if any(report.get(key) != value for key, value in hashes.items()):
        raise ValueError("Exported adapter or training checkpoint checksum differs from the final report")
    import torch
    from audio_components import AudioAdapter
    from overfit_adapter import (BASELINE_EPOCHS, CHECKPOINT_VERSION, LEARNING_RATE, MAX_GRAD_NORM,
                                 SEED, TARGET_LOSS, WEIGHT_DECAY, extension_plan, verify_extension_progress)

    epoch_limit = BASELINE_EPOCHS
    lineage = {}
    if extension_epoch_limit is not None:
        original, original_progress, provenance = extension_plan(files, baseline, QA_SHA256, extension_epoch_limit)
        verify_extension_progress(progress, original_progress, provenance)
        epoch_limit = extension_epoch_limit
        lineage = dict(continuation=provenance, baseline_source_sha256={
            name: file_sha(files / name) for name in ("overfit-result.json", "overfit-resumable-progress.json")
        })

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["version"] != CHECKPOINT_VERSION:
        raise ValueError("Unexpected training checkpoint version")
    identity = saved["identity"]
    if extension_epoch_limit is not None:
        base_saved = torch.load(original, map_location="cpu", weights_only=True)
        if (base_saved["version"] != CHECKPOINT_VERSION or base_saved["identity"] != identity
                or base_saved["report"] != original_progress
                or base_saved["next_epoch"] != BASELINE_EPOCHS + 1):
            raise ValueError("Continuation checkpoint identity differs from the original checkpoint")
        del base_saved
        lineage["checkpoint_identity_sha256"] = sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
    model = identity["model_config"]
    expected_revisions = ("973afd24965f72e36ca33b3055d56a652f456b4d", "c1899de289a04d12100db370d81485cdf75e47ca")
    expected_model = dict(whisper_model="openai/whisper-small", llm_model="Qwen/Qwen3-0.6B",
                          whisper_revision=expected_revisions[0], llm_revision=expected_revisions[1],
                          adapter_hidden_dim=1024, adapter_num_layers=2, adapter_dropout=0,
                          subsample_factor=4, freeze_whisper=True, freeze_llm=True)
    audio_hashes = [file_sha(local_runtime.resolve_audio_path(row["audio_path"], files)) for row in examples]
    if (model != expected_model or identity["manifest_sha256"] != QA_SHA256
            or identity["audio_sha256"] != audio_hashes
            or set(identity["frozen_fingerprints"]) != {"whisper", "qwen"}
            or not all(DIGEST.fullmatch(value) for value in identity["frozen_fingerprints"].values())
            or len(identity["preprocessed_fingerprints"]) != len(examples)
            or not all(DIGEST.fullmatch(value) for value in identity["preprocessed_fingerprints"])
            or identity["llm_dtype"] != "torch.bfloat16"
            or identity["seed"] != SEED or identity["epochs"] != BASELINE_EPOCHS or identity["optimizer"] != "AdamW"
            or identity["learning_rate"] != LEARNING_RATE or identity["weight_decay"] != WEIGHT_DECAY
            or identity["max_grad_norm"] != MAX_GRAD_NORM or identity["target_loss"] != TARGET_LOSS
            or identity["loss"] != "causal_answer_positions_v1"):
        raise ValueError("Training checkpoint identity does not match the reviewed experiment")
    cache = identity.get("whisper_cache")
    cache_format = report.get("whisper_cache_format")
    if cache is not None:
        if (cache["format"] != "frozen-eval-hidden-state-cpu-v1" or cache_format != cache["format"]
                or identity["device"] != "cpu" or len(cache["fingerprints"]) != len(examples)
                or not all(DIGEST.fullmatch(value) for value in cache["fingerprints"])):
            raise ValueError("Stored Whisper feature fingerprints do not match the training mode")
    elif cache_format is not None:
        raise ValueError("The cached Whisper features are missing from the training identity")
    report_fields = {key: report[key] for key in saved["report"]}
    if (saved["report"] != report_fields or saved["report"] != progress
            or report["trainable"] != "audio_adapter" or report["loss_projection"] != identity["loss"]
            or (report["whisper_revision"], report["qwen_revision"]) != expected_revisions):
        raise ValueError("Saved training journal, checkpoint and final report do not agree")
    history = check_history(progress, epoch_limit)
    if saved["next_epoch"] != len(history) + 1:
        raise ValueError("Saved next epoch differs from the completed training history")
    final_loss = check_training_completion(history, epoch_limit, TARGET_LOSS, report["criterion_met"])
    predictions = report["generation_on_training_examples"]
    if len(predictions) != 3 or any(
            prediction["question"] != example["question"] or prediction["expected"] != example["answer"]
            or not isinstance(prediction["generated"], str)
            for prediction, example in zip(predictions, examples[:3], strict=True)):
        raise ValueError("Training generation examples differ from the selected QA inputs")

    adapter = torch.load(adapter_path, map_location="cpu", weights_only=True)
    trained = saved["adapter"]
    with torch.device("meta"):
        expected = AudioAdapter(whisper_dim=768, llm_dim=1024, hidden_dim=1024, num_layers=2,
                                dropout=0, subsample_factor=4).state_dict()
    if (adapter.keys() != expected.keys() or trained.keys() != expected.keys()
            or any(value.shape != expected[name].shape or value.dtype != trained[name].dtype
                   or not torch.isfinite(value).all() or not torch.equal(value, trained[name])
                   for name, value in adapter.items())):
        raise ValueError("Exported weights differ from the trained adapter or have invalid shapes")
    optimizer = saved["optimizer"]
    state = optimizer["state"]
    groups = optimizer["param_groups"]
    if (len(groups) != 1 or set(groups[0]["params"]) != set(state) or len(state) != len(expected)
            or groups[0]["lr"] != LEARNING_RATE or groups[0]["weight_decay"] != WEIGHT_DECAY):
        raise ValueError("Saved AdamW parameters differ from the training identity")
    for ident, parameter in zip(groups[0]["params"], trained.values(), strict=True):
        item = state[ident]
        steps = item["step"].item()
        moments = [item["exp_avg"], item["exp_avg_sq"]]
        if steps != len(examples) * len(history) or any(
                value.shape != parameter.shape or value.dtype != parameter.dtype
                or not torch.isfinite(value).all() for value in moments):
            raise ValueError("Saved AdamW state does not account for all completed training steps")
    return dict(epochs=len(history), epoch_limit=epoch_limit, final_loss=final_loss,
                loss_below_02=report["criterion_met"], whisper_cache_format=cache_format, **hashes, **lineage)


def collect_overfit(files, *, extension_epoch_limit=None):
    path = files / QA_SET
    if file_sha(path) != QA_SHA256:
        raise ValueError("The six reviewed training pairs changed")
    examples = read_json(path)
    if len(examples) != 6 or len({row["audio_path"] for row in examples}) != 6:
        raise ValueError("Expected six distinct reviewed training pairs")
    report_dir = files
    provenance = None
    if extension_epoch_limit is not None:
        if (files / MANIFEST).is_file() or extension_epoch_limit <= 15:
            raise ValueError("Choose a continuation limit over 15 from the source workspace")
        baseline = local_runtime.local_path("models", "dls-speech-audiollm-overfit")
        report_dir = baseline / f"extension-to-{extension_epoch_limit}"
        if report_dir.resolve() != report_dir:
            raise ValueError("The continuation directory must be separate from the baseline")
        from overfit_adapter import extension_plan, verify_extension_progress

        _, original_progress, provenance = extension_plan(files, baseline, QA_SHA256, extension_epoch_limit)
    progress = optional_json(report_dir / "overfit-resumable-progress.json")
    historical = optional_json(files / "overfit-progress.json") if extension_epoch_limit is None else None
    report = optional_json(report_dir / "overfit-result.json")
    status = dict(progress=progress, historical=historical, final=None, continuation=provenance)
    if progress is not None:
        if provenance is not None:
            check_history(progress, extension_epoch_limit)
            verify_extension_progress(progress, original_progress, provenance)
        elif not (files / MANIFEST).is_file():
            check_history(progress, 15)
    if report is not None:
        if progress is None:
            raise ValueError("Overfit result lacks the resumable training journal")
        if (files / MANIFEST).is_file():
            receipt = read_json(files / MANIFEST)["overfit"]
            history = check_history(progress, receipt["epoch_limit"])
            loss = check_training_completion(history, receipt["epoch_limit"], .2, report["criterion_met"])
            if (len(history) != receipt["epochs"] or loss != receipt["final_loss"]
                    or progress["history"] != report["history"]
                    or report["criterion_met"] != receipt["loss_below_02"]
                    or any(receipt[key] != report[key] for key in ("adapter_sha256", "training_checkpoint_sha256"))):
                raise ValueError("Packaged training records differ from the build-time verification")
            verify_packaged_lineage(files, receipt, progress, report)
            status["final"] = receipt
        else:
            if extension_epoch_limit is None:
                status["final"] = verify_trained_artifacts(files, report, progress, examples)
            else:
                status["final"] = verify_trained_artifacts(
                    files, report, progress, examples, extension_epoch_limit=extension_epoch_limit)
        status["report"] = report
    return status


def benchmark_text(status, *, working_extension=False):
    final = status["final"]
    if working_extension:
        coverage = f"MMLU-Speech: {status['rows']} из {status['expected']} ответов в SQLite.\n"
        if final is None:
            reason = ("Ожидается итоговый отчёт." if status["rows"] == status["expected"]
                      else "Оценка ещё не завершена.")
            return coverage + reason + "\n"
        return (coverage + "Итоговый отчёт совпадает с SQLite. Сверка с исходной выборкой выполняется при сборке.\n"
                + benchmark_text(status))
    if final is None:
        return f"В SQLite {status['rows']} из {status['expected']} ответов. Итоговая accuracy ожидается.\n"
    return (f"Accuracy: {final['correct']}/{status['expected']} = {final['accuracy']:.4f}\n"
            f"Accuracy выше 0,4: {'да' if final['accuracy_above_04'] else 'нет'}\n"
            f"Accuracy выше 0,3: {'да' if final['accuracy_above_03'] else 'нет'}\n"
            f"Записей длиннее 30 секунд: {final['truncated']}\n")


def training_text(status):
    final = status["final"]
    if final is not None:
        lines = [f"Завершено эпох: {final['epochs']} из {final['epoch_limit']}.",
                 f"Итоговый loss: {final['final_loss']:.6f}.",
                 f"Loss ниже 0,2: {'да' if final['loss_below_02'] else 'нет'}."]
        for entry in status["report"]["generation_on_training_examples"]:
            lines.append(f"{entry['question']}\nЭталон — {entry['expected']}. Ответ модели — {entry['generated']}")
        return "\n".join(lines) + "\n"
    if status["progress"] is not None:
        history = status["progress"]["history"]
        epochs = len(history)
        origin = status.get("continuation")
        if origin is not None:
            baseline, limit = origin["baseline_epochs"], origin["epoch_limit"]
            criterion = "достигнут" if status["progress"]["criterion_met"] else "пока не достигнут"
            return (f"Завершено эпох: {epochs} из {limit}. Базовый прогон: {baseline}. "
                    f"Дополнительных эпох: {epochs - baseline}.\n"
                    f"Loss после последней сохранённой эпохи: {history[-1]['training_loss']:.6f}. "
                    f"Порог < 0,2 {criterion}.\n"
                    "Итоговый экспорт адаптера и отчёт продолжения ожидаются.\n")
        return f"В новом журнале завершено эпох: {epochs}. Итоговые веса и отчёт ещё не подтверждены.\n"
    if status.get("continuation") is not None:
        next_epoch = status["continuation"]["baseline_epochs"] + 1
        return f"Базовый чекпойнт и экспорт сверены по SHA-256. Продолжение готово к старту с эпохи {next_epoch}.\n"
    historical = status["historical"]
    prefix = f"В прежнем журнале есть {len(historical['history'])} замера по эпохам без сохранённых весов. " if historical else ""
    return prefix + "Подтверждённый прогон на шести примерах ожидается.\n"


def demo_html(entry, raw):
    audio = b64encode(raw).decode("ascii")
    return (f'<p><strong>{escape(entry["audio"])}</strong></p>'
            f'<audio controls preload="none" src="data:audio/mpeg;base64,{audio}"></audio>'
            f'<p>{escape(entry["generated"])}</p>')


def stream(text):
    return {"output_type": "stream", "name": "stdout", "text": text.splitlines(keepends=True)}


def display_html(markup):
    return {"output_type": "display_data", "metadata": {}, "data": {"text/html": [markup]}}


def training_plot(status):
    progress = status["progress"]
    if progress is None or not progress["history"]:
        return None

    from io import BytesIO
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(7, 3.5), dpi=130, layout="constrained")
    FigureCanvasAgg(fig)
    axis = fig.subplots()
    x = [row["epoch"] for row in progress["history"]]
    y = [row["training_loss"] for row in progress["history"]]
    axis.plot(x, y, "o-", color="#2869a3", label="Loss на обучающих парах")
    axis.axhline(.2, linestyle="--", color="#a64b22", label="Порог 0,2")
    axis.set(xlabel="Эпоха", ylabel="Средний loss на токен", ylim=(0, None))
    axis.legend()
    axis.grid(alpha=.2)
    out = BytesIO()
    fig.savefig(out, format="png")
    return out.getvalue()


def update_notebook(notebook, demos, mmlu, overfit, complete, *, working_extension=False):
    by_id = {cell["id"]: cell for cell in notebook["cells"]}
    if len(by_id) != len(notebook["cells"]):
        raise ValueError("Duplicate notebook cell IDs")

    def set_cell(key, text, outputs=()):
        cell = by_id[key]
        cell["source"] = text.splitlines(keepends=True)
        if cell["cell_type"] == "code":
            cell["execution_count"] = (1 + sum(c["cell_type"] == "code"
                                              for c in notebook["cells"][:notebook["cells"].index(cell)])
                                       if outputs else None)
            cell["outputs"] = list(outputs)

    status = ("Полный MMLU-Speech и сохранённые веса обученного адаптера проверены."
              if complete else "Рабочий ноутбук. Окончание полного теста и обучения проверяется отдельно.")
    set_cell("t54-01", "# DLS Speech · Audio Language Model\n\n" + status + "\n\n"
             "Whisper и Qwen соединены обучаемым аудиоадаптером. Для обучения используются проверенные "
             "вопросы и ответы по аудио. Официальный чекпойнт курса оценивается отдельно на MMLU-Speech.\n\n"
             "При подготовке кода и проверке результатов использовался Codex.\n")
    first = "".join(by_id["t54-02"]["source"])
    first = first.replace('locations = [cwd, cwd / "files", cwd / work_name / "files"]',
                          'locations = [cwd, cwd / "files", cwd.parent / "files", cwd / work_name / "files"]')
    set_cell("t54-02", first)
    set_cell("t54-10", """### Проверка переобучения на малой выборке

Whisper-small и Qwen3-0.6B заморожены. Адаптер обучается на шести проверенных QA-парах. После каждой эпохи измеряется средний loss на токенах ответа. Порог задания — loss ниже 0,2. Завершённый прогон может закончиться раньше при достижении порога либо пройти все 15 эпох.

Команда из `files` для запуска или возобновления — `python -B -X utf8 overfit_adapter.py --reviewed overfit-reviewed-six.json --epochs 15 --threads 1 --device cpu --cache-whisper-features`. Этот режим один раз вычисляет выходы замороженного Whisper для шести записей. Адаптер и состояние обучения сохраняются вне Google Диска. При возобновлении сверяются хеши признаков и число потоков. Эквивалентность проверена на малых моделях в [CPU-тесте](overfit-whisper-cache-verification.json). Исторические измерения без сохранённых весов относятся к отдельному прогону.
""")
    lineage = (overfit["final"] or {}).get("continuation")
    if lineage:
        limit = lineage["epoch_limit"]
        original_epochs = lineage["baseline_epochs"]
        first = original_epochs + 1
        set_cell("t54-10", f"""### Переобучение адаптера

Сначала адаптер обучался {original_epochs} эпох на шести проверенных QA-парах. С эпохи {first} обучение продолжалось с теми же данными, замороженными Whisper и Qwen, с восстановлением весов адаптера, AdamW и RNG. Предел продолжения — {limit} эпох суммарно. Для остановки использовался порог loss ниже 0,2.

[Отчёт базового прогона]({BASELINE_REPORT}) · [Отчёт продолжения](overfit-result.json) · [Хеши и проверка происхождения](hw12-package.json)

В README приведены команды запуска, восстановления и независимой проверки.
""")
    if working_extension:
        origin = overfit["continuation"]
        baseline, limit = origin["baseline_epochs"], origin["epoch_limit"]
        set_cell("t54-10", f"""### Продолжение обучения адаптера

Базовый прогон завершил {baseline} эпох. Продолжение использует те же шесть QA-пар и начинается с эпохи {baseline + 1} после восстановления адаптера, AdamW и RNG. Общий предел — {limit} эпох, целевой loss — меньше 0,2.

[Базовый отчёт](overfit-result.json) · [Проверка и сборка продолжения](overfit-continuation.md)
""")
    training_args = f", extension_epoch_limit={overfit['continuation']['epoch_limit']}" if working_extension else ""
    set_cell("t54-11", f'''from build_audiollm_notebook import collect_overfit, training_text

overfit = collect_overfit(files{training_args})
print(training_text(overfit), end="")
''', [stream(training_text(overfit))])
    plot = training_plot(overfit) if overfit["progress"] is not None else None
    plot_output = [{"output_type": "display_data", "metadata": {},
                    "data": {"image/png": b64encode(plot).decode("ascii")}}] if plot else []
    set_cell("t54-12", '''from build_audiollm_notebook import training_plot

plot = training_plot(overfit)
if plot:
    from IPython.display import Image, display
    display(Image(data=plot))
''', plot_output)
    set_cell("t54-13", """## 3. Генерация и MMLU-Speech

Официальный чекпойнт курса использует Whisper-medium и Qwen2.5-1.5B-Instruct. На срезе `high_school_psychology` запрос заканчивается на `Answer:`. Ответ выбирается по максимальной вероятности среди токенов ` A`, ` B`, ` C` и ` D`. Модель получает до 30 секунд записи.

Полная оценка включает 550 уникальных вопросов из трёх шардов, по 124, 285 и 141 записи. Сборка сверяет ID, эталон и хеш аудио каждой записи с закреплённой ревизией исходного набора, затем пересчитывает accuracy из ответов SQLite. Пороги 0,4 и 0,3 проверяются отдельно от полноты выборки.

[Команда запуска и продолжения](run-mmlu-psychology.md) · [Скрипт оценки](evaluate_course_model.py)
""")
    set_cell("t54-examples", '''from build_audiollm_notebook import collect_mmlu, demo_html
from IPython.display import HTML, display

demos, mmlu = collect_mmlu(files)
for entry, raw in demos:
    display(HTML(demo_html(entry, raw)))
''', [display_html(demo_html(entry, raw)) for entry, raw in demos])
    benchmark_args = ", working_extension=True" if working_extension else ""
    set_cell("t54-14", f'''from build_audiollm_notebook import benchmark_text

print(benchmark_text(mmlu{benchmark_args}), end="")
''', [stream(benchmark_text(mmlu, working_extension=working_extension))])
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
    return notebook


def extension_destination(path):
    candidate = Path(os.path.abspath(path))
    if candidate.resolve() != candidate or not candidate.parent.is_dir():
        raise ValueError("Choose an output path in an existing directory without links")
    for protected in (HERE, HERE.parent / "results"):
        if candidate.is_relative_to(protected) or protected.is_relative_to(candidate):
            raise ValueError("The continuation output must be separate from files and results")
    return candidate


def main():
    if sys.stdout.encoding is not None and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true", help="Check journals without writing a notebook")
    mode.add_argument("--refresh-working", action="store_true",
                      help="Update the working notebook and index from a continuation, without building a package")
    parser.add_argument("--overfit-extension-epochs", type=int,
                        help="Select the isolated continuation by its total epoch limit")
    parser.add_argument("--output-dir", type=Path, help="Separate destination for the continuation package")
    args = parser.parse_args()
    extension = args.overfit_extension_epochs is not None
    if extension and args.overfit_extension_epochs <= 15:
        parser.error("The continuation epoch limit must exceed 15")
    if args.refresh_working and not extension:
        parser.error("--refresh-working requires --overfit-extension-epochs")
    extension_build = extension and not (args.status or args.refresh_working)
    if (args.output_dir is not None) != extension_build:
        parser.error("--output-dir is required only when building a continuation package.")
    packaged = (HERE / MANIFEST).is_file()
    if packaged:
        if not args.status:
            parser.error("Use --status in a delivered HW12 package")
        verify_package(HERE)
    if extension_build:
        from filelock import FileLock, Timeout

        destination = extension_destination(args.output_dir)
        baseline = local_runtime.local_path("models", "dls-speech-audiollm-overfit")
        lock = FileLock(str(baseline / "overfit.lock"), timeout=0)
        try:
            with lock:
                run_build(args, destination)
        except Timeout as error:
            raise ValueError("Training is active. Wait for the continuation to finish before building.") from error
    else:
        run_build(args)


def run_build(args, extension_output=None):
    working = args.refresh_working
    demos, mmlu = collect_mmlu(HERE, verify_source=not (args.status or working))
    overfit = collect_overfit(HERE, extension_epoch_limit=args.overfit_extension_epochs)
    complete = (not working and mmlu["final"] is not None and overfit["final"] is not None and len(demos) == 2)
    print(benchmark_text(mmlu, working_extension=working) + training_text(overfit), end="")
    print(f"Аудиопримеры сверены с SQLite: {len(demos)} из 2.")
    if args.status:
        return
    if extension_output is not None:
        final = overfit["final"]
        if not complete or not final["loss_below_02"]:
            raise ValueError("Continuation needs complete MMLU, a verified export and loss below 0.2")
    source = HERE / SOURCE_NAME
    notebook = update_notebook(read_json(source), demos, mmlu, overfit, complete, working_extension=working)
    destination = ((extension_output or HERE.parent / "results") / SOURCE_NAME if complete else source)
    if complete:
        build_package(HERE, destination.parent, notebook, demos, mmlu, overfit,
                      file_sha=file_sha, write_json=write_json, check_mmlu=collect_mmlu,
                      check_overfit=collect_overfit, resolve_audio=local_runtime.resolve_audio_path)
    else:
        write_json(destination, notebook)
    if extension_output is not None:
        print(f"Сохранён {destination}.")
        return
    working_metadata = {}
    if working:
        baseline = overfit["continuation"]["baseline_epochs"]
        history = overfit["progress"]["history"] if overfit["progress"] else []
        working_metadata = dict(overfit_continuation=overfit["continuation"],
                                additional_overfit_epochs=max(0, len(history) - baseline))
    write_json(HERE / "audiollm-build.json",
               {"notebook": "results/AudioLLM.ipynb" if complete else "files/AudioLLM.ipynb",
                "notebook_sha256": file_sha(destination), "complete": complete, "mmlu": mmlu,
                "overfit": overfit["final"], "new_overfit_epochs": len(overfit["progress"]["history"]) if overfit["progress"] else 0,
                "verified_examples": [entry for entry, _ in demos], **working_metadata})
    print(f"Сохранён {destination.parent.name}/{destination.name}.")


if __name__ == "__main__":
    main()
