"""Export and verify a completed AudioLLM submission without model weights."""
from contextlib import closing
from hashlib import file_digest
import json
from pathlib import Path
import re
from shutil import copyfile
import sqlite3
from tempfile import TemporaryDirectory


MANIFEST = "hw12-package.json"
JOURNAL = "mmlu-psychology.progress.sqlite"
BASELINE_REPORT = "overfit-baseline-result.json"
PREDECESSOR_REPORT = "overfit-limit22-result.json"
TRANSITION_RECEIPT = "overfit22-to26-resume-receipt.json"
TRANSITION_FIELDS = (
    "verified_at", "source_sha256", "destination_sha256", "completed_epoch", "next_epoch",
    "previous_limit", "new_limit", "all_other_checkpoint_fields_equal", "changed_fields",
    "source_final_report_sha256",
)
SUPPORT = (
    "answer_token_loss.py", "audio_components.py", "audio_data.py", "audio_model.py",
    "build_audiollm_notebook.py", "hw12_package.py", "local_runtime.py",
    "evaluate_course_model.py", "mmlu_model_loader.py", "mmlu_progress.py", "mmlu_protocol.py",
    "generate_qa.py", "overfit_adapter.py", "prepare_qa_pool.py", "prepare_tokenizer.py",
    "course-audio-examples.json", "tokenizer-source.json", "qa-pool-source.json",
    "qa-review-pool-final.json", "generated-qa-reviewed-eight.json", "overfit-reviewed-six.json",
    "real-last-token-parity.json", "overfit-whisper-cache-verification.json", "mmlu-psychology.json",
)


def verify_package(directory, *, check_notebook=True):
    receipt = json.loads((directory / MANIFEST).read_bytes())
    for name, expected in receipt["files"].items():
        if name == "AudioLLM.ipynb" and not check_notebook:
            continue
        path = directory / name
        if not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError(f"Packaged path escapes HW12: {name}")
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Packaged file differs from the verified build: {name}")
    return receipt


def portable_report(report):
    return {name: value for name, value in report.items() if name not in {"checkpoint_path", "adapter_path"}}


def verify_packaged_lineage(directory, final, progress, report):
    origin = final.get("continuation")
    if origin is None:
        if "continuation" in progress or "continuation" in report or (directory / BASELINE_REPORT).exists():
            raise ValueError("An extension must carry its baseline and provenance")
        return
    baseline = json.loads((directory / BASELINE_REPORT).read_bytes())
    original_epochs = origin["baseline_epochs"]
    sources = final["baseline_source_sha256"]
    expected_digests = {
        "training_checkpoint_sha256": origin["baseline_checkpoint_sha256"],
        "adapter_sha256": origin["baseline_adapter_sha256"],
    }
    if (original_epochs != 15 or origin["epoch_limit"] != final["epoch_limit"]
            or final["epoch_limit"] <= original_epochs or final["epochs"] <= original_epochs
            or final["loss_below_02"] is not True or report["criterion_met"] is not True
            or report.get("continuation") != origin or progress.get("continuation") != origin
            or set(sources) != {"overfit-result.json", "overfit-resumable-progress.json"}
            or not all(re.fullmatch("[a-f0-9]{64}", v) for v in (
                *sources.values(), *expected_digests.values(), final["checkpoint_identity_sha256"]))
            or any(baseline.get(k) != v for k, v in expected_digests.items())
            or baseline["criterion_met"] is not False
            or [row["epoch"] for row in baseline["history"]] != list(range(1, original_epochs + 1))
            or any(not (0.2 <= row["training_loss"] < float("inf")) for row in baseline["history"])
            or progress["history"][:original_epochs] != baseline["history"]):
        raise ValueError("Continuation provenance or its baseline history differs")
    shared_fields = ("dataset_sha256", "rows", "initial_loss", "whisper_revision", "qwen_revision",
                     "trainable", "loss_projection", "whisper_cache_format")
    for key in shared_fields:
        if progress.get(key) != baseline.get(key):
            raise ValueError("Continuation does not match the baseline experiment")
    if origin["epoch_limit"] == 26:
        transition = json.loads((directory / TRANSITION_RECEIPT).read_bytes())
        predecessor = json.loads((directory / PREDECESSOR_REPORT).read_bytes())
        if (set(transition) != set(TRANSITION_FIELDS)
                or transition["completed_epoch"] != 22 or transition["next_epoch"] != 23
                or transition["previous_limit"] != 22 or transition["new_limit"] != 26
                or final["epochs"] < 23
                or transition["all_other_checkpoint_fields_equal"] is not True
                or transition["changed_fields"] != ["report.checkpoint_path", "report.continuation.epoch_limit"]
                or not all(re.fullmatch("[a-f0-9]{64}", transition[name]) for name in (
                    "source_sha256", "destination_sha256", "source_final_report_sha256"))
                or predecessor["training_checkpoint_sha256"] != transition["source_sha256"]
                or predecessor["continuation"] != dict(origin, epoch_limit=22)
                or predecessor["criterion_met"] is not False
                or [row["epoch"] for row in predecessor["history"]] != list(range(1, 23))
                or predecessor["history"] != progress["history"][:22]
                or predecessor["history"] != report["history"][:22]
                or any(predecessor.get(key) != progress.get(key) for key in shared_fields)):
            raise ValueError("The packaged 22-to-26 transition differs from its predecessor")


def prepare_notebook(notebook):
    cells = {cell["id"]: cell for cell in notebook["cells"]}

    def replace(key, source):
        cells[key]["source"] = source.splitlines(keepends=True)

    def source(key):
        return "".join(cells[key]["source"])

    setup = source("t54-02").replace(
        "locations = [cwd,", 'locations = [cwd, cwd / "HW12",',
    )
    setup = setup.replace(
        'if (path / "overfit_adapter.py").is_file()',
        'if (path / "hw12-package.json").is_file()',
    )
    setup = setup.replace('[sys.executable, "-B", "-u",', '[sys.executable, "-B", "-X", "utf8", "-u",')
    setup += """

from hw12_package import verify_package

verify_package(files, check_notebook=False)
rerun_inputs = False  # Turn on after preparing the external environment and audio in README.md.
"""
    replace("t54-02", setup)
    qa = source("t54-04").replace("    if not path.is_file():", "    if rerun_inputs and not path.is_file():")
    replace("t54-04", qa)
    replace("t54-06", """if rerun_inputs:
    import torch
    from audio_model import AudioLLM

    torch.set_num_threads(1)
""")
    replace("t54-05", source("t54-05").replace(
        "Ниже запускаются пять тестов вставки из условия курса. ", "",
    ))
    cells["t54-05"]["source"] += [
        "\nПри `rerun_inputs = False` ниже показан сохранённый результат пяти тестов вставки аудио. "
        "При `rerun_inputs = True` эти тесты выполняются заново.\n"
    ]
    replace("t54-08", """if rerun_inputs:
    assert AudioEmbeddingInsertionTests(AudioLLM.insert_audio_embeds).run_all_tests()
else:
    print(read_json("notebook-light-results.json")["embedding_tests"], end="")
""")
    dataset = source("t54-09")
    replace("t54-09", "if rerun_inputs:\n" + "".join("    " + line for line in dataset.splitlines(keepends=True))
            + 'else:\n    print(read_json("notebook-light-results.json")["dataset_example"], end="")\n')
    replace("t54-12", """from IPython.display import Image, display

display(Image(filename=str(files / "overfit-loss.png")))
""")
    replace("t54-10", source("t54-10").replace("Команда из `files`", "Команда из рабочей копии `HW12`"))
    replace("t54-13", source("t54-13").replace("](run-mmlu-psychology.md)", "](README.md#повтор-оценки-и-восстановление)"))
    cells["t54-01"]["source"] += ["\n[Проверка комплекта и воспроизведение](README.md)\n"]
    return notebook


def build_package(files, destination, notebook, demos, mmlu, overfit, *,
                  file_sha, write_json, check_mmlu, check_overfit, resolve_audio):
    if (mmlu["final"] is None or not mmlu["final"]["exact_pinned_source_verified"]
            or overfit["final"] is None or len(demos) != 2):
        raise ValueError("Final HW12 requires both full verified runs and the two course demonstrations")
    continuation = overfit["final"].get("continuation")
    if continuation and overfit["final"]["loss_below_02"] is not True:
        raise ValueError("An extension package requires loss below 0.2")
    subject = files.parents[1]
    workspace = subject.parent
    with TemporaryDirectory(prefix=".hw12-build-", dir=destination.parent) as temporary:
        stage = Path(temporary) / "HW12"
        stage.mkdir()
        for name in SUPPORT:
            copyfile(files / name, stage / name)
        copyfile(workspace / ".codex/local_paths.py", stage / "package_local_paths.py")
        readme = (files / "HW12-README.md").read_text(encoding="utf-8")
        readme = readme.split("\n## Сборка в учебном проекте", 1)[0]
        if continuation:
            for name, digest in overfit["final"]["baseline_source_sha256"].items():
                if file_sha(files / name) != digest:
                    raise ValueError(f"Baseline input changed during assembly: {name}")
            write_json(stage / BASELINE_REPORT, portable_report(json.loads((files / "overfit-result.json").read_bytes())))
            limit = continuation["epoch_limit"]
            readme += f"""

## Происхождение результата продолжения

Стартовые {continuation['baseline_epochs']} эпох описаны в [отчёте базового прогона](overfit-baseline-result.json). [Отчёт продолжения](overfit-result.json) сохраняет ту же историю и дополнительные эпохи при общем пределе {limit}. В [манифесте](hw12-package.json) указаны SHA-256 исходных отчётов, обоих чекпойнтов и экспортов адаптера. В переносимых JSON удалены абсолютные пути, поэтому их хеши записаны отдельно в разделе `files` манифеста.

Для повтора возьмите отдельную рабочую копию HW12 и новый внешний корень. Подготовьте данные, выполните базовую команду обучения выше и сохраните полученные файлы. Затем повторите базовую команду с `--epochs {limit} --extend-baseline` вместо `--epochs 15`. Для продолжения именно сохранённого прогона воспользуйтесь исходным рабочим каталогом, базовым чекпойнтом и исходными отчётами. В комплекте находятся журналы для проверки результата, а веса хранятся во внешнем корне.
"""
        resume_receipt = files / "resume-20261212.json"
        if resume_receipt.is_file():
            execution = json.loads(resume_receipt.read_text(encoding="utf-8-sig"))
            expected_threads = [
                {"from_answer": 1, "through_answer": 475, "threads": 1},
                {"from_answer": 476, "through_answer": 550, "threads": 6},
            ]
            if (execution["source_report_sha256"] != file_sha(files / "mmlu-psychology.json")
                    or execution["continuation_log_sha256"] != file_sha(files / "resume-evaluation-20261212.stdout.log")
                    or execution["evaluation"]["thread_history"] != expected_threads
                    or execution["evaluation"]["observed_answers"] != 550
                    or not execution["evaluation"]["completed"]):
                raise ValueError("CPU execution history does not describe the completed evaluation")
            copyfile(resume_receipt, stage / resume_receipt.name)
            copyfile(files / "resume-evaluation-20261212.stdout.log", stage / "resume-evaluation-20261212.stdout.log")
            readme += "\n\nИстория CPU-потоков оценки сохранена в resume-20261212.json. Первые 475 ответов рассчитаны на одном потоке, последующие — на шести. Поле cpu_threads итогового отчёта описывает последний запуск.\n"
            readme += "Первые 54 ответа использовали полную проекцию на словарь, ответы 55–550 — проекцию последнего токена. Проверка совпадения проекций выполнена на одном аудиопримере. Битовое совпадение полного повторного прогона с сохранённым смешанным прогоном не проверено.\n"
        if continuation and continuation["epoch_limit"] == 26:
            transition_path = files / TRANSITION_RECEIPT
            transition = json.loads(transition_path.read_text(encoding="utf-8"))
            predecessor = Path(transition["source"]).parent / "overfit-result.json"
            predecessor_report = json.loads(predecessor.read_text(encoding="utf-8"))
            if (transition["source_final_report_sha256"] != file_sha(predecessor)
                    or transition["source_sha256"] != predecessor_report["training_checkpoint_sha256"]
                    or transition["next_epoch"] != 23 or transition["new_limit"] != 26
                    or transition["all_other_checkpoint_fields_equal"] is not True
                    or predecessor_report["history"] != overfit["report"]["history"][:22]):
                raise ValueError("The 22-to-26 continuation does not match its verified predecessor")
            write_json(stage / TRANSITION_RECEIPT, {name: transition[name] for name in TRANSITION_FIELDS})
            write_json(stage / PREDECESSOR_REPORT, portable_report(predecessor_report))
            readme += "\n\nПрогон до 22-й эпохи сохранён в overfit-limit22-result.json. Обучение возобновлено с 23-й эпохи с пределом 26. Квитанция overfit22-to26-resume-receipt.json фиксирует SHA-256 стартовых файлов и проверку равенства весов, AdamW, RNG и истории при переносе.\n"
            readme += "SHA-256 исходного отчёта относится к исходным байтам до удаления локальных путей. Хеш переносимого отчёта записан в разделе files манифеста. Хеш стартового чекпойнта 26 записан в квитанции, сами веса в комплект не входят.\n"
        (stage / "README.md").write_text(readme, encoding="utf-8")
        copyfile(files / "HW12-requirements.txt", stage / "requirements.txt")
        accepted = json.loads((files / "generated-qa-reviewed-eight.json").read_bytes())
        write_json(stage / "reviewed-audio-sha256.json", {
            row["audio_path"]: file_sha(resolve_audio(row["audio_path"], files)) for row in accepted
        })
        (stage / "course-audio").mkdir()
        for entry, raw in demos:
            name = entry["audio"]
            if name not in {"gagarin_eng.mp3", "gagarin.mp3"}:
                raise ValueError(f"Unexpected audio example: {name}")
            (stage / "course-audio" / name).write_bytes(raw)
        with closing(sqlite3.connect((files / JOURNAL).resolve().as_uri() + "?mode=ro", uri=True)) as original:
            with closing(sqlite3.connect(stage / JOURNAL)) as snapshot:
                original.backup(snapshot)
        for source, name in ((overfit["progress"], "overfit-resumable-progress.json"),
                             (overfit["report"], "overfit-result.json")):
            write_json(stage / name, portable_report(source))

        cells = {cell["id"]: cell for cell in notebook["cells"]}
        def saved_stream(key):
            outputs = [entry for entry in cells[key]["outputs"] if entry["output_type"] == "stream"]
            if not outputs:
                raise ValueError(f"Missing actual saved notebook output: {key}")
            return "".join("".join(entry["text"]) for entry in outputs)

        write_json(stage / "notebook-light-results.json", {
            "embedding_tests": saved_stream("t54-08"),
            "dataset_example": saved_stream("t54-09"),
        })
        from base64 import b64decode

        plot, = cells["t54-12"]["outputs"]
        (stage / "overfit-loss.png").write_bytes(b64decode(plot["data"]["image/png"], validate=True))
        write_json(stage / "AudioLLM.ipynb", prepare_notebook(notebook))
        write_json(stage / MANIFEST, {
            "files": {path.relative_to(stage).as_posix(): file_sha(path)
                      for path in sorted(stage.rglob("*")) if path.is_file()},
            "mmlu": mmlu["final"],
            "overfit": overfit["final"],
        })
        receipt = verify_package(stage)
        packaged_demos, packaged_mmlu = check_mmlu(stage)
        if packaged_demos != demos or packaged_mmlu["final"] != {
                **mmlu["final"], "exact_pinned_source_verified": False}:
            raise ValueError("Isolated MMLU snapshot differs from the verified run")
        if check_overfit(stage)["final"] != overfit["final"]:
            raise ValueError("Isolated training snapshot differs from the verified run")
        if destination.exists():
            if not any(destination.iterdir()):
                destination.rmdir()
            elif verify_package(destination) == receipt:
                return
            else:
                raise FileExistsError(f"Existing verified package differs: {destination}")
        stage.rename(destination)
