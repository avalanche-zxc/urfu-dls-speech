"""Verify the epoch 2 LCNN run and assemble its draft or final evidence notebook."""
import argparse
from base64 import b64encode
from contextlib import closing
import csv
from hashlib import file_digest, sha256
from io import BytesIO
import json
from math import isclose, isfinite, prod
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from asvspoof2019_eer import ARCHIVE_SHA256, ARCHIVE_URL, MODULE_SHA256, data_directory, official_eer


HERE = Path(__file__).resolve().parent
RUN = "lcnn-official-epoch-02"
XAI = "vocv4-xai-epoch-02"
CHECKPOINT = "lcnn-epoch-02.pt"
EPOCH = 2
CHECKPOINT_SHA256 = "fbc16ff8b7cd850156556459eee8e52b209fb94a036bbe0d76c3a79e0b9097df"
TARGET_EER = .09
SPLITS = {"dev": 24844, "eval": 71237}
LABELS = {1: "bonafide", 0: "spoof"}
METRICS_SOURCE = dict(url=ARCHIVE_URL, archive_sha256=ARCHIVE_SHA256, module_sha256=MODULE_SHA256)
PROTOCOL_HASHES = {
    "dev": "2fedaebf1ba3ae1a9bb7d3ec916804ac237b4eee063a27fa92e6549f03d129c7",
    "eval": "84fce576efff092269a0a6ad247d2e9f2f7b4d4e25a4545efb2518da92708036",
}
DEV_SCORE_HASHES = {
    "bonafide": "a4e308b510727da0b43f86daa3c4349cc76bfe468f4861c41c29dfdbd137c877",
    "spoof": "2b9e3d00eef53bdd8426745e4bd48d28b4b5608f9655cecc4ffc80f2327e3652",
}
IMAGE_HASHES = {
    "vocv4-attributions.png": "6e1992db74337c8ea66cfe14a827ffd4308f5267e3bb0301669520ffcfe744ef",
    "vocv4-top5-comparison.png": "3817e44ad88897f1b60d7ccd848aea25f90c5f6798a452244aebcf33e6a7f8b5",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_identity(record, epoch_key, digest_key):
    if record[epoch_key] != EPOCH or record[digest_key] != CHECKPOINT_SHA256:
        raise ValueError("Evidence refers to a different LCNN checkpoint")


def load_protocols(archive):
    protocols = {}
    with ZipFile(archive) as stream:
        for split, expected in SPLITS.items():
            names = [name for name in stream.namelist() if name.endswith(f".LA.cm.{split}.trl.txt")]
            if len(names) != 1:
                raise ValueError(f"Cannot identify the official {split} protocol")
            raw = stream.read(names[0])
            if sha256(raw).hexdigest() != PROTOCOL_HASHES[split]:
                raise ValueError(f"Official {split} protocol SHA-256 mismatch")
            rows = []
            for line in raw.decode("utf-8").splitlines():
                _, clip, _, _, label = line.split()
                rows.append((clip, {"bonafide": 1, "spoof": 0}[label]))
            if len(rows) != expected or len({clip for clip, _ in rows}) != expected:
                raise ValueError(f"Unexpected official {split} coverage")
            protocols[split] = rows
    return protocols


def read_journal(run):
    path = run / "scores.progress.sqlite"
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        config = json.loads(db.execute("SELECT value FROM configuration WHERE id=1").fetchone()[0])
        splits = {row[0] for row in db.execute("SELECT DISTINCT split FROM scores")}
        if not splits <= SPLITS.keys():
            raise ValueError("Journal contains an unexpected split")
        rows = {
            split: db.execute("SELECT position, clip, label, score FROM scores WHERE split=? ORDER BY position",
                              (split,)).fetchall()
            for split in SPLITS
        }
    return config, rows


def check_rows(rows, protocol, split):
    if len(rows) > len(protocol):
        raise ValueError(f"{split}: extra rows in the evaluation journal")
    for i, (position, clip, label, score) in enumerate(rows):
        if position != i or (clip, label) != protocol[i] or not isfinite(score):
            raise ValueError(f"{split}: unexpected protocol ID, label or score at row {i}")


def verify_split(run, split, rows):
    groups = {label: [] for label in LABELS.values()}
    for _, clip, label, score in rows:
        groups[LABELS[label]].append((clip, score))
    hashes = {}
    for label, original in groups.items():
        path = run / split / f"{label}.csv"
        hashes[label] = digest(path)
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            if next(reader) != ["clip_id", "score"] or [(clip, float(value)) for clip, value in reader] != original:
                raise ValueError(f"{split}: {label} CSV differs from the evaluation journal")
    if split == "dev" and hashes != DEV_SCORE_HASHES:
        raise ValueError("Dev score CSVs differ from the independent audit")
    genuine, fake = ([score for _, score in groups[key]] for key in ("bonafide", "spoof"))
    eer, threshold = official_eer(genuine, fake)
    metrics = dict(examples=len(rows), class_counts={key: len(group) for key, group in groups.items()},
                   eer=eer, threshold=threshold, metric="ASVspoof 2019 compute_eer",
                   score="bonafide_logit - spoof_logit")
    if split == "dev" and (eer != 0.0 or threshold != 0.1615336537361145):
        raise ValueError("Dev values differ from the independent EER audit")
    return dict(split=split, complete=True, checkpoint_epoch=EPOCH, checkpoint_sha256=CHECKPOINT_SHA256,
                expected_examples=SPLITS[split], protocol_sha256=PROTOCOL_HASHES[split],
                score_csv_sha256=hashes, metrics_source=METRICS_SOURCE, metrics=metrics)


def collect_evidence(files, archive):
    if digest(files / CHECKPOINT) != CHECKPOINT_SHA256:
        raise ValueError("Saved epoch 2 checkpoint SHA-256 mismatch")
    run = files / RUN
    final_path = run / "evaluation.json"
    final = read_json(final_path) if final_path.is_file() else None
    config, rows = read_journal(run)
    verify_identity(config, "selected_epoch", "checkpoint_sha256")
    stamp = archive.stat()
    if (config["metrics_source"] != METRICS_SOURCE
            or config["archive_bytes"] != stamp.st_size or config["archive_mtime"] != stamp.st_mtime_ns):
        raise ValueError("The official evaluation code or source archive differs from the recorded run")
    protocols = load_protocols(archive)
    for split in SPLITS:
        check_rows(rows[split], protocols[split], split)
    counts = {split: len(scores) for split, scores in rows.items()}
    dev_files_present = all((run / "dev" / f"{key}.csv").is_file() for key in LABELS.values())
    dev = verify_split(run, "dev", rows["dev"]) if counts["dev"] == SPLITS["dev"] and dev_files_present else None
    if final is None:
        return dev, None, counts
    verify_identity(final, "selected_epoch", "checkpoint_sha256")
    if counts != SPLITS or dev is None or set(final["splits"]) != SPLITS.keys():
        raise ValueError("Final evaluation omits an official split or contains incomplete scores")
    if any(final[key] != config[key] for key in ("archive", "metrics_source", "device", "batch_size", "threads")):
        raise ValueError("Final evaluation configuration differs from its journal")
    final_eval = verify_split(run, "eval", rows["eval"])
    for report in (dev, final_eval):
        if report["metrics"] != final["splits"][report["split"]]:
            raise ValueError(f"Saved {report['split']} metrics differ from the independent recomputation")
    final_eval["rubric"] = {"eer_at_most": TARGET_EER, "met": final_eval["metrics"]["eer"] <= TARGET_EER}
    return dev, final_eval, counts


def load_xai(files):
    root = files / XAI
    xai = read_json(root / "xai.json")
    verify_identity(xai["weights"], "epoch", "sha256")
    if (xai["weights"]["kind"] != "saved_checkpoint" or xai["clip"] != "LA_T_1138215"
            or set(xai["predicted"]) != {"original", "hifigan", "waveglow"}
            or set(xai["comparisons"]) != {"hifigan", "waveglow"}):
        raise ValueError("XAI is not linked to the saved weights")
    images = {name: (root / name).read_bytes() for name in IMAGE_HASHES}
    if {name: sha256(raw).hexdigest() for name, raw in images.items()} != IMAGE_HASHES:
        raise ValueError("XAI images differ from the independently verified epoch 2 figures")
    total = prod(xai["comparison_grid"])
    for vocoder, comparison in xai["comparisons"].items():
        reference = comparison["reference_highlighted"]
        if not 0 <= reference <= total or not isclose(comparison["reference_fraction"], reference / total):
            raise ValueError(f"{vocoder}: unexpected reference mask coverage")
        for method in ("grad_cam", "input_x_gradient"):
            item = comparison[method]
            intersection = item["intersection"]
            highlighted = item["highlighted"]
            union = reference + highlighted - intersection
            if (not 0 <= intersection <= min(highlighted, reference) or not 0 < union <= total
                    or not isclose(item["fraction"], highlighted / total)
                    or item["union"] != union or not isclose(item["iou"], intersection / union)):
                raise ValueError(f"{vocoder}: {method} mask disagreement with saved counts")
    for name, result in xai["predicted"].items():
        probability = result["spoof_probability"]
        predicted = "spoof" if probability >= .5 else "bonafide"
        expected = "bonafide" if name == "original" else "spoof"
        if (not 0 <= probability <= 1 or result["expected"] != expected or result["predicted"] != predicted
                or result["correct"] != (predicted == expected)):
            raise ValueError(f"{name}: class result disagrees with probability")
    return xai, images


def write_json(path, value):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write((json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def load_history(files):
    history = read_json(files / "lcnn-history.json")
    if [row["epoch"] for row in history] != list(range(1, len(history) + 1)):
        raise ValueError("Training history contains a missing or repeated epoch")
    for row in history:
        if (row["dev"]["examples"] != SPLITS["dev"]
                or not 0 <= row["dev"]["eer"] <= 1
                or not isfinite(row["train_loss"]) or row["train_loss"] < 0):
            raise ValueError("Training history contains an invalid dev summary or loss")
    if min(history, key=lambda row: row["dev"]["eer"])["epoch"] != EPOCH:
        raise ValueError("Epoch 2 no longer matches selection by the logged dev EER")
    return history


def learning_curves(history, dev):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9, 3.6), layout="constrained", dpi=140)
    FigureCanvasAgg(fig)
    left, right = fig.subplots(1, 2)
    epochs = [point["epoch"] for point in history]
    left.plot(epochs, [point["train_loss"] for point in history], "o-", color="#2869a3")
    left.set(title="Кросс-энтропия на train", xlabel="Эпоха", ylabel="Средний loss", xticks=epochs, ylim=(0, None))
    right.plot(epochs, [100 * point["dev"]["eer"] for point in history],
               "o-", color="#2869a3", label="Из журнала обучения")
    if dev:
        right.scatter(EPOCH, 100 * dev["metrics"]["eer"], marker="D", s=56,
                      color="#b45717", label="Официальный пересчёт", zorder=3, clip_on=False)
        right.legend(loc="upper left", fontsize=8)
    right.set(title="EER на dev", xlabel="Эпоха", ylabel="EER, %", xticks=epochs, ylim=(0, None))
    for axis in (left, right):
        axis.grid(alpha=.2)
    png = BytesIO()
    fig.savefig(png, format="png")
    return png.getvalue()


def stream(text):
    return {"output_type": "stream", "name": "stdout", "text": text.splitlines(keepends=True)}


def display_png(raw):
    return {"output_type": "display_data", "data": {"image/png": b64encode(raw).decode("ascii")}, "metadata": {}}


def grouped(integer):
    return f"{integer:,}".replace(",", " ")


def split_text(split, evidence, counts):
    if evidence is None:
        return (f"{split}: {grouped(counts[split])} из {grouped(SPLITS[split])} строк в журнале. "
                "Проверенный отчёт пока недоступен.\n")
    metrics = evidence["metrics"]
    label_counts = metrics["class_counts"]
    text = (f"{split}: {grouped(metrics['examples'])} записей, bona fide {grouped(label_counts['bonafide'])}, "
            f"spoof {grouped(label_counts['spoof'])}.\n")
    text += f"EER {metrics['eer']:.6%}. Порог в точке EER {metrics['threshold']:.9g}.\n"
    if split == "eval":
        text += ("Порог задания EER ≤ 9% достигнут.\n" if evidence["rubric"]["met"]
                 else "Порог задания EER ≤ 9% не достигнут.\n")
    return text


def make_notebook(files, dev, final_eval, counts, history, xai, images):
    cells = []

    def add(kind, source, outputs=()):
        cell = dict(cell_type=kind, id=sha256(source.encode("utf-8")).hexdigest()[:12],
                    metadata={}, source=source.splitlines(keepends=True))
        if kind == "code":
            cell.update(execution_count=1 + sum(c["cell_type"] == "code" for c in cells), outputs=list(outputs))
        cells.append(cell)

    status = "Полная оценка сверена по обоим протоколам." if final_eval else "Черновик. Полная оценка eval продолжается."
    add("markdown", "# Детекция голосовых подделок с Light CNN\n\n" + status
        + "\n\nОбучение использует train ASVspoof 2019 Logical Access. Чекпойнт второй эпохи выбран по EER на dev. "
          "Итоговый порог проверяется на eval. Для объяснения предсказаний используется отдельная тройка VocV4 "
          "на тех же весах. При подготовке кода и проверке использовался Codex.\n")
    add("code", '''from pathlib import Path
import sys
from IPython.display import Image, display

cwd = Path.cwd().resolve()
files = next(folder for folder in (cwd, cwd / "files", cwd.parent / "files")
             if (folder / "build_lcnn_notebook.py").is_file())
if str(files) not in sys.path:
    sys.path.insert(0, str(files))
from build_lcnn_notebook import collect_evidence, data_directory, load_history, load_xai, learning_curves, split_text

dev, final_eval, counts = collect_evidence(files, data_directory() / "LA.zip")
''')
    add("markdown", "## Признаки, модель и обучение\n\n"
        "Вход LCNN — 400 кадров логарифма мощности STFT. Частота дискретизации 16 кГц, окно Hann "
        "400 отсчётов, шаг 160, размер FFT 512. Короткие записи дополняются повторением. На обучении "
        "у длинных записей берётся случайный отрезок, на оценке — начало записи. Max-Feature-Map выбирает "
        "максимум в каждой паре каналов. Выходные логиты идут в порядке spoof, bona fide.\n\n"
        "Для EER используется разность логитов bona fide и spoof. Чем выше оценка, тем сильнее предсказание "
        "настоящей речи. [Модель и данные](antispoof.py) · [Обучение](train_lcnn.py)\n")
    loss = (files / "loss-choice.md").read_text(encoding="utf-8").lstrip("# ").replace("\n## ", "\n### ")
    add("markdown", "## " + loss)
    first, last = history[0], history[-1]
    add("markdown", "## Динамика обучения\n\n"
        f"Графики используют {len(history)} завершённые эпохи. Train loss снизилась с {first['train_loss']:.4f} "
        f"до {last['train_loss']:.4f}. На графике dev отдельно отмечена официальная проверка выбранной второй эпохи.\n")
    add("code", "history = load_history(files)\ndisplay(Image(data=learning_curves(history, dev)))\n",
        [display_png(learning_curves(history, dev))])
    add("markdown", "## ASVspoof 2019 LA dev\n\n"
        "Выборка использована для выбора второй эпохи. Проверка сверяет порядок ID и метки с официальным "
        "протоколом, сравнивает CSV с SQLite и пересчитывает EER функцией из официального ASVspoof 2019. "
        "[Отчёт dev](lcnn-epoch-02-dev-verified.json)\n")
    add("code", 'print(split_text("dev", dev, counts), end="")\n', [stream(split_text("dev", dev, counts))])
    eval_link = "\n\n[Отчёт eval](lcnn-epoch-02-eval-verified.json)" if final_eval else ""
    add("markdown", "## ASVspoof 2019 LA eval\n\n"
        "Итог проверяется на 71 237 записях. Сборка требует полный протокол, оба CSV, финальный отчёт "
        "оценщика и совпадение весов со второй эпохой. EER eval определяет достижение порога 9%. "
        "Промежуточный журнал показывает покрытие." + eval_link + "\n")
    add("code", 'print(split_text("eval", final_eval, counts), end="")\n',
        [stream(split_text("eval", final_eval, counts))])

    predictions = xai["predicted"]
    total = prod(xai["comparison_grid"])
    masks = xai["comparisons"]
    hifi = predictions["hifigan"]["spoof_probability"]
    wave = predictions["waveglow"]["spoof_probability"]
    ref_wave = masks["waveglow"]
    duration = xai["aligned_samples"] / 16000
    add("markdown", "## Спектрограммы и карты атрибуций\n\n"
        f"У записи `{xai['clip']}` сопоставлены оригинал, HiFi-GAN и WaveGlow на общей сетке. "
        f"Корреляция огибающих дала нулевой сдвиг, общий отрезок составляет {duration:.2f} с. "
        "У HiFi-GAN меняется структура отдельных полос 6–8 кГц, у WaveGlow заметно ослабление энергии "
        "вне речевых участков и по краям записи.\n\n"
        "Эталонная маска выделяет относительную разность сглаженных модулей спектров выше 95-го процентиля. "
        f"Для WaveGlow порог равен 1, и ячейки с этим значением исключаются. Выделено "
        f"{ref_wave['reference_highlighted']} из {grouped(total)} ячеек ({ref_wave['reference_fraction']:.3%}). "
        "Это фактическая доля эталона на этой записи. [Формула (2)](https://arxiv.org/abs/2506.03425)\n\n"
        "Grad-CAM рассчитан библиотекой pytorch-grad-cam на Max-Feature-Map `features.26`. "
        "Input × Gradient рассчитан через Captum на входном логарифме мощности. Оба объясняют разность "
        "логитов spoof и bona fide. Оригинал распознан как настоящий. "
        f"HiFi-GAN ошибочно принят за настоящий голос (вероятность spoof {hifi:.4%}). "
        f"WaveGlow распознан как подделка (вероятность spoof {wave:.4%}).\n")
    add("code", "xai, images = load_xai(files)\ndisplay(Image(data=images['vocv4-attributions.png']))\n",
        [display_png(images["vocv4-attributions.png"])])
    table = ["| Вокодер | Метод | Общие ячейки | IoU | Ожидание для той же площади |",
             "|---|---|---:|---:|---:|"]
    for vocoder, title in (("hifigan", "HiFi-GAN"), ("waveglow", "WaveGlow")):
        comparison = masks[vocoder]
        for method, label in (("grad_cam", "Grad-CAM"), ("input_x_gradient", "Input × Gradient")):
            metric = comparison[method]
            uniform = comparison["reference_highlighted"] * metric["highlighted"] / total
            table.append(f"| {title} | {label} | {metric['intersection']} | {metric['iou']:.4f} | {uniform:.1f} |")
    add("markdown", "## Совпадение бинарных масок\n\n"
        "IoU — площадь пересечения, делённая на площадь объединения. На маски атрибуций применяется "
        "строгое сравнение с их 95-м процентилем. Для Input × Gradient берётся модуль карты.\n\n"
        + "\n".join(table) + "\n\n"
        "У HiFi-GAN обе карты пересекаются с эталоном на небольшой части общей области. "
        "Эти атрибуции объясняют вывод о записи, которую модель классифицировала ошибочно. "
        "У WaveGlow Grad-CAM выделяет преимущественно низкие частоты, а эталонные области сосредоточены "
        "выше. Пересечение составляет 0 ячеек для Grad-CAM и 2 для Input × Gradient. "
        "Ожидание в таблице учитывает только размер двух масок. Сравнение относится к одной тройке аудио.\n")
    add("code", "display(Image(data=images['vocv4-top5-comparison.png']))\n",
        [display_png(images["vocv4-top5-comparison.png"])])
    add("markdown", "## Воспроизведение\n\n"
        "Из папки `files` запустите `python -B -X utf8 build_lcnn_notebook.py` с доступными архивами "
        "ASVspoof 2019 LA и официальной метрики в `URFU_LOCAL_ROOT/datasets/ai/dls-speech-antispoof/`. "
        "Сборка читает сохранённые оценки и карты. [Повтор оценки](reevaluate-checkpoint.md) · "
        "[Повтор XAI](run-vocv4-xai.md)\n")
    return {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
            "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                         "language_info": {"name": "python"}}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", action="store_true", help="Validate protocol coverage without writing files")
    parser.add_argument("--archive", type=Path, default=data_directory() / "LA.zip")
    args = parser.parse_args()
    dev, final_eval, counts = collect_evidence(HERE, args.archive)
    history = load_history(HERE)
    xai, images = load_xai(HERE)
    print(split_text("dev", dev, counts) + split_text("eval", final_eval, counts), end="")
    complete = final_eval is not None
    name = "LCNN_epoch02_final.ipynb" if complete else "LCNN_current_evidence.ipynb"
    if args.status:
        return
    notebook = make_notebook(HERE, dev, final_eval, counts, history, xai, images)
    for report in (dev, final_eval):
        if report:
            write_json(HERE / f"lcnn-epoch-02-{report['split']}-verified.json", report)
    write_json(HERE / name, notebook)
    write_json(HERE / "lcnn-epoch-02-build.json",
               {"notebook": name, "checkpoint_epoch": EPOCH, "checkpoint_sha256": CHECKPOINT_SHA256,
                "complete": complete, "coverage": counts, "expected": SPLITS,
                "dev_eer": dev["metrics"]["eer"] if dev else None,
                "eval_eer": final_eval["metrics"]["eer"] if complete else None,
                "eval_rubric": final_eval["rubric"] if complete else None,
                "confirmed_xai_png_sha256": IMAGE_HASHES, "figures": 3})
    print(f"Сохранён {name}.")


if __name__ == "__main__":
    main()
