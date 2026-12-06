# Определение конца реплики

Откройте [EOU.ipynb](EOU.ipynb) в Jupyter. Выходы полного прогона сохранены. Первая ячейка с кодом сверяет [solution.csv](solution.csv) с данными проверки 1 835 записей, пересчитывает MAE 70,74 мс и проверяет фиксированный порог из [отчёта validation](endpoint-validation-check.json). Для такой проверки достаточно Python 3.12. Место в Kaggle определяется после отправки предсказаний на соревнование.

## Повтор на исходных данных

Подготовьте внешний каталог `URFU_LOCAL_ROOT/datasets/ai/dls-speech-eou`. Если `URFU_LOCAL_ROOT` не задан, используется `master` в домашней папке. В этом каталоге распакуйте официальные архивы курса, сохранив имена папок `golos_farfield_train`, `golos_farfield_val` и `golos_farfield_test`. Положите рядом `baseline_model.pt`.

| Файл курса | Идентификатор для `gdown --id ID -O ФАЙЛ` |
|---|---|
| `golos_farfield_train.tar.gz` | `1l9mjYSrAV3LRFWQlsA4DtMXUOO5Es64H` |
| `golos_farfield_val.tar.gz` | `1qXjzoTp9mx_bIGeU14m3gLn0wQy7hWDU` |
| `golos_farfield_test.tar.gz` | `1C1bU35KyGXdEFt-7vdkHF7GOfniQJI1J` |
| `baseline_model.pt` | `1BwKFHm7D8MzNbVpMAhyvm_Irl6eD3TCP` |

Для полной сверки первой ячейке с кодом достаточно официального test. Она прочитает заголовки WAV и `golos_farfield_test/dataset.tsv` через SoundFile. SHA-256 исходного `dataset.tsv` записан в `endpoint-boundary-evidence.json`.

Для повторного обучения скопируйте файлы Python в отдельную рабочую папку вне Git. Укажите `EOU_COURSE_NOTEBOOK` с абсолютным путём к оригинальному ноутбуку. Git blob использованного оригинала — `fee97f42a9c4d41c08a51ec5dfc844bcc3c86417`. В Python-среде с PyTorch, torchaudio, NumPy, pandas и SoundFile последовательно выполните `python -B train_endpoint.py --epochs 5`, `python -B evaluate_endpoint.py` и `python -B evaluate_test_controls.py`. [Условие и команды скачивания курса](https://github.com/DeepLearningSchool/Speech/blob/main/week_10_speech_voice_assistant_pipeline/Homework/dls_week_10_homework.ipynb)

## Дополнительно. Распознавание до и после обрезки

Вторая ячейка с кодом проверяет покрытие тех же 1 835 предсказаний и пересчитывает WER по [счётчикам для каждой записи](gigaam-eou-test.json). После обрезки WER GigaAM-v3-ctc вырос с 4,2198% (344/8 152) до 4,8086% (392/8 152), на 0,588813 п. п. Для проверки обеих ячеек по сохранённым данным достаточно Python 3.12.

Для повторного распознавания подготовьте оригинальный test из таблицы выше, CPU-среду с GigaAM 1.0.0 (ревизия `e9bbf2e773eedd217c6f0d3b89b9728c41332b7d`), PyTorch и torchaudio 2.8.0, SoundFile, filelock и FFmpeg в PATH. Сохраните официальный [v3_ctc.ckpt](https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM/v3_ctc.ckpt) в `URFU_LOCAL_ROOT/models/ai/dls-speech-gigaam` (при незаданной переменной используется `master` в домашней папке). Скрипт проверит MD5 весов. Запустите из каталога HW10 в отдельной копии, указав новое имя отчёта.

```powershell
python -B evaluate_gigaam_eou.py --solution solution.csv --output gigaam-eou-repeated.json
```

При прерывании повторите команду с тем же выходным путём после завершения предыдущего процесса. Сохранённые ID будут пропущены. [Исходник GigaAM](https://github.com/salute-developers/GigaAM/tree/e9bbf2e773eedd217c6f0d3b89b9728c41332b7d)
