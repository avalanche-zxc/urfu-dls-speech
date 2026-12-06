# XTTS · Сравнение трёх режимов

Откройте [XTTS.ipynb](XTTS.ipynb) в Jupyter. Четыре WAV уже встроены в сохранённый вывод. При повторном выполнении, в том числе после очистки выводов, ноутбук читает те же четыре WAV из `xtts-audio.json.gz` и пересчитывает [сводку оценок](xtts-metrics.json). Модель и корпус для этих ячеек не нужны.

В учебном проекте полный повтор использует `URFU_LOCAL_ROOT` (по умолчанию `master` в домашней папке). Из корня предмета запустите `python -B .codex/local_setup_tools/setup_xtts_cpu.py` для среды и `python -B .codex/local_setup_tools/restore_resource.py xtts` для данных. Если LibriSpeech ещё отсутствует, сначала выполните ту же команду восстановления с аргументом `asr`. Исходные Parquet лежат в `datasets/ai/dls-speech-asr/train100`, подготовленные WAV и разметка — в `datasets/ai/dls-speech-xtts`.

Для синтеза исходные веса XTTS-v2 сохраняются в `models/ai/dls-speech-xtts-v2`, свои чекпойнты — в `models/ai/dls-speech-xtts-finetunes/{one_minute,full}`. WavLM восстанавливается командой `python -B .codex/local_setup_tools/restore_resource.py wavlm`, ревизия `0a23162ffc49adcf42bdf836a00cb2eb45af3601`. Команды синтеза и проверки WavLM находятся в `files/run-minute-comparison.md` задания в учебном проекте. [Ревизия базовой XTTS](https://huggingface.co/coqui/XTTS-v2/tree/6c2b0d75eae4b7047358e3b6bd9325f857d43f77)

Исходные записи взяты из LibriSpeech train-clean-100, диктор 211. [Источник LibriSpeech и лицензия](https://www.openslr.org/12) · [Условие задания](https://github.com/DeepLearningSchool/Speech/blob/main/week_08_speech_tts_2/Homework/hw.ipynb)
