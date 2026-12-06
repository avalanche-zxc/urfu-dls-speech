"""Local XTTS GPT fine-tuning on the two fixed speaker-211 training splits."""
import argparse
import json
import os
from pathlib import Path
import re

import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from trainer import Trainer, TrainerArgs
from TTS.config.shared_configs import BaseDatasetConfig
from TTS.tts.datasets import load_tts_samples
from TTS.tts.configs.xtts_config import XttsAudioConfig
from TTS.tts.layers.xtts.trainer.gpt_trainer import GPTArgs, GPTTrainer, GPTTrainerConfig

from xtts_conditioning_mask import install_for_training


HERE = Path(__file__).resolve().parent
LOCAL_ROOT = Path(os.environ.get("URFU_LOCAL_ROOT") or Path.home() / "master")
DATA = LOCAL_ROOT / "datasets/ai/dls-speech-xtts"


def dataset_info(split):
    return BaseDatasetConfig(
        formatter="ljspeech", dataset_name=f"speaker211_{split}", path=str(DATA),
        meta_file_train=f"metadata_{split}.csv", meta_file_val="metadata_validation.csv",
        language="en",
    )


def load_and_check(config):
    train, val = load_tts_samples(config, eval_split=True)
    refs = {row.split("|", 1)[0] for row in (DATA/"metadata_references.csv").read_text().splitlines()}
    train_ids, val_ids = ({Path(item["audio_file"]).stem for item in split} for split in (train, val))
    if len(train_ids) != len(train) or len(val_ids) != len(val):
        raise ValueError("Duplicate clips")
    if not train_ids or not val_ids or train_ids & val_ids or (train_ids | val_ids) & refs:
        raise ValueError("Empty or overlapping training, validation, or reference splits")
    seconds = 0
    for item in train + val:
        info = sf.info(item["audio_file"])
        if info.samplerate != 22050 or not 3 <= info.duration <= 11.6:
            raise ValueError(f"Invalid XTTS audio: {item['audio_file']}")
        if Path(item['audio_file']).stem in train_ids:
            seconds += info.duration
    return train, val, seconds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["one_minute", "full"])
    parser.add_argument("--check-data", action="store_true")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--run-id", help="Store a new run under the selected split without replacing prior weights.")
    args = parser.parse_args()
    if args.check_data:
        for split in ("one_minute", "full"):
            train, val, seconds = load_and_check(GPTTrainerConfig(datasets=[dataset_info(split)]))
            print(split, len(train), len(val), round(seconds, 3), flush=True)
        return
    if not args.split or args.epochs < 1:
        parser.error("--split and a positive epoch count are required for training")
    if args.run_id and not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,39}", args.run_id):
        parser.error("--run-id must be 1–40 lowercase ASCII letters, digits or hyphens")
    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(2)
    torch.manual_seed(42)
    if not args.cpu:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; use --cpu explicitly for a CPU run")
        torch.cuda.set_per_process_memory_fraction(.25)

    pin = json.loads((HERE/"xtts-model-revision.json").read_text(encoding="utf-8"))
    if pin["repo"] != "coqui/XTTS-v2":
        raise ValueError("Unexpected base model")
    model_dir = Path(snapshot_download(
        pin["repo"], revision=pin["revision"], cache_dir=LOCAL_ROOT/"models/ai/dls-speech-xtts-v2",
        allow_patterns=["model.pth", "vocab.json", "dvae.pth", "mel_stats.pth"],
    ))
    output = LOCAL_ROOT/"models/ai/dls-speech-xtts-finetunes"/args.split
    if args.run_id:
        output = output / f"run-{args.run_id}"
    output.mkdir(parents=True, exist_ok=False)
    model_args = GPTArgs(
        max_conditioning_length=132300, min_conditioning_length=66150, max_wav_length=255995,
        max_text_length=200, mel_norm_file=str(model_dir/"mel_stats.pth"),
        dvae_checkpoint=str(model_dir/"dvae.pth"), xtts_checkpoint=str(model_dir/"model.pth"),
        tokenizer_file=str(model_dir/"vocab.json"), gpt_num_audio_tokens=1026,
        gpt_start_audio_token=1024, gpt_stop_audio_token=1025,
        gpt_use_masking_gt_prompt_approach=True, gpt_use_perceiver_resampler=True,
    )
    config = GPTTrainerConfig(
        datasets=[dataset_info(args.split)], model_args=model_args, audio=XttsAudioConfig(
            sample_rate=22050, dvae_sample_rate=22050, output_sample_rate=24000),
        output_path=str(output), run_name=f"XTTS_speaker211_{args.split}", epochs=args.epochs,
        batch_size=1, eval_batch_size=1, batch_group_size=0,
        num_loader_workers=0, num_eval_loader_workers=0, optimizer="AdamW",
        optimizer_params={"betas": [0.9, 0.96], "eps": 1e-8, "weight_decay": 1e-2},
        lr=5e-6, dashboard_logger="tensorboard", test_sentences=[],
        save_n_checkpoints=1, save_step=20, save_checkpoints=True, print_step=1,
    )
    train, val, seconds = load_and_check(config)
    model = GPTTrainer.init_from_config(config)
    install_for_training(model.xtts.gpt)
    model.requires_grad_(False)
    model.xtts.gpt.requires_grad_(True)
    (output/"inputs.json").write_text(json.dumps({
        "split": args.split, "base": pin, "training_clips": len(train),
        "training_seconds": seconds, "validation_clips": len(val), "epochs": args.epochs,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "trainable_submodule": "xtts.gpt",
        "conditioning_mask": "separate attention and acoustic strides; retain stop targets",
    }, indent=2), encoding="utf-8")
    trainer = Trainer(
        TrainerArgs(start_with_eval=True, grad_accum_steps=4),
        config, output_path=str(output), model=model, train_samples=train, eval_samples=val,
    )
    trainer.fit()


if __name__ == "__main__":
    main()

