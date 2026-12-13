"""Overfit the audio adapter on reviewed, model-generated question/answer pairs."""
import argparse
from dataclasses import asdict
from hashlib import file_digest, sha256
import json
from math import isfinite
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import local_runtime
import torch
from filelock import FileLock

SEED = 54
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 0
MAX_GRAD_NORM = 1
TARGET_LOSS = .2
CHECKPOINT_VERSION = 1
BASELINE_EPOCHS = 15


def check_reviewed(path):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if len(rows) < 2 or len({row["audio_path"] for row in rows}) != len(rows):
        raise ValueError("The overfit set must contain distinct reviewed audio clips")
    if any(not row.get("generator") or not row["question"] or not row["answer"] for row in rows):
        raise ValueError("All pairs must come from the question and answer generator")
    return rows


def sha256_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def tensor_digest(items):
    digest = sha256()
    for name, value in items:
        tensor = value.detach().cpu().contiguous()
        header = json.dumps([name, str(tensor.dtype), list(tensor.shape)])
        digest.update(header.encode("utf-8"))
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def atomic_write(path, write):
    with NamedTemporaryFile(dir=path.parent, prefix=".overfit-", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temporary.replace(path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def write_report(path, report):
    contents = (json.dumps(report, indent=2) + "\n").encode("utf-8")
    atomic_write(path, lambda stream: stream.write(contents))


def save_checkpoint(path, identity, adapter, optimizer, report, next_epoch, device):
    contents = {
        "version": CHECKPOINT_VERSION, "identity": identity, "next_epoch": next_epoch,
        "adapter": adapter.state_dict(), "optimizer": optimizer.state_dict(),
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "report": report,
    }
    atomic_write(path, lambda stream: torch.save(contents, stream))


def restore_checkpoint(path, identity, adapter, optimizer, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["version"] != CHECKPOINT_VERSION or checkpoint["identity"] != identity:
        raise ValueError(f"Checkpoint data, weights or training settings differ: {path}")
    report = checkpoint["report"]
    next_epoch = checkpoint["next_epoch"]
    if [entry["epoch"] for entry in report["history"]] != list(range(1, next_epoch)):
        raise ValueError(f"Checkpoint history does not match the next epoch: {path}")
    adapter.load_state_dict(checkpoint["adapter"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])
    torch.set_rng_state(checkpoint["cpu_rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)
    return report, next_epoch


def extension_plan(files, baseline, manifest_sha256, epoch_limit, *, baseline_epochs=BASELINE_EPOCHS):
    """Anchor an independent continuation to one completed baseline run."""
    if epoch_limit <= baseline_epochs:
        raise ValueError("The extension limit must exceed the baseline epoch limit")
    checkpoint = baseline / f"checkpoint-{manifest_sha256}.pt"
    adapter = baseline / f"adapter-{manifest_sha256[:12]}.pt"
    progress = json.loads((files / "overfit-resumable-progress.json").read_bytes())
    report = json.loads((files / "overfit-result.json").read_bytes())
    history = progress["history"]
    if ([entry["epoch"] for entry in history] != list(range(1, baseline_epochs + 1))
            or progress["dataset_sha256"] != manifest_sha256 or progress["criterion_met"] is not False
            or any(not isfinite(entry["training_loss"]) or entry["training_loss"] < TARGET_LOSS
                   for entry in history)
            or any(report.get(key) != value for key, value in progress.items())
            or report["training_checkpoint_sha256"] != sha256_file(checkpoint)
            or report["adapter_sha256"] != sha256_file(adapter)):
        raise ValueError("The baseline must be a completed, verified run that has not reached its target")
    provenance = dict(baseline_epochs=baseline_epochs, epoch_limit=epoch_limit,
                      baseline_checkpoint_sha256=report["training_checkpoint_sha256"],
                      baseline_adapter_sha256=report["adapter_sha256"])
    return checkpoint, progress, provenance


def verify_extension_progress(report, baseline, provenance):
    limit = provenance["epoch_limit"]
    history = report["history"]
    if (report.get("continuation") != provenance
            or any(report.get(key) != value for key, value in baseline.items()
                   if key not in {"history", "criterion_met", "checkpoint_path"})
            or history[:len(baseline["history"])] != baseline["history"]
            or len(history) > limit
            or report["criterion_met"] is not (history[-1]["training_loss"] < TARGET_LOSS)):
        raise ValueError("The continuation journal does not match its baseline and epoch limit")


def restore_extension(checkpoint, identity, adapter, optimizer, device, plan):
    original, baseline, provenance = plan
    if checkpoint.exists():
        report, next_epoch = restore_checkpoint(checkpoint, identity, adapter, optimizer, device)
        verify_extension_progress(report, baseline, provenance)
        if report["checkpoint_path"] != str(checkpoint):
            raise ValueError("Continuation checkpoint path does not match its journal")
        return report, next_epoch
    report, next_epoch = restore_checkpoint(original, identity, adapter, optimizer, device)
    if report != baseline or next_epoch != provenance["baseline_epochs"] + 1:
        raise ValueError("Baseline journal and checkpoint differ")
    report = dict(report, checkpoint_path=str(checkpoint), continuation=provenance)
    save_checkpoint(checkpoint, identity, adapter, optimizer, report, next_epoch, device)
    return report, next_epoch


@torch.no_grad()
def cache_whisper_examples(model, examples):
    if (not model.model_config.freeze_whisper or model.whisper_encoder.training
            or any(parameter.requires_grad for parameter in model.whisper_encoder.parameters())):
        raise ValueError("Feature caching requires a frozen Whisper encoder in eval mode")
    cached = []
    for batch in examples:
        features = model.whisper_features(batch["audio_values"]).detach().cpu().contiguous()
        cached.append(dict(batch, audio_values=None, cached_whisper_features=features))
    return cached


@torch.no_grad()
def loss_on_all(model, examples):
    model.eval()
    total_loss, tokens = 0.0, 0
    for batch in examples:
        n = batch["labels"][:, 1:].ne(-100).sum().item()
        loss = float(model(**batch, answer_tokens_only=True))
        if not isfinite(loss):
            raise ValueError("Non-finite loss while measuring the training set")
        total_loss += loss * n
        tokens += n
    return total_loss / tokens


def train_epoch(model, examples, optimizer):
    model.train()
    for i in torch.randperm(len(examples)).tolist():
        optimizer.zero_grad(set_to_none=True)
        loss = model(**examples[i], answer_tokens_only=True)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite adapter loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.audio_adapter.parameters(), MAX_GRAD_NORM, error_if_nonfinite=True)
        optimizer.step()
    return loss_on_all(model, examples)


def run(args, reviewed, rows, manifest_sha256, directory, audio_hashes, *, extension=None):
    from transformers import __version__ as transformers_version
    from transformers import AutoModelForCausalLM, AutoTokenizer, WhisperFeatureExtractor

    from audio_data import AudioDataCollator, AudioInstructDataset
    from audio_model import AudioLLM, ModelConfig, generate

    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        torch.cuda.set_per_process_memory_fraction(.25)
    here = Path(__file__).resolve().parent
    qwen_cache = local_runtime.local_path("models", "dls-speech-audiollm-tokenizer")
    whisper_cache = local_runtime.local_path("models", "dls-speech-audiollm-features")
    config = ModelConfig(
        adapter_dropout=0,
        whisper_revision="973afd24965f72e36ca33b3055d56a652f456b4d",
        llm_revision="c1899de289a04d12100db370d81485cdf75e47ca",
    )
    extractor = WhisperFeatureExtractor.from_pretrained(
        config.whisper_model, revision=config.whisper_revision, cache_dir=whisper_cache,
    )
    tokenizer = AutoTokenizer.from_pretrained(config.llm_model, revision=config.llm_revision, cache_dir=qwen_cache)
    llm = AutoModelForCausalLM.from_pretrained(
        config.llm_model, revision=config.llm_revision, cache_dir=qwen_cache,
        dtype=torch.bfloat16, use_safetensors=True, low_cpu_mem_usage=True,
    )
    model = AudioLLM(config, llm=llm, tokenizer=tokenizer)
    frozen_weights = {
        "whisper": tensor_digest(model.whisper_encoder.state_dict().items()),
        "qwen": tensor_digest(model.llm.state_dict().items()),
    }
    model.to(device)
    dataset = AudioInstructDataset(reviewed, model.tokenizer, extractor)
    collate = AudioDataCollator(model.tokenizer.pad_token_id)
    examples = [collate([dataset[idx]]) for idx in range(len(dataset))]
    training_examples = cache_whisper_examples(model, examples) if args.cache_whisper_features else examples
    optimizer = torch.optim.AdamW(model.audio_adapter.parameters(), lr=LEARNING_RATE,
                                  weight_decay=WEIGHT_DECAY)
    identity = dict(
        manifest_sha256=manifest_sha256, audio_sha256=audio_hashes,
        model_config=asdict(config), frozen_fingerprints=frozen_weights,
        preprocessed_fingerprints=[tensor_digest(batch.items()) for batch in examples],
        torch_version=str(torch.__version__), transformers_version=transformers_version,
        device=args.device, cuda_device=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        threads=args.threads, epochs=BASELINE_EPOCHS if extension else args.epochs,
        seed=SEED, llm_dtype=str(model.get_dtype()),
        optimizer="AdamW", learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
        max_grad_norm=MAX_GRAD_NORM, target_loss=TARGET_LOSS, loss="causal_answer_positions_v1",
    )
    if args.cache_whisper_features:
        identity["whisper_cache"] = {
            "format": "frozen-eval-hidden-state-cpu-v1",
            "fingerprints": [tensor_digest([("hidden_state", batch["cached_whisper_features"])])
                             for batch in training_examples],
        }
    checkpoint = directory / f"checkpoint-{manifest_sha256}.pt"
    reports = directory if extension else here
    progress = reports / "overfit-resumable-progress.json"
    if extension:
        report, next_epoch = restore_extension(checkpoint, identity, model.audio_adapter, optimizer, device, extension)
        print(f"Resuming verified continuation at epoch {next_epoch}", flush=True)
    elif checkpoint.exists():
        report, next_epoch = restore_checkpoint(checkpoint, identity, model.audio_adapter, optimizer, device)
        print(f"Resuming at epoch {next_epoch}", flush=True)
    else:
        report = dict(dataset_sha256=manifest_sha256, rows=len(rows), whisper_revision=config.whisper_revision,
                      qwen_revision=config.llm_revision, trainable="audio_adapter",
                      criterion="token-weighted training loss < 0.2", criterion_met=False, history=[],
                      loss_projection=identity["loss"], initial_loss=loss_on_all(model, training_examples),
                      checkpoint_path=str(checkpoint))
        if args.cache_whisper_features:
            report["whisper_cache_format"] = identity["whisper_cache"]["format"]
        next_epoch = 1
        save_checkpoint(checkpoint, identity, model.audio_adapter, optimizer, report, next_epoch, device)
    write_report(progress, report)
    for epoch in range(next_epoch, args.epochs + 1):
        if report["criterion_met"]:
            break
        loss = train_epoch(model, training_examples, optimizer)
        report["history"].append(dict(epoch=epoch, training_loss=loss))
        report["criterion_met"] = loss < TARGET_LOSS
        save_checkpoint(checkpoint, identity, model.audio_adapter, optimizer, report, epoch + 1, device)
        write_report(progress, report)
        print(epoch, loss, flush=True)
    model.eval()
    predictions = []
    for row, batch in zip(rows[:3], examples[:3], strict=True):
        answer = generate(
            model, batch["audio_values"], user_prompt=f"Based on the given audio, answer the question: {row['question']}",
            max_new_tokens=32, do_sample=False,
        )
        predictions.append(dict(question=row["question"], expected=row["answer"], generated=answer))
    report["generation_on_training_examples"] = predictions
    adapter_path = directory / f"adapter-{manifest_sha256[:12]}.pt"
    adapter = {name: value.detach().cpu() for name, value in model.audio_adapter.state_dict().items()}
    atomic_write(adapter_path, lambda stream: torch.save(adapter, stream))
    report["adapter_path"] = str(adapter_path)
    report["adapter_sha256"] = sha256_file(adapter_path)
    report["training_checkpoint_sha256"] = sha256_file(checkpoint)
    write_report(reports / "overfit-result.json", report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reviewed", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=BASELINE_EPOCHS)
    parser.add_argument("--extend-baseline", action="store_true",
                        help="Fork the finished 15-epoch run into a separate external continuation")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cache-whisper-features", action="store_true",
                        help="Precompute frozen Whisper outputs once for the six-pair CPU experiment")
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error("--epochs and --threads must be positive")
    reviewed = args.reviewed.resolve(strict=True)
    rows = check_reviewed(reviewed)
    if args.cache_whisper_features and (args.device != "cpu" or len(rows) != 6):
        parser.error("--cache-whisper-features is available for the six-pair CPU experiment")
    manifest_sha256 = sha256_file(reviewed)
    audio_hashes = [sha256_file(local_runtime.resolve_audio_path(row["audio_path"], reviewed.parent))
                    for row in rows]
    baseline = local_runtime.local_path("models", "dls-speech-audiollm-overfit")
    if args.extend_baseline and (args.epochs <= BASELINE_EPOCHS or args.device != "cpu"
                                 or args.threads != 1 or not args.cache_whisper_features):
        parser.error("Use --epochs > 15 and the baseline CPU, one-thread, cached-feature settings")
    baseline.mkdir(parents=True, exist_ok=True)
    with FileLock(str(baseline / "overfit.lock"), timeout=0):
        extension = None
        directory = baseline
        if args.extend_baseline:
            extension = extension_plan(Path(__file__).resolve().parent, baseline, manifest_sha256, args.epochs)
            directory = baseline / f"extension-to-{args.epochs}"
            directory.mkdir(exist_ok=True)
            if directory.resolve() != directory:
                raise ValueError("The continuation directory must be separate from the baseline")
        run(args, reviewed, rows, manifest_sha256, directory, audio_hashes, extension=extension)


if __name__ == "__main__":
    main()

