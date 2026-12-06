"""Train and validate the Speech endpoint experiment on the original Golos splits."""
from dataclasses import dataclass
from pathlib import Path
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torchaudio

from audio_boundary import audio_chunk_count
from endpoint import CausalEndpointTransformer, choose_threshold, endpoint_metrics


def course_notebook(here):
    override = os.environ.get("EOU_COURSE_NOTEBOOK")
    return Path(override) if override else here.parent.parent / ".tasks/T52/sources/original.ipynb"


def course_data(source):
    """Reuse the task's data setup, collation and checkpoint architecture."""
    cells = json.loads(source.read_text(encoding="utf-8"))["cells"]
    scope = dict(globals())
    for i, marker in [(11, "class DataConfig"), (17, "class EndOfUtteranceDataset"),
                      (19, "class EndOfUtteranceModel"), (21, "def collate_fn")]:
        code = "".join(cells[i]["source"])
        if marker not in code:
            raise ValueError(f"Unexpected source cell {i}")
        exec(compile(code, f"{source.name}#{i}", "exec"), scope)

    class SpeechDataset(scope["EndOfUtteranceDataset"]):
        def load_audio(self, path):
            audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
            wave = torch.from_numpy(audio.mean(axis=1))
            if sample_rate != self.config.sample_rate:
                wave = torchaudio.functional.resample(wave, sample_rate, self.config.sample_rate)
            return wave

        def __getitem__(self, idx):
            path = self.paths[idx]
            waveform = self.load_audio(path)
            chunks = audio_chunk_count(waveform.numel(), self.config.sample_rate, self.config.chunk_size)
            mel = self.mel_spec_transform(waveform)
            # A centered transform can add a frame at EOF and generate a phantom chunk.
            # Keep the original features inside each real chunk.
            mel = mel[:, :chunks * self.config.stride]
            features = self.create_features(torch.log(mel + 1e-9))
            if len(features) != chunks:
                raise ValueError(f"Mel feature count disagrees with audio length for {path}")
            target = self.eou_targets[idx]
            return {
                "features": features,
                "labels": self.create_labels(chunks, target),
                "eou_target": target,
                "transcription": self.transcriptions[idx],
                "path": path,
                "hash_id": self.hash_ids[idx],
            }

    return scope["DataConfig"](), SpeechDataset, scope["EndOfUtteranceModel"], scope["collate_fn"]


@torch.inference_mode()
def evaluate(model, loader, raw_logits, threshold, chunk_ms):
    model.eval()
    probabilities, lengths, targets = [], [], []
    for batch in loader:
        output = model(batch["features"])
        if raw_logits:
            output = output.sigmoid()
        lengths.extend(batch["labels_lens"])
        targets.extend(batch["eou_targets"])
        probabilities.extend(output.numpy())
    if threshold is None:
        threshold = choose_threshold(probabilities, lengths, targets, chunk_ms)
    metrics = endpoint_metrics(probabilities, lengths, targets, threshold, chunk_ms)
    latency = np.asarray(metrics.pop("endpoints_ms")) - np.asarray(targets)
    metrics.update(
        examples=len(lengths), threshold=float(threshold),
        mean_latency_ms=float(latency.mean()),
        median_latency_ms=float(np.median(latency)),
    )
    return metrics


def load_course_baseline(model_type, input_dim, path):
    # The official checkpoint stores its threshold as a NumPy scalar.
    allowed = [np._core.multiarray.scalar, np.dtype, np.dtypes.Float32DType, np.dtypes.Float64DType]
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = model_type(input_dim=input_dim)
    model.load_state_dict(checkpoint["model_state"])
    return model.eval(), float(checkpoint["threshold"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(52)
    here = Path(__file__).resolve().parent
    source = course_notebook(here)
    home = Path(os.environ.get("URFU_LOCAL_ROOT") or Path.home() / "master")
    root = home / "datasets/ai/dls-speech-eou"
    config, dataset_type, baseline_type, collate = course_data(source)
    train = dataset_type(str(root / "golos_farfield_train"), config)
    validation = dataset_type(str(root / "golos_farfield_val"), config)
    print(f"Data: train={len(train)} validation={len(validation)}", flush=True)
    train_loader = DataLoader(train, batch_size=32, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(validation, batch_size=32, collate_fn=collate)
    test_batch = next(iter(val_loader))
    example = test_batch["features"][:1]
    dim = example.shape[-1]
    model = CausalEndpointTransformer(dim)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params < 2_000_000
    model.eval()
    with torch.inference_mode():
        cut = min(10, example.shape[1])
        delta = float((model(example)[:, :cut] - model(example[:, :cut])).abs().max())
    assert delta < 1e-6, delta
    baseline, baseline_threshold = load_course_baseline(baseline_type, dim, root / "baseline_model.pt")
    baseline_metrics = evaluate(baseline, val_loader, False, baseline_threshold, config.chunk_size)
    print("Baseline:", json.dumps(baseline_metrics), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loss_fn = nn.BCEWithLogitsLoss()
    history = []
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        model.train()
        loss_total = 0.0
        for n, batch in enumerate(train_loader, 1):
            optimizer.zero_grad(set_to_none=True)
            output = model(batch["features"])
            valid = batch["features_mask"].bool()
            loss = loss_fn(output[valid], batch["labels"][valid])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            loss_total += loss.item()
            if n % 50 == 0:
                print(f"Epoch {epoch}: batch {n}/{len(train_loader)} loss={loss_total/n:.4f}", flush=True)
        scheduler.step()
        metrics = evaluate(model, val_loader, True, None, config.chunk_size)
        assert metrics["early_rate"] <= 0.05
        result = dict(epoch=epoch, train_loss=loss_total / len(train_loader),
                      elapsed_seconds=time.monotonic() - start, **metrics)
        history.append(result)
        if metrics["mae_ms"] < best:
            best = metrics["mae_ms"]
            tmp = here / "endpoint-best.tmp"
            torch.save(dict(model_state=model.state_dict(), **result), tmp)
            tmp.replace(here / "endpoint-best.pt")
        details = dict(parameters=n_params, prefix_logit_max_delta=delta,
                       baseline=baseline_metrics, history=history)
        tmp = here / "endpoint-training.tmp"
        tmp.write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
        tmp.replace(here / "endpoint-training.json")
        print(result, flush=True)


if __name__ == "__main__":
    main()



