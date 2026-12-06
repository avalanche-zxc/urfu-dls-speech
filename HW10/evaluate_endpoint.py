"""Generate predictions for the official test split with the validation-selected threshold."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from audio_boundary import verify_audio_boundaries
from endpoint import CausalEndpointTransformer, endpoint_metrics
from train_endpoint import course_data, course_notebook, evaluate, load_course_baseline


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=here)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    data_root = Path(os.environ.get("URFU_LOCAL_ROOT") or Path.home() / "master")
    source = course_notebook(here)
    config, dataset_type, baseline_type, collate = course_data(source)
    dataset_root = data_root / "datasets/ai/dls-speech-eou"
    test_root = dataset_root / "golos_farfield_test"
    test = dataset_type(str(test_root), config)
    validation = dataset_type(str(dataset_root / "golos_farfield_val"), config)
    val_loader = DataLoader(validation, batch_size=32, collate_fn=collate)
    loader = DataLoader(test, batch_size=32, shuffle=False, collate_fn=collate)
    report = json.loads((here / "endpoint-training.json").read_text(encoding="utf-8"))
    if len(report["history"]) < 5:
        raise RuntimeError("Run all five training epochs before reporting the test result")
    checkpoint = torch.load(here / "endpoint-best.pt", map_location="cpu", weights_only=True)
    model = CausalEndpointTransformer(config.stride * config.n_mels).eval()
    model.load_state_dict(checkpoint["model_state"], strict=True)
    baseline, baseline_threshold = load_course_baseline(
        baseline_type, config.stride * config.n_mels, dataset_root / "baseline_model.pt"
    )
    baseline_metrics = evaluate(baseline, val_loader, False, baseline_threshold, config.chunk_size)
    validation_metrics = evaluate(model, val_loader, True, None, config.chunk_size)
    if validation_metrics["early_rate"] > 0.05:
        raise ValueError("Corrected validation early rate exceeds 5%")
    validation_metrics["epoch"] = checkpoint["epoch"]
    threshold = validation_metrics["threshold"]
    validation_report = dict(
        baseline=baseline_metrics,
        transformer=validation_metrics,
        threshold_source="validation after removing phantom EOF chunks",
        checkpoint_epoch_selected_on_original_validation=checkpoint["epoch"],
    )
    (output / "endpoint-validation-check.json").write_text(
        json.dumps(validation_report, indent=2) + "\n", encoding="utf-8"
    )
    print("Validation:", validation_report, flush=True)
    probabilities, lengths, targets, ids, frame_labels = [], [], [], [], []
    with torch.inference_mode():
        for batch in loader:
            probabilities.extend(model(batch["features"]).sigmoid().numpy())
            lengths.extend(batch["labels_lens"])
            targets.extend(batch["eou_targets"])
            ids.extend(batch["hash_ids"])
            frame_labels.extend(batch["labels"].numpy())
    if len(ids) != len(test) or len(set(ids)) != len(ids) or not np.isfinite(targets).all():
        raise ValueError("Invalid test identifiers or targets")
    metrics = endpoint_metrics(probabilities, lengths, targets, threshold, config.chunk_size)
    endpoints = metrics.pop("endpoints_ms")
    csv_path = output / "solution.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "eou"])
        writer.writerows(zip(ids, endpoints, strict=True))
    tp = fp = fn = tn = 0
    for scores, labels, length in zip(probabilities, frame_labels, lengths, strict=True):
        predicted = scores[:length] > threshold
        expected = labels[:length].astype(bool)
        tp += int(np.count_nonzero(predicted & expected))
        fp += int(np.count_nonzero(predicted & ~expected))
        fn += int(np.count_nonzero(~predicted & expected))
        tn += int(np.count_nonzero(~predicted & ~expected))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    result = dict(epoch=checkpoint["epoch"], threshold=threshold, examples=len(ids),
                  frame_metrics=dict(precision=precision, recall=recall, f1=f1, tp=tp, fp=fp, fn=fn, tn=tn),
                  **metrics)
    check = verify_audio_boundaries(csv_path, test_root, config.chunk_size)
    if check["rows"] != len(test) or abs(check["mae_ms"] - result["mae_ms"]) > 0.001:
        raise ValueError("Independent WAV and target validation disagrees with the test report")
    result["wav_boundary_check"] = check
    (output / "endpoint-test.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()

