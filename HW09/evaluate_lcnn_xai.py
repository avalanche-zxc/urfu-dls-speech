"""Explain LCNN predictions for one aligned ASVspoof 2019 and VocV4 triplet."""
import argparse
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from antispoof import LCNN, lcnn_features
from asvspoof2019_eer import data_directory
from evaluate_lcnn import atomic_json
from evaluate_vocv4_reference import VOCODERS, load_vocv4_triplet, magnitude
from explain_lcnn import compare_top_mask, lcnn_maps, spectral_reference_mask, top_mask


TITLES = {"hifigan": "HiFi-GAN", "waveglow": "WaveGlow"}
SAMPLE_RATE = 16000
HOP = 160
N_FFT = 512
MODEL_FRAMES = 400


def align_waves(waves):
    """Estimate envelope delays on the STFT hop grid, then take a common interval."""
    length = min(map(len, waves))
    if length < N_FFT or max(map(len, waves)) - length > 1024:
        raise ValueError("Unexpected duration mismatch in the parallel triplet")
    complete_hops = length // HOP
    envelopes = [np.log(np.mean(wave[:complete_hops * HOP].reshape(-1, HOP)**2, axis=1) + 1e-10)
                 for wave in waves]
    reference = envelopes[0]
    limits = min(6, (complete_hops - 2) // 2)
    records = []
    for envelope in envelopes[1:]:
        correlations = {
            lag: float(np.corrcoef(reference[limits:complete_hops - limits],
                                   envelope[limits + lag:complete_hops - limits + lag])[0, 1])
            for lag in range(-limits, limits + 1)
        }
        if not all(np.isfinite(value) for value in correlations.values()):
            raise ValueError("Alignment requires a varying finite energy envelope")
        best = max(correlations, key=lambda lag: (correlations[lag], -abs(lag)))
        records.append(dict(delay_samples=best * HOP, envelope_correlation=correlations[best],
                            zero_delay_correlation=correlations[0]))
    shifts = [0] + [row["delay_samples"] for row in records]
    start = max(0, -min(shifts))
    stop = min(*(len(wave) - shift for wave, shift in zip(waves, shifts, strict=True)),
               start + (MODEL_FRAMES - 1) * HOP + N_FFT)
    return [wave[start+shift:stop+shift] for wave, shift in zip(waves, shifts, strict=True)], records


def plot_maps(path, clip, weights_label, spectra, maps):
    frames = spectra[0].shape[-1]
    left = (N_FFT - HOP) / (2 * SAMPLE_RATE)
    kwargs = dict(origin="lower", aspect="auto", interpolation="nearest",
                  extent=(left, left + frames * HOP / SAMPLE_RATE, 0, 8))
    fig, axes = plt.subplots(2, 5, figsize=(16, 6), sharex=True, sharey=True, layout="constrained")
    fig.suptitle(f"{clip} · Spectrograms and spoof-margin attributions · {weights_label}")
    decibels = [20 * np.log10(np.maximum(spec, 1e-5)) for spec in spectra]
    limit = max(float(np.quantile(np.abs(item["input_x_gradient"]), .99)) for item in maps)
    limit = max(limit, np.finfo(np.float32).eps)
    for row, name, spoof, item in zip(axes, VOCODERS, decibels[1:], maps, strict=True):
        row[0].imshow(decibels[0], cmap="magma", vmin=-70, vmax=35, **kwargs)
        image = row[1].imshow(spoof, cmap="magma", vmin=-70, vmax=35, **kwargs)
        row[2].imshow(spoof, cmap="magma", vmin=-70, vmax=35, **kwargs)
        row[2].imshow(np.ma.masked_where(~item["reference"], item["reference"]),
                      cmap="winter", vmin=0, vmax=1, alpha=.75, **kwargs)
        cam_image = row[3].imshow(item["grad_cam"], cmap="viridis", vmin=0, vmax=1, **kwargs)
        gradient_image = row[4].imshow(item["input_x_gradient"], cmap="coolwarm", vmin=-limit, vmax=limit, **kwargs)
        for axis, title in zip(row, ("Original", TITLES[name], "Reference overlay", "Grad-CAM", "Input × Gradient"), strict=True):
            axis.set_title(title)
        row[0].set_ylabel(f"{TITLES[name]} pair\nFrequency, kHz")
    fig.supxlabel("Time, s")
    fig.colorbar(image, ax=axes[:, :3].ravel().tolist(), shrink=.8, label="Magnitude, dB", location="bottom")
    fig.colorbar(cam_image, ax=axes[:, 3].tolist(), shrink=.8, location="bottom")
    fig.colorbar(gradient_image, ax=axes[:, 4].tolist(), shrink=.8, location="bottom", extend="both")
    fig.savefig(path / "vocv4-attributions.png", dpi=145)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(10, 5.5), sharex=True, sharey=True, layout="constrained")
    fig.suptitle(f"{clip} · Above the 95th percentile · {weights_label}")
    for row, name, item in zip(axes, VOCODERS, maps, strict=True):
        three = (item["reference"], top_mask(item["grad_cam"]), top_mask(item["input_x_gradient"]))
        for axis, title, mask in zip(row, ("Reference", "Grad-CAM", "Input × Gradient"), three, strict=True):
            axis.imshow(mask, cmap="gray_r", vmin=0, vmax=1, **kwargs)
            axis.set_title(f"{title} · {mask.mean():.2%}")
        row[0].set_ylabel(f"{TITLES[name]}\nFrequency, kHz")
    fig.supxlabel("Time, s")
    fig.savefig(path / "vocv4-top5-comparison.png", dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    weights = parser.add_mutually_exclusive_group(required=True)
    weights.add_argument("--checkpoint", type=Path)
    weights.add_argument("--test-weights", action="store_true", help="Use deterministic untrained weights to verify the pipeline.")
    parser.add_argument("--clip", default="LA_T_1138215")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(51)
    model = LCNN().eval()
    weight_info = dict(kind="untrained_test_fixture", seed=51) if args.test_weights else {"kind": "saved_checkpoint"}
    weights_label = "UNTRAINED TEST WEIGHTS"
    if args.checkpoint is not None:
        raw = args.checkpoint.read_bytes()
        saved = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model_state"], strict=True)
        weight_info.update(checkpoint=str(args.checkpoint.resolve()), sha256=sha256(raw).hexdigest(), epoch=saved["epoch"])
        weights_label = f"Checkpoint epoch {saved['epoch']}"

    clip, source = load_vocv4_triplet(data_directory(), args.clip)
    waves, alignment = align_waves(source)
    spectra = [magnitude(wave) for wave in waves]
    features = [lcnn_features(torch.from_numpy(wave)).unsqueeze(0) for wave in waves]
    with torch.no_grad():
        logits = model(torch.cat(features))
        probabilities = logits.softmax(dim=-1)
    predictions = {}
    for index, name in enumerate(("original", *VOCODERS)):
        expected = "bonafide" if index == 0 else "spoof"
        prediction = ("spoof", "bonafide")[int(logits[index].argmax())]
        predictions[name] = dict(expected=expected, predicted=prediction, correct=prediction == expected,
                                 spoof_probability=float(probabilities[index, 0]))

    maps, comparisons = [], {}
    for index, name in enumerate(VOCODERS, 1):
        _, reference = spectral_reference_mask(spectra[0], spectra[index])
        grad_cam, input_x_gradient = lcnn_maps(model, features[index])
        columns = reference.shape[-1]
        grad_cam = grad_cam[:, :columns]
        input_x_gradient = input_x_gradient[:, :columns]
        maps.append(dict(reference=reference, grad_cam=grad_cam, input_x_gradient=input_x_gradient))
        comparisons[name] = dict(reference_highlighted=int(reference.sum()), reference_fraction=float(reference.mean()),
                                 grad_cam=compare_top_mask(grad_cam, reference),
                                 input_x_gradient=compare_top_mask(input_x_gradient, reference))

    args.output_dir.mkdir(parents=True, exist_ok=False)
    plot_maps(args.output_dir, clip, weights_label, spectra, maps)
    layer_index = len(model.features) - 2
    report = dict(
        clip=clip, weights=weight_info, libraries={name: version(name) for name in ("torch", "grad-cam", "captum")},
        source_labels="ASVspoof 2019 LA bona-fide training utterance and its two VocV4 resyntheses",
        source_samples=[len(wave) for wave in source], alignment=dict(zip(VOCODERS, alignment, strict=True)),
        aligned_samples=len(waves[0]), comparison_grid=list(spectra[0].shape),
        model_frames=MODEL_FRAMES, predicted=predictions,
        target_layer=f"features.{layer_index} ({type(model.features[layer_index]).__name__})",
        target="spoof_logit - bonafide_logit", cutoff="strictly above each map's 95th percentile; abs for Input x Gradient",
        comparisons=comparisons,
    )
    atomic_json(args.output_dir / "xai.json", report)
    print(f"{clip}: wrote figures and xai.json ({weight_info['kind']})")


if __name__ == "__main__":
    main()
