"""Measure paper-style reference masks for one original ASVspoof/VocV4 training utterance."""
from io import BytesIO
from pathlib import Path, PurePosixPath
import json
import os
import tarfile
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch

from explain_lcnn import spectral_reference_mask
from antispoof import magnitude_spectrogram


VOCODERS = ("hifigan", "waveglow")


def load_mono(data):
    wave, rate = sf.read(BytesIO(data), dtype="float32", always_2d=True)
    if rate != 16000 or not len(wave) or not np.isfinite(wave).all():
        raise ValueError("Expected finite 16-kHz source audio")
    return wave.mean(axis=1)


def magnitude(wave):
    return magnitude_spectrogram(torch.from_numpy(wave)).numpy()


def load_vocv4_triplet(root, requested_clip=None):
    with zipfile.ZipFile(root/"LA.zip") as la:
        protocol = next(n for n in la.namelist() if n.endswith(".LA.cm.train.trn.txt"))
        bona = {line.split()[1] for line in la.read(protocol).decode().splitlines()
                if line.split()[-1] == "bonafide"}
        original = {PurePosixPath(n).stem:n for n in la.namelist()
                    if "ASVspoof2019_LA_train" in n and n.endswith(".flac")}
        with tarfile.open(root/"project09-voc.v4.tar") as vocoded:
            members = {}
            for m in vocoded:
                prefix, _, clip = PurePosixPath(m.name).stem.partition("_LA_")
                if m.isfile() and prefix in VOCODERS and clip:
                    members[(prefix, "LA_"+clip)] = m
                    if requested_clip and all((v, requested_clip) in members for v in VOCODERS):
                        break
            possible = sorted(clip_id for clip_id in bona if clip_id in original
                              and all((v, clip_id) in members for v in VOCODERS))
            if not possible:
                raise ValueError("No bona-fide training utterance with both matched vocoders")
            clip = requested_clip or ("LA_T_1138215" if "LA_T_1138215" in possible else possible[0])
            if clip not in possible:
                raise ValueError(f"No complete bona-fide triplet for {clip}")
            waves = [load_mono(la.read(original[clip]))]
            for variant in VOCODERS:
                with vocoded.extractfile(members[(variant,clip)]) as stream:
                    waves.append(load_mono(stream.read()))
    return clip, waves


def main():
    torch.set_num_threads(1)
    out = Path(__file__).resolve().parent
    root = Path(os.environ.get("URFU_LOCAL_ROOT") or Path.home()/"master")/"datasets/ai/dls-speech-antispoof"
    clip, waves = load_vocv4_triplet(root)
    lengths = [len(wave) for wave in waves]
    if max(lengths) - min(lengths) > 1024:
        raise ValueError(f"Check alignment before comparing these recordings: {lengths}")
    length = min(lengths)
    specs = [magnitude(w[:length]) for w in waves]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), constrained_layout=True)
    metrics = {}
    kwargs=dict(origin="lower", aspect="auto", extent=(0,length/16000,0,8000), interpolation="nearest")
    for ax, spec, title in zip(axes[0], specs, ("Original", "HiFi-GAN", "WaveGlow"), strict=True):
        ax.imshow(20*np.log10(np.maximum(spec,1e-5)), vmin=-70, vmax=35, **kwargs)
        ax.set_title(title)
    axes[1,0].axis("off")
    for ax, spec, name in zip(axes[1,1:], specs[1:], VOCODERS, strict=True):
        ratio, mask = spectral_reference_mask(specs[0],spec)
        ax.imshow(mask, cmap="gray_r", **kwargs)
        ax.set_title("Reference mask: "+name)
        metrics[name] = dict(highlighted=int(mask.sum()), fraction=float(mask.mean()),
                             shape=list(mask.shape), quantile_95=float(np.quantile(ratio,.95)))
    for ax in [*axes[0], *axes[1,1:]]:
        ax.set_xlabel("Time, s")
        ax.set_ylabel("Frequency, Hz")
    fig.savefig(out/"vocv4-reference-masks.png",dpi=150)
    plt.close(fig)
    report = dict(clip=clip, source="Zenodo 7314976 Voc.v4 + ASVspoof2019 LA train",
                  lengths_samples=lengths, samples_compared=length, variants=metrics,
                  classification_explanation=False)
    (out/"vocv4-reference-check.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(report,flush=True)


if __name__ == "__main__":
    main()

