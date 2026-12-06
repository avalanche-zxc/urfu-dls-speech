"""ASVspoof 2019 LA input and an STC-style Light CNN countermeasure."""
from io import BytesIO
from pathlib import PurePosixPath
import zipfile

import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.utils.data import Dataset

from asvspoof2019_eer import official_eer


def magnitude_spectrogram(wave, window=None):
    if window is None:
        window = torch.hann_window(400, device=wave.device, dtype=wave.dtype)
    return torch.stft(wave, n_fft=512, hop_length=160, win_length=400,
                      window=window, center=False, return_complex=True).abs()


def lcnn_features(wave, frames=400, random_crop=False, window=None):
    samples = (frames - 1) * 160 + 512
    if len(wave) < samples:
        wave = wave.repeat((samples + len(wave) - 1) // len(wave))
    excess = len(wave) - samples
    start = int(torch.randint(excess + 1, ())) if random_crop and excess else 0
    magnitude = magnitude_spectrogram(wave[start:start + samples], window)
    return magnitude.square().clamp_min(1e-8).log().unsqueeze(0)


class LADataset(Dataset):
    def __init__(self, archive, split, frames=400, random_crop=False):
        if split not in {"train", "dev", "eval"}:
            raise ValueError(split)
        self.archive, self.split, self.frames, self.random_crop = archive, split, frames, random_crop
        self._zip = None
        with zipfile.ZipFile(archive) as z:
            protocol_suffix = f".LA.cm.{split}.{'trn' if split == 'train' else 'trl'}.txt"
            protocol = [name for name in z.namelist() if name.endswith(protocol_suffix)]
            if len(protocol) != 1:
                raise ValueError(f"Unexpected protocol names: {protocol}")
            lines = z.read(protocol[0]).decode("utf-8").splitlines()
            folder = f"ASVspoof2019_LA_{split}"
            clips = {PurePosixPath(n).stem: n for n in z.namelist()
                     if folder in PurePosixPath(n).parts and n.endswith(".flac")}
        self.rows = []
        for line in lines:
            speaker, clip, _, attack, label = line.split()
            if label not in {"bonafide", "spoof"} or clip not in clips:
                raise ValueError(f"Invalid protocol row for {clip}")
            self.rows.append((clips[clip], int(label == "bonafide"), clip))
        if not self.rows or len({x[2] for x in self.rows}) != len(self.rows):
            raise ValueError("Empty or duplicated protocol")
        self.window = torch.hann_window(400)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        member, label, clip = self.rows[i]
        if self._zip is None:
            self._zip = zipfile.ZipFile(self.archive)
        wave, sr = sf.read(BytesIO(self._zip.read(member)), always_2d=True, dtype="float32")
        if sr != 16000 or not len(wave):
            raise ValueError(f"Unexpected sample rate or empty audio for {clip}")
        wave = torch.from_numpy(wave.mean(axis=1))
        return lcnn_features(wave, self.frames, self.random_crop, self.window), label, clip


class MaxFeatureMap(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, dim=1)
        return torch.maximum(a, b)


def conv_mfm(cin, cout, kernel):
    return [nn.Conv2d(cin, 2 * cout, kernel, padding=kernel // 2), MaxFeatureMap()]


class LCNN(nn.Module):
    def __init__(self):
        super().__init__()
        pool = lambda: nn.MaxPool2d(2)
        bn = nn.BatchNorm2d
        self.features = nn.Sequential(
            *conv_mfm(1, 32, 5), pool(),
            *conv_mfm(32, 32, 1), bn(32),
            *conv_mfm(32, 48, 3), pool(), bn(48),
            *conv_mfm(48, 48, 1), bn(48),
            *conv_mfm(48, 64, 3), pool(),
            *conv_mfm(64, 64, 1), bn(64),
            *conv_mfm(64, 32, 3), bn(32),
            *conv_mfm(32, 32, 1), bn(32),
            *conv_mfm(32, 32, 3), pool(),
        )
        self.classify = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
            nn.Linear(32*4*4, 160), MaxFeatureMap(),
            nn.Dropout(0.75), nn.BatchNorm1d(80), nn.Linear(80, 2),
        )
        for layer in self.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.classify(self.features(x))


def bonafide_scores(logits):
    return (logits[:, 1] - logits[:, 0]).detach().cpu().numpy()


def equal_error_rate(scores, labels):
    """Calculate official ASVspoof 2019 EER from bona fide scores and binary labels."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)
    if (scores.shape != labels.shape or not np.isfinite(scores).all()
            or set(np.unique(labels)) != {0, 1}):
        raise ValueError("Expected finite scores and both binary classes")
    return official_eer(scores[labels == 1], scores[labels == 0])[0]

