"""Causal endpoint model and utterance-level evaluation for Speech module 10."""
import math

import numpy as np
import torch
from torch import nn


class CausalEndpointTransformer(nn.Module):
    def __init__(self, input_dim, width=192, heads=4, layers=3):
        super().__init__()
        self.projection = nn.Linear(input_dim, width)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                width, heads, dim_feedforward=width * 3,
                dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
            ),
            layers,
            norm=nn.LayerNorm(width),
            enable_nested_tensor=False,
        )
        self.head = nn.Linear(width, 1)

    def forward(self, features):
        time = features.shape[1]
        device = features.device
        projected = self.projection(nn.functional.layer_norm(features, (features.shape[-1],)))
        width = projected.shape[-1]
        positions = torch.arange(time, device=device, dtype=torch.float32)[:, None]
        frequencies = torch.exp(
            torch.arange(0, width, 2, device=device, dtype=torch.float32)
            * (-math.log(10000) / width)
        )
        phase = positions * frequencies
        encoding = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)[:, :width]
        future = torch.ones((time, time), dtype=torch.bool, device=device).triu(1)
        result = self.encoder(projected + encoding.to(projected.dtype), mask=future)
        return self.head(result).squeeze(-1)


def valid_probabilities(probabilities, lengths):
    if len(probabilities) != len(lengths):
        raise ValueError("A valid length is required for each utterance")
    for p, length in zip(probabilities, lengths):
        p = np.asarray(p, dtype=np.float64)[:length]
        if length < 1 or len(p) != length or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise ValueError("Invalid frame probabilities or sequence length")
        yield p


def choose_threshold(probabilities, lengths, target_ms, chunk_ms=100, early_rate=0.05):
    if not 0 <= early_rate < 1 or chunk_ms <= 0 or len(lengths) != len(target_ms) or not len(lengths):
        raise ValueError("Invalid validation data or early rate")
    maxima = []
    for p, target in zip(valid_probabilities(probabilities, lengths), target_ms):
        frame_ends = chunk_ms * np.arange(1, len(p) + 1)
        maxima.append(p[frame_ends < target].max(initial=0))
    allowed = math.floor(early_rate * len(maxima))
    return float(sorted(maxima)[len(maxima) - allowed - 1])


def endpoint_metrics(probabilities, lengths, target_ms, threshold, chunk_ms=100):
    if len(lengths) != len(target_ms) or not len(lengths):
        raise ValueError("One target is required for each nonempty evaluation utterance")
    endpoints, detected = [], []
    for p in valid_probabilities(probabilities, lengths):
        crossings = np.flatnonzero(p > threshold)
        detected.append(bool(len(crossings)))
        frame = (int(crossings[0]) + 1) if len(crossings) else len(p)
        endpoints.append(frame * chunk_ms)
    delays = np.asarray(endpoints) - np.asarray(target_ms)
    positive = delays[delays > 0]
    early = (delays < 0) & np.asarray(detected)
    return {
        "endpoints_ms": endpoints,
        "early_rate": float(np.mean(early)),
        "miss_rate": float(1 - np.mean(detected)),
        "mae_ms": float(np.abs(delays).mean()),
        "positive_mean_latency_ms": float(positive.mean()) if len(positive) else None,
        "positive_latency_ms": {
            str(q): float(np.percentile(positive, q)) if len(positive) else None
            for q in (50, 75, 90, 99)
        },
    }


