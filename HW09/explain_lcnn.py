"""Spectral reference masks and LCNN attributions for the parallel VocV4 comparisons."""
import numpy as np
from scipy.ndimage import gaussian_filter
from torch import nn


def spectral_reference_mask(bonafide_magnitude, vocoded_magnitude):
    """Equation 2 of Grinberg et al. (2025), arXiv:2506.03425."""
    bona = np.asarray(bonafide_magnitude, dtype=np.float64)
    spoof = np.asarray(vocoded_magnitude, dtype=np.float64)
    if bona.shape != spoof.shape or bona.ndim != 2 or not bona.size:
        raise ValueError("Expected aligned magnitudes on the same frequency/time grid")
    if not np.isfinite(bona).all() or not np.isfinite(spoof).all() or (bona < 0).any() or (spoof < 0).any():
        raise ValueError("Magnitude spectrogram values must be finite and nonnegative")
    # Rows are frequency bins and columns are time. Variances and kernel sizes
    # follow the paper, reordered to match these axes.
    sigma = (np.sqrt(5), np.sqrt(3))
    bona_smoothed = gaussian_filter(bona, sigma=sigma, radius=(5, 1), mode="reflect")
    spoof_smoothed = gaussian_filter(spoof, sigma=sigma, radius=(5, 1), mode="reflect")
    epsilon = max(float(bona_smoothed.max()) * 1e-8, np.finfo(np.float64).eps)
    ratio = np.abs(spoof_smoothed - bona_smoothed) / np.maximum(bona_smoothed, epsilon)
    threshold = float(np.quantile(ratio, .95))
    return ratio, ratio > threshold


class SpoofMargin(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, inputs):
        logits = self.model(inputs)
        return logits[:, :1] - logits[:, 1:2]


def lcnn_maps(model, log_power):
    """Explain the spoof margin with the two libraries required by the assignment."""
    from captum.attr import InputXGradient
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    if log_power.ndim != 4 or log_power.shape[:2] != (1, 1):
        raise ValueError("Expected one mono spectrogram in [batch, channel, frequency, time] form")
    wrapped = SpoofMargin(model).eval()
    log_power = log_power.detach().to(next(model.parameters()).device).requires_grad_(True)
    target = model.features[-2]
    with GradCAM(model=wrapped, target_layers=[target]) as cam:
        grad_cam = cam(input_tensor=log_power, targets=[ClassifierOutputTarget(0)])[0]
    input_x_gradient = InputXGradient(wrapped).attribute(log_power, target=0)[0, 0]
    return grad_cam, input_x_gradient.detach().cpu().numpy()


def top_mask(attribution):
    values = np.abs(np.asarray(attribution))
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected a finite, non-empty attribution map")
    return values > np.quantile(values, .95)


def compare_top_mask(attribution, reference):
    predicted = top_mask(attribution)
    if predicted.shape != reference.shape:
        raise ValueError("Reference and attribution must be on the same finite grid")
    intersection = int(np.count_nonzero(predicted & reference))
    union = int(np.count_nonzero(predicted | reference))
    return dict(iou=intersection / union if union else None, intersection=intersection,
                union=union, highlighted=int(predicted.sum()), fraction=float(predicted.mean()))

