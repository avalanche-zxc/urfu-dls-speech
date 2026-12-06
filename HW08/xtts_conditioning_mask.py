"""Use separate frame rates for XTTS conditioning attention and acoustic targets."""
import inspect
from textwrap import dedent
from types import MethodType


def mask_conditioned_audio(targets, sample_bounds, code_lengths, stride):
    """Mask acoustic codes overlapping the conditioning crop and preserve stop targets."""
    for row, (start, end) in enumerate(sample_bounds):
        speech_end = int(code_lengths[row]) - 3
        first = min(int(start) // stride, speech_end)
        stop = min((int(end) + stride - 1) // stride, speech_end)
        targets[row, first:stop] = -1


def repair_forward(source, upstream_globals, filename):
    """Adapt the installed implementation while keeping its conditioning attention intact."""
    source = dedent(source)
    convert_bounds = "    if cond_idxs is not None:\n        # recompute cond idxs for mel lengths\n"
    mask_targets = (
        "    if cond_idxs is not None:\n"
        "        cond_start = cond_idxs[idx, 0]\n"
        "        cond_end = cond_idxs[idx, 1]\n"
        "        mel_targets[idx, cond_start:cond_end] = -1\n"
    )
    if source.count(convert_bounds) != 1 or source.count(mask_targets) != 1:
        raise RuntimeError("The installed Coqui GPT.forward changed. Review its masks before training.")
    source = source.replace(
        convert_bounds,
        "    sample_bounds = cond_idxs\n"
        "    if cond_idxs is not None:\n"
        "        cond_idxs = cond_idxs.clone()\n"
        "        # recompute cond idxs for mel lengths\n",
    ).replace(
        mask_targets,
        "    if sample_bounds is not None:\n"
        "        mask_conditioned_audio(mel_targets, sample_bounds, code_lengths, self.code_stride_len)\n",
    )
    namespace = {**upstream_globals, "mask_conditioned_audio": mask_conditioned_audio}
    exec(compile(source, filename, "exec"), namespace)
    return namespace["forward"]


def install_for_training(gpt):
    """Bind the corrected forward only to this training model's GPT instance."""
    original = type(gpt).forward
    repaired = repair_forward(inspect.getsource(original), original.__globals__, __file__)
    gpt.forward = MethodType(repaired, gpt)
