"""Verify the complete HW06 aggregates without the recorded audio or weights."""
import json
from pathlib import Path

from asr_evidence import load_medical_run, load_own_beam_run


CHECKPOINT_SHA256 = "7c3cc73d77105db56fd84549c6c82713dd6d4bfffc98f966160373b820c30a2f"


def verify_handoff(files):
    files = Path(files)
    progress = json.loads((files / "train-progress.json").read_text(encoding="utf-8"))
    if (progress["stage"] != "training_and_test_complete"
            or progress["test_evaluation"]["checkpoint_sha256"] != CHECKPOINT_SHA256):
        raise ValueError("The greedy report does not refer to the verified own checkpoint")
    own = load_own_beam_run(files, recorded_checkpoint_sha256=CHECKPOINT_SHA256)
    if own is None:
        raise ValueError("The complete own model evaluation is missing")
    greedy = json.loads((files / "own-conformer-test.json").read_text(encoding="utf-8"))
    if any(greedy[key] != value for key, value in own["test"]["greedy"].items()):
        raise ValueError("Greedy results differ across the two own-model reports")
    medical, complete = load_medical_run(files / "medical-runs/nvidia-full-spoken")
    if not complete:
        raise ValueError("The complete NVIDIA evaluation is missing")
    return own, medical


if __name__ == "__main__":
    own, nvidia = verify_handoff(Path(__file__).resolve().parent)
    print(f"Own test-clean: greedy {own['test']['greedy']['wer']:.2%}, beam {own['test']['beam']['wer']:.2%} WER")
    print(f"NVIDIA: {nvidia['utterances_complete']} verified records")
    for method in ("ngram", "rnn"):
        med = nvidia["totals"][f"medical_all/{method}/standard"]["wer"]
        test = nvidia["totals"][f"test_all/{method}/standard"]["wer"]
        print(f"{method}: medical {med:.2%}, test-clean {test:.2%} WER")
