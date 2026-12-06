"""Recompute the saved epoch-2 EER from the small notebook handoff."""
import csv
from math import isfinite
from pathlib import Path

from build_lcnn_notebook import (METRICS_SOURCE, PROTOCOL_HASHES, SPLITS, TARGET_EER,
                                 digest, read_json, verify_identity)


def rank_eer(genuine, spoof):
    """Stable threshold sweep with the ASVspoof 2019 tie convention."""
    ranked = sorted([(value, True) for value in genuine] + [(value, False) for value in spoof],
                    key=lambda item: item[0])
    rejected = 0
    accepted = len(spoof)
    best_gap, result = 1.0, (0.5, ranked[0][0] - .001)
    for threshold, authentic in ranked:
        rejected += authentic
        accepted -= not authentic
        frr, far = rejected / len(genuine), accepted / len(spoof)
        gap = abs(frr - far)
        if gap < best_gap:
            best_gap, result = gap, ((frr + far) / 2, threshold)
    return result


def verify_handoff(root):
    root = Path(root)
    reports = {}
    for split, expected in SPLITS.items():
        report = read_json(root / f"lcnn-epoch-02-{split}-verified.json")
        verify_identity(report, "checkpoint_epoch", "checkpoint_sha256")
        if (report["split"] != split or report["complete"] is not True
                or report["protocol_sha256"] != PROTOCOL_HASHES[split]
                or report["metrics_source"] != METRICS_SOURCE):
            raise ValueError(f"{split}: official verification receipt differs from the selected protocol")
        seen = set()
        values = {}
        for label in ("bonafide", "spoof"):
            path = root / "scores" / split / f"{label}.csv"
            if digest(path) != report["score_csv_sha256"][label]:
                raise ValueError(f"{split}: {label} scores SHA-256 mismatch")
            scores = []
            with path.open(encoding="utf-8", newline="") as stream:
                rows = csv.reader(stream)
                if next(rows) != ["clip_id", "score"]:
                    raise ValueError(f"{split}: invalid score CSV header")
                for clip, value in rows:
                    score = float(value)
                    if not clip or clip in seen or not isfinite(score):
                        raise ValueError(f"{split}: invalid or repeated score for {clip}")
                    scores.append(score)
                    seen.add(clip)
            values[label] = scores
        metrics = report["metrics"]
        if (len(seen) != expected or metrics["examples"] != expected or report["expected_examples"] != expected
                or {label: len(rows) for label, rows in values.items()} != metrics["class_counts"]):
            raise ValueError(f"{split}: full score coverage is required")
        eer, threshold = rank_eer(values["bonafide"], values["spoof"])
        if (eer, threshold) != (metrics["eer"], metrics["threshold"]):
            raise ValueError(f"{split}: recomputed EER differs from the official local result")
        if split == "eval" and report["rubric"] != {"eer_at_most": TARGET_EER, "met": eer <= TARGET_EER}:
            raise ValueError("The eval rubric result differs from the recomputed EER")
        reports[split] = report
    return reports["dev"], reports["eval"], dict(SPLITS)


if __name__ == "__main__":
    from build_lcnn_notebook import split_text

    dev, evaluation, counts = verify_handoff(Path(__file__).resolve().parent)
    print(split_text("dev", dev, counts) + split_text("eval", evaluation, counts), end="")
