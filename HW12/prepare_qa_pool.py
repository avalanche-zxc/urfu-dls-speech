"""Prepare a broader, traceable LibriSpeech candidate pool for Audio LLM QA."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import random
import sys

import local_runtime

HERE = Path(__file__).resolve().parent
SUBJECT = HERE.parents[1]
external_runtime = local_runtime.local_path("environments", "dls-speech-asr")
if external_runtime.is_dir():
    sys.path.append(str(external_runtime))

import pyarrow.parquet as pq
import soundfile as sf


def restore_reviewed_wavs(shards):
    from scipy.signal import resample_poly

    provenance = json.loads((HERE / "reviewed-audio-sha256.json").read_bytes())
    pending = {
        Path(name).stem: (local_runtime.resolve_audio_path(name, HERE), digest)
        for name, digest in provenance.items() if name.endswith(".wav")
    }
    expected_shards = json.loads((HERE / "qa-pool-source.json").read_bytes())["shards"]
    for shard in shards:
        with shard.open("rb") as stream:
            expected = expected_shards[shard.name]
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"LibriSpeech shard hash mismatch: {shard}")
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=32, columns=["id"]):
            for clip_id in batch.column(0).to_pylist():
                if clip_id not in pending:
                    continue
                target, digest = pending.pop(clip_id)
                row, = pq.read_table(shard, filters=[("id", "=", clip_id)], columns=["audio"]).to_pylist()
                wave, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
                converted = resample_poly(wave, 441, 320) if rate == 16000 else wave
                buffer = io.BytesIO()
                sf.write(buffer, converted, 22050, format="WAV", subtype="PCM_16")
                raw = buffer.getvalue()
                if hashlib.sha256(raw).hexdigest() != digest:
                    raise ValueError(f"The restored WAV differs from the training input: {clip_id}")
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                        raise ValueError(f"Existing external WAV differs: {target}")
                else:
                    with target.open("xb") as stream:
                        stream.write(raw)
            if not pending:
                return
    raise ValueError(f"Reviewed clips missing from LibriSpeech: {sorted(pending)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restore-reviewed-wavs", action="store_true", help="Restore the accepted XTTS-source clips in packaged HW12")
    args = parser.parse_args()
    local = local_runtime.local_path("datasets", "dls-speech-asr")/"train100"
    legacy = SUBJECT/".codex/materials/DLS Speech/ASR/data/train100"
    shards = sorted((local if local.is_dir() else legacy).glob("*.parquet"))
    if len(shards) != 14:
        raise ValueError("Expected the complete fourteen-shard train-clean-100 source")
    if args.restore_reviewed_wavs:
        restore_reviewed_wavs(shards)
        return
    root = local_runtime.local_path("datasets", "dls-speech-audiollm-qa")
    root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(54)
    examples = []
    seen = set()
    source_hashes = {}
    for shard in shards:
        found = []
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=32, columns=["audio","text"]):
            for record in batch.to_pylist():
                audio = record["audio"]["bytes"]
                transcript = record["text"].strip()
                if audio is None or not 12 <= len(transcript.split()) <= 30:
                    continue
                info = sf.info(io.BytesIO(audio))
                if info.samplerate != 16000 or not 3 <= info.duration <= 12:
                    continue
                found.append((audio, transcript))
            if len(found) >= 30:
                break
        if len(found) < 8:
            raise ValueError(f"Insufficient usable entries in {shard.name}")
        rng.shuffle(found)
        with shard.open("rb") as stream:
            source_hashes[shard.name] = hashlib.file_digest(stream, "sha256").hexdigest()
        added = 0
        for audio, transcript in found:
            digest = hashlib.sha256(audio).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            path = root/f"{digest[:24]}.flac"
            if not path.exists():
                path.write_bytes(audio)
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(path)
            examples.append(dict(
                audio_path="${URFU_LOCAL_ROOT}/"+path.relative_to(local_runtime.LOCAL_ROOT).as_posix(),
                transcript=transcript, audio_sha256=digest, shard=shard.name,
            ))
            added += 1
            if added == 8:
                break
        if added != 8:
            raise ValueError(shard.name)
    rng.shuffle(examples)
    (root/"manifest.json").write_text(json.dumps(examples,indent=2)+"\n",encoding="utf-8")
    (HERE/"qa-pool-source.json").write_text(json.dumps(
        dict(dataset="OpenSLR LibriSpeech train-clean-100", shards=source_hashes, examples=len(examples)),
        indent=2)+"\n",encoding="utf-8")
    print(f"Prepared {len(examples)} candidates from {len(shards)} shards",flush=True)


if __name__ == "__main__":
    main()

