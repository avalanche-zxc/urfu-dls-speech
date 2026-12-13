"""Generate grounded Audio LLM examples from the verified LibriSpeech audio/transcript pairs."""
import argparse
import json
from pathlib import Path
import re

import local_runtime
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class QADataGeneratorHF:
    def __init__(self, repo, revision, cache):
        self.tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision, cache_dir=cache)
        self.model = AutoModelForCausalLM.from_pretrained(
            repo, revision=revision, cache_dir=cache, dtype=torch.bfloat16,
            use_safetensors=True, low_cpu_mem_usage=True,
        ).eval()

    @torch.inference_mode()
    def generate(self, prompt):
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        inputs = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)
        result = self.model.generate(**inputs, max_new_tokens=48, do_sample=False,
                                     pad_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(result[0, inputs.input_ids.shape[1]:],
                                     skip_special_tokens=True).strip().strip('"')

    def pair(self, transcript):
        context = json.dumps(transcript.capitalize(), ensure_ascii=False)
        question = self.generate(
            "Write a reading comprehension question about a concrete fact in the passage. "
            "Ask about an action, a person, a place, or an object named in the passage. "
            "The answer must occur verbatim. Output one question only.\n"
            "Avoid adding names, actions or objects that are missing from the passage.\n"
            f"Passage: {context}"
        )
        if "\n" in question or not question.endswith("?") or len(question.split()) < 4:
            return None
        if re.search(r"\b(example|passage|transcript|question|text)\b", question.lower()):
            return None
        answer = self.generate(
            f"Transcript: {context}\nQuestion: {question}\nAnswer with only a short phrase "
            "copied word for word from the transcript. Do not explain. If no answer exists, return UNKNOWN."
        )
        tokens = lambda s: re.findall(r"[a-z0-9']+", s.lower())
        if not answer or answer.upper() == "UNKNOWN" or "\n" in answer:
            return None
        source_terms = set(tokens(transcript))
        question_terms = set(tokens(question))
        if len(source_terms & question_terms - {"the", "a", "an", "does", "did", "he", "his", "it", "to", "in", "of"}) < 2:
            return None
        answer_terms = tokens(answer)
        if not answer_terms or f" {' '.join(answer_terms)} " in f" {' '.join(tokens(question))} ":
            return None
        span = " ".join(answer_terms)
        if not span or f" {span} " not in f" {' '.join(tokens(transcript))} ":
            return None
        return question, answer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--output", default="generated-qa.json")
    parser.add_argument("--exclude", type=Path)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("count must be positive")
    torch.set_num_threads(2)
    here = Path(__file__).resolve().parent
    cache = local_runtime.local_path("models", "dls-speech-audiollm-tokenizer")
    repo, revision = "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"
    if Path(args.output).name != args.output or not args.output.endswith(".json"):
        parser.error("--output must be a JSON filename")
    out = here / args.output
    rows = json.loads(out.read_text(encoding="utf-8")) if out.exists() else []
    if len(rows) >= args.count:
        return
    generator = QADataGeneratorHF(repo, revision, cache)
    root = local_runtime.local_path("datasets", "dls-speech-xtts")
    used = {row["audio_path"] for row in rows}
    if args.exclude:
        used.update(row["audio_path"] for row in json.loads(args.exclude.read_text(encoding="utf-8")))
    if args.manifest:
        entries = json.loads(args.manifest.read_text(encoding="utf-8"))
        records = [(row["audio_path"], row["transcript"]) for row in entries]
    else:
        records = []
        for line in (root/"metadata_full.csv").read_text(encoding="utf-8").splitlines():
            fields = line.split("|")
            if len(fields) >= 2:
                clip, transcript = fields[:2]
                path = root/"wavs"/f"{clip}.wav"
                ref = "${URFU_LOCAL_ROOT}/" + path.relative_to(local_runtime.LOCAL_ROOT).as_posix()
                records.append((ref, transcript))
    for ref, transcript in records:
        path = local_runtime.resolve_audio_path(ref, here)
        if ref in used or len(transcript.split()) < 12 or not path.is_file():
            continue
        result = generator.pair(transcript)
        if result is None:
            continue
        question, answer = result
        rows.append(dict(audio_path=ref, transcript=transcript, question=question, answer=answer,
                         generator=dict(model=repo, revision=revision)))
        used.add(ref)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        tmp.replace(out)
        print(f"{len(rows)}/{args.count}: {question} {answer}", flush=True)
        if len(rows) == args.count:
            return
    raise RuntimeError(f"Only {len(rows)} of {args.count} examples passed structural validation")


if __name__ == "__main__":
    main()


