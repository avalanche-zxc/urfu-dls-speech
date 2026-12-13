"""Download tokenizer/config files only, pinned to the resolved public revision."""
import local_runtime
from pathlib import Path
import json
import hashlib
from datetime import datetime
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoTokenizer, WhisperFeatureExtractor

here = Path(__file__).resolve().parent
model_id = 'Qwen/Qwen3-0.6B'
metadata = here / 'tokenizer-source.json'
previous = json.loads(metadata.read_text()) if metadata.exists() else None
revision = previous['revision'] if previous else HfApi().model_info(model_id).sha
cache = local_runtime.local_path('models', 'dls-speech-audiollm-tokenizer')
folder = snapshot_download(repo_id=model_id, revision=revision, cache_dir=cache,
                           allow_patterns=['config.json', 'tokenizer.json', 'tokenizer_config.json',
                                           'special_tokens_map.json', 'vocab.json', 'merges.txt'])
tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
tokenizer.add_special_tokens({'additional_special_tokens': ['<|audio_token|>']})
assert tokenizer.encode('<|audio_token|>', add_special_tokens=False) == [tokenizer.convert_tokens_to_ids('<|audio_token|>')]
files = [{'name': path.name, 'bytes': path.stat().st_size,
          'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
         for path in Path(folder).iterdir() if path.is_file()]
report = {'checked_at': datetime.now().astimezone().isoformat(), 'model_id': model_id,
          'revision': revision, 'cache': '${URFU_LOCAL_ROOT}/models/ai/dls-speech-audiollm-tokenizer',
          'snapshot_relative': Path(folder).relative_to(cache).as_posix(), 'files': files,
          'model_weights_downloaded': False, 'vocab_with_audio_token': len(tokenizer)}
whisper_id = 'openai/whisper-small'
whisper_revision = (previous['whisper_features']['revision'] if previous and 'whisper_features' in previous
                    else HfApi().model_info(whisper_id).sha)
whisper_cache = local_runtime.local_path('models', 'dls-speech-audiollm-features')
whisper_folder = snapshot_download(repo_id=whisper_id, revision=whisper_revision,
                                   cache_dir=whisper_cache,
                                   allow_patterns=['preprocessor_config.json', 'config.json'])
WhisperFeatureExtractor.from_pretrained(whisper_folder, local_files_only=True)
report['whisper_features'] = {
    'model_id': whisper_id, 'revision': whisper_revision,
    'cache': '${URFU_LOCAL_ROOT}/models/ai/dls-speech-audiollm-features',
    'snapshot_relative': Path(whisper_folder).relative_to(whisper_cache).as_posix(),
    'model_weights_downloaded': False,
    'files': [{'name': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
              for path in Path(whisper_folder).iterdir() if path.is_file()]}
metadata.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(report, ensure_ascii=False))
