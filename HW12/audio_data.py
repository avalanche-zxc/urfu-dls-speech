"""Audio loading, answer-only labels and batch collation for DLS Audio LLM."""
import local_runtime  # cache configuration precedes external imports
import json
import math
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from torch.nn.utils.rnn import pad_sequence

AUDIO_TOKEN = '<|audio_token|>'
SYSTEM_MESSAGE = 'You are a helpful assistant. Keep your responses concise — maximum 50 words or 2–3 sentences.'


def load_waveform(path):
    """Read mono audio at 16 kHz, rejecting invalid or >30-second examples."""
    waveform, rate = sf.read(path, dtype='float32', always_2d=True)
    if not waveform.size or not np.isfinite(waveform).all():
        raise ValueError('Audio must contain finite samples')
    if len(waveform) / rate > 30:
        raise ValueError('The assignment uses recordings no longer than 30 seconds')
    waveform = waveform.mean(axis=1)
    if rate != 16000:
        divisor = math.gcd(rate, 16000)
        waveform = resample_poly(waveform, 16000 // divisor, rate // divisor)
    return np.asarray(waveform, dtype=np.float32)


def get_audio_values(audio_path, feature_extractor):
    """Return [1, mel_bins, frames], including Whisper's 30-second padding."""
    waveform = load_waveform(audio_path)
    return feature_extractor(waveform, sampling_rate=16000,
                             return_tensors='pt').input_features


def create_prompt(tokenizer, instruction, system_message=SYSTEM_MESSAGE):
    # Qwen3: keep training and inference on the same non-thinking chat prefix.
    return tokenizer.apply_chat_template(
        [{'role': 'system', 'content': system_message},
         {'role': 'user', 'content': instruction}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)


class AudioInstructDataset(torch.utils.data.Dataset):
    def __init__(self, json_path, tokenizer, feature_extractor, max_length=512,
                 is_generation_set=False, num_samples=None):
        self.json_path = Path(json_path)
        self.data = json.loads(self.json_path.read_text(encoding='utf-8'))
        if num_samples is not None:
            self.data = self.data[:num_samples]
        if not tokenizer.is_fast:
            raise ValueError('A fast tokenizer is required for answer span offsets')
        if tokenizer.eos_token is None:
            raise ValueError('The tokenizer must define an EOS token')
        self.tokenizer = tokenizer
        self.feature_extractor = feature_extractor
        self.max_length = max_length
        self.is_generation_set = is_generation_set
        self.audio_token_id = tokenizer.convert_tokens_to_ids(AUDIO_TOKEN)
        if tokenizer.encode(AUDIO_TOKEN, add_special_tokens=False) != [self.audio_token_id]:
            raise ValueError('Register AUDIO_TOKEN as a single special token first')

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        path = local_runtime.resolve_audio_path(sample['audio_path'], self.json_path.parent)
        audio_values = get_audio_values(path, self.feature_extractor).squeeze(0)
        if AUDIO_TOKEN in sample['question']:
            raise ValueError('Question must not contain an additional audio placeholder')
        instruction = f"{AUDIO_TOKEN}Based on the given audio, answer the question: {sample['question']}"
        prompt = create_prompt(self.tokenizer, instruction)
        if self.is_generation_set:
            text = prompt
        else:
            answer = sample['answer'].strip()
            if not answer:
                raise ValueError('Training answer must not be empty')
            text = prompt + answer + self.tokenizer.eos_token
        encoded = self.tokenizer(text, add_special_tokens=False, max_length=self.max_length,
                                 truncation=True, return_offsets_mapping=True,
                                 return_tensors='pt')
        ids = encoded.input_ids.squeeze(0)
        attention = encoded.attention_mask.squeeze(0)
        if int((ids == self.audio_token_id).sum()) != 1:
            raise ValueError('Exactly one audio placeholder must survive tokenization')
        labels = None
        if not self.is_generation_set:
            offsets = encoded.offset_mapping.squeeze(0)
            # A token crossing the answer boundary is ignored, rather than teaching
            # any part of the system/user instruction as an answer.
            supervised = (offsets[:, 0] >= len(prompt)) & (offsets[:, 1] > len(prompt))
            labels = ids.clone()
            labels[~supervised | ~attention.bool() | (ids == self.audio_token_id)] = -100
            if not ((labels != -100) & (ids != self.tokenizer.eos_token_id)).any():
                raise ValueError('Truncation left no answer content to learn from')
        return {'audio_values': audio_values, 'input_ids': ids,
                'attention_mask': attention, 'labels': labels}


class AudioDataCollator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        label_modes = {item['labels'] is None for item in features}
        if len(label_modes) != 1:
            raise ValueError('Do not mix training and generation examples in one batch')
        return {
            'audio_values': torch.stack([item['audio_values'] for item in features]),
            'input_ids': pad_sequence([item['input_ids'] for item in features],
                                      batch_first=True, padding_value=self.pad_token_id),
            'attention_mask': pad_sequence([item['attention_mask'] for item in features],
                                           batch_first=True, padding_value=0),
            'labels': None if features[0]['labels'] is None else pad_sequence(
                [item['labels'] for item in features], batch_first=True, padding_value=-100),
        }
