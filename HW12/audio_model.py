"""DLS Whisper → adapter → causal LLM integration, with position-aligned masks."""
import local_runtime
from dataclasses import dataclass
from contextlib import nullcontext
import torch
from torch import nn
from transformers import WhisperModel, AutoModelForCausalLM, AutoTokenizer
from answer_token_loss import answer_token_loss
from audio_components import AudioAdapter, AudioLLMComponents
from audio_data import AUDIO_TOKEN, SYSTEM_MESSAGE, create_prompt


@dataclass
class ModelConfig:
    whisper_model: str = 'openai/whisper-small'
    llm_model: str = 'Qwen/Qwen3-0.6B'
    adapter_hidden_dim: int = 1024
    adapter_num_layers: int = 2
    adapter_dropout: float = .1
    subsample_factor: int = 4
    freeze_whisper: bool = True
    freeze_llm: bool = True
    whisper_revision: str | None = None
    llm_revision: str | None = None


class AudioLLM(nn.Module):
    insert_audio_embeds = staticmethod(AudioLLMComponents.insert_audio_embeds)

    def __init__(self, config, *, whisper_encoder=None, llm=None, tokenizer=None):
        super().__init__()
        self.model_config = config
        self.whisper_encoder = whisper_encoder if whisper_encoder is not None else WhisperModel.from_pretrained(
            config.whisper_model, revision=config.whisper_revision,
            cache_dir=local_runtime.local_path('models', 'dls-speech-audiollm-whisper')).encoder
        self.llm = llm if llm is not None else AutoModelForCausalLM.from_pretrained(
            config.llm_model, revision=config.llm_revision,
            cache_dir=local_runtime.local_path('models', 'dls-speech-audiollm-llm'))
        self.tokenizer = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(
            config.llm_model, revision=config.llm_revision,
            cache_dir=local_runtime.local_path('models', 'dls-speech-audiollm-llm'))
        self.tokenizer.add_special_tokens({'additional_special_tokens': [AUDIO_TOKEN]})
        self.audio_token_id = self.tokenizer.convert_tokens_to_ids(AUDIO_TOKEN)
        if self.tokenizer.encode(AUDIO_TOKEN, add_special_tokens=False) != [self.audio_token_id]:
            raise ValueError('Audio placeholder must be one token')
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # Preserve the pretrained padded vocabulary size when the new token fits.
        if len(self.tokenizer) > self.llm.get_input_embeddings().num_embeddings:
            self.llm.resize_token_embeddings(len(self.tokenizer))
        self.audio_adapter = AudioAdapter(
            whisper_dim=self.whisper_encoder.config.d_model,
            llm_dim=self.llm.config.hidden_size, hidden_dim=config.adapter_hidden_dim,
            num_layers=config.adapter_num_layers, dropout=config.adapter_dropout,
            subsample_factor=config.subsample_factor)
        if config.freeze_whisper:
            self.whisper_encoder.requires_grad_(False)
        if config.freeze_llm:
            self.llm.requires_grad_(False)
        self.config = self.llm.config
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if self.model_config.freeze_whisper:
            self.whisper_encoder.eval()
        if self.model_config.freeze_llm:
            self.llm.eval()
        return self

    def get_device(self):
        return next(self.llm.parameters()).device

    def get_dtype(self):
        return next(self.llm.parameters()).dtype

    def whisper_features(self, audio_values):
        encoder_parameter = next(self.whisper_encoder.parameters())
        audio_values = audio_values.to(device=encoder_parameter.device, dtype=encoder_parameter.dtype)
        context = torch.no_grad() if self.model_config.freeze_whisper else nullcontext()
        with context:
            return self.whisper_encoder(audio_values).last_hidden_state

    def adapt_whisper_features(self, features):
        adapter_parameter = next(self.audio_adapter.parameters())
        return self.audio_adapter(features.to(device=adapter_parameter.device, dtype=adapter_parameter.dtype))

    def encode_audio(self, audio_values):
        return self.adapt_whisper_features(self.whisper_features(audio_values))

    def forward(self, audio_values, input_ids, attention_mask=None, labels=None, *,
                last_token_only=False, answer_tokens_only=False, cached_whisper_features=None):
        if last_token_only and labels is not None:
            raise ValueError("Last-token projection is only supported without labels")
        if answer_tokens_only and (labels is None or last_token_only):
            raise ValueError("Answer-token projection requires training labels")
        device = self.get_device()
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device) if attention_mask is not None else None
        labels = labels.to(device) if labels is not None else None
        if cached_whisper_features is None:
            audio = self.encode_audio(audio_values)
        else:
            if (audio_values is not None or not answer_tokens_only
                    or not self.model_config.freeze_whisper or self.whisper_encoder.training
                    or cached_whisper_features.requires_grad):
                raise ValueError("Cached features require frozen Whisper in eval and answer-only training")
            audio = self.adapt_whisper_features(cached_whisper_features)
        audio = audio.to(device=device, dtype=self.get_dtype())
        text = self.llm.get_input_embeddings()(input_ids)
        combined, combined_labels = self.insert_audio_embeds(audio, text, input_ids, labels, self.audio_token_id)
        combined_attention = AudioLLMComponents.combine_attention_mask(
            input_ids, attention_mask, audio.shape[1], self.audio_token_id)
        if answer_tokens_only:
            return answer_token_loss(self.llm, combined, combined_attention, combined_labels)
        projection = {"logits_to_keep": 1} if last_token_only else {}
        return self.llm(inputs_embeds=combined, attention_mask=combined_attention,
                        labels=combined_labels, return_dict=True, **projection)


@torch.inference_mode()
def generate(model, audio_values, user_prompt='', system_prompt=SYSTEM_MESSAGE,
             max_new_tokens=128, **generation_kwargs):
    if audio_values.shape[0] != 1:
        raise ValueError('This helper accepts one recording at a time')
    model.eval()
    if AUDIO_TOKEN not in user_prompt:
        user_prompt = AUDIO_TOKEN + user_prompt
    if user_prompt.count(AUDIO_TOKEN) != 1:
        raise ValueError('Exactly one audio placeholder is expected')
    prompt = create_prompt(model.tokenizer, user_prompt, system_prompt)
    encoded = model.tokenizer(prompt, add_special_tokens=False, return_tensors='pt')
    ids = encoded.input_ids.to(model.get_device())
    audio = model.encode_audio(audio_values).to(device=model.get_device(), dtype=model.get_dtype())
    text = model.llm.get_input_embeddings()(ids)
    combined, _ = model.insert_audio_embeds(audio, text, ids, None, model.audio_token_id)
    attention = AudioLLMComponents.combine_attention_mask(
        ids, encoded.attention_mask.to(ids.device), audio.shape[1], model.audio_token_id)
    options = {'max_new_tokens': max_new_tokens, 'do_sample': False,
               'pad_token_id': model.tokenizer.pad_token_id,
               'eos_token_id': model.tokenizer.eos_token_id, **generation_kwargs}
    tokens = model.llm.generate(inputs_embeds=combined, attention_mask=attention, **options)
    return model.tokenizer.decode(tokens[0], skip_special_tokens=True)


@torch.inference_mode()
def score_multiple_choice(model, audio_values, *, last_token_only=False):
    """Score A–D from the logits immediately after the assistant's Answer: prefix."""
    model.eval()
    question = AUDIO_TOKEN + "Listen to the multiple-choice question. Choose A, B, C, or D."
    prompt = create_prompt(model.tokenizer, question) + "Answer:"
    encoded = model.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
    choice_tokens = []
    for letter in "ABCD":
        ids = model.tokenizer.encode(f" {letter}", add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"The tokenizer does not encode choice {letter} as one token")
        choice_tokens.append(ids[0])
    output = model(audio_values, encoded.input_ids, encoded.attention_mask,
                   last_token_only=last_token_only)
    probabilities = output.logits[0, -1].float().log_softmax(dim=-1)[choice_tokens].exp()
    return dict(zip("ABCD", probabilities.tolist(), strict=True))
