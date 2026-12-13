"""Build the course architecture on meta tensors, then bind the mapped weights."""
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, WhisperFeatureExtractor
from transformers.models.whisper.modeling_whisper import WhisperEncoder

import local_runtime
from audio_model import AudioLLM, ModelConfig
from mmlu_protocol import QWEN_REVISION, WHISPER_REVISION


def create_on_meta(config, whisper_config, llm_config, tokenizer):
    with torch.device("meta"):
        encoder = WhisperEncoder(whisper_config)
        llm = AutoModelForCausalLM.from_config(llm_config)
        model = AudioLLM(config, whisper_encoder=encoder, llm=llm, tokenizer=tokenizer)
    # Qwen2's rotary frequencies are non-persistent: the state dict cannot fill them.
    rotary = model.llm.model.rotary_emb
    if any(buffer.is_meta for buffer in rotary.buffers()):
        model.llm.model.rotary_emb = type(rotary)(llm_config, device=torch.device("cpu"))
    remaining = [name for name, value in model.named_buffers() if value.is_meta]
    if remaining:
        raise RuntimeError(f"Unexpected uninitialized buffers: {remaining}")
    return model


def load_mapped_model(model, checkpoint_path):
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True, assign=True)
    if any(param.is_meta for param in model.parameters()):
        raise RuntimeError("Checkpoint left parameters uninitialized")
    return model.eval()


def course_architecture():
    config = ModelConfig(
        whisper_model="openai/whisper-medium",
        llm_model="Qwen/Qwen2.5-1.5B-Instruct",
        whisper_revision=WHISPER_REVISION,
        llm_revision=QWEN_REVISION,
        adapter_hidden_dim=1536,
    )
    cache = local_runtime.local_path("models", "dls-speech-audiollm-course-configs")
    whisper_options = dict(revision=config.whisper_revision, cache_dir=cache)
    qwen_options = dict(revision=config.llm_revision, cache_dir=cache)
    whisper_config = AutoConfig.from_pretrained(config.whisper_model, **whisper_options)
    llm_config = AutoConfig.from_pretrained(config.llm_model, **qwen_options)
    tokenizer = AutoTokenizer.from_pretrained(config.llm_model, **qwen_options)
    model = create_on_meta(config, whisper_config, llm_config, tokenizer)
    extractor = WhisperFeatureExtractor.from_pretrained(config.whisper_model, **whisper_options)
    return model, extractor
