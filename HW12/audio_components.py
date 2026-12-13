"""CPU-testable components for the original DLS Audio LLM assignment.

These components do not load pretrained models or claim training results.
"""
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence


class AudioAdapter(nn.Module):
    def __init__(self, whisper_dim, llm_dim, hidden_dim=2048,
                 num_layers=2, dropout=0.1, subsample_factor=1):
        super().__init__()
        if subsample_factor < 1 or num_layers < 1:
            raise ValueError("subsample_factor and num_layers must be positive")
        self.subsample_factor = subsample_factor
        self.input_proj = nn.Linear(whisper_dim * subsample_factor, hidden_dim)
        self.layers = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim),
                          nn.GELU(), nn.Dropout(dropout))
            for _ in range(num_layers - 1)
        ])
        self.output_proj = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, llm_dim))

    def forward(self, whisper_features):
        x = whisper_features
        if self.subsample_factor > 1:
            batch, length, dim = x.shape
            length -= length % self.subsample_factor
            x = x[:, :length].reshape(batch, length // self.subsample_factor,
                                      dim * self.subsample_factor)
        x = self.input_proj(x)
        for layer in self.layers:
            x = x + layer(x)
        return self.output_proj(x)


class AudioLLMComponents:
    @staticmethod
    def combine_attention_mask(input_ids, attention_mask, num_audio_tokens, audio_token_id):
        """Expand the mask at each placeholder, using the embedding insertion layout."""
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        audio_mask = attention_mask.new_ones((input_ids.shape[0], num_audio_tokens, 1))
        combined, _ = AudioLLMComponents.insert_audio_embeds(
            audio_mask, attention_mask.unsqueeze(-1), input_ids, None, audio_token_id)
        return combined.squeeze(-1)

    @staticmethod
    def insert_audio_embeds(audio_embeds, text_embeds, input_ids, labels, audio_token_id):
        """Replace placeholders, preserve text, mask audio/padding loss with -100."""
        if text_embeds.ndim != 3 or audio_embeds.ndim != 3:
            raise ValueError("Embeddings must have shape [batch, time, dimension]")
        if text_embeds.shape[::2] != audio_embeds.shape[::2]:
            raise ValueError("Audio and text batch/dimension must agree")
        if input_ids.shape != text_embeds.shape[:2]:
            raise ValueError("input_ids must match text batch/time")
        if labels is not None and labels.shape != input_ids.shape:
            raise ValueError("labels must match input_ids")
        sequences, targets = [], []
        for b in range(input_ids.shape[0]):
            parts, label_parts = [], []
            start = 0
            for pos in (input_ids[b] == audio_token_id).nonzero(as_tuple=False).flatten().tolist():
                parts.extend([text_embeds[b, start:pos], audio_embeds[b]])
                if labels is not None:
                    label_parts.extend([labels[b, start:pos],
                                        labels.new_full((audio_embeds.shape[1],), -100)])
                start = pos + 1
            parts.append(text_embeds[b, start:])
            sequences.append(torch.cat(parts, dim=0))
            if labels is not None:
                label_parts.append(labels[b, start:])
                targets.append(torch.cat(label_parts, dim=0))
        combined = pad_sequence(sequences, batch_first=True, padding_value=0)
        combined_labels = (pad_sequence(targets, batch_first=True, padding_value=-100)
                           if labels is not None else None)
        return combined, combined_labels
