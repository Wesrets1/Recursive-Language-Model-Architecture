"""Twin-model: shared Llama body with coarse and fine heads.

V3 Phase 5: one transformer body, two embedding/output head pairs.
A learned level embedding (coarse/fine) is added to the hidden states
so the body knows which tokenizer it's working with.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import LlamaConfig, LlamaModel, LlamaPreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from .config import COARSE_VOCAB_SIZE, FINE_VOCAB_SIZE, make_config


class TwinLlamaModel(LlamaPreTrainedModel):
    """Shared body with dual heads."""

    def __init__(self, config: LlamaConfig):
        # Use fine vocab for the base config; we'll swap embeddings per level
        super().__init__(config)
        self.config = config

        # Shared transformer body (no embeddings, no output head)
        self.body = LlamaModel(config)

        # Level embeddings: added to hidden states to signal coarse vs fine
        self.level_embeddings = nn.Embedding(2, config.hidden_size)  # 0=fine, 1=coarse

        # Separate input embeddings per level
        self.fine_embed = nn.Embedding(FINE_VOCAB_SIZE, config.hidden_size)
        self.coarse_embed = nn.Embedding(COARSE_VOCAB_SIZE, config.hidden_size)

        # Separate output heads (tied to respective input embeddings)
        self.fine_head = nn.Linear(config.hidden_size, FINE_VOCAB_SIZE, bias=False)
        self.coarse_head = nn.Linear(config.hidden_size, COARSE_VOCAB_SIZE, bias=False)

        # Tie weights
        self.fine_head.weight = self.fine_embed.weight
        self.coarse_head.weight = self.coarse_embed.weight

        # Initialize
        self.post_init()

    def forward(
        self,
        input_ids: torch.LongTensor,
        level: int,  # 0 = fine, 1 = coarse
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values=None,
        use_cache: bool | None = None,
        labels: torch.LongTensor | None = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        # Select embeddings and head for this level
        if level == 0:
            embed = self.fine_embed
            head = self.fine_head
        else:
            embed = self.coarse_embed
            head = self.coarse_head

        # Input embeddings + level signal
        hidden_states = embed(input_ids)
        hidden_states = hidden_states + self.level_embeddings.weight[level]

        # Shared body
        outputs = self.body(
            inputs_embeds=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state

        # Output head
        logits = head(hidden_states)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def prepare_inputs_for_generation(self, input_ids, level, **kwargs):
        return {"input_ids": input_ids, "level": level, **kwargs}


def build_twin_model(
    n_layer: int = 6,
    n_head: int = 4,
    n_embd: int = 256,
    block_size: int = 128,
    **kwargs,
) -> TwinLlamaModel:
    """Build a twin model with shared body."""
    # Base config uses fine vocab (arbitrary; body doesn't use it directly)
    config = make_config(
        vocab_size=FINE_VOCAB_SIZE,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        block_size=block_size,
        **kwargs,
    )
    return TwinLlamaModel(config)


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
