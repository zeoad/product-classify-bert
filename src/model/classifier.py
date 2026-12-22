from __future__ import annotations

import torch
from torch import nn
from transformers import AutoModel

from configuration.config import config


class BertTitleClassifier(nn.Module):
    """BERT encoder with configurable pooling, dropout, and linear classification head."""

    def __init__(
        self,
        num_classes: int | None = None,
        pretrained_path: str | None = None,
        freeze_bert: bool = False,
        dropout: float | None = None,
        pooling: str | None = None,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes or config.NUM_CLASSES
        self.pooling = pooling or config.POOLING
        if self.pooling not in {"cls", "mean"}:
            raise ValueError(f"Unsupported pooling mode: {self.pooling}")

        model_dir = pretrained_path or str(config.PRETRAINED_DIR)
        self.bert = AutoModel.from_pretrained(model_dir)
        hidden_size = self.bert.config.hidden_size

        self.dropout = nn.Dropout(config.DROPOUT if dropout is None else dropout)
        self.classifier = nn.Linear(hidden_size, self.num_classes)

        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state

        if self.pooling == "mean" and attention_mask is not None:
            mask_expanded = attention_mask.unsqueeze(-1).type_as(hidden_states)
            sum_embeddings = (hidden_states * mask_expanded).sum(dim=1)
            sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-9)
            pooled = sum_embeddings / sum_mask
        else:
            pooled = hidden_states[:, 0, :]

        logits = self.classifier(self.dropout(pooled))
        return logits
