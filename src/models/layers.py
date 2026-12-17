import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()

        self.weight = nn.Parameter(
            torch.randn(vocab_size, d_model) * 0.02
        )

    def forward(self, token_ids):
        return self.weight[token_ids]