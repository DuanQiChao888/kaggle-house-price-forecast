"""Original feature-shared attention model, kept for controlled comparisons."""
import math

import torch
from torch import nn


class FeatureAttentionNet(nn.Module):
    def __init__(self, num_features, hidden_dim=128):
        super().__init__()
        self.feature_embed = nn.Linear(1, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.query = nn.Parameter(torch.randn(hidden_dim))
        self.norm = nn.LayerNorm(hidden_dim)
        self.output = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, X):
        # X: (batch_size, num_features)
        tokens = self.feature_embed(X.unsqueeze(-1))  # (batch_size, num_features, hidden_dim)
        K = self.key(tokens)  # (batch_size, num_features, hidden_dim)
        V = self.value(tokens)  # (batch_size, num_features, hidden_dim)
        q = self.query.unsqueeze(0).unsqueeze(1)  # (1, 1, hidden_dim)
        scores = torch.matmul(q, K.transpose(1, 2)) / math.sqrt(K.shape[-1])
        attn = torch.softmax(scores, dim=-1)  # (batch_size, 1, num_features)
        weighted = torch.matmul(attn, V).squeeze(1)  # (batch_size, hidden_dim)
        weighted = self.norm(weighted)
        return self.output(weighted)

    def get_feature_importance(self, X):
        tokens = self.feature_embed(X.unsqueeze(-1))
        K = self.key(tokens)
        q = self.query.unsqueeze(0).unsqueeze(1)
        scores = torch.matmul(q, K.transpose(1, 2)) / math.sqrt(K.shape[-1])
        return torch.softmax(scores, dim=-1).squeeze(1)
