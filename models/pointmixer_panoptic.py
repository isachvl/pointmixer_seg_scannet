from __future__ import annotations

import torch
import torch.nn as nn


def knn_indices(xyz: torch.Tensor, k: int) -> torch.Tensor:
    d = torch.cdist(xyz, xyz)
    _, idx = torch.topk(d, k=k, dim=-1, largest=False)
    return idx


def index_points(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    b, n, c = x.shape
    idx_exp = idx.unsqueeze(-1).expand(-1, -1, -1, c)
    x_exp = x.unsqueeze(1).expand(-1, n, -1, -1)
    return torch.gather(x_exp, 2, idx_exp)


class TokenMixer(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim + 3, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, dim),
            nn.Sigmoid(),
        )
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, xyz: torch.Tensor, x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        xn = index_points(x, idx)
        xyzn = index_points(xyz, idx)
        rel = xyzn - xyz.unsqueeze(2)

        neigh = torch.mean(xn, dim=2)
        rel_mean = torch.mean(rel, dim=2)

        g = self.gate(torch.cat([neigh, rel_mean], dim=-1))
        out = x + g * (neigh - x)
        out = self.proj(out)
        return self.norm(out)


class ChannelMixer(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, dim),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.net(x) + x)


class MixerBlock(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float) -> None:
        super().__init__()
        self.token = TokenMixer(dim)
        self.channel = ChannelMixer(dim, mlp_ratio)

    def forward(self, xyz: torch.Tensor, x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        x = self.token(xyz, x, idx)
        x = self.channel(x)
        return x


class Model(nn.Module):
    def __init__(
        self,
        num_classes: int,
        in_channels: int = 3,
        dim: int = 128,
        depth: int = 6,
        k: int = 16,
        mlp_ratio: float = 2.0,
        embedding_dim: int = 16,
    ) -> None:
        super().__init__()

        self.k = int(k)

        self.stem = nn.Sequential(
            nn.Linear(in_channels + 3, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, dim),
        )

        self.blocks = nn.ModuleList([MixerBlock(dim, mlp_ratio) for _ in range(depth)])

        self.semantic_head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, num_classes),
        )

        self.embedding_head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, embedding_dim),
        )

    def forward(self, points: torch.Tensor, feats: torch.Tensor) -> dict[str, torch.Tensor]:
        x = torch.cat([points, feats], dim=-1)
        x = self.stem(x)

        idx = knn_indices(points, self.k)
        for block in self.blocks:
            x = block(points, x, idx)

        semantic_logits = self.semantic_head(x)
        embeddings = self.embedding_head(x)

        return {
            "semantic_logits": semantic_logits,
            "embeddings": embeddings,
        }
