from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def _knn_indices(xyz: torch.Tensor, k: int) -> torch.Tensor:
    """
    xyz: [B,N,3]
    return idx: [B,N,k] (includes self as nearest)
    """
    d = torch.cdist(xyz, xyz)  # [B,N,N]
    _, idx = torch.topk(d, k=k, dim=-1, largest=False, sorted=False)
    return idx


def _index_points(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """
    x: [B,N,C]
    idx: [B,N,k]
    return: [B,N,k,C]
    """
    b, n, c = x.shape
    k = idx.shape[-1]
    idx_exp = idx.unsqueeze(-1).expand(-1, -1, -1, c)
    x_exp = x.unsqueeze(1).expand(-1, n, -1, -1)  # [B,N,N,C]
    return torch.gather(x_exp, 2, idx_exp)


class LocalPointAttention(nn.Module):
    def __init__(self, dim: int, k: int, pos_hidden: int = 64, attn_hidden: int = 64) -> None:
        super().__init__()
        self.k = int(k)
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)

        self.pos_mlp = nn.Sequential(
            nn.Linear(3, pos_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(pos_hidden, dim),
        )
        self.attn_mlp = nn.Sequential(
            nn.Linear(dim, attn_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(attn_hidden, dim),
        )
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, xyz: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        xyz: [B,N,3]
        x:   [B,N,C]
        """
        b, n, c = x.shape
        idx = _knn_indices(xyz, self.k)  # [B,N,k]
        x_n = _index_points(x, idx)      # [B,N,k,C]
        xyz_n = _index_points(xyz, idx)  # [B,N,k,3]

        q = self.to_q(x).unsqueeze(2)    # [B,N,1,C]
        k = self.to_k(x_n)               # [B,N,k,C]
        v = self.to_v(x_n)               # [B,N,k,C]

        rel = xyz_n - xyz.unsqueeze(2)   # [B,N,k,3]
        pos = self.pos_mlp(rel)          # [B,N,k,C]

        attn_inp = (q - k) + pos         # [B,N,k,C]
        attn = self.attn_mlp(attn_inp)   # [B,N,k,C]
        attn = F.softmax(attn, dim=2)    # softmax over neighbors

        out = torch.sum(attn * (v + pos), dim=2)  # [B,N,C]
        out = self.proj(out)
        out = self.norm(out + x)
        return out


class FeedForward(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 2.0, drop: float = 0.0) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(drop),
            nn.Linear(hidden, dim),
            nn.Dropout(drop),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.net(x) + x)


class Model(nn.Module):
    def __init__(
        self,
        num_classes: int,
        in_channels: int = 3,
        dim: int = 128,
        depth: int = 4,
        k: int = 16,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_channels + 3, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, dim),
        )

        blocks = []
        for _ in range(int(depth)):
            blocks.append(LocalPointAttention(dim=dim, k=k))
            blocks.append(FeedForward(dim=dim, mlp_ratio=2.0, drop=drop))
        self.blocks = nn.ModuleList(blocks)

        self.head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, int(num_classes)),
        )

    def forward(self, points: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        """
        points: [B,N,3]
        feats:  [B,N,in_channels]
        """
        x = torch.cat([points, feats], dim=-1)
        x = self.stem(x)

        for blk in self.blocks:
            if isinstance(blk, LocalPointAttention):
                x = blk(points, x)
            else:
                x = blk(x)

        logits = self.head(x)  # [B,N,C]
        return logits