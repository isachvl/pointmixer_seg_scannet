from __future__ import annotations

import torch
import torch.nn as nn


# Нужна, чтобы для каждой точки найти k ближайших соседей.
# Это нужно модели, чтобы учитывать локальное окружение точки.
def knn_indices(xyz: torch.Tensor, k: int) -> torch.Tensor:
    d = torch.cdist(xyz, xyz)  # матрица попарных расстояний между всеми точками
    _, idx = torch.topk(d, k=k, dim=-1, largest=False)  # берём индексы k ближайших
    return idx


# Нужна, чтобы по индексам соседей достать соответствующие признаки или координаты точек.
def index_points(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    B, N, C = x.shape
    idx_exp = idx.unsqueeze(-1).expand(-1, -1, -1, C)
    x_exp = x.unsqueeze(1).expand(-1, N, -1, -1)
    return torch.gather(x_exp, 2, idx_exp)


# Нужен, чтобы смешивать информацию между соседними точками.
# То есть обновлять признак точки с учётом её локального окружения.
class TokenMixer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()

        # Gate решает, насколько сильно учитывать соседей
        self.gate = nn.Sequential(
            nn.Linear(dim + 3, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, dim),
            nn.Sigmoid(),
        )

        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, xyz, x, idx):
        xn = index_points(x, idx)       # признаки соседей
        xyzn = index_points(xyz, idx)   # координаты соседей

        rel = xyzn - xyz.unsqueeze(2)   # относительные координаты соседей

        neigh = torch.mean(xn, dim=2)       # усреднённый признак соседей
        rel_mean = torch.mean(rel, dim=2)   # среднее относительное смещение

        # Gate вычисляет, как сильно смешивать текущую точку с соседями
        g = self.gate(torch.cat([neigh, rel_mean], dim=-1))

        out = x + g * (neigh - x)  # обновляем признаки через gated-смешивание
        out = self.proj(out)

        return self.norm(out)


# Нужен, чтобы смешивать информацию по каналам признаков,
# как обычный MLP-блок после token mixing.
class ChannelMixer(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 2.0):
        super().__init__()

        hidden = int(dim * mlp_ratio)

        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, dim),
        )

        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.norm(self.net(x) + x)  # residual connection + normalization


# Нужен как один основной блок модели:
# сначала смешивает информацию между точками,
# потом смешивает каналы признаков.
class MixerBlock(nn.Module):
    def __init__(self, dim, mlp_ratio):
        super().__init__()

        self.token = TokenMixer(dim)
        self.channel = ChannelMixer(dim, mlp_ratio)

    def forward(self, xyz, x, idx):
        x = self.token(xyz, x, idx)
        x = self.channel(x)
        return x


# Нужна как основная модель сегментации точек.
# Она получает координаты и признаки точек, обрабатывает их через несколько MixerBlock
# и выдаёт logits по классам для каждой точки.
class Model(nn.Module):
    def __init__(
        self,
        num_classes: int,
        in_channels: int = 3,
        dim: int = 128,
        depth: int = 6,
        k: int = 16,
        mlp_ratio: float = 2.0,
    ):
        super().__init__()

        self.k = k  # число соседей для kNN

        # Stem переводит входные признаки в скрытое пространство размерности dim
        self.stem = nn.Sequential(
            nn.Linear(in_channels + 3, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, dim),
        )

        # Основная последовательность блоков обработки
        self.blocks = nn.ModuleList(
            [MixerBlock(dim, mlp_ratio) for _ in range(depth)]
        )

        # Head переводит скрытые признаки в logits по классам
        self.head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, num_classes),
        )

    def forward(self, points, feats):
        x = torch.cat([points, feats], dim=-1)  # объединяем координаты и входные признаки
        x = self.stem(x)

        idx = knn_indices(points, self.k)  # один раз находим соседей по координатам

        for block in self.blocks:
            x = block(points, x, idx)

        return self.head(x)  # [B, N, num_classes]