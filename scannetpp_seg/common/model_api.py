from __future__ import annotations

from importlib import import_module
import torch
import torch.nn as nn


def build_model(arch: str, num_classes: int, in_channels: int) -> nn.Module:
    """
    Загружает модуль models/<arch>.py и ожидает,
    что внутри будет класс Model.
    """
    mod = import_module(f"models.{arch}")  # динамически импортируем нужную архитектуру

    if not hasattr(mod, "Model"):  # проверяем, что в файле есть класс Model
        raise AttributeError(f"models.{arch} must define class Model")

    return mod.Model(num_classes=num_classes, in_channels=in_channels)
    # создаём и возвращаем модель с заданным числом классов и входных каналов


def normalize_logits(logits: torch.Tensor) -> torch.Tensor:
    """
    Приводит logits к форме [B, N, C].
    Поддерживает вход и в формате [B, C, N].
    """
    if logits.ndim != 3:
        raise ValueError(f"logits must be 3D, got {logits.shape}")
        # проверяем, что тензор действительно трёхмерный

    # Если logits пришли как [B, C, N], переставляем оси в [B, N, C]
    if logits.shape[1] < logits.shape[2]:
        return logits.transpose(1, 2).contiguous()

    return logits  # если формат уже [B, N, C], ничего не меняем