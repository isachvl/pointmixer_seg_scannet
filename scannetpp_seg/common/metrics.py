from __future__ import annotations  # позволяет использовать отложенные аннотации типов (для совместимости и удобства)

import torch  # импорт библиотеки PyTorch


@torch.no_grad()  # отключает вычисление градиентов (ускоряет и экономит память при инференсе)
def accuracy(logits_bnC: torch.Tensor, labels_bN: torch.Tensor, ignore_index: int) -> float:
    pred = logits_bnC.argmax(dim=-1)  # выбираем класс с максимальной вероятностью (предсказание)
    valid = labels_bN != ignore_index  # маска валидных элементов (игнорируем ignore_index)
    if valid.sum() == 0:  # если нет валидных элементов
        return 0.0  # возвращаем 0
    return (pred[valid] == labels_bN[valid]).float().mean().item()  
    # сравниваем предсказания с истинными метками только по валидным,
    # переводим в float (True=1, False=0),
    # берём среднее (accuracy),
    # преобразуем в Python float


@torch.no_grad()  # отключаем градиенты
def mean_iou(logits_bnC: torch.Tensor, labels_bN: torch.Tensor, num_classes: int, ignore_index: int) -> float:
    pred = logits_bnC.argmax(dim=-1)  # получаем предсказанные классы
    valid = labels_bN != ignore_index  # маска валидных элементов
    if valid.sum() == 0:  # если нет валидных данных
        return 0.0  # возвращаем 0

    ious = []  # список для хранения IoU по каждому классу
    for c in range(num_classes):  # проходим по всем классам
        p = (pred == c) & valid  # маска предсказаний для класса c (с учётом valid)
        t = (labels_bN == c) & valid  # маска истинных значений для класса c

        inter = (p & t).sum().item()  # пересечение (intersection)
        union = (p | t).sum().item()  # объединение (union)

        if union == 0:  # если класс не встречается ни в предсказании, ни в truth
            continue  # пропускаем этот класс

        ious.append(inter / union)  # добавляем IoU для класса

    return float(sum(ious) / max(len(ious), 1))  
    # считаем среднее IoU по всем классам (избегая деления на 0)