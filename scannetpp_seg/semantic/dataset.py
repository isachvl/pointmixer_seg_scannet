from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

# перевод дата сета в нужный спалейт 
# Нужна для хранения настроек аугментации:
# поворот, шум и масштабирование точек.
@dataclass(frozen=True)
class AugmentCfg:
    rotate_z: bool = True#делать ли случайный поворот вокруг оси Z
    jitter_sigma: float = 0.005
    jitter_clip: float = 0.02#какой силы шум добавлять
    scale_min: float = 0.9# |
    scale_max: float = 1.1# | какой силы шум добавлять


# Нужна, чтобы случайно поворачивать облако точек вокруг оси Z.
# Это помогает модели меньше зависеть от ориентации сцены.
def _random_rotate_z(xyz: np.ndarray) -> np.ndarray:
    theta = np.random.rand() * 2.0 * np.pi
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32) #Строится матрица поворота вокруг оси Z
    return xyz @ rot.T # random rotation 


# Нужна, чтобы добавить маленький случайный шум к координатам точек.
# Это делает модель устойчивее к небольшим искажениям данных.
def _jitter(xyz: np.ndarray, sigma: float, clip: float) -> np.ndarray:
    noise = np.clip(sigma * np.random.randn(*xyz.shape).astype(np.float32), -clip, clip)
    return xyz + noise


# Нужна, чтобы случайно масштабировать облако точек.
# Это помогает модели лучше обобщать объекты разного размера. 
def _scale(xyz: np.ndarray, smin: float, smax: float) -> np.ndarray:
    s = np.random.uniform(smin, smax)
    return xyz * np.float32(s)


# Нужен для загрузки .npz-сцен, фильтрации точек,
# случайной выборки num_points и подготовки данных для PyTorch.
class ScanNetPPNpzDataset(Dataset):
    def __init__(
        self,
        npz_dir: str,#Папка, где лежат .npz файлы.
        split: str,#Какой режим датасета:train val test
        num_points: int,#Сколько точек надо вернуть из одной сцены.
        ignore_index: int = 255,
        augment: bool = True,
        augment_cfg: Optional[AugmentCfg] = None,
        split_ratio: float = 0.9,
        seed: int = 123,
    ) -> None:
        self.npz_dir = Path(npz_dir)
        self.split = split
        self.num_points = int(num_points)
        self.ignore_index = int(ignore_index)#игрнориркнм метку

        # Аугментацию включаем только для train
        self.augment = bool(augment) if split == "train" else False
        self.augment_cfg = augment_cfg or AugmentCfg() 

        # Загружаем список всех npz-файлов со сценами
        files = sorted(self.npz_dir.glob("*.npz"))
        if not files:
            raise FileNotFoundError(f"No *.npz found in {self.npz_dir}")

        # Перемешиваем сцены и делим на train / val
        rng = np.random.RandomState(seed)
        idx = np.arange(len(files))
        rng.shuffle(idx)
        cut = int(len(files) * split_ratio)

        if split == "train":
            sel = idx[:cut]
        elif split in ("val", "valid", "test"):
            sel = idx[cut:]
        else:
            raise ValueError("split must be train/val")

        self.files = [files[i] for i in sel]

    # Нужна, чтобы DataLoader знал размер датасета.
    def __len__(self) -> int:
        return len(self.files)

    # Нужна, чтобы загрузить одну сцену из .npz,
    # оставить только валидные точки и вернуть points/colors/labels.
    def _load_one(self, path: Path):
        d = np.load(str(path))
        points = d["points"].astype(np.float32)
        colors = d["colors"].astype(np.uint8)
        labels = d["labels"].astype(np.int64)
        mask = d["mask"].astype(np.uint8)

        # Если маска внезапно вся нулевая — считаем все точки валидными
        if mask.sum() == 0:
            mask[:] = 1

        # Берём точки, которые разрешены маской и не равны ignore_index
        valid = (mask > 0) & (labels != self.ignore_index)

        # Если после этого ничего не осталось — ослабляем фильтрацию
        if valid.sum() == 0:
            valid = mask > 0
        if valid.sum() == 0:
            valid = np.ones((points.shape[0],), dtype=bool)

        return points[valid], colors[valid], labels[valid]

    # Нужна, чтобы привести сцену к фиксированному числу точек num_points.
    # Если точек мало — берём с повторениями, если много — без повторений.
    def _sample(self, points: np.ndarray, colors: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = points.shape[0]
        if n >= self.num_points:
            idx = np.random.choice(n, self.num_points, replace=False)
        else:
            idx = np.random.choice(n, self.num_points, replace=True)

        return points[idx], colors[idx], labels[idx]

    # Нужна, чтобы вернуть один готовый sample для обучения:
    # точки, признаки, метки и имя сцены.
    def __getitem__(self, i: int) -> Dict[str, Any]:
        points, colors, labels = self._load_one(self.files[i])
        points, colors, labels = self._sample(points, colors, labels)

        # Для train применяем аугментацию
        if self.augment:
            cfg = self.augment_cfg
            if cfg.rotate_z:
                points = _random_rotate_z(points)
            points = _scale(points, cfg.scale_min, cfg.scale_max)
            points = _jitter(points, cfg.jitter_sigma, cfg.jitter_clip)

        # Цвета используем как признаки, нормализуя их в диапазон [0, 1]
        feats = colors.astype(np.float32) / 255.0  # [N,3]
        pts = points.astype(np.float32)

        return {
            "points": torch.from_numpy(pts),      # координаты точек [N,3]
            "feats": torch.from_numpy(feats),     # признаки (цвета) [N,3]
            "labels": torch.from_numpy(labels),   # метки классов [N]
            "scene": self.files[i].stem,          # имя сцены без расширения
        }
# описываем все для аргументации. Считываем файл используем или нет аругементацию, выглружем точки которые там нужны и все 