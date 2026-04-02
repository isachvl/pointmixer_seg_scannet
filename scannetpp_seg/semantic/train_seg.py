from __future__ import annotations

import argparse
import csv
import json
import logging
import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp


from scannetpp_seg.semantic.dataset import ScanNetPPNpzDataset
from scannetpp_seg.common.model_api import build_model, normalize_logits
from scannetpp_seg.common.metrics import accuracy, mean_iou

#Dataset отдаёт одну сцену
#_collate собирает несколько сцен в батч
#DataLoader использует _collate, чтобы дать модели батч
# Нужна, чтобы собрать список sample-ов из Dataset в один батч для DataLoader.
def _collate(batch):
    points = torch.stack([b["points"] for b in batch], dim=0)
    feats = torch.stack([b["feats"] for b in batch], dim=0)
    labels = torch.stack([b["labels"] for b in batch], dim=0)
    scene = [b["scene"] for b in batch]

    return {"points": points, "feats": feats, "labels": labels, "scene": scene}


# Нужна, чтобы получить корень проекта относительно текущего файла.
def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


# Нужна, чтобы создать папку запуска:
# например runs/<arch>/<run_name>.
def _make_run_dir(out_base: Path, arch: str, run_name: str | None) -> Path:
    out_base.mkdir(parents=True, exist_ok=True)

    # Если имя запуска не задано — используем текущую дату и время
    if not run_name:
        run_name = datetime.now().strftime("%Y%m%d_%H%M%S")

    run_dir = out_base / arch / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


# Нужна, чтобы настроить логгер:
# писать логи и в файл, и в консоль. 
def _setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger(str(log_path))
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    fh = logging.FileHandler(str(log_path), encoding="utf-8")
    fh.setFormatter(fmt)
    fh.setLevel(logging.INFO)

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    sh.setLevel(logging.INFO)

    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


# Нужна, чтобы построить графики loss / accuracy / mIoU по данным из metrics.csv.
# Если matplotlib не установлен, функция просто ничего не делает.
def _try_plot(run_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return

    csv_path = run_dir / "metrics.csv"
    if not csv_path.exists():
        return

    rows: List[Dict[str, str]] = []
    try:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for r in reader:
                rows.append(r)
    except Exception:
        return

    if not rows:
        return

    try:
        epochs = [int(r["epoch"]) for r in rows]
        tr_loss = [float(r["train_loss"]) for r in rows]
        va_loss = [float(r["val_loss"]) for r in rows]
        tr_acc = [float(r["train_acc"]) for r in rows]
        va_acc = [float(r["val_acc"]) for r in rows]
        tr_miou = [float(r["train_miou"]) for r in rows]
        va_miou = [float(r["val_miou"]) for r in rows]

        def plot_one(y1, y2, title, ylab, out_name):
            plt.figure()
            plt.plot(epochs, y1, label="train")
            plt.plot(epochs, y2, label="val")
            plt.title(title)
            plt.xlabel("epoch")
            plt.ylabel(ylab)
            plt.legend()
            plt.tight_layout()
            plt.savefig(str(run_dir / out_name), dpi=160)
            plt.close()

        plot_one(tr_loss, va_loss, "Loss", "loss", "loss.png")
        plot_one(tr_acc, va_acc, "Accuracy", "acc", "acc.png")
        plot_one(tr_miou, va_miou, "mIoU", "miou", "miou.png")
    except Exception:
        return

# Нужна, чтобы выполнить одну эпоху обучения:
# прогнать все train-батчи, посчитать loss и обновить веса модели.
def train_one_epoch(model, loader, optim, loss_fn, device, num_classes, ignore_index):
    model.train()

    total_loss = 0.0
    total_acc = 0.0
    total_miou = 0.0
    n = 0 #Создаём переменные для накопления результатов по всем батчам эпохи:

    for batch in loader:#Начинаем цикл по батчам train DataLoader.
        pts = batch["points"].to(device, non_blocking=True)
        feats = batch["feats"].to(device, non_blocking=True)
        y = batch["labels"].to(device, non_blocking=True)

        optim.zero_grad(set_to_none=True)

        # Прямой проход модели, приводим logits к формату [B, N, C]
        logits = normalize_logits(model(pts, feats))

        # Проверяем, что число точек в logits и labels совпадает
        if logits.shape[1] != y.shape[1]:
            raise ValueError(f"logits {tuple(logits.shape)} vs labels {tuple(y.shape)}")

        # CrossEntropyLoss ожидает форму [B*N, C] и [B*N]
        loss = loss_fn(logits.reshape(-1, num_classes), y.reshape(-1))
        loss.backward()#считаем градиенты
        optim.step()#делаем модель чуть лучше

        # Накапливаем средние метрики по эпохе
        total_loss += float(loss.item())
        total_acc += accuracy(logits, y, ignore_index=ignore_index)
        total_miou += mean_iou(logits, y, num_classes=num_classes, ignore_index=ignore_index)
        n += 1

    return {
        "loss": total_loss / max(n, 1),
        "acc": total_acc / max(n, 1),
        "miou": total_miou / max(n, 1),
    }


# Нужна, чтобы выполнить одну эпоху валидации:
# прогнать val-батчи без обучения и посчитать метрики.
@torch.no_grad()
def eval_one_epoch(model, loader, loss_fn, device, num_classes, ignore_index):
    model.eval()

    total_loss = 0.0
    total_acc = 0.0
    total_miou = 0.0
    n = 0

    for batch in loader:
        pts = batch["points"].to(device, non_blocking=True)
        feats = batch["feats"].to(device, non_blocking=True)
        y = batch["labels"].to(device, non_blocking=True)

        logits = normalize_logits(model(pts, feats))

        if logits.shape[1] != y.shape[1]:
            raise ValueError(f"logits {tuple(logits.shape)} vs labels {tuple(y.shape)}")

        loss = loss_fn(logits.reshape(-1, num_classes), y.reshape(-1))

        total_loss += float(loss.item())
        total_acc += accuracy(logits, y, ignore_index=ignore_index)
        total_miou += mean_iou(logits, y, num_classes=num_classes, ignore_index=ignore_index)
        n += 1

    return {
        "loss": total_loss / max(n, 1),
        "acc": total_acc / max(n, 1),
        "miou": total_miou / max(n, 1),
    }


# Главная функция:
# читает аргументы, создаёт датасеты и модель,
# запускает цикл обучения и сохраняет результаты.
def main() -> None:
    p = argparse.ArgumentParser()

    # Параметры данных и модели
    p.add_argument("--npz_dir", type=str, required=True)
    p.add_argument("--arch", type=str, required=True)
    p.add_argument("--num_classes", type=int, required=True)
    p.add_argument("--in_channels", type=int, default=3)
    p.add_argument("--ignore_index", type=int, default=255)

    # Параметры обучения
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_points", type=int, default=8192)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--num_workers", type=int, default=0)

    # Параметры сохранения результатов
    p.add_argument("--out", type=str, default="", help="base output dir (default: ./runs in project)")
    p.add_argument("--run_name", type=str, default="", help="optional run folder name (default timestamp)")
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args()

    # Фиксируем seed и выбираем устройство: GPU или CPU
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Создаём папку запуска и логгер
    out_base = Path(args.out) if args.out else (_project_root() / "runs")
    run_dir = _make_run_dir(out_base, args.arch, args.run_name or None)
    logger = _setup_logger(run_dir / "train.log")
    logger.info("RUN_DIR=%s", run_dir)

    # Сохраняем конфиг запуска в json
    (run_dir / "config.json").write_text(
        json.dumps(vars(args), indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    # Создаём train и val датасеты
    ds_train = ScanNetPPNpzDataset(
        npz_dir=args.npz_dir,
        split="train",
        num_points=args.num_points,
        ignore_index=args.ignore_index,
        augment=True,
        seed=args.seed,
    )
    ds_val = ScanNetPPNpzDataset(
        npz_dir=args.npz_dir,
        split="val",
        num_points=args.num_points,
        ignore_index=args.ignore_index,
        augment=False,
        seed=args.seed,
    )

    # DataLoader отвечает за выдачу батчей
    dl_train = DataLoader(
        ds_train,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=_collate,
    )
    dl_val = DataLoader(
        ds_val,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=_collate,
    )

    # Создаём модель, оптимизатор и функцию потерь
    model = build_model(args.arch, num_classes=args.num_classes, in_channels=args.in_channels).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn =nn.CrossEntropyLoss(ignore_index=args.ignore_index)#Cross Entropy Loss (кросс-энтропия)
    
    #loss_fn = smp.losses.DiceLoss(
   #     mode="multiclass",
   #     ignore_index=args.ignore_index,
    #    from_logits=True,
   # )
    # Пути для сохранения метрик
    metrics_csv = run_dir / "metrics.csv"
    metrics_txt = run_dir / "metrics.txt"

    # Создаём csv с заголовком
    with metrics_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_acc", "train_miou", "val_loss", "val_acc", "val_miou"])

    best_miou = -1.0

    # Основной цикл обучения по эпохам
    for epoch in range(1, args.epochs + 1):
        tr = train_one_epoch(model, dl_train, optim, loss_fn, device, args.num_classes, args.ignore_index)
        va = eval_one_epoch(model, dl_val, loss_fn, device, args.num_classes, args.ignore_index)

        line = (
            f"epoch {epoch:03d} | "
            f"train loss {tr['loss']:.4f} acc {tr['acc']:.4f} miou {tr['miou']:.4f} | "
            f"val loss {va['loss']:.4f} acc {va['acc']:.4f} miou {va['miou']:.4f}"
        )
        logger.info(line)

        # Сохраняем метрики в csv и txt
        with metrics_csv.open("a", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, tr["loss"], tr["acc"], tr["miou"], va["loss"], va["acc"], va["miou"]])

        with metrics_txt.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

        # Обновляем графики метрик
        _try_plot(run_dir)

        # Сохраняем чекпоинт последней эпохи
        ckpt = {
            "epoch": epoch,
            "arch": args.arch,
            "num_classes": args.num_classes,
            "in_channels": args.in_channels,
            "state_dict": model.state_dict(),
            "optim": optim.state_dict(),
            "best_miou": best_miou,
            "args": vars(args),
        }

        torch.save(ckpt, run_dir / "last.pt")

        # Если текущий результат лучший — сохраняем best.pt
        if va["miou"] > best_miou:
            best_miou = va["miou"]
            ckpt["best_miou"] = best_miou
            torch.save(ckpt, run_dir / "best.pt")

    logger.info("DONE best_miou=%.6f", best_miou)


# Точка входа:
# main() запускается только если файл выполняется напрямую.
if __name__ == "__main__":
    main()