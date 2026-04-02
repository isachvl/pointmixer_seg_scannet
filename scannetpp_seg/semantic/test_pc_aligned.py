from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
import torch

from scannetpp_seg.common.model_api import build_model, normalize_logits
from scannetpp_seg.common.plyio import read_ply_vertices, write_ply_vertices


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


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


def _extract_xyz_rgb(ply: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    if not all(k in ply for k in ("x", "y", "z")):
        raise ValueError("PLY missing x/y/z properties")

    xyz = np.stack([ply["x"], ply["y"], ply["z"]], axis=1).astype(np.float32)

    if all(k in ply for k in ("red", "green", "blue")):
        rgb = np.stack([ply["red"], ply["green"], ply["blue"]], axis=1)
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    else:
        rgb = np.zeros((xyz.shape[0], 3), dtype=np.uint8)

    return xyz, rgb


def _make_palette(num_classes: int) -> np.ndarray:
    palette = np.zeros((num_classes, 3), dtype=np.uint8)
    for c in range(num_classes):
        palette[c] = np.array(
            [(c * 37) % 256, (c * 67) % 256, (c * 97) % 256],
            dtype=np.uint8,
        )
    return palette


def _infer_arch_from_ckpt_path(ckpt_path: Path) -> Optional[str]:
    # ожидаем что чекпоинт лежит примерно так:
    # runs/<arch>/<run_name>/best.pt
    try:
        return ckpt_path.parent.parent.name
    except Exception:
        return None


def _load_model_from_ckpt(
    ckpt_path: Path,
    device: torch.device,
    arch: str,
    num_classes: int,
    in_channels: int,
) -> torch.nn.Module:
    ckpt = torch.load(str(ckpt_path), map_location=device)

    if "state_dict" not in ckpt:
        raise KeyError(f"Checkpoint does not contain 'state_dict': {ckpt_path}")

    model = build_model(
        arch=arch,
        num_classes=num_classes,
        in_channels=in_channels,
    ).to(device)

    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model


@torch.no_grad()
def predict_pc_aligned(
    model: torch.nn.Module,
    xyz: np.ndarray,
    rgb: np.ndarray,
    device: torch.device,
    num_points: int,
    num_classes: int,
    logger: logging.Logger,
) -> np.ndarray:
    total = xyz.shape[0]
    pred = np.empty((total,), dtype=np.int32)

    feats = rgb.astype(np.float32) / 255.0
    xyz_f = xyz.astype(np.float32)

    num_chunks = (total + num_points - 1) // num_points
    logger.info("Predicting %d points in %d chunk(s), chunk_size=%d", total, num_chunks, num_points)

    for i, start in enumerate(range(0, total, num_points), start=1):
        end = min(start + num_points, total)

        pts_chunk = xyz_f[start:end]
        feats_chunk = feats[start:end]
        n = pts_chunk.shape[0]

        # если последний чанк меньше num_points — дополняем повторами
        if n < num_points:
            pad_idx = np.random.choice(n, num_points - n, replace=True)
            pts_in = np.concatenate([pts_chunk, pts_chunk[pad_idx]], axis=0)
            feats_in = np.concatenate([feats_chunk, feats_chunk[pad_idx]], axis=0)
        else:
            pts_in = pts_chunk
            feats_in = feats_chunk

        pts_t = torch.from_numpy(pts_in).unsqueeze(0).to(device)      # [1, N, 3]
        feats_t = torch.from_numpy(feats_in).unsqueeze(0).to(device)  # [1, N, 3]

        logits = normalize_logits(model(pts_t, feats_t))  # [1, N, C]
        if logits.shape[-1] != num_classes:
            raise ValueError(
                f"Model output classes={logits.shape[-1]} but expected num_classes={num_classes}"
            )

        chunk_pred = logits.argmax(dim=-1).squeeze(0).cpu().numpy().astype(np.int32)

        # если было дополнение — сохраняем только реальные точки чанка
        pred[start:end] = chunk_pred[:n]

        logger.info("Chunk %d/%d -> points [%d:%d)", i, num_chunks, start, end)

    return pred


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ply_path", type=str, required=True, help="Path to pc_aligned.ply")
    p.add_argument("--ckpt", type=str, required=True, help="Path to best.pt or last.pt")
    p.add_argument("--arch", type=str, default="", help="Model architecture. If empty, try infer from ckpt path/checkpoint")
    p.add_argument("--num_classes", type=int, default=-1, help="If negative, try read from checkpoint")
    p.add_argument("--in_channels", type=int, default=-1, help="If negative, try read from checkpoint")
    p.add_argument("--num_points", type=int, default=8192, help="Chunk size for inference")
    p.add_argument("--out_root", type=str, default="", help="Base output dir (default: <project>/test)")
    p.add_argument("--save_rgb_copy", action="store_true", help="Also save original rgb-only ply copy")
    args = p.parse_args()

    ply_path = Path(args.ply_path)
    ckpt_path = Path(args.ckpt)

    if not ply_path.exists():
        raise FileNotFoundError(ply_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(ckpt_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(str(ckpt_path), map_location="cpu")

    arch = args.arch or ckpt.get("arch") or _infer_arch_from_ckpt_path(ckpt_path)
    if not arch:
        raise ValueError("Could not infer --arch. Pass it explicitly.")

    num_classes = args.num_classes if args.num_classes > 0 else int(ckpt.get("num_classes", -1))
    if num_classes <= 0:
        raise ValueError("Could not infer --num_classes. Pass it explicitly.")

    in_channels = args.in_channels if args.in_channels > 0 else int(ckpt.get("in_channels", 3))
    if in_channels <= 0:
        raise ValueError("Invalid in_channels.")

    scene_name = ply_path.stem
    model_name = arch

    out_root = Path(args.out_root) if args.out_root else (_project_root() / "test")
    out_dir = out_root / model_name / scene_name
    out_dir.mkdir(parents=True, exist_ok=True)

    logger = _setup_logger(out_dir / "test.log")
    logger.info("Output dir: %s", out_dir)
    logger.info("Device: %s", device)
    logger.info("PLY: %s", ply_path)
    logger.info("Checkpoint: %s", ckpt_path)
    logger.info("Arch: %s", arch)
    logger.info("Num classes: %d", num_classes)
    logger.info("In channels: %d", in_channels)
    logger.info("Num points per chunk: %d", args.num_points)

    config = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "ply_path": str(ply_path),
        "ckpt": str(ckpt_path),
        "arch": arch,
        "num_classes": num_classes,
        "in_channels": in_channels,
        "num_points": args.num_points,
        "device": str(device),
        "out_dir": str(out_dir),
    }
    (out_dir / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    logger.info("Reading PLY...")
    ply = read_ply_vertices(str(ply_path))
    xyz, rgb = _extract_xyz_rgb(ply)
    logger.info("Loaded points: %d", xyz.shape[0])

    logger.info("Loading model...")
    model = _load_model_from_ckpt(
        ckpt_path=ckpt_path,
        device=device,
        arch=arch,
        num_classes=num_classes,
        in_channels=in_channels,
    )

    logger.info("Running inference...")
    pred_labels = predict_pc_aligned(
        model=model,
        xyz=xyz,
        rgb=rgb,
        device=device,
        num_points=args.num_points,
        num_classes=num_classes,
        logger=logger,
    )

    npy_path = out_dir / f"{scene_name}_pred_labels.npy"
    np.save(npy_path, pred_labels)
    logger.info("Saved npy: %s", npy_path)

    txt_path = out_dir / f"{scene_name}_pred_labels.txt"
    np.savetxt(str(txt_path), pred_labels.reshape(-1, 1), fmt="%d")
    logger.info("Saved txt: %s", txt_path)

    palette = _make_palette(num_classes)
    vis_rgb = palette[np.clip(pred_labels, 0, num_classes - 1)]

    ply_out = out_dir / f"{scene_name}_pred_labeled.ply"
    write_ply_vertices(
        str(ply_out),
        vertices=xyz,
        colors=vis_rgb,
        labels=pred_labels.astype(np.int32),
    )
    logger.info("Saved labeled ply: %s", ply_out)

    if args.save_rgb_copy:
        rgb_copy_out = out_dir / f"{scene_name}_rgb_copy.ply"
        write_ply_vertices(
            str(rgb_copy_out),
            vertices=xyz,
            colors=rgb,
            labels=pred_labels.astype(np.int32),
        )
        logger.info("Saved rgb copy ply: %s", rgb_copy_out)

    uniq, cnt = np.unique(pred_labels, return_counts=True)
    logger.info("Predicted classes summary:")
    for u, c in zip(uniq.tolist(), cnt.tolist()):
        logger.info("  class=%d count=%d", u, c)

    logger.info("DONE")


if __name__ == "__main__":
    main()