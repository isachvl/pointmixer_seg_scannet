from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional

import numpy as np
from scipy.spatial import cKDTree

from scannetpp_seg.common.plyio import read_ply_vertices


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _extract_xyz_rgb(ply: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    if not all(k in ply for k in ("x", "y", "z")):
        raise ValueError("PLY missing x/y/z properties.")

    xyz = np.stack([ply["x"], ply["y"], ply["z"]], axis=1).astype(np.float32)

    if all(k in ply for k in ("red", "green", "blue")):
        rgb = np.stack([ply["red"], ply["green"], ply["blue"]], axis=1)
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    else:
        rgb = np.zeros((xyz.shape[0], 3), dtype=np.uint8)

    return xyz, rgb


def _load_mask_txt(path: Path, n: int) -> np.ndarray:
    if not path.exists() or path.stat().st_size == 0:
        return np.ones((n,), dtype=np.uint8)

    arr = np.loadtxt(str(path), dtype=np.int64)
    if np.size(arr) == 0:
        return np.ones((n,), dtype=np.uint8)

    arr = np.asarray(arr, dtype=np.int64).reshape(-1)

    if arr.size == n and arr.min() >= 0 and arr.max() <= 1:
        mask = arr.astype(np.uint8)
        if mask.sum() == 0:
            return np.ones((n,), dtype=np.uint8)
        return mask

    mask = np.zeros((n,), dtype=np.uint8)
    idx = arr[(arr >= 0) & (arr < n)]
    mask[idx] = 1
    if mask.sum() == 0:
        return np.ones((n,), dtype=np.uint8)
    return mask


# -----------------------------
# LABEL MODES
# -----------------------------

_TRASH_LABELS = {
    "", "unknown", "other", "others", "misc", "miscellaneous",
    "remove", "split", "undefined", "none", "null", "-", "_"
}

# аккуратный, но не слишком агрессивный cleanup
_ALIASES = {
    "chairs": "chair",
    "office chair": "chair",
    "office  chair": "chair",
    "office chiar": "chair",
    "desk chair": "chair",

    "tables": "table",
    "desks": "desk",
    "coffee table": "table",
    "side table": "table",

    "couches": "sofa",
    "couch": "sofa",
    "sofas": "sofa",

    "cabinets": "cabinet",
    "drawer": "cabinet",
    "drawers": "cabinet",
    "wardrobe": "cabinet",
    "closet": "cabinet",

    "bookshelf": "shelf",
    "bookcase": "shelf",
    "shelves": "shelf",

    "doors": "door",
    "doorframe": "door",
    "doorfraome": "door",

    "windows": "window",

    "monitors": "monitor",
    "monitor ": "monitor",
    "moitor": "monitor",
    "tv": "monitor",
    "screen": "monitor",

    "lamps": "lamp",
    "light": "lamp",
    "lights": "lamp",

    "plants": "plant",
    "bottles": "bottle",
    "cups": "cup",
    "bags": "bag",
    "backpack": "bag",
    "bagpack": "bag",

    "trash can": "trash bin",
    "garbage bin": "trash bin",
    "trashbin": "trash bin",
    "bin": "trash bin",

    "copmuter tower": "computer tower",
    "computer tower ": "computer tower",
}


def _basic_norm(s: str) -> str:
    s = str(s).strip().lower()
    s = s.replace("_", " ")
    s = s.replace("-", " ")
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^a-z0-9 ]+", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _singularize_simple(s: str) -> str:
    if s.endswith("ies") and len(s) > 4:
        return s[:-3] + "y"
    if s.endswith("s") and len(s) > 3 and not s.endswith("ss"):
        return s[:-1]
    return s


def _clean_label(raw: str) -> Optional[str]:
    s = _basic_norm(raw)
    if s in _TRASH_LABELS:
        return None

    s = _ALIASES.get(s, s)
    s = _singularize_simple(s)
    s = _ALIASES.get(s, s)

    if s in _TRASH_LABELS:
        return None
    return s if s else None


def _load_benchmark_map(csv_path: Path) -> Dict[str, str]:
    import csv

    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    out: Dict[str, str] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if "class" not in reader.fieldnames or "semantic_map_to" not in reader.fieldnames:
            raise ValueError("benchmark csv must contain columns: class, semantic_map_to")

        for row in reader:
            raw_name = _basic_norm(row["class"])
            sem_name = _basic_norm(row["semantic_map_to"])
            if raw_name and sem_name:
                out[raw_name] = sem_name

    if not out:
        raise ValueError(f"No semantic mappings found in {csv_path}")
    return out


def _resolve_label(
    raw_label: str,
    label_mode: str,
    benchmark_map: Optional[Dict[str, str]],
) -> Optional[str]:
    raw_norm = _basic_norm(raw_label)

    if label_mode == "raw":
        return raw_norm if raw_norm and raw_norm not in _TRASH_LABELS else None

    if label_mode == "cleaned":
        return _clean_label(raw_label)

    if label_mode == "benchmark":
        if benchmark_map is None:
            raise ValueError("label_mode=benchmark requires benchmark_map")
        return benchmark_map.get(raw_norm)

    raise ValueError(f"Unknown label_mode: {label_mode}")


# -----------------------------
# BUILD LABELS
# -----------------------------

def _collect_global_label_map(
    scene_dirs: List[Path],
    label_mode: str,
    benchmark_map: Optional[Dict[str, str]],
) -> Dict[str, int]:
    names = set()

    for scene_dir in scene_dirs:
        anno_path = scene_dir / "scans" / "segments_anno.json"
        if not anno_path.exists():
            continue

        anno = _load_json(anno_path)
        for g in anno.get("segGroups", []):
            label = _resolve_label(
                raw_label=str(g.get("label", "unknown")),
                label_mode=label_mode,
                benchmark_map=benchmark_map,
            )
            if label is not None:
                names.add(label)

    names = sorted(names)
    return {name: i for i, name in enumerate(names)}


def _build_mesh_vertex_labels(
    scene_dir: Path,
    label_to_id: Dict[str, int],
    ignore_index: int,
    label_mode: str,
    benchmark_map: Optional[Dict[str, str]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    scans = scene_dir / "scans"

    mesh_path = scans / "mesh_aligned_0.05_semantic.ply"
    if not mesh_path.exists():
        alt = scans / "mesh_aligned_0.05.ply"
        if alt.exists():
            mesh_path = alt
        else:
            raise FileNotFoundError(f"mesh file not found in {scans}")

    seg_path = scans / "segments.json"
    anno_path = scans / "segments_anno.json"

    if not seg_path.exists():
        raise FileNotFoundError(seg_path)
    if not anno_path.exists():
        raise FileNotFoundError(anno_path)

    seg = _load_json(seg_path)
    anno = _load_json(anno_path)

    seg_indices = np.asarray(seg.get("segIndices", []), dtype=np.int64)
    if seg_indices.ndim != 1 or seg_indices.size == 0:
        raise ValueError(f"segments.json has invalid segIndices in {scene_dir.name}")

    ply = read_ply_vertices(str(mesh_path))
    mesh_xyz, mesh_rgb = _extract_xyz_rgb(ply)

    if mesh_xyz.shape[0] != seg_indices.shape[0]:
        raise ValueError(
            f"mesh vertex count {mesh_xyz.shape[0]} != segIndices {seg_indices.shape[0]}"
        )

    max_seg_id = int(seg_indices.max()) if seg_indices.size else 0
    seg_to_label = np.full((max_seg_id + 1,), ignore_index, dtype=np.int32)

    for g in anno.get("segGroups", []):
        resolved = _resolve_label(
            raw_label=str(g.get("label", "unknown")),
            label_mode=label_mode,
            benchmark_map=benchmark_map,
        )
        if resolved is None:
            continue

        lid = int(label_to_id[resolved])

        for sid in g.get("segments", []):
            try:
                sid = int(sid)
                if 0 <= sid <= max_seg_id:
                    seg_to_label[sid] = lid
            except Exception:
                continue

    mesh_labels = seg_to_label[seg_indices].astype(np.int32)
    return mesh_xyz, mesh_rgb, mesh_labels


def _load_pc_aligned(scene_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    pc_path = scene_dir / "scans" / "pc_aligned.ply"
    if not pc_path.exists():
        raise FileNotFoundError(pc_path)

    ply = read_ply_vertices(str(pc_path))
    return _extract_xyz_rgb(ply)


def _transfer_labels_knn(
    src_xyz: np.ndarray,
    src_labels: np.ndarray,
    dst_xyz: np.ndarray,
    chunk_size: int = 200_000,
) -> np.ndarray:
    tree = cKDTree(src_xyz)
    out = np.empty((dst_xyz.shape[0],), dtype=np.int32)

    total = dst_xyz.shape[0]
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        _, nn_idx = tree.query(dst_xyz[start:end], k=1, workers=-1)
        out[start:end] = src_labels[nn_idx].astype(np.int32)

    return out


def convert_scene(
    scene_dir: Path,
    out_dir: Path,
    label_to_id: Dict[str, int],
    ignore_index: int,
    verbose: bool,
    no_compress: bool,
    chunk_size: int,
    label_mode: str,
    benchmark_map: Optional[Dict[str, str]],
) -> Dict[str, Any]:
    scene_id = scene_dir.name
    scans = scene_dir / "scans"

    mesh_xyz, _, mesh_labels = _build_mesh_vertex_labels(
        scene_dir=scene_dir,
        label_to_id=label_to_id,
        ignore_index=ignore_index,
        label_mode=label_mode,
        benchmark_map=benchmark_map,
    )

    pc_xyz, pc_rgb = _load_pc_aligned(scene_dir)

    pc_labels = _transfer_labels_knn(
        src_xyz=mesh_xyz,
        src_labels=mesh_labels,
        dst_xyz=pc_xyz,
        chunk_size=chunk_size,
    )

    mask_path = scans / "pc_aligned_mask.txt"
    mask = _load_mask_txt(mask_path, pc_xyz.shape[0])

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{scene_id}.npz"

    if no_compress:
        np.savez(str(out_path), points=pc_xyz, colors=pc_rgb, labels=pc_labels, mask=mask)
    else:
        np.savez_compressed(str(out_path), points=pc_xyz, colors=pc_rgb, labels=pc_labels, mask=mask)

    valid = (mask > 0) & (pc_labels != ignore_index)
    used_ids = np.unique(pc_labels[valid]) if valid.any() else np.array([], dtype=np.int32)

    info = {
        "scene_id": scene_id,
        "npz_path": str(out_path),
        "pc_points": int(pc_xyz.shape[0]),
        "valid_points": int(valid.sum()),
        "classes_used": int(used_ids.size),
    }

    if verbose:
        print(
            f"[{scene_id}] pc_points={info['pc_points']} "
            f"valid={info['valid_points']} classes_used={info['classes_used']}"
        )

    return info


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--ignore_index", type=int, default=255)
    p.add_argument("--scene_id", type=str, default="")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--no_compress", action="store_true")
    p.add_argument("--chunk_size", type=int, default=200000)

    # raw / cleaned / benchmark
    p.add_argument("--label_mode", type=str, default="cleaned", choices=["raw", "cleaned", "benchmark"])
    p.add_argument("--benchmark_csv", type=str, default="")

    args = p.parse_args()

    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)

    benchmark_map: Optional[Dict[str, str]] = None
    if args.label_mode == "benchmark":
        if not args.benchmark_csv:
            raise ValueError("--benchmark_csv is required when --label_mode benchmark")
        benchmark_map = _load_benchmark_map(Path(args.benchmark_csv))

    scenes = sorted([d for d in data_root.iterdir() if d.is_dir()], key=lambda x: x.name)
    if args.scene_id:
        scenes = [s for s in scenes if s.name == args.scene_id]

    label_to_id = _collect_global_label_map(
        scene_dirs=scenes,
        label_mode=args.label_mode,
        benchmark_map=benchmark_map,
    )

    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "label_map.json").open("w", encoding="utf-8") as f:
        json.dump(label_to_id, f, ensure_ascii=False, indent=2)

    print(f"[INFO] label_mode = {args.label_mode}")
    print(f"[INFO] global classes = {len(label_to_id)}")
    print(f"[INFO] saved label map -> {out_dir / 'label_map.json'}")

    all_info: List[Dict[str, Any]] = []
    ok, fail = 0, 0

    for scene in scenes:
        try:
            info = convert_scene(
                scene_dir=scene,
                out_dir=out_dir,
                label_to_id=label_to_id,
                ignore_index=args.ignore_index,
                verbose=args.verbose,
                no_compress=args.no_compress,
                chunk_size=args.chunk_size,
                label_mode=args.label_mode,
                benchmark_map=benchmark_map,
            )
            all_info.append(info)
            print(f"[OK] {scene.name} -> {Path(info['npz_path']).name}")
            ok += 1
        except Exception as e:
            print(f"[FAIL] {scene.name}: {e}")
            fail += 1

    summary = {
        "label_mode": args.label_mode,
        "num_classes": len(label_to_id),
        "ok": ok,
        "fail": fail,
        "scenes": all_info,
    }

    with (out_dir / "convert_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Done. ok={ok} fail={fail}")
    print(f"[INFO] saved summary -> {out_dir / 'convert_summary.json'}")


if __name__ == "__main__":
    main()