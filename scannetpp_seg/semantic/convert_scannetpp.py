from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List

import numpy as np

from scannetpp_seg.common.plyio import read_ply_vertices


# Нужна для чтения JSON-файлов и возврата их содержимого в виде словаря Python.
def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


# Нужна, чтобы быстро узнать количество вершин в PLY-файле,
# не читая весь файл целиком.
def _read_ply_vertex_count(path: Path) -> int:
    with path.open("rb") as f:
        if f.readline().decode("utf-8", "replace").strip() != "ply":
            raise ValueError(f"Not a PLY file: {path}")  # проверяем, что это PLY

        vertex_count: Optional[int] = None
        while True:
            line = f.readline()
            if not line:
                raise EOFError(f"Unexpected EOF in PLY header: {path}")

            s = line.decode("utf-8", "replace").strip()

            # Ищем строку вида: element vertex <число>
            if s.startswith("element "):
                _, name, cnt = s.split()[:3]
                if name == "vertex":
                    vertex_count = int(cnt)

            elif s == "end_header":
                break  # закончили читать заголовок

        if vertex_count is None:
            raise ValueError(f"PLY missing vertex element: {path}")

        return vertex_count


# Нужна, чтобы выбрать подходящий PLY-файл,
# у которого число вершин совпадает с длиной segIndices.
def _pick_ply_matching_segments(scans_dir: Path, expected_n: int) -> Path:
    preferred = [
        "mesh_aligned_0.05.semantic.ply",
        "mesh_aligned_0.05_semantic.ply",
        "mesh_aligned_0.05.ply",
        "pc_aligned.ply",
    ]

    # Сначала ищем среди наиболее вероятных имён файлов
    for name in preferred:
        p = scans_dir / name
        if p.exists():
            try:
                if _read_ply_vertex_count(p) == expected_n:
                    return p
            except Exception:
                pass

    # Если не нашли — перебираем все .ply в папке
    candidates = sorted(scans_dir.glob("*.ply"))
    seen: List[Tuple[int, Path]] = []
    for p in candidates:
        try:
            n = _read_ply_vertex_count(p)
            seen.append((n, p))
            if n == expected_n:
                return p
        except Exception:
            continue

    hint = ", ".join([f"{pp.name}:{nn}" for nn, pp in seen[:10]])
    raise ValueError(
        f"No PLY in {scans_dir} matches segIndices length={expected_n}. Seen: {hint}"
    )


# Нужна, чтобы достать из PLY координаты точек (xyz)
# и, если есть, цвета (rgb).
def _extract_xyz_rgb(ply: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    if not all(k in ply for k in ("x", "y", "z")):
        raise ValueError("PLY missing x/y/z properties.")

    # Собираем координаты в массив [N, 3]
    xyz = np.stack([ply["x"], ply["y"], ply["z"]], axis=1).astype(np.float32)

    # Если в файле есть цвета — берём их, иначе заполняем нулями
    if all(k in ply for k in ("red", "green", "blue")):
        rgb = np.stack([ply["red"], ply["green"], ply["blue"]], axis=1)
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    else:
        rgb = np.zeros((xyz.shape[0], 3), dtype=np.uint8)

    return xyz, rgb


# Нужна, чтобы загрузить маску из txt-файла.
# Поддерживает два случая:
# 1) файл уже содержит 0/1 маску длины N
# 2) файл содержит индексы валидных точек
def _load_mask_txt(path: Path, n: int) -> np.ndarray:
    if not path.exists() or path.stat().st_size == 0:
        return np.ones((n,), dtype=np.uint8)  # если файла нет, считаем все точки валидными

    arr = np.loadtxt(str(path), dtype=np.int64)
    if np.size(arr) == 0:
        return np.ones((n,), dtype=np.uint8)

    arr = np.asarray(arr, dtype=np.int64).reshape(-1)

    # Если это уже готовая маска из 0 и 1
    if arr.size == n and arr.min() >= 0 and arr.max() <= 1:
        mask = arr.astype(np.uint8)
        if mask.sum() == 0:
            return np.ones((n,), dtype=np.uint8)
        return mask

    # Иначе считаем, что это список индексов
    mask = np.zeros((n,), dtype=np.uint8)
    idx = arr[(arr >= 0) & (arr < n)]
    mask[idx] = 1

    if mask.sum() == 0:
        return np.ones((n,), dtype=np.uint8)

    return mask


# Нужна, чтобы собрать общий список всех классов по всем сценам
# и назначить каждому классу свой числовой id.
def _collect_global_label_map(scene_dirs: List[Path]) -> Dict[str, int]:
    names = set()

    for scene_dir in scene_dirs:
        anno_path = scene_dir / "scans" / "segments_anno.json"
        if not anno_path.exists():
            continue

        anno = _load_json(anno_path)
        for g in anno.get("segGroups", []):
            names.add(str(g.get("label", "unknown")))

    names = sorted(names)
    return {name: i for i, name in enumerate(names)}


# Нужна, чтобы построить LUT (lookup table):
# по id сегмента быстро получать id класса.
def _build_segment_to_label_lut(
    anno: Dict[str, Any],
    label_to_id: Dict[str, int],
    max_seg_id: int,
    ignore_index: int,
) -> np.ndarray:
    # По умолчанию все сегменты считаются ignore
    lut = np.full((max_seg_id + 1,), ignore_index, dtype=np.int32)

    for g in anno.get("segGroups", []):
        name = str(g.get("label", "unknown"))
        label_id = label_to_id.get(name, ignore_index)

        # Для каждого сегмента из группы записываем его класс
        for seg_id in g.get("segments", []):
            try:
                sid = int(seg_id)
                if 0 <= sid <= max_seg_id:
                    lut[sid] = int(label_id)
            except Exception:
                continue

    return lut


# Нужна, чтобы преобразовать одну сцену:
# прочитать точки, цвета, сегменты, метки и сохранить всё в .npz.
def convert_scene(
    scene_dir: Path,
    out_dir: Path,
    label_to_id: Dict[str, int],
    ignore_index: int,
    verbose: bool,
    no_compress: bool,
) -> Path:
    scans = scene_dir / "scans"
    seg_path = scans / "segments.json"
    anno_path = scans / "segments_anno.json"

    # Проверяем, что нужные файлы существуют
    if not seg_path.exists():
        raise FileNotFoundError(seg_path)
    if not anno_path.exists():
        raise FileNotFoundError(anno_path)

    # Загружаем segIndices — для каждой точки указан id сегмента
    segments = _load_json(seg_path)
    seg_indices = np.asarray(segments.get("segIndices", []), dtype=np.int64)
    if seg_indices.ndim != 1 or seg_indices.size == 0:
        raise ValueError(f"segments.json has empty/invalid segIndices in {scene_dir.name}")

    n = int(seg_indices.size)

    # Подбираем тот PLY, который соответствует числу точек
    ply_path = _pick_ply_matching_segments(scans, n)

    if verbose:
        print(f"[{scene_dir.name}] segIndices={n} -> using {ply_path.name}")

    # Читаем точки и цвета из PLY
    ply = read_ply_vertices(str(ply_path))
    points, colors = _extract_xyz_rgb(ply)
    if points.shape[0] != n:
        raise ValueError(f"Picked {ply_path.name} but N={points.shape[0]} != expected={n}")

    # Загружаем аннотации сегментов и строим соответствие segment -> label
    anno = _load_json(anno_path)
    max_seg_id = int(seg_indices.max()) if seg_indices.size else 0
    seg_to_label = _build_segment_to_label_lut(
        anno=anno,
        label_to_id=label_to_id,
        max_seg_id=max_seg_id,
        ignore_index=ignore_index,
    )

    # Получаем метку для каждой точки через segIndices
    labels = seg_to_label[seg_indices].astype(np.int32)

    # Проверка диапазона меток
    if labels.size:
        valid = labels != ignore_index
        if valid.any():
            mn = int(labels[valid].min())
            mx = int(labels[valid].max())
            if verbose:
                print(f"[{scene_dir.name}] label range = [{mn}, {mx}]")
            if mn < 0 or mx >= len(label_to_id):
                raise ValueError(
                    f"Label range [{mn},{mx}] out of bounds for num_classes={len(label_to_id)}"
                )

    # По умолчанию считаем все точки валидными
    mask = np.ones((n,), dtype=np.uint8)

    # Если нашли mask.txt — загружаем маску
    for mask_name in (
        "mesh_aligned_0.05.mask.txt",
        "mesh_aligned_0.05_mask.txt",
        "pc_aligned_mask.txt",
    ):
        mp = scans / mask_name
        if mp.exists():
            mask = _load_mask_txt(mp, n)
            break

    # Сохраняем результат в npz
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{scene_dir.name}.npz"

    if no_compress:
        np.savez(str(out_path), points=points, colors=colors, labels=labels, mask=mask)
    else:
        np.savez_compressed(str(out_path), points=points, colors=colors, labels=labels, mask=mask)

    return out_path


# Главная функция:
# читает аргументы командной строки, проходит по сценам
# и запускает их конвертацию.
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--ignore_index", type=int, default=255)
    p.add_argument("--scene_id", type=str, default="")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--no_compress", action="store_true")
    args = p.parse_args()

    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)

    # Собираем список сцен
    scenes = sorted([d for d in data_root.iterdir() if d.is_dir()], key=lambda x: x.name)

    # Если указана конкретная сцена — оставляем только её
    if args.scene_id:
        scenes = [s for s in scenes if s.name == args.scene_id]

    # Создаём глобальную карту классов
    label_to_id = _collect_global_label_map(scenes)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Сохраняем label map в json
    with (out_dir / "label_map.json").open("w", encoding="utf-8") as f:
        json.dump(label_to_id, f, ensure_ascii=False, indent=2)

    print(f"[INFO] global classes = {len(label_to_id)}")
    print(f"[INFO] saved label map -> {out_dir / 'label_map.json'}")

    ok, fail = 0, 0

    # Обрабатываем сцены по одной
    for scene in scenes:
        try:
            outp = convert_scene(
                scene_dir=scene,
                out_dir=out_dir,
                label_to_id=label_to_id,
                ignore_index=args.ignore_index,
                verbose=args.verbose,
                no_compress=args.no_compress,
            )
            print(f"[OK] {scene.name} -> {outp.name}")
            ok += 1
        except Exception as e:
            print(f"[FAIL] {scene.name}: {e}")
            fail += 1

    print(f"Done. ok={ok} fail={fail}")


# Точка входа:
# код внутри main() выполнится только при прямом запуске файла.
if __name__ == "__main__":
    main()