from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, BinaryIO, Any, Optional
import struct
import numpy as np


# Сопоставление типов PLY -> типов NumPy:
# например, "float" в PLY станет "f4" (float32) в NumPy
_PLY_DTYPE_MAP = {
    "char": ("i1", 1),
    "int8": ("i1", 1),
    "uchar": ("u1", 1),
    "uint8": ("u1", 1),
    "short": ("i2", 2),
    "int16": ("i2", 2),
    "ushort": ("u2", 2),
    "uint16": ("u2", 2),
    "int": ("i4", 4),
    "int32": ("i4", 4),
    "uint": ("u4", 4),
    "uint32": ("u4", 4),
    "float": ("f4", 4),
    "float32": ("f4", 4),
    "double": ("f8", 8),
    "float64": ("f8", 8),
}


@dataclass(frozen=True)
class PlyHeader:
    # Хранит основную информацию из заголовка PLY:
    # формат файла, число вершин и список свойств вершин
    fmt: str
    vertex_count: int
    properties: List[Tuple[str, str]]  # (тип, имя свойства)


def _readline(f: BinaryIO) -> str:
    # Безопасно читает строку из бинарного файла и декодирует в текст
    line = f.readline()
    if not line:
        raise EOFError("Unexpected EOF while reading PLY header.")
    return line.decode("utf-8", errors="replace").rstrip("\n").rstrip("\r")


def read_ply_vertices(path: str) -> Dict[str, np.ndarray]:
    """
    Читает вершины из PLY и возвращает словарь:
    {имя_свойства: np.ndarray}
    Например: x, y, z, red, green, blue, nx, ny, nz, label
    """
    with open(path, "rb") as f:
        first = _readline(f).strip()
        if first != "ply":
            raise ValueError(f"Not a PLY file: {path}")  # проверяем, что это действительно PLY

        fmt: Optional[str] = None
        vertex_count: Optional[int] = None
        props: List[Tuple[str, str]] = []
        in_vertex = False

        # Разбираем заголовок файла:
        # формат (ascii/binary), количество vertex и их свойства
        while True:
            line = _readline(f).strip()

            if line.startswith("format "):
                fmt = line.split()[1]
                if fmt not in ("ascii", "binary_little_endian"):
                    raise ValueError(f"Unsupported PLY format: {fmt} in {path}")

            elif line.startswith("element "):
                parts = line.split()
                elem_name = parts[1]
                count = int(parts[2])

                # Нас интересует только секция vertex
                in_vertex = (elem_name == "vertex")
                if in_vertex:
                    vertex_count = count
                else:
                    in_vertex = False

            elif line.startswith("property ") and in_vertex:
                parts = line.split()

                # list-свойства не поддерживаются для vertex
                if parts[1] == "list":
                    raise ValueError("List properties are not supported for vertex element.")

                dtype_name = parts[1]
                prop_name = parts[2]

                if dtype_name not in _PLY_DTYPE_MAP:
                    raise ValueError(f"Unsupported property dtype '{dtype_name}' in {path}")

                props.append((dtype_name, prop_name))  # сохраняем тип и имя свойства

            elif line == "end_header":
                break  # конец заголовка

        if fmt is None or vertex_count is None:
            raise ValueError(f"Invalid PLY header in {path}")

        header = PlyHeader(fmt=fmt, vertex_count=vertex_count, properties=props)

        # =========================
        # Чтение ASCII PLY
        # =========================
        if header.fmt == "ascii":
            data: Dict[str, List[Any]] = {name: [] for _, name in header.properties}

            for _ in range(header.vertex_count):
                line = _readline(f).strip()
                if not line:
                    continue

                values = line.split()
                if len(values) < len(header.properties):
                    raise ValueError(f"Malformed ASCII PLY vertex line in {path}")

                # Каждое значение приводим к нужному типу
                for (dtype_name, prop_name), v in zip(header.properties, values):
                    np_dtype = np.dtype(_PLY_DTYPE_MAP[dtype_name][0])
                    data[prop_name].append(np_dtype.type(v))

            # Превращаем списки в numpy-массивы
            out: Dict[str, np.ndarray] = {k: np.asarray(v) for k, v in data.items()}
            return out

        # =========================
        # Чтение binary_little_endian PLY
        # =========================
        out_arrays: Dict[str, np.ndarray] = {}
        dtypes = []

        # Формируем составной dtype NumPy, чтобы разом прочитать все поля вершины
        for dtype_name, prop_name in header.properties:
            np_dtype_str, _ = _PLY_DTYPE_MAP[dtype_name]
            dtypes.append((prop_name, np_dtype_str))

        compound = np.dtype(dtypes)

        # Считываем сразу весь блок данных вершин
        raw = f.read(header.vertex_count * compound.itemsize)
        if len(raw) != header.vertex_count * compound.itemsize:
            raise EOFError(f"Unexpected EOF while reading binary vertices: {path}")

        arr = np.frombuffer(raw, dtype=compound, count=header.vertex_count)

        # Разбиваем составной массив в словарь по именам полей
        for name in arr.dtype.names:
            out_arrays[name] = arr[name].copy()

        return out_arrays


def write_ply_vertices(
    path: str,
    vertices: np.ndarray,
    colors: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
) -> None:
    """
    Записывает ASCII PLY:
    обязательно x, y, z
    опционально rgb
    опционально label
    """
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("vertices must be [N,3]")  # ожидаем массив координат [N, 3]

    n = vertices.shape[0]

    have_rgb = colors is not None
    have_lbl = labels is not None

    if have_rgb:
        if colors.shape != (n, 3):
            raise ValueError("colors must be [N,3]")

        # Ограничиваем значения в диапазоне 0..255 и переводим в uint8
        colors_u8 = np.clip(colors, 0, 255).astype(np.uint8)

    if have_lbl:
        if labels.shape != (n,):
            raise ValueError("labels must be [N]")

    with open(path, "w", encoding="utf-8") as f:
        # Пишем заголовок PLY
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {n}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")

        if have_rgb:
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        if have_lbl:
            f.write("property int label\n")

        f.write("end_header\n")

        # Дальше построчно пишем вершины.
        # Формат строки зависит от того, есть ли цвета и/или метки.
        if have_rgb and have_lbl:
            for i in range(n):
                x, y, z = vertices[i]
                r, g, b = colors_u8[i]
                f.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)} {int(labels[i])}\n")

        elif have_rgb:
            for i in range(n):
                x, y, z = vertices[i]
                r, g, b = colors_u8[i]
                f.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}\n")

        elif have_lbl:
            for i in range(n):
                x, y, z = vertices[i]
                f.write(f"{x:.6f} {y:.6f} {z:.6f} {int(labels[i])}\n")

        else:
            for i in range(n):
                x, y, z = vertices[i]
                f.write(f"{x:.6f} {y:.6f} {z:.6f}\n")