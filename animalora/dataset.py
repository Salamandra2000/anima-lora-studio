"""Limpeza do dataset: validar imagens, tirar transparência, detetar duplicados e baixa resolução."""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


@dataclass
class DatasetReport:
    kept: list[Path] = field(default_factory=list)
    removed: dict[str, str] = field(default_factory=dict)   # nome -> motivo
    warnings: dict[str, str] = field(default_factory=dict)  # nome -> aviso

    def summary(self) -> str:
        s = f"{len(self.kept)} imagens válidas, {len(self.removed)} removidas."
        if self.warnings:
            s += f" {len(self.warnings)} com avisos."
        return s


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXT and p.is_file())


def dhash(img: Image.Image, size: int = 8) -> int:
    """Hash perceptual simples (difference hash): imagens quase iguais dão hashes próximos."""
    g = img.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    px = list(g.tobytes())
    bits = 0
    for row in range(size):
        for col in range(size):
            left = px[row * (size + 1) + col]
            right = px[row * (size + 1) + col + 1]
            bits = (bits << 1) | (left > right)
    return bits


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def _flatten_alpha(img: Image.Image) -> Image.Image:
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        return bg
    return img.convert("RGB")


def prepare_dataset(src: Path, dst: Path, min_short_side: int = 512, warn_short_side: int = 768,
                    dup_threshold: int = 4) -> DatasetReport:
    """Copia as imagens válidas de `src` para `dst` (RGB, sem duplicados).

    Ficheiros de metadados com o mesmo nome (.danbooru.json, .txt) vêm atrás.
    """
    dst.mkdir(parents=True, exist_ok=True)
    report = DatasetReport()
    hashes: list[tuple[int, str]] = []
    for path in list_images(src):
        try:
            with Image.open(path) as im:
                im.load()
                img = _flatten_alpha(im)
        except Exception as exc:
            report.removed[path.name] = f"ficheiro inválido ({exc.__class__.__name__})"
            continue
        w, h = img.size
        if min(w, h) < min_short_side:
            report.removed[path.name] = f"resolução muito baixa ({w}x{h})"
            continue
        hsh = dhash(img)
        dup = next((name for other, name in hashes if hamming(hsh, other) <= dup_threshold), None)
        if dup:
            report.removed[path.name] = f"duplicada de {dup}"
            continue
        hashes.append((hsh, path.name))
        if min(w, h) < warn_short_side:
            report.warnings[path.name] = f"resolução baixa ({w}x{h})"
        if max(w, h) / min(w, h) > 2.5:
            report.warnings[path.name] = "proporção muito alongada"

        out = dst / (path.stem + ".png" if path.suffix.lower() in {".webp", ".bmp"} else path.name)
        if out.suffix.lower() == ".png" or img.mode != im.mode:
            img.save(out)
        else:
            shutil.copy2(path, out)
        for side in (path.with_suffix(".danbooru.json"), path.with_suffix(".txt")):
            if side.exists():
                shutil.copy2(side, out.with_name(out.stem + side.name[len(path.stem):]))
        report.kept.append(out)
    return report
