"""Auto-tagging com o WD EVA02-Large Tagger v3 (ONNX), para imagens próprias."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image

from . import config
from .captions import TagSet, normalize_tag

GENERAL, CHARACTER, RATING = 0, 4, 9
RATING_MAP = {"general": "g", "sensitive": "s", "questionable": "q", "explicit": "e"}


class WDTagger:
    def __init__(self, repo: str = config.TAGGER_REPO, model_dir: Path | None = None,
                 general_threshold: float = 0.35, character_threshold: float = 0.85):
        import onnxruntime as ort

        if model_dir is None:
            from huggingface_hub import hf_hub_download
            model_path = Path(hf_hub_download(repo, "model.onnx"))
            tags_path = Path(hf_hub_download(repo, "selected_tags.csv"))
        else:
            model_path, tags_path = model_dir / "model.onnx", model_dir / "selected_tags.csv"
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                     if p in ort.get_available_providers()]
        self.session = ort.InferenceSession(str(model_path), providers=providers)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.size = int(inp.shape[1])  # NHWC
        with open(tags_path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.names = [r["name"] for r in rows]
        self.cats = np.array([int(r["category"]) for r in rows])
        self.gt, self.ct = general_threshold, character_threshold

    def _prep(self, img: Image.Image) -> np.ndarray:
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        bg.alpha_composite(img)
        img = bg.convert("RGB")
        side = max(img.size)
        sq = Image.new("RGB", (side, side), (255, 255, 255))
        sq.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
        sq = sq.resize((self.size, self.size), Image.Resampling.BICUBIC)
        arr = np.asarray(sq, dtype=np.float32)[:, :, ::-1]  # RGB -> BGR, valores 0-255
        return arr

    def tag_images(self, paths: list[Path], batch: int = 8) -> list[TagSet]:
        out: list[TagSet] = []
        for i in range(0, len(paths), batch):
            chunk = paths[i:i + batch]
            x = np.stack([self._prep(Image.open(p)) for p in chunk])
            probs = self.session.run(None, {self.input_name: x})[0]
            for pr in probs:
                out.append(self._to_tagset(pr))
        return out

    def _to_tagset(self, pr: np.ndarray) -> TagSet:
        rating_idx = np.where(self.cats == RATING)[0]
        rating = self.names[rating_idx[np.argmax(pr[rating_idx])]] if len(rating_idx) else None
        gen = [(self.names[i], pr[i]) for i in np.where((self.cats == GENERAL) & (pr >= self.gt))[0]]
        gen.sort(key=lambda t: -t[1])
        chars = [self.names[i] for i in np.where((self.cats == CHARACTER) & (pr >= self.ct))[0]]
        return TagSet(
            general=[normalize_tag(n) for n, _ in gen],
            character=[normalize_tag(c) for c in chars],
            rating=RATING_MAP.get(rating or "", None),
        )
