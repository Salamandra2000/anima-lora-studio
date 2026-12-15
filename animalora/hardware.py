"""Deteção da GPU: VRAM e precisão suportada (bf16 nas placas recentes, fp16 na T4 do Colab)."""

from __future__ import annotations

import os
import sys
from functools import lru_cache


def in_colab() -> bool:
    return "google.colab" in sys.modules or bool(os.environ.get("COLAB_RELEASE_TAG"))


@lru_cache(maxsize=1)
def gpu_info() -> dict:
    """{'name', 'vram_gb', 'bf16'}. Sem torch/GPU devolve valores seguros."""
    try:
        import torch
        if not torch.cuda.is_available():
            return {"name": None, "vram_gb": None, "bf16": False}
        props = torch.cuda.get_device_properties(0)
        return {"name": props.name, "vram_gb": round(props.total_memory / 1024 ** 3, 1),
                "bf16": bool(torch.cuda.is_bf16_supported())}
    except Exception:
        return {"name": None, "vram_gb": None, "bf16": True}


def precision() -> str:
    forced = os.environ.get("ANIMALORA_PRECISION")
    if forced in ("bf16", "fp16"):
        return forced
    return "bf16" if gpu_info()["bf16"] else "fp16"


def suggested_vram() -> float:
    """VRAM a pôr na app. No PC deixa ~4 GB livres para usares o computador; no Colab usa tudo."""
    v = gpu_info()["vram_gb"]
    if not v:
        return 12.0
    usable = v if in_colab() else v - 4
    return float(max(6, min(48, int(usable // 2 * 2))))
