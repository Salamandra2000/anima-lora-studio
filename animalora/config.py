"""Caminhos e fontes dos modelos. Tudo pode ser alterado por variáveis de ambiente."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

APP_HOME = Path(os.environ.get("ANIMALORA_HOME", Path(__file__).resolve().parent.parent))
MODELS_DIR = Path(os.environ.get("ANIMALORA_MODELS", APP_HOME / "models"))
PROJECTS_DIR = Path(os.environ.get("ANIMALORA_PROJECTS", APP_HOME / "projects"))
SD_SCRIPTS_DIR = Path(os.environ.get("ANIMALORA_SD_SCRIPTS", APP_HOME / "sd-scripts"))

# Versão do sd-scripts com suporte a Anima (v0.10.1 ou superior).
SD_SCRIPTS_REPO = "https://github.com/kohya-ss/sd-scripts.git"
# Versão testada com esta app (a mesma instalada no PC de desenvolvimento). "main" para a mais recente.
SD_SCRIPTS_REF = os.environ.get("ANIMALORA_SD_SCRIPTS_REF", "88ff6b5391e89822d0463df8769591273d0d28b1")


@dataclass(frozen=True)
class ModelFile:
    key: str            # nome interno
    repo: str           # repositório no Hugging Face
    pattern: str        # parte do nome do ficheiro a procurar no repo
    local_name: str     # nome com que fica guardado em MODELS_DIR
    approx_gb: float


MODEL_FILES = [
    ModelFile("dit", "circlestone-labs/Anima", "anima-base-v1.0", "anima-base-v1.0.safetensors", 3.9),
    ModelFile("qwen3", "circlestone-labs/Anima", "qwen_3_06b_base", "qwen_3_06b_base.safetensors", 1.2),
    ModelFile("vae", "circlestone-labs/Anima", "qwen_image_vae", "qwen_image_vae.safetensors", 0.25),
]

TAGGER_REPO = "SmilingWolf/wd-eva02-large-tagger-v3"

USER_AGENT = "AnimaLoRAStudio/0.1 (+local LoRA trainer; contact: set ANIMALORA_CONTACT)"


def model_path(key: str) -> Path:
    for m in MODEL_FILES:
        if m.key == key:
            return MODELS_DIR / m.local_name
    raise KeyError(key)


SETTINGS_FILE = APP_HOME / "settings.json"


def load_settings() -> dict:
    """Definições locais (ex.: conta do Gelbooru), guardadas só neste PC."""
    try:
        return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}


def save_settings(**values) -> None:
    data = load_settings()
    data.update({k: v for k, v in values.items() if v})
    SETTINGS_FILE.write_text(json.dumps(data, indent=1), encoding="utf-8")
