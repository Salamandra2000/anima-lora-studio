"""Descarrega e verifica os modelos (DiT Anima, text encoder Qwen3, VAE) e o sd-scripts.

Na versão desktop isto corre na primeira execução, para o utilizador os modelos
parecem "embutidos". Na versão web corre ao construir a imagem Docker.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

from . import config

Progress = Callable[[str], None]


def models_status() -> dict[str, bool]:
    return {m.key: config.model_path(m.key).exists() for m in config.MODEL_FILES}


def _find_repo_file(repo: str, pattern: str) -> str:
    from huggingface_hub import list_repo_files

    files = [f for f in list_repo_files(repo) if pattern in f and f.endswith(".safetensors")]
    if not files:
        raise FileNotFoundError(f"Nenhum ficheiro com '{pattern}' em {repo}")
    # Prefere o ficheiro dentro de split_files/ (formato ComfyUI) e o nome mais curto.
    files.sort(key=lambda f: (not f.startswith("split_files/"), len(f)))
    return files[0]


def download_models(progress: Progress = print) -> None:
    from huggingface_hub import hf_hub_download

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for m in config.MODEL_FILES:
        dest = config.model_path(m.key)
        if dest.exists():
            progress(f"✔ {m.local_name} já existe")
            continue
        remote = _find_repo_file(m.repo, m.pattern)
        progress(f"⬇ A descarregar {remote} (~{m.approx_gb} GB)…")
        cached = hf_hub_download(m.repo, remote)
        shutil.copy2(cached, dest)
        progress(f"✔ {m.local_name}")
    lic = config.MODELS_DIR / "ANIMA_LICENSE.md"
    if not lic.exists():
        try:
            shutil.copy2(hf_hub_download("circlestone-labs/Anima", "LICENSE.md"), lic)
        except Exception as exc:  # a licença não deve bloquear o setup
            progress(f"⚠ Não foi possível copiar a licença: {exc}")


def install_sd_scripts(progress: Progress = print) -> None:
    target = config.SD_SCRIPTS_DIR
    if not (target / "anima_train_network.py").exists():
        progress("⬇ A clonar sd-scripts…")
        subprocess.check_call(["git", "clone", config.SD_SCRIPTS_REPO, str(target)])
        if config.SD_SCRIPTS_REF != "main":
            subprocess.check_call(["git", "checkout", config.SD_SCRIPTS_REF], cwd=target)
    if not (target / "anima_train_network.py").exists():
        raise RuntimeError("Esta versão do sd-scripts não tem anima_train_network.py (precisa de v0.10.1+)")
    progress("📦 A instalar dependências do sd-scripts…")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], cwd=target)


def ensure_ready() -> list[str]:
    """Devolve a lista do que falta para poder treinar (vazia = tudo pronto)."""
    missing = [k for k, ok in models_status().items() if not ok]
    if not (Path(config.SD_SCRIPTS_DIR) / "anima_train_network.py").exists():
        missing.append("sd-scripts")
    return missing
