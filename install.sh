#!/usr/bin/env bash
# Instalação em Linux. Precisa de Python 3.10+ e de uma GPU NVIDIA com drivers instalados.
set -e
cd "$(dirname "$0")"
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
# PyTorch com CUDA (ajusta a versão do CUDA à tua placa se for preciso). Precisa de PyTorch 2.5+.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[ui,server]"
animalora setup
echo "Instalado. Para abrir: source venv/bin/activate && animalora ui"
