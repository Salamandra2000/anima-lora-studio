@echo off
REM Instalação em Windows. Precisa de Python 3.10+ (python.org) e de uma GPU NVIDIA.
cd /d "%~dp0"
python -m venv venv
call venv\Scripts\activate.bat
python -m pip install --upgrade pip
REM PyTorch com CUDA. Precisa de PyTorch 2.5+.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[ui,server]"
animalora setup
echo Instalado. Para abrir: run.bat
pause
