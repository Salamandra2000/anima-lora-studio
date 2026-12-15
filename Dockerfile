# Imagem para a versão web (worker com GPU). Os modelos ficam dentro da imagem.
FROM pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY . /app
RUN pip install --no-cache-dir -e ".[server,gpu]" && animalora setup
ENV ANIMALORA_PROJECTS=/data/projects
EXPOSE 8000
CMD ["animalora", "serve", "--host", "0.0.0.0", "--port", "8000"]
