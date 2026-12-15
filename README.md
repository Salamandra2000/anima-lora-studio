# Anima LoRA Studio (protótipo v0.1)

App que treina LoRAs de **personagem** e de **estilo** para o modelo **Anima** (CircleStone Labs), com as settings escolhidas automaticamente.

## O que já faz

| Passo | Módulo | Estado |
|---|---|---|
| Descarregar modelos (DiT, Qwen3, VAE) + sd-scripts | `models.py` | ✅ |
| Download por nome da personagem (Danbooru + Gelbooru opcional) com filtros | `scraper/` | ✅ testado com dados falsos |
| Imagens próprias | `pipeline.py` | ✅ |
| Limpeza: duplicados, baixa resolução, transparência | `dataset.py` | ✅ |
| Auto-tag de todas as imagens (WD EVA02-Large v3), juntando às tags do site | `tagger.py` | ✅ precisa de testar na tua máquina |
| Frequência de tags, procurar/substituir, lista negra | `pipeline.py` | ✅ |
| LoRA gravada a cada época + 3 imagens de exemplo | `trainer.py` | ✅ |
| Tags finais para gerar a personagem/estilo | `pipeline.prompt_card` | ✅ separador 6 |
| Legendas no formato Anima (regras de personagem/estilo) | `captions.py` | ✅ |
| Motor de auto-settings | `autosettings.py` | ✅ valores iniciais, a calibrar |
| Configs sd-scripts + treino | `trainer.py` | ✅ precisa de testar na tua GPU |
| Escolha automática do melhor checkpoint | `evaluator.py` | ✅ personagens; estilos ainda manual |
| Interface (desktop) | `ui.py` (Gradio) | ✅ |
| API (web) | `server.py` (FastAPI) | ✅ fila simples em memória |

## Instalar

Precisas de Python 3.10+, uma GPU NVIDIA (testes pensados para 16 GB) e cerca de 15 GB livres.

- **Windows:** `install.bat`, depois `run.bat`
- **Linux:** `bash install.sh`, depois `source venv/bin/activate && animalora ui`

O `animalora setup` (corre no instalador) clona o sd-scripts e descarrega os modelos do Hugging Face (~5,5 GB).

## Colab (para quem não tem GPU)

O notebook `AnimaLoRA_Colab.ipynb` corre a app no Google Colab. A GPU é detetada sozinha
(fp16 na T4 grátis, bf16 nas do Colab Pro) e os modelos, projetos e LoRAs ficam no Google Drive
de quem usa, na pasta `AnimaLoRA`. As instruções para quem recebe estão no topo do notebook.

### Enviar o código para o GitHub privado (uma vez)

Abre o PowerShell na pasta da app e corre :

```
git config --global user.name "O teu nome"
git config --global user.email "o_teu_email@exemplo.com"
git init
git add .
git commit -m "Anima LoRA Studio"
git branch -M main
git remote add origin https://github.com/Salamandra2000/anima-lora-studio.git
git push -u origin main
```

Da primeira vez abre-se uma janela para entrares no GitHub. O `.gitignore` deixa de fora
modelos, projetos, `venv`, `sd-scripts`, `settings.json` e `run_token.bat`.

Para enviar atualizações depois: `git add .`, `git commit -m "atualização"`, `git push`.

### Dar acesso a um amigo

1. No repositório: *Settings → Collaborators → Add people* → o utilizador GitHub dele.
2. Envia-lhe o notebook: abre-o no Colab (*File → Upload notebook*), põe o teu utilizador na célula 3,
   guarda (*File → Save a copy in Drive*) e partilha-o só com o email dele.
3. Ele segue as instruções no topo do notebook (token só de leitura + secret `GITHUB_TOKEN`).

## Usar

**Interface:** `animalora ui` abre no browser. Segue os separadores 1 → 5.

**Linha de comandos:**

```bash
animalora find "frieren"                                   # mostra as tags de personagem
animalora auto frieren --kind character --download frieren --vram 16
animalora auto aguarela --kind style --images ./minhas_imgs --vram 16 --no-train
```

`--no-train` só prepara o dataset e gera as configs em `projects/<nome>/config/`, para veres antes de treinar.

**API (web):** `animalora serve`, documentação em `http://127.0.0.1:8000/docs`.

## Regras de conteúdo do download (fixas)

- Só ratings *general* e *sensitive*. Nunca *questionable* nem *explicit*.
- Posts *sensitive* com tags que indiquem menor são sempre rejeitados.
- Só posts **solo** com uma única personagem, lado menor ≥ 768 px, sem banda desenhada/esboços/marcas de água, no máximo 3 por artista.

Para juntar o **Gelbooru**, cria conta grátis em gelbooru.com → My Account → Options → API Access Credentials, e põe o User ID e a API key na app.

Se tiveres conta no Danbooru, passa `DanbooruClient(login=..., api_key=...)` para pedidos mais rápidos. Muda `USER_AGENT` em `config.py` para algo teu.

## Primeiros testes a fazer na tua máquina

1. `animalora setup`. Confirma que os 3 modelos ficam em `models/`.
2. `animalora auto teste --kind character --download frieren --count 30 --no-train`. Vê as imagens em `projects/teste/dataset/` e as legendas `.txt`.
3. Abre `projects/teste/config/train.toml`, confirma os caminhos, e treina: `animalora ui` → separador 5.
4. Se o sd-scripts se queixar de algum argumento (os nomes podem mudar entre versões), ajusta `build_train_args` em `trainer.py`.

## Testes

```bash
pip install -e ".[dev,ui,server]"
pytest
```

## Licença do modelo

O Anima está sob a **CircleStone Labs Non-Commercial License**. Uma versão paga desta app, ou um serviço web pago, precisa de licença comercial (tdrussell@circlestone.ai). Inclui sempre `models/ANIMA_LICENSE.md` e a menção "Built on NVIDIA Cosmos".
