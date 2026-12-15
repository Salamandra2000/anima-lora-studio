"""Gera as configs do sd-scripts (dataset TOML + args TOML + prompts de amostra) e lança o treino."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

from . import config
from .autosettings import LoraKind, TrainingPlan
from .hardware import precision


# ---------------------------------------------------------------- TOML mínimo
def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    s = str(v).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{s}"'


def to_toml(data: dict) -> str:
    """Serializa dicts simples e listas de tabelas ([[datasets]]) para TOML."""
    lines: list[str] = []

    def emit(table: dict, prefix: str) -> None:
        scalars = {k: v for k, v in table.items()
                   if not isinstance(v, dict) and not (isinstance(v, list) and v and isinstance(v[0], dict))}
        for k, v in scalars.items():
            if v is not None:
                lines.append(f"{k} = {_toml_value(v)}")
        for k, v in table.items():
            name = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                lines.append(f"\n[{name}]")
                emit(v, name)
            elif isinstance(v, list) and v and isinstance(v[0], dict):
                for item in v:
                    lines.append(f"\n[[{name}]]")
                    emit(item, name)

    emit(data, "")
    return "\n".join(lines).strip() + "\n"


# ---------------------------------------------------------------- prompts
@dataclass
class SamplePrompt:
    kind: str   # target | generalization | preservation
    prompt: str


NEGATIVE = "worst quality, low quality, blurry, jpeg artifacts, watermark, signature, artist name, logo, text"


def sample_prompts(kind: LoraKind, trigger: str, class_words: list[str]) -> list[SamplePrompt]:
    cls = ", ".join(w for w in class_words if w not in ("1girl", "1boy", "1other"))
    q = "masterpiece, best quality, safe"
    if kind is LoraKind.CHARACTER:
        subj = f"{trigger}, 1boy, solo" if "1boy" in class_words else f"{trigger}, 1girl, solo"
        if cls:
            subj += f", {cls}"
        return [
            SamplePrompt("target", f"{q}, {subj}, upper body, looking at viewer, smile, simple background"),
            SamplePrompt("target", f"{q}, {subj}, cowboy shot, standing, outdoors, day"),
            SamplePrompt("generalization", f"{q}, {subj}, full body, wearing a red kimono, festival at night, lanterns"),
        ]
    if kind is LoraKind.STYLE:
        return [
            SamplePrompt("target", f"{q}, {trigger}. A girl with long hair standing in a flower field, wind, sunlight."),
            SamplePrompt("target", f"{q}, {trigger}. A quiet city street at dusk with a cat on a wall."),
            SamplePrompt("generalization", f"{q}, {trigger}. An old knight resting beside a campfire in the mountains."),
        ]
    if kind is LoraKind.POSE:
        return [
            SamplePrompt("target", f"{q}, {trigger}, 1girl, solo, long hair, school uniform, simple background"),
            SamplePrompt("target", f"{q}, {trigger}, 1boy, solo, short hair, jacket, outdoors"),
            SamplePrompt("generalization", f"{q}, {trigger}, 1girl, solo, armor, fantasy, castle"),
        ]
    return [
        SamplePrompt("target", f"{q}, {trigger}, 1girl, solo"),
        SamplePrompt("target", f"{q}, {trigger}, 1girl, solo, outdoors, day"),
        SamplePrompt("generalization", f"{q}, {trigger}, 1boy, solo, city street, night"),
    ]


def write_prompt_file(prompts: list[SamplePrompt], path: Path, res: int = 1024, seed: int = 42) -> None:
    # Sintaxe de prompts do sd-scripts: --n negativo, --w/--h tamanho, --s passos, --l CFG, --d seed
    lines = [f"{p.prompt} --n {NEGATIVE} --w {res} --h {res} --s 30 --l 4.5 --d {seed}" for p in prompts]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.with_suffix(".json").write_text(json.dumps([p.__dict__ for p in prompts], indent=1))


# ---------------------------------------------------------------- configs
def build_dataset_config(plan: TrainingPlan, image_dir: Path) -> dict:
    shuffle = plan.shuffle_caption and not plan.cache_text_encoder
    tag_dropout = 0.0 if plan.cache_text_encoder else plan.caption_tag_dropout_rate
    datasets = []
    for res in plan.resolutions:
        datasets.append({
            "resolution": [res, res],
            "batch_size": plan.batch_size,
            "enable_bucket": True,
            "bucket_reso_steps": 64,
            "min_bucket_reso": 256,
            "max_bucket_reso": 2048,
            "bucket_no_upscale": True,
            "subsets": [{
                "image_dir": str(image_dir),
                "caption_extension": ".txt",
                "num_repeats": plan.repeats,
                "shuffle_caption": shuffle,
                "keep_tokens": plan.keep_tokens,
                "caption_dropout_rate": plan.caption_dropout_rate,
                "caption_tag_dropout_rate": tag_dropout,
                "flip_aug": plan.flip_aug,
                "color_aug": False,
            }],
        })
    return {"general": {"caption_extension": ".txt"}, "datasets": datasets}


def build_train_args(plan: TrainingPlan, dataset_toml: Path, out_dir: Path, name: str,
                     prompt_file: Path | None, sample_every: bool = True) -> dict:
    args = {
        "pretrained_model_name_or_path": str(config.model_path("dit")),
        "qwen3": str(config.model_path("qwen3")),
        "vae": str(config.model_path("vae")),
        "dataset_config": str(dataset_toml),
        "output_dir": str(out_dir),
        "output_name": name,
        "save_model_as": "safetensors",
        "network_module": "networks.lora_anima",
        "network_dim": plan.rank,
        "network_alpha": plan.alpha,
        "network_train_unet_only": True,   # o text encoder fica congelado
        # o LLM adapter não é treinado (train_llm_adapter vem desligado por defeito no sd-scripts)
        "learning_rate": plan.learning_rate,
        "optimizer_type": plan.optimizer,
        "optimizer_args": ["weight_decay=0.01", "betas=0.9,0.99"],
        "lr_scheduler": plan.lr_scheduler,
        "lr_warmup_steps": max(0, int(plan.max_train_steps * 0.05)),
        "max_train_epochs": plan.epochs,
        "save_every_n_epochs": plan.save_every_n_epochs,
        "timestep_sampling": plan.timestep_sampling,
        "sigmoid_scale": plan.sigmoid_scale,
        "discrete_flow_shift": plan.discrete_flow_shift,
        "mixed_precision": precision(),   # bf16; fp16 em GPUs sem bf16 (ex.: T4 do Colab grátis)
        "save_precision": precision(),
        "cache_latents": True,
        "cache_latents_to_disk": True,
        "cache_text_encoder_outputs": plan.cache_text_encoder,
        "cache_text_encoder_outputs_to_disk": plan.cache_text_encoder,
        "vae_chunk_size": 64,
        "vae_disable_cache": True,
        "gradient_checkpointing": plan.gradient_checkpointing,
        "max_data_loader_n_workers": 2,
        "persistent_data_loader_workers": True,
        "seed": 42,
        "logging_dir": str(out_dir / "logs"),
    }
    if plan.blocks_to_swap:
        args["blocks_to_swap"] = plan.blocks_to_swap
    if prompt_file and sample_every:
        args["sample_prompts"] = str(prompt_file)
        args["sample_every_n_epochs"] = plan.sample_every_n_epochs
        args["sample_sampler"] = "euler_a"
    return args


def write_configs(project_dir: Path, name: str, plan: TrainingPlan, kind: LoraKind,
                  trigger: str, class_words: list[str]) -> dict[str, Path]:
    cfg_dir = project_dir / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    out_dir = project_dir / "output"
    out_dir.mkdir(exist_ok=True)
    ds = cfg_dir / "dataset.toml"
    ds.write_text(to_toml(build_dataset_config(plan, project_dir / "dataset")), encoding="utf-8")
    prompts = cfg_dir / "sample_prompts.txt"
    write_prompt_file(sample_prompts(kind, trigger, class_words), prompts)
    tr = cfg_dir / "train.toml"
    tr.write_text(to_toml(build_train_args(plan, ds, out_dir, name, prompts)), encoding="utf-8")
    return {"dataset": ds, "train": tr, "prompts": prompts, "output": out_dir}


def train_command(train_toml: Path) -> list[str]:
    script = Path(config.SD_SCRIPTS_DIR) / "anima_train_network.py"
    return [sys.executable, "-m", "accelerate.commands.launch", "--num_cpu_threads_per_process", "1",
            "--mixed_precision", precision(), str(script), "--config_file", str(train_toml)]


# ---------------------------------------------------------------- execução
PROGRESS_RE = re.compile(r"steps:\s*\d+%.*?\|\s*(\d+)/(\d+)")
LOSS_RE = re.compile(r"avr_loss=([\d.]+)")


def parse_progress(line: str) -> tuple[int, int, float | None] | None:
    m = PROGRESS_RE.search(line)
    if not m:
        return None
    lm = LOSS_RE.search(line)
    loss = float(lm.group(1)) if lm else None
    return int(m.group(1)), int(m.group(2)), loss


class TrainingError(RuntimeError):
    def __init__(self, message: str, log_path: Path, tail: list[str]):
        super().__init__(message)
        self.log_path, self.tail = log_path, tail


def explain_error(lines: list[str]) -> str | None:
    """Traduz os erros mais comuns do sd-scripts para português."""
    text = "\n".join(lines[-80:])
    hints = [
        ("CUDA out of memory", "Falta de VRAM: no separador 1 baixa a VRAM (ex.: 12 → 8) ou fecha jogos/browser."),
        ("OutOfMemoryError", "Falta de VRAM: no separador 1 baixa a VRAM (ex.: 12 → 8) ou fecha jogos/browser."),
        ("No module named", "Falta uma biblioteca: corre de novo o install.bat."),
        ("bitsandbytes", "Problema com o bitsandbytes (optimizador 8-bit): corre de novo o install.bat."),
        ("FileNotFoundError", "Um ficheiro não foi encontrado: confirma que os modelos estão na pasta models."),
        ("loss is nan", "A loss ficou NaN: atualiza o PyTorch para 2.5 ou superior."),
        ("cannot be used", "Combinação de opções que o sd-scripts não aceita (vê a linha acima)."),
        ("UnicodeEncodeError", "Problema de codificação de texto do Windows: atualiza a app (já corrigido)."),
    ]
    for key, msg in hints:
        if key.lower() in text.lower():
            return msg
    return None


def run_training(train_toml: Path, on_line: Callable[[str], None] | None = None,
                 log_path: Path | None = None) -> Iterator[tuple[int, int, float | None]]:
    """Corre o sd-scripts e devolve (passo, total, loss). O log completo vai para log_path."""
    log_path = log_path or train_toml.parent.parent / "output" / "train.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    # No Windows a saída para um pipe usa cp1252 e o sd-scripts imprime texto em japonês:
    # sem UTF-8 forçado o treino rebenta com UnicodeEncodeError.
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}
    proc = subprocess.Popen(train_command(train_toml), cwd=config.SD_SCRIPTS_DIR, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                            encoding="utf-8", errors="replace")
    assert proc.stdout
    recent: list[str] = []
    buf = ""
    with open(log_path, "w", encoding="utf-8") as logf:
        while True:
            ch = proc.stdout.read(1)
            if not ch:
                break
            if ch in "\r\n":
                if buf:
                    if "steps:" not in buf:  # as barras de progresso não enchem o log
                        logf.write(buf + "\n")
                        logf.flush()
                        recent = (recent + [buf])[-200:]
                    if on_line:
                        on_line(buf)
                    prog = parse_progress(buf)
                    if prog:
                        yield prog
                buf = ""
            else:
                buf += ch
    code = proc.wait()
    if code != 0:
        errs = [l for l in recent if any(k in l for k in ("Error", "error", "assert", "Exception", "Traceback"))]
        tail = (errs[-6:] or recent[-12:])
        hint = explain_error(recent)
        msg = f"O treino terminou com erro (código {code})."
        if hint:
            msg += f"\n💡 {hint}"
        raise TrainingError(msg, log_path, tail)


def convert_to_comfy(lora: Path, dest: Path) -> Path:
    script = Path(config.SD_SCRIPTS_DIR) / "networks" / "convert_anima_lora_to_comfy.py"
    if not script.exists():  # o nome do script variou entre versões
        alt = Path(config.SD_SCRIPTS_DIR) / "networks" / "anima_convert_lora_to_comfy.py"
        script = alt if alt.exists() else script
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    subprocess.check_call([sys.executable, str(script), str(lora), str(dest)], cwd=config.SD_SCRIPTS_DIR, env=env)
    return dest
