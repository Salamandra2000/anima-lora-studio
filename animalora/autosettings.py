"""Motor de auto-settings: escolhe rank, LR, passos, batch e resolução.

As regras vêm da investigação (model card oficial, docs do sd-scripts, guias da
comunidade) e estão todas aqui, num só sítio, para serem afinadas depois de
treinos reais. Cada decisão guarda uma explicação em português para a UI.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from enum import Enum


class LoraKind(str, Enum):
    CHARACTER = "character"
    STYLE = "style"
    CONCEPT = "concept"
    POSE = "pose"


class Preset(str, Enum):
    FAST = "fast"
    BALANCED = "balanced"
    QUALITY = "quality"


MAX_EPOCHS = 20

PRESET_MULT = {Preset.FAST: 0.7, Preset.BALANCED: 1.0, Preset.QUALITY: 1.2}

MIN_IMAGES = {LoraKind.CHARACTER: 10, LoraKind.STYLE: 25, LoraKind.CONCEPT: 10, LoraKind.POSE: 15}
IDEAL_IMAGES = {LoraKind.CHARACTER: (20, 40), LoraKind.STYLE: (50, 150), LoraKind.CONCEPT: (20, 60),
                LoraKind.POSE: (20, 60)}


@dataclass
class DatasetInfo:
    kind: LoraKind
    num_images: int
    vram_gb: float
    num_outfits: int = 1
    mostly_screenshots: bool = False
    preset: Preset = Preset.BALANCED


@dataclass
class TrainingPlan:
    rank: int
    alpha: int
    learning_rate: float
    optimizer: str
    lr_scheduler: str
    max_train_steps: int
    batch_size: int
    repeats: int
    epochs: int
    resolutions: list[int]
    save_every_n_epochs: int
    sample_every_n_epochs: int
    gradient_checkpointing: bool
    blocks_to_swap: int
    timestep_sampling: str = "sigmoid"
    sigmoid_scale: float = 1.0
    discrete_flow_shift: float = 1.0
    caption_dropout_rate: float = 0.05
    caption_tag_dropout_rate: float = 0.1
    shuffle_caption: bool = True
    keep_tokens: int = 1
    flip_aug: bool = False
    # O sd-scripts não deixa baralhar tags (shuffle/tag dropout) com a cache do text encoder.
    # Com VRAM suficiente o text encoder (Qwen3 0.6B, ~1,2 GB) fica na GPU e as tags baralham;
    # com pouca VRAM usa-se a cache e as tags ficam fixas.
    cache_text_encoder: bool = False
    warnings: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _round_to(x: float, step: int) -> int:
    return max(step, int(round(x / step) * step))


def plan_training(info: DatasetInfo) -> TrainingPlan:
    n = info.num_images
    kind = info.kind
    reasons: list[str] = []
    warnings: list[str] = []

    if n < MIN_IMAGES[kind]:
        warnings.append(
            f"Só tens {n} imagens; o mínimo recomendado para {kind.value} é {MIN_IMAGES[kind]}. "
            "O resultado pode ficar fraco ou demasiado preso ao dataset."
        )
    lo, hi = IDEAL_IMAGES[kind]
    if n > hi * 3:
        warnings.append(f"{n} imagens é muito acima do ideal ({lo}-{hi}); considera filtrar as piores.")

    # --- rank / alpha / LR / passos por tipo -------------------------------
    if kind is LoraKind.CHARACTER:
        multi = info.num_outfits > 1
        rank = 16 if (n > 30 or multi) else 8
        lr = 1e-4
        if multi:
            base_steps = min(900 * info.num_outfits, 3000)
            step_lo, step_hi = 1000, 3000
            reasons.append(f"Personagem com {info.num_outfits} roupas: ~900 passos por roupa.")
        else:
            base_steps = 50 * n
            step_lo, step_hi = 1000, 2000
            reasons.append("Personagem: ~50 passos por imagem, entre 1000 e 2000.")
        reasons.append(f"Rank {rank}: {'dataset grande ou várias roupas' if rank == 16 else 'personagem simples precisa de pouca capacidade'}.")
        keep_tokens = 1
        flip_aug = False
        reasons.append("Espelhar imagens desligado (protege detalhes assimétricos).")
    elif kind is LoraKind.STYLE:
        rank = 32 if n >= 100 else 16
        lr = 5e-5
        base_steps = 60 * n
        step_lo, step_hi = 2000, 6500
        keep_tokens = 1
        flip_aug = False
        reasons.append("Estilo: LR mais baixo (5e-5) e mais passos funcionam melhor do que o contrário.")
        reasons.append(f"Rank {rank}: {'muitas imagens de estilo' if rank == 32 else 'dataset de estilo médio'}.")
    else:
        rank = 8
        lr = 1e-4
        base_steps = 60 * n
        step_lo, step_hi = 1200, 2000
        keep_tokens = 1
        flip_aug = False
        reasons.append("Pose: rank pequeno e 1200-2000 passos; personagens e artistas variados no dataset."
                       if kind is LoraKind.POSE else "Conceito: rank pequeno e 1200-2000 passos.")

    mult = PRESET_MULT[info.preset]
    steps = int(_clamp(base_steps, step_lo, step_hi) * mult)
    steps = int(_clamp(steps, step_lo * 0.7, step_hi))
    steps = _round_to(steps, 50)
    if mult != 1.0:
        reasons.append(f"Preset '{info.preset.value}': passos × {mult}.")

    if info.mostly_screenshots and kind is LoraKind.CHARACTER:
        warnings.append(
            "Dataset quase só de screenshots: junta arte oficial ou fan art se puderes. "
            "A tag 'anime screenshot' é adicionada às legendas para separar o estilo."
        )

    # --- VRAM: batch, resolução, poupança de memória ----------------------
    v = info.vram_gb
    if v < 10:
        batch, res, gc, swap = 1, [768], True, 10
        reasons.append("≤8 GB de VRAM: batch 1, 768 px, gradient checkpointing e troca de blocos.")
    elif v < 14:
        batch, res, gc, swap = 1, [1024], True, 0
        reasons.append("12 GB de VRAM: batch 1 a 1024 px com gradient checkpointing.")
    elif v < 20:
        batch, res, gc, swap = 2, [1024], True, 0
        reasons.append("16 GB de VRAM: batch 2 a 1024 px com gradient checkpointing.")
    else:
        batch, res, gc, swap = 4, [1024], False, 0
        reasons.append("24 GB+ de VRAM: batch 4 a 1024 px.")

    if kind is LoraKind.STYLE and v >= 14:
        res = [512, 1024] + ([1536] if v >= 20 else [])
        reasons.append(f"Estilo treinado em várias resoluções {res} para captar detalhe fino e composição.")

    batch = max(1, min(batch, n // 10 or 1))

    # Com batch maior, cada passo vê mais imagens: escala os passos para manter o nº de exemplos vistos
    # aproximadamente constante (com teto, porque batch maior também generaliza melhor).
    if batch > 1:
        steps = _round_to(steps / math.sqrt(batch), 50)
        reasons.append(f"Batch {batch}: passos ajustados para {steps}.")

    # --- repeats / épocas --------------------------------------------------
    # A LoRA é gravada no fim de CADA época, com 3 imagens de exemplo. Para não haver
    # dezenas de ficheiros, os repeats são escolhidos para dar no máximo ~20 épocas.
    images_per_epoch_total = n * len(res)
    repeats = 1
    epochs = math.ceil(steps * batch / (images_per_epoch_total * repeats))
    while epochs > MAX_EPOCHS and repeats < 50:
        repeats += 1
        epochs = math.ceil(steps * batch / (images_per_epoch_total * repeats))
    epochs = max(epochs, 1)
    steps_per_epoch = sum(math.ceil(n * repeats / batch) for _ in res)
    steps = epochs * steps_per_epoch
    seen = round(steps * batch / max(n, 1))
    reasons.append(f"{epochs} épocas de {steps_per_epoch} passos: a LoRA é gravada e testada com "
                   "3 imagens no fim de cada época.")
    reasons.append(f"Em linguagem simples: cada imagem é vista ~{seen} vezes durante o treino.")

    cache_te = v < 10
    if cache_te:
        reasons.append("Pouca VRAM: o text encoder fica em cache (as tags das legendas não são baralhadas).")
    else:
        reasons.append("O text encoder fica na GPU (~1,2 GB) para as tags poderem ser baralhadas em cada época.")

    if kind is LoraKind.STYLE:
        sigmoid_scale = 1.3
        reasons.append("sigmoid_scale 1.3 (usado na LoRA de estilo oficial, ajuda no detalhe).")
    else:
        sigmoid_scale = 1.0

    return TrainingPlan(
        rank=rank,
        alpha=rank,
        learning_rate=lr,
        optimizer="AdamW8bit",
        lr_scheduler="cosine",
        max_train_steps=steps,
        batch_size=batch,
        repeats=repeats,
        epochs=epochs,
        resolutions=res,
        save_every_n_epochs=1,
        sample_every_n_epochs=1,
        gradient_checkpointing=gc,
        blocks_to_swap=swap,
        sigmoid_scale=sigmoid_scale,
        keep_tokens=keep_tokens,
        flip_aug=flip_aug,
        cache_text_encoder=cache_te,
        shuffle_caption=not cache_te,
        caption_tag_dropout_rate=0.0 if cache_te else 0.1,
        warnings=warnings,
        reasons=reasons,
    )


def explain(plan: TrainingPlan) -> str:
    lines = [
        f"Rank/alpha: {plan.rank}/{plan.alpha} · LR: {plan.learning_rate:g} · {plan.optimizer} ({plan.lr_scheduler})",
        f"Passos: {plan.max_train_steps} · batch {plan.batch_size} · repeats {plan.repeats} · {plan.epochs} épocas",
        f"Resolução: {plan.resolutions} · LoRA gravada a cada época, com 3 imagens de exemplo",
        "",
        "Porquê:",
        *[f"  • {r}" for r in plan.reasons],
    ]
    if plan.warnings:
        lines += ["", "Avisos:", *[f"  ⚠ {w}" for w in plan.warnings]]
    return "\n".join(lines)
