"""Escolha automática da melhor época (o "melhor número de passos").

No fim de cada época a app grava a LoRA e gera 3 imagens de exemplo com o trigger.
Para personagens, os traços de identidade (removidos das legendas) devem aparecer
nessas imagens. A melhor época é a mais cedo que atinge >= 90% da melhor
identidade: assim evita-se o sobretreino. Se houver prompts de preservação (sem
trigger), a fuga desses traços também conta.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .captions import TagSet

# sd-scripts grava as amostras como <nome>_e<época 6 dígitos>_<índice prompt 2 dígitos>_<data>_<seed>.png
# (ou <nome>_<passo 6 dígitos>_... quando a amostragem é por passos)
SAMPLE_RE = re.compile(r"_e?(\d{6})_(\d{2})_")


@dataclass
class CheckpointScore:
    epoch: int
    identity: float   # 0-1, quanto maior melhor
    leak: float       # 0-1, quanto menor melhor

    @property
    def total(self) -> float:
        return self.identity - 0.5 * self.leak


def group_samples(sample_dir: Path) -> dict[int, dict[int, Path]]:
    out: dict[int, dict[int, Path]] = defaultdict(dict)
    for p in sample_dir.glob("*.png"):
        m = SAMPLE_RE.search(p.name)
        if m:
            out[int(m.group(1))][int(m.group(2))] = p
    return dict(out)


def score_checkpoints(samples: dict[int, dict[int, Path]], prompt_kinds: list[str],
                      identity_tags: list[str], tag_fn: Callable[[list[Path]], list[TagSet]]) -> list[CheckpointScore]:
    ident = set(identity_tags)
    scores = []
    for epoch in sorted(samples):
        if epoch == 0:  # amostras antes do treino, não há LoRA para esta "época"
            continue
        items = sorted(samples[epoch].items())
        tagsets = tag_fn([p for _, p in items])
        hit, n_hit, leak, n_leak = 0.0, 0, 0.0, 0
        for (idx, _), ts in zip(items, tagsets):
            kind = prompt_kinds[idx] if idx < len(prompt_kinds) else "target"
            frac = len(ident & set(ts.general)) / len(ident) if ident else 0.0
            if kind == "preservation":
                leak += frac
                n_leak += 1
            else:
                hit += frac
                n_hit += 1
        scores.append(CheckpointScore(epoch, hit / max(n_hit, 1), leak / max(n_leak, 1)))
    return scores


def pick_best(scores: list[CheckpointScore], ratio: float = 0.9, max_leak: float = 0.5) -> CheckpointScore | None:
    if not scores:
        return None
    clean = [s for s in scores if s.leak <= max_leak]
    if not clean:
        return max(scores, key=lambda s: s.total)
    best_identity = max(s.identity for s in clean)
    ok = [s for s in clean if s.identity >= ratio * best_identity]
    if ok:
        return min(ok, key=lambda s: s.epoch)
    return max(scores, key=lambda s: s.total)


def evaluate_project(project_dir: Path, identity_tags: list[str],
                     tag_fn: Callable[[list[Path]], list[TagSet]]) -> tuple[list[CheckpointScore], CheckpointScore | None]:
    sample_dir = project_dir / "output" / "sample"
    kinds = [p["kind"] for p in json.loads((project_dir / "config" / "sample_prompts.json").read_text())]
    scores = score_checkpoints(group_samples(sample_dir), kinds, identity_tags, tag_fn)
    return scores, pick_best(scores)
