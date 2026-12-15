"""Orquestra um projeto de ponta a ponta. Usado pela CLI, pela UI e pela API.

Estrutura de um projeto:
  projects/<nome>/
    project.json        estado e opções
    raw/                imagens originais (upload ou download)
    dataset/            imagens limpas + legendas .txt
    config/             dataset.toml, train.toml, sample_prompts.*
    output/             checkpoints, amostras, logs
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from . import config
from .autosettings import DatasetInfo, LoraKind, Preset, TrainingPlan, plan_training
from .autosettings import MIN_IMAGES
from .captions import (CLASS_WORD_RE, CaptionOptions, TagSet, build_caption, find_identity_tags,
                       has_watermark, is_clothing_tag, make_trigger, merge_tagsets, normalize_tag)
from .dataset import list_images, prepare_dataset

Log = Callable[[str], None]

CLASS_WORD_PATTERNS = CLASS_WORD_RE


@dataclass
class ProjectState:
    name: str
    kind: LoraKind
    source: str = "upload"          # upload | danbooru
    character_tag: str | None = None
    trigger: str = ""
    vram_gb: float = 16
    preset: Preset = Preset.BALANCED
    num_outfits: int = 1
    identity_tags: list[str] = field(default_factory=list)
    class_words: list[str] = field(default_factory=list)
    plan: dict | None = None
    best_epoch: int | None = None
    auto_tag_downloaded: bool = True   # também passa o auto-tagger nas imagens do Danbooru
    exclude_watermarked: bool = True   # não treinar com imagens com marca de água/assinatura
    status: str = "created"

    def to_json(self) -> str:
        d = asdict(self)
        d["kind"] = self.kind.value
        d["preset"] = self.preset.value
        return json.dumps(d, ensure_ascii=False, indent=1)

    @classmethod
    def from_json(cls, s: str) -> "ProjectState":
        d = json.loads(s)
        d["kind"] = LoraKind(d["kind"])
        d["preset"] = Preset(d["preset"])
        return cls(**d)


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_") or "projeto"


class Project:
    def __init__(self, root: Path, state: ProjectState):
        self.root, self.state = root, state

    # ---- ciclo de vida
    @classmethod
    def create(cls, name: str, kind: LoraKind, source: str = "upload", vram_gb: float = 16,
               preset: Preset = Preset.BALANCED, base_dir: Path | None = None) -> "Project":
        root = (base_dir or config.PROJECTS_DIR) / safe_name(name)
        for sub in ("raw", "dataset", "config", "output"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        st = ProjectState(name=safe_name(name), kind=kind, source=source, vram_gb=vram_gb, preset=preset,
                          trigger=make_trigger(name, kind))
        p = cls(root, st)
        p.save()
        return p

    @classmethod
    def load(cls, name: str, base_dir: Path | None = None) -> "Project":
        root = (base_dir or config.PROJECTS_DIR) / safe_name(name)
        return cls(root, ProjectState.from_json((root / "project.json").read_text(encoding="utf-8")))

    @staticmethod
    def list_projects(base_dir: Path | None = None) -> list[str]:
        base = base_dir or config.PROJECTS_DIR
        if not base.exists():
            return []
        projs = [p for p in base.iterdir() if (p / "project.json").exists()]
        projs.sort(key=lambda p: (p / "project.json").stat().st_mtime, reverse=True)
        return [p.name for p in projs]

    def summary(self) -> str:
        st = self.state
        n_imgs = len(list_images(self.dataset)) if self.dataset.exists() else 0
        n_raw = len(list_images(self.raw)) if self.raw.exists() else 0
        loras = sorted((self.root / "output").glob("*.safetensors")) if (self.root / "output").exists() else []
        kinds = {"character": "Personagem", "style": "Estilo", "pose": "Pose", "concept": "Conceito"}
        lines = [f"**{st.name}** · {kinds.get(st.kind.value, st.kind.value)} · trigger `{st.trigger}`",
                 f"Imagens: {n_raw} originais, {n_imgs} no dataset · VRAM {st.vram_gb:g} GB · estado: {st.status}"]
        if loras:
            lines.append(f"LoRAs já treinadas: {len(loras)}" + (f" · melhor época: {st.best_epoch}" if st.best_epoch else ""))
        return "  \n".join(lines)

    def archive_previous_run(self) -> Path | None:
        """Antes de treinar outra vez, guarda o treino anterior em output/anteriores/<data>/."""
        import time
        out = self.root / "output"
        old = [f for f in out.iterdir() if f.name not in {"anteriores", "logs"}] if out.exists() else []
        if not any(f.suffix == ".safetensors" or f.name == "sample" for f in old):
            return None
        dest = out / "anteriores" / time.strftime("%Y-%m-%d_%H%M%S")
        dest.mkdir(parents=True)
        for f in old:
            f.replace(dest / f.name)
        self.state.best_epoch = None
        return dest

    def save(self) -> None:
        (self.root / "project.json").write_text(self.state.to_json(), encoding="utf-8")

    @property
    def raw(self) -> Path:
        return self.root / "raw"

    @property
    def dataset(self) -> Path:
        return self.root / "dataset"

    # ---- 1. obter imagens
    def import_images(self, files: list[Path]) -> int:
        n = 0
        for f in files:
            f = Path(f)
            if f.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
                shutil.copy2(f, self.raw / f.name)
                n += 1
        self.state.status = "images"
        self.save()
        return n

    def download_character(self, character_tag: str, target: int = 40, client=None, log: Log = print,
                           sources: tuple[str, ...] = ("danbooru",), gelbooru_key: str | None = None,
                           gelbooru_user: str | None = None) -> int:
        from .scraper import collect_from_sources
        from .scraper.danbooru import DanbooruClient
        from .scraper.gelbooru import AutoGelbooru

        client = client or DanbooruClient()
        clients = []
        if "danbooru" in sources:
            clients.append(client)
        if "gelbooru" in sources:
            saved = config.load_settings()
            if gelbooru_key and gelbooru_user:
                config.save_settings(gelbooru_key=gelbooru_key, gelbooru_user=gelbooru_user)  # só uma vez
            clients.append(AutoGelbooru(api_key=gelbooru_key or saved.get("gelbooru_key"),
                                        user_id=gelbooru_user or saved.get("gelbooru_user")))
        posts = collect_from_sources(character_tag, target, clients or [client], log=log)
        client.download(posts, self.raw, log=log)
        self.state.source = "danbooru"
        self.state.character_tag = character_tag
        self.state.status = "images"
        self.save()
        return len(posts)

    # ---- 2. limpar
    def prepare(self, log: Log = print) -> str:
        # o dataset e a pasta excluded são reconstruídos a partir de raw/ (os originais ficam lá)
        for folder in (self.dataset, self.excluded):
            if folder.exists():
                for old in folder.iterdir():
                    old.unlink()
        rep = prepare_dataset(self.raw, self.dataset)
        for name, why in rep.removed.items():
            log(f"✖ {name}: {why}")
        for name, why in rep.warnings.items():
            log(f"⚠ {name}: {why}")
        self.state.status = "prepared"
        self.save()
        return rep.summary()

    # ---- 3. legendar
    def _load_tagsets(self, tagger=None, log: Log = print) -> list[tuple[Path, TagSet]]:
        """Auto-tag de todas as imagens.

        Imagens próprias: só o auto-tagger. Imagens do Danbooru: tags originais
        + auto-tagger por cima (se auto_tag_downloaded), para apanhar o que falta.
        """
        imgs = list_images(self.dataset)
        human: dict[Path, TagSet] = {}
        for img in imgs:
            meta = img.with_suffix(".danbooru.json")
            if meta.exists():
                human[img] = TagSet.from_danbooru(json.loads(meta.read_text(encoding="utf-8")))
        to_tag = [i for i in imgs if i not in human or self.state.auto_tag_downloaded]
        auto: dict[Path, TagSet] = {}
        if to_tag:
            if tagger is None:
                from .tagger import WDTagger
                tagger = WDTagger()
            log(f"🏷 Auto-tag de {len(to_tag)} imagens…")
            auto = dict(zip(to_tag, tagger.tag_images(to_tag)))
        result = []
        for img in imgs:
            if img in human and img in auto:
                result.append((img, merge_tagsets(human[img], auto[img])))
            else:
                result.append((img, human.get(img) or auto[img]))
        return result

    @property
    def excluded(self) -> Path:
        return self.root / "excluded"

    def _exclude_watermarked(self, pairs: list[tuple[Path, TagSet]], log: Log) -> list[tuple[Path, TagSet]]:
        """Tira do dataset as imagens com marca de água (vão para excluded/, nada é apagado)."""
        marked = [(img, ts, has_watermark(ts)) for img, ts in pairs if has_watermark(ts)]
        if not marked:
            return pairs
        keep = len(pairs) - len(marked)
        if not self.state.exclude_watermarked or keep < MIN_IMAGES[self.state.kind]:
            why = ("exclusão desligada" if not self.state.exclude_watermarked else
                   f"tirá-las deixava só {keep} imagens")
            log(f"⚠ {len(marked)} imagens com marca de água ficam no dataset ({why}). "
                "A tag fica na legenda para a LoRA não a colar à personagem.")
            return pairs
        self.excluded.mkdir(exist_ok=True)
        gone = {img for img, _, _ in marked}
        for img, _, tags in marked:
            for f in self.dataset.glob(img.stem + ".*"):
                f.replace(self.excluded / f.name)
            log(f"🚫 {img.name}: excluída ({', '.join(tags)})")
        log(f"{len(marked)} imagens com marca de água excluídas (estão em 'excluded'); ficam {keep}.")
        return [(img, ts) for img, ts in pairs if img not in gone]

    def restore_excluded(self) -> int:
        """Devolve ao dataset as imagens excluídas (por exemplo, depois de limpares a marca à mão)."""
        if not self.excluded.exists():
            return 0
        n = 0
        for f in self.excluded.iterdir():
            f.replace(self.dataset / f.name)
            n += f.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        return n

    def caption(self, tagger=None, trigger: str | None = None, log: Log = print) -> dict[str, str]:
        pairs = self._exclude_watermarked(self._load_tagsets(tagger, log=log), log)
        tagsets = [ts for _, ts in pairs]
        st = self.state
        if trigger:
            st.trigger = trigger
        if st.kind is LoraKind.CHARACTER:
            st.identity_tags = find_identity_tags(tagsets)
            log("Traços de identidade (ficam no trigger): " + (", ".join(st.identity_tags) or "nenhum"))
        counts: dict[str, int] = {}
        for ts in tagsets:
            for t in set(ts.general):
                if CLASS_WORD_PATTERNS.match(t):
                    counts[t] = counts.get(t, 0) + 1
        st.class_words = sorted(t for t, c in counts.items() if c >= 0.6 * len(tagsets))
        screenshots = sum("anime screenshot" in ts.meta for ts in tagsets) > 0.7 * max(len(tagsets), 1)
        opt = CaptionOptions(kind=st.kind, trigger=st.trigger, identity_tags=st.identity_tags,
                             screenshot_tag=screenshots and st.kind is not LoraKind.CHARACTER)
        captions = {}
        for img, ts in pairs:
            cap = build_caption(ts, opt)
            img.with_suffix(".txt").write_text(cap, encoding="utf-8")
            captions[img.name] = cap
        st.status = "captioned"
        self.save()
        return captions

    def edit_caption(self, image_name: str, caption: str) -> None:
        tags = [normalize_tag(t) if not t.strip().startswith("@") else t.strip().lower()
                for t in caption.split(",")]
        (self.dataset / image_name).with_suffix(".txt").write_text(", ".join(t for t in tags if t), encoding="utf-8")

    def bulk_edit(self, add: list[str] = (), remove: list[str] = (),
                  replace: dict[str, str] | None = None) -> None:
        rm = {normalize_tag(t) for t in remove}
        rep = {normalize_tag(k): normalize_tag(v) for k, v in (replace or {}).items()}
        for txt in self.dataset.glob("*.txt"):
            tags = [t.strip() for t in txt.read_text(encoding="utf-8").split(",") if t.strip()]
            tags = [rep.get(t, t) for t in tags if t not in rm]
            tags = list(dict.fromkeys(t for t in tags if t))
            for a in add:
                a = normalize_tag(a)
                if a and a not in tags:
                    tags.insert(1, a)
            txt.write_text(", ".join(tags), encoding="utf-8")

    # ---- 4. settings
    def plan(self, **overrides) -> TrainingPlan:
        n = len(list_images(self.dataset))
        info = DatasetInfo(kind=self.state.kind, num_images=n, vram_gb=self.state.vram_gb,
                           num_outfits=self.state.num_outfits, preset=self.state.preset)
        plan = plan_training(info)
        for k, v in overrides.items():
            if hasattr(plan, k) and v is not None:
                setattr(plan, k, v)
        self.state.plan = plan.to_dict()
        self.state.status = "planned"
        self.save()
        return plan

    def write_configs(self) -> dict[str, Path]:
        from .trainer import write_configs

        if not self.state.plan:
            self.plan()
        plan = TrainingPlan(**self.state.plan)  # type: ignore[arg-type]
        return write_configs(self.root, self.state.name, plan, self.state.kind,
                             self.state.trigger, self.state.class_words)

    # ---- 5. treino
    def train(self, on_progress: Callable[[int, int, float | None], None] | None = None,
              log: Log = print, on_epoch: Callable[[int, list[Path]], None] | None = None) -> Path:
        from .models import ensure_ready
        from .trainer import run_training

        missing = ensure_ready()
        if missing:
            raise RuntimeError("Falta instalar: " + ", ".join(missing) + ". Corre 'animalora setup'.")
        prev = self.archive_previous_run()
        if prev:
            log(f"O treino anterior foi guardado em {prev}")
        paths = self.write_configs()
        self.state.status = "training"
        self.save()
        announced: set[int] = set()
        for step, total, loss in run_training(paths["train"], on_line=log):
            if on_progress:
                on_progress(step, total, loss)
            if on_epoch:
                for ep, imgs in self.samples_by_epoch().items():
                    if ep not in announced and len(imgs) >= 3:
                        announced.add(ep)
                        on_epoch(ep, imgs)
        if on_epoch:  # a última época pode acabar depois da última linha de progresso
            for ep, imgs in self.samples_by_epoch().items():
                if ep not in announced:
                    on_epoch(ep, imgs)
        self.state.status = "trained"
        self.save()
        return paths["output"]

    # ---- 6. avaliar
    def evaluate(self, tagger=None, log: Log = print):
        from .evaluator import evaluate_project

        if tagger is None:
            from .tagger import WDTagger
            tagger = WDTagger()
        if self.state.kind is not LoraKind.CHARACTER or not self.state.identity_tags:
            log("Avaliação automática por tags só existe para personagens com traços de identidade; "
                "para estilos, compara as amostras visualmente.")
            log(f"📝 Tags para gerar guardadas em {self.write_prompt_card()}")
            return [], None
        scores, best = evaluate_project(self.root, self.state.identity_tags, tagger.tag_images)
        for s in scores:
            log(f"época {s.epoch:>3}: identidade {s.identity:.0%}" + (f" · fuga {s.leak:.0%}" if s.leak else ""))
        if best:
            self.state.best_epoch = best.epoch
            self.save()
            log(f"⭐ Época recomendada: {best.epoch}")
        log(f"📝 Tags para gerar guardadas em {self.write_prompt_card()}")
        return scores, best

    def samples_by_epoch(self) -> dict[int, list[Path]]:
        """As 3 imagens de exemplo de cada época, por ordem dos prompts."""
        from .evaluator import group_samples

        sample_dir = self.root / "output" / "sample"
        if not sample_dir.exists():
            return {}
        return {ep: [p for _, p in sorted(items.items())]
                for ep, items in sorted(group_samples(sample_dir).items()) if ep > 0}

    def checkpoint_for_epoch(self, epoch: int) -> Path | None:
        """sd-scripts grava <nome>-000003.safetensors por época e <nome>.safetensors no fim."""
        out = self.root / "output"
        exact = out / f"{self.state.name}-{epoch:06d}.safetensors"
        if exact.exists():
            return exact
        final = out / f"{self.state.name}.safetensors"
        plan_epochs = (self.state.plan or {}).get("epochs")
        return final if final.exists() and epoch == plan_epochs else None


    # ---- tags: frequência e prompt final
    def tag_frequency(self) -> list[tuple[str, int]]:
        """Quantas legendas têm cada tag (o trigger fica de fora)."""
        counts: dict[str, int] = {}
        for txt in self.dataset.glob("*.txt"):
            for t in {x.strip() for x in txt.read_text(encoding="utf-8").split(",") if x.strip()}:
                if t != self.state.trigger:
                    counts[t] = counts.get(t, 0) + 1
        return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))

    def prompt_card(self) -> dict:
        """As tags para gerar a personagem/estilo treinado, prontas a copiar."""
        st = self.state
        n = max(len(list(self.dataset.glob("*.txt"))), 1)
        freq = self.tag_frequency()
        q = "masterpiece, best quality"
        neg = ("worst quality, low quality, blurry, jpeg artifacts, watermark, signature, artist name, "
               "logo, text, bad anatomy")
        settings = ("Peso da LoRA 0.8-1.0 · sampler er_sde · CFG 4-5 · 30-40 passos · ~1024x1024 "
                    "· modelo Anima-Base (ou Aesthetic/Turbo)")
        lora_file = st.name
        if st.best_epoch:
            ck = self.checkpoint_for_epoch(st.best_epoch)
            if ck:
                lora_file = ck.stem
        card: dict = {"negative": neg, "settings": settings, "lora_file": lora_file,
                      "forge_syntax": f"<lora:{lora_file}:0.9>"}
        if st.kind is LoraKind.CHARACTER:
            count = "1boy" if "1boy" in st.class_words else "1girl"
            cls = [w for w in st.class_words if w not in ("1girl", "1boy", "1other")]
            outfit = [t for t, c in freq if c >= 0.35 * n and is_clothing_tag(t)][:12]
            base = ", ".join([st.trigger, count, "solo", *cls])
            card.update(
                minimal=base,
                full=", ".join([base, *st.identity_tags, *outfit]),
                identity_tags=st.identity_tags,
                outfit_tags=outfit,
                tip=("Prompts só com a personagem. O mínimo já chega; se algum traço falhar, usa o completo "
                     "(identidade + roupa mais comum). Junta a pose/cena que quiseres e, se gostares, "
                     "'masterpiece, best quality' no início."),
            )
        else:
            content = [t for t, c in freq if c >= 0.25 * n and t not in ("safe", "sensitive")][:10]
            card.update(
                minimal=f"{q}, {st.trigger}. Descreve aqui a cena em linguagem natural.",
                full=f"{q}, {st.trigger}, " + ", ".join(content),
                identity_tags=[], outfit_tags=[], common_tags=content,
                tip="Para estilos, põe o trigger no início e descreve a cena (tags ou frases).",
            )
        return card

    def write_prompt_card(self) -> Path:
        c = self.prompt_card()
        lines = [
            f"# Como gerar com a LoRA '{c['lora_file']}'", "",
            "Prompt mínimo:", c["minimal"], "",
            "Prompt completo:", c["full"], "",
            "Negativo:", c["negative"], "",
            "Forge/A1111:", c["forge_syntax"], "",
            "Settings:", c["settings"], "",
            c["tip"],
        ]
        out = self.root / "output" / f"{self.state.name}_prompts.txt"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out
