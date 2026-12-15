"""Converte tags (Danbooru ou tagger) para legendas no formato do Anima.

Regras do Anima: minúsculas, espaços em vez de underscores (exceto score_N),
artistas com prefixo '@', ordem: segurança -> contagem -> personagem -> série
-> artista -> gerais.

Regras de personagem: trigger em 1.º lugar, tirar o nome original e os traços
de identidade constantes (cabelo, olhos, marcas), manter palavras de classe
(orelhas de animal, cauda) e tudo o que varia (roupa, pose, fundo).

Regras de estilo: trigger '@estilo', tirar artistas e tags de estilo/meio,
manter o conteúdo.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from .autosettings import LoraKind

COUNT_TAGS = {
    "1girl", "2girls", "3girls", "multiple girls", "1boy", "2boys", "multiple boys",
    "1other", "solo", "solo focus", "no humans",
}

RATING_TO_SAFETY = {"g": "safe", "general": "safe", "s": "sensitive", "sensitive": "sensitive"}

# Marcas de água, assinaturas e texto. Imagens com estas tags são excluídas por defeito;
# se ficarem no dataset, a tag fica SEMPRE na legenda (em qualquer modo) para a LoRA
# associar a marca à tag e não ao trigger, e o negativo 'watermark, signature' a tirar.
WATERMARK_TAGS = {
    "watermark", "signature", "artist name", "artist logo", "logo", "web address", "dated",
    "twitter username", "patreon username", "pixiv username", "pixiv id", "fanbox username",
    "weibo username", "instagram username", "bluesky username", "copyright notice", "url",
    "text", "english text", "japanese text", "chinese text", "korean text", "sample watermark",
}


def has_watermark(ts: "TagSet") -> list[str]:
    return sorted((set(ts.general) | set(ts.meta)) & WATERMARK_TAGS)


# Tags que confundem o treino (lista do Dataset Maker do hollowstrawberry).
BLACKLIST = {
    "virtual youtuber", "parody", "style parody", "official alternate costume",
    "official alternate hairstyle", "official alternate hair length", "alternate costume",
    "alternate hairstyle", "alternate hair length", "alternate hair color",
}

# Meta tags que só fazem ruído nas legendas.
META_KEEP = {"anime screenshot", "official art"}

COLORS = (
    "black|white|grey|gray|silver|blonde|brown|light brown|red|pink|orange|yellow|"
    "green|aqua|blue|light blue|dark blue|purple|light purple|multicolored|two-tone|"
    "gradient|streaked|colored inner|split-color"
)
IDENTITY_PATTERNS = [
    re.compile(rf"^({COLORS}) hair$"),
    re.compile(rf"^({COLORS}) eyes$"),
    re.compile(r"^(very short|short|medium|long|very long|absurdly long) hair$"),
    re.compile(r"^(dark|pale|tan|tanned) skin$"),
    re.compile(r"^dark-skinned (female|male)$"),
    re.compile(r"^(hair between eyes|ahoge|sidelocks|blunt bangs|swept bangs|parted bangs|bangs|"
               r"twintails|low twintails|ponytail|high ponytail|side ponytail|single braid|twin braids|"
               r"braid|french braid|hair bun|double bun|single hair bun|drill hair|twin drills|"
               r"hime cut|bob cut|wavy hair|straight hair|messy hair|antenna hair|"
               r"heterochromia|freckles|mole under eye|mole|facial mark|beauty mark|scar on face|"
               r"slit pupils|symbol-shaped pupils|thick eyebrows|fang|skin fang|"
               r"large breasts|medium breasts|small breasts|flat chest|huge breasts)$"),
]

STYLE_TAGS = {
    "watercolor (medium)", "traditional media", "oil painting (medium)", "acrylic paint (medium)",
    "marker (medium)", "colored pencil (medium)", "pencil (medium)", "pastel (medium)",
    "flat color", "lineart", "no lineart", "cel shading", "anime coloring", "realistic",
    "painterly", "impasto", "chromatic aberration", "film grain", "retro artstyle",
    "1980s (style)", "1990s (style)", "2000s (style)", "faux traditional media",
    "sketch", "monochrome", "greyscale", "limited palette", "pixel art", "3d",
    "official style", "game cg", "oekaki", "gradient background",
}


def normalize_tag(tag: str) -> str:
    t = tag.strip()
    if not t:
        return ""
    if re.fullmatch(r"score_\d+(_up)?", t):
        return t
    return t.replace("_", " ").lower()


def is_identity_tag(tag: str) -> bool:
    return any(p.match(tag) for p in IDENTITY_PATTERNS)


@dataclass
class TagSet:
    """Tags de uma imagem, separadas por categoria (já normalizadas)."""
    general: list[str] = field(default_factory=list)
    character: list[str] = field(default_factory=list)
    copyright: list[str] = field(default_factory=list)
    artist: list[str] = field(default_factory=list)
    meta: list[str] = field(default_factory=list)
    rating: str | None = None

    @classmethod
    def from_danbooru(cls, post: dict) -> "TagSet":
        def split(key: str) -> list[str]:
            return [normalize_tag(t) for t in post.get(key, "").split() if t]
        return cls(
            general=split("tag_string_general"),
            character=split("tag_string_character"),
            copyright=split("tag_string_copyright"),
            artist=split("tag_string_artist"),
            meta=split("tag_string_meta"),
            rating=post.get("rating"),
        )


def find_identity_tags(tagsets: list[TagSet], threshold: float = 0.7) -> list[str]:
    """Traços de identidade presentes em pelo menos `threshold` das imagens."""
    if not tagsets:
        return []
    counts = Counter(t for ts in tagsets for t in set(ts.general) if is_identity_tag(t))
    need = threshold * len(tagsets)
    return sorted(t for t, c in counts.items() if c >= need)


@dataclass
class CaptionOptions:
    kind: LoraKind
    trigger: str
    identity_tags: list[str] = field(default_factory=list)
    keep_series: bool = False
    add_safety_tag: bool = True
    screenshot_tag: bool = False
    extra_remove: set[str] = field(default_factory=set)
    character_only: bool = True   # personagem: sem poses, expressões nem cenários


def style_trigger(name: str) -> str:
    name = normalize_tag(name)
    return name if name.startswith("@") else f"@{name}"


def build_caption(ts: TagSet, opt: CaptionOptions) -> str:
    out: list[str] = [opt.trigger]
    seen = {opt.trigger}

    def add(tag: str) -> None:
        if tag and tag not in seen and tag not in opt.extra_remove and tag not in BLACKLIST:
            out.append(tag)
            seen.add(tag)

    char_only = opt.kind is LoraKind.CHARACTER and opt.character_only
    # personagem: a legenda é só a personagem, sem safe/sensitive
    if opt.add_safety_tag and not char_only and ts.rating in RATING_TO_SAFETY:
        add(RATING_TO_SAFETY[ts.rating])

    general = list(ts.general)
    for t in general:
        if t in COUNT_TAGS:
            add(t)

    if opt.kind is LoraKind.CHARACTER:
        # o nome original da personagem sai: o trigger passa a representá-la
        if opt.keep_series:
            for t in ts.copyright:
                add(t)
        if not opt.character_only:
            for a in ts.artist:
                add(f"@{a}")  # atribui o estilo ao artista, não à personagem
        identity = set(opt.identity_tags)
        for t in general:
            if t not in COUNT_TAGS and t not in identity and (not opt.character_only or is_character_tag(t)):
                add(t)
    elif opt.kind is LoraKind.STYLE:
        for c in ts.character:
            add(c)
        for t in ts.copyright:
            add(t)
        for t in general:
            if t not in COUNT_TAGS and t not in STYLE_TAGS:
                add(t)
    else:  # conceito ou pose: as poses e o cenário ficam todos nas legendas
        for c in ts.character:
            add(c)
        for t in general:
            if t not in COUNT_TAGS:
                add(t)

    for m in ts.meta:
        if m in META_KEEP and not char_only and not (opt.kind is LoraKind.STYLE and m in STYLE_TAGS):
            add(m)
    for w in has_watermark(ts):  # nunca deixar uma marca de água "escondida" no trigger
        add(w)
    if opt.screenshot_tag:
        add("anime screenshot")
    return ", ".join(out)


def make_trigger(name: str, kind: LoraKind) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "subject"
    if kind is LoraKind.STYLE:
        return style_trigger(base.replace("_", " ") + " style")
    return f"{base}_lora"


def merge_tagsets(human: TagSet, auto: TagSet) -> TagSet:
    """Junta as tags do Danbooru (feitas por pessoas) com as do auto-tagger.

    As do Danbooru vêm primeiro; o tagger acrescenta o que faltar (pose, fundo,
    roupa que ninguém marcou). Personagem, série, artista e rating ficam os do Danbooru.
    """
    general = list(human.general)
    for t in auto.general:
        if t not in general:
            general.append(t)
    return TagSet(general=general, character=human.character or auto.character,
                  copyright=human.copyright, artist=human.artist, meta=human.meta,
                  rating=human.rating or auto.rating)


CLOTHING_RE = re.compile(
    r"(dress|shirt|skirt|jacket|coat|uniform|hat|cap|gloves|boots|shoes|thighhighs|pantyhose|socks|"
    r"ribbon|bow|earrings|necklace|choker|cape|cloak|robe|hood|pants|shorts|kimono|armor|necktie|"
    r"hair ornament|hairband|hairclip|hair ribbon|hair bow|headband|headwear|crown|tiara|scarf|"
    r"sleeves|vest|sweater|hoodie|apron|belt|bag|glasses|eyewear|mask|jewelry|leotard|swimsuit|"
    r"capelet|collar|bodysuit|corset|sash|obi|beret|bracelet|wristband|veil|garter)")

POSE_OR_SCENE = {
    "smile", "open mouth", "closed mouth", "looking at viewer", "standing", "sitting", "outdoors", "indoors",
    "simple background", "white background", "day", "night", "upper body", "cowboy shot", "full body",
    "portrait", "blush", "holding", "from side", "from behind", "solo", "1girl", "1boy",
}


def is_clothing_tag(tag: str) -> bool:
    return bool(CLOTHING_RE.search(tag)) and tag not in POSE_OR_SCENE


CLASS_WORD_RE = re.compile(
    r"^(1girl|1boy|1other|animal ears|(cat|fox|wolf|dog|rabbit|horse|mouse|bear|tiger|lion|cow|sheep|deer|"
    r"raccoon|squirrel) (ears|tail|girl|boy)|tail|horns|wings|halo|pointy ears|elf|demon girl|demon boy|"
    r"android|robot ears|fins|head wings|animal ear fluff|dragon girl|angel|kemonomimi mode|mechanical arms|"
    r"prosthesis|single horn|demon horns|demon tail|demon wings|feathered wings|fairy wings|tentacle hair)$"
)

# Traços físicos que pertencem à personagem mas não estão nos padrões de identidade.
BODY_TRAITS = {
    "muscular", "muscular female", "muscular male", "tall", "tall female", "petite", "curvy", "abs",
    "toned", "long eyelashes", "eyelashes", "colored eyelashes", "makeup", "lipstick", "eyeshadow",
    "nail polish", "tattoo", "facial tattoo", "scar", "scar across eye", "eyepatch", "glowing eyes",
    "sharp teeth", "pale skin", "colored skin", "blue skin", "red skin", "green skin",
}


def is_character_tag(tag: str) -> bool:
    """Tags que descrevem a personagem (corpo, traços, roupa, acessórios).

    Ficam de fora pose, expressão, enquadramento, fundo e cenário: numa LoRA de
    personagem o utilizador só quer a personagem nas legendas.
    """
    return (tag in COUNT_TAGS or bool(CLASS_WORD_RE.match(tag)) or is_identity_tag(tag)
            or is_clothing_tag(tag) or tag in BODY_TRAITS
            or bool(re.search(r" (hair|eyes|pupils|ears|tail|horns|wings|skin)$", tag)))
