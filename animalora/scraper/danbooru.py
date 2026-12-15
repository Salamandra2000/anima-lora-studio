"""Download automático de imagens de uma personagem a partir do Danbooru.

Fluxo: nome -> tag de personagem (categoria 4) -> pesquisa '<tag> solo' ->
filtros de qualidade e de conteúdo -> seleção com diversidade de artistas e
enquadramentos -> download da imagem + tags originais (que viram legendas).

Regras de conteúdo (fixas, não configuráveis pela UI):
  * só ratings 'g' (general) e 's' (sensitive), nunca 'q' nem 'e';
  * num post 's', qualquer tag que indique menor rejeita o post.
"""

from __future__ import annotations

import json
import re
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator

from .. import config

BASE_URL = "https://danbooru.donmai.us"
CHARACTER_CATEGORY = 4

ALLOWED_RATINGS = {"g", "s"}  # fixo: nunca questionable/explicit
MINOR_TAGS = {
    "loli", "shota", "child", "female_child", "male_child", "toddler", "aged_down",
    "baby", "kindergarten_uniform", "randoseru",
}

QUALITY_EXCLUDE = {
    "comic", "4koma", "multiple_views", "sketch", "lowres", "jpeg_artifacts", "watermark",
    "speech_bubble", "text_focus", "3d", "photo_(medium)", "cosplay", "ai-generated",
    "ai-assisted", "chibi", "monochrome", "greyscale", "censored", "character_sheet",
    "reference_sheet", "collage", "translation_request", "artist_logo", "dated", "signature",
    "web_address", "border", "letterboxed", "duplicate", "bad_id", "artist_name", "twitter_username",
    "patreon_username", "pixiv_username", "pixiv_id", "fanbox_username", "weibo_username",
    "instagram_username", "bluesky_username", "copyright_notice", "sample_watermark", "logo",
    "patreon_logo", "twitter_logo", "pixiv_logo",
}

FRAMING_TAGS = ["portrait", "upper_body", "cowboy_shot", "full_body"]


@dataclass
class FilterConfig:
    min_short_side: int = 768
    max_per_artist: int = 3
    exclude_tags: set[str] = field(default_factory=lambda: set(QUALITY_EXCLUDE))
    allowed_ext: set[str] = field(default_factory=lambda: {"jpg", "jpeg", "png", "webp"})
    min_score: int = 0


def _tags(post: dict) -> set[str]:
    return set(post.get("tag_string", "").split())


def filter_post(post: dict, character: str, cfg: FilterConfig | None = None) -> tuple[bool, str]:
    """Devolve (aceite, motivo). As regras de conteúdo vêm primeiro e não dependem de cfg."""
    cfg = cfg or FilterConfig()
    tags = _tags(post)
    rating = post.get("rating")

    if rating not in ALLOWED_RATINGS:
        return False, f"rating '{rating}' não permitido"
    if rating == "s" and tags & MINOR_TAGS:
        return False, "conteúdo sensitive com tags de menor"
    if post.get("is_deleted") or post.get("is_banned"):
        return False, "apagado/banido"
    if not post.get("file_url") and not post.get("large_file_url"):
        return False, "sem URL (post restrito)"

    chars = post.get("tag_string_character", "").split()
    if chars != [character]:
        return False, "mais do que uma personagem ou personagem diferente"
    if "solo" not in tags:
        return False, "não é solo"
    if post.get("file_ext", "").lower() not in cfg.allowed_ext:
        return False, f"formato {post.get('file_ext')}"
    w, h = post.get("image_width", 0), post.get("image_height", 0)
    if min(w, h) < cfg.min_short_side:
        return False, f"resolução baixa ({w}x{h})"
    bad = tags & cfg.exclude_tags
    if bad:
        return False, f"tag excluída: {sorted(bad)[0]}"
    if post.get("parent_id"):
        return False, "variante de outro post"
    if post.get("score", 0) < cfg.min_score:
        return False, "pontuação baixa"
    return True, "ok"


def _framing(post: dict) -> str:
    tags = _tags(post)
    for f in FRAMING_TAGS:
        if f in tags:
            return f
    return "other"


def select_posts(posts: Iterable[dict], target: int, cfg: FilterConfig | None = None) -> list[dict]:
    """Escolhe as melhores `target` imagens com diversidade de artistas e de enquadramento.

    Ordena por pontuação e faz round-robin pelos enquadramentos, respeitando o
    máximo por artista e eliminando MD5 repetidos.
    """
    cfg = cfg or FilterConfig()
    ranked = sorted(posts, key=lambda p: (p.get("score", 0), p.get("fav_count", 0)), reverse=True)
    buckets: dict[str, list[dict]] = defaultdict(list)
    for p in ranked:
        buckets[_framing(p)].append(p)

    per_artist: Counter[str] = Counter()
    seen_md5: set[str] = set()
    chosen: list[dict] = []
    order = FRAMING_TAGS + ["other"]
    while len(chosen) < target and any(buckets.values()):
        progressed = False
        for f in order:
            while buckets[f]:
                p = buckets[f].pop(0)
                artist = p.get("tag_string_artist", "") or "unknown"
                md5 = p.get("md5") or str(p.get("id"))
                if md5 in seen_md5 or (artist != "unknown" and per_artist[artist] >= cfg.max_per_artist):
                    continue
                seen_md5.add(md5)
                per_artist[artist] += 1
                chosen.append(p)
                progressed = True
                break
            if len(chosen) >= target:
                break
        if not progressed:
            break
    return chosen


def parse_query(text: str) -> tuple[str, str | None]:
    """'Riju - Legend of Zelda' -> ('riju', 'legend of zelda'). Aceita ' - ', ' | ', ' from ', '(série)'."""
    t = text.strip()
    m = re.match(r"^(.*?)\s*\((.+)\)\s*$", t)
    if m:
        return m.group(1).strip().lower(), m.group(2).strip().lower()
    for sep in (" - ", " – ", " | ", " from ", " de ", " da ", " do "):
        if sep in t.lower():
            i = t.lower().index(sep)
            return t[:i].strip().lower(), t[i + len(sep):].strip().lower()
    return t.lower(), None


def name_patterns(name: str) -> list[str]:
    """Padrões de pesquisa para o nome, nas duas ordens (o Danbooru usa apelido_nome)."""
    words = [w for w in re.split(r"[\s_]+", name.lower()) if w]
    if not words:
        return []
    pats = ["*" + "*".join(words) + "*"]
    if len(words) > 1:
        pats.append("*" + "*".join(reversed(words)) + "*")
    return pats


def _tokens(text: str) -> set[str]:
    stop = {"the", "of", "no", "a", "and", "to", "wo", "ga", "de", "da", "do"}
    return {w for w in re.split(r"[^a-z0-9]+", text.lower()) if w and w not in stop}


def series_match(series_query: str | None, copyrights: list[str], tag_name: str) -> float:
    """0-1: quanto a série escrita pelo utilizador bate com as séries/qualificador da tag."""
    if not series_query:
        return 0.0
    q = _tokens(series_query)
    if not q:
        return 0.0
    best = 0.0
    qualifier = re.findall(r"\(([^)]+)\)", tag_name.replace("_", " "))
    for c in [*copyrights, *qualifier]:
        ct = _tokens(c.replace("_", " "))
        if ct:
            best = max(best, len(q & ct) / len(q))
    return best


class DanbooruClient:
    def __init__(self, login: str | None = None, api_key: str | None = None,
                 min_interval: float | None = None, session=None):
        import requests

        self.session = session or requests.Session()
        self.session.headers["User-Agent"] = config.USER_AGENT
        self.auth = {"login": login, "api_key": api_key} if login and api_key else {}
        # sem conta: ~2 pedidos/s; com API key pode ser mais rápido
        self.min_interval = min_interval if min_interval is not None else (0.2 if self.auth else 0.6)
        self._last = 0.0

    def _get(self, path: str, params: dict) -> list | dict:
        wait = self.min_interval - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        for attempt in range(4):
            self._last = time.monotonic()
            r = self.session.get(f"{BASE_URL}{path}", params={**params, **self.auth}, timeout=30)
            if r.status_code == 429:
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            return r.json()
        raise RuntimeError("Danbooru continua a limitar pedidos (429). Tenta mais tarde ou usa uma API key.")

    def resolve_character(self, name: str, limit: int = 10) -> list[dict]:
        """Procura tags de personagem parecidas com o nome. Devolve [{name, post_count}]."""
        query = name.strip().lower().replace(" ", "_")
        rows = self._get("/tags.json", {
            "search[name_matches]": f"*{query}*",
            "search[category]": CHARACTER_CATEGORY,
            "search[order]": "count",
            "search[hide_empty]": "true",
            "limit": limit,
        })
        return [{"name": r["name"], "post_count": r.get("post_count", 0)} for r in rows
                if r.get("category") == CHARACTER_CATEGORY]

    def search_characters(self, text: str, limit: int = 6, previews: bool = True,
                          preview_dir: Path | None = None) -> list[dict]:
        """Procura personagens a partir do que o utilizador escreveu.

        Usa a autocompletação (apanha nomes alternativos/ingleses) e a pesquisa por
        padrão nas duas ordens do nome. Para cada candidata vai buscar a série e uma
        imagem de exemplo segura (rating general). Se o texto tiver a série
        ('Riju - Legend of Zelda'), as candidatas dessa série vêm primeiro.
        """
        name, series = parse_query(text)
        found: dict[str, dict] = {}
        try:
            for r in self._get("/autocomplete.json", {"search[query]": name.replace(" ", "_"),
                                                      "search[type]": "tag_query", "limit": 20}):
                if r.get("category") == CHARACTER_CATEGORY:
                    found.setdefault(r["value"], {"name": r["value"], "post_count": r.get("post_count", 0)})
        except Exception:
            pass  # a autocompletação é um extra; a pesquisa por padrão chega
        for pat in name_patterns(name):
            for r in self._get("/tags.json", {"search[name_matches]": pat, "search[category]": CHARACTER_CATEGORY,
                                             "search[order]": "count", "search[hide_empty]": "true",
                                             "limit": 20}):
                if r.get("category") == CHARACTER_CATEGORY:
                    found.setdefault(r["name"], {"name": r["name"], "post_count": r.get("post_count", 0)})

        cands = sorted(found.values(), key=lambda c: -c["post_count"])[: max(limit * 2, 10)]
        preview_dir = preview_dir or Path(tempfile.gettempdir()) / "animalora_previews"
        for c in cands:
            c["series"], c["preview"] = [], None
            try:
                rows = self._get("/posts.json", {"tags": f"{c['name']} solo", "limit": 20})
            except Exception:
                rows = []
            safe = [p for p in rows if p.get("rating") == "g" and (p.get("preview_file_url") or p.get("large_file_url"))]
            if rows:
                cr = Counter(t for p in rows for t in p.get("tag_string_copyright", "").split())
                c["series"] = [t for t, _ in cr.most_common(2)]
            if safe and previews:
                best = max(safe, key=lambda p: p.get("score", 0))
                c["preview"] = self._save_preview(best, preview_dir)
            c["series_score"] = series_match(series, c["series"], c["name"])
        cands.sort(key=lambda c: (-c["series_score"], -c["post_count"]))
        return cands[:limit]

    def _save_preview(self, post: dict, folder: Path) -> str | None:
        url = post.get("large_file_url") or post.get("preview_file_url")
        if not url:
            return None
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{post['id']}{Path(url.split('?')[0]).suffix or '.jpg'}"
        if not path.exists():
            try:
                r = self.session.get(url, timeout=30)
                r.raise_for_status()
                path.write_bytes(r.content)
            except Exception:
                return None
        return str(path)

    def iter_posts(self, character: str, max_pages: int = 10) -> Iterator[dict]:
        # 2 tags = limite das contas gratuitas; os outros filtros são feitos localmente
        for page in range(1, max_pages + 1):
            rows = self._get("/posts.json", {"tags": f"{character} solo", "limit": 200, "page": page})
            if not rows:
                return
            yield from rows

    def collect_candidates(self, character: str, limit: int = 160, cfg: FilterConfig | None = None,
                           max_pages: int = 10, log: Callable[[str], None] = print) -> list[dict]:
        cfg = cfg or FilterConfig()
        accepted, reasons = [], Counter()
        for post in self.iter_posts(character, max_pages=max_pages):
            ok, why = filter_post(post, character, cfg)
            if ok:
                accepted.append(post)
            else:
                reasons[why.split(":")[0].split("(")[0].strip()] += 1
            if len(accepted) >= limit:
                break
        log(f"Danbooru: {len(accepted)} posts passaram os filtros.")
        if reasons:
            log("Rejeitados: " + ", ".join(f"{k} ({v})" for k, v in reasons.most_common(6)))
        return accepted

    def collect(self, character: str, target: int = 40, cfg: FilterConfig | None = None,
                max_pages: int = 10, log: Callable[[str], None] = print) -> list[dict]:
        cands = self.collect_candidates(character, target * 4, cfg, max_pages, log)  # margem p/ diversidade
        chosen = select_posts(cands, target, cfg)
        log(f"{len(chosen)} escolhidos.")
        return chosen

    def download(self, posts: list[dict], dest: Path, log: Callable[[str], None] = print) -> list[Path]:
        dest.mkdir(parents=True, exist_ok=True)
        saved = []
        for i, p in enumerate(posts, 1):
            url = p.get("file_url") or p.get("large_file_url")
            ext = Path(url.split("?")[0]).suffix or f".{p.get('file_ext', 'jpg')}"
            path = dest / f"db_{p['id']}{ext}"
            if not path.exists():
                wait = self.min_interval - (time.monotonic() - self._last)
                if wait > 0:
                    time.sleep(wait)
                self._last = time.monotonic()
                r = self.session.get(url, timeout=60)
                r.raise_for_status()
                path.write_bytes(r.content)
            meta = {k: p.get(k) for k in (
                "id", "rating", "score", "md5", "image_width", "image_height", "tag_string_general",
                "tag_string_character", "tag_string_copyright", "tag_string_artist", "tag_string_meta")}
            if p.get("source_site") in ("gelbooru", "safebooru"):
                meta["source"] = (f"https://{p['source_site']}.{'com' if p['source_site'] == 'gelbooru' else 'org'}"
                                  f"/index.php?page=post&s=view&id={str(p['id'])[2:]}")
            else:
                meta["source"] = f"{BASE_URL}/posts/{p['id']}"
            path.with_suffix(".danbooru.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
            saved.append(path)
            log(f"[{i}/{len(posts)}] {path.name}")
        return saved
