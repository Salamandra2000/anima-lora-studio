"""Segunda fonte de imagens: Gelbooru (ideia do Dataset Maker do hollowstrawberry).

O Gelbooru aceita mais tags por pesquisa, por isso as exclusões vão logo na
query. Com conta (API key + user ID) usa o Gelbooru; sem conta, a app usa
sozinha o Safebooru, que tem a mesma API e as mesmas tags mas só imagens
seguras. Os posts são convertidos para o formato do Danbooru, para passarem
exatamente pelos mesmos filtros (incluindo as regras de conteúdo).
"""

from __future__ import annotations

import time
from collections import Counter
from typing import Callable, Iterator

from .. import config
from .danbooru import FilterConfig, filter_post

BASE_URL = "https://gelbooru.com/index.php"
RATING_MAP = {"general": "g", "safe": "g", "sensitive": "s", "questionable": "q", "explicit": "e"}
QUERY_EXCLUDE = ["-rating:questionable", "-rating:explicit", "-comic", "-monochrome", "-greyscale",
                 "-sketch", "-multiple_views", "-4koma", "-ai-generated", "-watermark", "-signature"]
MULTI_CHAR = {"multiple_girls", "multiple_boys", "2girls", "3girls", "2boys", "3boys", "group"}


class NeedsKey(RuntimeError):
    pass


def to_danbooru_like(post: dict, character: str, site: str = "gelbooru") -> dict:
    """Converte um post do Gelbooru/Safebooru para os campos que o filtro e as legendas usam."""
    tags = post.get("tags", "").split()
    url = post.get("file_url") or ""
    if not url and post.get("directory") and post.get("image"):  # Safebooru não manda file_url
        url = f"https://safebooru.org/images/{post['directory']}/{post['image']}"
    ext = url.rsplit(".", 1)[-1].lower() if "." in url else ""
    # O Gelbooru não separa as tags por categoria: num post solo com a tag da personagem
    # e sem tags de grupo, assumimos que a personagem é só essa.
    is_single = character in tags and not (set(tags) & MULTI_CHAR)
    return {
        "id": f"{'gb' if site == 'gelbooru' else 'sb'}{post.get('id')}",
        "rating": RATING_MAP.get(post.get("rating", ""), post.get("rating")),
        "file_url": url,
        "file_ext": ext,
        "image_width": int(post.get("width") or 0),
        "image_height": int(post.get("height") or 0),
        "tag_string": " ".join(tags),
        "tag_string_character": character if is_single else " ".join([character, "_other_"]),
        "tag_string_general": " ".join(t for t in tags if t != character),
        "tag_string_artist": "",
        "tag_string_copyright": "",
        "tag_string_meta": "",
        "score": int(post.get("score") or 0),
        "md5": post.get("md5") or post.get("hash"),
        "parent_id": post.get("parent_id") or None,
        "source_site": site,
    }


class GelbooruClient:
    base_url = BASE_URL
    site = "gelbooru"

    def __init__(self, api_key: str | None = None, user_id: str | None = None,
                 min_interval: float = 0.5, session=None):
        import requests

        self.session = session or requests.Session()
        self.session.headers["User-Agent"] = config.USER_AGENT
        self.auth = {"api_key": api_key, "user_id": user_id} if api_key and user_id else {}
        self.min_interval = min_interval
        self._last = 0.0

    def _get(self, params: dict) -> dict:
        wait = self.min_interval - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()
        base = {"page": "dapi", "s": "post", "q": "index", "json": 1}
        r = self.session.get(self.base_url, params={**base, **params, **self.auth}, timeout=30)
        if r.status_code in (401, 403):
            raise NeedsKey(f"O {self.site} recusou o pedido (precisa de API key e user ID).")
        r.raise_for_status()
        try:
            data = r.json() if r.content.strip() else []
        except ValueError:
            raise NeedsKey(f"O {self.site} não devolveu dados (provavelmente precisa de conta).")
        return data if isinstance(data, dict) else {"post": data}

    def iter_posts(self, character: str, max_pages: int = 10) -> Iterator[dict]:
        query = " ".join([character, "solo", *QUERY_EXCLUDE, "sort:score"])
        for pid in range(max_pages):
            rows = self._get({"tags": query, "limit": 100, "pid": pid}).get("post") or []
            if not rows:
                return
            for row in rows:
                yield to_danbooru_like(row, character, self.site)

    def collect_candidates(self, character: str, limit: int = 160, cfg: FilterConfig | None = None,
                           max_pages: int = 10, log: Callable[[str], None] = print) -> list[dict]:
        cfg = cfg or FilterConfig()
        accepted, reasons = [], Counter()
        for post in self.iter_posts(character, max_pages):
            ok, why = filter_post(post, character, cfg)
            if ok:
                accepted.append(post)
            else:
                reasons[why.split(":")[0].split("(")[0].strip()] += 1
            if len(accepted) >= limit:
                break
        log(f"{self.site.capitalize()}: {len(accepted)} posts passaram os filtros.")
        return accepted


class SafebooruClient(GelbooruClient):
    """Mesma API e tags do Gelbooru, sem conta. Só tem imagens seguras."""
    base_url = "https://safebooru.org/index.php"
    site = "safebooru"

    def __init__(self, min_interval: float = 0.5, session=None):
        super().__init__(min_interval=min_interval, session=session)


class AutoGelbooru:
    """Usa o Gelbooru se houver conta; senão (ou se a conta falhar) passa sozinho para o Safebooru."""

    def __init__(self, api_key: str | None = None, user_id: str | None = None, session=None):
        self.gel = GelbooruClient(api_key, user_id, session=session) if api_key and user_id else None
        self.safe = SafebooruClient(session=session)

    def collect_candidates(self, character: str, limit: int = 160, cfg: FilterConfig | None = None,
                           max_pages: int = 10, log: Callable[[str], None] = print) -> list[dict]:
        if self.gel:
            try:
                return self.gel.collect_candidates(character, limit, cfg, max_pages, log)
            except NeedsKey as exc:
                log(f"⚠ {exc} A usar o Safebooru.")
        else:
            log("Sem conta do Gelbooru: a usar o Safebooru (mesmas tags, só imagens seguras).")
        return self.safe.collect_candidates(character, limit, cfg, max_pages, log)
