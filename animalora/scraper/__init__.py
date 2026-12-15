from typing import Callable

from .danbooru import DanbooruClient, FilterConfig, filter_post, select_posts  # noqa: F401
from .gelbooru import AutoGelbooru, GelbooruClient, SafebooruClient  # noqa: F401


def collect_from_sources(character: str, target: int, clients: list, cfg: FilterConfig | None = None,
                         log: Callable[[str], None] = print) -> list[dict]:
    """Junta candidatos de várias fontes, tira duplicados por MD5 e escolhe os melhores.

    As pontuações do Danbooru e do Gelbooru não têm a mesma escala; cada fonte é
    normalizada pelo seu máximo antes da seleção.
    """
    pool: list[dict] = []
    seen: set[str] = set()
    for client in clients:
        try:
            cands = client.collect_candidates(character, limit=target * 4, cfg=cfg, log=log)
        except Exception as exc:  # uma fonte a falhar não deve parar a outra
            log(f"⚠ {client.__class__.__name__}: {exc}")
            continue
        top = max((c.get("score", 0) for c in cands), default=1) or 1
        for c in cands:
            key = c.get("md5") or str(c["id"])
            if key in seen:
                continue
            seen.add(key)
            c = dict(c, score=round(100 * c.get("score", 0) / top))
            pool.append(c)
    chosen = select_posts(pool, target, cfg)
    log(f"{len(pool)} candidatos únicos; {len(chosen)} escolhidos.")
    return chosen
