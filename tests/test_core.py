import json
import tomllib
from pathlib import Path

import pytest
from PIL import Image

from animalora import config
from animalora.autosettings import DatasetInfo, LoraKind, Preset, plan_training
from animalora.captions import (CaptionOptions, TagSet, build_caption, find_identity_tags,
                                make_trigger, normalize_tag)
from animalora.evaluator import CheckpointScore, pick_best, score_checkpoints
from animalora.scraper.danbooru import filter_post, select_posts
from animalora.trainer import (build_dataset_config, build_train_args, parse_progress,
                               sample_prompts, to_toml)


# ------------------------------------------------------------------ autosettings
def test_character_small_dataset_16gb():
    p = plan_training(DatasetInfo(LoraKind.CHARACTER, 25, 16))
    assert p.rank == 8 and p.alpha == 8
    assert p.learning_rate == 1e-4
    assert p.batch_size == 2 and p.resolutions == [1024]
    assert 700 <= p.max_train_steps <= 1500
    assert p.gradient_checkpointing and not p.flip_aug
    assert 1 <= p.epochs <= 20
    assert p.save_every_n_epochs == 1 and p.sample_every_n_epochs == 1


def test_style_large_dataset_24gb():
    p = plan_training(DatasetInfo(LoraKind.STYLE, 120, 24))
    assert p.rank == 32 and p.learning_rate == 5e-5
    assert p.resolutions == [512, 1024, 1536]
    assert p.sigmoid_scale == 1.3


def test_low_vram_and_warnings():
    p = plan_training(DatasetInfo(LoraKind.CHARACTER, 6, 8))
    assert p.batch_size == 1 and p.resolutions == [768] and p.blocks_to_swap > 0
    assert any("mínimo" in w for w in p.warnings)


def test_presets_order():
    steps = [plan_training(DatasetInfo(LoraKind.STYLE, 60, 12, preset=pr)).max_train_steps
             for pr in (Preset.FAST, Preset.BALANCED, Preset.QUALITY)]
    assert steps[0] < steps[1] <= steps[2]


def test_multi_outfit():
    p = plan_training(DatasetInfo(LoraKind.CHARACTER, 45, 12, num_outfits=3))
    assert p.rank == 16 and 2000 <= p.max_train_steps <= 3200


# ------------------------------------------------------------------ captions
def test_normalize():
    assert normalize_tag("Long_Hair") == "long hair"
    assert normalize_tag("score_9") == "score_9"


def _ts(general, artist=(), rating="g"):
    return TagSet(general=list(general), character=["frieren"], copyright=["sousou no frieren"],
                  artist=list(artist), rating=rating)


def test_identity_and_character_caption():
    sets = [_ts(["1girl", "solo", "white hair", "green eyes", "pointy ears", "elf", "smile", "dress"]),
            _ts(["1girl", "solo", "white hair", "green eyes", "pointy ears", "elf", "sitting"]),
            _ts(["1girl", "solo", "white hair", "green eyes", "pointy ears", "elf", "red eyes"])]
    ident = find_identity_tags(sets)
    assert ident == ["green eyes", "white hair"]
    cap = build_caption(_ts(["1girl", "solo", "white hair", "green eyes", "pointy ears", "smile"], ["abe tsukasa"]),
                        CaptionOptions(LoraKind.CHARACTER, "frieren_lora", ident))
    tags = cap.split(", ")
    assert tags[0] == "frieren_lora" and tags[1] == "1girl" and "safe" not in tags
    assert "white hair" not in tags and "frieren" not in tags
    assert "pointy ears" in tags
    assert "smile" not in tags and "@abe tsukasa" not in tags  # só a personagem


def test_style_caption():
    ts = TagSet(general=["1girl", "solo", "watercolor (medium)", "flower field", "long hair"],
                artist=["someone"], rating="s")
    cap = build_caption(ts, CaptionOptions(LoraKind.STYLE, make_trigger("Meu Estilo", LoraKind.STYLE)))
    tags = cap.split(", ")
    assert tags[0] == "@meu estilo style" and "sensitive" in tags
    assert "watercolor (medium)" not in tags and "@someone" not in tags and "flower field" in tags


# ------------------------------------------------------------------ scraper
def post(i, **kw):
    base = dict(id=i, rating="g", file_url=f"https://x/{i}.png", file_ext="png", image_width=1200,
                image_height=1600, tag_string="frieren solo 1girl upper_body", tag_string_character="frieren",
                tag_string_artist=f"artist{i}", score=10 + i, md5=f"m{i}", parent_id=None)
    base.update(kw)
    return base


def test_filters_content_rules():
    assert filter_post(post(1), "frieren")[0]
    assert not filter_post(post(1, rating="e"), "frieren")[0]
    assert not filter_post(post(1, rating="q"), "frieren")[0]
    assert not filter_post(post(1, rating="s", tag_string="frieren solo loli"), "frieren")[0]
    assert filter_post(post(1, rating="s", tag_string="frieren solo swimsuit"), "frieren")[0]


def test_filters_quality():
    assert not filter_post(post(1, tag_string_character="frieren fern"), "frieren")[0]
    assert not filter_post(post(1, tag_string="frieren 1girl"), "frieren")[0]   # sem solo
    assert not filter_post(post(1, image_width=500), "frieren")[0]
    assert not filter_post(post(1, tag_string="frieren solo comic"), "frieren")[0]
    assert not filter_post(post(1, parent_id=5), "frieren")[0]


def test_select_artist_cap_and_dedupe():
    posts = [post(i, tag_string_artist="same") for i in range(10)] + [post(100 + i) for i in range(5)]
    posts.append(post(200, md5="m100"))
    chosen = select_posts(posts, 20)
    assert sum(p["tag_string_artist"] == "same" for p in chosen) == 3
    assert len({p["md5"] for p in chosen}) == len(chosen)


# ------------------------------------------------------------------ trainer
def test_toml_and_args(tmp_path):
    plan = plan_training(DatasetInfo(LoraKind.STYLE, 80, 16))
    ds = tomllib.loads(to_toml(build_dataset_config(plan, tmp_path / "dataset")))
    assert len(ds["datasets"]) == 2 and ds["datasets"][0]["resolution"] == [512, 512]
    assert ds["datasets"][1]["subsets"][0]["keep_tokens"] == 1
    args = tomllib.loads(to_toml(build_train_args(plan, tmp_path / "d.toml", tmp_path, "x", tmp_path / "p.txt")))
    assert args["network_module"] == "networks.lora_anima"
    assert args["network_train_unet_only"] is True
    assert args["max_train_epochs"] == plan.epochs and args["save_every_n_epochs"] == 1
    assert args["sample_every_n_epochs"] == 1
    assert args["qwen3"].endswith("qwen_3_06b_base.safetensors")


def test_progress_parse():
    line = "steps:  42%|████▏     | 420/1000 [05:01<06:55,  1.40it/s, avr_loss=0.0812]"
    assert parse_progress(line) == (420, 1000, 0.0812)
    assert parse_progress("loading model") is None


def test_sample_prompts_kinds():
    ps = sample_prompts(LoraKind.CHARACTER, "frieren_lora", ["1girl", "pointy ears"])
    assert len(ps) == 3 and all("frieren_lora" in p.prompt for p in ps)
    for k in (LoraKind.STYLE, LoraKind.CONCEPT):
        assert len(sample_prompts(k, "@x", [])) == 3
    assert "1girl, solo, pointy ears" in ps[0].prompt and ps[0].prompt.count("1girl") == 1


# ------------------------------------------------------------------ evaluator
def test_pick_best_prefers_earliest_good():
    scores = [CheckpointScore(250, 0.3, 0.0), CheckpointScore(500, 0.7, 0.1),
              CheckpointScore(750, 0.9, 0.2), CheckpointScore(1000, 0.95, 0.3),
              CheckpointScore(1250, 1.0, 0.8)]
    # 1250 tem fuga alta; entre os limpos o melhor é 0.95, e 750 (0.9 >= 0.855) é o mais cedo
    assert pick_best(scores).epoch == 750


def test_score_checkpoints(tmp_path):
    samples = {500: {0: tmp_path / "a.png", 1: tmp_path / "b.png"}}
    fake = lambda paths: [TagSet(general=["white hair", "green eyes"]), TagSet(general=["white hair"])]
    s = score_checkpoints(samples, ["target", "preservation"], ["white hair", "green eyes"], fake)[0]
    assert s.identity == 1.0 and s.leak == 0.5


# ------------------------------------------------------------------ pipeline (sem rede nem GPU)
class FakeTagger:
    def tag_images(self, paths):
        return [TagSet(general=["1girl", "solo", "blue hair", "red eyes", "cat ears", "smile"], rating="g")
                for _ in paths]


def test_pipeline_end_to_end(tmp_path, monkeypatch):
    from animalora.pipeline import Project

    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    src = tmp_path / "imgs"
    src.mkdir()
    import random
    for i in range(24):
        rnd = random.Random(i)
        im = Image.new("RGB", (32, 32))
        im.putdata([tuple(rnd.randrange(256) for _ in range(3)) for _ in range(32 * 32)])
        im.resize((1024, 1024), Image.Resampling.NEAREST).save(src / f"{i}.png")
    Image.new("RGB", (200, 200)).save(src / "tiny.png")

    p = Project.create("Teste Char", LoraKind.CHARACTER, vram_gb=16, base_dir=tmp_path / "projects")
    p.import_images(sorted(src.iterdir()))
    summary = p.prepare(log=lambda s: None)
    assert summary.startswith("24 imagens")
    caps = p.caption(tagger=FakeTagger(), log=lambda s: None)
    first = next(iter(caps.values())).split(", ")
    assert first[0] == "teste_char_lora" and "blue hair" not in first and "cat ears" in first
    assert "cat ears" in p.state.class_words
    plan = p.plan()
    assert plan.rank == 8
    paths = p.write_configs()
    train = tomllib.loads(paths["train"].read_text())
    assert train["save_every_n_epochs"] == 1 and train["sample_every_n_epochs"] == 1
    prompts = json.loads(paths["prompts"].with_suffix(".json").read_text())
    assert len(prompts) == 3

    # simula o que o sd-scripts grava em 2 épocas e confirma que a app encontra tudo
    out = p.root / "output"
    (out / "sample").mkdir(parents=True)
    for ep in (0, 1, 2):
        for i in range(3):
            Image.new("RGB", (8, 8)).save(out / "sample" / f"Teste_Char_e{ep:06d}_{i:02d}_20261215_42.png")
    (out / "Teste_Char-000001.safetensors").write_bytes(b"x")
    eps = p.samples_by_epoch()
    assert list(eps) == [1, 2] and all(len(v) == 3 for v in eps.values())
    assert p.checkpoint_for_epoch(1).name == "Teste_Char-000001.safetensors"
    reloaded = Project.load("Teste Char", base_dir=tmp_path / "projects")
    assert reloaded.state.status == "planned"


# ------------------------------------------------------------------ cliente Danbooru com sessão falsa
class FakeResp:
    def __init__(self, data=None, content=b"", status=200):
        self._d, self.content, self.status_code = data, content, status

    def json(self):
        return self._d

    def raise_for_status(self):
        pass


class FakeSession:
    def __init__(self, pages):
        self.pages, self.headers, self.calls = pages, {}, []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params))
        if url.endswith("/tags.json"):
            return FakeResp([{"name": "frieren", "post_count": 12000, "category": 4},
                             {"name": "frieren_(cosplay)", "post_count": 3, "category": 1}])
        if url.endswith("/posts.json"):
            return FakeResp(self.pages.get(params["page"], []))
        return FakeResp(content=b"\x89PNG fake")


def test_client_collect_and_download(tmp_path):
    from animalora.scraper.danbooru import DanbooruClient

    page1 = [post(i) for i in range(30)] + [post(99, rating="e")]
    s = FakeSession({1: page1})
    c = DanbooruClient(session=s, min_interval=0)
    assert c.resolve_character("Frieren") == [{"name": "frieren", "post_count": 12000}]
    chosen = c.collect("frieren", target=10, log=lambda m: None)
    assert len(chosen) == 10 and all(p["rating"] == "g" for p in chosen)
    assert s.calls[1][1]["tags"] == "frieren solo"
    files = c.download(chosen, tmp_path, log=lambda m: None)
    meta = json.loads(files[0].with_suffix(".danbooru.json").read_text())
    assert meta["tag_string_character"] == "frieren" and "source" in meta


def test_score_skips_epoch_zero(tmp_path):
    samples = {0: {0: tmp_path / "a.png"}, 1: {0: tmp_path / "b.png"}}
    fake = lambda paths: [TagSet(general=["white hair"]) for _ in paths]
    scores = score_checkpoints(samples, ["target"], ["white hair"], fake)
    assert [s.epoch for s in scores] == [1]


# ------------------------------------------------------------------ auto-tag + fontes + prompt final
def test_merge_tagsets_and_blacklist():
    from animalora.captions import merge_tagsets
    human = TagSet(general=["1girl", "solo", "white hair"], character=["frieren"], artist=["abe"], rating="g")
    auto = TagSet(general=["white hair", "outdoors", "virtual youtuber"], rating="s")
    m = merge_tagsets(human, auto)
    assert m.general == ["1girl", "solo", "white hair", "outdoors", "virtual youtuber"]
    assert m.rating == "g" and m.artist == ["abe"]
    cap = build_caption(m, CaptionOptions(LoraKind.CONCEPT, "t"))
    assert "virtual youtuber" not in cap and "outdoors" in cap


def test_gelbooru_conversion_uses_same_rules():
    from animalora.scraper.gelbooru import to_danbooru_like
    gb = {"id": 5, "rating": "sensitive", "file_url": "https://img/x.jpg", "width": 1000, "height": 1400,
          "tags": "frieren solo 1girl white_hair", "score": 30, "md5": "abc", "parent_id": 0}
    p = to_danbooru_like(gb, "frieren")
    assert p["rating"] == "s" and filter_post(p, "frieren")[0]
    assert not filter_post(to_danbooru_like(dict(gb, tags="frieren solo loli"), "frieren"), "frieren")[0]
    assert not filter_post(to_danbooru_like(dict(gb, rating="explicit"), "frieren"), "frieren")[0]
    assert not filter_post(to_danbooru_like(dict(gb, tags="frieren solo 2girls"), "frieren"), "frieren")[0]


class FakeSource:
    def __init__(self, posts):
        self.posts = posts

    def collect_candidates(self, character, limit, cfg=None, log=print):
        return self.posts


def test_collect_from_sources_dedupes():
    from animalora.scraper import collect_from_sources
    a = FakeSource([post(i) for i in range(5)])
    b = FakeSource([post(i, id=f"gb{i}") for i in range(3, 8)])  # md5 m3, m4 repetidos
    chosen = collect_from_sources("frieren", 20, [a, b], log=lambda m: None)
    assert len(chosen) == 8 and len({p["md5"] for p in chosen}) == 8


def test_prompt_card_and_replace(tmp_path):
    from animalora.pipeline import Project
    p = Project.create("Card", LoraKind.CHARACTER, base_dir=tmp_path)
    p.state.identity_tags = ["white hair", "green eyes"]
    p.state.class_words = ["1girl", "pointy ears"]
    for i in range(4):
        Image.new("RGB", (8, 8)).save(p.dataset / f"{i}.png")
        extra = ", white capelet, earrings" if i < 3 else ""
        (p.dataset / f"{i}.txt").write_text(f"card_lora, safe, 1girl, solo, pointy ears, smile{extra}")
    c = p.prompt_card()
    assert c["minimal"] == "card_lora, 1girl, solo, pointy ears"
    assert "white hair" in c["full"] and "white capelet" in c["full"] and "earrings" in c["full"]
    assert "smile" not in c["outfit_tags"]
    assert p.write_prompt_card().read_text().count("card_lora") >= 2
    p.bulk_edit(replace={"smile": "grin"})
    assert "grin" in (p.dataset / "0.txt").read_text() and dict(p.tag_frequency())["grin"] == 4



def test_character_only_vs_pose():
    ts = TagSet(general=["1girl", "solo", "white hair", "twintails", "black dress", "earrings", "cat ears",
                         "smile", "sitting", "outdoors", "cowboy shot", "from side", "night", "holding cup"],
                artist=["abe"], meta=["anime screenshot"], rating="g")
    char = build_caption(ts, CaptionOptions(LoraKind.CHARACTER, "c_lora", ["white hair"])).split(", ")
    assert char == ["c_lora", "1girl", "solo", "twintails", "black dress", "earrings", "cat ears"]
    pose = build_caption(ts, CaptionOptions(LoraKind.POSE, "p_lora")).split(", ")
    for t in ("sitting", "cowboy shot", "from side", "white hair", "black dress"):
        assert t in pose
    assert plan_training(DatasetInfo(LoraKind.POSE, 30, 16)).rank == 8


def test_safebooru_fallback_without_key():
    from animalora.scraper.gelbooru import AutoGelbooru, to_danbooru_like

    sb = {"id": 7, "directory": "ab/cd", "image": "x.png", "hash": "h7", "width": 1200, "height": 1500,
          "rating": "general", "tags": "frieren solo 1girl", "score": 3, "parent_id": 0}
    p = to_danbooru_like(sb, "frieren", "safebooru")
    assert p["file_url"] == "https://safebooru.org/images/ab/cd/x.png" and p["md5"] == "h7"
    assert filter_post(p, "frieren")[0]

    class S:
        headers = {}
        def __init__(self): self.urls = []
        def get(self, url, params=None, timeout=None):
            self.urls.append(url)
            if "gelbooru" in url:
                return FakeResp(status=401)
            return FakeResp([dict(sb, id=i, hash=f"h{i}") for i in range(5)] if params["pid"] == 0 else [],
                            content=b"x")
    s = S()
    logs = []
    got = AutoGelbooru(session=s).collect_candidates("frieren", log=logs.append)
    assert len(got) == 5 and all("safebooru" in u for u in s.urls)
    s2 = S()
    got = AutoGelbooru("k", "u", session=s2).collect_candidates("frieren", log=logs.append)
    assert len(got) == 5 and "gelbooru" in s2.urls[0] and any("Safebooru" in l for l in logs)


def test_training_monitor_eta():
    from datetime import datetime
    from animalora.monitor import TrainingMonitor, fmt_duration
    m = TrainingMonitor(total_epochs=10, started=0.0)
    assert "a preparar" in m.text(now=30)
    m.update(1, 1000, None, now=60)          # 1.º passo ao fim de 60 s (cache)
    m.update(101, 1000, 0.08, now=160)       # 100 passos em 100 s -> 1 s/passo
    assert m.sec_per_step(now=160) == 1.0
    assert m.remaining(now=160) == 899
    assert m.epoch() == 2
    t = m.text(now=160, wall=datetime(2026, 12, 15, 22, 0))
    assert "Decorrido 02:40" in t and "Restante 14:59" in t and "Fim previsto 22:14" in t
    assert "época 2/10" in t and "loss 0.0800" in t
    assert fmt_duration(3725) == "1:02:05"


def test_monitor_reads_epoch_line():
    from animalora.monitor import TrainingMonitor
    m = TrainingMonitor(total_epochs=10, started=0.0)
    m.update(50, 1000, now=10)
    m.read_line("\nepoch 3/12")
    m.read_line("steps:  5%| 50/1000 epoch 9/9 fake")  # só linhas "epoch X/Y" inteiras contam
    assert m.epoch() == 3 and m.total_epochs == 12
    assert "época 3/12" in m.text(now=20)


# ------------------------------------------------------------------ escolher a personagem certa
def test_parse_query_and_series_match():
    from animalora.scraper.danbooru import name_patterns, parse_query, series_match
    assert parse_query("Riju - Legend of Zelda") == ("riju", "legend of zelda")
    assert parse_query("Riju (Zelda)") == ("riju", "zelda")
    assert parse_query("frieren") == ("frieren", None)
    assert name_patterns("Miku Hatsune") == ["*miku*hatsune*", "*hatsune*miku*"]
    assert series_match("legend of zelda", ["the_legend_of_zelda:_breath_of_the_wild"], "riju") == 1.0
    assert series_match("zelda", [], "riju_(zelda)") == 1.0
    assert series_match("pokemon", ["the_legend_of_zelda"], "riju") == 0.0


def test_search_characters_ranks_by_series(tmp_path):
    from animalora.scraper.danbooru import DanbooruClient

    class S:
        headers = {}
        def get(self, url, params=None, timeout=None):
            if url.endswith("/autocomplete.json"):
                return FakeResp([{"value": "riju_(other)", "post_count": 900, "category": 4},
                                 {"value": "riju", "post_count": 500, "category": 4}])
            if url.endswith("/tags.json"):
                return FakeResp([{"name": "riju", "post_count": 500, "category": 4}])
            if url.endswith("/posts.json"):
                cr = "the_legend_of_zelda" if params["tags"].startswith("riju solo") else "other_game"
                return FakeResp([{"id": 1, "rating": "g", "score": 5, "tag_string_copyright": cr,
                                  "preview_file_url": "https://cdn/x.jpg"},
                                 {"id": 2, "rating": "e", "score": 99, "tag_string_copyright": cr,
                                  "preview_file_url": "https://cdn/y.jpg"}])
            return FakeResp(content=b"img")

    c = DanbooruClient(session=S(), min_interval=0)
    res = c.search_characters("Riju - Legend of Zelda", preview_dir=tmp_path)
    assert res[0]["name"] == "riju" and res[0]["series"] == ["the_legend_of_zelda"]
    assert res[0]["preview"].endswith("1.jpg")   # só imagens rating general como exemplo
    no_series = c.search_characters("riju", preview_dir=tmp_path)
    assert no_series[0]["name"] == "riju_(other)"  # sem série, ordena por popularidade


# ------------------------------------------------------------------ marcas de água
def test_watermark_tag_always_in_caption():
    ts = TagSet(general=["1girl", "solo", "black dress", "signature", "smile"], rating="g")
    cap = build_caption(ts, CaptionOptions(LoraKind.CHARACTER, "c_lora")).split(", ")
    assert "signature" in cap and "smile" not in cap


class WMTagger:
    def tag_images(self, paths):
        return [TagSet(general=["1girl", "solo", "blue hair"] + (["watermark"] if p.stem in {"0", "1"} else []),
                       rating="g") for p in paths]


def _make_project(tmp_path, n):
    from animalora.pipeline import Project
    import random
    p = Project.create("WM", LoraKind.CHARACTER, base_dir=tmp_path)
    for i in range(n):
        rnd = random.Random(i)
        im = Image.new("RGB", (16, 16))
        im.putdata([tuple(rnd.randrange(256) for _ in range(3)) for _ in range(256)])
        im.resize((800, 800), Image.Resampling.NEAREST).save(p.raw / f"{i}.png")
    p.prepare(log=lambda s: None)
    return p


def test_watermarked_images_excluded(tmp_path):
    p = _make_project(tmp_path, 14)
    logs = []
    caps = p.caption(tagger=WMTagger(), log=logs.append)
    assert "0.png" not in caps and "1.png" not in caps and len(caps) == 12
    assert (p.excluded / "0.png").exists() and not (p.dataset / "0.png").exists()
    assert any("excluídas" in l for l in logs)
    assert p.restore_excluded() == 2 and (p.dataset / "0.png").exists()


def test_watermarked_kept_when_too_few(tmp_path):
    p = _make_project(tmp_path, 11)   # tirar 2 deixava 9 < 10
    caps = p.caption(tagger=WMTagger(), log=lambda s: None)
    assert len(caps) == 11 and "watermark" in caps["0.png"]



def test_no_shuffle_with_text_encoder_cache(tmp_path):
    # o sd-scripts recusa shuffle_caption/caption_tag_dropout com cache do text encoder
    for vram in (8, 12, 16, 24):
        plan = plan_training(DatasetInfo(LoraKind.CHARACTER, 30, vram))
        ds = tomllib.loads(to_toml(build_dataset_config(plan, tmp_path)))
        args = tomllib.loads(to_toml(build_train_args(plan, tmp_path / "d.toml", tmp_path, "x", None)))
        sub = ds["datasets"][0]["subsets"][0]
        if args["cache_text_encoder_outputs"]:
            assert sub["shuffle_caption"] is False and sub["caption_tag_dropout_rate"] == 0.0
    assert plan_training(DatasetInfo(LoraKind.CHARACTER, 30, 16)).cache_text_encoder is False
    assert plan_training(DatasetInfo(LoraKind.CHARACTER, 30, 8)).cache_text_encoder is True


def test_explain_error():
    from animalora.trainer import explain_error
    assert "VRAM" in explain_error(["...", "torch.OutOfMemoryError: CUDA out of memory"])
    assert explain_error(["tudo bem"]) is None


def test_list_open_and_archive(tmp_path):
    from animalora.pipeline import Project
    p = Project.create("Riju", LoraKind.CHARACTER, base_dir=tmp_path)
    Project.create("Outra", LoraKind.STYLE, base_dir=tmp_path)
    assert set(Project.list_projects(tmp_path)) == {"Riju", "Outra"}
    assert "Personagem" in Project.load("Riju", base_dir=tmp_path).summary()
    out = p.root / "output"
    assert p.archive_previous_run() is None          # nada para guardar
    (out / "Riju-000001.safetensors").write_bytes(b"x")
    (out / "sample").mkdir()
    (out / "sample" / "a.png").write_bytes(b"x")
    dest = p.archive_previous_run()
    assert (dest / "Riju-000001.safetensors").exists() and (dest / "sample" / "a.png").exists()
    assert not (out / "Riju-000001.safetensors").exists() and (out / "anteriores").exists()
