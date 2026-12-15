"""Linha de comandos.

Exemplos:
  animalora setup                                   # descarrega modelos + sd-scripts
  animalora find "frieren"                          # procura a tag da personagem
  animalora auto frieren --kind character --download frieren --vram 16
  animalora auto meu_estilo --kind style --images ./pasta --vram 16 --no-train
  animalora ui                                      # interface (desktop)
  animalora serve                                   # API (web)
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from . import config
from .autosettings import LoraKind, Preset, explain


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="animalora", description="Anima LoRA Studio")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("setup", help="descarrega modelos e instala o sd-scripts")

    f = sub.add_parser("find", help="procura tags de personagem no Danbooru")
    f.add_argument("name")

    a = sub.add_parser("auto", help="pipeline completo")
    a.add_argument("project")
    a.add_argument("--kind", choices=[k.value for k in LoraKind], default="character")
    src = a.add_mutually_exclusive_group(required=True)
    src.add_argument("--images", type=Path, help="pasta com imagens próprias")
    src.add_argument("--download", metavar="CHARACTER_TAG", help="tag de personagem do Danbooru")
    a.add_argument("--count", type=int, default=40, help="nº de imagens a descarregar")
    a.add_argument("--gelbooru", nargs=2, metavar=("USER_ID", "API_KEY"), help="junta o Gelbooru como fonte")
    a.add_argument("--vram", type=float, default=16)
    a.add_argument("--preset", choices=[p.value for p in Preset], default="balanced")
    a.add_argument("--trigger")
    a.add_argument("--no-train", action="store_true", help="só prepara e gera as configs")

    ui = sub.add_parser("ui", help="abre a interface gráfica")
    ui.add_argument("--share", action="store_true")
    ui.add_argument("--port", type=int, default=7860)

    sv = sub.add_parser("serve", help="arranca a API HTTP")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)

    args = ap.parse_args(argv)

    if args.cmd == "setup":
        from .models import download_models, install_sd_scripts
        install_sd_scripts()
        download_models()
        print("Pronto.")
    elif args.cmd == "find":
        from .scraper.danbooru import DanbooruClient
        for c in DanbooruClient().search_characters(args.name):
            series = ", ".join(c["series"][:1])
            print(f"{c['name']:40s} {series:40s} {c['post_count']:>8} posts  {c.get('preview') or ''}")
    elif args.cmd == "auto":
        from .pipeline import Project
        p = Project.create(args.project, LoraKind(args.kind), vram_gb=args.vram, preset=Preset(args.preset))
        if args.download:
            if args.gelbooru:
                p.download_character(args.download, target=args.count, sources=("danbooru", "gelbooru"),
                                     gelbooru_user=args.gelbooru[0], gelbooru_key=args.gelbooru[1])
            else:
                p.download_character(args.download, target=args.count)
        else:
            p.import_images(sorted(args.images.iterdir()))
        print(p.prepare())
        p.caption(trigger=args.trigger)
        print(explain(p.plan()))
        paths = p.write_configs()
        print(f"Configs em {paths['train'].parent}")
        if not args.no_train:
            def epoch_done(ep, imgs):
                print(f"\n💾 Época {ep} gravada: {p.checkpoint_for_epoch(ep)}")
                for i in imgs[:3]:
                    print(f"   🖼 {i}")
            p.train(on_progress=lambda s, t, l: print(f"\r{s}/{t} loss={l}", end=""), log=lambda _: None,
                    on_epoch=epoch_done)
            p.evaluate()
            card = p.prompt_card()
            print("\n🎯 Para gerar:\n  " + card["minimal"] + "\n  completo: " + card["full"])
    elif args.cmd == "ui":
        from .ui import build_ui
        from .hardware import in_colab
        colab = in_colab()
        # no Colab é preciso um link público (share) e não há browser local para abrir
        build_ui().queue().launch(server_port=args.port, share=args.share or colab, inbrowser=not colab,
                                  allowed_paths=[str(config.PROJECTS_DIR),
                                                 str(Path(tempfile.gettempdir()) / "animalora_previews")])
    elif args.cmd == "serve":
        import uvicorn
        from .server import app
        uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
