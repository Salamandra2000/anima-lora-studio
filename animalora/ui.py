"""Interface Gradio. Corre localmente (desktop) ou num servidor (web)."""

from __future__ import annotations

from pathlib import Path

import gradio as gr

from .autosettings import LoraKind, Preset, explain
from .dataset import list_images
from .hardware import gpu_info, in_colab, precision, suggested_vram
from .pipeline import Project

def CopyBox(**kw) -> gr.Textbox:
    """Caixa de texto com botão de copiar (o nome da opção mudou entre versões do Gradio)."""
    for extra in ({"buttons": ["copy"]}, {"show_copy_button": True}, {}):
        try:
            return gr.Textbox(**kw, **extra)
        except TypeError:
            continue
    return gr.Textbox(**kw)


KIND_LABELS = {"Personagem": LoraKind.CHARACTER, "Estilo": LoraKind.STYLE, "Pose": LoraKind.POSE,
               "Conceito": LoraKind.CONCEPT}
PRESET_LABELS = {"Rápido": Preset.FAST, "Equilibrado": Preset.BALANCED, "Qualidade": Preset.QUALITY}


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Anima LoRA Studio") as demo:
        gr.Markdown("# 🎨 Anima LoRA Studio\nTreino automático de LoRAs de personagem e estilo para o Anima.")
        state = gr.State(None)  # nome do projeto

        with gr.Tab("1 · Projeto"):
            with gr.Accordion("📂 Abrir um projeto que já existe", open=True):
                with gr.Row():
                    existing = gr.Dropdown(label="Projetos", choices=Project.list_projects(), scale=4)
                    refresh_btn = gr.Button("🔄", scale=0, min_width=50)
                open_btn = gr.Button("Abrir projeto")
                gr.Markdown("Depois de abrir, podes ir direto ao separador 4 ou 5 e treinar outra vez. "
                            "O treino anterior fica guardado em `output/anteriores`.")
            gr.Markdown("### Ou cria um novo")
            name = gr.Textbox(label="Nome do projeto", placeholder="ex.: frieren")
            kind = gr.Radio(list(KIND_LABELS), value="Personagem", label="Tipo de LoRA",
                            info="Personagem: legendas só com a personagem (sem poses nem cenários). "
                                 "Pose: as legendas incluem poses e enquadramento.")
            gi = gpu_info()
            vram = gr.Slider(6, 48, value=suggested_vram(), step=2, label="VRAM a usar (GB)",
                             info=(f"GPU detetada: {gi['name']} ({gi['vram_gb']} GB, {precision()}). "
                                   if gi["name"] else "") +
                                  ("No Colab usa a placa toda." if in_colab() else
                                   "Sugestão com ~4 GB livres para usares o PC durante o treino."))
            preset = gr.Radio(list(PRESET_LABELS), value="Equilibrado", label="Preset")
            create_btn = gr.Button("Criar projeto", variant="primary")
            create_out = gr.Markdown()

        with gr.Tab("2 · Imagens"):
            with gr.Tab("Imagens próprias"):
                files = gr.File(file_count="multiple", file_types=["image"], label="Arrasta as imagens")
                upload_btn = gr.Button("Importar")
            with gr.Tab("Download por personagem"):
                char_q = gr.Textbox(label="Nome da personagem",
                                    placeholder="ex.: frieren  ou  Riju - Legend of Zelda",
                                    info="Podes juntar a série depois de ' - ' para eu acertar à primeira.")
                find_btn = gr.Button("Procurar")
                find_msg = gr.Markdown()
                cand_gallery = gr.Gallery(label="É esta? Clica na imagem da personagem certa", columns=6,
                                          height=300, allow_preview=False)
                cands_state = gr.State([])
                char_pick = gr.Dropdown(label="Personagem escolhida", choices=[])
                count = gr.Slider(15, 100, value=40, step=5, label="Nº de imagens")
                sources = gr.CheckboxGroup(["Danbooru", "Gelbooru"], value=["Danbooru", "Gelbooru"],
                                           label="Fontes",
                                           info="Sem conta, o Gelbooru é substituído automaticamente pelo "
                                                "Safebooru (mesmas tags, só imagens seguras).")
                with gr.Accordion("Conta Gelbooru (opcional, fica guardada neste PC)", open=False):
                    gb_user = gr.Textbox(label="User ID")
                    gb_key = gr.Textbox(label="API key", type="password")
                gr.Markdown("Só imagens **solo**, ratings *general* e *sensitive*, com filtros de qualidade "
                            "e no máximo 3 imagens por artista. As imagens recebem as tags do site **e** "
                            "auto-tag por cima.")
                dl_btn = gr.Button("Descarregar", variant="primary")
            img_log = gr.Textbox(label="Registo", lines=8)

        with gr.Tab("3 · Dataset e tags"):
            no_wm = gr.Checkbox(value=True, label="Excluir imagens com marca de água / assinatura (recomendado)",
                                info="Vão para a pasta 'excluded' do projeto; nada é apagado.")
            prep_btn = gr.Button("Limpar dataset + auto-tag", variant="primary")
            prep_log = gr.Textbox(label="Resultado", lines=6)
            freq = gr.Dataframe(headers=["Tag", "Nº de imagens"], label="Frequência das tags", wrap=True)
            gallery = gr.Gallery(label="Dataset", columns=6, height=360)
            with gr.Row():
                edit_name = gr.Dropdown(label="Imagem", choices=[])
                edit_cap = gr.Textbox(label="Legenda", lines=3)
            save_cap = gr.Button("Guardar legenda")
            with gr.Row():
                bulk_add = gr.Textbox(label="Adicionar a todas (vírgulas)")
                bulk_rm = gr.Textbox(label="Remover de todas (vírgulas)")
            with gr.Row():
                rep_from = gr.Textbox(label="Procurar tag")
                rep_to = gr.Textbox(label="Substituir por")
            bulk_btn = gr.Button("Aplicar a todas")

        with gr.Tab("4 · Settings"):
            plan_btn = gr.Button("Calcular as melhores settings", variant="primary")
            plan_out = gr.Textbox(label="O que o motor escolheu e porquê", lines=14)
            with gr.Accordion("Avançado (substituir valores)", open=False):
                o_rank = gr.Number(label="Rank", precision=0)
                o_lr = gr.Number(label="Learning rate")
                o_steps = gr.Number(label="Passos", precision=0)
                override_btn = gr.Button("Aplicar")

        with gr.Tab("5 · Treino e resultados"):
            gr.Markdown("A LoRA é gravada no fim de **cada época** e são geradas **3 imagens de exemplo** "
                        "com ela. Aparecem aqui à medida que o treino avança (a mais recente primeiro).")
            train_btn = gr.Button("Treinar", variant="primary")
            progress = gr.Textbox(label="Monitorização (atualiza a cada 2 s)", lines=4, max_lines=20)
            samples = gr.Gallery(label="Exemplos por época", columns=3, height=520)
            eval_btn = gr.Button("Escolher a melhor época")
            eval_out = gr.Textbox(label="Avaliação", lines=10)

        with gr.Tab("6 · Usar a LoRA"):
            gr.Markdown("As tags para gerar a personagem (ou o estilo) que treinaste. Copia e cola no "
                        "ComfyUI/Forge. Também ficam guardadas em `output/<nome>_prompts.txt`.")
            card_btn = gr.Button("Mostrar tags para gerar", variant="primary")
            c_file = CopyBox(label="Ficheiro da LoRA recomendado")
            c_min = CopyBox(label="Prompt mínimo", lines=2)
            c_full = CopyBox(label="Prompt completo (identidade + roupa mais comum)", lines=3)
            c_neg = CopyBox(label="Negativo", lines=2)
            c_forge = CopyBox(label="Forge / A1111")
            c_set = gr.Markdown()

        # ------------------------------------------------------------ lógica
        def on_create(n, k, v, pr):
            if not n.strip():
                return None, "Escreve um nome."
            p = Project.create(n, KIND_LABELS[k], vram_gb=v, preset=PRESET_LABELS[pr])
            return p.state.name, f"✔ Projeto **{p.state.name}** criado. Trigger: `{p.state.trigger}`"

        def on_refresh():
            return gr.update(choices=Project.list_projects())

        def on_open(pick):
            if not pick:
                raise gr.Error("Escolhe um projeto da lista.")
            p = Project.load(pick)
            kind_label = next(k for k, v in KIND_LABELS.items() if v is p.state.kind)
            preset_label = next(k for k, v in PRESET_LABELS.items() if v is p.state.preset)
            imgs = [str(i) for i in list_images(p.dataset)]
            caps = [i.name for i in list_images(p.dataset)]
            plan_txt = explain(p.plan()) if imgs else ""
            return (p.state.name, "✔ Projeto aberto.  \n" + p.summary(), gr.update(value=p.state.name),
                    gr.update(value=kind_label), gr.update(value=p.state.vram_gb), gr.update(value=preset_label),
                    imgs, gr.update(choices=caps, value=None), [list(r) for r in p.tag_frequency()],
                    plan_txt, epoch_gallery(p))

        def need(pname):
            if not pname:
                raise gr.Error("Cria primeiro um projeto no separador 1.")
            return Project.load(pname)

        def on_upload(pname, fs):
            p = need(pname)
            n = p.import_images([Path(f.name if hasattr(f, "name") else f) for f in (fs or [])])
            return f"{n} imagens importadas."

        def cand_label(c):
            series = ", ".join(s.replace("_", " ") for s in c.get("series", [])[:1])
            return f"{c['name']}  ({series + ' · ' if series else ''}{c['post_count']} posts)"

        def on_find(q):
            from .scraper.danbooru import DanbooruClient, parse_query
            if not q.strip():
                raise gr.Error("Escreve o nome da personagem.")
            cands = DanbooruClient().search_characters(q)
            if not cands:
                return ("Não encontrei nenhuma personagem com esse nome. Tenta o nome em japonês romanizado "
                        "ou em inglês, ou junta a série.", [], [], gr.update(choices=[], value=None))
            choices = [cand_label(c) for c in cands]
            gallery = [(c["preview"], cand_label(c)) for c in cands if c.get("preview")]
            _, series = parse_query(q)
            top = cands[0]
            if series and top.get("series_score", 0) >= 0.5:
                msg = f"✅ Acho que é **{top['name']}** ({', '.join(top['series'][:1]) or 'série'}). Confirma na imagem."
            else:
                msg = "Encontrei estas personagens. **Clica na imagem** da certa (ou escolhe na lista)."
            return msg, gallery, cands, gr.update(choices=choices, value=choices[0])

        def on_pick_cand(cands, evt: gr.SelectData):
            with_img = [c for c in cands if c.get("preview")]
            if evt.index is None or evt.index >= len(with_img):
                return gr.update(), gr.update()
            c = with_img[evt.index]
            return gr.update(value=cand_label(c)), f"✅ Escolhida: **{c['name']}**"

        def on_download(pname, pick, c, srcs, gu, gk):
            p = need(pname)
            if not pick:
                raise gr.Error("Procura e escolhe uma personagem.")
            if not srcs:
                raise gr.Error("Escolhe pelo menos uma fonte.")
            logs: list[str] = []
            p.download_character(pick.split("  (")[0], target=int(c), log=logs.append,
                                 sources=tuple(s.lower() for s in srcs), gelbooru_key=gk or None,
                                 gelbooru_user=gu or None)
            return "\n".join(logs)

        def on_prepare(pname, exclude_wm):
            p = need(pname)
            p.state.exclude_watermarked = bool(exclude_wm)
            p.save()
            logs: list[str] = []
            summary = p.prepare(log=logs.append)
            caps = p.caption(log=logs.append)
            imgs = [str(i) for i in list_images(p.dataset)]
            return (summary + "\n" + "\n".join(logs), imgs, gr.update(choices=list(caps), value=None),
                    [list(r) for r in p.tag_frequency()])

        def on_pick(pname, img):
            p = need(pname)
            if not img:
                return ""
            txt = (p.dataset / img).with_suffix(".txt")
            return txt.read_text(encoding="utf-8") if txt.exists() else ""

        def on_save_cap(pname, img, cap):
            need(pname).edit_caption(img, cap)
            gr.Info("Legenda guardada")

        def on_bulk(pname, add, rm, rfrom, rto):
            split = lambda s: [t for t in (x.strip() for x in s.split(",")) if t]
            p = need(pname)
            p.bulk_edit(add=split(add), remove=split(rm),
                        replace={rfrom.strip(): rto.strip()} if rfrom.strip() and rto.strip() else None)
            gr.Info("Aplicado a todas as legendas")
            return [list(r) for r in p.tag_frequency()]

        def on_card(pname):
            p = need(pname)
            c = p.prompt_card()
            p.write_prompt_card()
            extra = ""
            if c.get("identity_tags"):
                extra += "\n\n**Identidade:** " + ", ".join(c["identity_tags"])
            if c.get("outfit_tags"):
                extra += "\n\n**Roupa mais comum:** " + ", ".join(c["outfit_tags"])
            return (c["lora_file"] + ".safetensors", c["minimal"], c["full"], c["negative"], c["forge_syntax"],
                    f"**Settings:** {c['settings']}{extra}\n\n💡 {c['tip']}")

        def on_plan(pname, v, pr):
            p = need(pname)
            p.state.vram_gb, p.state.preset = float(v), PRESET_LABELS[pr]
            return explain(p.plan())

        def on_override(pname, r, lr, st):
            p = need(pname)
            pl = p.plan(rank=int(r) if r else None, alpha=int(r) if r else None,
                        learning_rate=lr or None, max_train_steps=int(st) if st else None)
            return explain(pl)

        def epoch_gallery(p):
            items = []
            for ep, imgs in sorted(p.samples_by_epoch().items(), reverse=True):
                ck = p.checkpoint_for_epoch(ep)
                for i, img in enumerate(imgs[:3], 1):
                    items.append((str(img), f"Época {ep} · exemplo {i}" + (f" · {ck.name}" if ck and i == 1 else "")))
            return items

        def on_train(pname):
            p = need(pname)
            import threading
            from .monitor import TrainingMonitor, fmt_duration
            mon = TrainingMonitor(total_epochs=(p.state.plan or {}).get("epochs"))
            last = {"txt": mon.text()}
            done = threading.Event()
            err: list[Exception] = []

            def prog(s, t, l):
                mon.update(s, t, l)

            def run():
                try:
                    p.train(on_progress=prog, log=mon.read_line)
                except Exception as e:  # mostrado na UI
                    err.append(e)
                finally:
                    done.set()

            threading.Thread(target=run, daemon=True).start()
            shown = 0
            while not done.wait(2):
                txt = mon.text()  # o cronómetro anda mesmo sem novas linhas do treino
                gal = epoch_gallery(p)
                n_ep = len(p.samples_by_epoch())
                if n_ep:
                    txt += f"\n🖼 {n_ep} época(s) gravada(s) com exemplos"
                if len(gal) != shown:
                    shown = len(gal)
                    yield txt, gal
                else:
                    yield txt, gr.update()
            total = fmt_duration(mon.elapsed())
            if err:
                e = err[0]
                final = f"❌ {e}\n⏱ Parou ao fim de {total}"
                if getattr(e, "tail", None):
                    final += "\n\nÚltimas linhas do log:\n" + "\n".join(l[-220:] for l in e.tail)
                    final += f"\n\nLog completo: {e.log_path}"
            else:
                final = f"✔ Treino terminado em {total}. Carrega em 'Escolher a melhor época'."
            yield final, epoch_gallery(p)

        def on_eval(pname):
            p = need(pname)
            logs: list[str] = []
            p.evaluate(log=logs.append)
            if p.state.best_epoch:
                ck = p.checkpoint_for_epoch(p.state.best_epoch)
                logs.append(f"Ficheiro: {ck}" if ck else "Ficheiro da LoRA dessa época não encontrado.")
            logs.append("➡ Vê o separador 6 para as tags de geração.")
            return ("\n".join(logs), epoch_gallery(p), *on_card(pname))

        create_btn.click(on_create, [name, kind, vram, preset], [state, create_out]).then(
            on_refresh, None, existing)
        refresh_btn.click(on_refresh, None, existing)
        open_btn.click(on_open, existing, [state, create_out, name, kind, vram, preset, gallery, edit_name,
                                           freq, plan_out, samples])
        upload_btn.click(on_upload, [state, files], img_log)
        find_btn.click(on_find, char_q, [find_msg, cand_gallery, cands_state, char_pick])
        char_q.submit(on_find, char_q, [find_msg, cand_gallery, cands_state, char_pick])
        cand_gallery.select(on_pick_cand, cands_state, [char_pick, find_msg])
        dl_btn.click(on_download, [state, char_pick, count, sources, gb_user, gb_key], img_log)
        prep_btn.click(on_prepare, [state, no_wm], [prep_log, gallery, edit_name, freq])
        edit_name.change(on_pick, [state, edit_name], edit_cap)
        save_cap.click(on_save_cap, [state, edit_name, edit_cap])
        bulk_btn.click(on_bulk, [state, bulk_add, bulk_rm, rep_from, rep_to], freq)
        plan_btn.click(on_plan, [state, vram, preset], plan_out)
        override_btn.click(on_override, [state, o_rank, o_lr, o_steps], plan_out)
        train_btn.click(on_train, state, [progress, samples])
        eval_btn.click(on_eval, state, [eval_out, samples, c_file, c_min, c_full, c_neg, c_forge, c_set])
        card_btn.click(on_card, state, [c_file, c_min, c_full, c_neg, c_forge, c_set])
    return demo
