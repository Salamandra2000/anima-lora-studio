"""API HTTP (FastAPI). A mesma API serve a versão desktop (localhost) e a web.

Na versão web, o endpoint /train deve pôr o job numa fila (Redis) em vez de
correr numa thread; aqui fica uma fila simples em memória, uma GPU de cada vez.
"""

from __future__ import annotations

import queue
import threading
import traceback
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import config
from .autosettings import LoraKind, Preset, explain
from .pipeline import Project

app = FastAPI(title="Anima LoRA Studio")
_jobs: dict[str, dict] = {}
_queue: "queue.Queue[str]" = queue.Queue()


class NewProject(BaseModel):
    name: str
    kind: LoraKind = LoraKind.CHARACTER
    vram_gb: float = 16
    preset: Preset = Preset.BALANCED


class DownloadReq(BaseModel):
    character_tag: str
    count: int = 40
    sources: list[str] = ["danbooru"]
    gelbooru_key: str | None = None
    gelbooru_user: str | None = None


def _load(name: str) -> Project:
    try:
        return Project.load(name)
    except FileNotFoundError:
        raise HTTPException(404, "projeto não existe")


@app.get("/health")
def health():
    from .models import ensure_ready
    return {"missing": ensure_ready()}


@app.get("/characters")
def characters(q: str):
    from .scraper.danbooru import DanbooruClient
    cands = DanbooruClient().search_characters(q)
    for c in cands:  # na web a imagem é servida por /preview
        c["preview"] = f"/preview/{Path(c['preview']).name}" if c.get("preview") else None
    return cands


@app.get("/preview/{filename}")
def preview(filename: str):
    import tempfile
    path = Path(tempfile.gettempdir()) / "animalora_previews" / Path(filename).name
    if not path.exists():
        raise HTTPException(404)
    return FileResponse(path)


@app.get("/projects")
def list_projects():
    if not config.PROJECTS_DIR.exists():
        return []
    return [p.name for p in config.PROJECTS_DIR.iterdir() if (p / "project.json").exists()]


@app.post("/projects")
def create_project(req: NewProject):
    p = Project.create(req.name, req.kind, vram_gb=req.vram_gb, preset=req.preset)
    return {"name": p.state.name, "trigger": p.state.trigger}


@app.get("/projects/{name}")
def get_project(name: str):
    p = _load(name)
    return {"state": p.state.__dict__ | {"kind": p.state.kind.value, "preset": p.state.preset.value},
            "job": _jobs.get(name)}


@app.post("/projects/{name}/upload")
async def upload(name: str, files: list[UploadFile] = File(...)):
    p = _load(name)
    n = 0
    for f in files:
        dest = p.raw / Path(f.filename or "img.png").name
        dest.write_bytes(await f.read())
        n += 1
    return {"uploaded": n}


@app.post("/projects/{name}/download")
def download(name: str, req: DownloadReq):
    p = _load(name)
    logs: list[str] = []
    n = p.download_character(req.character_tag, target=req.count, log=logs.append, sources=tuple(req.sources),
                             gelbooru_key=req.gelbooru_key, gelbooru_user=req.gelbooru_user)
    return {"downloaded": n, "log": logs}


@app.post("/projects/{name}/prepare")
def prepare(name: str):
    p = _load(name)
    logs: list[str] = []
    summary = p.prepare(log=logs.append)
    caps = p.caption(log=logs.append)
    return {"summary": summary, "captions": caps, "log": logs}


@app.post("/projects/{name}/plan")
def plan(name: str):
    p = _load(name)
    pl = p.plan()
    return {"plan": pl.to_dict(), "explanation": explain(pl)}


def _worker():
    while True:
        name = _queue.get()
        job = _jobs[name]
        job["status"] = "running"
        try:
            p = Project.load(name)
            from .monitor import TrainingMonitor
            mon = TrainingMonitor(total_epochs=(p.state.plan or {}).get("epochs"))

            def prog(s, t, l):
                mon.update(s, t, l)
                job.update(step=s, total=t, loss=l, elapsed_s=round(mon.elapsed()),
                           remaining_s=round(mon.remaining()) if mon.remaining() is not None else None,
                           epoch=mon.epoch(), monitor=mon.text())
            def epoch_done(ep, imgs):
                job["epochs"].append({"epoch": ep, "checkpoint": str(p.checkpoint_for_epoch(ep) or ""),
                                      "samples": [f"/projects/{name}/samples/{i.name}" for i in imgs[:3]]})
            def on_line(line):
                mon.read_line(line)
                job["log"].append(line[-300:])
            p.train(on_progress=prog, log=on_line, on_epoch=epoch_done)
            job["status"] = "evaluating"
            _, best = p.evaluate(log=lambda line: job["log"].append(line))
            job.update(status="done", best_epoch=best.epoch if best else None)
        except Exception as exc:
            job.update(status="error", error=str(exc), trace=traceback.format_exc()[-2000:])
        finally:
            job["log"] = job["log"][-200:]
            _queue.task_done()


threading.Thread(target=_worker, daemon=True).start()


@app.post("/projects/{name}/train")
def train(name: str):
    _load(name)
    if _jobs.get(name, {}).get("status") in {"queued", "running"}:
        raise HTTPException(409, "já está em treino")
    _jobs[name] = {"status": "queued", "step": 0, "total": 0, "loss": None, "log": [], "epochs": []}
    _queue.put(name)
    return {"queued": True, "position": _queue.qsize()}


@app.get("/projects/{name}/epochs")
def epochs(name: str):
    """Por época: o ficheiro da LoRA e as 3 imagens de exemplo."""
    p = _load(name)
    return [{"epoch": ep, "checkpoint": str(p.checkpoint_for_epoch(ep) or ""),
             "samples": [f"/projects/{name}/samples/{i.name}" for i in imgs[:3]]}
            for ep, imgs in p.samples_by_epoch().items()]


@app.get("/projects/{name}/samples/{filename}")
def sample_file(name: str, filename: str):
    p = _load(name)
    path = (p.root / "output" / "sample" / Path(filename).name)
    if not path.exists():
        raise HTTPException(404)
    return FileResponse(path)


@app.get("/projects/{name}/tags")
def tags(name: str):
    return [{"tag": t, "count": c} for t, c in _load(name).tag_frequency()]


@app.get("/projects/{name}/prompt")
def prompt(name: str):
    """As tags para gerar a personagem/estilo treinado."""
    p = _load(name)
    p.write_prompt_card()
    return p.prompt_card()
