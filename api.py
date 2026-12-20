"""Local HTTP API for independent and end-to-end execution."""
from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

import pipeline

app = FastAPI(title="KG Builder", version="1.0")
RUNS = pipeline.ROOT / "output" / "runs"
# One active request at a time: preserves the original builder's shared debug
# file and avoids accidentally launching several expensive extraction runs.
RUN_LOCK = threading.Lock()
ARTIFACTS = {"article_chunks.json", "chunking_audit.json",
             "article_chunks_report.html", "knowledge_graph.ttl"}
Extraction = Literal["auto", "digital", "vlm"]


def new_run() -> tuple[str, Path]:
    run_id = uuid4().hex
    folder = RUNS / run_id
    folder.mkdir(parents=True)
    return run_id, folder


def save_upload(file: UploadFile, target: Path) -> None:
    # Never trust the client-supplied path or load the entire upload in RAM.
    try:
        with target.open("wb") as stream:
            while block := file.file.read(1024 * 1024):
                stream.write(block)
        if not target.stat().st_size:
            raise HTTPException(400, f"Empty upload: {target.name}")
    finally:
        file.file.close()


def result(run_id: str, folder: Path) -> dict:
    return {
        "run_id": run_id,
        "artifacts": {name: f"/runs/{run_id}/{name}"
                      for name in sorted(ARTIFACTS) if (folder / name).is_file()},
    }


def acquire() -> None:
    if not RUN_LOCK.acquire(blocking=False):
        raise HTTPException(409, "Another extraction is running. Try again after it finishes.")


def failed(run_id: str, folder: Path, exc: Exception) -> HTTPException:
    if isinstance(exc, HTTPException):
        return exc
    print(f"Run {run_id}: {exc}", flush=True)
    return HTTPException(
        status_code=500,
        detail={**result(run_id, folder),
                "failed_stage": getattr(exc, "stage", "setup"),
                "message": "Run failed. Check the terminal for details."},
    )


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/pdf/process")
def pdf_process(pdf: UploadFile = File(...), extraction: Extraction = Form("auto"),
                max_pages: int | None = Form(None, ge=1)):
    acquire()
    try:
        run_id, folder = new_run()
        try:
            save_upload(pdf, folder / "input.pdf")
            pipeline.process_pdf(folder / "input.pdf", folder, extraction=extraction,
                                 max_pages=max_pages)
            return result(run_id, folder)
        except Exception as exc:
            raise failed(run_id, folder, exc) from exc
    finally:
        RUN_LOCK.release()


@app.post("/kg/build")
def kg_build(ontology: UploadFile = File(...), chunks: UploadFile = File(...),
             limit: int | None = Form(None, ge=1)):
    acquire()
    try:
        run_id, folder = new_run()
        try:
            save_upload(ontology, folder / "ontology.ttl")
            save_upload(chunks, folder / "input_chunks.json")
            pipeline.build_kg(folder / "ontology.ttl", folder / "input_chunks.json",
                              folder / "knowledge_graph.ttl", limit=limit)
            return result(run_id, folder)
        except Exception as exc:
            raise failed(run_id, folder, exc) from exc
    finally:
        RUN_LOCK.release()


@app.post("/pipeline/run")
def full_pipeline(pdf: UploadFile = File(...), ontology: UploadFile = File(...),
                  extraction: Extraction = Form("auto"), max_pages: int | None = Form(None, ge=1),
                  limit: int | None = Form(None, ge=1)):
    acquire()
    try:
        run_id, folder = new_run()
        try:
            save_upload(pdf, folder / "input.pdf")
            save_upload(ontology, folder / "ontology.ttl")
            pipeline.run_full(folder / "input.pdf", folder / "ontology.ttl", folder,
                              extraction=extraction, max_pages=max_pages, limit=limit)
            return result(run_id, folder)
        except Exception as exc:
            raise failed(run_id, folder, exc) from exc
    finally:
        RUN_LOCK.release()


@app.get("/runs/{run_id}/{artifact}")
def get_artifact(run_id: str, artifact: str):
    if not re.fullmatch(r"[a-f0-9]{32}", run_id) or artifact not in ARTIFACTS:
        raise HTTPException(404, "Artifact not found.")
    path = RUNS / run_id / artifact
    if not path.is_file():
        raise HTTPException(404, "Artifact not found.")
    return FileResponse(path, filename=artifact, media_type="application/octet-stream")
