"""Thin orchestration layer. The PDF and KG implementations stay unchanged."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from dotenv import dotenv_values
from rdflib import Graph

ROOT = Path(__file__).resolve().parent
PDF_SCRIPT = ROOT / "pdf_processing" / "src" / "pipeline.py"
KG_SCRIPT = ROOT / "main_v3_1.py"


class StageError(RuntimeError):
    def __init__(self, stage: str, message: str):
        self.stage = stage
        super().__init__(message)


def configuration() -> dict[str, str]:
    # Existing terminal exports take priority over the root .env.
    config = {k: v for k, v in dotenv_values(ROOT / ".env").items() if v is not None}
    return {**config, **os.environ}


def run_script(stage: str, script: Path, args: list[str], env: dict[str, str]) -> None:
    # The same venv and exactly the same CLIs as the original modules.
    # No shell, no global import-path modifications.
    try:
        subprocess.run([sys.executable, str(script), *args], cwd=ROOT, env=env, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise StageError(stage, f"{stage} failed. See the terminal for details.") from exc


def process_pdf(pdf: Path, out: Path, *, extraction: str = "auto", max_pages: int | None = None) -> Path:
    pdf, out = pdf.resolve(), out.resolve()
    if not pdf.is_file():
        raise FileNotFoundError(pdf)
    if extraction not in ("auto", "digital", "vlm"):
        raise ValueError("Unknown extraction mode.")
    if max_pages is not None and max_pages < 1:
        raise ValueError("max_pages must be positive.")
    env = configuration()
    provider, model = env.get("PDF_PROVIDER", "").strip(), env.get("PDF_MODEL", "").strip()
    if provider not in ("gemini", "openai") or not model:
        raise ValueError("Set PDF_PROVIDER and PDF_MODEL in .env.")
    args = [str(pdf), "--out", str(out), "--provider", provider,
            "--model", model, "--extraction", extraction, "--stage", "all"]
    if max_pages is not None:
        args += ["--max-pages", str(max_pages)]
    run_script("pdf", PDF_SCRIPT, args, env)
    chunks = out / "article_chunks.json"
    try:
        data = json.loads(chunks.read_text(encoding="utf-8-sig"))
        if not isinstance(data, list) or not data:
            raise ValueError("No chunks generated.")
    except (OSError, ValueError) as exc:
        raise StageError("pdf", "PDF stage did not produce a non-empty article_chunks.json.") from exc
    return chunks


def build_kg(ontology: Path, chunks: Path, output: Path, *, limit: int | None = None) -> Path:
    ontology, chunks, output = (p.resolve() for p in (ontology, chunks, output))
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive.")
    args = ["--ontology", str(ontology), "--chunks", str(chunks), "--output", str(output)]
    if limit is not None:
        args += ["--limit", str(limit)]
    run_script("kg", KG_SCRIPT, args, configuration())
    if not output.is_file():
        raise StageError("kg", "KG stage did not produce a Turtle file.")
    return output


def run_full(pdf: Path, ontology: Path, out: Path, *, extraction: str = "auto",
             max_pages: int | None = None, limit: int | None = None) -> tuple[Path, Path]:
    # Reject an unreadable/empty ontology before spending PDF API calls.
    if not len(Graph().parse(str(ontology.resolve()), format="turtle")):
        raise ValueError("The ontology must not be empty.")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive.")
    chunks = process_pdf(pdf, out, extraction=extraction, max_pages=max_pages)
    # Crucial: pass the original generated JSON directly, without conversion.
    kg = build_kg(ontology, chunks, out / "knowledge_graph.ttl", limit=limit)
    return chunks, kg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("pdf", "full"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--pdf", type=Path, required=True)
        cmd.add_argument("--out", type=Path, required=True, help="Unique run output directory")
        cmd.add_argument("--extraction", choices=("auto", "digital", "vlm"), default="auto")
        cmd.add_argument("--max-pages", type=int)
        if name == "full":
            cmd.add_argument("--ontology", type=Path, required=True)
            cmd.add_argument("--limit", type=int, help="Build KG from first N generated chunks only")
    args = parser.parse_args()
    out = args.out.resolve()
    # Fresh directories prevent stale artifacts and accidental overwrite.
    out.mkdir(parents=True, exist_ok=False)
    if args.command == "pdf":
        print("Chunks:", process_pdf(args.pdf, out, extraction=args.extraction, max_pages=args.max_pages))
    else:
        chunks, kg = run_full(args.pdf, args.ontology, out, extraction=args.extraction,
                              max_pages=args.max_pages, limit=args.limit)
        print("Chunks:", chunks)
        print("Knowledge graph:", kg)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        raise SystemExit(f"Error: {error}") from error
