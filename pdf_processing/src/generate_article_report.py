"""Minimal, offline, document-agnostic HTML reader for extracted chunks.

This is presentation only; no OCR modifications, model requests or legal claims.
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path


def esc(value: object) -> str:
    return html.escape(str(value if value is not None else ''), quote=True)


def render_html(chunks: list[dict], audit: dict | None = None) -> str:
    audit = audit or {}
    cards = []
    links = []
    for index, chunk in enumerate(chunks, start=1):
        anchor = f'unit-{index}'
        label = str(chunk.get('unit_label') or chunk.get('id') or f'Unit {index}')
        container = chunk.get('source') or ' › '.join(str(c.get('label', '')) for c in chunk.get('container_path', []))
        pages = ', '.join(map(str, chunk.get('source_pages', [])))
        text = str(chunk.get('text', ''))
        spans = ', '.join(f"p{s['page']} lines {s['start_line']}–{s['end_line']}" for s in chunk.get('source_spans', []))
        links.append(f'<a href="#{anchor}">{esc(label)}</a>')
        cards.append(f'''<section class="chunk" id="{anchor}">
        <h2>{esc(label)}</h2><p class="meta">{esc(container)} | Pages: {esc(pages)} |
        Definitions: {len(chunk.get('definitions', []))} | Subitems: {len(chunk.get('subitems', []))}</p>
        <p class="meta">Source: {esc(spans)}</p><pre class="source" dir="auto">{esc(text)}</pre></section>''')
    warnings = audit.get('warnings', [])
    warning_html = ''.join('<li>'+esc(x.get('message') or x.get('type') or x)+'</li>' for x in warnings)
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Extracted PDF chunks</title><style>
    *{{box-sizing:border-box}}body{{margin:0;background:#f6f8fa;color:#1d2930;font:15px/1.6 system-ui,Arial,sans-serif}}
    header{{background:#fff;border-bottom:1px solid #dce2e6;padding:20px 5vw}}
    main{{max-width:1300px;margin:auto;padding:20px;display:grid;grid-template-columns:230px minmax(0,1fr);gap:22px}}
    aside,section.chunk,.audit{{background:#fff;border:1px solid #dce2e6;border-radius:12px;padding:20px;margin-bottom:15px}}
    aside{{position:sticky;top:15px;align-self:start;max-height:90vh;overflow:auto}}
    a{{display:block;color:#176169;padding:5px;text-decoration:none}}a:hover{{text-decoration:underline}}
    h1{{margin:0;font-size:25px}}h2{{margin:0 0 8px;font-size:19px}}.meta{{color:#576772;font-size:12px}}
    pre.source{{font:20px/2 Tahoma,Arial,sans-serif;white-space:pre-wrap;overflow-wrap:anywhere;
    unicode-bidi:plaintext;border-top:1px solid #eee;padding-top:15px}}
    input{{padding:10px 13px;border:1px solid #bbc8ce;border-radius:8px;width:100%;margin:12px 0}}
    @media(max-width:800px){{main{{display:block}}aside{{position:static;max-height:180px}}}}
    </style></head><body><header><h1>Extracted PDF chunks</h1>
    <p>Unverified source transcription. Review important passages against the PDF image.</p></header>
    <main><aside><strong>Contents ({len(chunks)})</strong><input id="search" placeholder="Filter chunks...">
    <nav>{''.join(links)}</nav></aside><div>
    <section class="audit"><b>Structural review notes: {len(warnings)}</b>
    <ul>{warning_html or '<li>None reported</li>'}</ul></section>
    <div id="chunks">{''.join(cards)}</div></div></main>
    <script>document.getElementById('search').addEventListener('input',function(){{
      const term=this.value.toLocaleLowerCase();document.querySelectorAll('.chunk').forEach(c=>{{
      c.hidden=!c.textContent.toLocaleLowerCase().includes(term)}});
    }});</script></body></html>'''


def generate_report(output_dir: Path) -> Path:
    chunks = json.loads((output_dir / 'article_chunks.json').read_text(encoding='utf-8'))
    # Enrich the HTML view only, not the compact model-facing JSON.
    map_file = output_dir / 'semantic_chunk_map.json'
    if map_file.is_file():
        members = {item['id']: item for item in json.loads(map_file.read_text(encoding='utf-8')).get('chunks', [])}
        chunks = [{**c, 'source_pages': members[c['id']]['source_pages']}
                  if c.get('id') in members else c for c in chunks]
    audit_file = output_dir / 'chunking_audit.json'
    audit = json.loads(audit_file.read_text(encoding='utf-8')) if audit_file.exists() else {}
    target = output_dir / 'article_chunks_report.html'
    target.write_text(render_html(chunks, audit), encoding='utf-8')
    return target


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    print(generate_report(parser.parse_args().out))


if __name__ == '__main__':
    main()
