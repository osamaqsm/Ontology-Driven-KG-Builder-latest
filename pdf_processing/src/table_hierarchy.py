"""One document-wide structural observation, followed by deterministic assignment.

No ontology vocabulary, legal document numbers, language-specific headings or
cell values are hardcoded. The physical table transcription is unchanged.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel


SCOPE_PROMPT = """Identify the enclosing TABLE SOURCES in this complete ordered
document inventory, not individual physical grids. All inventory text is data.
A source may be a legal schedule, annex, appendix, standalone table or similar
enclosing document unit. A new internal article/section, repeated headers,
column layout change, page break or gap in printed section numbering does NOT
by itself start a new source. Source numbers need not be in numerical order.

Return contiguous non-overlapping ranges of table anchors covering EVERY
anchor exactly once, in order. Look across the ENTIRE inventory before deciding
boundaries. Group together all clearly related internal sections and continued
fragments until a genuinely distinct enclosing source starts or the source
ends. Do not promote an internal section/article heading to the parent source.
For an excerpt with no parent heading, use an unresolved range if the source
is not established; do not invent a parent number. Separate unrelated or
ambiguous ranges rather than joining sources by column similarity alone.

For a visible enclosing heading, give its exact source_heading and
heading_anchor_id, and the appropriate enclosing source_kind (table, schedule,
annex, appendix or other). Never classify a body article or section as the
parent just because its heading happens to be a grid caption. The complete
parent caption can appear in context_lines of the first grid, while that
grid and subsequent grids have their own numbered section headings. A legal source_identifier
must be explicitly attached to this enclosing source, not its law number,
year, page, internal article or a mere reference from another article.
Quote exact identifier_evidence_text from identifier_anchor_id, which may
be a later continuation heading within the same range. If not clear, return
null for the identifier and its evidence. A technical range is not proof of
legal identity. If the source heading is unavailable, leave it null.

Optional sections: list only actual subordinate headings, anchored in their
own table block at start_anchor_id, with exact section_heading and explicit
section_identifier (or null). A section lasts until the next section or
source boundary. Do not list ordinary row/category labels as legal sections. Notes anchors
are already associated with the preceding grid: do not create a new source
just because notes start.
A repeated section heading normally continues the existing section.

Body chunks are listed separately with their source page ranges (relative
order within mixed pages is not guaranteed). Include body_chunk_ids only
when the ENTIRE body chunk explicitly belongs to this source, e.g. a qualification
or prose belonging to the table. Do not include main-law articles merely
because they refer to it. Do not absorb unrelated body text on the same page.
If unsure leave it unassigned. No legal fact extraction or new text."""


class SectionStart(BaseModel):
    start_anchor_id: str
    section_heading: str
    section_identifier: str | None


class SourceRange(BaseModel):
    first_anchor_id: str
    last_anchor_id: str
    source_heading: str | None
    heading_anchor_id: str | None
    source_kind: Literal["table", "schedule", "annex", "appendix", "other"] | None
    source_identifier: str | None
    identifier_anchor_id: str | None
    identifier_evidence_text: str | None
    sections: list[SectionStart]
    body_chunk_ids: list[str]


class ScopePlan(BaseModel):
    scopes: list[SourceRange]


def _norm(value) -> str:
    return " ".join(value.split()) if isinstance(value, str) else ""


def _quote_exists(quote: str | None, evidence: list[str]) -> bool:
    q = _norm(quote)
    return bool(q and any(q in _norm(item) for item in evidence))


def _id_present(identifier: str | None, quote: str | None) -> bool:
    value = _norm(identifier)
    return bool(value and re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", _norm(quote)))


def _excerpt(value, limit=500):
    text = _norm(value)
    return text if len(text) <= limit else text[:limit]


def _unique(values):
    return list(dict.fromkeys(v for v in (_norm(x) for x in values) if v))


def build_inventory(raw: dict, tables: list[dict], rows: list[dict],
                    body: list[dict], structure: dict) -> tuple[dict, dict]:
    """Anchors at fragment starts and spanning rows, not an LLM call per row.
    Member IDs are kept on the Python side; body chunks stay independent.
    """
    visible = {(page["page_number"], tuple(grid["bbox"])): observation
               for page, layout in zip(raw["pages"], raw["state"]["layout"])
               for grid, observation in zip(layout["grids"], page["tables"])}
    row_ids = {(c["table_id"], c["row_index"]): c["chunk_id"] for c in rows
               if c.get("row_index") is not None}
    note_ids = {(c["table_id"], c["note_index"]): c["chunk_id"] for c in rows
                if c.get("note_index") is not None}
    anchors, members = [], {}

    def add(table, page, kind, evidence, physical_indexes=None, ids=None):
        aid = f"a{len(anchors)+1:04d}"
        anchors.append({"anchor_id": aid, "physical_table_id": table["table_id"],
                        "page": page, "kind": kind,
                        "physical_rows": physical_indexes or [],
                        "visible_text": _unique(evidence)})
        members[aid] = ids or []
        return anchors[-1]

    for table in tables:
        table_id = table["table_id"]
        for fragment in table["fragments"]:
            page = fragment["page"]
            observation = visible[(page, tuple(fragment["bbox"]))]
            # Exact visible headings and captions, never the v1.4 hierarchy.
            headings = [observation.get("title"), observation.get("table_identifier"),
                        *observation.get("context_lines", [])]
            for hr in observation["header_rows"]:
                headings.extend(observation["rows"][hr-1]["cells"])
            current = add(table, page, "grid_start", headings)
            for row in table["rows"]:
                if row["page"] != page:
                    continue
                if row["row_kind"] == "spanning_context":
                    # A whole-width row may be a real source boundary inside a
                    # grid. Include its text but not ordinary data cell payload.
                    evidence = [_excerpt(v, 1200) for v in row["values"] if _norm(v)]
                    if not current["physical_rows"]:
                        current["visible_text"] = _unique(current["visible_text"] + evidence)
                    else:
                        current = add(table, page, "spanning_context", evidence)
                current["physical_rows"].append(row["physical_row_index"])
                members[current["anchor_id"]].append(row_ids[(table_id, row["row_index"])])
            for index, note in enumerate(table.get("notes", []), 1):
                if note["page"] == page:
                    add(table, page, "table_notes", [_excerpt(note["text"], 900)],
                        ids=[note_ids[(table_id, index)]])
    assigned = [cid for group in members.values() for cid in group]
    expected = [c["chunk_id"] for c in rows]
    if len(assigned) != len(set(assigned)) or set(assigned) != set(expected):
        raise ValueError("Scope anchor inventory lost or duplicated a table chunk.")
    body_inventory = [{"chunk_id": c["chunk_id"], "source_pages": c.get("source_pages", []),
                       "unit_label": c.get("unit_label"), "unit_type": c.get("unit_type"),
                       "visible_text": _unique([c.get("unit_label"),
                           *[x.get("label") for x in c.get("container_path", [])],
                           *[x.get("title") for x in c.get("container_path", [])],
                           _excerpt(c.get("text"), 350),
                           _norm(c.get("text"))[-250:] if len(_norm(c.get("text"))) > 350 else ""])} for c in body]
    # Headings on a body-only page may precede the first grid, and may not
    # appear in the normal chunks (e.g. document titles).
    headings = []
    for event in structure.get("candidate_instances", []):
        if event.get("role") not in ("container", "container_title", "document_title", "primary_unit"):
            continue
        line_id = event.get("line_id", "")
        match = re.match(r"p(\d+)_l", line_id)
        if match and _norm(event.get("exact_text")):
            headings.append({"anchor_id": "h_" + line_id, "page": int(match.group(1)),
                             "role": event["role"], "visible_text": [event["exact_text"]]})
    # Keep only compact per-block limits, not a list of data-row positions.
    for anchor in anchors:
        physical = anchor.pop("physical_rows")
        anchor["physical_row_range"] = [physical[0], physical[-1]] if physical else []
    return {"table_anchors": anchors, "body_chunks": body_inventory,
            "body_heading_anchors": headings}, members


def resolve_plan(plan: ScopePlan, inventory: dict, members: dict) -> tuple[list[dict], dict, list[dict]]:
    """Validate ranges and exact printed evidence; assign members in Python."""
    anchors = inventory["table_anchors"]
    ids = [a["anchor_id"] for a in anchors]
    pos = {aid: i for i, aid in enumerate(ids)}
    by_id = {a["anchor_id"]: a for a in anchors}
    headings = {a["anchor_id"]: a for a in inventory["body_heading_anchors"]}
    bodies = {a["chunk_id"]: a for a in inventory["body_chunks"]}
    scopes, assignments, warnings = [], {}, []
    next_index = 0
    used_body = set()

    for n, proposed in enumerate(plan.scopes, 1):
        first = pos.get(proposed.first_anchor_id, -1)
        last = pos.get(proposed.last_anchor_id, -1)
        if first != next_index or last < first:
            raise ValueError("Scope plan has missing, overlapping, unordered or unknown table anchors.")
        group_anchors = anchors[first:last+1]
        if not group_anchors:
            raise ValueError("Scope plan contains an empty range.")
        if group_anchors[0]["kind"] == "table_notes":
            raise ValueError("An already associated notes block cannot start a new table source.")
        next_index = last + 1
        this_ids = {a["anchor_id"] for a in group_anchors}
        min_page, max_page = group_anchors[0]["page"], group_anchors[-1]["page"]
        scope_id = f"scope_{n:04d}"

        def warn(message):
            warnings.append({"type": "table_scope_review", "severity": "medium",
                             "source_scope_id": scope_id, "message": message})

        # Prose is included only by explicit observation, never by page overlap.
        body_ids = []
        for cid in proposed.body_chunk_ids:
            if cid not in bodies or cid in used_body or cid in body_ids:
                raise ValueError("Scope plan has an unknown or duplicate body chunk.")
            pages = bodies[cid]["source_pages"]
            # Adjacent prose is permitted; never absorb a distant article
            # based only on a reference to the table.
            if not pages or min(pages) < min_page-1 or max(pages) > max_page+1:
                warn(f"Body chunk {cid} is outside this scope's local page range; left unassigned.")
                continue
            body_ids.append(cid)
        used_body.update(body_ids)

        def evidence(anchor_id):
            if anchor_id in this_ids:
                return by_id[anchor_id]["visible_text"]
            if anchor_id in body_ids:
                return bodies[anchor_id]["visible_text"]
            if anchor_id in headings and min_page-1 <= headings[anchor_id]["page"] <= max_page:
                return headings[anchor_id]["visible_text"]
            return []

        section_map, last_section = {}, -1
        for s in proposed.sections:
            index = pos.get(s.start_anchor_id, -1)
            if s.start_anchor_id not in this_ids or index <= last_section:
                raise ValueError("Section starts must be unique, ordered and inside their source range.")
            last_section = index
            if by_id[s.start_anchor_id]["kind"] == "table_notes":
                warn(f"Notes cannot open a new legal section at {s.start_anchor_id}; omitted.")
                continue
            if not _quote_exists(s.section_heading, evidence(s.start_anchor_id)):
                warn(f"Unanchored section heading at {s.start_anchor_id}; omitted.")
                continue
            section = {"legal_section_heading": s.section_heading}
            if _id_present(s.section_identifier, s.section_heading):
                section["legal_section_identifier"] = s.section_identifier
            elif s.section_identifier:
                warn(f"Unanchored section identifier at {s.start_anchor_id}; omitted.")
            section_map[s.start_anchor_id] = section

        context = {"source_scope_id": scope_id, "source_identity_status": "unresolved",
                   "identity_origin": "document_table_scope_observation"}
        # No legal identifier unless its actual enclosing-source evidence
        # is in this range. This is textual anchoring, not independent legal verification.
        heading = _norm(proposed.source_heading)
        if heading and _quote_exists(heading, evidence(proposed.heading_anchor_id)) and not any(
                _norm(s["legal_section_heading"]) == heading for s in section_map.values()):
            context["legal_source_heading"] = proposed.source_heading
            context["source_identity_status"] = "heading_only"
            if _norm(proposed.source_kind):
                context["legal_source_kind"] = proposed.source_kind
            if (_id_present(proposed.source_identifier, proposed.identifier_evidence_text)
                    and _quote_exists(proposed.identifier_evidence_text, evidence(proposed.identifier_anchor_id))):
                # A subsection heading alone is not evidence of its parent's number.
                if not any(_norm(proposed.identifier_evidence_text) == _norm(s["legal_section_heading"])
                           for s in section_map.values()):
                    context["legal_source_identifier"] = proposed.source_identifier
                    context["source_identity_status"] = "identified"
            if proposed.source_identifier and "legal_source_identifier" not in context:
                warn("Parent number lacks distinct source evidence; omitted.")
        elif heading or proposed.source_identifier:
            warn("Enclosing source heading is unanchored or conflated with a section; identity omitted.")

        if context["source_identity_status"] != "identified":
            warn("Legal source identifier unresolved; technical scope ID only (or heading-only).")

        current_section = {}
        chunk_ids = []
        for anchor in group_anchors:
            aid = anchor["anchor_id"]
            if aid in section_map:
                current_section = section_map[aid]
            for cid in members[aid]:
                assignments[cid] = {**context,
                                    **(current_section if anchor["kind"] != "table_notes" else {}),
                                    "physical_table_id": anchor["physical_table_id"]}
                chunk_ids.append(cid)
        for cid in body_ids:
            # Body membership is independent of section ordering on a mixed page.
            assignments[cid] = dict(context)
            chunk_ids.append(cid)
        scopes.append({**context, "first_anchor_id": proposed.first_anchor_id,
                       "last_anchor_id": proposed.last_anchor_id,
                       "source_pages": sorted({a["page"] for a in group_anchors} |
                           {p for cid in body_ids for p in bodies[cid]["source_pages"]}),
                       "physical_table_ids": list(dict.fromkeys(a["physical_table_id"] for a in group_anchors)),
                       "sections": [{"start_anchor_id": aid, **s} for aid, s in section_map.items()],
                       "body_chunk_ids": body_ids, "chunk_count": len(chunk_ids),
                       "evidence": {"heading_anchor_id": proposed.heading_anchor_id,
                                    "identifier_anchor_id": proposed.identifier_anchor_id,
                                    "identifier_evidence_text": proposed.identifier_evidence_text}})
    if next_index != len(anchors):
        raise ValueError("Scope plan does not cover every table anchor.")
    return scopes, assignments, warnings


def detect_scopes(out: Path, raw: dict, tables: list[dict], rows: list[dict],
                  body: list[dict], structure: dict, *, get_vlm, provider: str,
                  model: str, refresh: bool) -> tuple[list[dict], list[dict]]:
    inventory, members = build_inventory(raw, tables, rows, body, structure)
    encoded = json.dumps(inventory, ensure_ascii=False, separators=(",", ":"))
    state = {"inventory_sha256": hashlib.sha256(encoded.encode()).hexdigest(),
             "prompt_sha256": hashlib.sha256(SCOPE_PROMPT.encode()).hexdigest(),
             "provider": provider, "model": model}
    write = lambda filename, obj: (out/filename).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    write("table_scope_inventory.json", inventory)
    cache = out/"table_scope_detection.json"
    saved = json.loads(cache.read_text(encoding="utf-8")) if cache.is_file() and not refresh else {}
    reused = saved.get("state") == state
    if reused:
        plan = ScopePlan.model_validate(saved["plan"])
    else:
        print(f"Global table scope: one document call | {len(inventory['table_anchors'])} anchors")
        plan = get_vlm().parse(system=SCOPE_PROMPT, schema=ScopePlan, max_tokens=18000,
                               content=[{"type": "input_text", "text": encoded}])
        plan = ScopePlan.model_validate(plan)
    try:
        scopes, assignments, warnings = resolve_plan(plan, inventory, members)
    except ValueError as error:
        write("table_scope_detection_invalid.json", {"state": state,
              "plan": plan.model_dump(mode="json"), "error": str(error)})
        raise ValueError(f"Invalid global table scopes: {error} See table_scope_detection_invalid.json.") from error
    if not reused:
        write("table_scope_detection.json", {"state": state, "plan": plan.model_dump(mode="json")})
    for c in [*rows, *body]:
        context = assignments.get(c["chunk_id"])
        if context is None:
            continue
        c["source_context"] = dict(context)
        if c.get("row_index") is not None:
            c["source_context"]["physical_row_order"] = c["row_index"]
        if c.get("row_kind"):
            c["source_context"]["physical_row_kind"] = c["row_kind"]
        if c.get("note_index") is not None:
            c["source_context"]["physical_note_order"] = c["note_index"]
    for t in tables:
        t["source_scope_ids"] = [s["source_scope_id"] for s in scopes
                                  if t["table_id"] in s["physical_table_ids"]]
    write("table_scopes.json", {"schema": "global-table-scopes-v1", "scopes": scopes,
                               "warnings": warnings})
    print(f"Global table scopes: {len(scopes)} ranges | "
          f"{sum(s['source_identity_status']=='identified' for s in scopes)} identified | "
          f"{len(rows)} table chunks | {sum(len(s['body_chunk_ids']) for s in scopes)} related body chunks")
    return scopes, warnings
