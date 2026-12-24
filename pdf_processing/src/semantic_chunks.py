"""Output-only grouping of previously validated PDF source scopes and sections.

The visual text, row boundaries, source scope assignments and model calls
are not changed. The detailed source chunks remain available for review.
"""
from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
import re
import hashlib
import unicodedata


def _norm(value):
    return " ".join(value.split()) if isinstance(value, str) else ""


def _unique(values):
    result, seen = [], set()
    for value in values:
        key = _norm(value)
        if key and key not in seen:
            seen.add(key)
            result.append(value)
    return result


def _slug(value):
    text = str(value).strip()
    # Readable technical aliases for decimal identifiers in any writing system.
    # The original printed identifier still stays in source_context.
    text = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_.-")
    # Technical IDs only; exact source identifiers stay in source_context.
    if not safe or safe != text:
        return (safe + "_" if safe else "") + hashlib.sha256(text.encode()).hexdigest()[:8]
    return safe


def _metadata(table):
    # The exact v1.3 row serializer's caption/context list.
    return _unique([table.get("title") or "", *table.get("header_context", []),
                    *table.get("context_lines", [])])


def _row_prefix(chunk, table):
    # Derive the wrapper from the *existing* table metadata, not a regex
    # that could consume printed source content or a multiline cell.
    context = _metadata(table)
    first = context[0] if context else table.get("title") or table["table_id"]
    lines = [f"Table ({table['table_id']}): {first}"]
    identifier = table.get("source_identifier")
    if chunk["unit_type"] == "table_notes":
        if identifier is not None:
            lines.append("Source table identifier: " + identifier)
        if len(context) > 1:
            lines.append("Context: " + " | ".join(context[1:]))
    else:
        if len(context) > 1:
            lines.append("Context: " + " | ".join(context[1:]))
        if identifier is not None:
            lines.append("Source table identifier: " + identifier)
    return "\n".join(lines) + "\n"


def _payload(chunk, table, included, by_row, row_values):
    """Keep existing row/cell labels, merged/empty-slot warnings and exact values."""
    prefix = _row_prefix(chunk, table)
    if not chunk["text"].startswith(prefix):
        raise ValueError(f"Unexpected physical row wrapper: {chunk['chunk_id']}. "
                         "Use the detailed output for review instead of stripping source text.")
    text = chunk["text"][len(prefix):]
    prior_indexes = chunk.get("preceding_context_rows", [])
    if not prior_indexes or chunk["unit_type"] == "table_notes":
        return text

    table_id = chunk["table_id"]
    explicit_row = (f"Source row identifier: {chunk['unit_identifier']}\n"
                    if chunk.get("unit_identifier") is not None else "")
    if not text.startswith(explicit_row):
        raise ValueError(f"Unexpected source row identifier wrapper: {chunk['chunk_id']}")
    remaining = text[len(explicit_row):]
    original = _unique([v for i in prior_indexes for v in row_values[(table_id, i)]])
    if not original:
        return text
    prior_prefix = "Prior spanning context (scope unverified): " + " | ".join(original) + "\n"
    if not remaining.startswith(prior_prefix):
        raise ValueError(f"Unexpected context wrapper: {chunk['chunk_id']}")

    # Suppress repeated generated context when its original row is already
    # in this semantic chunk. Never import a context row from another source.
    scope_id = chunk["source_context"]["source_scope_id"]
    retain = []
    for i in prior_indexes:
        previous = by_row[(table_id, i)]
        if (previous["chunk_id"] not in included
                and previous["source_context"]["source_scope_id"] == scope_id):
            retain.extend(row_values[(table_id, i)])
    retain = _unique(retain)
    preserved = ("Prior spanning context (scope unverified): " + " | ".join(retain) + "\n"
                 if retain else "")
    return explicit_row + preserved + remaining[len(prior_prefix):]


def group_semantic_chunks(detailed: list[dict], tables: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """One chunk per identified internal section; one per unsectioned source.

    Scope-level notes/prose never acquire a section merely by adjacency.
    A duplicate printed source/section identifier never collides with another
    record. No legal identifier is fabricated when the source heading is ambiguous.
    """
    if len({c["chunk_id"] for c in detailed}) != len(detailed):
        raise ValueError("Duplicate detailed chunk ID.")
    table_by_id = {t["table_id"]: t for t in tables}
    by_row = {(c["table_id"], c["row_index"]): c for c in detailed
              if c.get("table_id") and c.get("row_index") is not None}
    row_values = {(t["table_id"], r["row_index"]): r["values"] for t in tables for r in t["rows"]}
    scope_contexts, table_scopes = OrderedDict(), defaultdict(set)
    groups = OrderedDict()
    warnings = []

    # Use v1.5's actual legal scope and section observations, never the
    # physical table ordinal. Group by section ID + heading to avoid silently
    # conflating contradictory duplicate headings.
    for c in detailed:
        ctx = c.get("source_context") or {}
        scope_id = ctx.get("source_scope_id")
        if c.get("table_id") and not scope_id:
            raise ValueError(f"Table row has no global source scope: {c['chunk_id']}")
        if not scope_id:
            groups[("body", c["chunk_id"])] = [c]
            continue
        existing = scope_contexts.setdefault(scope_id, ctx)
        if any(existing.get(name) != ctx.get(name) for name in
               ("source_identity_status", "legal_source_identifier", "legal_source_heading", "legal_source_kind")):
            raise ValueError(f"Inconsistent legal source context within {scope_id}.")
        if c.get("table_id"):
            table_scopes[c["table_id"]].add(scope_id)
        section_id = _norm(ctx.get("legal_section_identifier"))
        section_heading = _norm(ctx.get("legal_section_heading"))
        # Body-only prose/notes assigned to a table but not to an internal
        # section by v1.5 stay source-level, not the preceding section.
        groups.setdefault(("table", scope_id, section_id, section_heading), []).append(c)

    # Technical output label table_2 uses only an explicitly established number.
    source_alias = {}
    aliases = Counter()
    for sid, ctx in scope_contexts.items():
        number = ctx.get("legal_source_identifier") if ctx.get("source_identity_status") == "identified" else None
        alias = f"table_{_slug(number)}" if _norm(number) else sid
        aliases[alias] += 1
        source_alias[sid] = alias
    for sid, alias in source_alias.items():
        if aliases[alias] > 1:
            source_alias[sid] = f"{alias}_{sid}"

    has_sections = {k[1] for k in groups if k[0] == "table" and (k[2] or k[3])}
    part_count = Counter()
    used_ids = set()
    result, mapping = [], []

    def unique_id(candidate):
        value, n = candidate, 1
        while value in used_ids:
            n += 1
            value = f"{candidate}_part_{n}"
        used_ids.add(value)
        return value

    def publish(record, members):
        result.append(record)
        mapping.append({"id": record["id"], "source": record["source"],
                        "source_pages": sorted({p for m in members for p in m.get("source_pages", [])}),
                        "detailed_chunk_ids": [m["chunk_id"] for m in members]})

    for key, members in groups.items():
        first = members[0]
        if key[0] == "body":
            # Preserve article text verbatim and retain a simple, actual ID.
            article_number = first.get("article_number")
            cid = unique_id(f"article_{_slug(article_number)}" if article_number is not None
                            else first["chunk_id"])
            record = {"id": cid, "source": first.get("unit_label") or first["chunk_id"],
                      "text": first["text"]}
            if first.get("source_context"):
                record["source_context"] = first["source_context"]
            publish(record, members)
            continue

        _, sid, section_id, section_heading = key
        ctx = first["source_context"]
        alias = source_alias[sid]
        if section_id:
            candidate = f"{alias}_section_{_slug(section_id)}"
        elif section_heading:
            part_count[sid] += 1
            candidate = f"{alias}_part_{part_count[sid]}"
        else:
            candidate = f"{alias}_general" if sid in has_sections else alias
        cid = unique_id(candidate)
        if cid != candidate:
            warnings.append({"type": "semantic_chunk_duplicate_identifier", "severity": "medium",
                             "message": f"Repeated section ID {candidate}; kept distinct headings."})

        identity = {}
        if ctx.get("legal_source_kind"):
            identity["legal_source_kind"] = ctx["legal_source_kind"]
        if ctx.get("source_identity_status") == "identified" and ctx.get("legal_source_identifier"):
            identity["legal_source_identifier"] = ctx["legal_source_identifier"]
            if ctx.get("identity_origin") == "verified_source_metadata":
                identity["identity_origin"] = ctx["identity_origin"]
            # Distinct source ranges can have the same printed number.
            if aliases[f"table_{_slug(ctx['legal_source_identifier'])}"] > 1:
                identity["source_scope_id"] = sid
                if ctx.get("legal_source_heading"):
                    identity["legal_source_heading"] = ctx["legal_source_heading"]
        else:
            identity["source_scope_id"] = sid
            identity["source_identity_status"] = ctx.get("source_identity_status", "unresolved")
            if ctx.get("legal_source_heading"):
                identity["legal_source_heading"] = ctx["legal_source_heading"]
        if section_id:
            identity["legal_section_identifier"] = ctx["legal_section_identifier"]
        elif section_heading:
            identity["legal_section_heading"] = ctx["legal_section_heading"]

        # Parent and internal heading printed once per semantic chunk.
        intro = _unique([ctx.get("legal_source_heading"), ctx.get("legal_section_heading")])
        if not section_id and not section_heading and sid in has_sections:
            intro.append("General table content (no internal section confirmed)")
        blocks = list(intro)
        seen_context = {_norm(v) for v in intro}
        seen_tables, included = set(), {m["chunk_id"] for m in members}
        for c in members:
            tid = c.get("table_id")
            if not tid:
                blocks.append(c["text"])  # explicit source-level related body, verbatim
                continue
            table = table_by_id[tid]
            if tid not in seen_tables:
                seen_tables.add(tid)
                if len(table_scopes[tid]) == 1:
                    # Other printed captions/header context preserved once;
                    # never label a physical/section identifier as a legal table ID.
                    for line in _unique([*_metadata(table), table.get("source_identifier")]):
                        if _norm(line) not in seen_context:
                            blocks.append(line)
                            seen_context.add(_norm(line))
                else:
                    warnings.append({"type": "semantic_shared_physical_grid", "severity": "info",
                        "message": f"Shared physical caption for {tid} retained in detailed evidence; "
                                   "not attributed to multiple legal sources."})
            payload = _payload(c, table, included, by_row, row_values)
            if c["unit_type"] == "table_row":
                blocks.append("Row:\n" + payload)
            else:
                blocks.append(payload)
        record = {"id": cid, "source": alias, "source_context": identity,
                  "text": "\n\n".join(blocks)}
        publish(record, members)
    all_members = [cid for m in mapping for cid in m["detailed_chunk_ids"]]
    if len(all_members) != len(detailed) or set(all_members) != {c["chunk_id"] for c in detailed}:
        raise ValueError("Semantic grouping lost or duplicated a detailed source chunk.")
    return result, mapping, warnings
