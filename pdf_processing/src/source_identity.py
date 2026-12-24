"""Optional reviewed source identities for ambiguous PDF headings.

The adjacent <pdf stem>.sources.json is document-specific input, not extraction
logic. The PDF hash binds it to the intended document. No identifier is inferred
from scope order, law number, heading wording or ontology vocabulary.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path


def _norm(value):
    return " ".join(value.split()) if isinstance(value, str) else ""


def _digits(value):
    return "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in value)


def load_verified_source_metadata(pdf: Path) -> list[dict]:
    """Read an optional, human-reviewed metadata file next to the source PDF."""
    path = pdf.with_suffix(".sources.json")
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or data.get("schema") != "verified-table-identities-v1":
        raise ValueError(f"Invalid source identity schema: {path.name}")
    if data.get("pdf_sha256") != hashlib.sha256(pdf.read_bytes()).hexdigest():
        raise ValueError(f"Source identities belong to a different PDF: {path.name}")
    records = data.get("sources")
    if not isinstance(records, list) or not records:
        raise ValueError("Source identity metadata must contain a nonempty sources list.")
    headings = set()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Each source identity must be an object.")
        heading, number = (_norm(record.get(k)) for k in ("heading", "identifier"))
        evidence = record.get("evidence")
        if not heading or not number or heading in headings:
            raise ValueError("Empty or repeated source identity heading/identifier.")
        headings.add(heading)
        if (not isinstance(evidence, dict) or not _norm(evidence.get("file"))
                or type(evidence.get("page")) is not int or evidence["page"] < 1
                or not _norm(evidence.get("quote"))):
            raise ValueError(f"Source identity needs reviewed evidence (file, page, quote): {heading}")
        if not re.search(r"(?<!\w)" + re.escape(_digits(number)) + r"(?!\w)",
                         _digits(_norm(evidence["quote"]))):
            raise ValueError(f"Reviewed evidence quote does not contain identifier {number!r}.")
    return records


def resolve_verified_identifiers(scopes: list[dict], metadata: list[dict]) -> dict:
    """Match reviewed identities by exact normalized source heading, not order.

    Evidence is human-reviewed input; this validates matching and consistency,
    not the accuracy or legal authority of the referenced external document.
    """
    resolved = {}
    for record in metadata:
        heading = _norm(record["heading"])
        matches = [s for s in scopes if _norm(s.get("legal_source_heading")) == heading]
        if len(matches) != 1:
            raise ValueError(f"Reviewed heading must match exactly one detected source "
                             f"(found {len(matches)}): {heading}")
        scope = matches[0]
        sid = scope["source_scope_id"]
        number = _norm(record["identifier"])
        if sid in resolved:
            raise ValueError(f"Multiple reviewed identities for {sid}.")
        existing = scope.get("legal_source_identifier")
        if existing is not None and _digits(_norm(existing)) != _digits(number):
            raise ValueError(f"Conflicting printed and reviewed source identifiers for {sid}: "
                             f"{existing!r} vs {number!r}. Resolve the evidence first.")
        resolved[sid] = record
    return resolved


def apply_verified_identifiers(scopes: list[dict], chunks: list[dict],
                               warnings: list[dict], metadata: list[dict]) -> list[dict]:
    """Enrich already assigned sources. Never regroup, reorder or rewrite text."""
    if not metadata:
        return warnings
    resolved = resolve_verified_identifiers(scopes, metadata)
    # Validate all affected member contexts first; fail before changing anything.
    by_scope = {s["source_scope_id"]: s for s in scopes}
    affected = {sid: [] for sid in resolved}
    for chunk in chunks:
        context = chunk.get("source_context") or {}
        sid = context.get("source_scope_id")
        if sid not in resolved:
            continue
        scope = by_scope[sid]
        for key in ("legal_source_heading", "legal_source_identifier", "source_identity_status"):
            if context.get(key) != scope.get(key):
                raise ValueError(f"Inconsistent source identity for chunk {chunk.get('chunk_id')} ({sid}).")
        affected[sid].append(context)
    for sid, contexts in affected.items():
        if not contexts or len(contexts) != by_scope[sid]["chunk_count"]:
            raise ValueError(f"Reviewed identity member count mismatch for {sid}.")

    for sid, record in resolved.items():
        scope = by_scope[sid]
        identity = {"legal_source_identifier": _norm(record["identifier"]),
                    "source_identity_status": "identified",
                    "identity_origin": "verified_source_metadata"}
        scope.update(identity)
        scope["evidence"] = {**scope.get("evidence", {}),
                             "reviewed_identifier_evidence": dict(record["evidence"])}
        for context in affected[sid]:
            context.update(identity)

    # Replace only the no-identifier warning for successfully resolved scopes.
    remaining = [w for w in warnings if not (
        w.get("source_scope_id") in resolved and w.get("type") == "table_scope_review"
        and w.get("message") == "Legal source identifier unresolved; technical scope ID only (or heading-only).")]
    remaining.append({"type": "reviewed_source_identifiers_applied", "severity": "info",
                      "source_count": len(resolved),
                      "message": "Reviewed metadata resolved the listed source identities; "
                                 "source text and structure remain unchanged."})
    return remaining
