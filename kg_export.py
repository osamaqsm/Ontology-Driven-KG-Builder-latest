"""Readable Turtle export; does not change extraction, IRIs, or RDF facts."""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path
from urllib.parse import urljoin

from rdflib import Graph, URIRef
from rdflib.compare import graph_diff, isomorphic, to_isomorphic
from rdflib.plugins.serializers.turtle import TurtleSerializer


def _slug(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", "_", value).strip("_").lower()


MAX_INSTANCE_PREFIXES = 5


def _instance_prefixes(graph: Graph, namespace: str) -> dict[str, str]:
    """Choose only a few reusable, generic instance namespaces.

    Prefix groups are derived from IRI paths, not ontology classes. Require
    at least two distinct direct resources; favor shared namespace paths
    rather than paths containing a numeric source/row identifier.
    """
    existing = {str(prefix): str(uri) for prefix, uri in graph.namespaces()}
    groups: dict[str, set[str]] = defaultdict(set)
    for triple in graph:
        for term in triple:
            if not isinstance(term, URIRef):
                continue
            iri = str(term)
            if not iri.startswith(namespace):
                continue
            relative = iri[len(namespace):]
            if not relative:
                continue
            split = max(relative.rfind("/"), relative.rfind("#"))
            if split == len(relative) - 1:
                continue
            parent = namespace + relative[:split + 1]
            parts = [part for part in re.split(r"[/#]+", parent[len(namespace):]) if part]
            if any(part.isdecimal() for part in parts):
                continue
            groups[parent].add(iri)

    eligible = [parent for parent, resources in groups.items()
                if len(resources) >= 2 and parent not in existing.values()]
    eligible.sort(key=lambda parent: (
        -len(groups[parent]),
        len([p for p in re.split(r"[/#]+", parent[len(namespace):]) if p]),
        parent,
    ))

    occupied = set(existing)
    bindings = {}
    for parent in eligible[:MAX_INSTANCE_PREFIXES]:
        parts = [_slug(p) for p in re.split(r"[/#]+", parent[len(namespace):]) if p]
        parts = [p for p in parts if p]
        names = ["_".join(parts[-size:]) for size in range(1, len(parts) + 1)]
        if parent == namespace:
            names = ["kg"]
        prefix = next((n for n in names
                       if re.fullmatch(r"[a-z][a-z0-9_]*", n) and n not in occupied), None)
        if prefix is None:
            index = 1
            while f"kg_{index}" in occupied:
                index += 1
            prefix = f"kg_{index}"
        occupied.add(prefix)
        bindings[prefix] = parent
    return bindings


class CompactTurtleSerializer(TurtleSerializer):
    """Keep short QNames and write other instance IRIs relative to @base.

    RDFLib's normal Turtle serializer intentionally does not relativize
    nested slash paths. This small serializer extension works on RDF terms,
    never on raw TTL text or literal content.
    """

    def __init__(self, graph: Graph, instance_namespace: str):
        super().__init__(graph)
        self.instance_namespace = instance_namespace

    def get_pname(self, uri, gen_prefix=True):
        # Never invent an extra prefix for a nested instance IRI. This also
        # prevents prefix growth when an unexpected instance IRI is a predicate.
        if isinstance(uri, URIRef) and str(uri).startswith(self.instance_namespace):
            gen_prefix = False
        # RDFLib 7.6 uses get_pname; earlier RDFLib 7 releases use getQName.
        parent_method = getattr(super(), "get_pname", None)
        if parent_method is not None:
            return parent_method(uri, gen_prefix)
        return super().getQName(uri, gen_prefix)

    def getQName(self, uri, gen_prefix=True):
        return self.get_pname(uri, gen_prefix)

    def label(self, node, position):
        if isinstance(node, URIRef) and str(node).startswith(self.instance_namespace):
            qname = self.get_pname(node, False)
            if qname:
                return qname
            base = self.base
            iri = str(node)
            if base and iri.startswith(base):
                relative = iri[len(base):]
                # Do not shorten ambiguous or non-normalized URL paths unless
                # the relative form resolves to exactly the same absolute IRI.
                if relative and urljoin(base, relative) == iri:
                    return URIRef(relative).n3()
            return node.n3()
        return super().label(node, position)


def _serialization_graphs(full: Graph, abox: Graph, namespace: str, schema: Graph) -> tuple[Graph, Graph]:
    """Copy graphs with a fresh namespace map, retaining schema/external bindings.

    Re-exporting a v1.0 file must not carry its many generated instance-prefix
    declarations forward. Keep the original schema mappings and non-instance
    namespaces; derive the limited new instance bindings once for both files.
    """
    combined_out = Graph(bind_namespaces="none")
    abox_out = Graph(bind_namespaces="none")
    combined_out += full
    abox_out += abox
    for prefix, uri in schema.namespaces():
        combined_out.bind(prefix, uri)
    for prefix, uri in full.namespaces():
        if not str(uri).startswith(namespace):
            combined_out.bind(prefix, uri, override=False)
    for prefix, uri in _instance_prefixes(combined_out, namespace).items():
        combined_out.bind(prefix, URIRef(uri), override=False)
    for prefix, uri in combined_out.namespaces():
        abox_out.bind(prefix, uri)
    return combined_out, abox_out


def _serialize_compact(graph: Graph, destination: Path, namespace: str) -> None:
    # A fragment namespace uses the document address before # as its base.
    # Example: @base <https://example.org/kg> and <#source/main/...>.
    base = namespace[:-1] if namespace.endswith("#") else namespace
    with destination.open("wb") as stream:
        CompactTurtleSerializer(graph, namespace).serialize(
            stream, base=base, encoding="utf-8"
        )


def abox_output_path(output: Path) -> Path:
    return output.with_name(output.stem + "_abox.ttl")


def write_graph_pair(full: Graph, abox: Graph, output: Path, namespace: str, schema: Graph) -> tuple[Path, int]:
    """Stage and round-trip validate both outputs before replacing either."""
    output = Path(output)
    abox_output = abox_output_path(output)
    if output.resolve() == abox_output.resolve():
        raise ValueError("Combined and ABox output paths must differ.")
    output.parent.mkdir(parents=True, exist_ok=True)
    full_out, abox_out = _serialization_graphs(full, abox, namespace, schema)
    staged = []
    try:
        for graph, path in ((full_out, output), (abox_out, abox_output)):
            temporary = path.with_name(path.name + ".tmp")
            staged.append((temporary, path))
            _serialize_compact(graph, temporary, namespace)
            reread = Graph().parse(str(temporary), format="turtle")
            if len(reread) != len(graph) or not isomorphic(reread, graph):
                raise ValueError(f"Turtle export changed the RDF graph: {path}")
        for temporary, path in staged:
            temporary.replace(path)
    finally:
        for temporary, _ in staged:
            temporary.unlink(missing_ok=True)
    return abox_output, len(abox)


def export_graphs(kg: Graph, schema: Graph, output: Path, namespace: str) -> tuple[Path, int]:
    """Live pipeline: schema and kg share their original blank-node identities.

    All triples added to the original schema are exported. Exact schema
    repetitions are naturally excluded. The prompt still requires ABox only;
    this is an export step, not a new semantic validator.
    """
    for triple in schema:
        if triple not in kg:
            raise ValueError("Combined graph does not contain the original ontology.")
    abox = kg - schema
    return write_graph_pair(kg, abox, output, namespace, schema)


def reexport_existing(ontology: Path, combined: Path, output: Path, namespace: str) -> tuple[Path, int]:
    """Re-export a previously saved combined graph without any model call.

    Independently parsed blank node identifiers differ, so compare the schema
    isomorphically before splitting. Fail if the original schema is not fully
    present or the reconstruction is not equivalent to the combined graph.
    """
    if Path(combined).resolve() in {Path(output).resolve(), abox_output_path(Path(output)).resolve()}:
        raise ValueError("Use a new --output path; the input combined graph will be preserved.")
    if Path(ontology).resolve() in {Path(output).resolve(), abox_output_path(Path(output)).resolve()}:
        raise ValueError("Output must not replace the original ontology.")
    schema = Graph().parse(str(ontology), format="turtle")
    full = Graph().parse(str(combined), format="turtle")
    common, missing, abox = graph_diff(to_isomorphic(schema), to_isomorphic(full))
    if len(missing) or len(common) != len(schema):
        raise ValueError("The combined graph does not contain the original schema unchanged.")
    if not isomorphic(full, common + abox):
        raise ValueError("Schema/ABox split did not reconstruct the combined graph.")
    return write_graph_pair(full, abox, output, namespace, schema)


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-export an existing combined TTL, without an API call.")
    parser.add_argument("--ontology", type=Path, required=True)
    parser.add_argument("--combined", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--namespace", default="https://example.org/kg/")
    args = parser.parse_args()
    if not args.namespace.startswith(("http://", "https://")) or not args.namespace.endswith(("/", "#")):
        parser.error("--namespace must be an absolute HTTP(S) namespace ending in / or #")
    path, count = reexport_existing(args.ontology, args.combined, args.output, args.namespace)
    print(f"Combined TTL: {args.output}")
    print(f"ABox-only TTL: {path} ({count} triples)")
    print("No model request was made.")


if __name__ == "__main__":
    main()
