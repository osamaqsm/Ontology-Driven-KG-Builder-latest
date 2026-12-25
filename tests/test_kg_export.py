import re
import tempfile
import unittest
from pathlib import Path
from rdflib import Graph, Namespace, URIRef, RDF, RDFS, Literal
from rdflib.compare import isomorphic
from kg_export import export_graphs, reexport_existing, MAX_INSTANCE_PREFIXES


class TestKGExport(unittest.TestCase):
    def setUp(self):
        self.ns = "https://example.test/data/"
        self.ex = Namespace("https://example.test/schema#")
        self.schema = Graph().parse(data="""
        @prefix ex: <https://example.test/schema#> .
        @prefix owl: <http://www.w3.org/2002/07/owl#> .
        @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
        ex:Item a owl:Class .
        ex:contains a owl:ObjectProperty ;
          rdfs:domain [ a owl:Class ; owl:unionOf (ex:Item ex:Other) ] .
        """, format="turtle")
        self.facts = Graph()
        self.facts.add((URIRef(self.ns+"concept/key"), RDF.type, self.ex.Item))
        self.facts.add((URIRef(self.ns+"concept/other"), RDF.type, self.ex.Item))
        for group in ("section", "schedule"):
            for row in range(1, 12):
                parent = URIRef(self.ns + f"source/catalog/{group}/{row}")
                child = URIRef(str(parent) + "/entry/4")
                self.facts.add((parent, RDF.type, self.ex.Item))
                self.facts.add((parent, self.ex.contains, child))
                self.facts.add((child, RDFS.label, Literal("مثال", lang="ar")))
        self.kg = self.schema + self.facts
        for p, n in self.schema.namespaces():
            self.kg.bind(p,n)

    def _check(self, out, abox):
        self.assertTrue(isomorphic(Graph().parse(str(out), format="turtle"), self.kg))
        self.assertTrue(isomorphic(Graph().parse(str(abox), format="turtle"), self.facts))
        data = abox.read_text("utf-8")
        self.assertIn("@base <https://example.test/data/>", data)
        self.assertIn("section:1", data)
        self.assertIn("schedule:1", data)
        self.assertIn("concept:key", data)
        self.assertIn("<source/catalog/section/1/entry/4>", data)
        self.assertNotIn("<https://example.test/data/source/catalog/section/1/entry/4>", data)
        self.assertLessEqual(len(re.findall(r"(?m)^@prefix .*? <https://example\.test/data/", data)),MAX_INSTANCE_PREFIXES)

    def test_live_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"test.ttl"
            abox, count = export_graphs(self.kg, self.schema, out, self.ns)
            self.assertEqual(count, len(self.facts))
            self._check(out, abox)

    def test_reexport_prunes_legacy_prefixes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.schema.serialize(str(root/"schema.ttl"), format="turtle")
            for i in range(1, 12):
                self.kg.bind(f"legacy_{i}", URIRef(self.ns+f"source/catalog/section/{i}/entry/"))
            self.kg.serialize(str(root/"old.ttl"), format="turtle")
            abox, count = reexport_existing(root/"schema.ttl", root/"old.ttl", root/"new.ttl", self.ns)
            self.assertEqual(count, len(self.facts))
            self._check(root/"new.ttl", abox)
            self.assertNotIn("@prefix legacy_", abox.read_text("utf-8"))
            self.assertTrue((root/"old.ttl").exists())

    def test_hard_prefix_limit_on_many_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            facts = Graph()
            for n in range(15):
                for j in range(3):
                    s = URIRef(self.ns+f"group_{n}/item_{j}")
                    facts.add((s, RDF.type, self.ex.Item))
                    facts.add((s, URIRef(self.ns+f"group_{n}/relation"), Literal("x")))
            out = Path(tmp)/"many.ttl"
            abox, _ = export_graphs(self.schema+facts, self.schema, out, self.ns)
            self.assertTrue(isomorphic(Graph().parse(str(abox)), facts))
            data = abox.read_text("utf-8")
            self.assertLessEqual(len(re.findall(r"(?m)^@prefix .*? <https://example\.test/data/", data)),MAX_INSTANCE_PREFIXES)

    def test_fragment_namespace_and_literal_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns = "https://example.test/instances#"
            facts = Graph()
            literal = Literal("literal <https://example.test/instances#some/deep/x> يجب أن يبقى", lang="ar")
            subject = URIRef(ns+"some/deep/x")
            facts.add((subject, RDFS.label, literal))
            # Unusual URI with a fragment-backed namespace still round trips.
            facts.add((subject, self.ex.contains, URIRef(ns+"a/b%20c")))
            out = Path(tmp)/"hash.ttl"
            abox, _ = export_graphs(self.schema+facts, self.schema, out, ns)
            self.assertTrue(isomorphic(Graph().parse(str(abox)), facts))
            data = abox.read_text("utf-8")
            self.assertIn("@base <https://example.test/instances>", data)
            self.assertIn("<#some/deep/x>", data)
            self.assertIn(str(literal), data)

    def test_unsafe_relative_path_falls_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            facts = Graph()
            subject = URIRef(self.ns+"nested/../literal-id")
            facts.add((subject, RDF.type, self.ex.Item))
            out = Path(tmp)/"fallback.ttl"
            abox, _ = export_graphs(self.schema+facts, self.schema, out, self.ns)
            self.assertTrue(isomorphic(Graph().parse(str(abox)), facts))
            self.assertIn("<"+str(subject)+">", abox.read_text("utf-8"))

    def test_missing_schema_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"test.ttl"
            with self.assertRaises(ValueError):
                export_graphs(self.facts, self.schema, out, self.ns)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
