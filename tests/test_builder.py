"""Offline tests: the LLM is mocked; no API key or network calls are required."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from rdflib import Graph, URIRef
from rdflib.namespace import RDF

from main import ROOT, build_graph, extract_chunk, main, read_inputs


def response(text, finish_reason="stop"):
    return SimpleNamespace(choices=[SimpleNamespace(
        finish_reason=finish_reason, message=SimpleNamespace(content=text)
    )])


class BuilderTests(unittest.TestCase):
    def test_sample_inputs(self):
        _, schema, chunks = read_inputs(ROOT / "data/ontology.ttl", ROOT / "data/chunks.json")
        self.assertGreater(len(schema), 0)
        self.assertEqual(len(chunks), 2)
        self.assertIn("المادة", chunks[0]["text"])

    def test_generic_ontology_and_merge(self):
        # A deliberately unrelated vocabulary: no legal ontology assumptions.
        ontology = "@prefix z: <https://unrelated.test/schema#> . z:Thing a <http://www.w3.org/2002/07/owl#Class> ."
        schema = Graph().parse(data=ontology, format="turtle")
        chunks = [{"id": "a", "text": "One thing."}, {"id": "b", "text": "The same thing."}]
        client = Mock()
        facts = "<https://instances.test/one> a <https://unrelated.test/schema#Thing> ."
        client.chat.completions.create.side_effect = [response(facts), response(f"```ttl\n{facts}\n```")]
        graph = build_graph(client, "fake-model", ontology, schema, chunks, "https://instances.test/")
        self.assertEqual(client.chat.completions.create.call_count, 2)
        self.assertEqual(len(graph), len(schema) + 1)
        self.assertIn((URIRef("https://instances.test/one"), RDF.type,
                       URIRef("https://unrelated.test/schema#Thing")), graph)
        for call, chunk in zip(client.chat.completions.create.call_args_list, chunks):
            prompt = call.kwargs["messages"][1]["content"]
            self.assertIn(ontology, prompt)
            self.assertIn(chunk["text"], prompt)

    def test_invalid_turtle_is_rejected(self):
        client = Mock()
        client.chat.completions.create.return_value = response("this is not Turtle")
        with self.assertRaises(Exception):
            extract_chunk(client, "fake", "ontology", {"id": "1", "text": "text"}, "https://instances.test/")

    def test_incomplete_response_is_rejected(self):
        client = Mock()
        client.chat.completions.create.return_value = response("# truncated", "length")
        with self.assertRaisesRegex(ValueError, "did not finish"):
            extract_chunk(client, "fake", "ontology", {"id": "1", "text": "text"}, "https://instances.test/")

    def test_no_facts_is_valid(self):
        client = Mock()
        client.chat.completions.create.return_value = response("# No facts")
        facts = extract_chunk(client, "fake", "ontology", {"id": "1", "text": "text"}, "https://instances.test/")
        self.assertEqual(len(facts), 0)


    def test_cli_writes_parseable_output(self):
        client = Mock()
        client.chat.completions.create.return_value = response(
            "<https://example.org/kg/article-1> a <https://example.org/demo-regulation#Article> ."
        )
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "kg.ttl"
            with patch.object(sys, "argv", ["main.py", "--limit", "1", "--output", str(target)]), \
                    patch.dict(os.environ, {"LLM_API_KEY": "fake", "LLM_MODEL": "fake",
                                            "LLM_BASE_URL": "https://example.test/v1",
                                            "KG_NAMESPACE": "https://example.org/kg/"}), \
                    patch("main.OpenAI", return_value=client):
                main()
            result = Graph().parse(str(target), format="turtle")
            _, schema, _ = read_inputs(ROOT / "data/ontology.ttl", ROOT / "data/chunks.json")
            self.assertEqual(len(result), len(schema) + 1)
            self.assertEqual(client.chat.completions.create.call_count, 1)

    def test_cli_preserves_existing_output_on_failure(self):
        client = Mock()
        client.chat.completions.create.side_effect = [
            response("# No facts"),
            response("not valid Turtle"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "kg.ttl"
            target.write_text("# Existing output", encoding="utf-8")
            with patch.object(sys, "argv", ["main.py", "--output", str(target)]), \
                    patch.dict(os.environ, {"LLM_API_KEY": "fake", "LLM_MODEL": "fake",
                                            "LLM_BASE_URL": "https://example.test/v1",
                                            "KG_NAMESPACE": "https://example.org/kg/"}), \
                    patch("main.OpenAI", return_value=client):
                with self.assertRaisesRegex(RuntimeError, "article-2"):
                    main()
            self.assertEqual(target.read_text(encoding="utf-8"), "# Existing output")

    def test_duplicate_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            chunks = Path(directory) / "chunks.json"
            chunks.write_text(json.dumps([{"id": "x", "text": "A"}, {"id": "x", "text": "B"}]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unique"):
                read_inputs(ROOT / "data/ontology.ttl", chunks)


if __name__ == "__main__":
    unittest.main()
