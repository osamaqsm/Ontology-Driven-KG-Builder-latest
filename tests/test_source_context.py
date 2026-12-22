"""Offline source-context tests; no API calls. Parser is mocked for payload tests."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main_v3_1 as builder

ROOT = Path(__file__).resolve().parents[1]
ONTOLOGY = "<https://schema.test/T> a <http://www.w3.org/2002/07/owl#Class> ."
NAMESPACE = "https://instances.test/"
CHUNKS = [
    {"id": "one", "text": "Original source text\nالمادة 8",
     "source_context": {"document_id": "document-a", "nested": {"key": "value"}}},
    {"id": "two", "text": "Another source",
     "source_context": {"document_id": "document-b", "legal_source_identifier": "11"}},
]


class SourceContextTests(unittest.TestCase):
    def load_chunks(self, chunks):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            ontology = p / "ontology.ttl"
            source = p / "chunks.json"
            ontology.write_text(ONTOLOGY, encoding="utf-8")
            source.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
            with patch.object(builder, "Graph") as parser:
                parser.return_value.parse.return_value = ["schema triple"]
                return builder.read_inputs(ontology, source)[2]

    def messages(self, chunks):
        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop",
                message=SimpleNamespace(content="# No facts"))])
        with patch.object(builder, "Graph"):
            builder.extract_batch(client, "fake-model", ONTOLOGY, chunks, NAMESPACE)
        client.chat.completions.create.assert_called_once()
        return client.chat.completions.create.call_args.kwargs["messages"]

    def test_generic_context_and_verbatim_text(self):
        self.assertEqual(self.load_chunks(CHUNKS), CHUNKS)

    def test_legacy_input_unchanged(self):
        self.assertEqual(self.load_chunks([
            "text", {"text": "second", "unrelated_metadata": "ignored"},
            {"text": "third", "source_context": {}},
        ]), [{"id": "1", "text": "text"}, {"id": "2", "text": "second"},
              {"id": "3", "text": "third"}])

    def test_non_object_context_rejected(self):
        with self.assertRaisesRegex(ValueError, "source_context must be a JSON object"):
            self.load_chunks([{"text": "example", "source_context": ["not an object"]}])

    def test_joint_payload_contains_context(self):
        messages = self.messages(CHUNKS)
        self.assertEqual(messages[0]["content"], builder.SYSTEM_PROMPT + "\n\n" + builder.BATCH_INSTRUCTIONS)
        user = messages[1]["content"]
        self.assertIn(builder.SOURCE_CONTEXT_GUIDANCE, user)
        self.assertEqual(json.loads(user.split("SOURCE CHUNKS (JSON array):\n", 1)[1]), CHUNKS)

    def test_single_payload_contains_context(self):
        messages = self.messages(CHUNKS[:1])
        self.assertEqual(messages[0]["content"], builder.SYSTEM_PROMPT)
        self.assertIn(builder.SOURCE_CONTEXT_GUIDANCE, messages[1]["content"])
        self.assertEqual(json.loads(messages[1]["content"].split("SOURCE CHUNK (JSON):\n", 1)[1]), CHUNKS[0])

    def test_legacy_messages_identical(self):
        legacy = [{"id": c["id"], "text": c["text"]} for c in CHUNKS]
        prefix = f"Instance namespace: {NAMESPACE}\n\nPREDEFINED ONTOLOGY (Turtle):\n{ONTOLOGY}\n\n"
        for chunks in (legacy[:1], legacy):
            messages = self.messages(chunks)
            single = len(chunks) == 1
            expected = prefix + ("SOURCE CHUNK (JSON):\n" if single else "SOURCE CHUNKS (JSON array):\n")
            expected += json.dumps(chunks[0] if single else chunks, ensure_ascii=False)
            self.assertEqual(messages[1]["content"], expected)
            self.assertEqual(messages[0]["content"], builder.SYSTEM_PROMPT if single else builder.SYSTEM_PROMPT + "\n\n" + builder.BATCH_INSTRUCTIONS)

    def test_fixture_preserves_one_shared_document(self):
        source = json.loads((ROOT / "data/article_table_link_context.json").read_text(encoding="utf-8"))
        self.assertEqual(len(source), 16)
        self.assertEqual({c["source_context"]["document_id"] for c in source}, {"main"})
        self.assertEqual(sum("legal_source_identifier" in c["source_context"] for c in source), 11)
        self.assertTrue(all(c["status"] != "incomplete_at_document_end" for c in source))


if __name__ == "__main__":
    unittest.main()
