"""Offline tests for the controlled batching and usage experiment."""
import argparse
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main_v3_1 as builder

ONTOLOGY = "<https://schema.test/T> a <http://www.w3.org/2002/07/owl#Class> ."
FACTS = "<https://instances.test/x> a <https://schema.test/T> ."
CHUNKS = [{"id": str(i), "text": f"Source {i}"} for i in range(1, 10)]


def reply(*, usage=True, finish="stop"):
    details = SimpleNamespace(
        prompt_tokens=100, completion_tokens=40, total_tokens=140,
        completion_tokens_details=SimpleNamespace(reasoning_tokens=15),
        prompt_tokens_details=SimpleNamespace(cached_tokens=30),
    )
    return SimpleNamespace(model="fake-model", usage=details if usage else None,
                           choices=[SimpleNamespace(finish_reason=finish,
                                                   message=SimpleNamespace(content=FACTS))])


class BatchUsageTests(unittest.TestCase):
    def test_grouping_usage_and_single_message_compatibility(self):
        for size, expected in [(1, [1] * 9), (3, [3, 3, 3]), (4, [4, 4, 1]), (9, [9])]:
            with self.subTest(batch_size=size):
                client = Mock()
                client.chat.completions.create.return_value = reply()
                requests = []
                schema = builder.Graph().parse(data=ONTOLOGY, format="turtle")
                graph = builder.build_graph(client, "fake-model", ONTOLOGY, schema,
                                            CHUNKS, "https://instances.test/",
                                            batch_size=size, requests=requests)
                self.assertEqual(len(graph), len(schema) + 1)
                self.assertEqual(client.chat.completions.create.call_count, len(expected))
                self.assertEqual([r["chunk_count"] for r in requests], expected)
                self.assertEqual([i for r in requests for i in r["chunk_ids"]],
                                 [c["id"] for c in CHUNKS])
                for call, record in zip(client.chat.completions.create.call_args_list, requests):
                    messages = call.kwargs["messages"]
                    user = messages[1]["content"]
                    self.assertEqual(user.count(ONTOLOGY), 1)
                    if record["chunk_count"] == 1:
                        chunk = CHUNKS[int(record["chunk_ids"][0])-1]
                        self.assertEqual(messages[0]["content"], builder.SYSTEM_PROMPT)
                        self.assertEqual(user, "Instance namespace: https://instances.test/\n\n"
                                                f"PREDEFINED ONTOLOGY (Turtle):\n{ONTOLOGY}\n\n"
                                                f"SOURCE CHUNK (JSON):\n{json.dumps(chunk, ensure_ascii=False)}")
                    else:
                        self.assertIn(builder.BATCH_INSTRUCTIONS, messages[0]["content"])
                        array = json.loads(user.split("SOURCE CHUNKS (JSON array):\n", 1)[1])
                        self.assertEqual(array, [CHUNKS[int(i)-1] for i in record["chunk_ids"]])
                totals = builder.usage_summary(requests)["totals"]
                self.assertEqual(totals["total_tokens"], 140 * len(expected))
                self.assertEqual(totals["reasoning_tokens"], 15 * len(expected))
                self.assertEqual(totals["cached_input_tokens"], 30 * len(expected))

    def test_missing_usage_stays_unknown(self):
        yes = builder.token_usage(reply())
        no = builder.token_usage(reply(usage=False))
        self.assertTrue(all(v is None for v in no.values()))
        records = [{"usage": u, "response_received": True, "status": "succeeded"}
                   for u in [yes, no]]
        summary = builder.usage_summary(records)
        self.assertIsNone(summary["totals"]["total_tokens"])
        self.assertEqual(summary["known_totals"]["total_tokens"], 140)
        self.assertEqual(summary["requests_reporting_each_field"]["total_tokens"], 1)

    def test_missing_optional_counts_and_provider_total(self):
        counts = builder.token_usage(SimpleNamespace(usage={
            "prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 150,
        }))
        self.assertEqual(counts["total_tokens"], 150)
        self.assertIsNone(counts["reasoning_tokens"])
        self.assertIsNone(counts["cached_input_tokens"])

    def test_batch_size_argument(self):
        self.assertEqual(builder.parse_batch_size("all"), "all")
        self.assertEqual(builder.parse_batch_size("3"), 3)
        for value in ("0", "-2", "abc"):
            with self.assertRaises(argparse.ArgumentTypeError):
                builder.parse_batch_size(value)

    def _run_cli(self, directory, client, size):
        directory = Path(directory)
        ontology = directory / "ontology.ttl"
        chunks = directory / "chunks.json"
        target = directory / "kg.ttl"
        ontology.write_text(ONTOLOGY, encoding="utf-8")
        chunks.write_text(json.dumps(CHUNKS), encoding="utf-8")
        argv = ["main_v3_1.py", "--ontology", str(ontology), "--chunks", str(chunks),
                "--output", str(target), "--batch-size", size, "--limit", "9"]
        with patch.object(sys, "argv", argv), patch.object(builder, "OpenAI", return_value=client), \
             patch.dict(os.environ, {"LLM_MODEL": "fake-model", "LLM_API_KEY": "not-real",
                                     "LLM_BASE_URL": "https://invalid.test/v1",
                                     "KG_NAMESPACE": "https://instances.test/",
                                     "LLM_REASONING_EFFORT": "medium"}):
            builder.main()

    def test_full_mode_cli_writes_usage(self):
        client = Mock()
        client.chat.completions.create.return_value = reply()
        with tempfile.TemporaryDirectory() as directory:
            self._run_cli(directory, client, "all")
            report = json.loads((Path(directory)/"kg.usage.json").read_text())
            self.assertEqual(report["status"], "succeeded")
            self.assertEqual(report["planned_api_calls"], 1)
            self.assertEqual(report["requests"][0]["chunk_count"], 9)
            self.assertEqual(report["summary"]["totals"]["total_tokens"], 140)
            self.assertTrue((Path(directory)/"kg.ttl").exists())

    def test_truncation_reports_usage_and_keeps_existing_graph(self):
        client = Mock()
        client.chat.completions.create.side_effect = [reply(), reply(finish="length")]
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)/"kg.ttl"
            target.write_text("# Previous KG")
            with self.assertRaisesRegex(RuntimeError, "did not finish"):
                self._run_cli(directory, client, "3")
            self.assertEqual(target.read_text(), "# Previous KG")
            report = json.loads((Path(directory)/"kg.usage.json").read_text())
            self.assertEqual(report["status"], "failed")
            self.assertEqual(report["summary"]["totals"]["total_tokens"], 280)
            self.assertEqual(report["requests"][1]["finish_reason"], "length")
            self.assertEqual(report["summary"]["successful_extractions"], 1)

    def test_timeout_keeps_partial_known_usage(self):
        client = Mock()
        client.chat.completions.create.side_effect = [reply(), TimeoutError("simulated timeout")]
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "simulated timeout"):
                self._run_cli(directory, client, "3")
            report = json.loads((Path(directory)/"kg.usage.json").read_text())
            self.assertEqual(report["summary"]["api_calls_attempted"], 2)
            self.assertIsNone(report["summary"]["totals"]["total_tokens"])
            self.assertEqual(report["summary"]["known_totals"]["total_tokens"], 140)
            self.assertFalse(report["requests"][1]["response_received"])
            self.assertFalse((Path(directory)/"kg.ttl").exists())


if __name__ == "__main__":
    unittest.main()
