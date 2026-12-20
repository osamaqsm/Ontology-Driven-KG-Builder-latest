# KG Builder — v0.1

A minimal, generic, ontology-driven knowledge graph construction script.

## Method

```text
ontology.ttl + chunks.json
          |
          v
    main.py (one API request per chunk)
          |
          v
    Parse generated Turtle using RDFLib
          |
          v
    Merge schema + extracted RDF triples
          |
          v
    output/knowledge_graph.ttl
```

The complete ontology is sent verbatim with each ready-made chunk. The LLM generates
RDF instance assertions directly in Turtle. There is no ontology profiling, PDF
processing, embedding, retrieval, agent, database, or law-specific code.

## Run in VS Code (Windows PowerShell)

1. Extract the ZIP, then open the **KG_Builder** folder in VS Code.
2. Install Python 3.10+ and open a terminal using **Terminal → New Terminal**.
3. Create a virtual environment and install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

4. Edit `.env`: enter your own API key, model ID and endpoint. No key is included.
   In VS Code, select the interpreter `.venv\Scripts\python.exe`.
5. Check the included example without paying for an API request:

```powershell
.\.venv\Scripts\python.exe main.py --check-inputs
```

6. Start with one chunk, then run all chunks:

```powershell
.\.venv\Scripts\python.exe main.py --limit 1
.\.venv\Scripts\python.exe main.py
```

The example data is fictional and intended only to exercise the pipeline. It is
not a real law or a reference knowledge graph.

On macOS/Linux substitute `./.venv/bin/python` for the virtual environment's
Python path and use `cp .env.example .env`.

## Replace the input files

- `data/ontology.ttl`: your predefined, self-contained RDF/Turtle ontology.
- `data/chunks.json`: prepared law chunks, formatted as a JSON array of objects
  with unique IDs and nonempty text values (UTF-8). An array of strings also
  works; sequential IDs are assigned automatically.

```json
[
  {"id": "article-1", "text": "Text of article 1"},
  {"id": "article-2", "text": "Text of article 2"}
]
```

No particular domain vocabulary, country, ontology namespace, class or property is
required by the Python code. Use absolute ontology IRIs or explicit Turtle bases
so their meanings remain the same when sent to the LLM. Import any required
external schemas into the input TTL beforehand; the script does not fetch imports.

To use custom input or output paths:

```powershell
.\.venv\Scripts\python.exe main.py --ontology "data/my_ontology.ttl" --chunks "data/my_chunks.json" --output "output/my_kg.ttl"
```

## Choose a model

All provider configuration lives in `.env`; no code change is needed.

For OpenAI, use your OpenAI key, an available model ID (the example uses
`gpt-4o-mini`), and `https://api.openai.com/v1`.

For Google Gemini, use your Gemini API key, a compatible model ID available to
your account, and `https://generativelanguage.googleapis.com/v1beta/openai/`.
The same Python SDK is used through Google's OpenAI-compatible API.

References:
- https://developers.openai.com/api/reference/python/resources/chat/subresources/completions/methods/create
- https://ai.google.dev/gemini-api/docs/openai

Model availability, context limits and API costs depend on the provider/account.
The script sends the entire ontology and the source chunk to the configured
provider; do not send private or restricted material without permission.

## Files and functions

| File / function | Purpose |
|---|---|
| `main.py` | Complete pipeline |
| `read_inputs()` | Read ontology and JSON, check input format |
| `extract_chunk()` | Send one chunk and entire ontology to the LLM; parse returned Turtle |
| `build_graph()` | Combine original ontology with extracted assertions |
| `main()` | Configuration, CLI, orchestration and output |
| `.env.example` | API configuration template (no secret) |
| `requirements.txt` | Three Python dependencies |
| `tests/test_builder.py` | Small offline tests |

## Output and limitations

`output/knowledge_graph.ttl` contains the unmodified original ontology triples
plus the generated instance triples. Exact duplicate RDF triples are consolidated
by RDFLib. Each successful run replaces the output; `--limit` writes only the
selected subset. If a chunk fails, the run stops and does not overwrite the
previous output.

The prompt tells the model to use only the supplied ontology and grounded source
facts. The script validates Turtle syntax but intentionally does **not** perform
OWL reasoning, SHACL validation, semantic verification, or entity resolution.
Valid Turtle does not guarantee correct or complete extracted facts. Independent
calls can produce inconsistent identifiers despite the prompt. Inspect the KG
before treating it as a reliable representation of a real law.

## Offline smoke tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

These tests use a mocked model and make no API calls. They verify input reading,
one-request-per-chunk orchestration, merging, generic ontology handling and
invalid/incomplete response errors. A live API test requires your key.
