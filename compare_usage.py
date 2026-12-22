"""Print a comparison of saved usage reports. Uses only the standard library."""
import argparse
import json
from pathlib import Path

FIELDS = ("input_tokens", "output_tokens", "total_tokens",
          "reasoning_tokens", "cached_input_tokens")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+", help="Paths to *.usage.json")
    args = parser.parse_args()
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.reports]
    print("\t".join(("file", "status", "batch", "calls", *FIELDS, "elapsed_seconds")))
    for path, report in zip(args.reports, reports):
        summary = report["summary"]
        values = summary["totals"]
        columns = [path.name, report["status"], report["batch_size"],
                   summary["api_calls_attempted"], *(values.get(f) for f in FIELDS),
                   report["elapsed_seconds"]]
        print("\t".join("N/A" if v is None else str(v) for v in columns))
    print("\nN/A = incomplete provider reporting; known partial totals are in each JSON.")
    print("Compare successful runs using identical model, prompt, settings and source inputs.")
    for field in ("model", "prompt_version", "reasoning_effort", "namespace",
                  "selected_chunk_ids", "ontology_triples", "ontology_file", "chunks_file"):
        if any(r.get(field) != reports[0].get(field) for r in reports[1:]):
            print(f"WARNING: reports differ in {field}; verify controlled comparison.")


if __name__ == "__main__":
    main()
