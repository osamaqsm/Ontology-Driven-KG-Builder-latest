"""One-time integration patch that keeps the user's current prompt untouched."""

from pathlib import Path
import ast
import shutil


TARGET = Path(__file__).resolve().parent / "main_v3_1.py"
IMPORT_OLD = "from rdflib import Graph\n"
IMPORT_NEW = IMPORT_OLD + "from kg_export import export_graphs\n"
OLD = '''        # Preserve the v3.3 all-or-nothing graph output behavior.
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_name(args.output.name + ".tmp")
        try:
            kg.serialize(destination=str(temporary), format="turtle", encoding="utf-8")
            Graph().parse(str(temporary), format="turtle")
            temporary.replace(args.output)
        finally:
            temporary.unlink(missing_ok=True)
'''
NEW = '''        # Format and save the same extraction in two Turtle files.
        abox_path, abox_count = export_graphs(kg, schema, args.output, namespace)
        report["output_abox_file"] = str(abox_path)
        report["output_abox_triples"] = abox_count
        print(f"Saved ABox-only graph: {abox_path} ({abox_count} triples)")
'''


def _prompt(src: str) -> str:
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SYSTEM_PROMPT" for t in node.targets):
            return ast.get_source_segment(src, node) or ""
    raise ValueError("SYSTEM_PROMPT not found; script not changed.")


def main():
    if not TARGET.is_file() or not TARGET.with_name("kg_export.py").is_file():
        raise SystemExit("Place both update files alongside main_v3_1.py in the project root.")
    original = TARGET.read_text(encoding="utf-8-sig")
    if IMPORT_NEW in original and NEW in original:
        print("KG export update already installed.")
        return
    if original.count(IMPORT_OLD) != 1 or original.count(OLD) != 1:
        raise SystemExit("The expected v3.4-lite/v3.5 export code was not found exactly. No file changed.")
    updated = original.replace(IMPORT_OLD, IMPORT_NEW, 1).replace(OLD, NEW, 1)
    if _prompt(updated) != _prompt(original):
        raise SystemExit("Prompt preservation check failed. No file changed.")
    compile(updated, str(TARGET), "exec")
    backup = TARGET.with_name(TARGET.name + ".before_export_update.bak")
    if backup.exists():
        raise SystemExit(f"Backup already exists: {backup.name}. No file changed.")
    shutil.copy2(TARGET, backup)
    temp = TARGET.with_name(TARGET.name + ".export_update.tmp")
    try:
        temp.write_text(updated, encoding="utf-8")
        temp.replace(TARGET)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Updated {TARGET.name}. System prompt unchanged.")
    print(f"Backup: {backup.name}")


if __name__ == "__main__":
    main()
