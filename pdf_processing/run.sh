#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f .venv/Scripts/python.exe ]]; then PYTHON=.venv/Scripts/python.exe
elif [[ -f .venv/bin/python ]]; then PYTHON=.venv/bin/python
else PYTHON=python; fi
"$PYTHON" src/pipeline.py "$@"
