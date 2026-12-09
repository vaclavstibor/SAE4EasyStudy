#!/usr/bin/env python3
"""Print the code digest that ``identity.app.code`` of a record would carry for the checkout in the current directory.

    python qa/code_hash.py [path/to/server]

Run it on a clean checkout of ``identity.app.commit``; the same ``sha256`` and ``n_files`` means the process ran exactly that
commit's code. Loads ``artifact_identity.py`` by path (no torch, no application import).
"""
import importlib.util
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
path = root / "server" / "plugins" / "steering" / "recommendation" / "artifact_identity.py"
spec = importlib.util.spec_from_file_location("artifact_identity", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
print(module.code_digest(sys.argv[1] if len(sys.argv) > 1 else str(root / "server")))
