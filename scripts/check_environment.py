"""Check the reproducible local runtime without mutating project data."""
from __future__ import annotations

import importlib
import json
import platform
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    modules = ["numpy", "pandas", "sklearn", "xgboost", "matplotlib", "joblib"]
    imports = {}
    for name in modules:
        try:
            module = importlib.import_module(name)
            imports[name] = {"ok": True, "version": getattr(module, "__version__", "unknown")}
        except Exception as exc:
            imports[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    result = {
        "python": sys.version,
        "platform": platform.platform(),
        "inside_project_venv": Path(sys.prefix).resolve() == (root / ".venv").resolve(),
        "imports": imports,
        "passed": sys.version_info >= (3, 11) and all(v["ok"] for v in imports.values()),
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

