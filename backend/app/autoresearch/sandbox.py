"""
Module C: static check and subprocess runner for generated strategy code.

Generated code is never exec'd in the orchestrator process. Two layers:

  1. `validate_strategy_source`: a static check of the syntax tree. It is a
     blocklist of names (imports, builtins, attribute names). It rejects the
     obvious ways to touch files, the network or the interpreter, including
     file I/O through the whitelisted libraries (`pd.read_csv`, `np.save`,
     `df.to_csv`, ...).
  2. `execute_strategy`: runs the code in a separate Python process with a
     timeout and a fresh temporary working directory.

What this is not: a sandbox or a jail. The subprocess runs as the same user
with the same file and network permissions as the caller. Anything that gets
past the static check can read the labelled dataset, or anything else the
user can read. A blocklist cannot be complete. One known way through is
pinned in the tests: scikit-learn's text vectorizers read files when built
with `input="filename"`, and no blocked name appears in that code. Treat the
static check as a filter for mistakes and lazy cheats, and run untrusted
code only inside real OS-level isolation (container, separate user, no
network).
"""
from __future__ import annotations

import ast
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from textwrap import dedent

logger = logging.getLogger(__name__)

# Modules the generated strategy is allowed to import
ALLOWED_TOP_LEVEL_MODULES = frozenset({
    "pandas", "pd",
    "numpy", "np",
    "sklearn", "scikit-learn",
    "scipy",
    "math",
    "statistics",
    "collections",
    "functools",
    "itertools",
    "operator",
    "dataclasses",
    "typing",
    "datetime",
    "json",
    "re",
    "copy",
    "abc",
})

# Builtins that must never be referenced, called or not. The second line
# closes the string-based ways around the attribute rules below.
BLOCKED_BUILTINS = frozenset({
    "open", "exec", "eval", "compile", "__import__",
    "breakpoint", "exit", "quit", "input",
    "getattr", "setattr", "delattr", "globals", "locals", "vars",
})

# Modules that must never be imported
BLOCKED_MODULES = frozenset({
    "os", "sys", "subprocess", "socket", "http",
    "urllib", "requests", "httpx", "aiohttp",
    "shutil", "pathlib", "glob", "io",
    "ctypes", "multiprocessing", "threading",
    "signal", "pickle", "shelve", "sqlite3",
    "importlib", "builtins", "code", "codeop",
})

# Attribute names that reach the standard library through a whitelisted
# module (for example `dataclasses.sys` or `dataclasses.inspect.linecache`).
# `signal` is left out on purpose: `scipy.signal` is a legitimate import.
BLOCKED_MODULE_ATTRIBUTES = (BLOCKED_MODULES - {"signal"}) | frozenset({
    "inspect", "linecache", "tokenize", "codecs", "tempfile", "zipfile",
    "tarfile", "gzip", "bz2", "lzma", "mmap", "fileinput", "runpy",
    "pkgutil", "ftplib", "smtplib", "ssl", "joblib",
    # numpy and scipy subpackages that load files, fetch data or build code
    "ctypeslib", "f2py", "distutils", "testing", "datasets", "externals",
})

# Attribute names that do file or network I/O in pandas, numpy, scipy or
# scikit-learn, or that look attributes up by string.
BLOCKED_IO_ATTRIBUTES = frozenset({
    "load", "loadtxt", "loadmat", "genfromtxt", "fromfile", "fromregex",
    "save", "savez", "savez_compressed", "savetxt", "savemat",
    "tofile", "dump", "memmap", "open_memmap", "DataSource",
    "ExcelFile", "ExcelWriter", "HDFStore", "get_handle",
    "attrgetter", "methodcaller",
})
BLOCKED_IO_PREFIXES = ("read_", "load_", "save_", "fetch_")

# pandas `to_*` methods mostly write somewhere (to_csv, to_parquet, to_sql,
# to_pickle, to_clipboard, ...). These few only convert in memory.
SAFE_TO_METHODS = frozenset({
    "to_dict", "to_list", "to_numpy", "to_frame", "to_series", "to_records",
    "to_datetime", "to_numeric", "to_timedelta", "to_period", "to_timestamp",
    "to_pydatetime", "to_pytimedelta", "to_flat_index",
})


def _attribute_problem(name: str) -> str | None:
    """Why an attribute or imported name is not allowed, or None if it is."""
    if name.startswith("_"):
        return "private or dunder attribute"
    if name in BLOCKED_MODULE_ATTRIBUTES:
        return "reaches a blocked module"
    if name in BLOCKED_IO_ATTRIBUTES or name.startswith(BLOCKED_IO_PREFIXES):
        return "file or network I/O"
    if name.startswith("to_") and name not in SAFE_TO_METHODS:
        return "file or network I/O"
    return None


def _import_errors(module: str, lineno: int) -> list[str]:
    parts = module.split(".")
    top = parts[0]
    if top in BLOCKED_MODULES:
        return [f"Blocked import: {module} (line {lineno})"]
    if top not in ALLOWED_TOP_LEVEL_MODULES:
        return [f"Disallowed import: {module} (line {lineno})"]
    for part in parts[1:]:
        if _attribute_problem(part):
            return [f"Blocked import: {module} (line {lineno})"]
    return []


def validate_strategy_source(code: str) -> list[str]:
    """
    Static check of strategy source code.

    Returns a list of error strings. An empty list means the code passed the
    check. It does not mean the code is safe: see the module docstring for
    what the check cannot see.
    """
    errors = []

    # Step 1: syntax check
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        errors.append(f"SyntaxError at line {e.lineno}: {e.msg}")
        return errors

    # Names that are called directly get the clearer "Blocked call" message.
    called_names = {
        id(node.func)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    called_attrs = {
        id(node.func)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }

    for node in ast.walk(tree):
        # Step 2: imports
        if isinstance(node, ast.Import):
            for alias in node.names:
                errors.extend(_import_errors(alias.name, node.lineno))

        elif isinstance(node, ast.ImportFrom):
            if node.level or not node.module:
                errors.append(f"Disallowed import: relative import (line {node.lineno})")
                continue
            found = _import_errors(node.module, node.lineno)
            errors.extend(found)
            if not found:
                for alias in node.names:
                    if alias.name == "*" or _attribute_problem(alias.name):
                        errors.append(
                            f"Blocked import: {node.module}.{alias.name} (line {node.lineno})"
                        )

        # Step 3: blocked builtins, called or just referenced
        elif isinstance(node, ast.Name) and node.id in BLOCKED_BUILTINS:
            if id(node) in called_names:
                errors.append(f"Blocked call: {node.id}() (line {node.lineno})")
            else:
                errors.append(f"Blocked name: {node.id} (line {node.lineno})")
        elif isinstance(node, ast.Name) and node.id.startswith("__"):
            errors.append(f"Blocked name: {node.id} (line {node.lineno})")

        # Step 4: attribute access, called or not
        elif isinstance(node, ast.Attribute):
            # `re.compile` is fine. The builtin compile() is only reachable
            # by name, which step 3 rejects.
            if node.attr in BLOCKED_BUILTINS - {"compile"}:
                if id(node) in called_attrs:
                    errors.append(f"Blocked call: .{node.attr}() (line {node.lineno})")
                else:
                    errors.append(f"Blocked attribute: .{node.attr} (line {node.lineno})")
            else:
                problem = _attribute_problem(node.attr)
                if problem:
                    errors.append(
                        f"Blocked attribute: .{node.attr} ({problem}) (line {node.lineno})"
                    )

    # Step 5: check that predict() function exists
    has_predict = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "predict":
            has_predict = True
            break
    if not has_predict:
        errors.append("Missing required function: predict(row)")

    return errors


# The runner script is written to a temp file and executed in a subprocess.
# It imports the strategy, iterates rows, and writes predictions to stdout.
_RUNNER_TEMPLATE = dedent("""\
    import json
    import sys
    import traceback

    # Load strategy module
    sys.path.insert(0, "{sandbox_dir}")
    try:
        import strategy
    except Exception as e:
        print(json.dumps({{"error": f"Import error: {{e}}", "predictions": []}}))
        sys.exit(1)

    # Read input rows
    with open("{input_path}") as f:
        rows = json.load(f)

    predictions = []
    for i, row in enumerate(rows):
        try:
            result = strategy.predict(row)
            if not isinstance(result, dict):
                result = {{"action": "PASS", "fair_value": 0.5, "confidence": 0.0, "limit_price": None}}
            # Ensure required keys
            result.setdefault("action", "PASS")
            result.setdefault("fair_value", 0.5)
            result.setdefault("confidence", 0.0)
            result.setdefault("limit_price", None)
            predictions.append(result)
        except Exception as e:
            predictions.append({{
                "action": "PASS",
                "fair_value": 0.5,
                "confidence": 0.0,
                "limit_price": None,
                "error": f"Row {{i}}: {{e}}",
            }})

    print(json.dumps({{"error": None, "predictions": predictions}}))
""")


def execute_strategy(
    strategy_code: str,
    data_rows: list[dict],
    timeout_seconds: int = 60,
    sandbox_dir: str | None = None,
) -> tuple[list[dict], str, float]:
    """
    Execute a strategy in a separate Python process with a timeout.

    This bounds runtime and keeps a crash out of the caller's process. It is
    not a jail: the child has the caller's file and network permissions.

    Args:
        strategy_code: Python source code with a predict(row) function.
        data_rows: List of dicts, one per timestamp to evaluate.
        timeout_seconds: Max execution time before kill.
        sandbox_dir: Working directory for the subprocess. When None (the
            default) a fresh temporary directory is created for this call
            and removed afterwards, so concurrent runs cannot collide.

    Returns:
        (predictions, error_log, elapsed_seconds)
        predictions is a list of dicts with action/fair_value/confidence/limit_price.
        error_log is stderr output or timeout message.
    """
    if sandbox_dir is None:
        with tempfile.TemporaryDirectory(prefix="autoresearch_run_") as tmp:
            return _execute_in(Path(tmp), strategy_code, data_rows, timeout_seconds)
    sandbox = Path(sandbox_dir)
    sandbox.mkdir(parents=True, exist_ok=True)
    return _execute_in(sandbox, strategy_code, data_rows, timeout_seconds)


def _execute_in(
    sandbox: Path,
    strategy_code: str,
    data_rows: list[dict],
    timeout_seconds: int,
) -> tuple[list[dict], str, float]:
    # Write strategy module
    strategy_path = sandbox / "strategy.py"
    strategy_path.write_text(strategy_code)

    # Write input data
    input_path = sandbox / "input.json"
    # Convert non-serializable types
    clean_rows = _sanitize_rows(data_rows)
    with open(input_path, "w") as f:
        json.dump(clean_rows, f)

    # Write runner script
    runner_path = sandbox / "_runner.py"
    runner_code = _RUNNER_TEMPLATE.format(
        sandbox_dir=str(sandbox),
        input_path=str(input_path),
    )
    runner_path.write_text(runner_code)

    # Execute in subprocess
    t0 = time.monotonic()
    try:
        result = subprocess.run(
            [sys.executable, str(runner_path)],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            cwd=str(sandbox),
            env={
                "PATH": os.environ.get("PATH", ""),
                "HOME": os.environ.get("HOME", "/tmp"),
                "PYTHONPATH": "",
                "PYTHONDONTWRITEBYTECODE": "1",
            },
        )
        elapsed = time.monotonic() - t0

        stderr_log = result.stderr.strip()
        if result.returncode != 0:
            return [], stderr_log or f"Process exited with code {result.returncode}", elapsed

        # Parse stdout
        try:
            output = json.loads(result.stdout)
        except json.JSONDecodeError:
            return [], f"Invalid JSON output: {result.stdout[:500]}", elapsed

        error = output.get("error")
        predictions = output.get("predictions", [])

        if error:
            return predictions, error, elapsed

        return predictions, stderr_log, elapsed

    except subprocess.TimeoutExpired:
        elapsed = time.monotonic() - t0
        return [], f"TIMEOUT after {timeout_seconds}s", elapsed


def _sanitize_rows(rows: list[dict]) -> list[dict]:
    """
    Convert non-JSON-serializable values in data rows.

    Missing numbers (NaN) become None, so a strategy can test for a missing
    input with `row.get(key) is None`.
    """
    import datetime as dt
    import math

    clean = []
    for row in rows:
        clean_row = {}
        for k, v in row.items():
            if isinstance(v, (dt.date, dt.datetime)):
                clean_row[k] = v.isoformat()
            elif hasattr(v, "item"):  # numpy scalar
                v = v.item()
                clean_row[k] = None if isinstance(v, float) and math.isnan(v) else v
            elif isinstance(v, float) and math.isnan(v):
                clean_row[k] = None
            elif v is None or isinstance(v, (int, float, str, bool)):
                clean_row[k] = v
            else:
                clean_row[k] = str(v)
        clean.append(clean_row)
    return clean
