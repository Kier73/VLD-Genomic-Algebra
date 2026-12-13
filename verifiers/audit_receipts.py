#!/usr/bin/env python3
"""
Standalone Zero-Import Zero-Float Receipt Auditor (Python).
Enforces Universal SAVCE Law 1 (contains_float == False) via:
  1. Raw lexical token scan rejecting any JSON floating-point number literal
     (decimal point or scientific notation) outside quoted strings.
  2. Structural JSON parse rejecting any Python float instance anywhere in the tree.
  3. Optional check that any explicit `contains_float` key is strictly boolean False.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import List, Tuple

# Matches JSON string literals OR non-string numeric float tokens (e.g., 0.0, -1.25, 1e-6, 1E+3)
_TOKEN_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|'
    r'(?P<float>-?(?:0|[1-9]\d*)(?:\.\d+(?:[eE][+-]?\d+)?|[eE][+-]?\d+))'
)


def audit_json_text(text: str, path_label: str) -> List[str]:
    errors: List[str] = []

    # 1. Raw lexical float scan outside strings
    for m in _TOKEN_RE.finditer(text):
        flt = m.group("float")
        if flt is not None:
            line = text.count("\n", 0, m.start()) + 1
            errors.append(f"{path_label}:{line}: raw float literal {flt!r}")
            if len(errors) >= 10:
                errors.append(f"{path_label}: (additional float errors truncated)")
                break

    # 2. Structural parse check
    def _reject_float(val: str) -> None:
        raise ValueError(f"float token encountered: {val}")

    try:
        obj = json.loads(text, parse_float=_reject_float)
    except Exception as exc:
        errors.append(f"{path_label}: parse_float/JSON error: {exc}")
        return errors

    # 3. Check explicit contains_float flags if present
    def _walk(node: object, loc: str) -> None:
        if isinstance(node, float):
            errors.append(f"{path_label}:{loc}: Python float instance {node!r}")
        elif isinstance(node, dict):
            if "contains_float" in node and node["contains_float"] is not False:
                errors.append(
                    f"{path_label}:{loc}.contains_float is {node['contains_float']!r} (must be False)"
                )
            for k, v in node.items():
                _walk(v, f"{loc}.{k}")
        elif isinstance(node, list):
            for i, v in enumerate(node):
                _walk(v, f"{loc}[{i}]")

    _walk(obj, "$")
    return errors


def collect_targets(args: List[str]) -> List[Path]:
    targets: List[Path] = []
    for raw in args:
        p = Path(raw)
        if p.is_file():
            targets.append(p)
        elif p.is_dir():
            # Only audit top-level canonical receipts in directory (skip legacy/ subdir unless explicitly passed)
            for fp in sorted(p.glob("*.json")):
                targets.append(fp)
        else:
            raise FileNotFoundError(f"Target not found: {p}")
    return targets


def main(argv: List[str]) -> int:
    if len(argv) < 2:
        print("Usage: audit_receipts.py <file_or_dir> [...]", file=sys.stderr)
        return 2
    targets = collect_targets(argv[1:])
    if not targets:
        print("[AUDIT FAIL] No JSON receipt files found.", file=sys.stderr)
        return 1

    all_errors: List[str] = []
    for fp in targets:
        text = fp.read_text(encoding="utf-8")
        errs = audit_json_text(text, str(fp))
        if errs:
            all_errors.extend(errs)
            print(f"[FAIL] {fp} ({len(errs)} violation(s))")
        else:
            print(f"[PASS] {fp} (contains_float=false, 0 float tokens)")

    if all_errors:
        for e in all_errors:
            print("  ERROR:", e, file=sys.stderr)
        return 1
    print(f"[AUDIT PASS] Python zero-float auditor verified {len(targets)} file(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
