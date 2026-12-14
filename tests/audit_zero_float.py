"""SAVCE Zero-Float Purity Auditor for Python AST, C11 objdump, and JSON receipts.

Enforces strict zero-float invariants across all vld-genomic-algebra v1.1.0 artifacts:
  1. Python AST audit: 0 float/complex literals, 0 true divisions (/), 0 float() calls,
     0 banned floating-point module imports (math, numpy, scipy, statistics, cmath).
  2. C11 ELF disassembly audit (objdump -d): FP_COMPUTE_COUNT == 0 across all
     x87/SSE/AVX floating-point compute instructions.
  3. JSON receipt raw-regex audit: 0 floating-point numeric literals in serialized JSON.
"""

import ast
import json
import re
import subprocess
from pathlib import Path

BANNED_FLOAT_MODULES = frozenset({
    "math",
    "cmath",
    "numpy",
    "scipy",
    "torch",
    "statistics",
    "decimal",
    "fractions",
})

BANNED_FLOAT_CALLS = frozenset({
    "float",
    "complex",
})

# x86-64 x87 / SSE / AVX / FMA floating-point compute mnemonics
FP_MNEMONIC_PATTERNS = (
    r"^f(add|sub|mul|div|sqrt|sin|cos|tan|atan|ld|st|com|chs|abs|rnd|scale|yl2x|2xm1|prem)",
    r"^v?(add|sub|mul|div|sqrt|rsqrt|rcp|min|max|cmp|u?comi|cvt|fmadd|fmsub|fnmadd|fnmsub|round|dp|hadd|hsub|addsub)(s|p)(s|d|h)$",
    r"^v?(cvt(si2ss|si2sd|ss2si|sd2si|ss2sd|sd2ss|ps2pd|pd2ps|dq2ps|ps2dq|pd2dq|dq2pd|t?s[sd]2si|t?p[sd]2dq))$",
)

FP_MNEMONIC_REGEX = re.compile("|".join(FP_MNEMONIC_PATTERNS))

# Raw JSON float-literal detector (outside string values)
JSON_STRING_OR_FLOAT_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|(-?(?:0|[1-9][0-9]*)(?:\.[0-9]+(?:[eE][+-]?[0-9]+)?|[eE][+-]?[0-9]+))'
)


def audit_python_ast(file_path):
    """Audit a single Python source file for strict SAVCE zero-float compliance."""
    path = Path(file_path)
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    violations = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (float, complex)):
                violations.append({
                    "line": getattr(node, "lineno", 0),
                    "kind": "float_or_complex_literal",
                    "detail": repr(node.value),
                })
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            violations.append({
                "line": getattr(node, "lineno", 0),
                "kind": "true_division_op",
                "detail": "/",
            })
        elif isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Div):
            violations.append({
                "line": getattr(node, "lineno", 0),
                "kind": "true_division_augassign",
                "detail": "/=",
            })
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in BANNED_FLOAT_MODULES:
                    violations.append({
                        "line": getattr(node, "lineno", 0),
                        "kind": "banned_float_import",
                        "detail": alias.name,
                    })
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root_mod = node.module.split(".")[0]
                if root_mod in BANNED_FLOAT_MODULES:
                    violations.append({
                        "line": getattr(node, "lineno", 0),
                        "kind": "banned_float_import_from",
                        "detail": node.module,
                    })
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BANNED_FLOAT_CALLS:
                violations.append({
                    "line": getattr(node, "lineno", 0),
                    "kind": "banned_float_call",
                    "detail": node.func.id,
                })

    return {
        "file": path.name,
        "path": str(path),
        "violation_count": len(violations),
        "violations": violations,
        "contains_float": len(violations) > 0,
        "clean": len(violations) == 0,
    }


def audit_elf_disassembly(binary_path):
    """Run objdump -d on a compiled C11 ELF binary and verify FP_COMPUTE_COUNT == 0."""
    path = Path(binary_path)
    proc = subprocess.run(
        ["objdump", "-d", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    total_instructions = 0
    avx2_int_simd_count = 0
    vpshufb_count = 0
    vpmaddwd_count = 0
    fp_hits = []

    insn_re = re.compile(r"^\s*[0-9a-f]+:\s+(?:[0-9a-f]{2}\s+)+\s*([a-z][a-z0-9]*)")
    avx2_int_re = re.compile(
        r"^vp(add|sub|mul|madd|sll|srl|sra|and|or|xor|shuf|mov|pack|unpck|abs|sign|min|max|cmp|align|blend|perm|broadcast)"
    )

    for line in proc.stdout.splitlines():
        m = insn_re.match(line)
        if not m:
            continue
        mnemonic = m.group(1)
        total_instructions += 1
        if avx2_int_re.match(mnemonic):
            avx2_int_simd_count += 1
        if mnemonic == "vpshufb":
            vpshufb_count += 1
        if mnemonic == "vpmaddwd":
            vpmaddwd_count += 1
        if FP_MNEMONIC_REGEX.match(mnemonic):
            fp_hits.append(line.strip())

    return {
        "binary": path.name,
        "total_instructions": total_instructions,
        "avx2_int_simd_instructions": avx2_int_simd_count,
        "vpshufb_count": vpshufb_count,
        "vpmaddwd_count": vpmaddwd_count,
        "fp_compute_count": len(fp_hits),
        "fp_hits_sample": fp_hits[:10],
        "contains_float": len(fp_hits) > 0,
        "savce_zero_float_certified": len(fp_hits) == 0,
    }


def audit_json_no_floats(json_text):
    """Verify a JSON string contains zero float tokens (AST + raw regex check)."""
    float_tokens = []
    for m in JSON_STRING_OR_FLOAT_RE.finditer(json_text):
        tok = m.group(1)
        if tok is not None:
            float_tokens.append(tok)

    parsed = json.loads(json_text)
    obj_floats = []

    def _walk(val, path_str):
        if isinstance(val, float):
            obj_floats.append(path_str)
        elif isinstance(val, dict):
            for k, v in val.items():
                _walk(v, path_str + "." + str(k))
        elif isinstance(val, list):
            for idx, v in enumerate(val):
                _walk(v, path_str + "[" + str(idx) + "]")

    _walk(parsed, "$")
    return {
        "raw_regex_float_tokens": len(float_tokens),
        "parsed_object_floats": len(obj_floats),
        "contains_float": (len(float_tokens) > 0) or (len(obj_floats) > 0),
        "clean": (len(float_tokens) == 0) and (len(obj_floats) == 0),
    }


if __name__ == "__main__":
    import sys
    for arg in sys.argv[1:]:
        p = Path(arg)
        if p.suffix == ".py":
            print(json.dumps(audit_python_ast(p), indent=2))
        elif p.suffix == ".json":
            print(json.dumps(audit_json_no_floats(p.read_text(encoding="utf-8")), indent=2))
        else:
            print(json.dumps(audit_elf_disassembly(p), indent=2))
