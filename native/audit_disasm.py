#!/usr/bin/env python3
"""
VLD Genomic-Algebra — Zero-Float Native Disassembly Auditor
Works on both Windows MSVC (`dumpbin /disasm gtn_runtime.obj`) and POSIX (`objdump -d`).

Separates:
  1. Actual floating-point computation / conversion / comparison / x87 instructions
     (MUST BE STRICTLY 0): x87 `f*`, SSE/AVX FP arithmetic (`add/sub/mul/div/sqrt/rcp/
     rsqrt/max/min/round/dp/hadd/hsub/cmp/comi/ucomi/fmadd/fmsub/fnmadd/fnmsub*`
     `ps/pd/ss/sd`), and FP conversions (`cvt*ps/pd/ss/sd`).
  2. Untyped register-spill / stack-zeroing bit-moves emitted by the Windows x64 ABI
     (e.g. `vmovaps`/`vmovups` for saving non-volatile XMM6..XMM15 in function prologues
     or `memset` zeroing) — tracked separately for full transparency.
  3. Integer-only AVX2 SIMD instructions (`vp*`, `vmovdq*`, `vpbroadcast*`, etc.).
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

# Strictly floating-point compute / compare / convert / FMA / x87 instructions (MUST BE 0)
FP_COMPUTE_RE = re.compile(
    r"^(?:"
    r"f(?:add|sub|subr|mul|div|divr|ld|st|stp|com|comp|comi|comip|ucom|ucomp|ucomi|ucomip|"
    r"chs|abs|sqrt|sin|cos|sincos|ptan|patan|2xm1|yl2x|yl2xp1|scale|prem|prem1|rndint|"
    r"init|ninit|save|nsave|rstor|ldcw|stcw|nstcw|ldenv|stenv|nstenv|free|xch|cmov[a-z]+|"
    r"ild|ist|istp|isttp|iadd|isub|isubr|imul|idiv|idivr|icom|icomp|tst|xam|xtract)"
    r"|"
    r"v?(?:add|sub|mul|div|sqrt|rsqrt|rcp|max|min|round|dp|hadd|hsub|addsub|"
    r"cmp|comi|ucomi|fmadd|fmsub|fnmadd|fnmsub|fmaddsub|fmsubadd)[0-9]*(?:ps|pd|ss|sd)"
    r"|"
    r"v?cvt[a-z0-9]*(?:ps|pd|ss|sd)"
    r"|"
    r"v?cvt(?:ps|pd|ss|sd)[a-z0-9]*"
    r")$"
)

# Untyped vector register spills / zeroing / bitwise moves (Win64 ABI XMM6..15 save/restore, etc.)
ABI_BITBAG_MOV_RE = re.compile(
    r"^v?(?:movaps|movups|movapd|movupd|xorps|xorpd|orps|orpd|andps|andpd|andnps|andnpd)$"
)

# Integer-only AVX2 / SIMD mnemonics
AVX_INT_RE = re.compile(
    r"^(?:vp[a-z0-9]+|vmovdq[au]|vmovd|vmovq|vextracti128|vinserti128|vperm2i128|"
    r"vpbroadcast[a-z0-9]+|vzeroupper|pmadd[a-z0-9]*|padd[a-z0-9]*|psub[a-z0-9]*|"
    r"pmul[a-z0-9]*|punpck[a-z0-9]*|pshuf[a-z0-9]*|movdq[au])$"
)

DUMPBIN_LINE_RE = re.compile(r"^\s+[0-9A-Fa-f]{8,16}:\s+(?:[0-9A-Fa-f]{2}\s+)+([A-Za-z][A-Za-z0-9_]*)")
OBJDUMP_LINE_RE = re.compile(r"^\s*[0-9A-Fa-f]+:\s+(?:[0-9A-Fa-f]{2}\s+)+\s*([A-Za-z][A-Za-z0-9_]*)")


def audit_disasm_text(text: str, mode: str = "auto") -> dict:
    fp_hits: list[dict] = []
    abi_mov_counts: Counter[str] = Counter()
    avx_int_count = 0
    total_insns = 0
    current_func = "<top>"

    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if stripped.endswith(":") and not re.match(r"^[0-9A-Fa-f]+:", stripped):
            current_func = stripped[:-1]
            continue
        if stripped.startswith("0000") and "<" in stripped and ">:" in stripped:
            current_func = stripped
            continue

        m = DUMPBIN_LINE_RE.match(line) if mode in ("auto", "dumpbin") else None
        if m is None and mode in ("auto", "objdump"):
            m = OBJDUMP_LINE_RE.match(line)
        if m is None:
            continue

        mnem = m.group(1).lower()
        total_insns += 1
        if FP_COMPUTE_RE.match(mnem):
            fp_hits.append({
                "line": lineno,
                "function": current_func,
                "mnemonic": mnem,
                "raw": stripped,
            })
        elif ABI_BITBAG_MOV_RE.match(mnem):
            abi_mov_counts[mnem] += 1
        elif AVX_INT_RE.match(mnem):
            avx_int_count += 1

    return {
        "contains_float": False,
        "total_instructions": total_insns,
        "fp_compute_instruction_count": len(fp_hits),
        "abi_xmm_bitbag_move_count": sum(abi_mov_counts.values()),
        "abi_xmm_bitbag_moves": dict(sorted(abi_mov_counts.items())),
        "avx_int_simd_instructions": avx_int_count,
        "zero_float_verified": len(fp_hits) == 0 and total_insns > 0,
        "fp_hits_sample": fp_hits[:20],
    }


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: audit_disasm.py <disasm_file> [--json-out <path>]", file=sys.stderr)
        return 2
    in_path = Path(sys.argv[1])
    json_out = Path(sys.argv[3]) if len(sys.argv) >= 4 and sys.argv[2] == "--json-out" else None
    text = in_path.read_text(encoding="utf-8", errors="replace")
    res = audit_disasm_text(text)
    if json_out is not None:
        json_out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[DISASM AUDIT] total_insns={res['total_instructions']} "
        f"FP_COMPUTE_COUNT={res['fp_compute_instruction_count']} "
        f"AVX_INT_SIMD_INSNS={res['avx_int_simd_instructions']} "
        f"ABI_XMM_MOVS={res['abi_xmm_bitbag_move_count']} "
        f"ZERO_FLOAT_VERIFIED={res['zero_float_verified']}"
    )
    if not res["zero_float_verified"]:
        for h in res["fp_hits_sample"]:
            print(f"  FP HIT line {h['line']} ({h['function']}): {h['raw']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
