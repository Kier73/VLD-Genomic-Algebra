"""Command-line interface (`vld-ga`) for VLD Genomic-Algebra."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .compiler import VALID_PROFILES, VALID_SCOPES, compile_safetensors_to_gtn
from .luts import generate_luts_json
from .ribosome import GtnRibosome, bench_gtn, tamper_test_gtn, verify_gtn


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vld-ga",
        description="VLD Genomic-Algebra: Safetensors -> GTN1 Compiler & Zero-Float EG2 Ribosome",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # compile
    p_comp = sub.add_parser("compile", help="Compile .safetensors to GenomicTensor v1.0 (.gtn)")
    p_comp.add_argument("input_safetensors", type=Path)
    p_comp.add_argument("output_gtn", type=Path)
    p_comp.add_argument("--profile", choices=VALID_PROFILES, default="hybrid_v1")
    p_comp.add_argument("--scope", choices=VALID_SCOPES, default="all")
    p_comp.add_argument("--export-acgt", action="store_true")
    p_comp.add_argument("--receipt", type=Path, default=None)
    p_comp.add_argument("--chunk-rows", type=int, default=1024)

    # inspect
    p_insp = sub.add_parser("inspect", help="Inspect GTN1 container manifest")
    p_insp.add_argument("gtn_path", type=Path)

    # verify
    p_ver = sub.add_parser("verify", help="Verify GTN1 cryptographic & algebraic seals")
    p_ver.add_argument("gtn_path", type=Path)
    p_ver.add_argument("--fast", action="store_true", help="Verify Master SHA-256 only")

    # tamper-test
    p_tam = sub.add_parser("tamper-test", help="Run non-destructive 1-bit tamper test")
    p_tam.add_argument("gtn_path", type=Path)
    p_tam.add_argument("--max-loci", type=int, default=32)

    # bench
    p_bnc = sub.add_parser("bench", help="Run zero-float parity matvec benchmark")
    p_bnc.add_argument("gtn_path", type=Path)
    p_bnc.add_argument("--max-loci", type=int, default=0)

    # infer
    p_inf = sub.add_parser("infer", help="Run zero-float 24L EmbeddingGemma-2 text inference")
    p_inf.add_argument("gtn_path", type=Path)
    p_inf.add_argument("token_ids_json", help="JSON list of token IDs or path to JSON file")

    # gen-luts
    p_lut = sub.add_parser("gen-luts", help="Regenerate pinned zero-float integer LUTs")
    p_lut.add_argument("--out", type=Path, default=None)

    args = parser.parse_args(argv)

    if args.cmd == "compile":
        rec = compile_safetensors_to_gtn(
            input_path=args.input_safetensors,
            output_path=args.output_gtn,
            profile=args.profile,
            scope=args.scope,
            export_acgt=args.export_acgt,
            receipt_path=args.receipt,
            chunk_rows=args.chunk_rows,
        )
        print(json.dumps(rec, indent=2, sort_keys=True))
        return 0

    if args.cmd == "inspect":
        res = verify_gtn(args.gtn_path, check_loci=False)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["passed"] else 1

    if args.cmd == "verify":
        res = verify_gtn(args.gtn_path, check_loci=not args.fast)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["passed"] else 1

    if args.cmd == "tamper-test":
        res = tamper_test_gtn(args.gtn_path, max_loci=args.max_loci)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["passed"] else 1

    if args.cmd == "bench":
        res = bench_gtn(args.gtn_path, max_loci=args.max_loci)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    if args.cmd == "infer":
        p_tok = Path(args.token_ids_json)
        if p_tok.exists():
            toks = json.loads(p_tok.read_text(encoding="utf-8"))
        else:
            toks = json.loads(args.token_ids_json)
        with GtnRibosome(args.gtn_path) as rib:
            out = rib.infer_tokens(toks)
        summary = {
            "contains_float": False,
            "elapsed_ms": out["elapsed_ms"],
            "embedding_768_q16_head8": [int(v) for v in out["embedding_768_q16"][:8]],
            "embedding_768_sha256": out["embedding_768_sha256"],
            "seq_len": out["seq_len"],
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    if args.cmd == "gen-luts":
        d = generate_luts_json(args.out)
        print(json.dumps({"lut_sha256": d["lut_sha256"], "contains_float": False}, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
