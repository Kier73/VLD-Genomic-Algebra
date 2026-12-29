"""Command-line interface (`vld-ga`) for VLD Genomic-Algebra."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .compiler import VALID_PROFILES, VALID_SCOPES, compile_safetensors_to_gtn
from .experiment_a import run_experiment_a
from .luts import generate_luts_json
from .ribosome import GtnRibosome, bench_gtn, tamper_test_gtn, verify_gtn
from .trimodal_tier2 import (
    infer_audio_12l_from_gtn,
    infer_vision_16l_from_gtn,
    train_native_tier2_genomic_q16,
)
from .vld_audio_ribosome import fuse_trimodal_768_q16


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

    # infer-vision (B1: 16L Vision tower backed by real .gtn weights)
    p_vis = sub.add_parser("infer-vision", help="Run zero-float 16L Vision inference from .gtn weights")
    p_vis.add_argument("gtn_path", type=Path)
    p_vis.add_argument("--grid-h", type=int, default=4)
    p_vis.add_argument("--grid-w", type=int, default=4)

    # infer-audio (B1: 12L Audio Conformer backed by real .gtn weights)
    p_aud = sub.add_parser("infer-audio", help="Run zero-float 12L Audio Conformer inference from .gtn weights")
    p_aud.add_argument("gtn_path", type=Path)
    p_aud.add_argument("--frames", type=int, default=8)

    # infer-trimodal (B1: Unified Text 24L + Vision 16L + Audio 12L fusion)
    p_tri = sub.add_parser("infer-trimodal", help="Run unified Text(24L)+Vision(16L)+Audio(12L) inference")
    p_tri.add_argument("gtn_path", type=Path)
    p_tri.add_argument("token_ids_json", help="JSON list of token IDs or path to JSON file")

    # train-tier2 (B1: Native Tier-2 procedural genomic trainer >112k tokens)
    p_t2 = sub.add_parser("train-tier2", help="Run zero-float Native Tier-2 genomic training (>112k tokens)")
    p_t2.add_argument("--corpus-tokens", type=int, default=131072)
    p_t2.add_argument("--epochs", type=int, default=6)

    # gen-luts
    p_lut = sub.add_parser("gen-luts", help="Regenerate pinned zero-float integer LUTs")
    p_lut.add_argument("--out", type=Path, default=None)

    # experiment-a
    p_expa = sub.add_parser(
        "experiment-a",
        help="Run Experiment A: Model Without Downloading (HTTP-206 -> GTN -> Zero-Float)",
    )
    p_expa.add_argument("--real-gtn", type=Path, default=None)
    p_expa.add_argument("--no-real-gtn", action="store_true")
    p_expa.add_argument("--receipt", type=Path, default=None)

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

    if args.cmd == "infer-vision":
        res = infer_vision_16l_from_gtn(args.gtn_path, grid_h=args.grid_h, grid_w=args.grid_w)
        summary = {k: v for k, v in res.items() if k != "embedding_768_q16"}
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    if args.cmd == "infer-audio":
        res = infer_audio_12l_from_gtn(args.gtn_path, num_frames=args.frames)
        summary = {k: v for k, v in res.items() if k != "embedding_768_q16"}
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    if args.cmd == "infer-trimodal":
        p_tok = Path(args.token_ids_json)
        toks = json.loads(p_tok.read_text(encoding="utf-8")) if p_tok.exists() else json.loads(args.token_ids_json)
        with GtnRibosome(args.gtn_path) as rib:
            txt_out = rib.infer_tokens(toks)
        vis_out = infer_vision_16l_from_gtn(args.gtn_path)
        aud_out = infer_audio_12l_from_gtn(args.gtn_path)
        fused = fuse_trimodal_768_q16(
            [int(v) for v in txt_out["embedding_768_q16"]],
            vis_out["embedding_768_q16"],
            aud_out["embedding_768_q16"],
        )
        summary = {
            "audio_layers_loaded": aud_out["real_weight_layers_loaded"],
            "audio_sha256": aud_out["embedding_768_sha256"],
            "contains_float": False,
            "fused_mrl_sha256": fused["mrl_sha256"],
            "fused_raw_sha256": fused["raw_sha256"],
            "text_sha256": txt_out["embedding_768_sha256"],
            "vision_layers_loaded": vis_out["real_weight_layers_loaded"],
            "vision_sha256": vis_out["embedding_768_sha256"],
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    if args.cmd == "train-tier2":
        res = train_native_tier2_genomic_q16(corpus_tokens=args.corpus_tokens, epochs=args.epochs)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["passed_b1_threshold"] else 1

    if args.cmd == "gen-luts":
        d = generate_luts_json(args.out)
        print(json.dumps({"lut_sha256": d["lut_sha256"], "contains_float": False}, indent=2))
        return 0

    if args.cmd == "experiment-a":
        rec = run_experiment_a(
            real_gtn_path=args.real_gtn,
            include_real_gtn_track=not args.no_real_gtn,
            receipt_path=args.receipt,
        )
        print(json.dumps(rec, indent=2, sort_keys=True, allow_nan=False))
        return 0 if rec["passed"] else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
