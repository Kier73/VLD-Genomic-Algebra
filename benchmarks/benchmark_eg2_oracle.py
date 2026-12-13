#!/usr/bin/env python3
"""
End-to-End Real EmbeddingGemma-2 Fidelity Benchmark:
Compares compiled GenomicTensor v1.0 (.gtn) profiles (`q8_high`, `q4_all`, `hybrid_v1`)
executed on the ZERO-FLOAT pure-integer `GtnRibosome` against the live PyTorch /
HuggingFace `transformers` (`EmbeddingGemma2Model`) BF16/FP32 oracle on real
tokenized queries, documents, and hard-negative retrieval pairs.

Outputs a canonical zero-float JSON receipt (`contains_float: false`, `*_ppm`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.stats import pearsonr, spearmanr

from vld_genomic_algebra.ribosome import GtnRibosome

# Real diverse retrieval & semantic similarity benchmark corpus (12 query-doc pairs)
BENCHMARK_PAIRS = [
    (
        "task: search result | query: How does the Fast Walsh-Hadamard Transform eliminate multiplications?",
        "title: none | text: The Fast Walsh-Hadamard Transform decomposes an orthogonal projection into butterfly additions and subtractions using only plus and minus signs with zero hardware multipliers.",
    ),
    (
        "task: search result | query: What is grouped query attention in EmbeddingGemma 2?",
        "title: none | text: EmbeddingGemma 2 alternates five sliding-window attention layers with one global full-attention layer using four query heads and one or two key-value heads.",
    ),
    (
        "task: search result | query: Explain Matryoshka Representation Learning prefix truncation",
        "title: none | text: Matryoshka Representation Learning trains embeddings so leading prefixes of 128, 256, 512, and 768 dimensions preserve semantic retrieval quality after L2 normalization.",
    ),
    (
        "task: search result | query: How does 5-adic valuation detect memory tampering?",
        "title: none | text: Evaluating byte streams under a 5-adic polynomial modulus detects single-bit and trit perturbations that can evade standard modulo-2 parity checks.",
    ),
    (
        "task: search result | query: Why do oceanic hydrothermal vents support chemosynthetic ecosystems?",
        "title: none | text: Deep-sea hydrothermal vents release hydrogen sulfide and minerals that specialized bacteria oxidize to synthesize organic nutrients without sunlight.",
    ),
    (
        "task: search result | query: What causes superconductivity below critical temperature?",
        "title: none | text: Below a material critical temperature, electrons pair into Cooper pairs mediated by lattice phonons, allowing zero-resistance electrical current flow.",
    ),
    (
        "task: search result | query: How does sourdough fermentation leaven bread dough?",
        "title: none | text: Wild yeasts and lactic acid bacteria ferment flour sugars into carbon dioxide gas and organic acids, creating lift and tangy flavor in sourdough bread.",
    ),
    (
        "task: search result | query: Describe how CRISPR-Cas9 targets specific DNA sequences",
        "title: none | text: A guide RNA directs the Cas9 endonuclease to a complementary genomic locus adjacent to a PAM motif, inducing a site-specific double-strand break.",
    ),
    (
        "task: search result | query: What is the role of the binary icosahedral group in non-Abelian holonomy?",
        "title: none | text: The 120-element binary icosahedral group 2I is perfect and non-Abelian, ensuring that transposed or reordered state transitions yield distinct group commutators.",
    ),
    (
        "task: search result | query: How do Byzantine fault tolerant consensus protocols handle faulty replicas?",
        "title: none | text: Byzantine fault tolerant protocols detect conflicting messages across quorums so honest nodes isolate corrupted replicas without halting global agreement.",
    ),
    (
        "task: search result | query: What distinguishes elliptic curve cryptography from RSA?",
        "title: none | text: Elliptic curve cryptography achieves equivalent security to RSA using much smaller key sizes based on the hardness of the elliptic curve discrete logarithm problem.",
    ),
    (
        "task: search result | query: How does atmospheric Rayleigh scattering make the daytime sky appear blue?",
        "title: none | text: Air molecules scatter shorter blue wavelengths of sunlight much more strongly than longer red wavelengths because scattering intensity scales inversely with the fourth power of wavelength.",
    ),
]


def run_pytorch_oracle(model_dir: Path, texts: List[str]) -> Dict[str, Any]:
    import torch
    from transformers import AutoModel, AutoTokenizer

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModel.from_pretrained(str(model_dir), dtype=torch.float32)
    model.eval()

    tokenized: List[List[int]] = []
    oracle_embs: Dict[int, List[np.ndarray]] = {m: [] for m in (128, 256, 512, 768)}

    with torch.no_grad():
        for txt in texts:
            enc = tokenizer(txt, return_tensors="pt", add_special_tokens=True)
            ids = enc["input_ids"][0].tolist()
            tokenized.append(ids)
            out = model.language_model(input_ids=enc["input_ids"])
            # 1_Pooling: mean over sequence, 2_Normalize: L2 normalize per MRL prefix
            mean_vec = out.last_hidden_state[0].mean(dim=0).cpu().numpy().astype(np.float64)
            for m in (128, 256, 512, 768):
                sub = mean_vec[:m]
                sub = sub / max(float(np.linalg.norm(sub)), 1e-12)
                oracle_embs[m].append(sub)

    elapsed_ms = int(round((time.perf_counter() - t0) * 1000.0))
    return {
        "tokenized": tokenized,
        "embs": {m: np.stack(v, axis=0) for m, v in oracle_embs.items()},
        "elapsed_ms": elapsed_ms,
    }


def eval_retrieval(q_embs: np.ndarray, d_embs: np.ndarray) -> Dict[str, int]:
    sims = q_embs @ d_embs.T  # [N, N]
    n = sims.shape[0]
    r1 = 0
    mrr_sum = 0.0
    for i in range(n):
        order = np.argsort(-sims[i])
        rank = int(np.where(order == i)[0][0]) + 1
        if rank == 1:
            r1 += 1
        mrr_sum += 1.0 / rank
    return {
        "recall_at_1_ppm": int(round((r1 / n) * 1_000_000)),
        "mrr_ppm": int(round((mrr_sum / n) * 1_000_000)),
        "top1_hits": r1,
        "queries": n,
    }


def evaluate_gtn_profile(
    gtn_path: Path,
    tokenized: List[List[int]],
    oracle_embs: Dict[int, np.ndarray],
    n_pairs: int,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    gtn_embs: Dict[int, List[np.ndarray]] = {m: [] for m in (128, 256, 512, 768)}
    per_text_sha: List[str] = []

    with GtnRibosome(gtn_path, verify=False) as rib:
        profile = rib.manifest.get("profile", "")
        scope = rib.manifest.get("scope", "")
        for ids in tokenized:
            res = rib.infer_tokens(ids)
            per_text_sha.append(res["embedding_768_sha256"])
            for m in (128, 256, 512, 768):
                vec = res["mrl_embeddings_q16"][m].astype(np.float64) / 65536.0
                gtn_embs[m].append(vec)

    elapsed_ms = int(round((time.perf_counter() - t0) * 1000.0))
    mrl_metrics: Dict[str, Any] = {}
    for m in (128, 256, 512, 768):
        g_mat = np.stack(gtn_embs[m], axis=0)
        o_mat = oracle_embs[m]
        # Direct embedding cosine similarity vs FP32 oracle
        cos_vals = np.sum(g_mat * o_mat, axis=1) / (
            np.linalg.norm(g_mat, axis=1) * np.linalg.norm(o_mat, axis=1) + 1e-12
        )
        # Pairwise similarity matrix correlation (queries x docs)
        g_q, g_d = g_mat[:n_pairs], g_mat[n_pairs:]
        o_q, o_d = o_mat[:n_pairs], o_mat[n_pairs:]
        g_sim = (g_q @ g_d.T).reshape(-1)
        o_sim = (o_q @ o_d.T).reshape(-1)
        sp_rho = float(spearmanr(g_sim, o_sim).statistic)
        pe_r = float(pearsonr(g_sim, o_sim).statistic)

        mrl_metrics[f"dim_{m}"] = {
            "mean_cosine_vs_oracle_ppm": int(round(float(np.mean(cos_vals)) * 1_000_000)),
            "min_cosine_vs_oracle_ppm": int(round(float(np.min(cos_vals)) * 1_000_000)),
            "max_cosine_vs_oracle_ppm": int(round(float(np.max(cos_vals)) * 1_000_000)),
            "pairwise_spearman_ppm": int(round(sp_rho * 1_000_000)),
            "pairwise_pearson_ppm": int(round(pe_r * 1_000_000)),
            "retrieval": eval_retrieval(g_q, g_d),
        }

    return {
        "file": gtn_path.name,
        "file_bytes": int(gtn_path.stat().st_size),
        "profile": profile,
        "scope": scope,
        "elapsed_ms": elapsed_ms,
        "all_embeddings_sha256": hashlib.sha256("".join(per_text_sha).encode("ascii")).hexdigest(),
        "sample_0_sha256": per_text_sha[0],
        "mrl_metrics": mrl_metrics,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--gtn", type=Path, nargs="+", required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--tokens-out", type=Path, default=None)
    args = parser.parse_args()

    queries = [p[0] for p in BENCHMARK_PAIRS]
    docs = [p[1] for p in BENCHMARK_PAIRS]
    texts = queries + docs
    n_pairs = len(BENCHMARK_PAIRS)

    print(f"[ORACLE] Running PyTorch FP32 EmbeddingGemma2Model on {len(texts)} texts...")
    oracle = run_pytorch_oracle(args.model_dir, texts)
    print(f"[ORACLE] Done in {oracle['elapsed_ms']} ms.")

    if args.tokens_out is not None:
        args.tokens_out.parent.mkdir(parents=True, exist_ok=True)
        args.tokens_out.write_text(
            json.dumps(
                {
                    "contains_float": False,
                    "sample_0_tokens": oracle["tokenized"][0],
                    "all_tokenized": oracle["tokenized"],
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

    oracle_mrl = {}
    for m in (128, 256, 512, 768):
        om = oracle["embs"][m]
        oracle_mrl[f"dim_{m}"] = {"retrieval": eval_retrieval(om[:n_pairs], om[n_pairs:])}

    profiles_report: Dict[str, Any] = {}
    for gp in args.gtn:
        print(f"[GTN] Evaluating {gp.name} ...")
        res = evaluate_gtn_profile(gp, oracle["tokenized"], oracle["embs"], n_pairs)
        profiles_report[gp.stem] = res
        m768 = res["mrl_metrics"]["dim_768"]
        print(
            f"      {gp.name}: cos768={m768['mean_cosine_vs_oracle_ppm']/1e6:.6f} "
            f"(min={m768['min_cosine_vs_oracle_ppm']/1e6:.6f}), "
            f"spearman={m768['pairwise_spearman_ppm']/1e6:.6f}, "
            f"R@1={m768['retrieval']['top1_hits']}/{m768['retrieval']['queries']}, "
            f"sha0={res['sample_0_sha256'][:16]}..., {res['elapsed_ms']} ms"
        )

    receipt = {
        "schema": "vld.genomic_algebra.eg2_real_oracle_fidelity_receipt/1.0",
        "contains_float": False,
        "corpus_pairs": n_pairs,
        "total_texts": len(texts),
        "sample_0_token_ids": oracle["tokenized"][0],
        "oracle_fp32": {
            "elapsed_ms": oracle["elapsed_ms"],
            "mrl_metrics": oracle_mrl,
        },
        "gtn_profiles": profiles_report,
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[DONE] Saved canonical zero-float fidelity receipt to {args.receipt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
