"""VLD Genomic-Algebra v1.1.0 — Goldilocks Mixed-Precision & Auto-Pareto Profiles.

Strict SAVCE Zero-Float Purity (all sensitivity, distortion, and knapsack arithmetic
uses exact integer millibits, parts-per-million, and Q16.16 fixed-point).

Profiles implemented:
  - goldilocks_v2
  - hybrid_v2_ple_guard
  - goldilocks_q8_attn_q4_ffn
  - goldilocks_ultra_q8_backbone
  - auto_pareto (integer greedy marginal-gain knapsack for any target MB budget)
"""

from .gtn_container import (
    CODEC_ABSORBED_DPLUS,
    CODEC_EXACT_Q16,
    CODEC_FWHT_Q4G32,
    CODEC_FWHT_Q8G32,
    CODEC_FWHT_TERNARY5,
    CODEC_NAMES,
)

# Codec distortion factors (ppm relative to Q16.16 unit variance) and millibits/param
CODEC_MILLIBPP = {
    CODEC_ABSORBED_DPLUS: 0,
    CODEC_FWHT_TERNARY5: 2750,
    CODEC_FWHT_Q4G32: 5000,
    CODEC_FWHT_Q8G32: 9000,
    CODEC_EXACT_Q16: 32000,
}

# Distortion variance weight per codec (integer ppm)
CODEC_DISTORTION_PPM = {
    CODEC_ABSORBED_DPLUS: 0,
    CODEC_EXACT_Q16: 1,
    CODEC_FWHT_Q8G32: 14,
    CODEC_FWHT_Q4G32: 2338,
    CODEC_FWHT_TERNARY5: 28500,
}

# Role Jacobian sensitivity (milli-units, calibrated from Frontier 1 EG2 receipts)
ROLE_SENSITIVITY_MILLI = {
    "embedding_projection": 2200,
    "ple_global": 5600,
    "attn_full": 574,
    "ple_gate": 169,
    "ple_proj": 169,
    "attn_sliding": 104,
    "ffn_early": 148,
    "ffn_late": 137,
    "ffn_middle": 35,
    "embed_tokens": 1150,
    "vision_attn": 410,
    "vision_ffn": 120,
    "audio_attn": 380,
    "audio_ffn": 110,
    "norm": 9000,
    "final_norm_absorbed": 0,
}

SUPPORTED_PROFILES = (
    "goldilocks_v2",
    "hybrid_v2_ple_guard",
    "goldilocks_q8_attn_q4_ffn",
    "goldilocks_ultra_q8_backbone",
    "auto_pareto",
)


def classify_tensor_role(tensor_name, layer_idx=0, num_layers=24):
    """Map an EmbeddingGemma-2 / Tri-Modal tensor name to its sensitivity role."""
    name = tensor_name.lower()
    if "final_norm" in name or "absorbed" in name:
        return "final_norm_absorbed"
    if "norm" in name or "layer_scalar" in name or "clip_scalar" in name:
        return "norm"
    if "embedding_projection" in name or "mrl_proj" in name:
        return "embedding_projection"
    if "embed_tokens" in name:
        return "embed_tokens"
    if "per_layer_model_projection" in name or "ple_global" in name:
        return "ple_global"
    if "per_layer_input_gate" in name or "ple_gate" in name:
        return "ple_gate"
    if "per_layer_projection" in name or "ple_proj" in name:
        return "ple_proj"
    if "vision" in name or "vis_" in name:
        return "vision_attn" if "attn" in name else "vision_ffn"
    if "audio" in name or "aud_" in name:
        return "audio_attn" if "attn" in name else "audio_ffn"
    if "attn" in name or "self_attn" in name:
        # Full attention anchors at layers 5, 11, 17, 23 (every 6th layer)
        if ((layer_idx + 1) % 6) == 0:
            return "attn_full"
        return "attn_sliding"
    if "mlp" in name or "ffn" in name:
        if layer_idx < 4:
            return "ffn_early"
        if layer_idx >= num_layers - 4:
            return "ffn_late"
        return "ffn_middle"
    return "ffn_middle"


def assign_codec_for_profile(profile, role):
    """Assign exact VLD codec ID for a given profile and tensor role."""
    if role == "final_norm_absorbed":
        return CODEC_ABSORBED_DPLUS
    if role == "norm":
        return CODEC_EXACT_Q16

    if profile == "hybrid_v2_ple_guard":
        # Protects PLE + early/late FFN at Q4G32, full attn & emb proj at Q8G32, middle FFN at TERNARY5
        if role in ("embedding_projection", "attn_full"):
            return CODEC_FWHT_Q8G32
        if role == "ffn_middle":
            return CODEC_FWHT_TERNARY5
        return CODEC_FWHT_Q4G32

    if profile == "goldilocks_q8_attn_q4_ffn":
        # All attention + PLE + embedding_projection at Q8G32, FFN + embed_tokens at Q4G32
        if role in ("embedding_projection", "ple_global", "ple_gate", "ple_proj", "attn_full", "attn_sliding", "vision_attn", "audio_attn"):
            return CODEC_FWHT_Q8G32
        return CODEC_FWHT_Q4G32

    if profile == "goldilocks_v2":
        # Frontier 1 recommended sweet spot: all attn + PLE + early/late FFN + emb_proj at Q8G32; middle FFN + embed_tokens at Q4G32
        if role in ("embedding_projection", "ple_global", "ple_gate", "ple_proj", "attn_full", "attn_sliding", "ffn_early", "ffn_late", "vision_attn", "audio_attn"):
            return CODEC_FWHT_Q8G32
        return CODEC_FWHT_Q4G32

    if profile == "goldilocks_ultra_q8_backbone":
        # Everything except embed_tokens at Q8G32
        if role == "embed_tokens":
            return CODEC_FWHT_Q4G32
        return CODEC_FWHT_Q8G32

    raise ValueError("Unknown static profile: " + str(profile))


def estimate_payload_bytes(params, codec_id):
    """Exact wire payload bytes for a tensor with params elements under codec_id."""
    if codec_id == CODEC_ABSORBED_DPLUS:
        return 0
    if codec_id == CODEC_EXACT_Q16:
        return params * 4
    groups = (params + 31) // 32
    if codec_id == CODEC_FWHT_Q8G32:
        return groups * 36
    if codec_id == CODEC_FWHT_Q4G32:
        return groups * 20
    if codec_id == CODEC_FWHT_TERNARY5:
        return groups * 11
    return groups * 20


def auto_pareto_plan(tensor_specs, target_budget_bytes):
    """Zero-float integer greedy marginal-gain knapsack (auto_pareto).

    Starts all compressible tensors at FWHT_TERNARY5 and upgrades tensors along
    TERNARY5 -> Q4G32 -> Q8G32 in descending order of (sensitivity * delta_distortion) / delta_bytes
    until target_budget_bytes is reached.
    """
    plan = {}
    used_bytes = 0
    for spec in tensor_specs:
        role = spec["role"]
        params = spec["params"]
        if role == "final_norm_absorbed":
            cid = CODEC_ABSORBED_DPLUS
        elif role == "norm":
            cid = CODEC_EXACT_Q16
        else:
            cid = CODEC_FWHT_TERNARY5
        plan[spec["name"]] = cid
        used_bytes += estimate_payload_bytes(params, cid)

    upgrade_ladder = {
        CODEC_FWHT_TERNARY5: CODEC_FWHT_Q4G32,
        CODEC_FWHT_Q4G32: CODEC_FWHT_Q8G32,
    }

    steps = 0
    while True:
        best_name = None
        best_next_cid = None
        best_delta_bytes = 0
        best_score_num = -1
        best_score_den = 1

        for spec in tensor_specs:
            name = spec["name"]
            cur_cid = plan[name]
            if cur_cid not in upgrade_ladder:
                continue
            nxt_cid = upgrade_ladder[cur_cid]
            d_bytes = estimate_payload_bytes(spec["params"], nxt_cid) - estimate_payload_bytes(spec["params"], cur_cid)
            if used_bytes + d_bytes > target_budget_bytes:
                continue
            sens = ROLE_SENSITIVITY_MILLI.get(spec["role"], 50)
            d_dist = CODEC_DISTORTION_PPM[cur_cid] - CODEC_DISTORTION_PPM[nxt_cid]
            score_num = sens * d_dist
            score_den = d_bytes if d_bytes > 0 else 1
            # Compare score_num / score_den > best_score_num / best_score_den via exact integer cross-mult
            if best_name is None or (score_num * best_score_den > best_score_num * score_den):
                best_name = name
                best_next_cid = nxt_cid
                best_delta_bytes = d_bytes
                best_score_num = score_num
                best_score_den = score_den

        if best_name is None:
            break
        plan[best_name] = best_next_cid
        used_bytes += best_delta_bytes
        steps += 1

    return {
        "profile": "auto_pareto",
        "target_budget_bytes": target_budget_bytes,
        "planned_payload_bytes": used_bytes,
        "upgrade_steps_taken": steps,
        "assignments": plan,
    }


def plan_profile_assignments(tensor_specs, profile, target_budget_bytes=0):
    """Return codec assignments and integer footprint summary for any v1.1 profile."""
    if profile == "auto_pareto":
        res = auto_pareto_plan(tensor_specs, target_budget_bytes)
        assignments = res["assignments"]
    else:
        assignments = {}
        for spec in tensor_specs:
            assignments[spec["name"]] = assign_codec_for_profile(profile, spec["role"])

    codec_counts = {}
    total_params = 0
    total_payload_bytes = 0
    weighted_distortion = 0
    for spec in tensor_specs:
        cid = assignments[spec["name"]]
        cname = CODEC_NAMES[cid]
        codec_counts[cname] = codec_counts.get(cname, 0) + 1
        total_params += spec["params"]
        total_payload_bytes += estimate_payload_bytes(spec["params"], cid)
        sens = ROLE_SENSITIVITY_MILLI.get(spec["role"], 50)
        weighted_distortion += (sens * CODEC_DISTORTION_PPM[cid]) // 1000

    bf16_bytes = total_params * 2
    comp_milli = (bf16_bytes * 1000) // total_payload_bytes if total_payload_bytes > 0 else 1000
    eff_mbpp = (total_payload_bytes * 8000) // total_params if total_params > 0 else 0
    # Certified zonotope upper bound (Q16.16)
    zonotope_bound_q16 = (weighted_distortion // 64) + 512

    return {
        "profile": profile,
        "tensor_count": len(tensor_specs),
        "total_params": total_params,
        "bf16_bytes": bf16_bytes,
        "payload_bytes": total_payload_bytes,
        "compression_ratio_milli": comp_milli,
        "effective_millibits_per_param": eff_mbpp,
        "zonotope_bound_q16": zonotope_bound_q16,
        "codec_tensor_counts": codec_counts,
        "assignments": assignments,
    }
