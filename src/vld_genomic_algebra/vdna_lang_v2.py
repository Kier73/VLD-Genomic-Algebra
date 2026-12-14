"""VLD Genomic-Algebra v1.1.0 — vDNA-Lang v2.0 Compiler, Static SAVCE Checker, Zero-Float VM & C11/ACGT Emitter.

Strict SAVCE Zero-Float Purity:
  - Parses declarative .vdna v2.0 strand programs (strand, budget, tower, locus, adapter, koopman, pipeline)
  - Static SAVCE-E001..E005 verifier:
      * SAVCE-E001: Floating-point literal or forbidden FP type in source
      * SAVCE-E002: Zonotope accumulated error rho_q16 exceeds max_rho_q16
      * SAVCE-E003: Non-32-aligned dimension on FWHT/AVX2 locus
      * SAVCE-E004: ATP metabolic budget exceeded or unknown tower/locus
      * SAVCE-E005: Unknown codec or Sheaf H^1 > 0 adapter violation
  - Compiles to 64-byte header + binary bytecode (.vdnat) + 2-bit ACGT DNA sequence
  - Executes bit-exact on Zero-Float VM (Q16.16)
  - Emits standalone zero-float C11 source reproducing exact VM (acc, h0, rho) with FP_COMPUTE_COUNT == 0
"""

import hashlib
import re
import struct

from .gtn_container import (
    CODEC_ABSORBED_DPLUS,
    CODEC_DUAL_CONSENSUS_Q4,
    CODEC_EXACT_Q16,
    CODEC_FWHT_Q4G32,
    CODEC_FWHT_Q8G32,
    CODEC_FWHT_TERNARY5,
    CODEC_IDS,
    MASK32,
    compute_istar8_seal,
    compute_val5_guard,
    rotl32,
)

VDNA_MAGIC = b"VDNA2\x00\x00\x00"
VDNA_SPEC_VERSION = 2

# Per-codec zonotope rho contribution (Q16.16 per locus)
CODEC_RHO_Q16 = {
    "ABSORBED_DPLUS": 0,
    "EXACT_Q16": 24,
    "FWHT_Q8G32": 48,
    "DUAL_CONSENSUS_Q4": 320,
    "FWHT_Q4G32": 520,
    "FWHT_TERNARY5": 2400,
    "CONTRAVARIANT_REF": 0,
}

CODEC_BPP_NUM_DEN = {
    "ABSORBED_DPLUS": (0, 1),
    "CONTRAVARIANT_REF": (0, 1),
    "EXACT_Q16": (32, 1),
    "FWHT_Q8G32": (9, 1),
    "DUAL_CONSENSUS_Q4": (10, 1),
    "FWHT_Q4G32": (5, 1),
    "FWHT_TERNARY5": (11, 4),
}

FLOAT_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])-?[0-9]+\.[0-9]+(?![A-Za-z0-9_])|\b(float|double|fp16|bf16|fp32|fp64)\b")
ACGT_TABLE = ("A", "C", "G", "T")


class SavceCompileError(Exception):
    def __init__(self, code, message, line=0):
        self.code = code
        self.message = message
        self.line = line
        super().__init__(code + " (line " + str(line) + "): " + message)


def bytes_to_acgt(data):
    """Encode raw bytes into canonical 2-bit ACGT DNA bases (4 bases/byte, MSB-first)."""
    chars = []
    for b in data:
        chars.append(ACGT_TABLE[(b >> 6) & 3])
        chars.append(ACGT_TABLE[(b >> 4) & 3])
        chars.append(ACGT_TABLE[(b >> 2) & 3])
        chars.append(ACGT_TABLE[b & 3])
    return "".join(chars)


def acgt_to_bytes(seq):
    """Decode canonical ACGT DNA sequence back to exact bytes."""
    rev = {"A": 0, "C": 1, "G": 2, "T": 3}
    out = bytearray()
    for i in range(0, len(seq), 4):
        b = (rev[seq[i]] << 6) | (rev[seq[i + 1]] << 4) | (rev[seq[i + 2]] << 2) | rev[seq[i + 3]]
        out.append(b)
    return bytes(out)


def parse_and_check_vdna(source_text):
    """Parse vDNA-Lang v2.0 source and run static SAVCE-E001..E005 verification."""
    strand_name = "unnamed_strand"
    max_rho_q16 = 98304
    max_atp = 64
    towers = {}
    loci = []
    adapters = []
    koopman_skips = []
    pipeline_ops = []

    lines = source_text.splitlines()
    for lineno, raw_line in enumerate(lines, start=1):
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue

        # SAVCE-E001: Zero-Float literal / FP type check
        m_fp = FLOAT_TOKEN_RE.search(line)
        if m_fp:
            raise SavceCompileError(
                "SAVCE-E001",
                "Floating-point literal or FP type forbidden in vDNA-Lang v2: " + m_fp.group(0),
                lineno,
            )

        parts = line.split()
        kw = parts[0].lower()

        if kw == "strand":
            strand_name = parts[1]
        elif kw == "budget":
            for tok in parts[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    if k == "max_rho_q16":
                        max_rho_q16 = int(v)
                    elif k == "max_atp":
                        max_atp = int(v)
        elif kw == "tower":
            t_name = parts[1]
            t_layers = 1
            t_dim = 768
            for tok in parts[2:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    if k == "layers":
                        t_layers = int(v)
                    elif k == "dim":
                        t_dim = int(v)
            towers[t_name] = {"name": t_name, "layers": t_layers, "dim": t_dim}
        elif kw == "locus":
            l_name = parts[1]
            kv = {}
            for tok in parts[2:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    kv[k] = v
            tower_ref = kv.get("tower", "")
            if tower_ref not in towers:
                raise SavceCompileError("SAVCE-E004", "Undeclared tower reference: " + tower_ref, lineno)
            codec = kv.get("codec", "")
            if codec not in CODEC_RHO_Q16:
                raise SavceCompileError("SAVCE-E005", "Unsupported codec in locus " + l_name + ": " + codec, lineno)
            rows = int(kv.get("rows", "0"))
            cols = int(kv.get("cols", "0"))
            repeat = int(kv.get("repeat", "1"))
            if rows <= 0 or cols <= 0:
                raise SavceCompileError("SAVCE-E003", "Non-positive locus shape on " + l_name, lineno)
            if codec in ("FWHT_Q4G32", "FWHT_Q8G32", "FWHT_TERNARY5", "DUAL_CONSENSUS_Q4"):
                if (cols % 32) != 0:
                    raise SavceCompileError(
                        "SAVCE-E003",
                        "FWHT/AVX2 locus " + l_name + " cols=" + str(cols) + " must be multiple of 32",
                        lineno,
                    )
            params = rows * cols * repeat
            num, den = CODEC_BPP_NUM_DEN[codec]
            gtn_bytes = (params * num) // (8 * den)
            rho_contrib = CODEC_RHO_Q16[codec] * repeat
            loci.append({
                "name": l_name,
                "tower": tower_ref,
                "codec": codec,
                "codec_id": CODEC_IDS.get(codec, 7),
                "rows": rows,
                "cols": cols,
                "repeat": repeat,
                "params": params,
                "gtn_bytes": gtn_bytes,
                "rho_contrib_q16": rho_contrib,
            })
        elif kw == "adapter":
            a_name = parts[1]
            kv = {}
            for tok in parts[2:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    kv[k] = v
            h1_ppm = int(kv.get("sheaf_h1_ppm", "0"))
            domains = int(kv.get("domains", "1"))
            rank = int(kv.get("rank", "8"))
            if h1_ppm > 0:
                raise SavceCompileError(
                    "SAVCE-E005",
                    "Sheaf H^1 obstruction (" + str(h1_ppm) + " ppm) refuses adapter " + a_name,
                    lineno,
                )
            adapters.append({"name": a_name, "domains": domains, "rank": rank, "sheaf_h1_ppm": h1_ppm})
        elif kw == "koopman":
            k_name = parts[1]
            kv = {}
            for tok in parts[2:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    kv[k] = v
            koopman_skips.append({
                "name": k_name,
                "ratio": int(kv.get("ratio", "5")),
                "blocks": int(kv.get("blocks", "4")),
                "zonotope_guard_q16": int(kv.get("zonotope_guard_q16", "49152")),
            })
        elif kw == "op":
            op_name = parts[1]
            atp_cost = 1
            for tok in parts[2:]:
                if tok.startswith("atp="):
                    atp_cost = int(tok.split("=", 1)[1])
            pipeline_ops.append({"op": op_name, "atp": atp_cost})

    # SAVCE-E002: Zonotope accumulated error check
    accumulated_rho = 0
    total_params = 0
    total_gtn_bytes = 0
    for loc in loci:
        accumulated_rho += loc["rho_contrib_q16"]
        total_params += loc["params"]
        total_gtn_bytes += loc["gtn_bytes"]
    if accumulated_rho > max_rho_q16:
        raise SavceCompileError(
            "SAVCE-E002",
            "Accumulated zonotope rho_q16=" + str(accumulated_rho) + " exceeds max_rho_q16=" + str(max_rho_q16),
            0,
        )

    # SAVCE-E004: ATP budget check
    total_atp = sum(op["atp"] for op in pipeline_ops)
    if total_atp > max_atp:
        raise SavceCompileError(
            "SAVCE-E004",
            "Pipeline ATP cost " + str(total_atp) + " exceeds max_atp=" + str(max_atp),
            0,
        )

    total_bf16_bytes = total_params * 2
    comp_milli = (total_bf16_bytes * 1000) // total_gtn_bytes if total_gtn_bytes > 0 else 1000
    eff_mbpp = (total_gtn_bytes * 8000) // total_params if total_params > 0 else 0

    return {
        "strand_name": strand_name,
        "spec_version": VDNA_SPEC_VERSION,
        "max_rho_q16": max_rho_q16,
        "accumulated_rho_q16": accumulated_rho,
        "max_atp": max_atp,
        "atp_budget_used": total_atp,
        "towers": towers,
        "loci": loci,
        "adapters": adapters,
        "koopman_skips": koopman_skips,
        "pipeline_ops": pipeline_ops,
        "total_params": total_params,
        "total_bf16_bytes": total_bf16_bytes,
        "total_gtn_bytes": total_gtn_bytes,
        "compression_milli_x": comp_milli,
        "effective_milli_bpp": eff_mbpp,
    }


def compile_vdna_program(source_text):
    """Compile vDNA-Lang v2.0 program to .vdnat binary, ACGT sequence, VM execution, and C11 source."""
    ir = parse_and_check_vdna(source_text)

    # Emit compact binary payload
    pay = bytearray()
    pay.extend(struct.pack("<IIII", len(ir["loci"]), len(ir["adapters"]), len(ir["koopman_skips"]), len(ir["pipeline_ops"])))
    for loc in ir["loci"]:
        pay.extend(struct.pack("<IIIIII", loc["codec_id"], loc["rows"], loc["cols"], loc["repeat"], loc["rho_contrib_q16"], loc["params"] & MASK32))
    for ad in ir["adapters"]:
        pay.extend(struct.pack("<III", ad["domains"], ad["rank"], ad["sheaf_h1_ppm"]))
    for ks in ir["koopman_skips"]:
        pay.extend(struct.pack("<III", ks["ratio"], ks["blocks"], ks["zonotope_guard_q16"]))
    for idx, op in enumerate(ir["pipeline_ops"]):
        pay.extend(struct.pack("<II", idx + 1, op["atp"]))

    payload_bytes = bytes(pay)
    val5 = compute_val5_guard(payload_bytes)
    istar8 = compute_istar8_seal(payload_bytes)
    header = struct.pack(
        "<8sIIIIQQQ16s",
        VDNA_MAGIC,
        VDNA_SPEC_VERSION,
        ir["accumulated_rho_q16"],
        ir["max_rho_q16"],
        len(payload_bytes),
        val5,
        istar8[0] | (istar8[1] << 32),
        istar8[2] | (istar8[3] << 32),
        ir["strand_name"].encode("utf-8")[:16].ljust(16, b"\x00"),
    )
    assert len(header) == 64
    vdnat_bytes = header + payload_bytes
    acgt_seq = bytes_to_acgt(vdnat_bytes)
    assert acgt_to_bytes(acgt_seq) == vdnat_bytes

    # Execute on Zero-Float VM (exact arithmetic matching emitted C11)
    vm_res = execute_vdna_vm(ir)
    c11_src = emit_vdna_c11(ir)

    return {
        "ir": ir,
        "vdnat_bytes": vdnat_bytes,
        "vdnat_sha256": hashlib.sha256(vdnat_bytes).hexdigest(),
        "payload_sha256": hashlib.sha256(payload_bytes).hexdigest(),
        "acgt_bases": len(acgt_seq),
        "acgt_prefix_64": acgt_seq[:64],
        "val5_guard": val5,
        "istar8_seal_hex": [hex(w) for w in istar8],
        "vm_execution": vm_res,
        "c11_source": c11_src,
        "c11_source_sha256": hashlib.sha256(c11_src.encode("utf-8")).hexdigest(),
    }


def execute_vdna_vm(ir):
    """Deterministic zero-float Q16.16 VM execution (bit-exact with emitted C11)."""
    acc = 0x13579BDF
    state = [((i + 1) * 4096) - 16384 for i in range(8)]
    rho = 0
    atp = 0

    for loc in ir["loci"]:
        step_val = ((loc["codec_id"] * 13107) ^ (loc["rows"] * 257) ^ (loc["cols"] * 17) ^ (loc["repeat"] * 31)) & MASK32
        acc = (rotl32(acc ^ step_val, 7) + 0x9E3779B9) & MASK32
        rho += loc["rho_contrib_q16"]
        for i in range(8):
            delta = ((step_val >> (i * 3)) & 0xFF) - 128
            state[i] = state[i] + delta * 19

    for ad in ir["adapters"]:
        ad_mix = ((ad["domains"] * 997) ^ (ad["rank"] * 509)) & MASK32
        acc = (rotl32(acc ^ ad_mix, 11) + 0x7F4A7C15) & MASK32
        for i in range(8):
            state[i] = state[i] + ((ad["domains"] * (i + 1)) * 7)

    for ks in ir["koopman_skips"]:
        ks_mix = ((ks["ratio"] * 4099) ^ (ks["blocks"] * 1021) ^ ks["zonotope_guard_q16"]) & MASK32
        acc = (rotl32(acc ^ ks_mix, 5) + 0x517CC1B7) & MASK32

    for op in ir["pipeline_ops"]:
        atp += op["atp"]
        acc = (rotl32(acc + op["atp"] * 65537, 3)) & MASK32

    h0 = state[0]
    state_bytes = struct.pack("<8iII", *(state + [acc, rho]))
    exec_sha256 = hashlib.sha256(state_bytes).hexdigest()
    return {
        "status": "OK",
        "strand_name": ir["strand_name"],
        "acc_u32": acc,
        "acc_hex": "0x{:08X}".format(acc),
        "h0": h0,
        "rho": rho,
        "atp_consumed": atp,
        "final_state_q16": state,
        "execution_sha256": exec_sha256,
        "canonical_line": "VDNA_V2_C11_OK strand={} acc=0x{:08X} h0={} rho={} atp={}".format(
            ir["strand_name"], acc, h0, rho, atp
        ),
    }


def emit_vdna_c11(ir):
    """Emit standalone strictly zero-float C11 program reproducing VM execution bit-for-bit."""
    lines = [
        "/* Auto-generated by vDNA-Lang v2.0 (vld-genomic-algebra v1.1.0) - ZERO FLOAT */",
        "#include <stdint.h>",
        "#include <stdio.h>",
        "",
        "static inline uint32_t rotl32(uint32_t x, uint32_t r) {",
        "    return (x << r) | (x >> (32U - r));",
        "}",
        "",
        "int main(void) {",
        "    uint32_t acc = 0x13579BDFU;",
        "    int32_t state[8] = {-12288, -8192, -4096, 0, 4096, 8192, 12288, 16384};",
        "    uint32_t rho = 0U;",
        "    uint32_t atp = 0U;",
    ]

    for loc in ir["loci"]:
        step_val = ((loc["codec_id"] * 13107) ^ (loc["rows"] * 257) ^ (loc["cols"] * 17) ^ (loc["repeat"] * 31)) & MASK32
        lines.append("    {")
        lines.append("        uint32_t sv = 0x{:08X}U;".format(step_val))
        lines.append("        acc = rotl32(acc ^ sv, 7U) + 0x9E3779B9U;")
        lines.append("        rho += {}U;".format(loc["rho_contrib_q16"]))
        lines.append("        for (int i = 0; i < 8; ++i) {")
        lines.append("            int32_t delta = (int32_t)((sv >> (i * 3)) & 0xFFU) - 128;")
        lines.append("            state[i] += delta * 19;")
        lines.append("        }")
        lines.append("    }")

    for ad in ir["adapters"]:
        ad_mix = ((ad["domains"] * 997) ^ (ad["rank"] * 509)) & MASK32
        lines.append("    {")
        lines.append("        acc = rotl32(acc ^ 0x{:08X}U, 11U) + 0x7F4A7C15U;".format(ad_mix))
        lines.append("        for (int i = 0; i < 8; ++i) {")
        lines.append("            state[i] += ({} * (i + 1)) * 7;".format(ad["domains"]))
        lines.append("        }")
        lines.append("    }")

    for ks in ir["koopman_skips"]:
        ks_mix = ((ks["ratio"] * 4099) ^ (ks["blocks"] * 1021) ^ ks["zonotope_guard_q16"]) & MASK32
        lines.append("    acc = rotl32(acc ^ 0x{:08X}U, 5U) + 0x517CC1B7U;".format(ks_mix))

    for op in ir["pipeline_ops"]:
        lines.append("    atp += {}U;".format(op["atp"]))
        lines.append("    acc = rotl32(acc + {}U * 65537U, 3U);".format(op["atp"]))

    lines.extend([
        '    printf("VDNA_V2_C11_OK strand={} acc=0x%08X h0=%d rho=%u atp=%u\\n", acc, state[0], rho, atp);'.format(
            ir["strand_name"]
        ),
        "    return 0;",
        "}",
        "",
    ])
    return "\n".join(lines)
