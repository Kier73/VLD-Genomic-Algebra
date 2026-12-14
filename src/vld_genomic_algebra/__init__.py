"""VLD Genomic-Algebra: Zero-Float GenomicTensor v1.0 Compiler & EG2 Ribosome."""

__version__ = "1.1.0"

from .integrity import (
    ALIGN_BYTES,
    CODEC_ABSORBED_DPLUS,
    CODEC_CONTRAVARIANT_REF,
    CODEC_DUAL_CONSENSUS_Q4,
    CODEC_EXACT_Q16,
    CODEC_FWHT_Q4G32,
    CODEC_FWHT_Q8G32,
    CODEC_FWHT_TERNARY5,
    CODEC_LIFT_TIER,
    CODEC_NAMES,
    GTN_MAGIC,
    ISTAR8_PRIMES,
    MOD_5_12,
    SEED_PRIMARY,
    SEED_SECONDARY,
    VAL5_BASE,
    SEAL_LANE_SCHEMA,
    IStar8State,
    Val5State,
)

__all__ = [
    "__version__",
    "ALIGN_BYTES",
    "GTN_MAGIC",
    "SEED_PRIMARY",
    "SEED_SECONDARY",
    "ISTAR8_PRIMES",
    "MOD_5_12",
    "VAL5_BASE",
    "CODEC_ABSORBED_DPLUS",
    "CODEC_FWHT_Q4G32",
    "CODEC_FWHT_TERNARY5",
    "CODEC_DUAL_CONSENSUS_Q4",
    "CODEC_EXACT_Q16",
    "CODEC_FWHT_Q8G32",
    "CODEC_CONTRAVARIANT_REF",
    "CODEC_NAMES",
    "CODEC_LIFT_TIER",
    "SEAL_LANE_SCHEMA",
    "IStar8State",
    "Val5State",
]


# ---- v1.1.0 (Drive-certified Wave 4/5 integration) ----
# gtn_container.CODEC_* duplicate integrity.CODEC_* and are intentionally not re-exported.
from .gtn_container import (  # noqa: E402
    encode_matrix_locus,
    gemv_locus_ref_q16,
    pack_gtn_container,
    verify_and_unpack_gtn,
)
from .vld_goldilocks_profiles import (  # noqa: E402
    SUPPORTED_PROFILES,
    auto_pareto_plan,
    classify_tensor_role,
    plan_profile_assignments,
)
from .vld_vision_ribosome import (  # noqa: E402
    apply_2d_axial_rope_q16,
    mrl_slices_q16,
    vision_16l_forward_q16,
)
from .vld_audio_ribosome import (  # noqa: E402
    audio_12l_conformer_forward_q16,
    fuse_trimodal_768_q16,
)
from .gtn_delta_adapter import (  # noqa: E402
    POLYPLOID_8_DOMAINS,
    apply_grafted_adapter_q16,
    build_polyploid_8domain_adapter,
    check_sheaf_h1_obstruction,
    verify_and_graft_gtnd,
)
from .koopman_5to1_skip import run_24l_with_koopman_skip  # noqa: E402
from .vdna_lang_v2 import (  # noqa: E402
    SavceCompileError,
    compile_vdna_program,
    parse_and_check_vdna,
)