"""VLD Genomic-Algebra: Zero-Float GenomicTensor v1.0 Compiler & EG2 Ribosome."""

__version__ = "1.0.0"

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
    "IStar8State",
    "Val5State",
]
