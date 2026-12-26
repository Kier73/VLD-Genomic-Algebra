from __future__ import annotations

import unittest

from vld_genomic_algebra.trimodal_tier2 import train_native_tier2_genomic_q16


class NativeTier2TrainerTests(unittest.TestCase):
    def test_default_integer_training_is_deterministic_and_meets_declared_gate(self):
        first = train_native_tier2_genomic_q16()
        second = train_native_tier2_genomic_q16()

        self.assertEqual(first, second)
        self.assertIs(first["contains_float"], False)
        self.assertEqual(first["corpus_tokens"], 131072)
        self.assertEqual(first["val_tokens"], 16384)
        self.assertEqual(first["num_contexts"], 64)
        self.assertEqual(first["vocab_size"], 32)
        self.assertEqual(first["epochs"], 16)
        self.assertEqual(first["seed_bytes"], 64 * 32)
        self.assertEqual(len(first["seed_sha256"]), 64)
        self.assertTrue(first["passed_b1_threshold"])
        self.assertLessEqual(first["val_ppl_milli"], 1500)
        self.assertEqual(first["passed_b1_threshold"], first["val_ppl_milli"] <= 1500)

    def test_rejects_corpus_at_or_below_declared_scale_boundary(self):
        for corpus_tokens in (0, 112000):
            with self.subTest(corpus_tokens=corpus_tokens):
                with self.assertRaisesRegex(ValueError, "corpus_tokens > 112000"):
                    train_native_tier2_genomic_q16(corpus_tokens=corpus_tokens)

    def test_seed_changes_the_learned_coordinate_artifact(self):
        first = train_native_tier2_genomic_q16(seed=20261214)
        second = train_native_tier2_genomic_q16(seed=20261215)
        self.assertNotEqual(first["seed_sha256"], second["seed_sha256"])


if __name__ == "__main__":
    unittest.main()
