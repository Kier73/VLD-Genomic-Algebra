from __future__ import annotations

import unittest

from vld_genomic_algebra.integrity import IStar8State, Val5State


class IntegrityStreamingTests(unittest.TestCase):
    def test_istar8_and_val5_are_invariant_under_chunk_boundaries(self) -> None:
        data = bytes((index * 37 + 11) & 0xFF for index in range(200_003))
        whole_istar8 = IStar8State()
        whole_istar8.update(data)
        whole_val5 = Val5State()
        whole_val5.update(data)

        chunked_istar8 = IStar8State()
        chunked_val5 = Val5State()
        sizes = (1, 7, 2, 31, 32_767, 32_768, 65_539, 3, 1_048_573)
        offset = 0
        for size in sizes:
            if offset >= len(data):
                break
            chunk = data[offset : offset + size]
            chunked_istar8.update(chunk)
            chunked_val5.update(chunk)
            offset += len(chunk)
        if offset < len(data):
            chunked_istar8.update(data[offset:])
            chunked_val5.update(data[offset:])

        self.assertEqual(chunked_istar8.digest_u32(), whole_istar8.digest_u32())
        self.assertEqual(chunked_val5.digest_dict(), whole_val5.digest_dict())

    def test_master_state_matches_concatenated_locus_payloads(self) -> None:
        payloads = (
            bytes((index * 13 + 5) & 0xFF for index in range(4097)),
            bytes((index * 19 + 7) & 0xFF for index in range(8192)),
            b"",
            bytes((index * 23 + 9) & 0xFF for index in range(1025)),
        )
        streamed = IStar8State()
        for payload in payloads:
            streamed.update(payload)
        concatenated = IStar8State()
        concatenated.update(b"".join(payloads))
        self.assertEqual(streamed.digest_u32(), concatenated.digest_u32())


if __name__ == "__main__":
    unittest.main()
