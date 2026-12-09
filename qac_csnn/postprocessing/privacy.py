"""
Privacy Amplification and MAC Verification Module.
Implements SHA-256 universal hashing and HMAC authentication from Section 5.1 & Table 9
of Sambana & Ramana (IJETT 2025).
"""

import hashlib
import hmac
import numpy as np
from typing import Tuple


class PrivacyAmplificationAndVerification:
    """
    Applies SHA-256 universal hash functions to compress reconciled keys,
    eliminating parity leakage and Eve's potential Renyi information,
    and performs MAC verification across public channels.
    """

    @staticmethod
    def bits_to_bytes(bit_array: np.ndarray) -> bytes:
        """Converts an array of binary bits (0/1) to packed bytes."""
        bit_str = "".join(str(int(b)) for b in bit_array)
        padded_len = (len(bit_str) + 7) // 8 * 8
        bit_str = bit_str.ljust(padded_len, "0")
        byte_list = [int(bit_str[i : i + 8], 2) for i in range(0, len(bit_str), 8)]
        return bytes(byte_list)

    @classmethod
    def distill_secure_key(
        cls,
        reconciled_bits: np.ndarray,
        target_bit_length: int = 256,
        leak_ec: int = 0,
        eve_info_bits: float = 0.0,
    ) -> Tuple[str, bytes]:
        """
        Step 3: Privacy Amplification (Section 5.1).
        K_hat = H(K_corr || metadata) using SHA-256, compressed according to
        residual entropy n - leak_ec - eve_info_bits (capped at 256-bit SHA-256 digest).
        Returns:
            hex_key: Hexadecimal representation of the distilled key
            raw_bytes: Distilled secure key bytes
        """
        n_bits = len(reconciled_bits)
        if leak_ec > 0 or eve_info_bits > 0.0:
            available_bits = max(64, int(np.floor(n_bits - leak_ec - eve_info_bits - 16)))
            eff_bits = min(target_bit_length, available_bits)
        else:
            eff_bits = target_bit_length

        key_bytes = cls.bits_to_bytes(reconciled_bits)
        hasher = hashlib.sha256()
        hasher.update(key_bytes)
        digest = hasher.digest()

        target_bytes = max(8, eff_bits // 8)
        distilled = digest[:target_bytes]
        hex_key = distilled.hex()
        return hex_key, distilled

    @classmethod
    def compute_mac(cls, secure_key_bytes: bytes, nonce: bytes = b"QAC-CSNN-AUTH-SESSION") -> str:
        """
        Step 4: Key Verification (Section 5.1 & Table 9).
        MAC = H(K_hat) using HMAC-SHA256, truncated to 4 uppercase hex characters.
        """
        mac_hash = hmac.new(secure_key_bytes, nonce, hashlib.sha256).hexdigest()
        return mac_hash[:4].upper()

    @classmethod
    def verify_mac_tags(
        cls,
        alice_key_bytes: bytes,
        bob_key_bytes: bytes,
        nonce: bytes = b"QAC-CSNN-AUTH-SESSION",
    ) -> Tuple[bool, str, str]:
        """
        Table 9 MAC verification between Alice and Bob:
        Returns: (is_match, mac_alice, mac_bob)
        """
        mac_alice = cls.compute_mac(alice_key_bytes, nonce)
        mac_bob = cls.compute_mac(bob_key_bytes, nonce)
        is_match = hmac.compare_digest(mac_alice, mac_bob)
        return is_match, mac_alice, mac_bob
