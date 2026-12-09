"""
Cascade Multi-Pass Error Reconciliation Protocol with Recursive Binary Bisection,
Cross-Pass Backtracking, and BICONF Random-Subset Verification (Brassard-Salvail 1993).
Governed by Section 5.1 and Table 8 of Sambana & Ramana (IJETT 2025).
"""

from collections import deque
from typing import Tuple, List, Optional, Dict
import numpy as np
from ..quantum.asymmetric_state import binary_entropy


class CascadeReconciler:
    """
    Implements Brassard-Salvail Cascade protocol:
    - Block partitioning with k1 = ceil(0.73 / QBER)
    - Recursive binary bisection parity search
    - Multi-pass random permutations with authentic cross-pass backtracking
    - BICONF random half-subset verification passes
    - Quantitative tracking of disclosed parity bits (leak_EC) and efficiency f.
    """

    def __init__(self, max_passes: int = 6, biconf_passes: int = 6, seed: int = 42):
        self.max_passes = max_passes
        self.biconf_passes = biconf_passes
        self.seed = seed

    @staticmethod
    def compute_initial_block_size(qber: float, n_bits: int = 1024) -> int:
        """
        Optimal Brassard-Salvail initial block size:
        k1 = ceil(0.73 / QBER)
        bounded between 4 and n_bits.
        """
        if qber <= 1e-6:
            return n_bits
        k1 = int(np.ceil(0.73 / qber))
        return int(np.clip(k1, 4, n_bits))

    @staticmethod
    def _block_parity(bits: np.ndarray, indices: List[int]) -> int:
        """Computes even/odd parity of a subset of bits."""
        return int(np.sum(bits[indices]) % 2)

    def _binary_bisection(
        self,
        alice_bits: np.ndarray,
        bob_bits: np.ndarray,
        block_indices: List[int],
    ) -> Tuple[Optional[int], int]:
        """
        Recursive binary bisection search to locate single bit error:
        Returns: (error_index, bits_disclosed)
        """
        bits_disclosed = 0
        current_indices = list(block_indices)

        while len(current_indices) > 1:
            mid = len(current_indices) // 2
            left_half = current_indices[:mid]

            p_alice = self._block_parity(alice_bits, left_half)
            p_bob = self._block_parity(bob_bits, left_half)
            bits_disclosed += 1

            if p_alice != p_bob:
                current_indices = left_half
            else:
                current_indices = current_indices[mid:]

        if len(current_indices) == 1:
            return current_indices[0], bits_disclosed
        return None, bits_disclosed

    def _backtrack(
        self,
        alice_bits: np.ndarray,
        bob_corr: np.ndarray,
        pass_blocks: List[List[List[int]]],
        bit_to_block: List[Dict[int, int]],
        backtrack_queue: deque,
        active_passes: int,
    ) -> int:
        leak = 0
        n_bits = len(alice_bits)
        steps = 0
        max_steps = n_bits * max(1, active_passes)
        while backtrack_queue and steps < max_steps:
            steps += 1
            q_pass, q_block_id = backtrack_queue.popleft()
            q_indices = pass_blocks[q_pass][q_block_id]
            if self._block_parity(alice_bits, q_indices) != self._block_parity(bob_corr, q_indices):
                err_idx, bisect_leak = self._binary_bisection(alice_bits, bob_corr, q_indices)
                leak += bisect_leak
                if err_idx is not None:
                    bob_corr[err_idx] = 1 - bob_corr[err_idx]
                    for other_p in range(active_passes):
                        if other_p != q_pass and err_idx in bit_to_block[other_p]:
                            backtrack_queue.append((other_p, bit_to_block[other_p][err_idx]))
        return leak

    def reconcile(
        self,
        alice_bits: np.ndarray,
        bob_bits: np.ndarray,
        estimated_qber: float,
    ) -> Tuple[np.ndarray, bool, int, float]:
        """
        Executes multi-pass Cascade error correction with backtracking and BICONF.
        Returns:
            bob_corrected_bits: Reconciled key
            success: Whether residual errors == 0
            leak_ec: Total parity bits revealed over classical public channel
            efficiency_f: Reconciliation efficiency f = leak_EC / (n * H2(QBER))
        """
        n_bits = len(alice_bits)
        bob_corr = bob_bits.copy()
        total_leak_ec = 0

        if n_bits == 0:
            return bob_corr, True, 0, 1.0

        rng = np.random.RandomState(self.seed)

        qber_val = max(1e-4, float(estimated_qber))
        k1 = self.compute_initial_block_size(qber_val, n_bits)

        pass_blocks: List[List[List[int]]] = []
        bit_to_block: List[Dict[int, int]] = []
        max_block = max(2, n_bits // 2) if n_bits >= 4 else n_bits

        for p in range(self.max_passes):
            block_size = min(max_block, k1 * (2**p))
            perm = np.arange(n_bits) if p == 0 else rng.permutation(n_bits)

            blocks_p: List[List[int]] = []
            bmap_p: Dict[int, int] = {}
            n_blocks = int(np.ceil(n_bits / block_size))
            for b in range(n_blocks):
                block_indices = [int(perm[i]) for i in range(b * block_size, min((b + 1) * block_size, n_bits))]
                if block_indices:
                    b_id = len(blocks_p)
                    blocks_p.append(block_indices)
                    for idx in block_indices:
                        bmap_p[idx] = b_id

            pass_blocks.append(blocks_p)
            bit_to_block.append(bmap_p)

            backtrack_queue: deque = deque()
            for block_indices in blocks_p:
                p_alice = self._block_parity(alice_bits, block_indices)
                p_bob = self._block_parity(bob_corr, block_indices)
                total_leak_ec += 1

                if p_alice != p_bob:
                    err_idx, bisect_leak = self._binary_bisection(alice_bits, bob_corr, block_indices)
                    total_leak_ec += bisect_leak
                    if err_idx is not None:
                        bob_corr[err_idx] = 1 - bob_corr[err_idx]
                        for prev_p in range(p):
                            backtrack_queue.append((prev_p, bit_to_block[prev_p][err_idx]))

            total_leak_ec += self._backtrack(
                alice_bits, bob_corr, pass_blocks, bit_to_block, backtrack_queue, p + 1
            )

        # BICONF random subset verification passes to eliminate any residual even-parity pairs
        if n_bits >= 4:
            for _ in range(self.biconf_passes):
                perm = rng.permutation(n_bits)
                subset = [int(x) for x in perm[: n_bits // 2]]
                complement = [int(x) for x in perm[n_bits // 2 :]]
                p_alice = self._block_parity(alice_bits, subset)
                p_bob = self._block_parity(bob_corr, subset)
                total_leak_ec += 1
                if p_alice != p_bob:
                    err_idx, bisect_leak = self._binary_bisection(alice_bits, bob_corr, subset)
                    total_leak_ec += bisect_leak
                    if err_idx is not None:
                        bob_corr[err_idx] = 1 - bob_corr[err_idx]
                        q_bt = deque((rp, bit_to_block[rp][err_idx]) for rp in range(len(pass_blocks)))
                        total_leak_ec += self._backtrack(
                            alice_bits, bob_corr, pass_blocks, bit_to_block, q_bt, len(pass_blocks)
                        )
                else:
                    # Check complement parity as well if residual errors remain across full block
                    p_a_c = self._block_parity(alice_bits, complement)
                    p_b_c = self._block_parity(bob_corr, complement)
                    total_leak_ec += 1
                    if p_a_c != p_b_c:
                        err_idx, bisect_leak = self._binary_bisection(alice_bits, bob_corr, complement)
                        total_leak_ec += bisect_leak
                        if err_idx is not None:
                            bob_corr[err_idx] = 1 - bob_corr[err_idx]
                            q_bt = deque((rp, bit_to_block[rp][err_idx]) for rp in range(len(pass_blocks)))
                            total_leak_ec += self._backtrack(
                                alice_bits, bob_corr, pass_blocks, bit_to_block, q_bt, len(pass_blocks)
                            )

        residual_errors = int(np.sum(alice_bits != bob_corr))
        success = (residual_errors == 0)

        shannon_limit = n_bits * binary_entropy(max(float(estimated_qber), 1.0 / max(1, n_bits)))
        if shannon_limit > 1e-8:
            efficiency_f = float(total_leak_ec / shannon_limit)
        else:
            efficiency_f = 1.0

        return bob_corr, success, total_leak_ec, efficiency_f
