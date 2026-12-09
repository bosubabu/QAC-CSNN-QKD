"""
Baseline 3: High-Capacity Device-Independent Quantum Secure Direct Communication (DI-QSDC).
Reference: Zeng et al. (2024) [18].
Simulates single-trip symmetric EPR superdense communication coupled with genuine
25% CHSH Bell-inequality verification sampling (A0=Z, A1=X, B0=(Z+X)/sqrt(2), B1=(Z-X)/sqrt(2)),
Pironio-Acin DI Eve information bounding, Cascade reconciliation, and SHA-256/HMAC.
"""

from typing import Dict, Optional
import numpy as np

from ..quantum.asymmetric_state import (
    CPTPNoiseChannel,
    SIGMA_I,
    SIGMA_X,
    SIGMA_Z,
    binary_entropy,
    von_neumann_entropy,
    state_fidelity,
)
from ..quantum.superdense_coding import (
    AsymmetricSuperdenseCoding,
    PAULI_ENCODING_OPS,
    STANDARD_SYMMETRIC_BELL_STATES,
)
from ..postprocessing.cascade import CascadeReconciler
from ..postprocessing.privacy import PrivacyAmplificationAndVerification


class DIQSDCBaseline:
    """
    High-Capacity DI-QSDC [18].
    Dedicates 25% of transmitted EPR pairs to live CHSH Bell-inequality verification
    on the channel-evolved density matrix, bounding Eve via Pironio-Acin DI entropy
    while incurring 25% verification rate overhead.
    """

    def __init__(self, chsh_overhead: float = 0.25, seed: int = 42):
        self.chsh_overhead = float(np.clip(chsh_overhead, 0.05, 0.50))
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        self.std_povm = AsymmetricSuperdenseCoding.build_pgm_povm(STANDARD_SYMMETRIC_BELL_STATES)

    @staticmethod
    def sample_chsh_parameter(
        rho_2q: np.ndarray,
        n_check_pairs: int,
        rng: np.random.RandomState,
    ) -> float:
        """
        Estimates empirical CHSH correlator S on check pairs distributed across the 4 correlator settings:
        A0 = Z, A1 = X, B0 = (Z + X)/sqrt(2), B1 = (Z - X)/sqrt(2).
        """
        b0 = (SIGMA_Z + SIGMA_X) / np.sqrt(2.0)
        b1 = (SIGMA_Z - SIGMA_X) / np.sqrt(2.0)
        settings = [
            (SIGMA_Z, b0, 1.0),
            (SIGMA_Z, b1, 1.0),
            (SIGMA_X, b0, 1.0),
            (SIGMA_X, b1, -1.0),
        ]
        shots_per_setting = max(10, n_check_pairs // 4)
        s_val = 0.0
        for a_op, b_op, sign in settings:
            exp_ab = float(np.clip(np.real(np.trace(np.kron(a_op, b_op) @ rho_2q)), -1.0, 1.0))
            p_plus = 0.5 * (1.0 + exp_ab)
            n_plus = rng.binomial(shots_per_setting, p_plus)
            est_ab = (2.0 * n_plus - shots_per_setting) / float(shots_per_setting)
            s_val += sign * est_ab
        return float(abs(s_val))

    def evaluate(
        self,
        transmittance: float,
        depolarizing_p: float = 0.02,
        attack_intensity: float = 0.0,
        phase_damping_lambda: Optional[float] = None,
        n_qubits: int = 1024,
        n_shots: int = 2000,
        qber_threshold: float = 0.015,
        seed: Optional[int] = None,
    ) -> Dict[str, float]:
        """
        Executes live density-matrix + CHSH sampling simulation under DI-QSDC [18].
        """
        rng = np.random.RandomState(self.seed if seed is None else seed)
        lam = phase_damping_lambda if phase_damping_lambda is not None else (0.02 * (1.0 - transmittance) + 0.01 * attack_intensity)
        channel = CPTPNoiseChannel(
            transmittance=transmittance,
            phase_damping_lambda=lam,
            depolarizing_p=depolarizing_p,
            attack_intensity=attack_intensity,
        )

        phi_sym = STANDARD_SYMMETRIC_BELL_STATES["00"]
        rho_base = np.outer(phi_sym, phi_sym.conj())

        bps = ["00", "01", "10", "11"]
        noisy_rhos = {}
        ideal_rhos = {}
        fidelities_by_bp = {}
        for bp in bps:
            u = np.kron(PAULI_ENCODING_OPS[bp], SIGMA_I)
            ideal_rhos[bp] = u @ rho_base @ u.conj().T
            noisy_rhos[bp] = channel.apply_channel_two_qubit(ideal_rhos[bp], target_qubit=0)
            fidelities_by_bp[bp] = state_fidelity(ideal_rhos[bp], noisy_rhos[bp])

        total_pairs = n_qubits // 2
        n_check_pairs = max(16, int(round(self.chsh_overhead * total_pairs)))
        n_data_pairs = max(1, total_pairs - n_check_pairs)
        n_data_bits = n_data_pairs * 2

        # 1. CHSH Verification on 25% check pairs
        s_chsh = self.sample_chsh_parameter(noisy_rhos["00"], n_check_pairs=n_check_pairs, rng=rng)
        chsh_violated = (s_chsh > 2.0)

        # Pironio-Acin device-independent Eve accessible information bound from S_CHSH
        if s_chsh <= 2.0:
            chi_di_eve = 1.0
        else:
            rad = max(0.0, (min(2.828427, s_chsh) / 2.0) ** 2 - 1.0)
            p_guess = 0.5 * (1.0 + np.sqrt(rad))
            chi_di_eve = binary_entropy(p_guess)

        # 2. Data decoding on remaining 75% data pairs
        shots_per_pair = max(1, int(round(n_shots / max(1, total_pairs))))
        alice_bits = rng.randint(0, 2, size=n_data_bits)
        bob_bits = np.zeros(n_data_bits, dtype=int)
        pair_fids = []

        for i in range(n_data_pairs):
            bp = f"{alice_bits[2 * i]}{alice_bits[2 * i + 1]}"
            dec = AsymmetricSuperdenseCoding.decode_from_density_matrix(
                noisy_rhos[bp], self.std_povm, n_shots=shots_per_pair, rng=rng
            )
            bob_bits[2 * i] = int(dec[0])
            bob_bits[2 * i + 1] = int(dec[1])
            pair_fids.append(fidelities_by_bp[bp])

        mean_fidelity = float(np.mean(pair_fids))
        qber = float(np.mean(alice_bits != bob_bits))
        aborted = (qber > qber_threshold) or (not chsh_violated)

        # 3. Cascade Error Reconciliation & SHA-256 / HMAC Verification
        if not aborted:
            reconciler = CascadeReconciler(max_passes=6, seed=self.seed if seed is None else seed)
            reconciled_bits, ec_success, leak_ec, efficiency_f = reconciler.reconcile(
                alice_bits=alice_bits,
                bob_bits=bob_bits,
                estimated_qber=qber,
            )
        else:
            reconciled_bits = bob_bits
            ec_success = False
            leak_ec = n_data_bits
            efficiency_f = 0.0

        eve_info_bits = float(n_data_bits * max(chi_di_eve, binary_entropy(min(0.5, qber))))
        _, alice_bytes = PrivacyAmplificationAndVerification.distill_secure_key(
            alice_bits, 256, leak_ec=leak_ec, eve_info_bits=eve_info_bits
        )
        _, bob_bytes = PrivacyAmplificationAndVerification.distill_secure_key(
            reconciled_bits, 256, leak_ec=leak_ec, eve_info_bits=eve_info_bits
        )
        mac_match, _, _ = PrivacyAmplificationAndVerification.verify_mac_tags(alice_bytes, bob_bytes)

        # 4. Channel capacity reduced by 25% CHSH check overhead
        avg_rho = sum(noisy_rhos.values()) / 4.0
        chi_holevo = max(0.0, von_neumann_entropy(avg_rho) - sum(von_neumann_entropy(r) for r in noisy_rhos.values()) / 4.0)
        leak_ratio = min(1.0, leak_ec / max(1, n_data_bits))
        data_fraction = float(n_data_pairs / total_pairs)
        channel_capacity = float(max(0.0, (chi_holevo / 2.0) * data_fraction * max(0.0, 1.0 - leak_ratio)))

        # 5. Device-independent security resilience
        security_resilience = float(max(0.0, mean_fidelity * (1.0 - 0.5 * chi_di_eve))) if chsh_violated else 0.0

        session_ok = (not aborted) and ec_success and mac_match
        success_rate = data_fraction if session_ok else 0.0

        return {
            "method": "High-Capacity DI-QSDC [18]",
            "fidelity": mean_fidelity,
            "security_resilience": security_resilience,
            "qber": qber,
            "capacity": channel_capacity,
            "channel_capacity": channel_capacity,
            "success_rate": success_rate,
            "s_chsh": s_chsh,
            "aborted": float(aborted),
            "leak_ec": float(leak_ec),
            "efficiency_f": float(efficiency_f),
        }
