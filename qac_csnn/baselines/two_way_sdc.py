"""
Baseline 2: Two-Way Superdense Coding with Integrated Entanglement Management.
Reference: Jensen et al. (2025) [15].
Simulates genuine two-pass round-trip density-matrix evolution through the CPTP Kraus
channel (forward Alice->Bob pass + Bob encoding + return Bob->Alice pass), causing
quadratic T^2 attenuation and doubled noise/eavesdropping exposure organically.
"""

from typing import Dict, Optional
import numpy as np

from ..quantum.asymmetric_state import (
    CPTPNoiseChannel,
    SIGMA_I,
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


class TwoWaySDCBaseline:
    """
    Two-Way Superdense Coding [15].
    Alice prepares an EPR pair |Phi+> = (|00> + |11>)/sqrt(2), sends qubit B to Bob
    through the CPTP channel, Bob applies Pauli encoding on qubit B, and returns qubit B
    through a second CPTP channel traversal back to Alice.
    """

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        self.std_povm = AsymmetricSuperdenseCoding.build_pgm_povm(STANDARD_SYMMETRIC_BELL_STATES)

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
        Executes live two-pass round-trip density-matrix simulation under Two-Way SDC.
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
        rho_init = np.outer(phi_sym, phi_sym.conj())

        # Forward pass: Qubit B traverses channel Alice -> Bob
        rho_fwd = channel.apply_channel_two_qubit(rho_init, target_qubit=1)

        # Bob Pauli-encodes on Qubit B and returns Qubit B through channel Bob -> Alice
        bps = ["00", "01", "10", "11"]
        roundtrip_rhos = {}
        ideal_rhos = {}
        fidelities_by_bp = {}
        e0, _ = channel.get_amplitude_damping_kraus()
        e0_b = np.kron(SIGMA_I, e0)

        survive_probs = {}
        for bp in bps:
            u_b = np.kron(SIGMA_I, PAULI_ENCODING_OPS[bp])
            ideal_rhos[bp] = u_b @ rho_init @ u_b.conj().T

            rho_enc = u_b @ rho_fwd @ u_b.conj().T
            rho_ret = channel.apply_channel_two_qubit(rho_enc, target_qubit=1)
            roundtrip_rhos[bp] = rho_ret
            fidelities_by_bp[bp] = state_fidelity(ideal_rhos[bp], rho_ret)

            # Survival probability without amplitude-damping jump across BOTH passes (~0.5 + 0.5*T^2)
            r_fwd_nj = e0_b @ rho_init @ e0_b.conj().T
            r_enc_nj = u_b @ r_fwd_nj @ u_b.conj().T
            r_ret_nj = e0_b @ r_enc_nj @ e0_b.conj().T
            survive_probs[bp] = float(np.clip(np.real(np.trace(r_ret_nj)), 0.0, 1.0))

        n_pairs = n_qubits // 2
        shots_per_pair = max(1, int(round(n_shots / max(1, n_pairs))))
        alice_bits = rng.randint(0, 2, size=n_qubits)
        bob_bits = np.zeros(n_qubits, dtype=int)
        pair_fids = []
        roundtrip_surv = []

        for i in range(n_pairs):
            bp = f"{alice_bits[2 * i]}{alice_bits[2 * i + 1]}"
            dec = AsymmetricSuperdenseCoding.decode_from_density_matrix(
                roundtrip_rhos[bp], self.std_povm, n_shots=shots_per_pair, rng=rng
            )
            bob_bits[2 * i] = int(dec[0])
            bob_bits[2 * i + 1] = int(dec[1])
            pair_fids.append(fidelities_by_bp[bp])
            roundtrip_surv.append(survive_probs[bp])

        mean_fidelity = float(np.mean(pair_fids))
        qber = float(np.mean(alice_bits != bob_bits))
        aborted = (qber > qber_threshold)

        # Cascade Error Reconciliation & SHA-256 / HMAC Verification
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
            leak_ec = n_qubits
            efficiency_f = 0.0

        # Two-way channel exposes traveling qubit to Eve twice
        eve_eff = min(1.0, 1.0 - (1.0 - attack_intensity) ** 2)
        eve_info_bits = float(n_qubits * binary_entropy(min(0.5, qber + 0.5 * eve_eff)))
        _, alice_bytes = PrivacyAmplificationAndVerification.distill_secure_key(
            alice_bits, 256, leak_ec=leak_ec, eve_info_bits=eve_info_bits
        )
        _, bob_bytes = PrivacyAmplificationAndVerification.distill_secure_key(
            reconciled_bits, 256, leak_ec=leak_ec, eve_info_bits=eve_info_bits
        )
        mac_match, _, _ = PrivacyAmplificationAndVerification.verify_mac_tags(alice_bytes, bob_bytes)

        # Holevo mutual information after two CPTP traversals (T^2 degradation)
        avg_rho = sum(roundtrip_rhos.values()) / 4.0
        chi_holevo = max(0.0, von_neumann_entropy(avg_rho) - sum(von_neumann_entropy(r) for r in roundtrip_rhos.values()) / 4.0)
        leak_ratio = min(1.0, leak_ec / max(1, n_qubits))
        channel_capacity = float(max(0.0, (chi_holevo / 2.0) * max(0.0, 1.0 - leak_ratio)))

        # Physical security resilience under double-pass Eve exposure
        eve_leak_frac = binary_entropy(min(0.5, qber + 0.5 * eve_eff))
        security_resilience = float(max(0.0, mean_fidelity * (1.0 - eve_leak_frac)))

        session_ok = (not aborted) and ec_success and mac_match
        success_rate = float(np.mean(roundtrip_surv)) if session_ok else 0.0

        return {
            "method": "Two-Way Superdense Coding [15]",
            "fidelity": mean_fidelity,
            "security_resilience": security_resilience,
            "qber": qber,
            "capacity": channel_capacity,
            "channel_capacity": channel_capacity,
            "success_rate": success_rate,
            "aborted": float(aborted),
            "leak_ec": float(leak_ec),
            "efficiency_f": float(efficiency_f),
        }
