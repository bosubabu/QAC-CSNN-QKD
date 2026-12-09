"""
Superdense Coding with Non-Symmetric Bell States and Optimal Bob Decoding.
Governed by Equations (Section 4.3, 4.4) of Sambana & Ramana (IJETT 2025).
"""

import numpy as np
from typing import Tuple, Dict, Optional, Union
from qiskit import QuantumCircuit

from .asymmetric_state import (
    SIGMA_I,
    SIGMA_X,
    SIGMA_Z,
    CPTPNoiseChannel,
    state_fidelity,
)


PAULI_ENCODING_OPS: Dict[str, np.ndarray] = {
    "00": SIGMA_I,
    "01": SIGMA_X,
    "10": SIGMA_Z,
    "11": SIGMA_X @ SIGMA_Z,
}

STANDARD_SYMMETRIC_BELL_STATES: Dict[str, np.ndarray] = {
    "00": np.array([1.0, 0.0, 0.0, 1.0], dtype=complex) / np.sqrt(2.0),
    "01": np.array([0.0, 1.0, 1.0, 0.0], dtype=complex) / np.sqrt(2.0),
    "10": np.array([1.0, 0.0, 0.0, -1.0], dtype=complex) / np.sqrt(2.0),
    "11": np.array([0.0, -1.0, 1.0, 0.0], dtype=complex) / np.sqrt(2.0),
}


class AsymmetricSuperdenseCoding:
    """
    Implements superdense coding over asymmetric entangled states:
    |Phi+_asym> = alpha |00> + beta * exp(i*phi) |11>
    Alice encodes 2 classical bits via single-trip local Pauli transformations on qubit A:
    {I, sigma_x, sigma_z, sigma_x * sigma_z} (x) I.
    Bob decodes Alice's transmission using Born-rule POVM / CSNN-calibrated Bell discrimination.
    """

    def __init__(self, alpha: float = 0.70710678, beta: float = 0.70710678, phi: float = 0.0):
        norm = float(np.sqrt(alpha**2 + beta**2))
        self.alpha = float(alpha / norm)
        self.beta = float(beta / norm)
        self.phi = float(phi)
        self.base_bell_state = self._build_base_bell_state(self.alpha, self.beta, self.phi)
        self.bell_states = self._construct_asymmetric_bell_basis()
        self.decoding_povm = self.build_pgm_povm(self.bell_states)
        self.standard_povm = self.build_pgm_povm(STANDARD_SYMMETRIC_BELL_STATES)

    @staticmethod
    def _build_base_bell_state(alpha: float, beta: float, phi: float) -> np.ndarray:
        """Constructs |Phi+_asym> = alpha |00> + beta * exp(i*phi) |11>."""
        vec = np.array([alpha, 0.0, 0.0, beta * np.exp(1j * phi)], dtype=complex)
        return vec / np.linalg.norm(vec)

    def _construct_asymmetric_bell_basis(self) -> Dict[str, np.ndarray]:
        """
        Applies Alice's single-trip local Pauli operators (U_bp (x) I) to |Phi+_asym>.
        """
        states = {}
        for bp, u_a in PAULI_ENCODING_OPS.items():
            vec = np.kron(u_a, SIGMA_I) @ self.base_bell_state
            vec = vec / np.linalg.norm(vec)
            states[bp] = vec
        return states

    @staticmethod
    def build_pgm_povm(state_dict: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Constructs Pretty Good Measurement (Square-Root POVM) for a 4-state ensemble:
        M_i = S^(-1/2) |psi_i><psi_i| S^(-1/2), where S = sum_i |psi_i><psi_i|.
        Guarantees sum_i M_i = I_4 on support and optimal minimum-error discrimination.
        """
        dim = 4
        S = np.zeros((dim, dim), dtype=complex)
        for state in state_dict.values():
            v = state.reshape(-1, 1)
            S += v @ v.conj().T

        S_h = 0.5 * (S + S.conj().T)
        vals, vecs = np.linalg.eigh(S_h)
        inv_sqrt_vals = np.zeros_like(vals)
        for i, val in enumerate(vals):
            if val > 1e-10:
                inv_sqrt_vals[i] = 1.0 / np.sqrt(val)
        inv_sqrt_S = vecs @ np.diag(inv_sqrt_vals) @ vecs.conj().T

        povm = {}
        for bit_pair, state in state_dict.items():
            v = state.reshape(-1, 1)
            proj = v @ v.conj().T
            povm_op = inv_sqrt_S @ proj @ inv_sqrt_S
            povm[bit_pair] = 0.5 * (povm_op + povm_op.conj().T)

        return povm

    @classmethod
    def build_csnn_calibrated_povm(
        cls,
        alpha_corr: float,
        beta_corr: float,
        phi_corr: float,
        gamma_est: float = 0.0,
    ) -> Dict[str, np.ndarray]:
        """
        Constructs Bob's CSNN-calibrated optimal POVM:
        Uses CSNN-predicted (alpha', beta', phi') and estimated channel damping E0(gamma_est)
        to build the minimum-error PGM POVM matched to the channel-evolved states.
        """
        norm = float(np.sqrt(alpha_corr**2 + beta_corr**2))
        a = float(alpha_corr / max(1e-12, norm))
        b = float(beta_corr / max(1e-12, norm))
        base = cls._build_base_bell_state(a, b, phi_corr)

        gamma_c = float(np.clip(gamma_est, 0.0, 0.99))
        e0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - gamma_c)]], dtype=complex)
        e0_full = np.kron(e0, SIGMA_I)

        eff_states = {}
        for bp, u_a in PAULI_ENCODING_OPS.items():
            v_enc = np.kron(u_a, SIGMA_I) @ base
            v_eff = e0_full @ v_enc
            v_norm = np.linalg.norm(v_eff)
            eff_states[bp] = v_eff / max(1e-12, v_norm)

        return cls.build_pgm_povm(eff_states)

    def to_bell_circuit(self, bit_pair: str) -> QuantumCircuit:
        """
        Builds a 2-qubit Qiskit QuantumCircuit preparing |Phi+_asym> and applying
        Alice's single-trip Pauli encoding on qubit 0 (in big-endian / Qiskit qubit 1->0 convention).
        Note: Qiskit qubit ordering places qubit 1 as MSB; we encode Alice on qubit 1 (MSB)
        and Bob on qubit 0 (LSB) so statevector amplitudes match np.kron(A, B).
        """
        if bit_pair not in PAULI_ENCODING_OPS:
            raise ValueError(f"Invalid bit pair: {bit_pair}")
        qc = QuantumCircuit(2)
        theta = 2.0 * float(np.arccos(np.clip(self.alpha, -1.0, 1.0)))
        qc.ry(theta, 1)
        qc.p(self.phi, 1)
        qc.cx(1, 0)

        # Apply Alice's Pauli operator on qubit 1 (MSB -> matches np.kron(U_A, I))
        if bit_pair == "01":
            qc.x(1)
        elif bit_pair == "10":
            qc.z(1)
        elif bit_pair == "11":
            qc.z(1)
            qc.x(1)
        return qc

    def alice_encode(self, bit_pair: str) -> np.ndarray:
        """
        Alice applies local Pauli operation to qubit A:
        00 -> I, 01 -> sigma_x, 10 -> sigma_z, 11 -> sigma_x * sigma_z.
        Returns pure 4x4 two-qubit density matrix.
        """
        if bit_pair not in self.bell_states:
            raise ValueError(f"Invalid bit pair: {bit_pair}")
        v = self.bell_states[bit_pair].reshape(-1, 1)
        return v @ v.conj().T

    @staticmethod
    def evolve_pair_density_matrix(
        rho_orig: np.ndarray,
        channel: CPTPNoiseChannel,
    ) -> np.ndarray:
        """Full CPTP Kraus evolution of qubit A through the channel."""
        return channel.apply_channel_two_qubit(rho_orig, target_qubit=0)

    @staticmethod
    def evolve_pair_trajectory(
        rho_orig: np.ndarray,
        channel: CPTPNoiseChannel,
        rng: np.random.RandomState,
    ) -> Tuple[np.ndarray, bool]:
        """
        Quantum trajectory Kraus unraveling on qubit A:
        - Heralded amplitude-damping arrival (E0 no-jump vs E1 photon-loss jump)
        - Phase damping and depolarizing noise on surviving qubit
        - Intercept-resend eavesdropping event (prob mu)
        Returns: (rho_trajectory, amplitude_survived)
        """
        e0, e1 = channel.get_amplitude_damping_kraus()
        e0_full = np.kron(e0, SIGMA_I)
        rho_0 = e0_full @ rho_orig @ e0_full.conj().T
        p0 = float(np.clip(np.real(np.trace(rho_0)), 0.0, 1.0))

        if rng.rand() < p0:
            rho_t = rho_0 / max(1e-12, p0)
            amplitude_survived = True
        else:
            e1_full = np.kron(e1, SIGMA_I)
            rho_1 = e1_full @ rho_orig @ e1_full.conj().T
            p1 = float(np.real(np.trace(rho_1)))
            rho_t = rho_1 / max(1e-12, p1)
            amplitude_survived = False

        rho_t = channel.apply_kraus_list_two_qubit(rho_t, channel.get_phase_damping_kraus(), target_qubit=0)
        rho_t = channel.apply_kraus_list_two_qubit(rho_t, channel.get_depolarizing_kraus(), target_qubit=0)

        if channel.attack_intensity > 0.0 and rng.rand() < channel.attack_intensity:
            # Intercept-resend in random {Z, X} basis on qubit A
            if rng.rand() < 0.5:
                p_a = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
                p_b = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)
            else:
                p_a = 0.5 * np.array([[1.0, 1.0], [1.0, 1.0]], dtype=complex)
                p_b = 0.5 * np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=complex)
            rho_t = channel.apply_kraus_list_two_qubit(rho_t, [p_a, p_b], target_qubit=0)

        return 0.5 * (rho_t + rho_t.conj().T), amplitude_survived

    @staticmethod
    def decode_from_density_matrix(
        rho_noisy: np.ndarray,
        povm: Dict[str, np.ndarray],
        n_shots: int,
        rng: np.random.RandomState,
    ) -> str:
        """
        Genuine Born-rule POVM shot sampling from Tr(M_i rho_noisy).
        """
        keys = ["00", "01", "10", "11"]
        probs = np.array([max(0.0, float(np.real(np.trace(povm[k] @ rho_noisy)))) for k in keys], dtype=float)
        total = float(np.sum(probs))
        if total <= 1e-12:
            probs = np.full(4, 0.25, dtype=float)
        else:
            probs /= total

        shots = max(1, int(n_shots))
        counts = rng.multinomial(shots, probs)
        top_indices = np.flatnonzero(counts == counts.max())
        chosen = int(top_indices[0]) if len(top_indices) == 1 else int(rng.choice(top_indices))
        return keys[chosen]

    def transmit_and_decode(
        self,
        bit_pair: str,
        channel: CPTPNoiseChannel,
        n_shots: int = 1,
        rng: Optional[np.random.RandomState] = None,
        csnn_correction: Optional[Union[Tuple[float, float, float], Tuple[float, float, float, float]]] = None,
        trajectory: bool = False,
    ) -> Tuple[str, float, np.ndarray]:
        """
        Simulates transmission of Alice's qubit through the CPTP channel,
        followed by Bob's Born-rule POVM decoding (uncompensated or CSNN-calibrated).
        Returns: (decoded_bits, uhlmann_fidelity, noisy_density_matrix)
        """
        if rng is None:
            rng = np.random.RandomState()

        rho_orig = self.alice_encode(bit_pair)

        if trajectory:
            rho_noisy, _ = self.evolve_pair_trajectory(rho_orig, channel, rng)
        else:
            rho_noisy = self.evolve_pair_density_matrix(rho_orig, channel)

        if csnn_correction is not None:
            if len(csnn_correction) == 4:
                a_c, b_c, p_c, g_est = csnn_correction
            else:
                a_c, b_c, p_c = csnn_correction
                g_est = 0.0
            povm = self.build_csnn_calibrated_povm(a_c, b_c, p_c, gamma_est=g_est)
        else:
            povm = self.decoding_povm

        decoded = self.decode_from_density_matrix(rho_noisy, povm, n_shots=n_shots, rng=rng)
        fidelity = state_fidelity(rho_orig, rho_noisy)
        return decoded, fidelity, rho_noisy
