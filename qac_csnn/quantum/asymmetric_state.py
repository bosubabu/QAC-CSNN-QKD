"""
Non-Symmetric Quantum State Preparation, Bloch Representation, and CPTP Kraus Noise Channels.
Governed by Equations (Section 4.1, 4.2) of Sambana & Ramana (IJETT 2025).
"""

import numpy as np
from typing import Tuple, List, Optional
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, DensityMatrix


# Fundamental Pauli matrices
SIGMA_I = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=complex)
SIGMA_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
SIGMA_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
SIGMA_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)


def binary_entropy(p: float) -> float:
    """Computes binary Shannon entropy H2(p) in bits."""
    if p <= 0.0 or p >= 1.0:
        return 0.0
    p = float(np.clip(p, 1e-12, 1.0 - 1e-12))
    return float(-p * np.log2(p) - (1.0 - p) * np.log2(1.0 - p))


def von_neumann_entropy(rho: np.ndarray) -> float:
    """Computes von Neumann entropy S(rho) = -Tr(rho log2 rho) via Hermitian eigh."""
    rho_h = 0.5 * (rho + rho.conj().T)
    vals = np.linalg.eigvalsh(rho_h)
    vals = vals[vals > 1e-12]
    if len(vals) == 0:
        return 0.0
    return float(-np.sum(vals * np.log2(vals)))


class AsymmetricQuantumState:
    """
    Non-symmetric single-qubit quantum state:
    |psi> = alpha |0> + beta * exp(i * phi) |1>
    derived from key-dependent integer pairs (k1, k2).
    """

    def __init__(self, k1: int = 3, k2: int = 2):
        if k1 <= 0 or k2 <= 0:
            raise ValueError(f"Key modulation integers (k1, k2) must be positive, got ({k1}, {k2}).")
        self.k1 = k1
        self.k2 = k2
        self.alpha, self.beta, self.phi = self._compute_parameters(k1, k2)
        self.state_vector = self._build_state_vector()

    @staticmethod
    def _compute_parameters(k1: int, k2: int) -> Tuple[float, float, float]:
        """
        Calculates non-symmetric state parameters:
        alpha = sqrt(k1 / (k1 + k2))
        beta = sqrt(k2 / (k1 + k2))
        phi = (pi / 2) * (k1 - k2) / (k1 + k2)
        """
        denom = float(k1 + k2)
        alpha = float(np.sqrt(k1 / denom))
        beta = float(np.sqrt(k2 / denom))
        phi = float((np.pi / 2.0) * float(k1 - k2) / denom)
        return alpha, beta, phi

    def _build_state_vector(self) -> np.ndarray:
        """Constructs normalized state vector in computational basis |0>, |1>."""
        coeff_0 = self.alpha
        coeff_1 = self.beta * np.exp(1j * self.phi)
        vec = np.array([coeff_0, coeff_1], dtype=complex)
        norm = np.linalg.norm(vec)
        return vec / norm

    def to_quantum_circuit(self) -> QuantumCircuit:
        """Builds a Qiskit QuantumCircuit preparing |psi> = alpha|0> + beta*e^(i*phi)|1>."""
        qc = QuantumCircuit(1)
        theta = 2.0 * float(np.arccos(np.clip(self.alpha, -1.0, 1.0)))
        qc.ry(theta, 0)
        qc.p(self.phi, 0)
        return qc

    @property
    def density_matrix(self) -> np.ndarray:
        """Returns density matrix rho = |psi><psi|."""
        v = self.state_vector.reshape(-1, 1)
        return v @ v.conj().T

    @property
    def holevo_capacity(self) -> float:
        """
        Holevo bound for asymmetric state superdense coding:
        chi = 1 + H2(alpha^2)
        """
        return 1.0 + binary_entropy(self.alpha ** 2)

    @property
    def helstrom_error_floor(self) -> float:
        """
        Optimal Helstrom discrimination error floor for non-orthogonal state separation:
        Pe = 0.5 * (1 - 2 * alpha * beta)
        """
        return 0.5 * (1.0 - 2.0 * self.alpha * self.beta)

    def bloch_coordinates(self) -> Tuple[float, float, float]:
        """
        Maps state to Cartesian coordinates on the Bloch sphere:
        x = Tr(rho * sigma_x), y = Tr(rho * sigma_y), z = Tr(rho * sigma_z)
        """
        rho = self.density_matrix
        x = float(np.real(np.trace(rho @ SIGMA_X)))
        y = float(np.real(np.trace(rho @ SIGMA_Y)))
        z = float(np.real(np.trace(rho @ SIGMA_Z)))
        return x, y, z


class CPTPNoiseChannel:
    """
    Completely Positive Trace-Preserving (CPTP) Kraus channel incorporating:
    - Amplitude damping (transmittance loss gamma = 1 - T)
    - Phase damping (decoherence lambda)
    - Depolarizing noise (isotropic error p)
    - Intercept-resend eavesdropping disturbance (exact CPTP Kraus operators)
    """

    def __init__(
        self,
        transmittance: float = 1.0,
        phase_damping_lambda: float = 0.0,
        depolarizing_p: float = 0.0,
        attack_intensity: float = 0.0,
    ):
        self.transmittance = float(np.clip(transmittance, 0.0, 1.0))
        self.gamma = 1.0 - self.transmittance
        self.phase_damping_lambda = float(np.clip(phase_damping_lambda, 0.0, 1.0))
        self.depolarizing_p = float(np.clip(depolarizing_p, 0.0, 1.0))
        self.attack_intensity = float(np.clip(attack_intensity, 0.0, 1.0))

    def get_amplitude_damping_kraus(self) -> List[np.ndarray]:
        """
        Asymmetric amplitude damping Kraus operators:
        E0 = [[1, 0], [0, sqrt(1 - gamma)]]
        E1 = [[0, sqrt(gamma)], [0, 0]]
        """
        e0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - self.gamma)]], dtype=complex)
        e1 = np.array([[0.0, np.sqrt(self.gamma)], [0.0, 0.0]], dtype=complex)
        return [e0, e1]

    def get_phase_damping_kraus(self) -> List[np.ndarray]:
        """
        Phase damping (dephasing) Kraus operators:
        K0 = [[1, 0], [0, sqrt(1 - lambda)]]
        K1 = [[0, 0], [0, sqrt(lambda)]]
        """
        lam = self.phase_damping_lambda
        k0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - lam)]], dtype=complex)
        k1 = np.array([[0.0, 0.0], [0.0, np.sqrt(lam)]], dtype=complex)
        return [k0, k1]

    def get_depolarizing_kraus(self) -> List[np.ndarray]:
        """
        Depolarizing Kraus operators:
        D0 = sqrt(1 - 3p/4) * I
        D1 = sqrt(p/4) * sigma_x
        D2 = sqrt(p/4) * sigma_y
        D3 = sqrt(p/4) * sigma_z
        """
        p = self.depolarizing_p
        d0 = np.sqrt(max(0.0, 1.0 - 0.75 * p)) * SIGMA_I
        d1 = np.sqrt(0.25 * p) * SIGMA_X
        d2 = np.sqrt(0.25 * p) * SIGMA_Y
        d3 = np.sqrt(0.25 * p) * SIGMA_Z
        return [d0, d1, d2, d3]

    def get_eavesdropping_kraus(self) -> List[np.ndarray]:
        """
        Exact CPTP intercept-resend eavesdropping Kraus operators in random {Z, X} bases:
        A0 = sqrt(1 - mu) * I
        A1 = sqrt(mu / 2) * |0><0|
        A2 = sqrt(mu / 2) * |1><1|
        A3 = sqrt(mu / 2) * |+><+|
        A4 = sqrt(mu / 2) * |-><-|
        Satisfies sum_k A_k^dagger A_k = I identically.
        """
        mu = self.attack_intensity
        a0 = np.sqrt(max(0.0, 1.0 - mu)) * SIGMA_I
        c = np.sqrt(0.5 * mu)
        p_0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
        p_1 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)
        p_plus = 0.5 * np.array([[1.0, 1.0], [1.0, 1.0]], dtype=complex)
        p_minus = 0.5 * np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=complex)
        return [a0, c * p_0, c * p_1, c * p_plus, c * p_minus]

    @staticmethod
    def verify_kraus_completeness(kraus_ops: List[np.ndarray], tol: float = 1e-10) -> bool:
        """Checks trace preservation completeness: sum_k E_k^dagger E_k == I."""
        dim = kraus_ops[0].shape[0]
        total = sum(E.conj().T @ E for E in kraus_ops)
        return bool(np.allclose(total, np.eye(dim, dtype=complex), atol=tol))

    def apply_kraus_list_two_qubit(
        self,
        rho_4x4: np.ndarray,
        kraus_ops: List[np.ndarray],
        target_qubit: int = 0,
    ) -> np.ndarray:
        """Applies single-qubit Kraus map on qubit 0 (A) or qubit 1 (B) of a 2-qubit density matrix."""
        rho_out = np.zeros((4, 4), dtype=complex)
        for E in kraus_ops:
            op = np.kron(E, SIGMA_I) if target_qubit == 0 else np.kron(SIGMA_I, E)
            rho_out += op @ rho_4x4 @ op.conj().T
        return 0.5 * (rho_out + rho_out.conj().T)

    def apply_channel(self, rho_in: np.ndarray) -> np.ndarray:
        """
        Applies sequential CPTP Kraus maps to a single-qubit density matrix:
        rho -> Eve(Depol(Phase(Amp(rho))))
        """
        rho = rho_in.copy()

        for kraus_list in (
            self.get_amplitude_damping_kraus(),
            self.get_phase_damping_kraus(),
            self.get_depolarizing_kraus(),
            self.get_eavesdropping_kraus(),
        ):
            rho = sum(E @ rho @ E.conj().T for E in kraus_list)

        return 0.5 * (rho + rho.conj().T)

    def apply_channel_two_qubit(self, rho_4x4: np.ndarray, target_qubit: int = 0) -> np.ndarray:
        """
        Applies sequential CPTP Kraus maps to one qubit of a 2-qubit density matrix.
        """
        rho = rho_4x4.copy()
        for kraus_list in (
            self.get_amplitude_damping_kraus(),
            self.get_phase_damping_kraus(),
            self.get_depolarizing_kraus(),
            self.get_eavesdropping_kraus(),
        ):
            rho = self.apply_kraus_list_two_qubit(rho, kraus_list, target_qubit=target_qubit)
        return rho

    @staticmethod
    def extract_distorted_parameters(rho: np.ndarray) -> Tuple[float, float, float]:
        """
        Estimates effective distorted amplitude and phase parameters from single-qubit density matrix:
        rho_00 ~ alpha_tilde^2
        rho_11 ~ beta_tilde^2
        rho_01 ~ alpha_tilde * beta_tilde * exp(-i * phi_tilde)
        """
        rho_00 = max(0.0, float(np.real(rho[0, 0])))
        rho_11 = max(0.0, float(np.real(rho[1, 1])))
        alpha_tilde = float(np.sqrt(rho_00))
        beta_tilde = float(np.sqrt(rho_11))

        off_diag = rho[0, 1]
        phi_tilde = -float(np.angle(off_diag)) if abs(off_diag) > 1e-8 else 0.0

        return alpha_tilde, beta_tilde, phi_tilde


def partial_trace_b(rho_4x4: np.ndarray) -> np.ndarray:
    """
    Computes partial trace over subsystem B for a 4x4 two-qubit density matrix rho_AB:
    rho_A = Tr_B(rho_AB)
    """
    return np.array([
        [rho_4x4[0, 0] + rho_4x4[1, 1], rho_4x4[0, 2] + rho_4x4[1, 3]],
        [rho_4x4[2, 0] + rho_4x4[3, 1], rho_4x4[2, 2] + rho_4x4[3, 3]],
    ], dtype=complex)


def state_fidelity(rho_a: np.ndarray, rho_b: np.ndarray) -> float:
    """
    Computes Uhlmann quantum state fidelity between two density matrices:
    F(rho, sigma) = (Tr sqrt(sqrt(rho) sigma sqrt(rho)))^2
    Uses singular-safe Hermitian eigendecomposition (np.linalg.eigh) with zero LinAlgWarning.
    """
    rho_a_h = 0.5 * (rho_a + rho_a.conj().T)
    rho_b_h = 0.5 * (rho_b + rho_b.conj().T)

    vals_a, vecs_a = np.linalg.eigh(rho_a_h)
    vals_a = np.clip(vals_a, 0.0, None)
    sqrt_rho_a = vecs_a @ np.diag(np.sqrt(vals_a)) @ vecs_a.conj().T

    inner = sqrt_rho_a @ rho_b_h @ sqrt_rho_a
    inner_h = 0.5 * (inner + inner.conj().T)
    vals_inner, _ = np.linalg.eigh(inner_h)
    vals_inner = np.clip(vals_inner, 0.0, None)
    fidelity = float(np.sum(np.sqrt(vals_inner)) ** 2)
    return float(np.clip(fidelity, 0.0, 1.0))
