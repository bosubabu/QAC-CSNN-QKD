"""
Baseline 1: Entanglement Purification Protocol with Quantum Neural Network (EPP + QNN).
Reference: Zhang et al. (2023) [13].
Simulates symmetric Bell state distribution, genuine 4-qubit bilateral CNOT BBPSSW
entanglement purification on density matrices, PyTorch QNN regression denoising,
Born-rule Bell decoding, Cascade reconciliation, and SHA-256/HMAC verification.
"""

from typing import Dict, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn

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


_CNOT_2Q = np.array([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
    [0.0, 0.0, 1.0, 0.0],
], dtype=complex)
_BILATERAL_CNOT = np.kron(_CNOT_2Q, _CNOT_2Q)


class _SimpleQNNRegressor(nn.Module):
    """Single-branch QNN denoising MLP for symmetric Bell state compensation (no Cascade splitting)."""

    def __init__(self, in_dim: int = 4, hidden: int = 16, out_dim: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EPPQNNBaseline:
    """
    Entanglement Purification and QNN [13].
    Uses symmetric Bell states |Phi+> = (|00> + |11>) / sqrt(2).
    Executes genuine 4-qubit BBPSSW purification on two noisy density-matrix copies,
    applies PyTorch QNN regression phase/amplitude compensation, and runs full
    Born-rule decoding + Cascade + SHA-256/HMAC post-processing.
    """

    def __init__(self, purification_rounds: int = 1, seed: int = 42):
        self.purification_rounds = purification_rounds
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        self.std_povm = AsymmetricSuperdenseCoding.build_pgm_povm(STANDARD_SYMMETRIC_BELL_STATES)
        self._qnn = self._train_qnn_denoiser(seed=seed)

    @staticmethod
    def _train_qnn_denoiser(seed: int = 42) -> _SimpleQNNRegressor:
        """Trains a lightweight QNN regressor on noisy symmetric Bell density parameters."""
        torch.manual_seed(seed)
        rng = np.random.RandomState(seed)
        model = _SimpleQNNRegressor(in_dim=4, hidden=16, out_dim=2)
        opt = torch.optim.Adam(model.parameters(), lr=0.01)

        phi_sym = np.array([1.0, 0.0, 0.0, 1.0], dtype=complex) / np.sqrt(2.0)
        rho_sym = np.outer(phi_sym, phi_sym.conj())

        xs, ys = [], []
        for _ in range(300):
            t = rng.uniform(0.78, 1.00)
            lam = rng.uniform(0.005, 0.05)
            p = rng.uniform(0.005, 0.05)
            mu = rng.uniform(0.0, 0.08)
            ch = CPTPNoiseChannel(t, lam, p, mu)
            rho_n = ch.apply_channel_two_qubit(rho_sym, target_qubit=0)
            # Observable features: [rho_00, rho_33, Re(rho_03), Im(rho_03)]
            xs.append([
                float(np.real(rho_n[0, 0])),
                float(np.real(rho_n[3, 3])),
                float(np.real(rho_n[0, 3])),
                float(np.imag(rho_n[0, 3])),
            ])
            ys.append([0.5, 0.5])  # Target ideal symmetric weights

        xt = torch.tensor(xs, dtype=torch.float32)
        yt = torch.tensor(ys, dtype=torch.float32)
        for _ in range(60):
            opt.zero_grad()
            loss = torch.mean((model(xt) - yt) ** 2)
            loss.backward()
            opt.step()
        model.eval()
        return model

    @staticmethod
    def bbpssw_purification_step(rho_2q: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Genuine 4-qubit BBPSSW recurrence on two identical noisy Bell copies:
        1. Form rho_A1B1 (x) rho_A2B2 and reorder to (A1, A2, B1, B2)
        2. Apply bilateral CNOT(A1->A2) (x) CNOT(B1->B2)
        3. Project target pair (A2, B2) onto |00><00| + |11><11| coincidence subspace
        Returns: (purified_2q_density_matrix, coincidence_yield_probability)
        """
        rho_4 = np.kron(rho_2q, rho_2q).reshape(2, 2, 2, 2, 2, 2, 2, 2)
        rho_4_reordered = np.transpose(rho_4, (0, 2, 1, 3, 4, 6, 5, 7)).reshape(16, 16)
        rho_after = _BILATERAL_CNOT @ rho_4_reordered @ _BILATERAL_CNOT.conj().T
        rho_t = rho_after.reshape(2, 2, 2, 2, 2, 2, 2, 2)

        rho_kept = rho_t[:, 0, :, 0, :, 0, :, 0].reshape(4, 4) + rho_t[:, 1, :, 1, :, 1, :, 1].reshape(4, 4)
        p_succ = float(np.clip(np.real(np.trace(rho_kept)), 1e-12, 1.0))
        rho_pur = 0.5 * (rho_kept + rho_kept.conj().T) / p_succ
        return rho_pur, p_succ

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
        Executes physical density-matrix simulation of EPP + QNN [13] over a full key block.
        """
        rng = np.random.RandomState(self.seed if seed is None else seed)
        lam = phase_damping_lambda if phase_damping_lambda is not None else (0.02 * (1.0 - transmittance) + 0.01 * attack_intensity)
        channel = CPTPNoiseChannel(
            transmittance=transmittance,
            phase_damping_lambda=lam,
            depolarizing_p=depolarizing_p,
            attack_intensity=attack_intensity,
        )

        # 1. Distribute symmetric Bell pairs & apply BBPSSW purification
        phi_sym = STANDARD_SYMMETRIC_BELL_STATES["00"]
        rho_ideal_base = np.outer(phi_sym, phi_sym.conj())
        rho_noisy_pair = channel.apply_channel_two_qubit(rho_ideal_base, target_qubit=0)

        rho_pur = rho_noisy_pair
        cumulative_yield = 1.0
        pairs_consumed_per_kept = 1.0
        for _ in range(self.purification_rounds):
            rho_pur, p_step = self.bbpssw_purification_step(rho_pur)
            cumulative_yield *= p_step
            pairs_consumed_per_kept *= 2.0

        # 2. QNN regression inference on purified state features
        feat = torch.tensor([[
            float(np.real(rho_pur[0, 0])),
            float(np.real(rho_pur[3, 3])),
            float(np.real(rho_pur[0, 3])),
            float(np.imag(rho_pur[0, 3])),
        ]], dtype=torch.float32)
        with torch.no_grad():
            qnn_pred = self._qnn(feat).numpy()[0]
        a_qnn = float(np.clip(abs(qnn_pred[0]), 0.1, 1.0))
        b_qnn = float(np.clip(abs(qnn_pred[1]), 0.1, 1.0))
        povm_qnn = AsymmetricSuperdenseCoding.build_csnn_calibrated_povm(a_qnn, b_qnn, 0.0, gamma_est=0.0)

        # 3. Alice encodes 2 bits per purified pair and Bob decodes via Born-rule shot sampling
        bps = ["00", "01", "10", "11"]
        encoded_rhos = {}
        ideal_rhos = {}
        fidelities_by_bp = {}
        for bp in bps:
            u = np.kron(PAULI_ENCODING_OPS[bp], SIGMA_I)
            ideal_rhos[bp] = u @ rho_ideal_base @ u.conj().T
            encoded_rhos[bp] = u @ rho_pur @ u.conj().T
            fidelities_by_bp[bp] = state_fidelity(ideal_rhos[bp], encoded_rhos[bp])

        n_pairs = n_qubits // 2
        shots_per_pair = max(1, int(round(n_shots / max(1, n_pairs))))
        alice_bits = rng.randint(0, 2, size=n_qubits)
        bob_bits = np.zeros(n_qubits, dtype=int)
        pair_fids = []

        for i in range(n_pairs):
            bp = f"{alice_bits[2 * i]}{alice_bits[2 * i + 1]}"
            dec = AsymmetricSuperdenseCoding.decode_from_density_matrix(
                encoded_rhos[bp], povm_qnn, n_shots=shots_per_pair, rng=rng
            )
            bob_bits[2 * i] = int(dec[0])
            bob_bits[2 * i + 1] = int(dec[1])
            pair_fids.append(fidelities_by_bp[bp])

        mean_fidelity = float(np.mean(pair_fids))
        qber = float(np.mean(alice_bits != bob_bits))
        aborted = (qber > qber_threshold)

        # 4. Cascade Error Reconciliation & SHA-256 / HMAC Verification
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

        eve_info_bits = float(n_qubits * binary_entropy(min(0.5, qber + 0.5 * attack_intensity)))
        _, alice_bytes = PrivacyAmplificationAndVerification.distill_secure_key(
            alice_bits, 256, leak_ec=leak_ec, eve_info_bits=eve_info_bits
        )
        _, bob_bytes = PrivacyAmplificationAndVerification.distill_secure_key(
            reconciled_bits, 256, leak_ec=leak_ec, eve_info_bits=eve_info_bits
        )
        mac_match, _, _ = PrivacyAmplificationAndVerification.verify_mac_tags(alice_bytes, bob_bytes)

        # 5. Information-theoretic Holevo capacity penalized by BBPSSW 2-pair cost & yield
        avg_rho = sum(encoded_rhos.values()) / 4.0
        chi_holevo = max(0.0, von_neumann_entropy(avg_rho) - sum(von_neumann_entropy(r) for r in encoded_rhos.values()) / 4.0)
        pair_rate_factor = cumulative_yield / pairs_consumed_per_kept
        leak_ratio = min(1.0, leak_ec / max(1, n_qubits))
        channel_capacity = float(max(0.0, (chi_holevo / 2.0) * pair_rate_factor * max(0.0, 1.0 - leak_ratio)))

        # 6. Physical security resilience (Devetak-Winter secret fraction weighted by state fidelity)
        eve_leak_frac = binary_entropy(min(0.5, qber + 0.5 * attack_intensity))
        security_resilience = float(max(0.0, mean_fidelity * (1.0 - eve_leak_frac)))

        # 7. Organic Key Extraction Success Rate (0 on session abort/EC fail/MAC fail, else net pair yield / 2)
        session_ok = (not aborted) and ec_success and mac_match
        success_rate = float(pair_rate_factor) if session_ok else 0.0

        return {
            "method": "Entanglement Purification and QNN [13]",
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
