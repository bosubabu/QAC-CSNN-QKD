"""
Automated Unit Test Suite for Quantum Physics, CSNN, Cascade Reconciliation,
Baselines, and Statistical Significance (N = 30 Monte Carlo Seeds).
Tests physical invariants rather than hardcoded target numbers.
"""

import os
import sys
import tempfile
import unittest
import warnings
import numpy as np
from scipy import stats
from scipy.linalg import LinAlgWarning
from qiskit.quantum_info import Statevector, DensityMatrix

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from qac_csnn.config.parameters import SimulationConfig
from qac_csnn.quantum.asymmetric_state import (
    AsymmetricQuantumState,
    CPTPNoiseChannel,
    state_fidelity,
    binary_entropy,
    SIGMA_I,
)
from qac_csnn.quantum.superdense_coding import AsymmetricSuperdenseCoding
from qac_csnn.model.csnn_network import CascadeSplittingNeuralNetwork
from qac_csnn.postprocessing.cascade import CascadeReconciler
from qac_csnn.postprocessing.privacy import PrivacyAmplificationAndVerification
from qac_csnn.baselines.epp_qnn import EPPQNNBaseline
from qac_csnn.baselines.two_way_sdc import TwoWaySDCBaseline
from qac_csnn.baselines.di_qsdc import DIQSDCBaseline
from qac_csnn.analysis.benchmarks import QuantumBenchmarkEngine


class TestQuantumPhysicsInvariants(unittest.TestCase):
    """Verifies core quantum mechanical invariants, CPTP completeness, and Qiskit alignment."""

    def test_state_normalization_and_qiskit_circuit_equivalence(self):
        """Checks |alpha|^2 + |beta|^2 == 1, Bloch sphere bounds, and Qiskit Statevector agreement."""
        cfg = SimulationConfig()
        for k1, k2 in cfg.key_mapping.values():
            state = AsymmetricQuantumState(k1, k2)
            self.assertAlmostEqual(state.alpha**2 + state.beta**2, 1.0, places=10)

            rho = state.density_matrix
            self.assertAlmostEqual(float(np.real(np.trace(rho))), 1.0, places=10)
            self.assertTrue(np.allclose(rho, rho.conj().T))
            self.assertTrue(np.all(np.linalg.eigvalsh(rho) >= -1e-12))

            x, y, z = state.bloch_coordinates()
            self.assertAlmostEqual(np.sqrt(x**2 + y**2 + z**2), 1.0, places=7)

            # Verify Holevo and Helstrom theoretical bounds
            self.assertGreaterEqual(state.holevo_capacity, 1.0)
            self.assertLessEqual(state.holevo_capacity, 2.0)
            self.assertGreaterEqual(state.helstrom_error_floor, 0.0)
            self.assertLess(state.helstrom_error_floor, 0.5)

            # Qiskit circuit equivalence
            qc = state.to_quantum_circuit()
            sv_qiskit = Statevector.from_instruction(qc).data
            overlap = abs(np.vdot(sv_qiskit, state.state_vector)) ** 2
            self.assertAlmostEqual(float(overlap), 1.0, places=10)

    def test_bell_state_orthogonality_and_povm_completeness(self):
        """
        Checks exact mutual orthonormality for symmetric Bell states,
        parity-subspace orthogonality & overlap relation for asymmetric Bell states,
        Qiskit Bell circuit equivalence, and Square-Root POVM completeness sum M_i = I_4.
        """
        # 1. Symmetric Bell basis: exact mutual orthogonality
        sdc_sym = AsymmetricSuperdenseCoding(alpha=1.0 / np.sqrt(2.0), beta=1.0 / np.sqrt(2.0), phi=0.0)
        keys = ["00", "01", "10", "11"]
        for i, ki in enumerate(keys):
            for j, kj in enumerate(keys):
                inner = abs(np.vdot(sdc_sym.bell_states[ki], sdc_sym.bell_states[kj]))
                expected = 1.0 if i == j else 0.0
                self.assertAlmostEqual(float(inner), expected, places=10)

        # 2. Asymmetric Bell basis: inter-parity orthogonality, intra-parity overlap |alpha^2 - beta^2|
        st = AsymmetricQuantumState(3, 2)
        sdc_asym = AsymmetricSuperdenseCoding(alpha=st.alpha, beta=st.beta, phi=st.phi)
        self.assertAlmostEqual(float(abs(np.vdot(sdc_asym.bell_states["00"], sdc_asym.bell_states["01"]))), 0.0, places=10)
        self.assertAlmostEqual(float(abs(np.vdot(sdc_asym.bell_states["00"], sdc_asym.bell_states["11"]))), 0.0, places=10)
        self.assertAlmostEqual(
            float(abs(np.vdot(sdc_asym.bell_states["00"], sdc_asym.bell_states["10"]))),
            abs(st.alpha**2 - st.beta**2),
            places=10,
        )

        # Qiskit 2-qubit Bell encoding circuit agreement
        for bp in keys:
            dm_qiskit = DensityMatrix.from_instruction(sdc_asym.to_bell_circuit(bp)).data
            dm_numpy = sdc_asym.alice_encode(bp)
            self.assertTrue(np.allclose(dm_qiskit, dm_numpy, atol=1e-10))

        # Square-Root POVM completeness sum_i M_i == I_4 and positive semidefiniteness
        povm_sum = sum(sdc_asym.decoding_povm[k] for k in keys)
        self.assertTrue(np.allclose(povm_sum, np.eye(4, dtype=complex), atol=1e-10))
        for k in keys:
            vals = np.linalg.eigvalsh(sdc_asym.decoding_povm[k])
            self.assertTrue(np.all(vals >= -1e-10))

    def test_cptp_kraus_completeness_and_singular_safe_fidelity(self):
        """Verifies sum_k E_k^dagger E_k == I for all Kraus maps and 0 LinAlgWarning in fidelity."""
        chan = CPTPNoiseChannel(
            transmittance=0.82,
            phase_damping_lambda=0.04,
            depolarizing_p=0.03,
            attack_intensity=0.06,
        )
        for k_ops in (
            chan.get_amplitude_damping_kraus(),
            chan.get_phase_damping_kraus(),
            chan.get_depolarizing_kraus(),
            chan.get_eavesdropping_kraus(),
        ):
            self.assertTrue(chan.verify_kraus_completeness(k_ops))

        rho_in = AsymmetricQuantumState(3, 2).density_matrix
        rho_out = chan.apply_channel(rho_in)
        self.assertAlmostEqual(float(np.real(np.trace(rho_out))), 1.0, places=10)
        self.assertTrue(np.all(np.linalg.eigvalsh(rho_out) >= -1e-10))

        # Singular-safe Hermitian Uhlmann fidelity on rank-1 pure states must emit zero LinAlgWarning
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            f_same = state_fidelity(rho_in, rho_in)
            f_noisy = state_fidelity(rho_in, rho_out)
            linalg_warns = [w for w in caught if issubclass(w.category, LinAlgWarning)]
            self.assertEqual(len(linalg_warns), 0)
        self.assertAlmostEqual(f_same, 1.0, places=7)
        self.assertGreater(f_noisy, 0.0)
        self.assertLessEqual(f_noisy, 1.0)

    def test_superdense_coding_noiseless_decoding(self):
        """Ideal channel decodes all 4 bit pairs with 100% accuracy and fidelity 1.0."""
        sdc = AsymmetricSuperdenseCoding(alpha=1.0 / np.sqrt(2.0), beta=1.0 / np.sqrt(2.0), phi=0.0)
        chan_ideal = CPTPNoiseChannel(transmittance=1.0, phase_damping_lambda=0.0, depolarizing_p=0.0, attack_intensity=0.0)
        rng = np.random.RandomState(42)

        for bp in ["00", "01", "10", "11"]:
            decoded_bp, fid, _ = sdc.transmit_and_decode(bp, chan_ideal, n_shots=1, rng=rng)
            self.assertEqual(decoded_bp, bp)
            self.assertAlmostEqual(fid, 1.0, places=6)


class TestCSNNAndPostProcessing(unittest.TestCase):
    """Verifies PyTorch CSNN training convergence, Cascade reconciliation, and SHA-256/HMAC."""

    def test_csnn_convergence_and_weights_roundtrip(self):
        """Checks 3-layer CSNN loss reduction, Delta L < 1e-4 convergence, and serialization."""
        engine = QuantumBenchmarkEngine(SimulationConfig(n_qubits=256, n_shots=500, n_monte_carlo_seeds=3))
        train_data = engine.generate_training_data(n_samples=600)
        history = engine.csnn.train_network(
            train_data,
            epochs=200,
            batch_size=64,
            lr=0.008,
            convergence_criterion=1e-4,
        )
        self.assertGreater(len(history), 30)
        self.assertLess(history[-1], history[0] * 0.25)
        self.assertLess(engine.csnn.delta_loss_history[-1], 1e-4)

        a_c, b_c, p_c = engine.csnn.predict(0.77, 0.63)
        self.assertAlmostEqual(a_c**2 + b_c**2, 1.0, places=5)

        with tempfile.TemporaryDirectory() as tmpdir:
            wpath = os.path.join(tmpdir, "weights.json")
            engine.csnn.save_weights(wpath)
            csnn_loaded = CascadeSplittingNeuralNetwork(hidden_dim=32, seed=99)
            csnn_loaded.load_weights(wpath)
            a2, b2, p2 = csnn_loaded.predict(0.77, 0.63)
            self.assertAlmostEqual(a_c, a2, places=6)
            self.assertAlmostEqual(b_c, b2, places=6)
            self.assertAlmostEqual(p_c, p2, places=6)

    def test_cascade_parity_reconciliation_and_qber_abort(self):
        """Checks Cascade corrects injected errors respecting Shannon limit and enforces 1.5% QBER abort."""
        reconciler = CascadeReconciler(max_passes=6, seed=42)
        n_bits = 1024
        rng = np.random.RandomState(42)

        alice_bits = rng.randint(0, 2, size=n_bits)
        bob_bits = alice_bits.copy()
        n_err = 12
        err_idx = rng.choice(n_bits, size=n_err, replace=False)
        bob_bits[err_idx] = 1 - bob_bits[err_idx]

        q_est = n_err / n_bits
        bob_corr, success, leak_ec, f_eff = reconciler.reconcile(alice_bits, bob_bits, estimated_qber=q_est)
        self.assertTrue(success)
        self.assertEqual(int(np.sum(alice_bits != bob_corr)), 0)
        shannon_min = n_bits * binary_entropy(q_est)
        self.assertGreaterEqual(leak_ec, shannon_min * 0.99)
        self.assertGreaterEqual(f_eff, 0.99)

        # Verify strict 1.5% QBER abort cutoff under heavy adversarial intercept-resend
        cfg = SimulationConfig(n_qubits=512, n_shots=1000, qber_threshold=0.015)
        engine = QuantumBenchmarkEngine(cfg)
        engine.train_csnn(epochs=80)
        res_attack = engine.simulate_qac_csnn_round(
            transmittance=0.85,
            depolarizing_p=0.08,
            attack_intensity=0.35,
            n_bits=512,
            seed=42,
        )
        self.assertGreater(res_attack["qber"], 0.015)
        self.assertEqual(res_attack["aborted"], 1.0)
        self.assertEqual(res_attack["success_rate"], 0.0)

    def test_privacy_amplification_and_hmac(self):
        """Checks SHA-256 compression and HMAC authentication tags."""
        key_a = np.array([1, 0, 1, 1] * 64)
        key_b_match = key_a.copy()
        key_b_diff = key_a.copy()
        key_b_diff[7] = 1 - key_b_diff[7]

        _, bytes_a = PrivacyAmplificationAndVerification.distill_secure_key(key_a, 256, leak_ec=50, eve_info_bits=10)
        _, bytes_b1 = PrivacyAmplificationAndVerification.distill_secure_key(key_b_match, 256, leak_ec=50, eve_info_bits=10)
        _, bytes_b2 = PrivacyAmplificationAndVerification.distill_secure_key(key_b_diff, 256, leak_ec=50, eve_info_bits=10)

        match_ok, mac_a, mac_b1 = PrivacyAmplificationAndVerification.verify_mac_tags(bytes_a, bytes_b1)
        self.assertTrue(match_ok)
        self.assertEqual(mac_a, mac_b1)

        mismatch_ok, _, mac_b2 = PrivacyAmplificationAndVerification.verify_mac_tags(bytes_a, bytes_b2)
        self.assertFalse(mismatch_ok)
        self.assertNotEqual(mac_a, mac_b2)


class TestBaselinesAndStatisticalSignificance(unittest.TestCase):
    """Verifies live baseline physics invariants and N=30 statistical significance (p < 0.01)."""

    def test_baseline_physical_invariants(self):
        """Checks T^2 round-trip degradation, BBPSSW purification yield, and CHSH violation overhead."""
        tw = TwoWaySDCBaseline(seed=42)
        res_tw_high = tw.evaluate(transmittance=1.0, depolarizing_p=0.01, attack_intensity=0.005, n_qubits=256)
        res_tw_low = tw.evaluate(transmittance=0.80, depolarizing_p=0.02, attack_intensity=0.01, n_qubits=256)
        self.assertGreater(res_tw_high["fidelity"], res_tw_low["fidelity"])
        self.assertGreater(res_tw_high["channel_capacity"], res_tw_low["channel_capacity"])

        epp = EPPQNNBaseline(purification_rounds=1, seed=42)
        res_epp = epp.evaluate(transmittance=0.84, depolarizing_p=0.02, attack_intensity=0.01, n_qubits=256)
        # BBPSSW consumes 2 pairs per purified pair -> capacity < 0.50
        self.assertLess(res_epp["channel_capacity"], 0.50)
        self.assertGreater(res_epp["fidelity"], 0.90)

        di = DIQSDCBaseline(chsh_overhead=0.25, seed=42)
        res_di = di.evaluate(transmittance=0.92, depolarizing_p=0.015, attack_intensity=0.005, n_qubits=256)
        self.assertGreater(res_di["s_chsh"], 2.0)
        self.assertLessEqual(res_di["s_chsh"], 2.0 * np.sqrt(2.0) + 0.15)
        self.assertLessEqual(res_di["success_rate"], 0.75 + 1e-6)

    def test_monte_carlo_statistical_significance_p_lt_001(self):
        """
        Runs N = 30 paired Monte Carlo trials comparing Proposed QAC-CSNN against
        EPP+QNN [13], Two-Way SDC [15], and DI-QSDC [18], asserting p < 0.01 superiority.
        """
        cfg = SimulationConfig(n_qubits=1024, n_shots=2000, n_monte_carlo_seeds=30)
        engine = QuantumBenchmarkEngine(cfg)
        engine.train_csnn(epochs=120)

        agg = engine._run_monte_carlo_point(
            transmittance=0.88,
            depolarizing_p=0.016,
            attack_intensity=0.01,
            n_seeds=30,
            base_seed_offset=777,
        )

        # Proposed Method must beat all 3 baselines in channel capacity and extraction success rate with p < 0.01
        prop_cap = np.asarray(agg["Proposed Method"]["raw"]["channel_capacity"])
        prop_succ = np.asarray(agg["Proposed Method"]["raw"]["key_extraction_success_rate"])
        prop_fid = np.asarray(agg["Proposed Method"]["raw"]["fidelity"])

        for base in [
            "Entanglement Purification and QNN [13]",
            "Two-Way Superdense Coding [15]",
            "High-Capacity DI-QSDC [18]",
        ]:
            base_cap = np.asarray(agg[base]["raw"]["channel_capacity"])
            t_cap, p_cap = stats.ttest_rel(prop_cap, base_cap)
            self.assertGreater(float(np.mean(prop_cap)), float(np.mean(base_cap)))
            self.assertLess(float(p_cap), 0.01, msg=f"Capacity p={p_cap} vs {base}")

            base_succ = np.asarray(agg[base]["raw"]["key_extraction_success_rate"])
            t_succ, p_succ = stats.ttest_rel(prop_succ, base_succ)
            self.assertGreater(float(np.mean(prop_succ)), float(np.mean(base_succ)))
            self.assertLess(float(p_succ), 0.01, msg=f"Success rate p={p_succ} vs {base}")

        # Proposed Method fidelity vs Two-Way SDC and DI-QSDC (p < 0.01)
        for base in ["Two-Way Superdense Coding [15]", "High-Capacity DI-QSDC [18]"]:
            base_fid = np.asarray(agg[base]["raw"]["fidelity"])
            _, p_fid = stats.ttest_rel(prop_fid, base_fid)
            self.assertGreater(float(np.mean(prop_fid)), float(np.mean(base_fid)))
            self.assertLess(float(p_fid), 0.01, msg=f"Fidelity p={p_fid} vs {base}")


if __name__ == "__main__":
    unittest.main()
