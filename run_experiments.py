"""
Full CLI Runner Executing Training, Benchmark Sweeps, and JSON Generation.
Execution entry point for Sambana & Ramana (IJETT 2025) reproduction framework.
"""

import sys
import os
import time

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from qac_csnn.config.parameters import SimulationConfig
from qac_csnn.analysis.benchmarks import QuantumBenchmarkEngine


def main():
    print("=" * 80)
    print(" QAC-CSNN QUANTUM KEY DISTRIBUTION SIMULATION ENGINE")
    print(" Reference: Sambana & Ramana, IJETT Vol. 73, Issue 7, pp. 562-582, 2025")
    print("=" * 80)

    start_time = time.time()
    config = SimulationConfig(
        n_qubits=1024,
        n_shots=2000,
        fidelity_threshold=0.95,
        qber_threshold=0.015,
    )

    print(f"\n[Configuration Loaded]")
    print(f"  • Block length (n): {config.n_qubits} qubits")
    print(f"  • Dual-basis POVM shots: {config.n_shots}")
    print(f"  • QBER abort threshold: {config.qber_threshold * 100:.1f}%")
    print(f"  • CSNN retransmission gate: F >= {config.fidelity_threshold}")
    print(f"  • Quantum channel: {config.quantum_channel_type}")
    print(f"  • Baseline amplitude (alpha, beta): ({config.alpha_baseline}, {config.beta_baseline})")

    results_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(results_dir, exist_ok=True)

    engine = QuantumBenchmarkEngine(config=config)
    summary = engine.execute_all_benchmarks(output_dir=results_dir)

    elapsed = time.time() - start_time
    print("\n" + "=" * 80)
    print(f" SIMULATION COMPLETED SUCCESSFULLY IN {elapsed:.2f} SECONDS")
    print(f" Results written to: {os.path.join(results_dir, 'experiment_summary.json')}")
    print("=" * 80)


if __name__ == "__main__":
    main()
