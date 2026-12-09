"""
Parameters and Configuration Module for QAC-CSNN Simulation.
Matches Table 10 simulation parameters from Sambana & Ramana (IJETT 2025).
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Dict
import numpy as np


@dataclass
class SimulationConfig:
    """
    Simulation parameters conforming to Table 10 of the source publication.
    """
    # Table 10 Parameters
    simulation_tool: str = "Python/NumPy/PyTorch"
    quantum_channel_type: str = "Non-symmetric"
    encoding_basis: str = "Computational and Diagonal"
    alpha_baseline: float = 0.707
    beta_baseline: float = 0.707
    qber_threshold: float = 0.015       # 1.5% abort threshold
    n_qubits: int = 1024                # Block length
    error_correction_protocol: str = "Cascade Protocol"
    privacy_amplification: str = "SHA-256"
    convergence_criterion: float = 1e-4

    # Experimental execution controls
    n_shots: int = 2000                 # Dual-basis POVM shots per round
    fidelity_threshold: float = 0.95    # CSNN retransmission gate (F >= 0.95)
    n_monte_carlo_seeds: int = 30       # Monte Carlo trials per sweep point
    random_seed: int = 42

    # Bit-pair to (k1, k2) integer mapping from Section 4.2.2 & Table 2
    # 00 -> (3, 2)
    # 01 -> (2, 3)
    # 10 -> (4, 1)
    # 11 -> (1, 4)
    key_mapping: Dict[str, Tuple[int, int]] = field(default_factory=lambda: {
        "00": (3, 2),
        "01": (2, 3),
        "10": (4, 1),
        "11": (1, 4),
    })

    # Benchmark sweep grids (Tables 11 to 25)
    range_grid: List[float] = field(default_factory=lambda: [0.90, 0.92, 0.94, 0.96, 0.98, 1.00])
    security_levels: List[str] = field(default_factory=lambda: ["Low", "Medium", "High"])
    integrity_grid: List[float] = field(default_factory=lambda: [0.80, 0.84, 0.88, 0.92, 0.96, 1.00])


@dataclass
class ChannelNoiseConfig:
    """
    CPTP Kraus noise channel configuration.
    """
    amplitude_damping_gamma: float = 0.05
    phase_damping_lambda: float = 0.03
    depolarizing_p: float = 0.02
    eavesdropping_attack_intensity: float = 0.0  # Eve disturbance parameter [0, 1]
