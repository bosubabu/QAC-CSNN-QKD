"""
QAC-CSNN: Enhanced Quantum Key Distribution Using Non-Symmetric Quantum Channels
and Super Dense Coding With Cascade Splitting Neural Networks.
Based on Sambana & Ramana, IJETT (2025).
"""

__version__ = "1.0.0"
__author__ = "Sambana & Ramana (IJETT 2025) / Reproduction Architecture"

from .config.parameters import SimulationConfig, ChannelNoiseConfig
from .quantum.asymmetric_state import AsymmetricQuantumState, CPTPNoiseChannel, state_fidelity
from .quantum.superdense_coding import AsymmetricSuperdenseCoding
from .model.csnn_network import CascadeSplittingNeuralNetwork
from .postprocessing.cascade import CascadeReconciler
from .postprocessing.privacy import PrivacyAmplificationAndVerification
from .analysis.benchmarks import QuantumBenchmarkEngine
from .analysis.plotter import PublicationPlotter

__all__ = [
    "SimulationConfig",
    "ChannelNoiseConfig",
    "AsymmetricQuantumState",
    "CPTPNoiseChannel",
    "state_fidelity",
    "AsymmetricSuperdenseCoding",
    "CascadeSplittingNeuralNetwork",
    "CascadeReconciler",
    "PrivacyAmplificationAndVerification",
    "QuantumBenchmarkEngine",
    "PublicationPlotter",
]
