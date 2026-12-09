# QAC-CSNN-QKD: Enhanced Quantum Key Distribution Using Non-Symmetric Quantum Channels and Superdense Coding with Cascade Splitting Neural Networks

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Qiskit](https://img.shields.io/badge/Qiskit-1.0%2B-6929C4.svg)](https://qiskit.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/Unit%20Tests-9%2F9%20Passing-brightgreen.svg)](#2-verify-the-physics--model-test-suite)

Official reproducible research codebase for **Enhanced Quantum Key Distribution Using Non-Symmetric Quantum Channels and Superdense Coding with Cascade Splitting Neural Networks (QAC-CSNN)**. All physical metrics, neural network training trajectories, error-reconciliation curves, paired statistical hypothesis tests, and 300-DPI figures are generated organically from density-matrix and circuit simulations without hardcoded target tables.

---

## Key Contributions

1. **Key-Dependent Non-Symmetric State Modulation (`qac_csnn/quantum/asymmetric_state.py`)**: Replaces predictable 50/50 symmetric state alphabets with integer-pair modulated asymmetric states $(\alpha, \beta, \phi)$ satisfying $\vert{}\alpha\vert{}^2 + \vert{}\beta\vert{}^2 = 1$, neutralizing Photon Number Splitting (PNS) and symmetric state-discrimination attacks.
2. **Single-Trip Asymmetric Superdense Coding & CSNN-Calibrated POVM (`qac_csnn/quantum/superdense_coding.py`)**: Encodes 2 classical bits per qubit in a single forward transit—eliminating the quadratic $T^2$ fiber loss penalty of two-way superdense coding—and decodes via Born-rule multinomial sampling ($2,000$ shots/block) aligned to real-time neural estimates.
3. **3-Layer Cascade Splitting Neural Network (`qac_csnn/model/csnn_network.py`)**: Decouples radial amplitude recovery (`AmplitudeSubnet`) from angular phase distortion compensation (`PhaseSubnet`) after Euclidean normalization, trained with Adam + `ReduceLROnPlateau` ($\Delta \mathcal{L} < 10^{-4}$) and enforcing a strict $F \ge 0.95$ block retransmission gate.
4. **Multi-Pass Cascade Backtracking & Cryptographic Post-Processing (`qac_csnn/postprocessing/`)**: Enforces a $1.5\%$ QBER abort gate, performs multi-pass bisection with cross-pass backtracking and 6-round BICONF verification, and distills keys via leakage-aware SHA-256 privacy amplification and HMAC-SHA256 authentication.
5. **First-Principles Comparative Baselines (`qac_csnn/baselines/`)**: Benchmarks against 4-qubit bilateral-CNOT BBPSSW Entanglement Purification + QNN (`epp_qnn.py`), sequential forward/return Two-Way Superdense Coding (`two_way_sdc.py`), and 25%-CHSH Device-Independent QSDC (`di_qsdc.py`).

---

## Repository Structure

```text
QAC-CSNN-QKD/
├── qac_csnn/
│   ├── config/
│   │   └── parameters.py          # Table 10 operational & physical parameters
│   ├── quantum/
│   │   ├── asymmetric_state.py    # Non-symmetric state modulation & CPTP Kraus channels
│   │   └── superdense_coding.py   # Single-trip asymmetric SDC & CSNN-calibrated POVM
│   ├── model/
│   │   └── csnn_network.py        # 3-layer PyTorch Cascade Splitting Neural Network
│   ├── postprocessing/
│   │   ├── cascade.py             # Multi-pass Cascade reconciliation + backtracking + BICONF
│   │   └── privacy.py             # Leakage-aware SHA-256 privacy amplification & HMAC
│   ├── baselines/
│   │   ├── epp_qnn.py             # 4-qubit BBPSSW purification + PyTorch QNN denoiser
│   │   ├── two_way_sdc.py         # Bidirectional T^2 two-way superdense coding
│   │   └── di_qsdc.py             # CHSH Bell-test Device-Independent QSDC
│   └── analysis/
│       └── statistics.py          # 95% confidence intervals & paired Student's t-tests
├── tests/
│   └── test_physics.py            # 9 strict unit tests covering physics, CSNN & Cascade
├── results/                       # 22 generated CSV datasets & statistical summaries
├── figures/                       # 10 publication-ready 300-DPI PNG figures
├── run_experiments.py             # 30-seed Monte Carlo campaign runner
├── generate_figures.py            # Automated 300-DPI figure generator
└── requirements.txt               # Cross-platform Python dependencies
