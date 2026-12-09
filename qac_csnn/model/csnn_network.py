"""
Cascade Splitting Neural Network (CSNN) Architecture & PyTorch Optimization Engine.
Implements the 3-layer decoupled parallel amplitude and phase subnets described
in Section 4.4 and Section 5 of Sambana & Ramana (IJETT 2025).
"""

import json
import os
from typing import Tuple, List, Optional
import numpy as np
import torch
import torch.nn as nn


class AmplitudeSubnet(nn.Module):
    """
    3-Layer Parallel Amplitude Sub-Network:
    Input (2) -> Linear -> ReLU -> Linear -> ReLU -> Linear -> Output (alpha', beta').
    """

    def __init__(self, in_features: int = 2, hidden_dim: int = 32, out_features: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PhaseSubnet(nn.Module):
    """
    3-Layer Parallel Phase Sub-Network:
    Input (2) -> Linear -> ReLU -> Linear -> ReLU -> Linear -> Output (phi').
    """

    def __init__(self, in_features: int = 2, hidden_dim: int = 32, out_features: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CascadeSplittingNeuralNetwork:
    """
    3-Layer Cascade Splitting Neural Network (CSNN):
    Accepts raw distorted state coefficients [alpha_tilde, beta_tilde]^T,
    normalizes them, splits into decoupled parallel PyTorch amplitude and phase subnets,
    and outputs reconstructed (alpha', beta', phi').
    """

    def __init__(self, hidden_dim: int = 32, seed: int = 42):
        self.hidden_dim = hidden_dim
        self.seed = seed
        torch.manual_seed(seed)
        np.random.seed(seed)

        self.amp_subnet = AmplitudeSubnet(in_features=2, hidden_dim=hidden_dim, out_features=2)
        self.phase_subnet = PhaseSubnet(in_features=2, hidden_dim=hidden_dim, out_features=1)
        self._optimizer: Optional[torch.optim.Optimizer] = None
        self.step_count = 0
        self.training_loss_history: List[float] = []
        self.delta_loss_history: List[float] = []

    @staticmethod
    def preprocess_input(alpha_tilde: np.ndarray, beta_tilde: np.ndarray) -> np.ndarray:
        """
        Data Preprocessing (Section 5):
        alpha_norm = alpha_tilde / sqrt(alpha_tilde^2 + beta_tilde^2)
        beta_norm  = beta_tilde  / sqrt(alpha_tilde^2 + beta_tilde^2)
        """
        a_arr = np.asarray(alpha_tilde, dtype=float)
        b_arr = np.asarray(beta_tilde, dtype=float)
        norm = np.sqrt(a_arr**2 + b_arr**2)
        norm = np.where(norm < 1e-12, 1.0, norm)
        alpha_norm = a_arr / norm
        beta_norm = b_arr / norm

        if np.ndim(alpha_norm) == 0:
            return np.array([[float(alpha_norm), float(beta_norm)]], dtype=float)
        return np.column_stack([alpha_norm, beta_norm])

    def _get_optimizer(self, lr: float = 0.008) -> torch.optim.Optimizer:
        if self._optimizer is None:
            params = list(self.amp_subnet.parameters()) + list(self.phase_subnet.parameters())
            self._optimizer = torch.optim.Adam(params, lr=lr)
        return self._optimizer

    def predict(
        self,
        alpha_tilde: float,
        beta_tilde: float,
    ) -> Tuple[float, float, float]:
        """
        Forward inference on a single received distorted state.
        Returns: (alpha_corr, beta_corr, phi_corr)
        """
        x_np = self.preprocess_input(alpha_tilde, beta_tilde)
        self.amp_subnet.eval()
        self.phase_subnet.eval()
        with torch.no_grad():
            x_t = torch.tensor(x_np, dtype=torch.float32)
            out_amp = self.amp_subnet(x_t).numpy()[0]
            out_phase = self.phase_subnet(x_t).numpy()[0]

        alpha_c = float(out_amp[0])
        beta_c = float(out_amp[1])
        norm = float(np.sqrt(alpha_c**2 + beta_c**2))
        if norm > 1e-12:
            alpha_c /= norm
            beta_c /= norm
        else:
            alpha_c, beta_c = 1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)

        phi_c = float(out_phase[0])
        return alpha_c, beta_c, phi_c

    def forward_batch(
        self,
        x: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Batch forward pass returning (amp_out, phase_out)."""
        self.amp_subnet.eval()
        self.phase_subnet.eval()
        with torch.no_grad():
            x_t = torch.tensor(x, dtype=torch.float32)
            out_amp = self.amp_subnet(x_t).numpy()
            out_phase = self.phase_subnet(x_t).numpy()
        return out_amp, out_phase

    def _compute_loss_tensors(
        self,
        x_t: torch.Tensor,
        target_amp_t: torch.Tensor,
        target_phase_t: torch.Tensor,
    ) -> torch.Tensor:
        out_amp = self.amp_subnet(x_t)
        out_phase = self.phase_subnet(x_t)
        loss_amp = torch.mean(torch.sum((out_amp - target_amp_t) ** 2, dim=1))
        loss_phase = torch.mean((out_phase - target_phase_t) ** 2)
        return loss_amp + loss_phase

    def train_step(
        self,
        x: np.ndarray,
        target_amp: np.ndarray,
        target_phase: np.ndarray,
        lr: float = 0.008,
    ) -> float:
        """
        Single PyTorch Adam step on Multi-Objective MSE loss:
        L = (1/N) * sum [ (alpha' - alpha)^2 + (beta' - beta)^2 + (phi' - phi)^2 ]
        """
        self.step_count += 1
        self.amp_subnet.train()
        self.phase_subnet.train()

        opt = self._get_optimizer(lr=lr)
        for pg in opt.param_groups:
            pg["lr"] = lr

        x_t = torch.tensor(x, dtype=torch.float32)
        ta_t = torch.tensor(target_amp, dtype=torch.float32)
        tp_t = torch.tensor(target_phase, dtype=torch.float32)

        opt.zero_grad()
        loss = self._compute_loss_tensors(x_t, ta_t, tp_t)
        loss.backward()
        opt.step()

        loss_val = float(loss.item())
        self.training_loss_history.append(loss_val)
        return loss_val

    def train_network(
        self,
        training_data: List[Tuple[Tuple[float, float], Tuple[float, float, float]]],
        epochs: int = 150,
        batch_size: int = 64,
        lr: float = 0.008,
        convergence_criterion: float = 1e-4,
    ) -> List[float]:
        """
        Trains the CSNN on simulated noisy channel transitions with Adam + cosine LR decay
        until convergence criterion Delta L = |L_t - L_{t-1}| < convergence_criterion.
        """
        inputs = np.array([item[0] for item in training_data], dtype=float)
        targets_amp = np.array([[item[1][0], item[1][1]] for item in training_data], dtype=float)
        targets_phase = np.array([[item[1][2]] for item in training_data], dtype=float)

        x_preprocessed = self.preprocess_input(inputs[:, 0], inputs[:, 1])
        x_all_t = torch.tensor(x_preprocessed, dtype=torch.float32)
        ta_all_t = torch.tensor(targets_amp, dtype=torch.float32)
        tp_all_t = torch.tensor(targets_phase, dtype=torch.float32)

        n_samples = len(training_data)
        params = list(self.amp_subnet.parameters()) + list(self.phase_subnet.parameters())
        self._optimizer = torch.optim.Adam(params, lr=lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self._optimizer, mode="min", factor=0.5, patience=6, min_lr=1e-5
        )
        rng = np.random.RandomState(self.seed)

        history: List[float] = []
        delta_history: List[float] = []
        prev_loss: Optional[float] = None
        consecutive_converged = 0

        for epoch in range(epochs):
            self.amp_subnet.train()
            self.phase_subnet.train()
            indices = rng.permutation(n_samples)

            for start in range(0, n_samples, batch_size):
                batch_idx = indices[start : start + batch_size]
                self.step_count += 1
                self._optimizer.zero_grad()
                loss_b = self._compute_loss_tensors(
                    x_all_t[batch_idx],
                    ta_all_t[batch_idx],
                    tp_all_t[batch_idx],
                )
                loss_b.backward()
                self._optimizer.step()

            # Evaluate full-dataset epoch MSE smoothly for delta-L convergence check
            self.amp_subnet.eval()
            self.phase_subnet.eval()
            with torch.no_grad():
                epoch_loss = float(self._compute_loss_tensors(x_all_t, ta_all_t, tp_all_t).item())

            scheduler.step(epoch_loss)

            delta_l = abs(epoch_loss - prev_loss) if prev_loss is not None else float("inf")
            history.append(epoch_loss)
            delta_history.append(delta_l)
            prev_loss = epoch_loss

            if epoch >= 30 and delta_l < convergence_criterion:
                consecutive_converged += 1
                if consecutive_converged >= 3:
                    break
            else:
                consecutive_converged = 0

        self.training_loss_history = history
        self.delta_loss_history = delta_history
        return history

    def evaluate_retransmission_gate(
        self,
        orig_state: Tuple[float, float, float],
        alpha_tilde: float,
        beta_tilde: float,
        threshold: float = 0.95,
    ) -> Tuple[bool, float, Tuple[float, float, float]]:
        """
        Fidelity retransmission gate (Section 5, Table 7):
        Reconstructs |psi_corr> and computes F = |<psi_orig|psi_corr>|^2.
        If F < threshold, state is discarded and retransmission is triggered.
        """
        alpha_corr, beta_corr, phi_corr = self.predict(alpha_tilde, beta_tilde)

        a_orig, b_orig, p_orig = orig_state
        v_orig = np.array([a_orig, b_orig * np.exp(1j * p_orig)], dtype=complex)
        v_orig /= np.linalg.norm(v_orig)

        v_corr = np.array([alpha_corr, beta_corr * np.exp(1j * phi_corr)], dtype=complex)
        v_corr /= np.linalg.norm(v_corr)

        overlap = float(np.abs(np.vdot(v_orig, v_corr)) ** 2)
        fidelity = float(np.clip(overlap, 0.0, 1.0))

        accepted = fidelity >= threshold
        return accepted, fidelity, (alpha_corr, beta_corr, phi_corr)

    def save_weights(self, filepath: str):
        """Serializes PyTorch subnet state dicts to JSON."""
        data = {
            "hidden_dim": self.hidden_dim,
            "amp_subnet": {k: v.cpu().numpy().tolist() for k, v in self.amp_subnet.state_dict().items()},
            "phase_subnet": {k: v.cpu().numpy().tolist() for k, v in self.phase_subnet.state_dict().items()},
        }
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        with open(filepath, "w") as f:
            json.dump(data, f)

    def load_weights(self, filepath: str):
        """Loads PyTorch subnet state dicts from JSON."""
        with open(filepath, "r") as f:
            data = json.load(f)
        amp_sd = {k: torch.tensor(v, dtype=torch.float32) for k, v in data["amp_subnet"].items()}
        phase_sd = {k: torch.tensor(v, dtype=torch.float32) for k, v in data["phase_subnet"].items()}
        self.amp_subnet.load_state_dict(amp_sd)
        self.phase_subnet.load_state_dict(phase_sd)
