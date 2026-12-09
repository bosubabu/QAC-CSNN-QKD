"""
Publication-Quality Dynamic 300 DPI Plotting Engine.
Reads STRICTLY from live CSV datasets in C:\\PHD THESIS 2\\results\\ and renders
all Figures (2-6) and core physical line plots with 95% confidence intervals.
Zero hardcoded metrics, zero static formulas.
"""

import os
import tempfile

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "mpl_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from typing import List, Optional, Tuple


class PublicationPlotter:
    """
    Renders 300 DPI publication plots directly from live Monte Carlo CSV datasets.
    """

    def __init__(self, results_dir: str = "C:\\PHD THESIS 2\\results", output_dir: str = "C:\\PHD THESIS 2\\figures"):
        self.results_dir = results_dir
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        plt.rcParams.update({
            "font.family": "serif",
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "figure.titlesize": 13,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        })

        self.bar_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
        self.method_order = [
            "Entanglement Purification and QNN [13]",
            "Two-Way Superdense Coding [15]",
            "High-Capacity DI-QSDC [18]",
            "Proposed Method",
        ]
        self.method_labels = {
            "Entanglement Purification and QNN [13]": "Entanglement Purification QNN",
            "Two-Way Superdense Coding [15]": "Two-Way Superdense Coding",
            "High-Capacity DI-QSDC [18]": "High-Capacity DI-QSDC",
            "Proposed Method": "Proposed Method",
        }
        self.method_styles = {
            "Proposed Method": ("#d62728", "o", "-"),
            "Entanglement Purification and QNN [13]": ("#1f77b4", "s", "--"),
            "Two-Way Superdense Coding [15]": ("#ff7f0e", "^", "-."),
            "High-Capacity DI-QSDC [18]": ("#2ca02c", "D", ":"),
        }

    def _load_csv(self, filename: str) -> pd.DataFrame:
        path = os.path.join(self.results_dir, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Required live CSV dataset missing: {path}. Run 'python run_experiments.py' first.")
        return pd.read_csv(path)

    def plot_grouped_bar_chart(
        self,
        title: str,
        filename: str,
        categories: List[str],
        subcategories: List[str],
        data_matrix: np.ndarray,
        ci_matrix: Optional[np.ndarray],
        ylabel: str,
        is_percentage: bool = True,
        ylim: Optional[Tuple[float, float]] = None,
    ):
        """
        Generates grouped bar chart with 95% CI error bars and 45-degree rotated x-axis labels.
        """
        fig, ax = plt.subplots(figsize=(8.8, 5.4))

        n_groups = len(categories)
        n_bars = len(subcategories)
        bar_width = 0.12
        x = np.arange(n_groups)
        scale = 100.0 if is_percentage else 1.0

        for i, subcat in enumerate(subcategories):
            offset = (i - n_bars / 2.0 + 0.5) * bar_width
            vals_to_plot = data_matrix[:, i] * scale
            yerr = ci_matrix[:, i] * scale if ci_matrix is not None else None

            ax.bar(
                x + offset,
                vals_to_plot,
                width=bar_width,
                yerr=yerr,
                capsize=2,
                label=subcat,
                color=self.bar_colors[i % len(self.bar_colors)],
                edgecolor="black",
                linewidth=0.6,
                error_kw={"elinewidth": 0.8, "alpha": 0.8},
            )

        ax.set_title(title, pad=34, fontweight="bold")
        ax.set_xlabel("Methods", labelpad=10, fontweight="bold")
        ax.set_ylabel(ylabel, labelpad=8, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(categories, rotation=45, ha="right", fontweight="medium")

        if is_percentage:
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=100))

        if ylim is not None:
            ax.set_ylim(ylim)

        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=n_bars,
            frameon=True,
            edgecolor="#999999",
        )

        out_path = os.path.join(self.output_dir, filename)
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[Plotter] Rendered from CSV: {out_path}")

    def _matrix_from_integrity_csv(self, csv_filename: str, metric: str) -> Tuple[List[str], np.ndarray, np.ndarray]:
        df = self._load_csv(csv_filename)
        integ_vals = sorted(df["integrity"].unique())
        subcats = [f"{int(round(v * 100))}%" for v in integ_vals]

        mat_mean = np.zeros((len(self.method_order), len(integ_vals)))
        mat_ci = np.zeros((len(self.method_order), len(integ_vals)))

        for r_idx, m in enumerate(self.method_order):
            for c_idx, iv in enumerate(integ_vals):
                row = df[(df["method"] == m) & (np.isclose(df["integrity"], iv))]
                mat_mean[r_idx, c_idx] = float(row[f"{metric}_mean"].iloc[0])
                mat_ci[r_idx, c_idx] = float(row[f"{metric}_ci95"].iloc[0])

        return subcats, mat_mean, mat_ci

    def render_paper_figures_2_to_6(self):
        """Renders Figures 2 through 6 strictly from live integrity CSV datasets."""
        categories = [self.method_labels[m] for m in self.method_order]

        # Fig 2: Fidelity vs Transmission integrity
        subcats, mat_fid, ci_fid = self._matrix_from_integrity_csv("Table_13_Fidelity_Integrity.csv", "fidelity")
        self.plot_grouped_bar_chart(
            title="Fig. 2 State Fidelity vs. Transmission Integrity (80% to 100%, N=30)",
            filename="Fig_2_Fidelity_vs_Transmission_Integrity.png",
            categories=categories,
            subcategories=subcats,
            data_matrix=mat_fid,
            ci_matrix=ci_fid,
            ylabel="Uhlmann State Fidelity (%)",
            is_percentage=True,
            ylim=(0, 115),
        )

        # Fig 3: Security Resilience vs Transmission integrity
        subcats, mat_sec, ci_sec = self._matrix_from_integrity_csv("Table_16_Security_Integrity.csv", "security_resilience")
        self.plot_grouped_bar_chart(
            title="Fig. 3 Security Resilience vs. Transmission Integrity (80% to 100%, N=30)",
            filename="Fig_3_Security_vs_Transmission_Integrity.png",
            categories=categories,
            subcategories=subcats,
            data_matrix=mat_sec,
            ci_matrix=ci_sec,
            ylabel="Security Resilience (%)",
            is_percentage=True,
            ylim=(0, 115),
        )

        # Fig 4: QBER vs Transmission integrity
        subcats, mat_qber, ci_qber = self._matrix_from_integrity_csv("Table_19_QBER_Integrity.csv", "qber")
        max_qber_pct = float(np.max((mat_qber + ci_qber) * 100.0))
        self.plot_grouped_bar_chart(
            title="Fig. 4 QBER vs. Transmission Integrity (80% to 100%, N=30)",
            filename="Fig_4_QBER_vs_Transmission_Integrity.png",
            categories=categories,
            subcategories=subcats,
            data_matrix=mat_qber,
            ci_matrix=ci_qber,
            ylabel="Quantum Bit Error Rate (%)",
            is_percentage=True,
            ylim=(0, max(2.0, max_qber_pct * 1.15)),
        )

        # Fig 5: Channel Capacity vs Transmission integrity
        subcats, mat_cap, ci_cap = self._matrix_from_integrity_csv("Table_22_Capacity_Integrity.csv", "channel_capacity")
        self.plot_grouped_bar_chart(
            title="Fig. 5 Normalized Channel Capacity vs. Transmission Integrity (N=30)",
            filename="Fig_5_Channel_Capacity_vs_Transmission_Integrity.png",
            categories=categories,
            subcategories=subcats,
            data_matrix=mat_cap,
            ci_matrix=ci_cap,
            ylabel="Normalized Channel Capacity",
            is_percentage=False,
            ylim=(0, 1.15),
        )

        # Fig 6: Key Extraction Success Rate vs Transmission integrity
        subcats, mat_succ, ci_succ = self._matrix_from_integrity_csv("Table_25_Success_Integrity.csv", "key_extraction_success_rate")
        self.plot_grouped_bar_chart(
            title="Fig. 6 Key Extraction Success Rate vs. Transmission Integrity (N=30)",
            filename="Fig_6_Key_Extraction_Success_vs_Transmission_Integrity.png",
            categories=categories,
            subcategories=subcats,
            data_matrix=mat_succ,
            ci_matrix=ci_succ,
            ylabel="Key Extraction Success Rate",
            is_percentage=False,
            ylim=(0, 1.15),
        )

    def render_core_physical_line_plots(self):
        """Renders all physical line plots strictly from live CSV datasets."""
        range_df = self._load_csv("sweep_transmission_range.csv")

        # 1. QBER vs Transmittance with 95% CI & 1.5% abort threshold line
        fig, ax = plt.subplots(figsize=(6.8, 4.6))
        for m in self.method_order:
            sub = range_df[range_df["method"] == m].sort_values("transmittance")
            x_pct = sub["transmittance"].to_numpy() * 100.0
            y_pct = sub["qber_mean"].to_numpy() * 100.0
            ci_pct = sub["qber_ci95"].to_numpy() * 100.0
            color, marker, ls = self.method_styles[m]
            ax.plot(x_pct, y_pct, color=color, marker=marker, linestyle=ls, linewidth=1.8, label=self.method_labels[m])
            ax.fill_between(x_pct, np.maximum(0.0, y_pct - ci_pct), y_pct + ci_pct, color=color, alpha=0.14)

        ax.axhline(y=1.5, color="red", linestyle="--", linewidth=1.4, label="QBER Abort Threshold (1.5%)")
        ax.set_title("QBER vs. Transmission Range (Mean +/- 95% CI, N=30)", fontweight="bold")
        ax.set_xlabel("Transmittance T (%)", fontweight="bold")
        ax.set_ylabel("QBER (%)", fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(frameon=True, loc="best")
        fig.savefig(os.path.join(self.output_dir, "LinePlot_QBER_vs_Transmittance.png"), dpi=300)
        plt.close(fig)

        # 2. Channel Capacity vs Transmittance with 95% CI
        fig, ax = plt.subplots(figsize=(6.8, 4.6))
        for m in self.method_order:
            sub = range_df[range_df["method"] == m].sort_values("transmittance")
            x_pct = sub["transmittance"].to_numpy() * 100.0
            y_val = sub["channel_capacity_mean"].to_numpy()
            ci_val = sub["channel_capacity_ci95"].to_numpy()
            color, marker, ls = self.method_styles[m]
            ax.plot(x_pct, y_val, color=color, marker=marker, linestyle=ls, linewidth=1.8, label=self.method_labels[m])
            ax.fill_between(x_pct, np.maximum(0.0, y_val - ci_val), y_val + ci_val, color=color, alpha=0.14)

        ax.set_title("Normalized Channel Capacity vs. Transmission Range (N=30)", fontweight="bold")
        ax.set_xlabel("Transmittance T (%)", fontweight="bold")
        ax.set_ylabel("Normalized Channel Capacity", fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(frameon=True, loc="best")
        fig.savefig(os.path.join(self.output_dir, "LinePlot_Channel_Capacity_vs_Transmittance.png"), dpi=300)
        plt.close(fig)

        # 3. CSNN Training Loss Convergence Curve from CSV
        csnn_df = self._load_csv("csnn_training_history.csv")
        fig, ax = plt.subplots(figsize=(6.8, 4.6))
        ax.semilogy(csnn_df["epoch"], csnn_df["mse_loss"], color="#2b5c8f", linewidth=2.0, label="Total Multi-Objective MSE Loss")
        valid_dl = csnn_df["delta_loss"].dropna()
        if len(valid_dl) > 0:
            ax.semilogy(csnn_df.loc[valid_dl.index, "epoch"], np.maximum(1e-8, valid_dl), color="#d95f02", linestyle="-.", linewidth=1.4, label=r"$|\Delta L|$ per Epoch")
        ax.axhline(y=1e-4, color="green", linestyle="--", label=r"Convergence Criterion ($\Delta L < 10^{-4}$)")
        ax.set_title("CSNN Multi-Objective MSE Loss & Convergence Curve", fontweight="bold")
        ax.set_xlabel("Epoch", fontweight="bold")
        ax.set_ylabel("Loss / Delta Loss (log scale)", fontweight="bold")
        ax.grid(True, which="both", linestyle=":", alpha=0.6)
        ax.legend(frameon=True, loc="best")
        fig.savefig(os.path.join(self.output_dir, "LinePlot_CSNN_Loss_Curve.png"), dpi=300)
        plt.close(fig)

        # 4. State Fidelity With vs Without CSNN from live CSV
        abl_df = self._load_csv("fidelity_with_without_csnn.csv").sort_values("transmittance")
        fig, ax = plt.subplots(figsize=(6.8, 4.6))
        t_pct = abl_df["transmittance"].to_numpy() * 100.0
        f_raw = abl_df["raw_fidelity_mean"].to_numpy() * 100.0
        f_raw_ci = abl_df["raw_fidelity_ci95"].to_numpy() * 100.0
        f_csnn = abl_df["csnn_fidelity_mean"].to_numpy() * 100.0
        f_csnn_ci = abl_df["csnn_fidelity_ci95"].to_numpy() * 100.0

        ax.plot(t_pct, f_raw, "k--", marker="x", linewidth=1.8, label="Raw Quantum Channel (Without CSNN)")
        ax.fill_between(t_pct, f_raw - f_raw_ci, f_raw + f_raw_ci, color="gray", alpha=0.18)

        ax.plot(t_pct, f_csnn, "r-", marker="o", linewidth=2.0, label="QAC with CSNN Monitoring & Gate (Proposed)")
        ax.fill_between(t_pct, f_csnn - f_csnn_ci, np.minimum(100.0, f_csnn + f_csnn_ci), color="red", alpha=0.14)

        ax.axhline(y=95.0, color="blue", linestyle=":", linewidth=1.5, label="Retransmission Gate Threshold (F = 95%)")
        ax.set_title("Live State Fidelity: Raw Channel vs. QAC-CSNN (Mean +/- 95% CI)", fontweight="bold")
        ax.set_xlabel("Transmittance T (%)", fontweight="bold")
        ax.set_ylabel("Uhlmann State Fidelity (%)", fontweight="bold")
        ax.set_ylim(max(70.0, float(np.min(f_raw - f_raw_ci)) - 3.0), 101.5)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="lower right", frameon=True)
        fig.savefig(os.path.join(self.output_dir, "LinePlot_Fidelity_With_Without_CSNN.png"), dpi=300)
        plt.close(fig)

        # 5. Live Cascade Reconciliation Leakage vs QBER from CSV
        cas_df = self._load_csv("cascade_leakage_vs_qber.csv").sort_values("qber")
        fig, ax = plt.subplots(figsize=(6.8, 4.6))
        q_pct = cas_df["qber"].to_numpy() * 100.0
        shan = cas_df["shannon_limit"].to_numpy()
        leak_m = cas_df["cascade_leak_mean"].to_numpy()
        leak_ci = cas_df["cascade_leak_ci95"].to_numpy()
        mean_f = float(cas_df["efficiency_f_mean"].mean())

        ax.plot(q_pct, shan, "k--", linewidth=1.6, label=r"Shannon Limit $n \cdot H_2(Q)$")
        ax.plot(q_pct, leak_m, "g-", marker="o", linewidth=2.0, label=f"Live Cascade Protocol (mean f = {mean_f:.2f})")
        ax.fill_between(q_pct, np.maximum(0.0, leak_m - leak_ci), leak_m + leak_ci, color="green", alpha=0.15)
        ax.axvline(x=1.5, color="red", linestyle=":", linewidth=1.5, label="QBER Abort Threshold (1.5%)")
        ax.set_title("Live Cascade Reconciliation Leakage vs. QBER (n = 1024, N=30)", fontweight="bold")
        ax.set_xlabel("QBER (%)", fontweight="bold")
        ax.set_ylabel("Disclosed Parity Bits (leak_EC)", fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(frameon=True, loc="upper left")
        fig.savefig(os.path.join(self.output_dir, "LinePlot_Cascade_Leakage_vs_QBER.png"), dpi=300)
        plt.close(fig)

        print("[Plotter] All 10 publication figures successfully rendered strictly from CSVs.")
