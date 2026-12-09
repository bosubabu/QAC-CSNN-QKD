"""
Dynamic Figure Renderer.
Reads strictly from live simulated CSV datasets in C:\\PHD THESIS 2\\results\\
and generates publication-grade 300 DPI figures into C:\\PHD THESIS 2\\figures\\.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from qac_csnn.analysis.plotter import PublicationPlotter


def main():
    print("=" * 80)
    print(" DYNAMIC PUBLICATION FIGURE RENDERER (300 DPI, 100% CSV-BACKED)")
    print("=" * 80)

    base_dir = os.path.dirname(__file__)
    results_dir = os.path.join(base_dir, "results")
    figures_dir = os.path.join(base_dir, "figures")

    required_csv = os.path.join(results_dir, "sweep_transmission_integrity.csv")
    if not os.path.exists(required_csv):
        print(f"[Error] Live simulation CSVs not found in: {results_dir}")
        print("Please run 'python run_experiments.py' first.")
        sys.exit(1)

    plotter = PublicationPlotter(results_dir=results_dir, output_dir=figures_dir)

    print("\n[Rendering Figures 2 to 6 from Live Integrity CSVs]...")
    plotter.render_paper_figures_2_to_6()

    print("\n[Rendering Core Physical Line Plots from Live Sweep CSVs]...")
    plotter.render_core_physical_line_plots()

    print("\n" + "=" * 80)
    print(f" ALL FIGURES SUCCESSFULLY GENERATED IN: {figures_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
