"""Unified reproduction runner for:
  "离散激波通道支撑盲区与有限参数谱灵敏度分析"
  (Channel-Support Blind Spots and Finite-Parameter Spectral Sensitivity Analysis of Discrete Shocks)

Usage:
  python run_all.py                        # Run exp1-exp4 + regenerate all 10 manuscript figures (Figs. 1-10)
  python run_all.py --figures-only         # Regenerate all 10 figures directly from precomputed data/
  python run_all.py --include-scalability  # Also re-run Nx=128..512 timing benchmark (Table 6.4)
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_script(rel_path: str):
    path = ROOT / rel_path
    print(f"\n==================== RUNNING {rel_path} ====================", flush=True)
    subprocess.run([sys.executable, str(path)], check=True)


def main():
    parser = argparse.ArgumentParser(description="Reproduce JCP manuscript experiments and all 10 figures.")
    parser.add_argument("--figures-only", action="store_true",
                        help="Skip numerical simulations and regenerate Figs. 1-10 from data/.")
    parser.add_argument("--include-scalability", action="store_true",
                        help="Also re-run Nx=128, 256, 512 timing benchmark (Table 6.4).")
    args = parser.parse_args()

    if not args.figures_only:
        run_script("experiments/exp1_stencil_family.py")
        run_script("experiments/exp2_cross_flux_roe.py")
        run_script("experiments/exp3_channel_alignment.py")
        run_script("experiments/exp4_nonlinear_2d.py")
        if args.include_scalability:
            run_script("experiments/exp5_scalability_benchmark.py")

    run_script("plotting/make_schematic_figures.py")
    run_script("plotting/make_result_figures.py")
    print("\nAll requested experiments and figures (Figs. 1-10) completed successfully.")


if __name__ == "__main__":
    main()
