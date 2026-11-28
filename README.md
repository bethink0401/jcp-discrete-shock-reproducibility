# Discrete shock reproducibility materials

Companion code and numerical data for *Blind spots in dissipation-channel support and finite-parameter spectral sensitivity of discrete shocks* by Yin Long, Ruixi Huang, Weiyang Chen and Junlin Fan.

## Quick start

Use Python 3.11 or newer. Install the dependencies and redraw the figures from the archived outputs:

```bash
python -m pip install -r requirements.txt
python run_all.py --figures-only
```

Run `python run_all.py` to rerun the core experiments and redraw the figures. Use `python run_all.py --include-scalability` to also rerun the grid-scaling benchmark. Timings depend on the hardware and numerical libraries.

- `core/` contains the flux, linearization and spectral routines.
- `experiments/` contains the stencil, Roe, channel-alignment, nonlinear and scaling experiments.
- `baseline_verification/` contains the additional robustness and multiprecision checks, including the independent Rusanov calculations.
- `data/` contains the archived numerical outputs and reference shock states.
- `plotting/` contains the figure-generation scripts.

The [Chinese documentation](README_CN.md) maps the figures and tables to their source files and lists the detailed reproduction commands.

Software is available under the [MIT License](LICENSE).
