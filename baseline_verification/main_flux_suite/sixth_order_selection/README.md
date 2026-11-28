# Sixth-order endpoint-guided discrete selection

This isolated experiment reuses the reconstructed main flux and saved bases. It does not modify the original project, its channel, or its wide stencil. It is a computational-use demonstration, not a new stabilization method.

Dependencies: Python 3, NumPy, SciPy, Matplotlib. The original bundled mpmath is included for the separate scalar-flux 50-digit verification.

Run in order:

```bash
python3 experiment.py predict
python3 experiment.py validate
python3 verify_precision.py
python3 report.py
```

The prediction stage writes the protocol, endpoint-only predictions and frozen choices before validation. Rerunning overwrites those outputs; preserve the shipped originals if auditing chronology. No finite-wave-number spectrum is used by predict(). Existing prior experiments were known when designing this new test.

The validation stage follows the target branch across all 17 candidate weights for each of two Mach numbers; output includes gaps, right-vector overlap, residuals and eigenvalue conditioning. It is a spectral calculation on actual integer modes, not a new nonlinear time run. High-precision derivatives use independently written scalar flux code at the same binary64 base. This does not independently establish a high-precision steady base or rigorous rounding bounds.

RESULTS_CN.md describes all six successes, the budget-threshold disagreement intervals, and scope. MANUSCRIPT_INSERT_CN.md provides proposed manuscript text. data/ contains all predictions, full-candidate results and high-precision checks; source code, bases, figure PDF/SVG/PNG and hashes are included.
