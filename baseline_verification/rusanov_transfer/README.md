# Independent Rusanov endpoint transfer

Read RESULTS_CN.md first. MANUSCRIPT_INSERT_CN.md and MANUSCRIPT_INSERT_EN.md contain reviewable insertion drafts. CONDITIONS_CN.md maps assumptions to implementation. Figures are in figures/; raw data, initial protocol, extended protocol, all failures and precision audits are in data/.

## Scope and provenance

This is a newly implemented standard Rusanov baseline, not the missing historical Chapter 6 source. No primary research-flux source or saved base is used. The normal extra channel follows manuscript Eq. (6.3). The wide-center version changes the central stencil and must not be described as unmodified standard Rusanov. The supplied mpmath dependency is copied unchanged from the user's uploaded Sixth_Order_Endpoint_Selection archive.

## Reproduce

Python 3 with NumPy, SciPy, Matplotlib and ReportLab is required. mpmath is bundled under vendor/ for numerical reproducibility. Copy this directory before rerunning: scripts overwrite local data/ and figure outputs. The supplied files preserve the original initial and extended records.

```bash
OPENBLAS_NUM_THREADS=1 python solve_bases.py
OPENBLAS_NUM_THREADS=1 python experiment.py predict
OPENBLAS_NUM_THREADS=1 python experiment.py validate
OPENBLAS_NUM_THREADS=1 python experiment.py consistency
OPENBLAS_NUM_THREADS=1 python extend_range.py
OPENBLAS_NUM_THREADS=1 python precision_audit.py --dps 50
OPENBLAS_NUM_THREADS=1 python precision_audit.py --dps 80 --ny 512
OPENBLAS_NUM_THREADS=1 python additional_checks.py
python make_report.py
```

The original 12-point protocol is preserved. Ny=256,512 are documented range refinements after inspecting the original errors, not retuned coefficients. Existing manuscript results were known; no external preregistration or blind design is claimed. Hardware-dependent timings in endpoint_conditions.csv are incidental, not a speedup benchmark.

The double-precision full-flux complex-step implementation is in core.py. precision_audit.py independently derives analytic Jacobians and computes eigenpairs via high-precision block inverse iteration. Fifty/eighty-digit results use the same fixed binary64 base. They are not an interval proof or certification of a high-precision steady solution.

## Data map

- base_checks.json: independently solved base residuals and admissibility.
- protocol.json and initial_protocol.json: full/current and original settings.
- frozen_predictions.csv: endpoint-only double-precision predictions, saved before the corresponding finite-mode validations.
- endpoint_precision_50.csv: independent high-precision coefficients, computed before high-precision finite-mode checks at each Mach number.
- precision_50.csv: authoritative 20-point table, including the coarse sign error.
- precision_80.csv: four finest-point checks.
- double_validation.csv and branch_tracking.csv: seeded branch identification and tracking diagnostics.
- residual_consistency.csv: complete nonlinear residual consistency, not just symbolic matrix checks.
- analytic_assembly_50.json: independent analytic and complex-step Jacobian agreement.
- parameter_difference.csv: finite-q difference check of weakest wide responses.
- finite_parameter_validation.csv: endpoint integrals versus actual finite shifts.
- parameter_interval_checks.csv: sampled complementary spectral separation over q in [0,0.01].
- summary.json: machine-readable summary and package versions.

No new long-time nonlinear integration or stabilization optimization is included. All original uploaded artifacts remain unchanged.
