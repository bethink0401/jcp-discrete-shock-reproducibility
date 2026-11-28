# Sixth-order endpoint value: prepared components

This package is preparation, not a completed shock performance benchmark.

- closed_endpoint.py implements the cancellation-avoiding resolvent-identity form of the existing endpoint integral, using tridiagonal complementary blocks.
- targeted_modes.py implements a sparse shift-invert direct comparator, reusing one LU for left and right eigenvectors and allowing warm starts.
- validate_components.py checks algebra, synthetic full-block eigenvalue response and the direct solver. Synthetic data must never be presented as research-shock results.
- DERIVATION_CN.md gives the exact equivalence and its assumptions.
- BENCHMARK_PROTOCOL_CN.md specifies the physical experiment and fair timing rules.

Dependencies: NumPy and SciPy. Run `OPENBLAS_NUM_THREADS=1 python validate_components.py`.

The original workspace copies of the research code and saved bases are absent. Restore the user-provided Sixth_Order_Endpoint_Selection(1).zip before integrating these components with the real experiment. No original code, base, reference result or benchmark timing has been reconstructed or fabricated.
