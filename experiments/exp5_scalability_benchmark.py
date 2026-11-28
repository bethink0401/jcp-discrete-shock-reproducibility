"""Experiment 5: Pure-spectral & 16-point multi-mode query scalability benchmark
across normal grid sizes Nx = 128, 256, 512 (Main EC-Matrix flux, M = 6).

Reproduces Table 6.4 and Fig. 10(b) of the manuscript: compares the quadrature-free
O(Nx) tridiagonal resolvent method (Eqs. 4.1-4.2) against sparse shift-invert
direct eigenvalue queries (3 near-Nyquist modes x 16 candidates).
"""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import sys, csv, time
from pathlib import Path
import numpy as np
from scipy.linalg import eig, solve_banded
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'core'))
import flux as mflux
import spectral as mspec

OUT = ROOT / 'data'
OUT.mkdir(parents=True, exist_ok=True)


def solve_main_steady_grid(M, Nx):
    """Solve 1D stationary discrete shock on Nx cells for Main EC-Matrix flux."""
    U_L, U_R = mflux.states(M)
    dx = 1.0 / Nx
    d0 = np.load(OUT / f'accepted_main_M{M}_N128.npz')
    U0 = d0['U']
    if Nx == len(U0):
        return U0, U_L, dx
    x_old = (np.arange(len(U0)) + 0.5) / len(U0)
    x_new = (np.arange(Nx) + 0.5) / Nx
    U = np.column_stack([np.interp(x_new, x_old, U0[:, k]) for k in range(4)])

    def res(U_cur):
        U_ext = np.vstack([U_L[None, :], U_cur, U_cur[-1:]])
        F = mflux.flux(U_ext[:-1], U_ext[1:], 1.0, 0.0, 0.0, kind='main')
        R = F[1:] - F[:-1]
        return R[:, [0, 1, 3]].reshape(-1)

    act = np.array([4 * i + k for i in range(Nx) for k in (0, 1, 3)])
    for _ in range(30):
        r = res(U)
        if np.max(np.abs(r)) < 1e-13:
            break
        co = mspec.components(U, U_L, dx, kind='main', h=1e-25)
        J = -dx * co['X0'][np.ix_(act, act)]
        step = np.linalg.lstsq(J, -r, rcond=None)[0]
        for damp in (1.0, 0.5, 0.25, 0.125):
            U_try = U.copy()
            U_try[:, [0, 1, 3]] += damp * step.reshape(Nx, 3)
            rho, _, _, p = mflux.prim(U_try)
            if np.all(rho > 0) and np.all(p > 0) and np.linalg.norm(res(U_try)) < np.linalg.norm(r):
                U = U_try
                break
    return U, U_L, dx


def shift_invert_pair(A_sp, lam0, r0, l0, max_it=8, tol=1e-12):
    """Warm-started sparse shift-invert inverse iteration for left/right eigenpair."""
    n = A_sp.shape[0]
    sigma = lam0 + 1e-4 + 1e-4j
    lu = splu((A_sp - sigma * csc_matrix(np.eye(n, dtype=complex))).tocsc())
    r = r0 / np.linalg.norm(r0)
    l = l0 / np.linalg.norm(l0)
    for _ in range(max_it):
        r_new = lu.solve(r)
        r_new /= np.linalg.norm(r_new)
        l_new = lu.solve(l, trans='H')
        l_new /= np.linalg.norm(l_new)
        if np.linalg.norm(r_new - r * np.vdot(r, r_new)) < tol:
            r, l = r_new, l_new
            break
        r, l = r_new, l_new
    lam = np.vdot(l, A_sp @ r) / np.vdot(l, r)
    return lam, l, r


def main():
    M = 6
    dy = 1.0 / 32.0
    weights = (0.5, 0.25)
    q_cands = [0.025 * k for k in range(1, 16)] + [0.396]
    deltas = [np.pi / 16.0, np.pi / 32.0, np.pi / 64.0]
    rows = []

    for Nx in (128, 256, 512):
        U, U_L, dx = solve_main_steady_grid(M, Nx)
        co = mspec.components(U, U_L, dx, kind='main', h=1e-25)
        c_idx = np.array([4 * i + k for i in range(Nx) for k in (0, 1, 3)])
        s_idx = np.array([4 * i + 2 for i in range(Nx)])
        A_pi = mspec.symbol(co, np.pi, dy, 0.0, weights=weights)
        C0 = A_pi[np.ix_(c_idx, c_idx)]
        S0 = A_pi[np.ix_(s_idx, s_idx)]
        Bs = co['Bx'][np.ix_(s_idx, s_idx)]
        Hcs = co['H'][np.ix_(c_idx, s_idx)]
        Hsc = co['H'][np.ix_(s_idx, c_idx)]

        ab_s0 = np.zeros((3, Nx), dtype=complex)
        ab_s0[0, 1:] = np.diag(S0, 1); ab_s0[1] = np.diag(S0); ab_s0[2, :-1] = np.diag(S0, -1)
        ab_bs = np.zeros((3, Nx), dtype=complex)
        ab_bs[0, 1:] = np.diag(Bs, 1); ab_bs[1] = np.diag(Bs); ab_bs[2, :-1] = np.diag(Bs, -1)

        def run_endpoint():
            vals, ls, rs = eig(C0, left=True, right=True)
            j = int(np.argmax(vals.real))
            lam = vals[j]; l = ls[:, j]; r = rs[:, j]
            ap = -(l.conj() @ Hcs) / (np.vdot(l, r) * (4.0 * dy))
            bp = (Hsc @ r) / (4.0 * dy)
            ab0 = -ab_s0.copy(); ab0[1] += lam
            z0 = solve_banded((1, 1), ab0, bp, check_finite=False)
            h0 = Bs @ z0
            K6 = []
            for q in q_cands:
                abq = -ab_s0 - q * ab_bs; abq[1] += lam
                yq = solve_banded((1, 1), abq, h0, check_finite=False)
                K6.append(q * (ap @ yq))
            K6 = np.array(K6)
            return [d**6 * K6 for d in deltas]

        run_endpoint()
        t_ep = np.median([
            (lambda t0: (run_endpoint(), (time.perf_counter() - t0) * 1e3)[1])(time.perf_counter())
            for _ in range(3)
        ])

        vals, ls, rs = eig(C0, left=True, right=True)
        j = int(np.argmax(vals.real))
        lam_star = vals[j]
        r_seed = np.zeros(4 * Nx, dtype=complex); r_seed[c_idx] = rs[:, j]
        l_seed = np.zeros(4 * Nx, dtype=complex); l_seed[c_idx] = ls[:, j]

        def run_direct(delta_list):
            for d in delta_list:
                A0 = csc_matrix(mspec.symbol(co, np.pi - d, dy, 0.0, weights=weights))
                lam0, l0, r0 = shift_invert_pair(A0, lam_star, r_seed, l_seed)
                for q in q_cands:
                    Aq = csc_matrix(mspec.symbol(co, np.pi - d, dy, q, weights=weights))
                    shift_invert_pair(Aq, lam0, r0, l0)

        t0 = time.perf_counter(); run_direct([deltas[0]]); t_d1 = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter(); run_direct(deltas); t_d3 = (time.perf_counter() - t0) * 1e3
        rows.append(dict(
            Nx=Nx, dim=4 * Nx,
            endpoint_3mode_ms=t_ep, direct_1mode_ms=t_d1, direct_3mode_ms=t_d3,
            speedup_1mode=t_d1 / t_ep, speedup_3mode=t_d3 / t_ep,
        ))
        print(f"Nx={Nx:3d} (4Nx={4*Nx:4d}): ep3={t_ep:7.2f} ms | dir1={t_d1:8.2f} ms ({t_d1/t_ep:5.1f}x) | "
              f"dir3={t_d3:9.2f} ms ({t_d3/t_ep:5.1f}x)", flush=True)

    with open(OUT / 'exp3_scalability.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {OUT / 'exp3_scalability.csv'}")


if __name__ == '__main__':
    main()
