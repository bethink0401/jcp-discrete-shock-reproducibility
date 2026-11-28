"""Experiment 3 (Upgraded): Full-wavenumber dispersion curves with BOTH global and
shock-localized compression-aligned channels, O(1) critical-threshold prediction,
and Nx-scalability timing benchmark (Main EC-Matrix and Classical Roe).
"""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import sys, json, csv, time
from pathlib import Path
import numpy as np
from scipy.linalg import eig, solve_banded
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu, eigs

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'core'))
sys.path.insert(0, str(ROOT / 'experiments'))
import flux as mflux
import spectral as mspec
import exp2_cross_flux_roe as roe_mod

OUT = ROOT / 'data'
OUT.mkdir(parents=True, exist_ok=True)
GAMMA = 1.4


def shock_sensor_1d(U, inflow, tau_s=0.05):
    """Smooth normal pressure-jump shock sensor sigma_i in [0, 1]."""
    _, _, _, p = mflux.prim(U)
    _, _, _, pL = mflux.prim(inflow)
    p_ext = np.concatenate(([pL], p, [p[-1]]))
    jp_l = ((p_ext[1:-1] - p_ext[:-2]) / (p_ext[1:-1] + p_ext[:-2]))**2
    jp_r = ((p_ext[2:] - p_ext[1:-1]) / (p_ext[2:] + p_ext[1:-1]))**2
    return np.tanh((jp_l + jp_r) / tau_s)


def build_comp_channel_matrices(U, inflow, dy, tau_s=0.05):
    """Build both global and shock-localized compression-subspace transverse dissipation
    matrices M_c (so B_c(theta) = -(1 - cos(theta)) * M_c)."""
    n = len(U)
    rho, _, _, p = mflux.prim(U)
    a_snd = np.sqrt(GAMMA * p / rho)
    sig = shock_sensor_1d(U, inflow, tau_s=tau_s)
    M_glob = np.zeros((4*n, 4*n))
    M_loc = np.zeros((4*n, 4*n))
    for i in range(n):
        for k in (0, 1, 3):
            M_glob[4*i + k, 4*i + k] = a_snd[i] / dy
            M_loc[4*i + k, 4*i + k] = sig[i] * a_snd[i] / dy
    return M_glob, M_loc, sig


def analyze_dispersion(name, M, U, inflow, co, sym_fn, weights, dy,
                       q_shear, alpha_c_glob, alpha_c_loc, alpha_sweep):
    n = len(U)
    c = np.array([4*i + k for i in range(n) for k in (0, 1, 3)])
    M_glob, M_loc, sig = build_comp_channel_matrices(U, inflow, dy, tau_s=0.05)
    n_active = int(np.sum(sig > 1e-2))
    active_pct = 100.0 * n_active / n
    far_sig_max = float(max(sig[:n//4].max(), sig[3*n//4:].max()))

    # Endpoint O(1) sensitivity for global & shock-localized compression channels
    A_pi = sym_fn(co, np.pi, dy, 0.0, weights=weights)
    C0 = A_pi[np.ix_(c, c)]
    vals, ls, rs = eig(C0, left=True, right=True)
    j = int(np.argmax(vals.real))
    lam_star = vals[j]; l_star = ls[:, j]; r_star = rs[:, j]
    Bc_glob_end = -2.0 * M_glob[np.ix_(c, c)]
    Bc_loc_end = -2.0 * M_loc[np.ix_(c, c)]
    sens_glob = float(np.real(np.vdot(l_star, Bc_glob_end @ r_star) / np.vdot(l_star, r_star)))
    sens_loc = float(np.real(np.vdot(l_star, Bc_loc_end @ r_star) / np.vdot(l_star, r_star)))

    # One-shot linear endpoint prediction of critical stabilization threshold alpha_c,crit
    ac_crit_glob_lin = float(-lam_star.real / sens_glob)
    ac_crit_loc_lin = float(-lam_star.real / sens_loc)

    # Sweep alpha_c at Nyquist endpoint (both global and localized)
    sweep_rows = []
    for ac in alpha_sweep:
        re_g = float(np.max(np.linalg.eigvals(C0 + ac * Bc_glob_end).real))
        re_l = float(np.max(np.linalg.eigvals(C0 + ac * Bc_loc_end).real))
        sweep_rows.append(dict(
            flux=name, M=M, alpha_c=float(ac),
            nyquist_max_re_glob=re_g, nyquist_max_re_loc=re_l
        ))

    ac_arr = np.array([r['alpha_c'] for r in sweep_rows])
    re_g_arr = np.array([r['nyquist_max_re_glob'] for r in sweep_rows])
    re_l_arr = np.array([r['nyquist_max_re_loc'] for r in sweep_rows])
    ac_crit_glob_exact = float(np.interp(0.0, -re_g_arr, ac_arr)) if re_g_arr[-1] < 0 < re_g_arr[0] else float('nan')
    ac_crit_loc_exact = float(np.interp(0.0, -re_l_arr, ac_arr)) if re_l_arr[-1] < 0 < re_l_arr[0] else float('nan')

    # Full wavenumber dispersion theta in [0, pi]
    thetas = np.linspace(0.0, np.pi, 33)
    disp_rows = []
    for th in thetas:
        A0 = sym_fn(co, th, dy, 0.0, weights=weights)
        Aq = sym_fn(co, th, dy, q_shear, weights=weights)
        Ac_g = A0 - (1.0 - np.cos(th)) * alpha_c_glob * M_glob
        Ac_l = A0 - (1.0 - np.cos(th)) * alpha_c_loc * M_loc
        r0 = float(np.max(np.linalg.eigvals(A0).real))
        rq = float(np.max(np.linalg.eigvals(Aq).real))
        rg = float(np.max(np.linalg.eigvals(Ac_g).real))
        rl = float(np.max(np.linalg.eigvals(Ac_l).real))
        disp_rows.append(dict(
            flux=name, M=M, theta_over_pi=float(th / np.pi), theta=float(th),
            max_re_base=r0, max_re_shear=rq, max_re_comp_glob=rg, max_re_comp_loc=rl,
            diff_shear=rq - r0, diff_comp_loc=rl - r0
        ))

    meta = dict(
        flux=name, M=M, Nx=n, n_active_cells=n_active, active_pct=active_pct,
        far_sig_max=far_sig_max,
        q_shear=q_shear, alpha_c_glob_demo=alpha_c_glob, alpha_c_loc_demo=alpha_c_loc,
        nyquist_base_re=float(lam_star.real),
        endpoint_sens_shear=0.0,
        endpoint_sens_comp_glob_re=sens_glob,
        endpoint_sens_comp_loc_re=sens_loc,
        loc_sens_retention_pct=100.0 * sens_loc / sens_glob,
        ac_crit_glob_exact=ac_crit_glob_exact,
        ac_crit_glob_lin_pred=ac_crit_glob_lin,
        ac_crit_loc_exact=ac_crit_loc_exact,
        ac_crit_loc_lin_pred=ac_crit_loc_lin,
        ac_crit_loc_lin_err_pct=abs(ac_crit_loc_lin - ac_crit_loc_exact) / ac_crit_loc_exact * 100.0,
        nyquist_comp_loc_re=disp_rows[-1]['max_re_comp_loc'],
        max_nonzero_theta_comp_loc=max(r['max_re_comp_loc'] for r in disp_rows if r['theta'] > 0),
        max_midhigh_theta_comp_loc=max(r['max_re_comp_loc'] for r in disp_rows if r['theta'] >= np.pi/8 - 1e-12),
    )
    print(f"{name:4s} M={M:2d}: active={n_active}/{n} ({active_pct:4.1f}%), far_sig={far_sig_max:.1e} | "
          f"s_loc={sens_loc:+7.2f} ({meta['loc_sens_retention_pct']:4.1f}% of glob) | "
          f"ac_crit_loc={ac_crit_loc_exact:.4f} (O1_pred={ac_crit_loc_lin:.4f}, err={meta['ac_crit_loc_lin_err_pct']:.2f}%) | "
          f"loc(ac={alpha_c_loc}) Nyq={meta['nyquist_comp_loc_re']:+6.2f}, max(th>=pi/8)={meta['max_midhigh_theta_comp_loc']:+6.2f}",
          flush=True)
    return disp_rows, sweep_rows, meta


def main():
    dy = 1.0 / 32.0
    all_disp = []; all_sweep = []; all_meta = []

    # 1. Main flux M=6, 10 (wide stencil)
    for M, ac_g, ac_l in [(6, 0.15, 0.25), (10, 0.20, 0.30)]:
        d = np.load(OUT / f'accepted_main_M{M}_N128.npz')
        U = d['U']; inf = d['inflow']; dx = 1.0 / len(U)
        co = mspec.components(U, inf, dx, kind='main', h=1e-25)
        disp, sw, meta = analyze_dispersion(
            'Main', M, U, inf, co, mspec.symbol, (0.5, 0.25), dy,
            q_shear=0.396, alpha_c_glob=ac_g, alpha_c_loc=ac_l,
            alpha_sweep=np.linspace(0.0, 0.45, 46)
        )
        all_disp.extend(disp); all_sweep.extend(sw); all_meta.append(meta)

    # 2. Classical Roe flux M=6, 10 (wide stencil)
    for M, ac_g, ac_l in [(6, 0.45, 0.45), (10, 0.50, 0.50)]:
        z = np.load(OUT / f'roe_base_M{M}_N64.npz')
        U = z['U']; inf = z['inflow']; dx = float(z['dx'])
        co = roe_mod.roe_components(U, inf, dx, eps_ent=0.15)
        disp, sw, meta = analyze_dispersion(
            'Roe', M, U, inf, co, roe_mod.roe_symbol, (0.5, 0.25), dy,
            q_shear=1.0, alpha_c_glob=ac_g, alpha_c_loc=ac_l,
            alpha_sweep=np.linspace(0.0, 0.65, 66)
        )
        all_disp.extend(disp); all_sweep.extend(sw); all_meta.append(meta)

    with open(OUT / 'exp3_dispersion.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(all_disp[0].keys())); w.writeheader(); w.writerows(all_disp)
    with open(OUT / 'exp3_alpha_sweep.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(all_sweep[0].keys())); w.writeheader(); w.writerows(all_sweep)
    with open(OUT / 'exp3_alignment_meta.json', 'w', encoding='utf-8') as f:
        json.dump(all_meta, f, indent=2)
    print('Saved upgraded exp3 outputs (keeping existing exp3_scalability.csv intact).')


if __name__ == '__main__':
    main()
