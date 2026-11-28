"""Experiment 4 (Upgraded): 2D nonlinear Euler SSPRK3 shock evolution verifying
shear-channel blind spot (driving full O(1) nonlinear carbuncle breakdown) vs.
shock-localized compression-aligned stabilization (long-time flat shock, ~1e-13 decay).

Tests:
  (A) Main EC-Matrix flux, M=6, Nx=128, Ny=32, wide (k=1 binomial-filtered) stencil, T=0.45:
      - Baseline (q=0, alpha_c=0)
      - Shear channel (q=0.396, alpha_c=0)
      - Strong shear channel (q=2.0, alpha_c=0)
      - Shock-localized compression-aligned channel (q=0, alpha_c=0.25, active on 8.6% cells)
  (B) Classical Roe flux (eps_ent=0.15), M=6, Nx=64, Ny=32, wide stencil (LONG-TIME):
      - Baseline (q=0, alpha_c=0), T=0.50 -> full O(1) nonlinear carbuncle breakdown!
      - Strong shear channel (q=1.0, alpha_c=0), T=0.50 -> identical carbuncle breakdown!
      - Shock-localized compression-aligned channel (q=0, alpha_c=0.45, active on ONLY 3/64 = 4.7% cells!),
        T=1.00 (> 34 unstable e-folding times!) -> decays to ~1e-13, flat stable shock!
"""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import sys, json, time
from pathlib import Path
import numpy as np
from scipy.linalg import eig

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'core'))
sys.path.insert(0, str(ROOT / 'experiments'))
import flux as mflux
import spectral as mspec
import exp2_cross_flux_roe as roe_mod
from exp3_channel_alignment import shock_sensor_1d

OUT = ROOT / 'data'
OUT.mkdir(parents=True, exist_ok=True)
GAMMA = 1.4


def shock_sensor_2d(V, inflow, tau_s=0.05):
    _, _, _, p = mflux.prim(V)
    _, _, _, pL = mflux.prim(inflow)
    ny = V.shape[1]
    p_ext = np.concatenate((np.full((1, ny), pL), p, p[-1:]), axis=0)
    jp_l = ((p_ext[1:-1] - p_ext[:-2]) / (p_ext[1:-1] + p_ext[:-2]))**2
    jp_r = ((p_ext[2:] - p_ext[1:-1]) / (p_ext[2:] + p_ext[1:-1]))**2
    return np.tanh((jp_l + jp_r) / tau_s)


def rhs_2d_main(V, inflow, dx, dy, q=0.0, alpha_c=0.0, weights=(0.5, 0.25)):
    ny = V.shape[1]
    L = np.concatenate((np.broadcast_to(inflow, (1, ny, 4)), V), axis=0)
    R = np.concatenate((V, V[-1:]), axis=0)
    fx = mflux.flux(L, R, 0, q=q, kind='main')
    out = -(fx[1:] - fx[:-1]) / dx
    for r, w in enumerate(weights, 1):
        vp = np.roll(V, -r, axis=1)
        f_ec = mflux.ec(V, vp, 1)
        out -= w * (f_ec - np.roll(f_ec, r, axis=1)) / dy
    vp1 = np.roll(V, -1, axis=1)
    fd = -0.5 * mflux.diss(V, vp1, 1, q=q, kind='main')
    out -= (fd - np.roll(fd, 1, axis=1)) / dy
    if alpha_c > 0.0:
        rl, _, _, pl = mflux.prim(V)
        rr, _, _, pr = mflux.prim(vp1)
        a_avg = np.sqrt(GAMMA * (0.5*(pl + pr)) / (0.5*(rl + rr)))
        sig = shock_sensor_2d(V, inflow, tau_s=0.05)
        sig_face = 0.5 * (sig + np.roll(sig, -1, axis=1))
        dU = vp1 - V
        dU[..., 2] = 0.0
        fc = -0.5 * alpha_c * (sig_face * a_avg)[..., None] * dU
        out -= (fc - np.roll(fc, 1, axis=1)) / dy
    return out


def rhs_2d_roe(V, inflow, dx, dy, q=0.0, alpha_c=0.0, weights=(0.5, 0.25), eps_ent=0.15):
    ny = V.shape[1]
    L = np.concatenate((np.broadcast_to(inflow, (1, ny, 4)), V), axis=0)
    R = np.concatenate((V, V[-1:]), axis=0)
    fx = roe_mod.roe_flux(L, R, 0, q=q, eps_ent=eps_ent)
    out = -(fx[1:] - fx[:-1]) / dx
    for r, w in enumerate(weights, 1):
        vp = np.roll(V, -r, axis=1)
        f_c = 0.5 * (roe_mod.phys_flux(V, 1) + roe_mod.phys_flux(vp, 1))
        out -= w * (f_c - np.roll(f_c, r, axis=1)) / dy
    vp1 = np.roll(V, -1, axis=1)
    f_r = roe_mod.roe_flux(V, vp1, 1, q=0.0, eps_ent=eps_ent)
    f_c1 = 0.5 * (roe_mod.phys_flux(V, 1) + roe_mod.phys_flux(vp1, 1))
    fd = f_r - f_c1
    out -= (fd - np.roll(fd, 1, axis=1)) / dy
    if alpha_c > 0.0:
        rl, _, _, pl = roe_mod.prim(V)
        rr, _, _, pr = roe_mod.prim(vp1)
        a_avg = np.sqrt(GAMMA * (0.5*(pl + pr)) / (0.5*(rl + rr)))
        sig = shock_sensor_2d(V, inflow, tau_s=0.05)
        sig_face = 0.5 * (sig + np.roll(sig, -1, axis=1))
        dU = vp1 - V
        dU[..., 2] = 0.0
        fc = -0.5 * alpha_c * (sig_face * a_avg)[..., None] * dU
        out -= (fc - np.roll(fc, 1, axis=1)) / dy
    return out


def simulate_2d(tag, rhs_fn, U1d, inflow, dx, dy, Ny, q, alpha_c, r_eig_vec,
                mode_m=15, eps0=1e-4, T=0.45, dt=0.00035, record_every=10,
                fit_window=(0.04, 0.24), linear_rate=np.nan):
    t0 = time.perf_counter()
    Nx = len(U1d)
    V = np.repeat(U1d[:, None, :], Ny, axis=1).copy()
    j = np.arange(Ny)
    r_mat = r_eig_vec.reshape(Nx, 4)
    r_mat = r_mat / np.max(np.abs(r_mat[:, 0]))
    phase = np.exp(1j * 2.0 * np.pi * mode_m * j / Ny)[None, :, None]
    V += eps0 * np.real(r_mat[:, None, :] * phase)

    nsteps = int(round(T / dt))
    hist_t = []; hist_l2 = []; hist_m15 = []
    blowup = False
    snap_V = V.copy(); snap_t = 0.0
    for step in range(nsteps + 1):
        if step % record_every == 0 or step == nsteps:
            t_cur = step * dt
            v_mean = V.mean(axis=1, keepdims=True)
            l2 = float(np.linalg.norm(V - v_mean) / np.sqrt(Nx * Ny))
            rho_hat = np.fft.fft(V[:, :, 0], axis=1) / Ny
            m15_amp = float(np.sqrt(np.mean(np.abs(rho_hat[:, mode_m])**2)))
            hist_t.append(t_cur); hist_l2.append(l2); hist_m15.append(m15_amp)
            snap_V = V.copy(); snap_t = t_cur
        if step == nsteps:
            break
        k1 = rhs_fn(V, inflow, dx, dy, q, alpha_c)
        V1 = V + dt * k1
        k2 = rhs_fn(V1, inflow, dx, dy, q, alpha_c)
        V2 = 0.75 * V + 0.25 * (V1 + dt * k2)
        k3 = rhs_fn(V2, inflow, dx, dy, q, alpha_c)
        V_next = (1.0/3.0) * V + (2.0/3.0) * (V2 + dt * k3)
        r_, _, _, p_ = mflux.prim(V_next)
        if np.any(r_ <= 1e-6) or np.any(p_ <= 1e-6) or np.any(~np.isfinite(V_next)):
            blowup = True
            print(f'    [{tag}] blowup at t={step*dt:.4f}', flush=True)
            break
        V = V_next

    t_arr = np.array(hist_t); m_arr = np.array(hist_m15)
    mask = (t_arr >= fit_window[0]) & (t_arr <= fit_window[1]) & (m_arr > 1e-13)
    fitted = float(np.polyfit(t_arr[mask], np.log(m_arr[mask]), 1)[0]) if np.sum(mask) >= 4 else float('nan')
    rel_diff = abs(fitted - linear_rate) / abs(linear_rate) * 100.0 if np.isfinite(fitted) and np.isfinite(linear_rate) else float('nan')
    print(f'  [{tag:16s}] t_end={hist_t[-1]:.3f} | l2: {hist_l2[0]:.2e}->{hist_l2[-1]:.2e} | '
          f'm15: {hist_m15[0]:.2e}->{hist_m15[-1]:.2e} | rate={fitted:+7.3f} (lin={linear_rate:+7.3f}, diff={rel_diff:.2f}%) | {time.perf_counter()-t0:.1f}s',
          flush=True)
    return dict(
        tag=tag, q=q, alpha_c=alpha_c, t=hist_t, l2=hist_l2, m15=hist_m15,
        fitted_rate=fitted, linear_rate=linear_rate, rel_diff_pct=rel_diff,
        blowup=blowup, snap_t=snap_t, snap_rho=snap_V[:, :, 0]
    )


def main():
    Ny = 32; dy = 1.0 / Ny; mode_m = 15; delta = np.pi / 16.0; th = np.pi - delta
    summary = []

    # ---- (A) Main flux M=6 (Nx=128) ----
    # Reuse main_base, main_shear, main_shear2 from previous run if identical, or recompute cleanly?
    # Recompute main_loc_comp and reuse unchanged main_base/shear/shear2 from existing npz if available!
    prev_npz_path = OUT / 'exp4_nonlinear_2d.npz'
    prev_json_path = OUT / 'exp4_nonlinear_summary.json'
    prev_npz = dict(np.load(prev_npz_path)) if prev_npz_path.exists() else {}
    prev_summ = {r['tag']: r for r in json.load(open(prev_json_path, encoding='utf-8'))} if prev_json_path.exists() else {}

    d6 = np.load(OUT / 'accepted_main_M6_N128.npz')
    U6 = d6['U']; inf6 = d6['inflow']; dx6 = 1.0 / len(U6)
    co6 = mspec.components(U6, inf6, dx6, kind='main', h=1e-25)
    sig6 = shock_sensor_1d(U6, inf6, tau_s=0.05)
    rho6, _, _, p6 = mflux.prim(U6); a6 = np.sqrt(GAMMA * p6 / rho6)
    Mc6_loc = np.zeros((4*len(U6), 4*len(U6)))
    for i in range(len(U6)):
        for k in (0, 1, 3):
            Mc6_loc[4*i+k, 4*i+k] = sig6[i] * a6[i] / dy
    A_base = mspec.symbol(co6, th, dy, 0.0, weights=(0.5, 0.25))
    v_b, _, r_b, _ = mspec.mode(A_base)

    print('=== (A) Main Flux M=6 (Nx=128, Ny=32, m=15, T=0.45) ===', flush=True)
    save_dict = {}
    for tag in ['main_base', 'main_shear', 'main_shear2']:
        if f'{tag}_t' in prev_npz and tag in prev_summ:
            for suf in ['t', 'l2', 'm15', 'rho', 'snap_t']:
                save_dict[f'{tag}_{suf}'] = prev_npz[f'{tag}_{suf}']
            summary.append(prev_summ[tag])
            print(f'  [{tag:16s}] reused exact prior run (rate={prev_summ[tag]["fitted_rate"]:+.3f})', flush=True)

    # Run shock-localized compression-aligned case on Main M=6 (alpha_c = 0.25, active 8.6% cells)
    A_mloc = A_base - (1.0 - np.cos(th)) * 0.25 * Mc6_loc
    vc_all, rs_all = eig(A_mloc)
    # Note: after strong localized damping, the slowest decaying mode in the spectrum governs late-time decay;
    # check overlap with r_b AND rightmost eigenvalue!
    ov = np.abs(rs_all.conj().T @ r_b) / (np.linalg.norm(rs_all, axis=0) * np.linalg.norm(r_b))
    v_mloc_ov = vc_all[int(np.argmax(ov))]
    v_mloc_max = vc_all[int(np.argmax(vc_all.real))]
    print(f'  Main M=6 loc(ac=0.25): tracked_ov_lam={v_mloc_ov.real:+.3f}, rightmost_lam={v_mloc_max.real:+.3f}', flush=True)
    res_mloc = simulate_2d(
        'main_loc_comp', rhs_2d_main, U6, inf6, dx6, dy, Ny, 0.0, 0.25, r_b,
        mode_m=mode_m, eps0=1e-4, T=0.45, dt=0.00035, record_every=10,
        fit_window=(0.06, 0.28), linear_rate=float(v_mloc_ov.real)
    )
    for suf, key in [('t', 't'), ('l2', 'l2'), ('m15', 'm15'), ('rho', 'snap_rho'), ('snap_t', 'snap_t')]:
        save_dict[f'main_loc_comp_{suf}'] = np.array(res_mloc[key])
    summary.append(dict(
        flux='Main', M=6, tag='main_loc_comp', q=0.0, alpha_c=0.25, localized=True,
        active_pct=100.0 * int(np.sum(sig6 > 1e-2)) / len(U6),
        linear_rate=res_mloc['linear_rate'], rightmost_rate=float(v_mloc_max.real),
        fitted_rate=res_mloc['fitted_rate'], rel_diff_pct=res_mloc['rel_diff_pct'],
        l2_init=res_mloc['l2'][0], l2_end=res_mloc['l2'][-1],
        m15_init=res_mloc['m15'][0], m15_end=res_mloc['m15'][-1],
        t_end=res_mloc['t'][-1], blowup=res_mloc['blowup']
    ))

    # ---- (B) Long-time Classical Roe flux M=6 (Nx=64, Ny=32, m=15) ----
    z_r = np.load(OUT / 'roe_base_M6_N64.npz')
    Ur = z_r['U']; infr = z_r['inflow']; dxr = float(z_r['dx'])
    cor = roe_mod.roe_components(Ur, infr, dxr, eps_ent=0.15)
    sigr = shock_sensor_1d(Ur, infr, tau_s=0.05)
    rhor, _, _, pr = roe_mod.prim(Ur); ar = np.sqrt(GAMMA * pr / rhor)
    Mcr_loc = np.zeros((4*len(Ur), 4*len(Ur)))
    for i in range(len(Ur)):
        for k in (0, 1, 3):
            Mcr_loc[4*i+k, 4*i+k] = sigr[i] * ar[i] / dy
    Ar_base = roe_mod.roe_symbol(cor, th, dy, 0.0, weights=(0.5, 0.25))
    vr_b, _, rr_b, _, _ = roe_mod.select_mode(Ar_base)

    print('\n=== (B) Long-Time Classical Roe M=6 (Nx=64, Ny=32, m=15: Carbuncle vs Localized Comp) ===', flush=True)
    roe_cases = [
        ('roe_base',     0.0, 0.0,  0.50, (0.02, 0.14)),
        ('roe_shear',    1.0, 0.0,  0.50, (0.02, 0.14)),
        ('roe_loc_comp', 0.0, 0.45, 1.00, (0.02, 0.16)),
    ]
    for tag, qv, acv, T_end, fwin in roe_cases:
        A_cur = roe_mod.roe_symbol(cor, th, dy, qv, weights=(0.5, 0.25)) - (1.0 - np.cos(th)) * acv * Mcr_loc
        if acv == 0:
            v_cur, _, _, _, _ = roe_mod.select_mode(A_cur, target=vr_b)
            v_rmax = v_cur
        else:
            vc_all, rs_all = eig(A_cur)
            ov = np.abs(rs_all.conj().T @ rr_b) / (np.linalg.norm(rs_all, axis=0) * np.linalg.norm(rr_b))
            v_cur = vc_all[int(np.argmax(ov))]
            v_rmax = vc_all[int(np.argmax(vc_all.real))]
            print(f'  Roe M=6 loc(ac={acv}): tracked_ov_lam={v_cur.real:+.3f}, rightmost_lam={v_rmax.real:+.3f}', flush=True)
        res = simulate_2d(
            tag, rhs_2d_roe, Ur, infr, dxr, dy, Ny, qv, acv, rr_b,
            mode_m=mode_m, eps0=1e-4, T=T_end, dt=0.0004, record_every=10,
            fit_window=fwin, linear_rate=float(v_cur.real)
        )
        for suf, key in [('t', 't'), ('l2', 'l2'), ('m15', 'm15'), ('rho', 'snap_rho'), ('snap_t', 'snap_t')]:
            save_dict[f'{tag}_{suf}'] = np.array(res[key])
        summary.append(dict(
            flux='Roe', M=6, tag=tag, q=qv, alpha_c=acv, localized=(acv > 0),
            active_pct=100.0 * int(np.sum(sigr > 1e-2)) / len(Ur) if acv > 0 else 0.0,
            linear_rate=res['linear_rate'], rightmost_rate=float(v_rmax.real),
            fitted_rate=res['fitted_rate'], rel_diff_pct=res['rel_diff_pct'],
            l2_init=res['l2'][0], l2_end=res['l2'][-1],
            m15_init=res['m15'][0], m15_end=res['m15'][-1],
            t_end=res['t'][-1], blowup=res['blowup']
        ))

    np.savez(OUT / 'exp4_nonlinear_2d.npz', **save_dict)
    with open(OUT / 'exp4_nonlinear_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print('Saved upgraded exp4_nonlinear_2d.npz and exp4_nonlinear_summary.json')


if __name__ == '__main__':
    main()
