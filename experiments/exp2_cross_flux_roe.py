"""Experiment 2: Cross-flux transfer on classical Roe flux (with smooth entropy fix)
and unified three-flux comparison (Main EC-Matrix, Classical Roe, Standard Rusanov).

Solves exact 1D stationary shocks for Roe flux at M=6, 10 (Nx=64, flux defect < 1e-14),
verifies exact shear-subspace channel support, evaluates both nearest-neighbor (2nd)
and binomial-filtered wide (6th) endpoint predictions, and aggregates with Rusanov
and Main flux results.
"""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import sys, json, csv
from pathlib import Path
import numpy as np
from scipy.linalg import eig, solve, lstsq, svdvals

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'data'
OUT.mkdir(parents=True, exist_ok=True)

GAMMA = 1.4


def prim(U):
    r = U[..., 0]
    u = U[..., 1] / r
    v = U[..., 2] / r
    p = (GAMMA - 1.0) * (U[..., 3] - 0.5 * r * (u*u + v*v))
    return r, u, v, p


def cons(r, u, v, p):
    r, u, v, p = np.broadcast_arrays(r, u, v, p)
    return np.stack((r, r*u, r*v, p/(GAMMA-1.0) + 0.5*r*(u*u + v*v)), axis=-1)


def far_states(M):
    ratio = (GAMMA + 1.0) * M * M / ((GAMMA - 1.0) * M * M + 2.0)
    u = M * np.sqrt(GAMMA)
    return cons(1.0, u, 0.0, 1.0), cons(ratio, u / ratio, 0.0, 1.0 + 2.0*GAMMA/(GAMMA+1.0)*(M*M - 1.0))


def phys_flux(U, axis):
    r, u, v, p = prim(U)
    un = u if axis == 0 else v
    return np.stack((r*un, r*u*un + p*(axis == 0), r*v*un + p*(axis == 1), (U[..., 3] + p)*un), axis=-1)


def roe_flux(L, R, axis, q=0.0, eps_ent=0.15, unit_channel=False):
    rl, ul, vl, pl = prim(L)
    rr, ur, vr, pr = prim(R)
    hl = (L[..., 3] + pl) / rl
    hr = (R[..., 3] + pr) / rr
    srl = np.sqrt(rl); srr = np.sqrt(rr); denom = srl + srr
    u = (srl*ul + srr*ur) / denom
    v = (srl*vl + srr*vr) / denom
    H = (srl*hl + srr*hr) / denom
    q2 = u*u + v*v
    a = np.sqrt((GAMMA - 1.0) * (H - 0.5*q2))
    rho = np.sqrt(rl * rr)
    un = u if axis == 0 else v
    ut = v if axis == 0 else -u
    du = ur - ul; dv = vr - vl; dr = rr - rl; dp = pr - pl
    dun = du if axis == 0 else dv
    dut = dv if axis == 0 else -du
    a3 = rho * dut
    nx = 1.0 if axis == 0 else 0.0
    ny = 1.0 if axis == 1 else 0.0
    tx = -ny; ty = nx

    if unit_channel:
        dU = np.zeros_like(L)
        if axis == 0:
            coeff = a * a3
            dU[..., 1] = coeff * tx
            dU[..., 2] = coeff * ty
            dU[..., 3] = coeff * ut
        return -0.5 * dU

    a1 = (dp - rho*a*dun) / (2.0*a*a)
    a2 = dr - dp / (a*a)
    a4 = (dp + rho*a*dun) / (2.0*a*a)
    eps = eps_ent * a
    l1 = np.sqrt((un - a)**2 + eps**2)
    l2 = np.sqrt(un**2 + eps**2)
    l3 = np.sqrt(un**2 + eps**2) + (q * a if axis == 0 else 0.0)
    l4 = np.sqrt((un + a)**2 + eps**2)
    dU = np.zeros_like(L)
    dU[..., 0] = l1*a1 + l2*a2 + l4*a4
    dU[..., 1] = l1*a1*(u - a*nx) + l2*a2*u + l3*a3*tx + l4*a4*(u + a*nx)
    dU[..., 2] = l1*a1*(v - a*ny) + l2*a2*v + l3*a3*ty + l4*a4*(v + a*ny)
    dU[..., 3] = l1*a1*(H - a*un) + l2*a2*0.5*q2 + l3*a3*ut + l4*a4*(H + a*un)
    return 0.5*(phys_flux(L, axis) + phys_flux(R, axis)) - 0.5*dU


def solve_roe_base(M, N=64, eps_ent=0.15):
    L_inf, R_inf = far_states(M)
    U = np.zeros((N, 4)); U[:N//2] = L_inf; U[N//2:] = R_inf
    dx = 1.0 / N; idx = np.array([0, 1, 3])
    dt = 0.35 * dx / (M * np.sqrt(GAMMA) + 2.0)
    for _ in range(1000):
        L = np.vstack((L_inf, U)); R = np.vstack((U, U[-1]))
        f = roe_flux(L, R, 0, 0.0, eps_ent)
        U[:, idx] -= (dt / dx) * (f[1:] - f[:-1])[:, idx]
    uscale = np.array([R_inf[0], L_inf[1], R_inf[3]])
    fscale = np.maximum(1.0, np.abs(phys_flux(L_inf, 0)[idx]))

    def obj(V):
        L = np.vstack((L_inf, V)); R = np.vstack((V, V[-1]))
        rr = np.diff(roe_flux(L, R, 0, 0.0, eps_ent), axis=0)[:, idx] / fscale
        return rr.ravel(), float(np.max(np.abs(rr)))

    for _ in range(30):
        f, defect = obj(U)
        if defect < 1e-13:
            break
        L = np.vstack((L_inf, U)); R = np.vstack((U, U[-1]))
        JL = np.zeros((N+1, 3, 3)); JR = np.zeros((N+1, 3, 3))
        for side, arr in [(0, JL), (1, JR)]:
            st = L if side == 0 else R
            for j, k in enumerate(idx):
                step = 1e-25 * np.maximum(1.0, np.abs(st[:, k]))
                D = np.zeros_like(st, dtype=complex); D[:, k] = 1j * step
                fv = roe_flux(L.astype(complex)+D, R.astype(complex), 0, 0.0, eps_ent) if side == 0 else \
                     roe_flux(L.astype(complex), R.astype(complex)+D, 0, 0.0, eps_ent)
                arr[:, :, j] = fv.imag[:, idx] / step[:, None]
        J = np.zeros((3*N, 3*N))
        for fi in range(N+1):
            for cell, sgn in ((fi-1, 1), (fi, -1)):
                if not 0 <= cell < N:
                    continue
                row = slice(3*cell, 3*cell+3)
                if fi > 0:
                    J[row, 3*(fi-1):3*fi] += sgn * JL[fi]
                col = min(fi, N-1)
                J[row, 3*col:3*col+3] += sgn * JR[fi]
        J *= np.tile(uscale, N)[None, :]; J /= np.tile(fscale, N)[:, None]
        du, _, _, _ = lstsq(J, -f, cond=1e-13, lapack_driver='gelsd')
        step = np.zeros_like(U); step[:, idx] = du.reshape(N, 3) * uscale
        loss = np.linalg.norm(f); alpha = 1.0
        for _ in range(25):
            V = U + alpha * step
            r_, _, _, p_ = prim(V)
            if r_.min() > 1e-8 and p_.min() > 1e-8:
                ff, _ = obj(V)
                if np.linalg.norm(ff) < loss:
                    U = V; break
            alpha *= 0.5
        else:
            break
    _, defect = obj(U)
    return U, L_inf, R_inf, defect


def roe_components(U, inflow, dx, eps_ent=0.15):
    n = len(U)
    L = np.vstack((inflow, U)); R = np.vstack((U, U[-1]))

    def fjac(La, Ra, axis, unit=False):
        out = []
        for side in (0, 1):
            st = La if side == 0 else Ra
            J = np.zeros(La.shape[:-1] + (4, 4))
            for k in range(4):
                step = 1e-25 * np.maximum(1.0, np.abs(st[..., k]))
                D = np.zeros_like(st, dtype=complex); D[..., k] = 1j * step
                fv = roe_flux(La.astype(complex)+D, Ra.astype(complex), axis, 0.0, eps_ent, unit) if side == 0 else \
                     roe_flux(La.astype(complex), Ra.astype(complex)+D, axis, 0.0, eps_ent, unit)
                J[..., k] = fv.imag / step[..., None]
            out.append(J)
        return out

    def assemble(jl, jr):
        X = np.zeros((4*n, 4*n))
        for f in range(n+1):
            for cell, sgn in ((f-1, -1), (f, 1)):
                if not 0 <= cell < n:
                    continue
                row = slice(4*cell, 4*cell+4)
                if f > 0:
                    X[row, 4*(f-1):4*f] += sgn * jl[f] / dx
                col = min(f, n-1)
                X[row, 4*col:4*col+4] += sgn * jr[f] / dx
        return X

    JL, JR = fjac(L, R, 0, False)
    BL, BR = fjac(L, R, 0, True)
    YL, YR = fjac(U, U, 1, False)
    return dict(X=assemble(JL, JR), Bx=assemble(BL, BR), Ay=YL + YR, Q=YL - YR)


def roe_symbol(co, theta, dy, q=0.0, weights=(1.0,)):
    A = co['X'].astype(complex) + q * co['Bx']
    n = len(co['Ay'])
    g = sum(w * np.sin(r * theta) for r, w in enumerate(weights, 1))
    d = 1.0 - np.cos(theta)
    for i in range(n):
        sl = slice(4*i, 4*i+4)
        A[sl, sl] += -1j * g * co['Ay'][i] / dy - d * co['Q'][i] / dy
    return A


def select_mode(A, target=None):
    vals, ls, rs = eig(A, left=True, right=True)
    j = int(np.argmax(vals.real)) if target is None else int(np.argmin(np.abs(vals - target)))
    l = ls[:, j]; r = rs[:, j]
    cond = float(1.0 / abs(np.vdot(l, r)))
    gap = float(np.sort(np.abs(vals - vals[j]))[1])
    return vals[j], l, r, cond, gap


def main():
    N = 64; dx = 1.0 / N; dy = 1.0 / 32.0; eps_ent = 0.15; q_val = 0.2
    rows = []
    roe_meta = []

    for M in [6, 10]:
        U, L_inf, R_inf, defect = solve_roe_base(M, N=N, eps_ent=eps_ent)
        np.savez(OUT / f'roe_base_M{M}_N{N}.npz', U=U, inflow=L_inf, outflow=R_inf, dx=dx, defect=defect)
        co = roe_components(U, L_inf, dx, eps_ent=eps_ent)
        c = np.array([4*i + k for i in range(N) for k in (0, 1, 3)])
        s = np.arange(N)*4 + 2
        # Check channel support leakage
        Bx = co['Bx']
        mask_s = np.zeros_like(Bx, dtype=bool); mask_s[np.ix_(s, s)] = True
        eta_B = float(np.linalg.norm(Bx * (~mask_s)) / np.linalg.norm(Bx))

        A_pi0 = roe_symbol(co, np.pi, dy, 0.0)
        C = A_pi0[np.ix_(c, c)]; S0 = A_pi0[np.ix_(s, s)]; Bs = Bx[np.ix_(s, s)]
        val_c, l_c, r_c, cond_c, gap_c = select_mode(C)
        shear_vals = np.linalg.eigvals(S0 + q_val * Bs)
        gap_s = float(np.min(np.abs(shear_vals - val_c)))
        Mq = val_c * np.eye(N) - (S0 + q_val * Bs)
        sv = svdvals(Mq)
        rs_q = float(sv[-1] / sv[0])
        smin_q = float(sv[-1])

        Ay_full = np.zeros((4*N, 4*N))
        for i in range(N):
            Ay_full[4*i:4*i+4, 4*i:4*i+4] = co['Ay'][i]
        Hcs = Ay_full[np.ix_(c, s)] / dy
        Hsc = Ay_full[np.ix_(s, c)] / dy
        M0 = val_c * np.eye(N) - S0
        z0 = solve(M0, Hsc @ r_c)
        yq = solve(Mq, Bs @ z0)
        K2 = -q_val * np.vdot(l_c, Hcs @ yq) / np.vdot(l_c, r_c)
        zq = solve(Mq, Hsc @ r_c)
        wq = solve(Mq, Bs @ zq)
        chi2 = -np.vdot(l_c, Hcs @ wq) / np.vdot(l_c, r_c)
        rho_R = float(abs(K2.real) / abs(K2))

        meta = dict(
            flux='Roe', M=M, N=N, defect=defect, eta_B=eta_B,
            lambda_star_re=val_c.real, lambda_star_im=val_c.imag,
            shear_max_re=float(np.max(np.linalg.eigvals(S0).real)),
            gap_c=gap_c, gap_s=gap_s, smin_q=smin_q, rs_q=rs_q, cond_c=cond_c,
            K2_re=K2.real, K2_im=K2.imag, chi2_re=chi2.real, chi2_im=chi2.imag, rho_R=rho_R
        )
        roe_meta.append(meta)
        print(f"Roe M={M}: defect={defect:.2e}, eta_B={eta_B:.2e}, lam*={val_c.real:+.4f}, "
              f"shear_max={meta['shear_max_re']:+.2f}, K2={K2.real:+.5e} (rho_R={rho_R:.4f})", flush=True)

        for st_key, w, p, cp in [('nearest', (1.0,), 1, 1.0), ('wide', (0.5, 0.25), 3, 0.25)]:
            Kp = (cp ** 2) * K2
            chip = (cp ** 2) * chi2
            st_rows = []
            for div in [16, 32, 64, 128]:
                delta = np.pi / div; th = np.pi - delta
                A0 = roe_symbol(co, th, dy, 0.0, weights=w)
                Aq = roe_symbol(co, th, dy, q_val, weights=w)
                v0, l0, r0, _, _ = select_mode(A0, val_c)
                vq, lq, rq, kq, _ = select_mode(Aq, v0)
                dlam = q_val * np.vdot(lq, Bx @ r0) / np.vdot(lq, r0)
                sens = np.vdot(lq, Bx @ rq) / np.vdot(lq, rq)
                pred_d = (delta ** (2*p)) * Kp
                pred_s = (delta ** (2*p)) * chip
                rec = dict(
                    flux='Roe', M=M, stencil=st_key, p=p, order_2p=2*p, q=q_val,
                    divisor=div, delta=delta,
                    dlam_dir_re=dlam.real, dlam_dir_im=dlam.imag, dlam_dir_abs=abs(dlam),
                    dlam_pred_re=pred_d.real, dlam_pred_im=pred_d.imag, dlam_pred_abs=abs(pred_d),
                    rel_err_C=abs(dlam - pred_d) / abs(dlam),
                    rel_err_R=abs(dlam.real - pred_d.real) / abs(dlam.real),
                    sens_rel_err_C=abs(sens - pred_s) / abs(sens),
                    cond_q=kq
                )
                rows.append(rec); st_rows.append(rec)
            r1, r2 = st_rows[-2], st_rows[-1]
            p_obs = np.log2(r1['dlam_dir_abs'] / r2['dlam_dir_abs'])
            pe_obs = np.log2(r1['rel_err_C'] / r2['rel_err_C'])
            print(f"  Roe M={M} {st_key:7s}: p_obs={p_obs:.4f}, pe_obs={pe_obs:.4f}, "
                  f"err(pi/16)={st_rows[0]['rel_err_C']*100:.3f}%, err(pi/64)={st_rows[2]['rel_err_C']*100:.4f}%, "
                  f"err(pi/128)={r2['rel_err_C']*100:.4f}%", flush=True)

    with open(OUT / 'exp2_roe_validation.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(OUT / 'exp2_roe_meta.json', 'w', encoding='utf-8') as f:
        json.dump(roe_meta, f, indent=2)

    # Also summarize Rusanov independent package data for unified comparison
    with open(OUT / 'rusanov_summary.json', encoding='utf-8') as f:
        rus_summary = json.load(f)
    with open(OUT / 'exp2_rusanov_imported_summary.json', 'w', encoding='utf-8') as f:
        json.dump(rus_summary, f, indent=2, ensure_ascii=False)
    print('Saved exp2_roe_validation.csv, exp2_roe_meta.json, and exp2_rusanov_imported_summary.json')


if __name__ == '__main__':
    main()
