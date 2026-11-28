"""Experiment 1: Transverse stencil family study (high-order central vs. binomial-filtered gradients).

Demonstrates on the accepted Main-flux M=6 and M=10 discrete shocks (Nx=128, dy=1/32):
  1. Standard high-order central differences (2nd, 4th, 6th order) all preserve p=1
     coupling at the Nyquist endpoint (delta^2 response) and amplify the leading
     coefficient by c_1^2 = 1, 25/9, 121/25.
  2. Binomial/Shapiro low-pass pre-filtered central gradients D_y^(2) o F_y^k
     (k=0, 1, 2; where k=1 is the manuscript wide stencil) systematically raise
     the coupling vanishing order to p = 2k+1 = 1, 3, 5, yielding delta^2, delta^6,
     and delta^10 responses with exact leading factors c_p = 2^{-2k}.
"""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import sys, json, csv
from pathlib import Path
import numpy as np
from scipy.linalg import solve

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'core'))
import spectral as mspec

OUT = ROOT / 'data'
OUT.mkdir(parents=True, exist_ok=True)

STENCILS = [
    dict(key='central2', label='二阶中心 (k=0)', family='central', weights=(1.0,), p=1, cp=1.0,
         divisors=[16, 32, 64, 128, 256]),
    dict(key='central4', label='四阶中心', family='central', weights=(4/3, -1/6), p=1, cp=5/3,
         divisors=[16, 32, 64, 128, 256]),
    dict(key='central6', label='六阶中心', family='central', weights=(3/2, -3/10, 1/30), p=1, cp=11/5,
         divisors=[16, 32, 64, 128, 256]),
    dict(key='filt1', label='一次二项式滤波 (k=1 宽模板)', family='filtered', weights=(1/2, 1/4), p=3, cp=1/4,
         divisors=[16, 32, 64, 128, 256]),
    dict(key='filt2', label='二次二项式滤波 (k=2)', family='filtered', weights=(5/16, 1/4, 1/16), p=5, cp=1/16,
         divisors=[8, 12, 16, 20, 24]),
]


def finite_displacement_base_coeff(co, dy, q):
    """Compute base K_2(q; 0) for nearest-neighbor unit coupling g(pi-d) ~ d."""
    n = len(co['Ay'])
    c = np.array([4*i + k for i in range(n) for k in (0, 1, 3)])
    s = np.arange(n)*4 + 2
    A0 = mspec.symbol(co, np.pi, dy, 0.0)
    C = A0[np.ix_(c, c)]
    S0 = A0[np.ix_(s, s)]
    Bs = mspec.channel(co, np.pi, dy)[np.ix_(s, s)]
    val, l, r, cond = mspec.mode(C)
    Ay = np.zeros_like(A0)
    for i in range(n):
        Ay[4*i:4*i+4, 4*i:4*i+4] = co['Ay'][i]
    # E1 = -i H_cs / dy, F1 = -i H_sc / dy; (-i)^2 = -1
    Hcs = Ay[np.ix_(c, s)] / dy
    Hsc = Ay[np.ix_(s, c)] / dy
    M0 = val * np.eye(n) - S0
    Mq = val * np.eye(n) - (S0 + q * Bs)
    z0 = solve(M0, Hsc @ r)
    yq = solve(Mq, Bs @ z0)
    K2 = -q * np.vdot(l, Hcs @ yq) / np.vdot(l, r)
    zq = solve(Mq, Hsc @ r)
    wq = solve(Mq, Bs @ zq)
    chi2 = -np.vdot(l, Hcs @ wq) / np.vdot(l, r)
    return val, K2, chi2, cond


def main():
    q_val = 0.198
    dy = 1.0 / 32.0
    rows = []
    summary = []

    for M in [6, 10]:
        d = np.load(OUT / f'accepted_main_M{M}_N128.npz')
        U = d['U']; inflow = d['inflow']
        dx = 1.0 / len(U)
        co = mspec.components(U, inflow, dx, kind='main', h=1e-25)
        val_end, K2, chi2, cond_end = finite_displacement_base_coeff(co, dy, q_val)
        print(f'M={M}: lambda*={val_end.real:.6f}, K2={K2.real:.6e}{K2.imag:+.2e}j, chi2={chi2.real:.6e}, cond={cond_end:.2f}', flush=True)

        for st in STENCILS:
            w = st['weights']; p = st['p']; cp = st['cp']
            Kp = (cp ** 2) * K2
            chip = (cp ** 2) * chi2
            # Track sequentially from smallest delta? Better: track from endpoint to largest delta with fine steps if needed
            # Since delta <= pi/8 and branch is well isolated (gap > 23), endpoint target is accurate.
            st_rows = []
            for div in st['divisors']:
                delta = np.pi / div
                th = np.pi - delta
                A0 = mspec.symbol(co, th, dy, 0.0, weights=w)
                Aq = mspec.symbol(co, th, dy, q_val, weights=w)
                B = mspec.channel(co, th, dy)
                v0, l0, r0, k0 = mspec.mode(A0, val_end)
                vq, lq, rq, kq = mspec.mode(Aq, v0)
                dlam_dir = q_val * np.vdot(lq, B @ r0) / np.vdot(lq, r0)
                s_dir = np.vdot(lq, B @ rq) / np.vdot(lq, rq)
                dlam_pred = (delta ** (2 * p)) * Kp
                s_pred = (delta ** (2 * p)) * chip
                rel_C = abs(dlam_dir - dlam_pred) / abs(dlam_dir)
                rel_R = abs(dlam_dir.real - dlam_pred.real) / abs(dlam_dir.real)
                rel_s = abs(s_dir - s_pred) / abs(s_dir)
                rec = dict(
                    M=M, stencil=st['key'], label=st['label'], family=st['family'],
                    p=p, order_2p=2*p, cp=cp, cp_sq=cp**2, q=q_val,
                    divisor=div, delta=delta,
                    dlam_dir_re=dlam_dir.real, dlam_dir_im=dlam_dir.imag, dlam_dir_abs=abs(dlam_dir),
                    dlam_pred_re=dlam_pred.real, dlam_pred_im=dlam_pred.imag, dlam_pred_abs=abs(dlam_pred),
                    rel_err_C=rel_C, rel_err_R=rel_R, rel_err_sens=rel_s,
                    cond_q=kq
                )
                rows.append(rec)
                st_rows.append(rec)

            # Compute observed orders from finest two divisors (or finest reliable pair)
            r_coarse, r_fine = st_rows[-2], st_rows[-1]
            log_ratio = np.log(r_coarse['delta'] / r_fine['delta'])
            p_obs = np.log(r_coarse['dlam_dir_abs'] / r_fine['dlam_dir_abs']) / log_ratio
            pe_obs = np.log(r_coarse['rel_err_C'] / r_fine['rel_err_C']) / log_ratio
            summary.append(dict(
                M=M, stencil=st['key'], label=st['label'], family=st['family'],
                p=p, theory_order=2*p, cp=cp, coeff_ratio=cp**2,
                Kp_re=Kp.real, finest_div=r_fine['divisor'],
                finest_dlam_abs=r_fine['dlam_dir_abs'],
                finest_rel_err_C_pct=r_fine['rel_err_C']*100,
                finest_rel_err_R_pct=r_fine['rel_err_R']*100,
                obs_resp_order=p_obs, obs_err_order=pe_obs,
                pi16_dlam_abs=[r['dlam_dir_abs'] for r in st_rows if r['divisor'] == 16][0],
                pi16_rel_err_C_pct=[r['rel_err_C']*100 for r in st_rows if r['divisor'] == 16][0],
            ))
            print(f"  {st['key']:10s} (2p={2*p:2d}, c_p^2={cp**2:6.3f}): obs_order={p_obs:.4f}, err_order={pe_obs:.4f}, "
                  f"err(pi/{r_fine['divisor']})={r_fine['rel_err_C']*100:.4f}%", flush=True)

    with open(OUT / 'exp1_stencil_family.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(OUT / 'exp1_stencil_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print('Saved exp1_stencil_family.csv and exp1_stencil_summary.json')


if __name__ == '__main__':
    main()
