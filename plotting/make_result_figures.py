"""Generate all 6 publication-quality figures for the JCP Route-A upgraded manuscript.

Unified visual style:
  - 300 dpi PNG + vector PDF
  - Clean JCP typography (CJK serif/sans + STIX math, top/right spines removed)
  - Consistent colorblind-friendly palette across all figures
"""
import os, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
FIGS = ROOT / 'figures'
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'PingFang SC', 'Songti SC', 'Noto Sans CJK SC', 'DejaVu Sans'],
    'font.size': 9.5,
    'mathtext.fontset': 'stix',
    'mathtext.default': 'regular',
    'axes.unicode_minus': False,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.labelsize': 10.5,
    'axes.titlesize': 10.5,
    'legend.fontsize': 8.5,
    'savefig.dpi': 300,
    'pdf.fonttype': 42,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
})

C_BLUE = '#27628A'
C_RED = '#AC4A2A'
C_GREEN = '#4E7A51'
C_PURPLE = '#7A5195'
C_AMBER = '#C88A1E'
C_GRAY = '#6E7781'


def save_fig(fig, name):
    fig.savefig(FIGS / f'{name}.png', bbox_inches='tight', facecolor='white')
    fig.savefig(FIGS / f'{name}.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Generated {name}.png/.pdf', flush=True)


def fig1_stencil_family():
    """Fig 1: Transverse stencil family (2nd/4th/6th central vs k=1,2 binomial filtered)."""
    df = pd.read_csv(DATA / 'exp1_stencil_family.csv')
    d = df[df.M == 6]
    styles = [
        ('central2', r'二阶中心 $D_y^{(2)}$ ($2p=2, c_1^2=1$)', C_BLUE, '--', 's'),
        ('central4', r'四阶中心 $D_y^{(4)}$ ($2p=2, c_1^2=25/9$)', C_AMBER, '-.', '^'),
        ('central6', r'六阶中心 $D_y^{(6)}$ ($2p=2, c_1^2=121/25$)', C_PURPLE, ':', 'D'),
        ('filt1',    r'一次滤波 $D_y^{(2)}\!\circ\!\mathcal{F}_y$ ($2p=6$)', C_RED, '-', 'o'),
        ('filt2',    r'二次滤波 $D_y^{(2)}\!\circ\!\mathcal{F}_y^2$ ($2p=10$)', C_GREEN, '-', 'v'),
    ]
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.35), layout='constrained')
    for key, lab, col, ls, mk in styles:
        s = d[d.stencil == key].sort_values('delta')
        axs[0].loglog(s.delta, s.dlam_dir_abs, color=col, ls=ls, marker=mk, ms=4.2, lw=1.45, label=lab)
        axs[1].loglog(s.delta, s.rel_err_C * 100.0, color=col, ls=ls, marker=mk, ms=4.2, lw=1.45, label=lab)

    # Slope reference guides on panel (a) and (b)
    x_ref = np.array([np.pi / 128, np.pi / 32])
    axs[0].loglog(x_ref, 3.0e-5 * (x_ref / x_ref[0])**2, color=C_GRAY, lw=0.95, ls=':')
    axs[0].text(np.pi / 52, 4.5e-5, r'$\propto \delta^2$', color=C_GRAY, fontsize=8.8)
    axs[0].text(np.pi / 46, 5.0e-11, r'$\propto \delta^6$', color=C_RED, fontsize=8.8)
    axs[0].text(np.pi / 18, 2.0e-12, r'$\propto \delta^{10}$', color=C_GREEN, fontsize=8.8)

    x_e = np.array([np.pi / 128, np.pi / 32])
    axs[1].loglog(x_e, 0.008 * (x_e / x_e[0])**2, color=C_GRAY, lw=0.95, ls=':')
    axs[1].text(np.pi / 56, 0.014, r'$\propto \delta^2$', color=C_GRAY, fontsize=8.8)

    for a in axs:
        a.set_xticks(np.pi / np.array([256, 64, 16, 8]), [r'$\pi/256$', r'$\pi/64$', r'$\pi/16$', r'$\pi/8$'])
        a.xaxis.set_minor_formatter(NullFormatter())
        a.set_xlabel(r'端点距离 $\delta = \pi - \theta$')
        a.grid(True, which='major', alpha=0.22)
    axs[0].set_ylabel(r'直接参数增量 $|\Delta\lambda(0.198;0,\delta)|$')
    axs[0].set_title(r'(a) 响应幅值与耦合阶数 ($M=6$)', loc='left')
    axs[1].set_ylabel('首项预测复相对误差（%）')
    axs[1].set_title(r'(b) 首项预测相对误差 ($M=6$)', loc='left')
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=2, frameon=False, fontsize=8.3)
    save_fig(fig, 'fig5_stencil_family')


def fig2_cross_flux_transfer():
    """Fig 2: Cross-flux transfer on Classical Roe (top) and Standard Rusanov (bottom)."""
    roe = pd.read_csv(DATA / 'exp2_roe_validation.csv')
    rus = pd.read_csv(DATA / 'rusanov_precision_50.csv')

    fig, axs = plt.subplots(2, 2, figsize=(7.6, 5.8), layout='constrained')

    # Top row: Classical Roe (q: 0 -> 0.2)
    for M, col in [(6, C_BLUE), (10, C_RED)]:
        for st, ls, mk, lab in [('nearest', '--', 's', '最近邻'), ('wide', '-', 'o', '滤波宽模板')]:
            s = roe[(roe.M == M) & (roe.stencil == st)].sort_values('delta')
            axs[0, 0].loglog(s.delta, s.dlam_dir_abs, color=col, ls=ls, marker=mk, ms=4.2, lw=1.4,
                             label=f'$M={M}$ {lab}')
            axs[0, 1].loglog(s.delta, s.rel_err_C * 100.0, color=col, ls=ls, marker=mk, ms=4.2, lw=1.4)
    for a in axs[0]:
        a.set_xticks(np.pi / np.array([128, 64, 32, 16]), [r'$\pi/128$', r'$\pi/64$', r'$\pi/32$', r'$\pi/16$'])
        a.xaxis.set_minor_formatter(NullFormatter())
        a.set_xlabel(r'端点距离 $\delta$')
        a.grid(True, which='major', alpha=0.22)
    axs[0, 0].set_ylabel(r'直接增量 $|\Delta\lambda|$')
    axs[0, 0].set_title(r'(a) 经典 Roe 通量响应量级 ($q=0.2$)', loc='left')
    axs[0, 0].legend(loc='lower right', frameon=False, fontsize=8)
    axs[0, 1].set_ylabel('预测相对误差（%）')
    axs[0, 1].set_title(r'(b) 经典 Roe 通量首项预测误差', loc='left')

    # Bottom row: Independent Rusanov 50-digit transfer (complex vs growth-rate error)
    for M, col in [(6, C_BLUE), (10, C_RED)]:
        for st, ls, mk, lab in [('nearest', '--', 's', '最近邻'), ('wide', '-', 'o', '滤波宽模板')]:
            mask = (rus['M'] == M) & (rus['template'] == st)
            s = rus[mask].copy()
            s['delta_num'] = s['delta'].astype(float)
            s['err_c'] = s['relative_error_complex'].astype(float) * 100.0
            s['err_r'] = s['relative_error_growth'].astype(float) * 100.0
            s = s.sort_values('delta_num')
            axs[1, 0].loglog(s['delta_num'], s['err_c'], color=col, ls=ls, marker=mk, ms=4.2, lw=1.4,
                             label=f'$M={M}$ {lab}')
            axs[1, 1].loglog(s['delta_num'], s['err_r'], color=col, ls=ls, marker=mk, ms=4.2, lw=1.4)

    # Highlight sign-flip point on Rusanov M=10 nearest Ny=32
    sf = rus[(rus['M'] == 10) & (rus['template'] == 'nearest') & (rus['Ny'] == 32)]
    if len(sf) > 0:
        d_sf = float(sf['delta'].iloc[0])
        e_sf = float(sf['relative_error_growth'].iloc[0]) * 100.0
        axs[1, 1].scatter([d_sf], [e_sf], s=75, facecolors='none', edgecolors='black', linewidths=1.3, zorder=6)
        axs[1, 1].annotate('符号误判\n($N_y=32$, 弱实部投影)', xy=(d_sf, e_sf), xytext=(d_sf * 0.16, e_sf * 0.48),
                           fontsize=7.8, arrowprops=dict(arrowstyle='->', color='black', lw=0.9))

    for a in axs[1]:
        a.set_xticks(2*np.pi / np.array([512, 256, 128, 64, 32]),
                     [r'$\pi/256$', r'$\pi/128$', r'$\pi/64$', r'$\pi/32$', r'$\pi/16$'])
        a.xaxis.set_minor_formatter(NullFormatter())
        a.set_xlabel(r'端点距离 $\delta = 2\pi/N_y$')
        a.grid(True, which='major', alpha=0.22)
    axs[1, 0].set_ylabel('复灵敏度相对误差（%）')
    axs[1, 0].set_title(r'(c) 标准 Rusanov 复灵敏度误差 (50位)', loc='left')
    axs[1, 0].legend(loc='lower right', frameon=False, fontsize=8)
    axs[1, 1].set_ylabel('增长率灵敏度相对误差（%）')
    axs[1, 1].set_title(r'(d) 标准 Rusanov 增长率误差与投影抵消', loc='left')

    save_fig(fig, 'fig6_cross_flux_transfer')


def fig3_base_robustness():
    """Fig 3: Recomputed endpoint coefficients across 18 discrete shock bases (delta=pi/64)."""
    r = pd.read_csv(DATA / 'main_robustness_responses.csv')
    r = r[r.divisor == 64]
    cases = ['reference', 'shift_left', 'shift_right', 'normal_N96', 'normal_N160',
             'inlet_far', 'outlet_far', 'normal_D09', 'normal_D11']
    labels = ['基准', '左移', '右移', r'$N_x=96$', r'$N_x=160$', '上游外移', '下游外移', r'$\alpha_x=0.9$', r'$\alpha_x=1.1$']
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.45), layout='constrained', sharex=True)
    for a, M in zip(ax, [6, 10]):
        z = r[r.M == M].groupby('case')[['relative_error', 'frozen_reference_relative_error']].max().reindex(cases)
        new = z.relative_error.to_numpy() * 100.0
        old = z.frozen_reference_relative_error.to_numpy() * 100.0
        y = np.arange(9)
        a.hlines(y, np.minimum(new, old), np.maximum(new, old), color='#AAB0B8', lw=1.1)
        a.scatter(old, y, facecolor='white', edgecolor=C_RED, marker='s', s=32, lw=1.2, label='沿用基准系数')
        a.scatter(new, y, color=C_BLUE, s=24, label='重算当前基态系数')
        a.set_yticks(y, labels)
        a.invert_yaxis()
        a.set_xlim(-0.08, 4.15)
        a.set_xlabel(r'增量预测最大相对误差（%），$\delta=\pi/64$')
        a.set_title(f'({"a" if M==6 else "b"})  $M={M}$', loc='left')
        a.grid(True, axis='x', alpha=0.22)
    ax[1].legend(loc='lower right', fontsize=8.8, frameon=False)
    save_fig(fig, 'fig7_base_robustness')


def fig4_channel_alignment():
    """Fig 4: Full-wavenumber dispersion curves showing shear blind spot vs. shock-localized compression alignment."""
    df = pd.read_csv(DATA / 'exp3_dispersion.csv')
    with open(DATA / 'exp3_alignment_meta.json', encoding='utf-8') as f:
        metas = {(m['flux'], m['M']): m for m in json.load(f)}

    fig, axs = plt.subplots(2, 2, figsize=(7.6, 5.65), layout='constrained', sharex=True)
    panels = [
        (0, 0, 'Main', 6,  r'(a) 主通量 $M=6$（局部激活 8.6% 网格）'),
        (0, 1, 'Roe',  6,  r'(b) 经典 Roe $M=6$（仅 4.7% 网格激活）'),
        (1, 0, 'Main', 10, r'(c) 主通量 $M=10$（局部激活 6.2% 网格）'),
        (1, 1, 'Roe',  10, r'(d) 经典 Roe $M=10$（仅 4.7% 网格激活）'),
    ]
    for r_i, c_i, flx, M, title in panels:
        ax = axs[r_i, c_i]
        s = df[(df.flux == flx) & (df.M == M)].sort_values('theta_over_pi')
        m = metas[(flx, M)]
        ax.axhline(0.0, color='black', lw=0.85, ls=':')
        ax.plot(s.theta_over_pi, s.max_re_base, color=C_BLUE, lw=1.7, ls='-', label='基准 ($q=0,\\alpha_c=0$)')
        ax.plot(s.theta_over_pi, s.max_re_shear, color=C_RED, lw=1.6, ls='--',
                label=f'剪切通道 ($q={m["q_shear"]:g}$)')
        ax.plot(s.theta_over_pi, s.max_re_comp_glob, color=C_GRAY, lw=1.15, ls=':',
                label=f'全域压缩 ($\\alpha_c={m["alpha_c_glob_demo"]:g}$)')
        ax.plot(s.theta_over_pi, s.max_re_comp_loc, color=C_GREEN, lw=1.85, ls='-',
                marker='o', ms=2.8, markevery=4,
                label=f'激波局部压缩 ($\\alpha_c={m["alpha_c_loc_demo"]:g}$)')
        # Shade Nyquist blind-spot zone [0.75, 1.0]
        ax.axvspan(0.75, 1.0, color='#F2E6E2', alpha=0.35, zorder=0)
        # Annotate endpoint values cleanly below the curve
        y_end = m['nyquist_base_re']
        ax.scatter([1.0], [y_end], color=C_RED, s=28, zorder=5)
        ax.annotate(r'盲区 ($\Delta=0$)', xy=(1.0, y_end), xytext=(0.64, y_end * 0.42),
                    fontsize=8.2, color=C_RED,
                    arrowprops=dict(arrowstyle='->', color=C_RED, lw=0.95))
        ax.set_title(title, loc='left', fontsize=9.8)
        ax.grid(True, alpha=0.22)
        ax.legend(loc='upper left', frameon=True, framealpha=0.88, edgecolor='none', fontsize=7.3)
        if c_i == 0:
            ax.set_ylabel(r'全谱最大增长率 $\max\,\mathrm{Re}\,\lambda(\theta)$')
        if r_i == 1:
            ax.set_xlabel(r'无量纲横向波数 $\theta/\pi$')
    axs[1, 0].set_xticks([0, 0.25, 0.5, 0.75, 1.0], ['0', r'$0.25$', r'$0.5$', r'$0.75$', r'$1$'])
    save_fig(fig, 'fig8_channel_alignment')


def fig5_nonlinear_2d():
    """Fig 5: 2D nonlinear Euler SSPRK3 evolution (amplitude curves + dramatic Roe carbuncle vs localized flat shock)."""
    z = np.load(DATA / 'exp4_nonlinear_2d.npz')
    with open(DATA / 'exp4_nonlinear_summary.json', encoding='utf-8') as f:
        summ = {r['tag']: r for r in json.load(f)}

    fig = plt.figure(figsize=(7.8, 5.85), layout='constrained')
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.0])

    # (a) Main M=6 mode-15 amplitude evolution
    ax1 = fig.add_subplot(gs[0, 0])
    for tag, lab, col, ls, lw in [
        ('main_base',     r'基准 ($q=0$)',                  C_BLUE,  '-',  1.9),
        ('main_shear',    r'剪切通道 ($q=0.396$)',          C_RED,   '--', 1.7),
        ('main_shear2',   r'强剪切通道 ($q=2.0$)',          C_AMBER, ':',  2.0),
        ('main_loc_comp', r'激波局部压缩 ($\alpha_c=0.25$)', C_GREEN, '-',  1.8),
    ]:
        ax1.semilogy(z[f'{tag}_t'], np.maximum(z[f'{tag}_m15'], 1e-16), color=col, ls=ls, lw=lw, label=lab)
    t_g = np.linspace(0.05, 0.24, 20)
    r_lin = summ['main_base']['linear_rate']
    a_ref = z['main_base_m15'][np.argmin(np.abs(z['main_base_t'] - 0.05))]
    ax1.semilogy(t_g, a_ref * 1.9 * np.exp(r_lin * (t_g - 0.05)), color='black', ls='-.', lw=0.95,
                 label=rf'线性特征值 $e^{{{r_lin:.2f}t}}$')
    ax1.set_xlabel('无量纲时间 $t$')
    ax1.set_ylabel(r'近 Nyquist 模态幅值 $|\hat{\rho}_{m=15}|$')
    ax1.set_title(r'(a) 主通量 $M=6$ 二维非线性演化', loc='left')
    ax1.grid(True, alpha=0.22)
    ax1.legend(loc='upper left', frameon=True, framealpha=0.88, edgecolor='none', fontsize=7.4)

    # (b) Long-time Roe M=6 transverse perturbation L2 norm evolution (0 -> 1.0, 13 orders of magnitude!)
    ax2 = fig.add_subplot(gs[0, 1])
    for tag, lab, col, ls, lw in [
        ('roe_base',     r'基准 ($q=0, T=0.5$)',              C_BLUE,  '-',  1.9),
        ('roe_shear',    r'强剪切 ($q=1.0, T=0.5$)',          C_RED,   '--', 1.8),
        ('roe_loc_comp', r'激波局部压缩 ($\alpha_c=0.45, T=1.0$)', C_GREEN, '-',  1.85),
    ]:
        ax2.semilogy(z[f'{tag}_t'], np.maximum(z[f'{tag}_l2'], 1e-15), color=col, ls=ls, lw=lw, label=lab)
    t_r = np.linspace(0.02, 0.20, 20)
    rr_lin = summ['roe_base']['linear_rate']
    ar_ref = z['roe_base_l2'][np.argmin(np.abs(z['roe_base_t'] - 0.02))]
    ax2.semilogy(t_r, ar_ref * 2.5 * np.exp(rr_lin * (t_r - 0.02)), color='black', ls='-.', lw=0.95,
                 label=rf'线性特征值 $e^{{{rr_lin:.2f}t}}$')
    ax2.set_xlabel('无量纲时间 $t$')
    ax2.set_ylabel(r'横向扰动范数 $\|U-\bar{U}_y\|_{L^2}$')
    ax2.set_title(r'(b) 经典 Roe $M=6$ 长时非线性演化', loc='left')
    ax2.set_ylim(1e-14, 1e1)
    ax2.grid(True, alpha=0.22)
    ax2.legend(loc='center right', frameon=True, framealpha=0.88, edgecolor='none', fontsize=7.3)

    # (c) & (d) Dramatic 2D density snapshots of Roe M=6: Carbuncle collapse (q=1.0, t=0.50) vs Localized Comp flat shock (ac=0.45, t=1.00)
    rho_sh = z['roe_shear_rho']
    rho_cp = z['roe_loc_comp_rho']
    t_sh = float(z['roe_shear_snap_t'])
    t_cp = float(z['roe_loc_comp_snap_t'])
    Nx, Ny = rho_sh.shape
    i0, i1 = 14, 52  # zoom around shock x in [0.22, 0.81]
    x_zoom = np.linspace(i0 / Nx, i1 / Nx, i1 - i0)
    y_grid = np.linspace(0.0, 1.0, Ny)
    vmin, vmax = 1.0, max(float(rho_sh[i0:i1].max()), 5.5)

    ax3 = fig.add_subplot(gs[1, 0])
    im1 = ax3.pcolormesh(x_zoom, y_grid, rho_sh[i0:i1].T, shading='auto', cmap='RdYlBu_r', vmin=vmin, vmax=vmax)
    ax3.set_xlabel('法向坐标 $x$')
    ax3.set_ylabel('横向坐标 $y$')
    ax3.set_title(rf'(c) Roe 强剪切 ($q=1.0, t={t_sh:.2f}$)：Carbuncle 激波崩坏', loc='left', fontsize=9.6)

    ax4 = fig.add_subplot(gs[1, 1])
    im2 = ax4.pcolormesh(x_zoom, y_grid, rho_cp[i0:i1].T, shading='auto', cmap='RdYlBu_r', vmin=vmin, vmax=vmax)
    ax4.set_xlabel('法向坐标 $x$')
    ax4.set_ylabel('横向坐标 $y$')
    ax4.set_title(rf'(d) Roe 局部压缩 ($\alpha_c=0.45, t={t_cp:.2f}$)：仅3格激活长时稳定', loc='left', fontsize=9.5)
    cbar = fig.colorbar(im2, ax=[ax3, ax4], fraction=0.028, pad=0.02)
    cbar.set_label(r'密度 $\rho$')

    save_fig(fig, 'fig9_nonlinear_2d')


def fig6_value_and_scalability():
    """Fig 6: Nonlinear parameter dependence ablation (left) + Nx scalability speedup (right)."""
    acc = pd.read_csv(DATA / 'main_accuracy_summary.csv')
    sc = pd.read_csv(DATA / 'exp3_scalability.csv')

    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.35), layout='constrained')

    # Left: M=6 & M=10 parameter-dependence ablation
    for M, mk in [(6, 'o'), (10, 's')]:
        for m, lab, col, ls in [
            ('closed',              r'完整有限参数 $P_K$', C_BLUE, '-'),
            ('endpoint_linear',     r'端点线性外推 $P_{\rm EP}$', C_RED, '--'),
            ('finite_delta_linear', r'有限波数线性外推 $P_{\rm FD}$', C_GREEN, ':'),
        ]:
            s = acc[(acc.M == M) & (acc.method == m)].sort_values('delta', ascending=False)
            label = f'{lab} ($M={M}$)' if M == 6 else None
            axs[0].plot(np.arange(3), 100.0 * s.max_relative_error, color=col, ls=ls,
                        marker=mk, ms=4.5, lw=1.45, alpha=1.0 if M == 6 else 0.65,
                        label=label)
    axs[0].set_yscale('log')
    axs[0].set_ylim(0.04, 11.0)
    axs[0].set_yticks([0.05, 0.1, 0.5, 1, 5, 10], ['0.05', '0.1', '0.5', '1', '5', '10'])
    axs[0].set_xticks([0, 1, 2], [r'$\pi/16$', r'$\pi/32$', r'$\pi/64$'])
    axs[0].set_xlabel(r'端点距离 $\delta$')
    axs[0].set_ylabel('最大增长率增量相对误差（%）')
    axs[0].set_title(r'(a) 参数非线性依赖消融（圆:$M=6$, 方:$M=10$）', loc='left')
    axs[0].grid(True, axis='y', alpha=0.22)
    axs[0].legend(loc='lower left', frameon=False, fontsize=8)

    # Right: Nx scalability (spectral + 16-param query time & speedup)
    x = np.arange(len(sc))
    w = 0.26
    axs[1].bar(x - w, sc.endpoint_3mode_ms, width=w, color=C_BLUE, label='端点免求积（含3模态）')
    axs[1].bar(x,     sc.direct_1mode_ms,   width=w, color=C_AMBER, label='直接逆迭代（单模态）')
    axs[1].bar(x + w, sc.direct_3mode_ms,   width=w, color=C_RED, label='直接逆迭代（3模态）')
    for i, row in sc.iterrows():
        axs[1].text(i + w, row.direct_3mode_ms * 1.03, f'{row.speedup_3mode:.1f}×',
                    ha='center', va='bottom', fontsize=8.5, color=C_RED, fontweight='bold')
    axs[1].set_xticks(x, [f'$N_x={int(n)}$\n($4N_x={int(4*n)}$)' for n in sc.Nx])
    axs[1].set_ylim(0, sc.direct_3mode_ms.max() * 1.15)
    axs[1].set_ylabel('谱求解与 16 点查询耗时（ms）')
    axs[1].set_title(r'(b) 网格规模扩展性与跨模态加速比 ($M=6$)', loc='left')
    axs[1].grid(True, axis='y', alpha=0.22)
    axs[1].legend(loc='upper left', frameon=False, fontsize=8)

    save_fig(fig, 'fig10_value_and_scalability')


def main():
    fig1_stencil_family()
    fig2_cross_flux_transfer()
    fig3_base_robustness()
    fig4_channel_alignment()
    fig5_nonlinear_2d()
    fig6_value_and_scalability()
    print('All 6 publication-quality figures generated successfully.')


if __name__ == '__main__':
    main()
